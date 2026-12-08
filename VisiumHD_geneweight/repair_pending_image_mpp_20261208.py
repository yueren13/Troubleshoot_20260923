#!/usr/bin/env python3
"""Inspect and, only on explicit confirmation, copy reviewed image MPP values
into a pending raw-ingestion Project Center. No scientific stage is run.

Designed for the v5.1 Project Center with the December 8 terminal handoff.
The existing controller owns the save, revision, managed hashes and reports.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import json
import math
import sys
import uuid

AXES = ('image_mpp_x', 'image_mpp_y')


def positive(value, field):
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{field}: supply a numeric MPP, not {value!r}') from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f'{field}: expected a finite positive MPP')
    return number


def present(path):
    return path.exists() or path.is_symlink()


def nonempty_tree(path):
    """Allow only absent directories or empty directory trees, not files/links."""
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        return True
    return path.exists() and any(p.is_symlink() or not p.is_dir() for p in path.rglob('*'))


def assert_pending(state, row):
    from vhd.control.manifest import sample_layout, as_bool
    key = row['sample_key']
    if row['stage'] != 'raw' or row.get('bin_input') or row.get('cell_input'):
        raise ValueError(f'{key}: only raw, not-yet-ingested samples are supported.')
    if as_bool(row.get('coordinates_reviewed', '')) or as_bool(row.get('fresh_qc_reviewed', '')):
        raise RuntimeError(f'{key}: existing coordinate/QC approval; calibration must not be edited in place.')
    if state.get('reviews', {}).get(key) or state.get('resume', {}).get(key):
        raise RuntimeError(f'{key}: existing reviews or resume selection; use a new revision/run.')
    jobs = state.get('jobs', {}).get(key, {})
    if any(j.get('status') not in ('failed', 'stopped', 'interrupted', 'cancelled')
           for j in jobs.values()):
        raise RuntimeError(f'{key}: job records indicate work beyond failed/interrupted attempts.')
    paths = sample_layout(state['project'], row)
    for name in ('store',):
        if present(paths[name]):
            raise RuntimeError(f'{key}: existing master at {paths[name]}; refusing to change calibration.')
    for name in ('work', 'objects', 'plots', 'data'):
        if nonempty_tree(paths[name]):
            raise RuntimeError(f'{key}: existing work/product files at {paths[name]}; inspect before changing calibration.')
    if present(paths['root']/'PUBLICATION_RECEIPT.json'):
        raise RuntimeError(f'{key}: existing publication receipt.')
    # Failed status/log/grid reports may remain, but never accept a completed or
    # active stage. Do not delete or overwrite any scientific record here.
    for status in paths['report'].glob('status_*.json'):
        record = json.loads(status.read_text())
        if record.get('status') != 'failed':
            raise RuntimeError(f'{key}: nonfailed or ambiguous scientific status: {status}')
    return paths


def prepare(center, state, sheet, *, resolved=None, check_headers=True):
    """Validate every candidate before any managed-state write."""
    from vhd.center.importers import read_csv
    from vhd.center.state import file_fingerprint
    from vhd.center.terminal import _assert_idle_state
    from vhd.control.manifest import row_config, validate_row, path_value, as_bool, check_policy
    from vhd.images import image_info
    _assert_idle_state(state)
    p = state['project']
    # The only two fields that may change are the numeric image calibrations.
    fields, raw = read_csv(sheet)
    required = {'sample_id', 'segmentation_image', 'spaceranger_outs', *AXES}
    if not required.issubset(fields):
        raise ValueError(f'Use the full calibrated sample sheet; missing columns: {sorted(required-set(fields))}')
    raw = [r for r in raw if as_bool(r.get('enabled', 'true'), default=True)]
    candidates = {}
    for r in raw:
        sid = r['sample_id'].strip()
        ds = r.get('dataset_id', '').strip()
        matches = [x for x in p['rows'] if x['sample_id'] == sid and (not ds or x['dataset_id'] == ds)]
        if len(matches) != 1:
            raise ValueError(f'CSV sample {sid!r} is missing or ambiguous in this workspace.')
        key = matches[0]['sample_key']
        if key in candidates:
            raise ValueError(f'Duplicate CSV row for {key}.')
        candidates[key] = r
    if set(candidates) != {r['sample_key'] for r in p['rows']}:
        raise ValueError('Use a complete calibrated sheet for this exact workspace; sample identities differ.')
    candidate = deepcopy(state)
    old_resolved = None
    if resolved:
        old_resolved = json.loads(Path(resolved).read_text())
        if old_resolved['settings']['run_id'] != p['settings']['run_id']:
            raise ValueError('Resolved worker config has a different run ID.')
    changes = []
    summary = []
    for row in candidate['project']['rows']:
        key = row['sample_key']; src = candidates[key]
        for field in ('spaceranger_outs', 'segmentation_image'):
            if path_value(src[field], sheet.parent) != row[field]:
                raise ValueError(f'{key}: {field} in calibrated CSV differs from saved project. Refusing.')
        old = [row.get(axis, '') for axis in AXES]
        new = [src[axis].strip() for axis in AXES]
        numerical = [positive(v, f'{key}.{axis}') for v, axis in zip(new, AXES)]
        for v, n in zip(old, numerical):
            if str(v).strip() and positive(v, key) != n:
                raise ValueError(f'{key}: existing nonblank MPP conflicts with reviewed CSV. Do not overwrite automatically.')
        changed = any(not str(v).strip() for v in old)
        if changed:
            assert_pending(state, row)
            row.update(zip(AXES, new)); changes.append(key)
        validate_row(deepcopy(row))
        _, spec = row_config(candidate['project'], row)
        if spec['image_mpp_override'] != numerical:
            raise RuntimeError(f'{key}: proposed values do not reach the effective worker spec.')
        header = None
        if check_headers:
            if str(spec['image']).startswith('s3://'):
                raise ValueError('Header check needs the configured mounted/local H&E image.')
            header = image_info(spec['image'], spec['image_mpp_override'])
            if header['mpp'] != numerical:
                raise RuntimeError(f'{key}: image reader did not return the proposed calibration.')
        prev = None
        if old_resolved is not None:
            matches = [r for r in old_resolved['rows'] if r['sample_key'] == key]
            if len(matches) != 1:
                raise ValueError(f'{key}: absent or duplicate in resolved worker config.')
            for field in ('spaceranger_outs', 'segmentation_image'):
                if matches[0][field] != row[field]:
                    raise ValueError(f'{key}: latest resolved config points to a different source.')
            prev = {axis: matches[0].get(axis) for axis in AXES}
        summary.append(dict(sample=key, saved_mpp=old, latest_worker_row=prev,
                            proposed_worker_override=spec['image_mpp_override'],
                            image_header=header, change_required=changed))
    check_policy(candidate['project'])
    return candidate, changes, dict(workspace=str(center.workspace), revision=state['revision'],
        run_id=p['settings']['run_id'], originally_imported_sheet=state.get('input_sources', {}).get('manifest_path'),
        calibrated_sheet=str(sheet), sheet_sha256=file_fingerprint(sheet), samples=summary,
        changes=changes, header_check_performed=check_headers)


def apply_pending(center, sheet, *, revision, resolved=None, confirmed=False):
    """Use the current controller's lock, managed exports and revisioned save."""
    from vhd.center.state import atomic_write
    if confirmed is not True:
        raise PermissionError('Explicit user confirmation required.')
    with center.store.exclusive():
        state = center.snapshot()
        if state['revision'] != revision:
            raise RuntimeError('Saved revision changed; repeat preview. No configuration updated.')
        candidate, changes, report = prepare(center, state, sheet, resolved=resolved)
        if not changes:
            return dict(report, status='unchanged', new_revision=state['revision'])
        # Only these three small files participate in the controller transaction.
        paths = [center.store.path, Path(state['project']['manifest_path']), Path(state['project']['settings_path'])]
        for path in paths:
            if path.is_symlink() or not path.resolve().is_relative_to(center.workspace.resolve()):
                raise ValueError(f'Unexpected managed file location: {path}')
        original = {p: p.read_bytes() for p in paths}
        backup = center.workspace/'calibration_backups'/f"revision_{revision:06d}_{uuid.uuid4().hex[:8]}"
        for path, data in original.items():
            atomic_write(backup/path.relative_to(center.workspace), data)
        atomic_write(backup/'preview.json', json.dumps(report, indent=2, allow_nan=False))
        event = 'Saved explicitly reviewed image MPP for pending raw samples: '+', '.join(changes)+f"; CSV SHA256={report['sheet_sha256']}. No scientific job run."
        try:
            saved = center._commit(candidate, event, export=True)
        except Exception:
            # Recover the compatibility exports only if authoritative state never
            # advanced; otherwise retain backup and do not guess at recovery.
            if center.store.path.read_bytes() == original[center.store.path]:
                for path in paths[1:]:
                    if path.read_bytes() != original[path]:
                        atomic_write(path, original[path])
            raise
        check = center.snapshot()
        if check['revision'] != saved['revision']:
            raise RuntimeError('Unexpected revision after controller save; inspect backup.')
        for row in check['project']['rows']:
            expected = next(r for r in candidate['project']['rows'] if r['sample_key'] == row['sample_key'])
            if row != expected:
                raise RuntimeError('Unexpected row after save; inspect backup.')
        return dict(report, status='saved', new_revision=saved['revision'], backup=str(backup))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='Exact pipeline code root')
    parser.add_argument('--workspace', required=True, type=Path, help='Existing managed workspace')
    parser.add_argument('--sheet', required=True, type=Path, help='Reviewed complete calibrated sample CSV')
    parser.add_argument('--resolved', type=Path, help='Optional actual worker resolved JSON from failed log')
    parser.add_argument('--apply', action='store_true', help='Save only after preview and confirmation')
    parser.add_argument('--revision', type=int, help='Revision printed by preview, required with --apply')
    a = parser.parse_args(argv)
    if a.apply and a.revision is None:
        parser.error('--apply requires --revision from preview')
    root = a.root.expanduser().resolve()
    if not (root/'vhd'/'center'/'terminal.py').is_file():
        parser.error('Expected the v5.1 terminal-handoff checkout.')
    sys.path.insert(0, str(root))
    import vhd
    if vhd.__version__ != '0.5.1rc1' or not Path(vhd.__file__).resolve().is_relative_to(root):
        raise RuntimeError('Wrong pipeline checkout or version.')
    from vhd.center import ProjectCenter
    center = ProjectCenter.open(a.workspace)
    sheet = a.sheet.expanduser().resolve()
    if not a.apply:
        _, _, report = prepare(center, center.snapshot(), sheet, resolved=a.resolved)
        print(json.dumps(report, indent=2, allow_nan=False))
        print('PREVIEW ONLY: no workspace or scientific data changed.')
        return 0
    if not sys.stdin.isatty():
        raise RuntimeError('Use an interactive approved terminal for explicit confirmation.')
    _, _, report = prepare(center, center.snapshot(), sheet, resolved=a.resolved)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report['revision'] != a.revision:
        raise RuntimeError('Stale revision; rerun preview.')
    if not report['changes']:
        print('All MPP values already match. No save or computation needed.')
        return 0
    print('Confirm these reviewed calibrations belong to the exact segmentation images, and all conflicting readers/workers are stopped on both hosts.')
    if input('Type APPLY to save, or Enter to cancel: ').strip() != 'APPLY':
        print('Cancelled; no changes.'); return 0
    result = apply_pending(center, sheet, revision=a.revision, resolved=a.resolved, confirmed=True)
    print(json.dumps(result, indent=2, allow_nan=False))
    print('No ingestion started. Request a fresh terminal plan and use its new revision.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'BLOCKED: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
