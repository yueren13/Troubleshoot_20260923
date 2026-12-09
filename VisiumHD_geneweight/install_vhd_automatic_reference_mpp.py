#!/usr/bin/env python3
"""Permanent automatic reference-MPP fallback for patched VisiumHD v5.1.

Place next to the pipeline notebook (or use --root PATH), run once while no
workers are active, then restart the notebook kernel and use normal Project
Center. No workspace path, sample ID, count matrices, or project files needed.
Requires the December 8 Reference MPP patch already installed.

The installer locates the audited ingestion branch structurally, preserves its
existing reference validation/provenance, backs up io.py, and changes only io.py.
It does not import the pipeline, SciPy, Scanpy, or TIFF libraries during install.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import textwrap
import tokenize

PATCH = 'VHD_AUTO_REFERENCE_MPP_20261208_R1'
HELPER = '_vhd_auto_reference_mpp_spec_20261208'
MODE = 'spaceranger_reference'

# Deliberately reuse the installed image_info and reference_image_info paths.
# Never infer MPP from objective power, fabricate a default, or replace an
# explicit image calibration. Only the known missing-MPP exception qualifies.
HELPER_SOURCE = '''
# VHD_AUTO_REFERENCE_MPP_20261208_R1: automatic fallback for legacy/new rows.
def _vhd_auto_reference_mpp_spec_20261208(spec, image_reader):
    mode = spec.get('image_mpp_mode')
    if mode is not None and str(mode).strip():
        return spec  # Existing explicit mode remains authoritative.
    override = spec.get('image_mpp_override')
    if override is not None:
        if isinstance(override, str):
            has_override = bool(override.strip())
        elif isinstance(override, (list, tuple)):
            has_override = len(override) != 0
        else:
            has_override = True  # Do not reinterpret an unknown/invalid override.
        if has_override:
            return spec
    try:
        # Header-only; use precisely the same reader and input as the ordinary
        # ingest branch. An existing valid TIFF calibration is left untouched.
        image_reader(spec['image'], override)
    except ValueError as exc:
        if 'Supply image_mpp_override=[mpp_x,mpp_y]' not in str(exc):
            raise  # Corruption/unsupported format/other errors are not fallback.
        # Copy, not mutate: the caller's project spec and saved manifest remain
        # unchanged. The existing reference branch will check physical scale,
        # identity transform, source/target dimensions, and record provenance.
        effective = dict(spec, image_mpp_mode='spaceranger_reference')
        print('VHD_AUTO_REFERENCE_MPP_20261208_R1: TIFF MPP unavailable; '
              'using validated Space Ranger reference calibration for '
              + str(spec['image']), flush=True)
        return effective
    return spec
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def call_named(node, name):
    return isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id == name
        or isinstance(node.func, ast.Attribute) and node.func.attr == name
    )


def calls_in(stmts, name):
    return [n for stmt in stmts for n in ast.walk(stmt) if call_named(n, name)]


def is_mode_read(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'get' and isinstance(node.func.value, ast.Name)
            and node.func.value.id == 'spec' and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 'image_mpp_mode') or (
                isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == 'spec' and isinstance(node.slice, ast.Constant)
                and node.slice.value == 'image_mpp_mode')


def has_mode_read(node):
    return any(is_mode_read(n) for n in ast.walk(node))


def locate_ingest_branch(tree):
    """Identify exactly the installed reference/conventional if/else.

    An unknown source version is never modified by speculative string matching.
    The explicit reference branch and its geometry/provenance are not rewritten.
    """
    ingests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'ingest']
    if len(ingests) != 1:
        raise ValueError('Expected exactly one top-level ingest() in vhd/io.py.')
    ingest = ingests[0]
    argnames = {a.arg for a in ingest.args.posonlyargs + ingest.args.args + ingest.args.kwonlyargs}
    if 'spec' not in argnames:
        raise ValueError('Expected ingest() to receive spec.')
    matches = []
    for node in ast.walk(ingest):
        if not isinstance(node, ast.If) or not node.orelse:
            continue
        refs = calls_in(node.body, 'reference_image_info')
        normals = calls_in(node.orelse, 'image_info')
        if len(refs) == 1 and len(normals) == 1 and not calls_in(node.orelse, 'reference_image_info'):
            call = normals[0]
            if (isinstance(call.func, ast.Name) and len(call.args) >= 2
                and ast.dump(call.args[0], include_attributes=False) == ast.dump(ast.parse("spec['image']", mode='eval').body, include_attributes=False)
                and ast.dump(call.args[1], include_attributes=False) == ast.dump(ast.parse("spec.get('image_mpp_override')", mode='eval').body, include_attributes=False)):
                matches.append((node, refs[0]))
    if len(matches) != 1:
        raise ValueError('Could not identify a unique patched reference-MPP if/else in ingest(). Keep the installed source unchanged.')
    branch, refcall = matches[0]
    if not any(isinstance(n, ast.Constant) and n.value == MODE for n in ast.walk(branch.test)):
        raise ValueError('The reference branch does not explicitly test spaceranger_reference; keep source unchanged.')
    if not refcall.args or not isinstance(refcall.args[0], ast.Name) or refcall.args[0].id != 'spec':
        raise ValueError('Unexpected reference_image_info() spec argument; keep source unchanged.')
    # Match either a direct mode test, or the assignment feeding that test.
    if has_mode_read(branch.test):
        return branch
    names = {n.id for n in ast.walk(branch.test) if isinstance(n, ast.Name)}
    candidates = []
    # Only insert before an assignment in the same statement list as the
    # calibration branch, ensuring no speculative changes in unrelated scopes.
    parents = []
    for n in ast.walk(ingest):
        for _, value in ast.iter_fields(n):
            if isinstance(value, list) and any(x is branch for x in value):
                parents.append(value)
    if len(parents) != 1:
        raise ValueError('Cannot locate the calibration branch statement list.')
    siblings = parents[0]
    for node in siblings[:siblings.index(branch)]:
        if isinstance(node, ast.Assign) and has_mode_read(node.value):
            target_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and node.value is not None and has_mode_read(node.value):
            target_names = {node.target.id} if isinstance(node.target, ast.Name) else set()
        else:
            continue
        if names & target_names:
            candidates.append(node)
    if len(candidates) != 1:
        raise ValueError('Cannot uniquely locate the image_mpp_mode assignment that controls the reference branch.')
    return candidates[0]


def transform(source, filename='vhd/io.py'):
    tree = ast.parse(source, filename=filename)
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == HELPER]
    if PATCH in source or helpers:
        # An exact idempotence check: verify the expected helper and one call
        # are present. Never silently accept a partly applied patch.
        expected = ast.parse(HELPER_SOURCE).body[0]
        if len(helpers) != 1 or ast.dump(helpers[0], include_attributes=False) != ast.dump(expected, include_attributes=False):
            raise ValueError('Existing auto-MPP marker/helper is inconsistent; no file changed.')
        use = [n for n in ast.walk(tree) if call_named(n, HELPER)]
        if len(use) != 1:
            raise ValueError('Existing auto-MPP helper call is missing/duplicated; no file changed.')
        compile(source, filename, 'exec')
        return source, False
    anchor = locate_ingest_branch(tree)
    lines = source.splitlines(keepends=True)
    line = lines[anchor.lineno - 1]
    indent = line[:len(line) - len(line.lstrip(' \t'))]
    # Require a normal statement boundary, not a semicolon/inline statement.
    if len(indent.encode('utf-8')) != anchor.col_offset:
        raise ValueError('Unsupported inline calibration statement; no file changed.')
    # Import locally at the known calibration site to avoid import ordering
    # assumptions. This is the same reader as the original conventional branch.
    injection = (
        f'{indent}# {PATCH}: resolve legacy rows before choosing calibration mode.\n'
        f'{indent}from .images import image_info as _vhd_auto_reference_header_reader\n'
        f'{indent}spec = {HELPER}(spec, _vhd_auto_reference_header_reader)\n'
    )
    lines.insert(anchor.lineno - 1, injection)
    new = ''.join(lines).rstrip('\n') + '\n\n' + HELPER_SOURCE.lstrip('\n')
    compile(new, filename, 'exec')
    after = ast.parse(new, filename=filename)
    # Recheck that the original production branches are still identifiable.
    locate_ingest_branch(after)
    return new, True


def self_test():
    """Small in-memory regression tests; no real data or environment imports."""
    import contextlib
    import io
    import types
    import builtins
    fixture = '''from .images import image_info

def reference_image_info(spec, scales, image_reader):
    if spec.get('bad_geometry'):
        raise ValueError('Reference geometry mismatch')
    return {'mpp': [scales, scales]}, {'mode': spec['image_mpp_mode']}

def ingest(cfg, spec):
    sr = {'scales': cfg}
    mode = str(spec.get('image_mpp_mode', '') or '').strip()
    if mode == 'spaceranger_reference':
        info, calibration = reference_image_info(spec, sr['scales'], image_reader=image_info)
    else:
        info = image_info(spec['image'], spec.get('image_mpp_override'))
        calibration = {'mode': 'ordinary'}
    return info, calibration
'''
    direct = fixture.replace("    mode = str(spec.get('image_mpp_mode', '') or '').strip()\n    if mode == 'spaceranger_reference':", "    if spec.get('image_mpp_mode') == 'spaceranger_reference':")
    def fake_reader(image, override):
        if override is not None and override != []:
            return {'mpp': list(override)}
        if image == 'valid.tif':
            return {'mpp': [.5, .5]}
        if image == 'corrupt.tif':
            raise ValueError('Unexpected broken TIFF')
        raise ValueError('Supply image_mpp_override=[mpp_x,mpp_y]; do not guess from objective power.')
    mod = types.SimpleNamespace(image_info=fake_reader)
    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'images' and level == 1:
            return mod
        return builtins.__import__(name, globals, locals, fromlist, level)
    for src in (fixture, direct):
        patched, changed = transform(src)
        assert changed and transform(patched) == (patched, False)
        env = {'__builtins__': dict(vars(builtins), __import__=fake_import), '__name__': 'vhd.io', '__package__': 'vhd'}
        exec(compile(patched, '<synthetic ingest>', 'exec'), env)
        ingest = env['ingest']
        with contextlib.redirect_stdout(io.StringIO()):
            # Old blank manifest, no metadata: existing reference branch runs.
            spec = {'image': 'missing.tif'}
            assert ingest(.7794172911, spec) == ({'mpp': [.7794172911]*2}, {'mode': MODE})
            assert 'image_mpp_mode' not in spec  # no mutation of caller's spec
            # A different future sample is independently calibrated.
            assert ingest(.8168224350, {'image': 'different.tif', 'image_mpp_mode': ''})[0]['mpp'] == [.8168224350]*2
            # Explicit override, explicit mode, valid TIFF metadata preserved.
            assert ingest(.9, {'image': 'missing.tif', 'image_mpp_override': [.25, .3]})[0]['mpp'] == [.25, .3]
            assert ingest(.9, {'image': 'missing.tif', 'image_mpp_mode': MODE})[1]['mode'] == MODE
            assert ingest(.9, {'image': 'valid.tif'}) == ({'mpp': [.5,.5]}, {'mode':'ordinary'})
            # Bad geometry still rejected by installed reference branch.
            for spec, expected in [({'image':'missing.tif','bad_geometry':True}, 'Reference geometry mismatch'), ({'image':'corrupt.tif'}, 'Unexpected broken TIFF'), ({'image':'missing.tif','image_mpp_mode':'metadata'}, 'Supply image_mpp_override')]:
                try:
                    ingest(.8, spec)
                except ValueError as exc:
                    assert expected in str(exc)
                else:
                    raise AssertionError('Expected calibration error was swallowed')
    # Installer must not alter unpatched/unknown versions.
    try:
        transform('def ingest(cfg, spec):\n    return image_info(spec["image"], spec.get("image_mpp_override"))\n')
    except ValueError:
        pass
    else:
        raise AssertionError('Unpatched source was accepted')


def find_root(explicit=None):
    if explicit is not None:
        roots = [explicit.expanduser().resolve()]
    else:
        roots = []
        for base in (Path.cwd().resolve(), Path(__file__).resolve().parent):
            for p in (base, *base.parents):
                if p not in roots:
                    roots.append(p)
    valid = [p for p in roots if (p/'vhd'/'io.py').is_file() and (p/'vhd'/'reference_mpp.py').is_file() and (p/'vhd'/'images.py').is_file()]
    if len(valid) != 1:
        raise RuntimeError('Cannot uniquely locate patched pipeline root. Run with --root /path/to/VisiumHD_Pipeline_v5_1_Dual_Method_20261104. Candidates: '+str(valid))
    return valid[0]


def install(root):
    target = root/'vhd'/'io.py'
    # Never edit an unexpectedly redirected source file.
    if target.is_symlink():
        raise RuntimeError('io.py is a symlink; use the real pipeline source directory.')
    old = target.read_bytes()
    with tokenize.open(target) as f:
        source = f.read()
        encoding = f.encoding
    new, changed = transform(source, str(target))
    if not changed:
        print('ALREADY INSTALLED:', PATCH)
        print('Pipeline:', root)
        print('No files changed. Restart the normal pipeline notebook kernel if needed.')
        return
    encoded = new.encode(encoding)
    ts = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = target.with_name('io.py.before_auto_reference_mpp_'+ts+'.bak')
    # Create an exclusive backup before atomically replacing source. Do not
    # remove existing outputs, manifests, locks, or resolved project plans.
    if target.read_bytes() != old:
        raise RuntimeError('Source changed while preparing patch; no source changed.')
    with backup.open('xb') as f:
        f.write(old)
        f.flush()
        os.fsync(f.fileno())
    shutil.copystat(target, backup)
    temp = None
    try:
        fd, name = tempfile.mkstemp(prefix='.io_auto_mpp_', suffix='.tmp', dir=target.parent)
        temp = Path(name)
        with os.fdopen(fd, 'wb') as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(temp, stat.S_IMODE(target.stat().st_mode))
        if target.read_bytes() != old:
            raise RuntimeError('Source changed during install; no source changed.')
        os.replace(temp, target)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    if target.read_bytes() != encoded:
        raise RuntimeError('Unexpected installed source contents. Backup: '+str(backup))
    print('INSTALLED:', PATCH)
    print('Pipeline:', root)
    print('Updated:', target)
    print('Backup:', backup)
    print('Previous SHA256:', sha(old))
    print('Installed SHA256:', sha(encoded))
    print('Source compiled and structural checks passed. No scientific jobs launched.')
    print('Restart the normal pipeline notebook kernel, reopen your existing project, and run normal ingestion with a fresh plan.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, help='Pipeline directory containing vhd/ (not the Project Center workspace).')
    parser.add_argument('--self-test', action='store_true', help='Run synthetic regression checks only; no pipeline required.')
    args = parser.parse_args(argv)
    self_test()
    if args.self_test:
        print('PASS: synthetic calibration branch and installer regression tests.')
        return 0
    install(find_root(args.root))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'INSTALL BLOCKED: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
