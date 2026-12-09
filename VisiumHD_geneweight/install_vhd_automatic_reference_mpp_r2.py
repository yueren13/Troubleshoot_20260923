#!/usr/bin/env python3
"""Automatic reference-MPP fallback for the December 8 VisiumHD v5.1 patch.

Install once in the pipeline source directory, not the project workspace.
Run with no active workers: %run ./install_vhd_automatic_reference_mpp_r2.py
Uses the existing validated reference calibration routine, not guessed MPPs.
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

PATCH = 'VHD_AUTO_REFERENCE_MPP_20261208_R2'
MODE = 'spaceranger_reference'
MISSING = 'Supply image_mpp_override=[mpp_x,mpp_y]'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def dump(n):
    return ast.dump(n, include_attributes=False)

def named_call(n, name):
    return isinstance(n, ast.Call) and (isinstance(n.func, ast.Name) and n.func.id == name or isinstance(n.func, ast.Attribute) and n.func.attr == name)

def get_ingest(tree):
    candidates = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'ingest']
    if len(candidates) != 1:
        raise ValueError('Expected one ingest() function in vhd/io.py.')
    return candidates[0]

def mode_assignment(n):
    if not isinstance(n, ast.Assign) or len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name):
        return False
    return any(isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == 'get' and isinstance(x.func.value, ast.Name) and x.func.value.id == 'spec' and x.args and isinstance(x.args[0], ast.Constant) and x.args[0].value == 'image_mpp_mode' for x in ast.walk(n.value))

# Match the exact failing statement from the production traceback, regardless of
# whether it is inside a separate if info is None, an else, or at function level.
NORMAL = ast.parse("info = image_info(spec['image'], spec.get('image_mpp_override'))").body[0]

def locate(source, filename):
    tree = ast.parse(source, filename=filename)
    fn = get_ingest(tree)
    nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and dump(n) == dump(NORMAL)]
    if len(nodes) != 1:
        raise ValueError(f'Expected exactly one failing image_info assignment inside ingest(); found {len(nodes)}. No source changed.')
    anchor = nodes[0]
    refs = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and named_call(n.value, 'reference_image_info')]
    if len(refs) != 1:
        raise ValueError(f'Expected one existing reference_image_info assignment; found {len(refs)}. No source changed.')
    ref = refs[0]
    if len(ref.targets) != 1 or not isinstance(ref.targets[0], (ast.Tuple, ast.List)) or len(ref.targets[0].elts) != 2 or not all(isinstance(n, ast.Name) for n in ref.targets[0].elts) or ref.targets[0].elts[0].id != 'info':
        raise ValueError('Unexpected reference calibration result assignment. No source changed.')
    call = ref.value
    if len(call.args) != 2 or dump(call.args[0]) != dump(ast.parse('spec', mode='eval').body) or dump(call.args[1]) != dump(ast.parse("sr['scales']", mode='eval').body) or len(call.keywords) != 1 or call.keywords[0].arg != 'image_reader' or dump(call.keywords[0].value) != dump(ast.parse('image_info', mode='eval').body):
        raise ValueError('Unexpected reference calibration call arguments. No source changed.')
    # Reuse the actual second result variable (normally calibration), retaining
    # downstream provenance handling. If the local mode was cached, update it too.
    mode_vars = [n.targets[0].id for n in fn.body if mode_assignment(n) and n.lineno < anchor.lineno]
    if len(set(mode_vars)) > 1:
        raise ValueError('Multiple calibration mode variables; no source changed.')
    return anchor, ref.targets[0].elts[1].id, mode_vars[0] if mode_vars else None


def transform(source, filename='vhd/io.py'):
    if 'VHD_AUTO_REFERENCE_MPP_20261208_R1' in source:
        raise ValueError('R1 appears installed already; do not stack R2 on it.')
    if PATCH in source:
        # Confirm that an already patched file contains the expected guard and
        # actual fallback call, not just a marker.
        tree = ast.parse(source, filename=filename)
        fn = get_ingest(tree)
        handlers = [n for n in ast.walk(fn) if isinstance(n, ast.ExceptHandler) and n.name == '_vhd_mpp_error_r2']
        if len(handlers) != 1 or len([n for n in ast.walk(handlers[0]) if named_call(n, '_vhd_reference_image_info_r2')]) != 1:
            raise ValueError('R2 marker without expected handler. No source changed.')
        compile(source, filename, 'exec')
        return source, False
    anchor, provenance, mode_var = locate(source, filename)
    lines = source.splitlines(keepends=True)
    line = lines[anchor.lineno-1]
    indent = line[:len(line)-len(line.lstrip(' \t'))]
    if len(indent.encode('utf-8')) != anchor.col_offset:
        raise ValueError('Inline statement not supported. No source changed.')
    # Do not discard another statement on the same line or a trailing comment.
    last = lines[anchor.end_lineno-1].encode('utf-8')[anchor.end_col_offset:].decode('utf-8').strip()
    if last and not last.startswith('#'):
        raise ValueError('Unexpected trailing code on calibration statement. No source changed.')
    body = [
        f'# {PATCH}: recover missing image MPP only, using installed reference validator.',
        'try:',
        "    info = image_info(spec['image'], spec.get('image_mpp_override'))",
        'except ValueError as _vhd_mpp_error_r2:',
        "    _vhd_override_r2 = spec.get('image_mpp_override')",
        "    _vhd_override_missing_r2 = (_vhd_override_r2 is None or",
        "        (isinstance(_vhd_override_r2, str) and not _vhd_override_r2.strip()) or",
        "        (isinstance(_vhd_override_r2, (tuple, list)) and len(_vhd_override_r2) == 0))",
        "    if (str(spec.get('image_mpp_mode') or '').strip() or",
        "            not _vhd_override_missing_r2 or",
        f"            {MISSING!r} not in str(_vhd_mpp_error_r2)):",
        '        raise',
        '    from .reference_mpp import reference_image_info as _vhd_reference_image_info_r2',
        "    _vhd_ref_spec_r2 = dict(spec, image_mpp_mode='spaceranger_reference')",
        f"    info, {provenance} = _vhd_reference_image_info_r2(_vhd_ref_spec_r2, sr['scales'], image_reader=image_info)",
        # Keep the original spec intact, including for downstream cache/input
        # signatures. The reference routine records the effective calibration.
    ]
    if mode_var:
        body.append(f"    {mode_var} = 'spaceranger_reference'")
    body.append(f"    print({PATCH!r} + ': validated Space Ranger reference MPP for ' + str(spec['image']) + ': ' + str(info['mpp']), flush=True)")
    replacement = ''.join(indent+s+'\n' for s in body)
    new = ''.join(lines[:anchor.lineno-1]) + replacement + ''.join(lines[anchor.end_lineno:])
    compile(new, filename, 'exec')
    # Ensure the original explicit reference calibration still exists and the
    # ordinary reader appears once in the new handler's try block.
    fn = get_ingest(ast.parse(new, filename=filename))
    assert len([n for n in ast.walk(fn) if named_call(n, 'reference_image_info')]) == 1
    assert len([n for n in ast.walk(fn) if isinstance(n, ast.Assign) and dump(n) == dump(NORMAL)]) == 1
    assert len([n for n in ast.walk(fn) if named_call(n, '_vhd_reference_image_info_r2')]) == 1
    return new, True


def self_test():
    """Regression coverage against recovered consecutive-if code + prior shape."""
    import builtins
    import contextlib
    import io
    import types
    fixture = """from .images import image_info

def ingest(cfg, spec):
    sr = {'scales': cfg}
    info = calibration = None
    mode = spec.get('image_mpp_mode', '')
    if mode:
        from .reference_mpp import reference_image_info
        info, calibration = reference_image_info(spec, sr['scales'], image_reader=image_info)
    if info is None:
        info = image_info(spec['image'], spec.get('image_mpp_override'))
    return info, calibration, mode, spec.get('image_mpp_mode')
"""
    alternate = fixture.replace('    if info is None:\n', '    else:\n')
    multiline = fixture.replace("        info = image_info(spec['image'], spec.get('image_mpp_override'))", "        info = image_info(\n            spec['image'],\n            spec.get('image_mpp_override')\n        )")
    renamed = fixture.replace('calibration', 'calibration_provenance')
    calls = []
    def fake_reader(image, override):
        calls.append(('metadata', image))
        if override is not None and override != [] and override != '':
            if override == 'bad':
                raise ValueError(MISSING + '; do not guess from objective power.')
            return {'mpp': list(override)}
        if image == 'valid.tif':
            return {'mpp': [.5, .5]}
        if image == 'corrupt.tif':
            raise ValueError('Unexpected broken TIFF')
        raise ValueError(MISSING + '; do not guess from objective power.')
    def fake_ref(spec, scales, image_reader):
        calls.append(('reference', spec['image']))
        if spec.get('bad_geometry'):
            raise ValueError('Reference geometry mismatch')
        if spec.get('image_mpp_mode') != MODE:
            raise ValueError('Explicit unsupported mode')
        return {'mpp': [scales, scales]}, {'mode': MODE, 'source': 'scalefactors_json.json'}
    mods={'images':types.SimpleNamespace(image_info=fake_reader),'reference_mpp':types.SimpleNamespace(reference_image_info=fake_ref)}
    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 1 and name in mods:
            return mods[name]
        return builtins.__import__(name, globals, locals, fromlist, level)
    for src in (fixture, alternate, multiline, renamed):
        patched, changed = transform(src)
        assert changed and transform(patched) == (patched, False)
        env = {'__builtins__':dict(vars(builtins), __import__=fake_import), '__name__':'vhd.io','__package__':'vhd'}
        exec(compile(patched,'<synthetic ingest>','exec'),env)
        ingest = env['ingest']
        with contextlib.redirect_stdout(io.StringIO()):
            original = {'image':'missing.tif'}
            calls.clear()
            info, provenance, mode, spec_mode = ingest(.7794172911, original)
            assert info['mpp'] == [.7794172911]*2 and provenance['source'] == 'scalefactors_json.json' and mode == MODE and spec_mode is None
            assert calls == [('metadata','missing.tif'),('reference','missing.tif')]
            assert original == {'image':'missing.tif'}
            assert ingest(.816822435,{'image':'other.tif','image_mpp_mode':''})[0]['mpp'] == [.816822435]*2
            calls.clear()
            assert ingest(.9,{'image':'valid.tif'}) == ({'mpp':[.5,.5]},None,'',None)
            assert calls == [('metadata','valid.tif')]
            calls.clear()
            assert ingest(.9,{'image':'missing.tif','image_mpp_override':[.25,.3]})[0]['mpp'] == [.25,.3]
            assert calls == [('metadata','missing.tif')]
            calls.clear()
            assert ingest(.9,{'image':'missing.tif','image_mpp_mode':MODE})[1]['mode'] == MODE
            assert calls == [('reference','missing.tif')]
            for spec, expected in [({'image':'missing.tif','bad_geometry':True},'Reference geometry mismatch'),({'image':'corrupt.tif'},'Unexpected broken TIFF'),({'image':'missing.tif','image_mpp_override':'bad'},MISSING),({'image':'missing.tif','image_mpp_mode':'metadata'},'Explicit unsupported mode')]:
                try: ingest(.8,spec)
                except ValueError as exc: assert expected in str(exc), str(exc)
                else: raise AssertionError('Expected error was swallowed')
    # Unrecognized or unpatched source must remain untouched.
    try: transform('def ingest(cfg, spec):\n    info = image_info(spec["image"], spec.get("image_mpp_override"))\n')
    except ValueError: pass
    else: raise AssertionError('Unpatched source accepted')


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
        print('PASS: consecutive-if, if/else, multiline and provenance regression tests.')
        return 0
    print("PASS: built-in calibration regression tests.")
    install(find_root(args.root))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'INSTALL BLOCKED: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
