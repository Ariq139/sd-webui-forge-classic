"""Repository restructuring audit (R9).

Checks, without launching the application:
  * every Python file compiles;
  * legacy flat import paths resolve to the *same module object* as their
    canonical fork-subsystem paths (backend / modules / modules_forge aliases);
  * no alias legacy name is shadowed by a physical file/module path;
  * static internal import statements resolve to a known module/alias;
  * flat-root module counts for the hybrid layout.

Usage:
    python tools/maintenance/audit_imports.py [--strict-imports]

Import failures during the identity check are reported as warnings unless
``--strict-imports`` is given (some modules need the full application
environment). Identity mismatches, shadowed aliases and syntax errors always
fail the audit; unresolved static imports are reported as warnings because a
few are pre-existing optional/delayed imports.
"""
import argparse
import ast
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PACKAGES = ROOT / 'modules_forge' / 'packages'
if PACKAGES.is_dir() and str(PACKAGES) not in sys.path:
    sys.path.insert(0, str(PACKAGES))

SKIP_DIRS = {'.git', '__pycache__'}


def iter_py(base):
    for path in sorted(base.rglob('*.py')):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        yield path


def check_syntax():
    errors = []
    count = 0
    for path in iter_py(ROOT):
        count += 1
        try:
            compile(path.read_bytes(), str(path), 'exec')
        except SyntaxError as error:
            errors.append(f'{path.relative_to(ROOT)}:{error.lineno}: {error.msg}')
    return count, errors


def load_aliases(package_name):
    package = importlib.import_module(package_name)
    return dict(getattr(package, 'ALIASES', {}) or {})


def check_identities(strict):
    failures = []
    warnings = []
    checked = 0
    for package_name in ('backend', 'modules', 'modules_forge'):
        try:
            aliases = load_aliases(package_name)
        except Exception as error:
            warnings.append(f'{package_name}: alias table unavailable ({error!r})')
            continue
        for legacy, canonical in sorted(aliases.items()):
            # Canonical first: internal code imports canonical paths, and a
            # few legacy modules only import cleanly inside the full
            # application initialization order (pre-existing cycles). If the
            # canonical attempt fails on such a cycle but the legacy retry
            # succeeds with warmed dependencies, report a warning instead of
            # an identity mismatch.
            new_mod = old_mod = None
            try:
                new_mod = importlib.import_module(canonical)
            except Exception as error:
                (failures if strict else warnings).append(
                    f'{canonical}: canonical import failed ({error!r})')
            try:
                old_mod = importlib.import_module(legacy)
            except Exception as error:
                (failures if strict else warnings).append(
                    f'{legacy}: legacy import failed ({error!r})')
            if old_mod is None or new_mod is None:
                continue
            checked += 1
            if old_mod is not new_mod:
                failures.append(f'{legacy} is not {canonical} (different module objects)')
    return checked, failures, warnings


def check_shadowing():
    """Alias names must not coexist with a physical module/package path."""
    failures = []
    for package_name in ('backend', 'modules', 'modules_forge'):
        try:
            aliases = load_aliases(package_name)
        except Exception:
            continue
        for legacy in sorted(aliases):
            base = ROOT.joinpath(*legacy.split('.'))
            if base.with_suffix('.py').exists() or base.is_dir():
                failures.append(f'{legacy}: physical legacy path shadows/aliases the same name')
    return failures


def check_static_imports():
    known = set()
    for base in ('backend', 'modules', 'modules_forge'):
        root_path = ROOT / base
        if not root_path.exists():
            continue
        for path in root_path.rglob('*.py'):
            if '__pycache__' in path.parts:
                continue
            parts = list(path.relative_to(ROOT).with_suffix('').parts)
            if parts[-1] == '__init__':
                parts = parts[:-1]
            known.add('.'.join(parts))
            for i in range(1, len(parts)):
                known.add('.'.join(parts[:i]))
    for package_name in ('backend', 'modules', 'modules_forge'):
        try:
            known.update(load_aliases(package_name))
        except Exception:
            pass
    checked = 0
    unresolved = []
    for path in iter_py(ROOT):
        rel = path.relative_to(ROOT)
        if rel.parts[:2] in (('modules_forge', 'packages'), ('extensions-builtin', 'forge_legacy_preprocessors')):
            continue
        try:
            tree = ast.parse(path.read_text(encoding='utf-8'))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                if not name.startswith(('backend.', 'modules.', 'modules_forge.')):
                    continue
                checked += 1
                if name not in known and not any(item.startswith(name + '.') for item in known):
                    unresolved.append(f'{rel.as_posix()}:{node.lineno}: {name}')
    return checked, unresolved


def root_counts():
    result = {}
    for name in ('backend', 'modules', 'modules_forge'):
        result[name] = len([p for p in (ROOT / name).glob('*.py')])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-imports', action='store_true',
                        help='treat per-module import failures as audit failures')
    args = parser.parse_args()
    count, syntax_errors = check_syntax()
    print(f'syntax: {count} files, {len(syntax_errors)} error(s)')
    for error in syntax_errors[:25]:
        print(f'  SYNTAX {error}')
    checked, failures, warnings = check_identities(args.strict_imports)
    print(f'alias identity: {checked} pair(s) checked, {len(failures)} mismatch(es)/failure(s), {len(warnings)} warning(s)')
    for failure in failures[:25]:
        print(f'  FAIL {failure}')
    for warning in warnings[:25]:
        print(f'  WARN {warning}')
    shadow = check_shadowing()
    print(f'alias shadowing: {len(shadow)} conflict(s)')
    for failure in shadow[:25]:
        print(f'  FAIL {failure}')
    static_checked, unresolved = check_static_imports()
    print(f'static internal imports: {static_checked} checked, {len(unresolved)} unresolved warning(s)')
    for item in unresolved[:10]:
        print(f'  WARN {item}')
    print(f'flat root python files: {root_counts()}')
    if syntax_errors or failures or shadow:
        print('AUDIT FAILED')
        return 1
    print('AUDIT PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
