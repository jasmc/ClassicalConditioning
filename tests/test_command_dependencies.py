"""Inspect local imports without importing any producer. See script-lifecycle.md."""
import ast
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {'.py', '.ps1', '.cjs', '.js', '.mjs', '.r', '.html'}


def module(path):
    return '.'.join(path.with_suffix('').parts).removesuffix('.__init__')


def import_nodes(node, bindings):
    """Track direct import aliases in source order without leaking function locals."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        bindings = bindings.copy()
    if isinstance(node, ast.arg):
        bindings[node.arg] = ''
    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        bindings[node.id] = ''
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            if isinstance(node, ast.Import):
                root = alias.name.split('.')[0]
                bindings[alias.asname or root] = alias.name if alias.asname else root
            else:
                bindings[alias.asname or alias.name] = (
                    '' if node.level else f'{node.module}.{alias.name}')
        yield node, None
    elif isinstance(node, ast.Call):
        func = node.func
        attrs = []
        while isinstance(func, ast.Attribute):
            attrs.append(func.attr)
            func = func.value
        if isinstance(func, ast.Name):
            name = '.'.join([bindings.get(func.id, func.id), *reversed(attrs)])
            if name in ('importlib.import_module', 'importlib.util.spec_from_file_location',
                        'builtins.__import__', 'import_module', 'spec_from_file_location', '__import__'):
                yield node, name.split('.')[-1]
    for child in ast.iter_child_nodes(node):
        yield from import_nodes(child, bindings)


def argument(call, position, keyword):
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def dynamic_module(call, loader, package):
    if loader == 'spec_from_file_location':
        path = argument(call, 1, 'location')
        parts = []
        while isinstance(path, ast.BinOp) and isinstance(path.op, ast.Div):
            if not isinstance(path.right, ast.Constant) or not isinstance(path.right.value, str):
                return
            parts.append(path.right.value)
            path = path.left
        if isinstance(path, ast.Call) and isinstance(path.func, ast.Name) and path.func.id == 'Path':
            for part in reversed(path.args):
                if not isinstance(part, ast.Constant) or not isinstance(part.value, str):
                    return
                parts.append(part.value)
        elif isinstance(path, ast.Constant) and isinstance(path.value, str):
            parts.append(path.value)
        relative = '/'.join(reversed(parts)).replace('\\', '/')
        if relative.endswith('.py') and relative.startswith(('scripts/', 'src/classical_conditioning/')):
            return module(Path(relative.removeprefix('src/')))
        return

    name = argument(call, 0, 'name')
    if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
        return
    if loader == '__import__':
        level = argument(call, 4, 'level')
        if level is None:
            return name.value
        if isinstance(level, ast.Constant) and isinstance(level.value, int) and level.value >= 0:
            return resolve_name('.' * level.value + name.value, package)
        return
    if not name.value.startswith('.'):
        return name.value
    anchor = argument(call, 1, 'package')
    if isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
        return resolve_name(name.value, anchor.value)
    if isinstance(anchor, ast.Name) and anchor.id == '__package__':
        return resolve_name(name.value, package)


def imports(tree, package, known, namespaces=()):
    """Include nested imports and literal dynamic imports. Ignore external packages."""
    def local(name):
        if name.split('.')[0] in ('scripts', 'classical_conditioning'):
            if name not in known:
                raise ValueError(f'{package}: unresolved local module {name}')
            yield name

    for node, loader in import_nodes(tree, {}):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield from local(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name('.' * node.level + (node.module or ''), package)
            yield from local(base)
            for alias in node.names:
                child = base + '.' + alias.name
                if child in known or base in namespaces or base == 'scripts' or (
                        base.startswith('scripts.') and not node.module):
                    yield from local(child)
        else:
            target = dynamic_module(node, loader, package)
            if target:
                yield from local(target)


def _script_constants(tree):
    """Keep only simple module assignments with no competing binding in any scope."""
    if not isinstance(tree, ast.Module):
        return {}
    candidates = {
        stmt.targets[0].id: stmt
        for stmt in tree.body
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id.isupper()
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            if node.id in candidates and node is not candidates[node.id].targets[0]:
                candidates.pop(node.id)
        elif isinstance(node, ast.arg):
            candidates.pop(node.arg, None)
        elif isinstance(node, ast.alias):
            if node.name == '*':
                return {}
            candidates.pop(node.asname or node.name.split('.')[0], None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            candidates.pop(node.name, None)
        elif isinstance(node, ast.MatchMapping):
            candidates.pop(node.rest, None)
    return candidates


def _python_commands(tree):
    """Yield module names or script paths from argv, including lists built before run()."""
    constants = None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 2:
            continue
        interpreter, target = node.elts[:2]
        if not (isinstance(interpreter, ast.Attribute) and interpreter.attr == 'executable'
                and isinstance(interpreter.value, ast.Name) and interpreter.value.id == 'sys'):
            continue
        if isinstance(target, ast.Constant) and target.value == '-m':
            if (len(node.elts) >= 3 and isinstance(node.elts[2], ast.Constant)
                    and isinstance(node.elts[2].value, str)):
                yield node.elts[2].value
            continue
        if (isinstance(target, ast.Call) and isinstance(target.func, ast.Name)
                and target.func.id == 'str' and len(target.args) == 1 and not target.keywords):
            target = target.args[0]
        if isinstance(target, ast.Name) and target.id.isupper():
            if constants is None:
                constants = _script_constants(tree)
            assignment = constants.get(target.id)
            if assignment is None or assignment.lineno >= target.lineno:
                continue
            target = assignment.value
        parts = []
        while isinstance(target, ast.BinOp) and isinstance(target.op, ast.Div):
            parts.append(target.right)
            target = target.left
        if not parts:
            parts.append(target)
        elif not isinstance(target, ast.Name) or target.id not in {'ROOT', 'REPO', 'REPO_ROOT'}:
            continue
        if not all(isinstance(part, ast.Constant) and isinstance(part.value, str) for part in parts):
            continue
        path = Path(*(part.value.replace('\\', '/') for part in reversed(parts)))
        if (path.suffix == '.py' and path.parts[0] in {'scripts', 'src', 'tests'}
                and '..' not in path.parts and ':' not in str(path)):
            yield path


def module_commands(tree):
    """Literal module names in Python -m command lines."""
    yield from (target for target in _python_commands(tree) if isinstance(target, str))


@lru_cache(maxsize=1)
def _inventory():
    files = {}
    for folder in ('scripts', 'src/classical_conditioning', 'tests'):
        for path in (ROOT / folder).rglob('*'):
            if path.suffix.lower() in SUFFIXES and path.is_file():
                files[path.relative_to(ROOT)] = path
    names = {module(p.relative_to('src') if p.parts[0] == 'src' else p): p
             for p in files if p.suffix == '.py'}
    known = set(names)
    for name in names:
        while '.' in name:
            name = name.rpartition('.')[0]
            known.add(name)
    namespaces = known - names.keys()
    graph, commands, scripts = {}, {}, {}
    for name, path in names.items():
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        tree = ast.parse(files[path].read_text(encoding='utf-8-sig'), filename=str(path))
        edges = set(imports(tree, package, known, namespaces))
        if path.name == '__init__.py':
            edges.discard(name)
        graph[path] = {names[e] for e in edges if e in names}
        targets = set(_python_commands(tree))
        commands[path] = {names[e] for e in targets if e in names}
        scripts[path] = {p for p in targets if p in files}
    return files, graph, commands, scripts


def command_inventory():
    files, graph, modules, scripts = _inventory()
    return files, graph, {p: modules[p] | scripts[p] for p in modules}


def inventory():
    """Keep process boundaries out of the import graph."""
    return _inventory()[:2]


DELAY_DYNAMICS = Path('scripts/paper/figure_03/delay_dynamics')


def delay_dependencies(path):
    """Inspect local stage imports and direct Python snapshots without running common.py."""
    files, graph = inventory()
    tree = ast.parse(files[path].read_text(encoding='utf-8-sig'))
    stars = {'.' * node.level + (node.module or '') for node in ast.walk(tree)
             if isinstance(node, ast.ImportFrom) and any(a.name == '*' for a in node.names)}
    modules = {p.stem for p in postorder(graph, path, set()) if p.parent == DELAY_DYNAMICS}
    # common.stage always adds __init__ and common before the explicit source list.
    snapshots = [{'__init__', 'common', *ast.literal_eval(node.args[1])}
                 for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == 'stage']
    return stars, modules, snapshots


def describe(query):
    files, graph, commands, scripts = _inventory()
    target = Path(query)
    if target not in files:
        raise SystemExit(f'Unknown repository path {query}')
    readers = {p for p in graph if target in graph[p]}
    print('Local Python dependencies', *sorted(graph.get(target, ())), sep='\n  ')
    print('Python readers', *sorted(readers), sep='\n  ')
    print('Possible Python -m targets', *sorted(commands.get(target, ())), sep='\n  ')
    print('Possible Python -m callers', *sorted(p for p in commands if target in commands[p]), sep='\n  ')
    print('Possible Python script targets', *sorted(scripts.get(target, ())), sep='\n  ')
    print('Possible Python script callers', *sorted(p for p in scripts if target in scripts[p]), sep='\n  ')
    if target.parent == DELAY_DYNAMICS and target.suffix == '.py':
        stars, modules, snapshots = delay_dependencies(target)
        print('Wildcard imports', *sorted(stars), sep='\n  ')
        for snapshot in snapshots:
            print('Local modules outside direct stage snapshot', *sorted(modules - snapshot), sep='\n  ')
    # Include syntax outside Python and path-built commands as leads only.
    body = files[target].read_text(encoding='utf-8-sig')
    others = sorted(files.keys() - {target})
    print('Possible file readers', *(p for p in others if target.name in
                                     files[p].read_text(encoding='utf-8-sig')), sep='\n  ')
    print('Possible file dependencies', *(p for p in others if p.name in body), sep='\n  ')


def postorder(graph, start, seen):
    """Finish each reachable node once, without recursion on long import chains."""
    seen.add(start)
    stack = [(start, iter(graph[start]))]
    while stack:
        node, children = stack[-1]
        for child in children:
            if child not in seen:
                seen.add(child)
                stack.append((child, iter(graph[child])))
                break
        else:
            stack.pop()
            yield node


def cyclic_edges(graph):
    """Kosaraju's two passes identify all edges inside strongly connected components."""
    reverse = {node: [] for node in graph}
    for source, targets in graph.items():
        for target in targets:
            reverse[target].append(source)

    seen = set()
    order = []
    for node in graph:
        if node not in seen:
            order.extend(postorder(graph, node, seen))

    seen.clear()
    for root in reversed(order):
        if root not in seen:
            component = set(postorder(reverse, root, seen))
            for source in component:
                for target in graph[source]:
                    if target in component:
                        yield source, target


class DependencyChecks(unittest.TestCase):
    def test_literal_module_commands_are_distinct_from_imports(self):
        tree = ast.parse("""
cmd = [sys.executable, '-m', 'scripts.worker', arg]
run((sys.executable, '-m', 'scripts.second'))
run([sys.executable, '-c', 'scripts.invalid'])
run([sys.executable, '-m', computed])
run([other.executable, '-m', 'scripts.other'])
""")
        self.assertCountEqual(module_commands(tree), ['scripts.worker', 'scripts.second'])
        self.assertEqual(list(imports(tree, 'scripts', set())), [])

    def test_literal_script_commands_require_an_unambiguous_path(self):
        tree = ast.parse(r"""
args = [sys.executable, str(ROOT / 'scripts/first.py'), '--check']
run((sys.executable, REPO_ROOT / 'scripts' / 'nested/second.py'))
run([sys.executable, r'scripts\third.py'])
run([sys.executable, '-m', 'scripts.module'])
run([sys.executable, '-c', 'scripts/code.py'])
run([sys.executable, str(ROOT / 'scripts' / name)])
run([sys.executable, str(archive / 'scripts/other.py')])
run([sys.executable, 'scripts/../outside.py'])
run([other.executable, 'scripts/foreign.py'])
""")
        self.assertCountEqual(_python_commands(tree), [
            Path('scripts/first.py'), Path('scripts/nested/second.py'), Path('scripts/third.py'),
            'scripts.module',
        ])
        self.assertEqual(list(module_commands(tree)), ['scripts.module'])
        self.assertEqual(list(imports(tree, 'scripts', set())), [])

    def test_module_script_constant_is_a_process_lead_only(self):
        tree = ast.parse("""
BUILDER = REPO_ROOT / 'scripts' / 'nested/build.py'
def render():
    subprocess.run([sys.executable, str(BUILDER), '--output', target])
""")
        self.assertEqual(list(_python_commands(tree)), [Path('scripts/nested/build.py')])
        self.assertEqual(list(module_commands(tree)), [])
        self.assertEqual(list(imports(tree, 'scripts', set())), [])

    def test_ambiguous_and_computed_launchers_are_not_resolved(self):
        declaration = "BUILDER = ROOT / 'scripts/build.py'\n"
        launch = "run([sys.executable, str(BUILDER)])\n"
        for source in (
            launch + declaration,
            declaration + "BUILDER = choose()\n" + launch,
            declaration + "def render(BUILDER):\n    " + launch,
            declaration + "from external import other as BUILDER\n" + launch,
            declaration + "from external import *\n" + launch,
            declaration + "for BUILDER in tools:\n    " + launch,
            declaration + "match options:\n    case {'script': BUILDER}:\n        " + launch,
            declaration + "del BUILDER\n" + launch,
            "BUILDER = ROOT / 'scripts' / runtime_name\n" + launch,
            "BUILDER = temp / 'scripts/build.py'\n" + launch,
            "BUILDER = ROOT / 'scripts/../outside.py'\n" + launch,
        ):
            with self.subTest(source=source):
                self.assertEqual(list(_python_commands(ast.parse(source))), [])

    def test_script_launchers_are_visible_without_import_edges(self):
        _, graph, commands = command_inventory()
        for caller, script in [
            ('test_figure_freeze.py', 'scripts/freeze_figure.py'),
            ('test_figure1_panel_b.py', 'scripts/paper/figure_01/panel_b/build_protocol.py'),
            ('test_figure1_panel_c.py', 'scripts/paper/figure_01/panel_c/build_session.py'),
        ]:
            path = Path('tests') / caller
            self.assertIn(Path(script), commands[path])
            self.assertNotIn(Path(script), graph[path])

    def test_legacy_worker_is_visible_across_process_boundaries(self):
        _, graph, commands = command_inventory()
        folder = Path('src/classical_conditioning/analysis')
        worker = folder / 'legacy_learner_worker.py'
        atlas = folder / 'review/individual_atlas.py'
        comparison = folder / 'legacy_learners.py'
        self.assertIn(worker, commands[atlas])
        self.assertNotIn(worker, graph[atlas])
        # The comparison also imports the worker's SCRIPTS table.
        self.assertIn(worker, commands[comparison])
        self.assertIn(worker, graph[comparison])

    def test_only_directed_edges_inside_cycles_are_reported(self):
        graph = {
            'entry': {'a', 'b'}, 'a': {'b', 'c'}, 'b': {'c'}, 'c': {'a', 'd'},
            'd': {'e'}, 'e': {'d', 'exit'}, 'exit': set(),
            'self': {'self'}, 'isolated': set(),
        }
        self.assertCountEqual(cyclic_edges(graph), [
            ('a', 'b'), ('a', 'c'), ('b', 'c'), ('c', 'a'),
            ('d', 'e'), ('e', 'd'), ('self', 'self'),
        ])

    def test_deep_acyclic_chain_and_back_edge(self):
        end = 5000
        graph = {i: {i + 1} for i in range(end)}
        graph[end] = set()
        self.assertEqual(list(cyclic_edges(graph)), [])
        graph[end].add(0)
        self.assertCountEqual(cyclic_edges(graph), [(i, (i + 1) % (end + 1)) for i in graph])

    def assert_mutual_imports(self, first, second):
        sources = {'scripts.a': first, 'scripts.b': second}
        names = set(sources) | {'scripts'}
        graph = {name: set(imports(ast.parse(source), 'scripts', names)) - {'scripts'}
                 for name, source in sources.items()}
        self.assertCountEqual(cyclic_edges(graph), [('scripts.a', 'scripts.b'), ('scripts.b', 'scripts.a')])

    def test_aliased_dynamic_loaders_resolve_literal_arguments(self):
        tree = ast.parse("""
import importlib as lib
from importlib import import_module as load
from importlib.util import spec_from_file_location as spec
from builtins import __import__ as builtin
lib.import_module(name='scripts.one')
load(package='scripts.other', name='.two')
load('..three', package=__package__)
builtin(name='four', globals=globals(), level=1)
spec(name='five', location=ROOT / 'scripts' / 'five.py')
def nested():
    import importlib.util as tools
    tools.spec_from_file_location('six', location=Path('src/classical_conditioning/six.py'))
""")
        expected = ['scripts.one', 'scripts.other.two', 'scripts.three', 'scripts.here.four',
                    'scripts.five', 'classical_conditioning.six']
        self.assertEqual(list(imports(tree, 'scripts.here', set(expected))), expected)

    def test_unrelated_and_unresolved_loader_calls_do_not_invent_edges(self):
        tree = ast.parse("""
from importlib import import_module as load
load(name=runtime_name)
load('.unknown', package=runtime_package)
load('outside.module')
client.import_module('scripts.unrelated')
def shadow(load):
    load('scripts.shadowed')
def other():
    from another import import_module as load
    load('scripts.unrelated')
load(name='scripts.real')
""")
        self.assertEqual(list(imports(tree, 'scripts.here', {'scripts.real'})), ['scripts.real'])

    def test_aliased_loader_reports_missing_modules_and_cycles(self):
        names = {'scripts.a', 'scripts.b'}
        prefix = 'from importlib import import_module as load\n'
        with self.assertRaisesRegex(ValueError, 'scripts.missing'):
            list(imports(ast.parse(prefix + "load(name='.missing', package=__package__)"), 'scripts', names))
        self.assert_mutual_imports(prefix + "load(name='.b', package=__package__)",
                                   prefix + "load(name='scripts.a')")

    def test_delay_dynamics_dependencies_are_visible_without_importing_stages(self):
        folder = DELAY_DYNAMICS
        _, graph = inventory()
        for reader, source in [('verification', 'audit'), ('audit', 'forecast'),
                               ('forecast', 'models'), ('models', 'common')]:
            self.assertIn(folder / (source + '.py'), graph[folder / (reader + '.py')])

    def test_delay_dynamics_wildcards_and_stage_sources(self):
        # Existing studies bind these exact modules. Allow wildcard removal only.
        readers = {
            '.common': {'calibration', 'extract', 'models', 'support'},
            '.models': {'comparison', 'forecast', 'simulation', 'trajectory'},
            '.comparison': {'robustness'}, '.forecast': {'audit'},
            '.audit': {'atlas', 'verification'},
        }
        _, graph = inventory()
        for path in sorted(p for p in graph if p.parent == DELAY_DYNAMICS):
            with self.subTest(module=path.stem):
                stars, modules, snapshots = delay_dependencies(path)
                for source in stars:
                    self.assertIn(path.stem, readers.get(source, set()))
                if path.stem not in {'__init__', 'common', 'models'}:
                    self.assertTrue(snapshots)
                for snapshot in snapshots:
                    if path.stem == 'verification':
                        # The verifier checks audit/manifest.json and its source copies.
                        _, _, (audit,) = delay_dependencies(DELAY_DYNAMICS / 'audit.py')
                        snapshot = snapshot | audit
                    self.assertEqual(modules - snapshot, set())

    def test_analysis_readers_have_no_import_path_to_export_or_runner(self):
        _, graph = inventory()
        package = Path('src/classical_conditioning')
        analysis = package / 'analysis'
        for module in ('trial_outcomes', 'temporal_profiles', 'metric_comparison',
                       'candidate_verification'):
            with self.subTest(module=module):
                reachable = set(postorder(graph, analysis / (module + '.py'), set()))
                self.assertNotIn(package / 'config/export.py', reachable)
                self.assertNotIn(analysis / 'candidate_runner.py', reachable)

    def test_analysis_startup_keeps_export_and_runner_lazy(self):
        # A fresh interpreter also executes package initializers and their
        # re-exports. These implicit imports are outside the static graph.
        probe = """
import sys
sys.path.insert(0, 'src')
from classical_conditioning.analysis import (
    trial_outcomes, temporal_profiles, metric_comparison, candidate_verification,
)
for name in ('classical_conditioning.config.export',
             'classical_conditioning.analysis.candidate_runner'):
    if name in sys.modules:
        raise AssertionError(name)
"""
        subprocess.run([sys.executable, '-B', '-c', probe], cwd=ROOT, check=True)

    def test_panel_g_calibration_is_independent_of_reporting(self):
        _, graph = inventory()
        folder = Path('src/classical_conditioning/analysis/inference')
        reports = {folder / f'panel_g_{name}.py' for name in
                   ('review_extensions', 'followup_report', 'run')}
        for module in ('marginal', 'hyperparameters', 'simulation'):
            with self.subTest(module=module):
                reachable = set(postorder(graph, folder / f'panel_g_{module}.py', set()))
                self.assertFalse(reports & reachable)

    def test_import_graph_is_acyclic_including_deferred_imports(self):
        self.assertEqual(list(cyclic_edges(inventory()[1])), [])

    def test_cycle_is_detected_through_relative_reader(self):
        self.assert_mutual_imports('from . import b', 'import scripts.a')

    def test_relative_dynamic_and_missing_imports(self):
        names = {'scripts.a', 'scripts.a.b', 'scripts.a.c', 'scripts.x', 'scripts.y'}
        tree = ast.parse("""from . import b as helper
from .c import *
from ..x import run
importlib.import_module('scripts.y')
importlib.util.spec_from_file_location('b', ROOT / 'scripts/a/b.py')
""")
        self.assertEqual(list(imports(tree, 'scripts.a', names)),
                         ['scripts.a', 'scripts.a.b', 'scripts.a.c', 'scripts.x', 'scripts.y', 'scripts.a.b'])
        with self.assertRaisesRegex(ValueError, 'missing'):
            list(imports(ast.parse('from . import missing'), 'scripts.a', names))
        with self.assertRaisesRegex(ValueError, 'missing'):
            list(imports(ast.parse('from scripts.a import missing'), 'scripts.a', names, {'scripts.a'}))

    def test_package_boundary(self):
        _, graph = inventory()
        reverse = {(p.as_posix(), q.as_posix()) for p, edges in graph.items()
                   for q in edges if p.parts[0] == 'src' and q.parts[0] == 'scripts'}
        self.assertEqual(reverse, set())

    def test_catalogue_includes_non_python_tools(self):
        body = (ROOT / 'scripts/README.md').read_text(encoding='utf-8')
        missing = sorted(
            path.as_posix() for path in inventory()[0]
            if path.parts[0] == 'scripts' and f"]({path.relative_to('scripts').as_posix()})" not in body
        )
        self.assertFalse(missing, 'Missing links in scripts/README.md\n' + '\n'.join(missing))


if __name__ == '__main__':
    describe(sys.argv[1])
