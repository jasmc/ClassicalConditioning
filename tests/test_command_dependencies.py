"""Inspect local imports without importing any producer. See script-lifecycle.md."""
import ast
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {'.py', '.ps1', '.cjs', '.js', '.mjs', '.r', '.html'}


def module(path):
    return '.'.join(path.with_suffix('').parts).removesuffix('.__init__')


def imports(tree, package, known, namespaces=()):
    """Include nested imports and literal dynamic imports. Ignore external packages."""
    def local(name):
        if name.split('.')[0] in ('scripts', 'classical_conditioning'):
            if name not in known:
                raise ValueError(f'{package}: unresolved local module {name}')
            yield name

    for node in ast.walk(tree):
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
        elif isinstance(node, ast.Call) and node.args:
            fun = getattr(node.func, 'attr', getattr(node.func, 'id', ''))
            arg = node.args[0]
            if fun in ('import_module', '__import__'):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    anchor = package
                    if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                        anchor = node.args[1].value
                    yield from local(resolve_name(arg.value, anchor))
            elif fun == 'spec_from_file_location' and len(node.args) > 1:
                for part in ast.walk(node.args[1]):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        if part.value.startswith('scripts/') and part.value.endswith('.py'):
                            yield from local(module(Path(part.value)))


@lru_cache(maxsize=1)
def inventory():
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
    graph = {}
    for name, path in names.items():
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        tree = ast.parse(files[path].read_text(encoding='utf-8-sig'), filename=str(path))
        edges = set(imports(tree, package, known, namespaces))
        if path.name == '__init__.py':
            edges.discard(name)
        graph[path] = {names[e] for e in edges if e in names}
    return files, graph


def describe(query):
    files, graph = inventory()
    target = Path(query)
    if target not in files:
        raise SystemExit(f'Unknown repository path {query}')
    readers = {p for p in graph if target in graph[p]}
    print('Local Python dependencies', *sorted(graph.get(target, ())), sep='\n  ')
    print('Python readers', *sorted(readers), sep='\n  ')
    # Include syntax outside Python and path-built commands as leads only.
    body = files[target].read_text(encoding='utf-8-sig')
    others = sorted(files.keys() - {target})
    print('Possible file readers', *(p for p in others if target.name in
                                     files[p].read_text(encoding='utf-8-sig')), sep='\n  ')
    print('Possible file dependencies', *(p for p in others if p.name in body), sep='\n  ')


def cyclic_edges(graph):
    """An edge is cyclic exactly when its target can reach its source."""
    for start in graph:
        seen = set()
        stack = list(graph[start])
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if start in graph[node]:
                yield node, start
            stack.extend(graph[node])


class DependencyChecks(unittest.TestCase):
    def test_delay_dynamics_dependencies_are_visible_without_importing_stages(self):
        folder = Path('scripts/paper/figure_03/delay_dynamics')
        _, graph = inventory()
        for reader, source in [('verification', 'audit'), ('audit', 'forecast'),
                               ('forecast', 'models'), ('models', 'common')]:
            self.assertIn(folder / (source + '.py'), graph[folder / (reader + '.py')])

    def test_existing_lazy_cycles_do_not_expand(self):
        # Exact directed edges, including deferred imports. Shrink on extraction.
        analysis = 'src/classical_conditioning/analysis/'
        inference = analysis + 'inference/panel_g_'
        config = 'src/classical_conditioning/config/'
        shared = 'scripts/paper/shared/'
        edit = 'src/classical_conditioning/figures/presentation_edit'
        metrics = {analysis + n for n in ('trial_outcomes', 'temporal_profiles', 'metric_comparison')}
        allowed = {
            shared + 'working_copy': {shared + 'build_legend_review'},
            shared + 'build_legend_review': {edit},
            edit: {shared + 'working_copy'},
            inference + 'followup_report': {inference + 'marginal', inference + 'run'},
            inference + 'hyperparameters': {inference + 'review_extensions'},
            inference + 'marginal': {inference + 'review_extensions'},
            inference + 'review_extensions': {inference + 'followup_report'},
            inference + 'run': {inference + 'hyperparameters', inference + 'marginal'},
            analysis + 'candidate_runner': metrics,
            analysis + 'metric_comparison': (metrics - {analysis + 'metric_comparison'}) | {analysis + 'candidate_runner'},
            analysis + 'temporal_profiles': {config + '__init__'},
            analysis + 'trial_outcomes': {config + '__init__'},
            config + '__init__': {config + 'export'},
            config + 'export': metrics,
        }
        for a, b in [('intake', 'inventory'), ('pc_working_storage', 'protected_storage')]:
            base = 'src/classical_conditioning/'
            allowed[base + a] = {base + b}
            allowed[base + b] = {base + a}
        known = {(Path(p + '.py'), Path(q + '.py')) for p in allowed for q in allowed[p]}
        self.assertEqual(set(cyclic_edges(inventory()[1])) - known, set())

    def test_cycle_is_detected_through_relative_reader(self):
        names = {'scripts.a', 'scripts.b', 'scripts'}
        graph = {name: set(imports(ast.parse(source), 'scripts', names)) - {'scripts'}
                 for name, source in [('scripts.a', 'from . import b'), ('scripts.b', 'import scripts.a')]}
        self.assertEqual(set(cyclic_edges(graph)), {('scripts.a', 'scripts.b'), ('scripts.b', 'scripts.a')})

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
        self.assertLessEqual(reverse, {('src/classical_conditioning/figures/presentation_edit.py',
                                        'scripts/paper/shared/working_copy.py')})

    def test_catalogue_includes_non_python_tools(self):
        body = (ROOT / 'scripts/README.md').read_text(encoding='utf-8')
        for path in inventory()[0]:
            if path.parts[0] == 'scripts':
                self.assertIn('](' + path.relative_to('scripts').as_posix() + ')', body, str(path))


if __name__ == '__main__':
    describe(sys.argv[1])
