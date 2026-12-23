"""Prepare/verify current frozen and draft editable SVG copies without freezing.

Writes standalone SVGs only under an explicit external directory. Source review,
frozen selection/registry hashes and state are checked again before publication.
"""
from __future__ import annotations

from pathlib import Path as _CommandPath
import sys as _command_sys
_COMMAND_REPOSITORY = next(p for p in _CommandPath(__file__).resolve().parents
                           if (p / "pyproject.toml").is_file() and (p / "src/classical_conditioning").is_dir())
_command_sys.path[:0] = [str(_COMMAND_REPOSITORY), str(_COMMAND_REPOSITORY / "src")]


import argparse
import base64
from datetime import datetime
from zoneinfo import ZoneInfo
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT=_COMMAND_REPOSITORY
sys.path.insert(0,str(ROOT/'src'))
from classical_conditioning.command_provenance import command_sources
from classical_conditioning.external_artifacts import resolve_artifact
from classical_conditioning.figure_workspace import (Snapshot,editable_svg,file_hash,measured_presentation,publish_state,sha,StaleFigureState,draft_axis_findings,bind_loaded_state)

REVIEW_ROOT=ROOT/'records/figure-reviews'
STATE=ROOT/'docs/paper/figures/figure-01/current-state.json'
SELECTIONS=[ROOT/'configs/paper-figures/selections'/p for p in (
    'figure1-freeze.json','figure1-panel-e-heatmap-rows-freeze-20261009.json','figure1-fgh-version12-freeze-20261009.json')]

def verify_state(path=STATE,expected_bytes=None):
    raw=path.read_bytes() if expected_bytes is None else expected_bytes
    state=json.loads(raw)
    if state.get('default_display') == 'frozen_display' and 'draft' not in state:
        target = display_target(path)
        if target['state_sha256'] != sha(raw):
            raise StaleFigureState('Frozen selection advanced while being read')
        refs = list(state.get('preserved_figures', {}).values())
        refs.extend(ref for ref in state['frozen_display'].values()
                    if isinstance(ref, dict) and 'path' in ref and 'sha256' in ref)
        for ref in refs:
            resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT)
        return state
    if 'draft' not in state:
        display_target(path, for_edit=True)
        for ref in state.values():
            if isinstance(ref,dict) and ref.get('path') and ref.get('sha256'):
                resolve_artifact(ref['path'],expected_sha256=ref['sha256'],repo=ROOT)
        return state
    records=state.get('scientific_selection',{}).get('records',[])+[state['draft']['review']]+list(state.get('preserved_figures',{}).values())
    if state['draft'].get('legend'):records.append(state['draft']['legend'])
    for key in ('frozen_display','draft'):
        if state[key].get('working_svg'):records.append(state[key]['working_svg'])
        if state[key].get('effective_presentation'):records.append(state[key]['effective_presentation'])
    for item in records:
        try:
            active=any(item is ref for ref in state['draft'].values() if isinstance(ref,dict))
            resolved = resolve_artifact(item['path'], expected_sha256=item['sha256'], repo=ROOT,allow_historical=not active)
        except (ValueError, FileNotFoundError) as error:
            raise StaleFigureState('Bound current artifact changed/unavailable: '+item['path']) from error
        if file_hash(resolved)!=item['sha256']:raise StaleFigureState('Bound current artifact changed/unavailable: '+item['path'])
    if file_hash(path)!=sha(raw):raise StaleFigureState('Current state advanced while being read')
    return state

def selected_scope(state):
    if 'draft' in state or state.get('default_display') == 'frozen_display':
        scope = state.get(state.get('default_display', 'draft'))
    else:
        scope = state
    standalone = state.get('default_display') == 'frozen_display' and state.get('default_display_format') == 'svg'
    if standalone:
        required = ('working_svg', 'freeze_manifest')
    else:
        required = ('working_svg', 'legend')
        if state.get('default_display_format') != 'svg-and-legend':
            required = ('review', *required)
    if not isinstance(scope, dict) or not all(k in scope for k in required):
        raise ValueError('Unsupported figure state, missing display inputs: ' + ', '.join(required))
    return scope


def figure2_presentation_scope(state):
    """Resolve the locked assembly used by Figure 2 presentation readers."""
    presentation = state.get('presentation_lock', {})
    if state.get('figure_id') != 'fig2' or presentation.get('status') != 'locked' or not presentation.get('review'):
        return None
    lock_path = resolve_artifact(presentation['path'], expected_sha256=presentation['sha256'],
                                 repo=ROOT, allow_historical=False)
    raw = lock_path.read_bytes()
    if sha(raw) != presentation['sha256']:
        raise StaleFigureState('Figure 2 presentation lock changed while being read')
    lock = json.loads(raw)
    files = lock['files_relative_to_package']
    review = Path(presentation['review']['path']).name
    if files[review]['sha256'] != presentation['review']['sha256']:
        raise StaleFigureState('Figure 2 review differs from the presentation lock')
    names = {'review': review, 'working_svg': Path(review).with_suffix('.svg').name, 'legend': 'Legend.md'}
    return {role: {**files[name], 'path': str(lock_path.parent / name)} for role, name in names.items()}


def display_target(path=STATE, *, for_edit=False):
    from classical_conditioning.external_artifacts import ResolutionSession
    with ResolutionSession():
        raw = Path(path).read_bytes()
        state = json.loads(raw)
        frozen = state.get('default_display') == 'frozen_display'
        scope = (None if for_edit or frozen else figure2_presentation_scope(state)) or selected_scope(state)
        resolved = {}
        records = state.get('scientific_selection', {}).get('records', [])
        for ref in records:
            resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT)
        for key, output in [('review', 'html'), ('working_svg', 'svg'), ('legend', 'legend')]:
            if frozen and state.get('default_display_format') == 'svg' and key in ('review', 'legend'):
                continue
            if key == 'review' and key not in scope and state.get('default_display_format') == 'svg-and-legend':
                continue
            ref = scope[key]
            local = resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT,
                                     allow_historical=False)
            resolved[output] = {**ref, 'path': str(local)}
        if frozen and 'freeze_manifest' in scope:
            ref = scope['freeze_manifest']
            manifest = resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT)
            exports = {item['sha256'] for item in json.loads(manifest.read_bytes())['exports']}
            if any(resolved[role]['sha256'] not in exports for role in ('svg', 'legend') if role in resolved):
                raise StaleFigureState('Selected artwork or legend is not a frozen export')
            resolved['freeze_manifest'] = {**ref, 'path': str(manifest)}
        if Path(path).read_bytes() != raw:
            raise StaleFigureState('Current state advanced while being read')
        return dict(figure_id=state.get('figure_id', state.get('scope')),
                    format=state.get('default_display_format', 'html-svg-and-legend'),
                    **resolved, state_sha256=sha(raw), policy=state.get('display_policy'))


def panel_target(path, panel, legend_path=None, output_dir=None):
    """Use a bound panel view or extract native artwork into a task HTML only."""
    from classical_conditioning.figures.review_html import svg_editing_page
    target=display_target(path);state=json.loads(Path(path).read_bytes())
    if sha(Path(path).read_bytes())!=target['state_sha256']:
        raise StaleFigureState('State advanced before panel extraction')
    scope=selected_scope(state);view=scope.get('panel_views',{}).get(panel)
    if view and view.get('source_svg_sha256')==target['svg']['sha256'] and view.get('legend_source_sha256')==target['legend']['sha256']:
        saved=resolve_artifact(view['path'],expected_sha256=view['sha256'],repo=ROOT,allow_historical=False)
        return {**target,'html':{**view,'path':str(saved)},'panel':panel}
    if legend_path is None:
        raise ValueError('No current authenticated panel view; supply --panel-legend for an isolated task view')
    from scripts.reviews.versions import panel_views
    data=Path(target['svg']['path']).read_bytes()
    if sha(data)!=target['svg']['sha256']:raise StaleFigureState('SVG advanced before panel extraction')
    views=[v for v in panel_views(data) if v['panel'].upper()==panel.upper()]
    if len(views)!=1:raise ValueError('Unknown or ambiguous panel ownership')
    import tempfile
    from classical_conditioning.operations.candidate_paths import candidate_directory
    directory=candidate_directory(output_dir,existing=True) if output_dir else Path(tempfile.mkdtemp(prefix='cc-panel-view-'))
    page=svg_editing_page(views[0]['raw'],scope_label='Panel '+panel,legend=Path(legend_path).read_text()).encode()
    saved=directory/('panel-'+panel.lower()+'.html')
    with saved.open('xb') as stream:stream.write(page)
    # The full selected SVG remains the editable authority; no competing working SVG.
    return {**target,'html':{'path':str(saved),'sha256':sha(page)},'panel':panel,
            'source_svg_sha256':target['svg']['sha256'],'panel_bounds':views[0].get('bounds')}


def begin(ticket, path=STATE):
    """Bind only the selected scope; publication independently rechecks hashes."""
    from classical_conditioning.external_artifacts import relocated_external_directory
    ticket = relocated_external_directory(ticket, for_write=True)
    target = display_target(path, for_edit=True)
    raw = Path(path).read_bytes()
    state = json.loads(raw)
    if state.get('default_display') == 'frozen_display' and 'draft' not in state:
        raise StaleFigureState('Start a separate draft before editing frozen artwork')
    if sha(raw) != target['state_sha256']:
        raise StaleFigureState('Current state advanced before ticket capture')
    paths = [Path(path), *command_sources(__file__)]
    artifact_keys = [key for key in ('html', 'svg', 'legend') if key in target]
    paths.extend(Path(target[key]['path']) for key in artifact_keys)
    for ref in state.get('scientific_selection', {}).get('records', []):
        paths.append(resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT))
    snapshot = Snapshot(paths)
    if snapshot.hashes[str(Path(path).resolve())] != sha(raw):
        raise StaleFigureState('Current state advanced while capturing ticket')
    for k in artifact_keys:
        if snapshot.hashes[str(Path(target[k]['path']).resolve())] != target[k]['sha256']:
            raise StaleFigureState('Selected artifact advanced while capturing ticket')
    value = dict(schema_version=1, figure_id=state.get('figure_id', state.get('scope')),
                 state_path=str(Path(path).resolve()), starting_hashes=snapshot.hashes,
                 created_at=datetime.now(ZoneInfo('Europe/Lisbon')).isoformat())
    with ticket.open('x') as stream:
        json.dump(value, stream, indent=2); stream.write('\n')
    return value


def registry_sources():
    # Exact current selections, not whichever manifest filename sorts last.
    paths={'E':ROOT/'records/frozen-analyses/figure-01/panel-e/2026-10-09-heatmap-rows/manifests/candidate.json',
           'FGH':ROOT/'records/frozen-analyses/figure-01/panels-f-g-h/2026-10-09-version-12/manifests/candidate.json'}
    index=json.loads((ROOT/'records/frozen-analyses/index.json').read_text(encoding='utf-8'))
    known={str(ROOT/i['path']):i['sha256'] for i in index['files']}
    registries={}
    for pid,path in paths.items():
        if file_hash(path)!=known[str(path)]:raise ValueError('Frozen registry hash mismatch: '+str(path))
        registries[pid]=json.loads(path.read_text(encoding='utf-8'))['element_registry']
    return registries,list(paths.values())+[ROOT/'records/frozen-analyses/index.json']

def prepare(output_dir,revision,refresh=False):
    from classical_conditioning.operations.candidate_paths import candidate_directory
    output_dir=candidate_directory(output_dir,existing=True)
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*',revision):raise ValueError('Revision must be lowercase letters/digits/hyphens')
    state_bytes=STATE.read_bytes() if STATE.exists() else None
    if state_bytes is not None:
        state=verify_state(expected_bytes=state_bytes)
        if state.get('working_copy_policy')=='single-author-selected-draft':
            if refresh:raise ValueError('Author selected one working SVG; use guarded draft edits instead of recreating frozen/draft copies')
            return state
        if not refresh and all(state[key].get('working_svg') for key in ('frozen_display','draft')):
            return state  # Authenticated reusable copies; never discard manual changes.
    legacy=REVIEW_ROOT/'legend-review-verification.json'
    legacy_bytes=legacy.read_bytes()
    verification=json.loads(legacy_bytes) if state_bytes is None else dict(review_path=state['draft']['review']['path'],review_sha256=state['draft']['review']['sha256'])
    review_path=Path(verification['review_path'])
    registries,registry_paths=registry_sources()
    spec=importlib.util.spec_from_file_location('legend_review',ROOT/'scripts/paper/shared/build_legend_review.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Resolve authenticated source container before rendering, then snapshot it.
    from classical_conditioning.external_artifacts import resolve_artifact
    container=resolve_artifact('reviews/latest_figure_assemblies_20261010.html')
    dependencies=[STATE,legacy,review_path,container,*SELECTIONS,*registry_paths,
                  ROOT/'scripts/paper/shared/build_legend_review.py',Path(__file__),ROOT/'src/classical_conditioning/figure_workspace.py']
    if STATE.exists():dependencies.extend(Path(state[k]['working_svg']['path']) for k in ('frozen_display','draft') if state[k].get('working_svg'))
    snapshot=Snapshot([*command_sources(__file__), *(dependencies)])
    bind_loaded_state(snapshot,state if state_bytes is not None else None,state_bytes,STATE)
    snapshot.hashes[str(legacy.resolve())]=sha(legacy_bytes)
    snapshot.check()
    if file_hash(review_path)!=verification['review_sha256']:raise ValueError('Current review hash mismatch')
    sources,_=module.load_sources();source=sources[0]
    text=review_path.read_text(encoding='utf-8');blobs=re.findall(r'<img class="figure"[^>]*src="data:image/svg\+xml;base64,([^"]+)"',text)
    if len(blobs)!=4:raise ValueError('Expected original/candidate Figures 1 and 2')
    original=base64.b64decode(blobs[1],validate=True);draft=base64.b64decode(blobs[0],validate=True)
    if original!=source['bytes']:raise ValueError('Review original does not match current scoped frozen sources')
    records={pid:info['provenance'] for pid,info in source['panels'].items()}
    frozen,frozen_map=editable_svg(original,kind='Figure 1: assembly of current frozen panels; editable copy, whole assembly not frozen',source_records=records,registries=registries)
    # Draft scientific labels changed during decluttering: do not blindly copy
    # the frozen registry as if it fully classified/reviewed this candidate.
    candidate,draft_map=editable_svg(draft,kind='Figure 1: current unfrozen presentation draft',source_records=records)
    artifacts=[];output_records={}
    for key,data in [('frozen',frozen),('draft',candidate)]:
        path=output_dir/f'figure-01-{key}-working-{revision}.svg'
        artifacts.append((path,data));output_records[key]=dict(path=str(path),sha256=sha(data),source_svg_sha256=sha(original if key=='frozen' else draft))
    frozen_measures=measured_presentation(frozen);draft_measures=measured_presentation(candidate)
    state=dict(schema_version=1,figure_id='fig1',updated_at=datetime.now(ZoneInfo('Europe/Madrid')).isoformat(),
               default_display='frozen_display',active_edit_scope=['Figure 1'],
               scientific_selection=dict(authority='scoped accepted freezes; this state file does not select new science',whole_figure_frozen=False,
                    records=[dict(path=str(p),sha256=file_hash(p)) for p in SELECTIONS]),
               frozen_display=dict(status='assembly-of-current-frozen-panels',working_svg=output_records['frozen'],
                    structural_elements=len(frozen_map['structural_inventory']),mapped_scientific_elements=len(frozen_map['scientific_registry']),
                    registry_limitations=frozen_map['semantic_limitations'],source_assembly_sha256=sha(original)),
               draft=dict(status='unfrozen-presentation-candidate',review=dict(path=str(review_path),sha256=file_hash(review_path)),
                    working_svg=output_records['draft'],source_assembly_sha256=sha(draft),
                    author_directions_record=str(legacy),preserved_other_figure='Figure 2 original/candidate unchanged'),
               measurement_policy='Version-bound measured reports are linked separately from frozen_display and draft; not freeze approval',
               outstanding_questions=['D uses Pre-Train while E uses Habituation for trial 9',
                    'G arrowheads are the 3 s Trace example; intended relationship to D/E Delay trials needs author review'],
               verification=dict(current_sources_authenticated=True,editable_source_structure=True,
                    visual_review='pending native-SVG/source rendering comparison',concurrency='starting file hashes checked under exclusive state publication lock'),
               reproduction=dict(command=f'.venv/bin/python scripts/paper/shared/working_copy.py prepare --output-dir "{output_dir}" --revision {revision}',
                    generator_sha256=file_hash(__file__),inputs=snapshot.hashes))
    # Evidence reports are generated from actual final SVGs; no nominal property
    # declarations are promoted to a passed check.
    audit=dict(frozen=frozen_measures,draft=draft_measures,draft_axis_findings=draft_axis_findings(draft_measures),
               note='Use coordinate matrices/physical measurements for review. Glyph-edge padding, clipping and scientific role completeness require explicit review. Nonuniform strokes are ranges unless a straight-line normal can be measured.')
    audit_path=REVIEW_ROOT/f'figure-01/effective-presentation-audit-{revision}.json'
    snapshot.hashes[str(audit_path.resolve())]=file_hash(audit_path)
    # Publish report as part of the locked state operation without overwriting an
    # earlier report silently. This initial preparation creates it exactly once.
    audit_bytes=(json.dumps(audit,indent=2)+'\n').encode()
    artifacts.append((audit_path,audit_bytes))
    for key in ('frozen_display','draft'):state[key]['effective_presentation']=dict(path=str(audit_path),sha256=sha(audit_bytes))
    publish_state(STATE,state,snapshot,artifacts)
    return state

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--refresh',action='store_true',help='Create new versioned copies; preserve existing authenticated copies')
    p=sub.add_parser('verify');p.add_argument('--state',type=Path,default=STATE)
    p=sub.add_parser('display-target');p.add_argument('--state',type=Path,default=STATE);p.add_argument('--panel');p.add_argument('--panel-legend',type=Path);p.add_argument('--output-dir',type=Path)
    p=sub.add_parser('begin');p.add_argument('--ticket',type=Path,required=True);p.add_argument('--state',type=Path,default=STATE)
    p=sub.add_parser('retain-preview');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--scope',required=True)
    args=parser.parse_args()
    if args.command=='retain-preview':
        from classical_conditioning.figures.preview import retain_preview
        print(json.dumps(retain_preview(args.manifest,args.output_dir,args.scope),indent=2));return
    if args.command=='begin':print(json.dumps(begin(args.ticket,args.state),indent=2));return
    if args.command=='display-target':
        result=panel_target(args.state,args.panel,args.panel_legend,args.output_dir) if args.panel else display_target(args.state)
        print(json.dumps(result,indent=2));return
    result=prepare(args.output_dir.resolve(),args.revision,args.refresh) if args.command=='prepare' else verify_state(args.state)
    print(json.dumps({key:result[key] for key in ('frozen_display','draft')} if 'draft' in result else result,indent=2))

if __name__=='__main__':main()
