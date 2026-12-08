"""Build the offline, inventory-linked Delay study explorer from authenticated outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = ("block", "epoch_lme", "spline_mixed")


def _read(run, filename, manifest, field="files", **kwargs):
    p = run / filename
    expected = json.loads((run / manifest).read_text(encoding="utf-8"))[field][filename]
    with p.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unverified explorer input {filename}")
    return pd.read_parquet(p, **kwargs) if p.suffix == ".parquet" else pd.read_csv(p, **kwargs)


def _control_contrasts(folder, estimates):
    name = "training-control-contrasts-manifest.json"
    manifest = json.loads((folder / name).read_text(encoding="utf-8"))
    for member, field in (("training-manifest.json", "parent_manifest_sha256"),
                          ("training-estimates.csv", "training_estimates_sha256")):
        with (folder / member).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[field]:
                raise ValueError(f"Different control-contrast parent {member}")
    table = _read(folder, "training-control-contrasts.csv", name).query("holdout == 'day'")
    keys = ["fish", "method", "start_cs"]
    matched = table.merge(estimates[keys + ["effect", "n"]], on=keys, validate="one_to_one",
                          how="outer", indicator=True)
    if not matched["_merge"].eq("both").all():
        raise ValueError("Different fish/block scope in control contrasts")
    np.testing.assert_array_equal(matched.n, matched.n_block)
    np.testing.assert_allclose(matched.effect, matched.own_change, equal_nan=True, atol=1e-12, rtol=0)
    np.testing.assert_allclose(matched.own_change - matched.reference_change, matched.own_minus_reference,
                               equal_nan=True, atol=1e-12, rtol=0)
    cols = ["start_cs", "end_cs", "own_change", "reference_change", "own_minus_reference",
            "n_pre", "n_block", "gls_fit_n", "calibration_block_n"]
    return {(fish, method): g.sort_values("start_cs")[cols].to_dict("records")
            for (fish, method), g in table.groupby(["fish", "method"])}


def _cases(run, control_contrasts=False):
    test = _read(run, "test-fish.csv", "test-manifest.json").set_index("fish", verify_integrity=True)
    training = _read(run / "training-v2", "training-trials.parquet", "training-manifest.json", columns=[
        "fish", "trial", "value", "prior_pairings", "post_pairing", "shock_overlap_100ms",
        "tracking_ok", "moving_ok", "usable", "log_difference_screened_100ms"])
    fits = _read(run / "training-v2", "training-estimates.csv", "training-manifest.json").query("holdout == 'day'")
    contrasts = _control_contrasts(run / "training-v2", fits) if control_contrasts else None
    pilot = _read(run, "pilot-fish.csv", "pilot-manifest.json", field="members")
    if (training.duplicated(["fish", "trial"]).any() or fits.duplicated(["fish", "method", "start_cs"]).any()
            or pilot.duplicated(["fish", "method"]).any() or set(test.index) != set(pilot.fish)):
        raise ValueError("Ambiguous fish, trial, block or method identity")
    observed = set(test.index[test.status.eq("passed and analyzed")])
    if set(training.fish) != observed or set(fits.fish) != observed:
        raise ValueError("Observed fish differ across training and Test ledgers")
    training = training.sort_values(["fish", "trial"])
    cases = []
    for fish, t in test.sort_index().iterrows():
        series = training[training.fish.eq(fish)]
        pre = series.loc[series.trial.lt(15), "value"].dropna()
        train_pre = float(pre.median()) if len(pre) >= 3 else np.nan
        raw = []
        for r in series.itertuples():
            if r.trial >= 15 and not r.post_pairing:
                reason = "Before first pairing or matched schedule position"
            elif r.shock_overlap_100ms:
                reason = "Unrelated shock"
            elif not r.tracking_ok:
                reason = "Tracking below floor"
            elif not r.moving_ok:
                reason = "Time moving below floor"
            elif not r.usable:
                reason = "Positive vigor undefined"
            elif not np.isfinite(train_pre):
                reason = "Insufficient late Pre"
            else:
                reason = "Measured"
            raw.append(dict(cs=r.trial, shift=train_pre-r.value, contrast=r.value, reason=reason,
                            pairs=r.prior_pairings))
        if fish in observed and [r["cs"] for r in raw] != list(range(10, 65)):
            raise ValueError(f"Incomplete scheduled rows for {fish}")
        model = {}
        for method in METHODS:
            g = fits.loc[fits.fish.eq(fish) & fits.method.eq(method)].sort_values("start_cs")
            if fish in observed and g.start_cs.tolist() != list(range(15, 65, 5)):
                raise ValueError(f"Missing training estimates for {fish}, {method}")
            model[method] = g[["start_cs", "end_cs", "n", "effect", "simultaneous_tail", "supported"]].to_dict("records")
        # A visible unassessed trial can still have measured movement or window medians.
        cues = [{k: t[f"test_{i}_{k}"] for k in ("drop", "reason", "immobile", "stopped",
                 "baseline_moving_fraction", "response_moving_fraction", "baseline_log_median", "response_log_median")}
                for i in range(1, 6)]
        hist = pilot[pilot.fish.eq(fish)][["method", "decision", "n_pre", "n_train", "n_test",
                    "score", "train_effect", "control_tail"]].to_dict("records")
        fields = ["condition", "source_experiment", "resolved_dose", "schedule", "status", "n_pre", "n_test",
                  "pre_center", "repeat_reason", "repeat_score", "repeat_tail", "median_reason", "median_shift",
                  "median_tail", "median_delete_one_low", "median_delete_one_high", "margin_log", "n_reference",
                  "n_stopped", "den_stopped", "n_immobile", "den_immobile", "movement_change_pp"]
        cases.append(dict(fish=fish, **t[fields].to_dict(), raw=raw, model=model, cues=cues, pilots=hist,
                          training_pre=train_pre, n_training_pre=len(pre) if fish in observed else None))
        if contrasts is not None:
            cases[-1]["control_blocks"] = {m: contrasts.get((fish, m), []) for m in METHODS}
    # pandas' encoder converts missing numeric values to JSON null and preserves booleans.
    return pd.Series(cases).to_json(orient="values", double_precision=12).replace("<", "\\u003c")


def profile_html(run: Path, *, control_contrasts=False) -> str:
    """Return one self-contained accessible HTML fragment. No fit or external resource is used."""
    fragment = _FRAGMENT
    if control_contrasts:
        anchor = " append('h4','Early-Test evidence');"
        fragment = fragment.replace(anchor, _CONTROL_SECTION + anchor)
    return fragment.replace("__PROFILE_DATA__", _cases(Path(run), control_contrasts))


_CONTROL_SECTION = r"""
 const controlPanel=make('details');controlPanel.append(make('summary','Training changes relative to matched controls'));
 content.append(controlPanel);
 if(!f.raw.length){
  controlPanel.append(make('p','No observational training rows were available to estimate an individual or control-relative change for this acquisition.'));
 }else{
  controlPanel.append(make('p','Each row compares the fish’s own late-Pre minus training change with its matched control reference in the same five-trial block. Positive differences indicate greater suppression in the focal fish. All effects are in natural-log units, using controls outside its recording day.'));
  const chooser=make('label','Training method '),methodSelect=make('select'),results=make('div');
  Object.entries(models).forEach(([id,label])=>{let option=make('option',label);option.value=id;methodSelect.append(option)});
  chooser.append(methodSelect);controlPanel.append(chooser,results);
  const showContrast=()=>{
   const method=methodSelect.value,records=f.control_blocks[method];
   results.replaceChildren();
   results.append(make('p',method==='block'?'The reference is the median change of matched controls with a measurable block.':
    'The fish effect includes its fitted individual deviation. The reference is the fixed-effect change fitted to matched controls. This fit can borrow information from other blocks. The local count gives the number of controls with a measurable estimate in this block.'));
   if(!records.some(r=>finite(r.own_minus_reference)))results.append(make('p','No block has both an individual effect and a matched reference for this method.'));
   const rows=records.map(r=>[r.start_cs+'–'+r.end_cs,num(r.own_change),num(r.reference_change),num(r.own_minus_reference),
    frac(r.n_pre,5)+' / '+frac(r.n_block,5),num(r.calibration_block_n,0),...(method==='block'?[]:[num(r.gls_fit_n,0)]),
    !finite(r.own_change)?'Individual estimate unavailable':!finite(r.reference_change)?'Reference unavailable':
     r.calibration_block_n===0?'No local control estimate':'Locally observed controls']);
   table(results,'Block values · '+models[method],['CS block','Fish (ln)','Control reference (ln)','Fish − reference (ln)',
    'Pre / block trials','Local controls',...(method==='block'?[]:['Controls in fit']),'Support'],rows,true);
  };
  methodSelect.addEventListener('change',showContrast);showContrast();
  controlPanel.append(make('p','Source: training-v2/training-control-contrasts.csv, verified against its control-contrast manifest and the parent training estimates.'));
 }
"""


_FRAGMENT = r"""
<div id="delay-profiles" class="dp">
<style>
.dp{max-width:100%;min-width:0;overflow-wrap:anywhere;--dp-ink:#243539;--dp-grid:#b5c3c0}
.dp *{box-sizing:border-box}.dp .dp-pick{display:flex;flex-wrap:wrap;align-items:end;gap:.45rem;margin:1rem 0}
.dp .dp-pick label{display:grid;min-width:0;max-width:100%;gap:.25rem}
.dp .dp-pick select,.dp button{font:inherit;min-height:2.5rem;max-width:100%;padding:.32rem .55rem}
.dp h4{margin:1rem 0 .45rem}.dp .dp-data{margin:.45rem 0 1rem}
.dp .dp-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr));gap:.5rem}
.dp .dp-box{border:1px solid #cad4d2;padding:.65rem .8rem;border-radius:.3rem}
.dp .dp-box strong,.dp .dp-box span{display:block}.dp figure{margin:.5rem 0;width:100%;max-width:100%}
.dp figure svg{display:block;width:100%;height:auto}.dp .dp-key{display:flex;gap:.3rem 1rem;flex-wrap:wrap;font-size:.88rem}
.dp .dp-key b{font-weight:700}.dp .dp-scroll{max-width:100%;overflow-x:auto;margin:.4rem 0;overscroll-behavior-x:contain}
.dp .dp-scroll:focus-visible,.dp :is(button,select,summary):focus-visible{outline:2px solid #00656f;outline-offset:2px}
.dp table{border-collapse:collapse;min-width:0;width:100%;font-size:.87rem}
.dp th,.dp td{text-align:left;padding:.34rem .42rem;border-bottom:1px solid #d6dfdc;vertical-align:top}
.dp .dp-scroll table{min-width:33rem}.dp details{margin:.65rem 0}.dp summary{cursor:pointer}
.dp .dp-chart-desc{font-size:.89rem}.dp .dp-mobile{display:none}
@media(max-width:520px){.dp h4{font-size:1.04rem}.dp .dp-mobile{display:block}.dp .dp-key{gap:.15rem .65rem}}
@media print{.dp .dp-pick,.dp .dp-mobile{display:none}.dp .dp-scroll{overflow:visible}.dp figure{break-inside:avoid}}
</style>
<div class="dp-pick"><label for="dp-fish">Acquisition
<select id="dp-fish"></select></label><button type="button" id="dp-prev">Previous fish</button>
<button type="button" id="dp-next">Next fish</button></div>
<p id="dp-summary" aria-live="polite" aria-atomic="true"></p><div id="dp-content"></div>
<noscript>Enable JavaScript to select an acquisition. The fish-level results also appear in the numerical CSV files.</noscript>
<script type="application/json" id="dp-source">__PROFILE_DATA__</script>
<script>
(()=>{
'use strict';
const root=document.getElementById('delay-profiles'), sel=root.querySelector('#dp-fish'), content=root.querySelector('#dp-content');
const cases=JSON.parse(root.querySelector('#dp-source').textContent);
const make=(tag,txt,cls)=>{let e=document.createElement(tag);if(txt!==undefined)e.textContent=txt;if(cls)e.className=cls;return e};
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const num=(x,d=3)=>finite(x)?x.toFixed(d):'—';
const pct=x=>finite(x)?(100*x).toFixed(1)+'%':'—';
const yn=x=>x===true?'yes':x===false?'no':'—';
const frac=(a,b)=>finite(a)&&finite(b)?a+'/'+b:'—';
const models={block:'Five-trial median',epoch_lme:'Epoch mixed model',spline_mixed:'Spline mixed model'};
const pilots={movement_repeat:'Repeated movement',vigor_repeat:'Repeated median vigor',typical_ratio:'Typical arithmetic ratio',
 typical_log_median:'Typical median log vigor',joint_median:'Joint median log vigor',joint_p90:'Joint P90 log vigor'};
const colors={block:'#9c4d10',epoch_lme:'#285e9a',spline_mixed:'#805184'};
function box(parent,title,lines){let b=make('div',undefined,'dp-box');b.append(make('strong',title));
 lines.forEach(l=>b.append(make('span',l)));parent.append(b)}
function table(parent,title,headers,rows,open=false){let d=make('details');d.open=open;d.append(make('summary',title));
 let wrap=make('div',undefined,'dp-scroll');wrap.tabIndex=0;wrap.setAttribute('role','region');wrap.setAttribute('aria-label',title);
 let t=make('table'),h=t.createTHead().insertRow();headers.forEach(c=>{let cell=make('th',c);cell.scope='col';h.append(cell)});
 let body=t.createTBody();rows.forEach(r=>{let tr=body.insertRow();r.forEach((v,i)=>{let cell=make(i?'td':'th',String(v??'—'));if(!i)cell.scope='row';tr.append(cell)})});
 wrap.append(t);d.append(wrap);parent.append(d)}
function chart(parent,f){
 let figure=make('figure'),div=make('div'),key=make('div',undefined,'dp-key');
 figure.append(div,key,make('figcaption','Each dot is an observed shift. A cross at the bottom marks a missing shift. Segments show fitted or observed block averages or medians on their supported intervals. Positive shifts indicate greater cue-associated suppression relative to late Pre.','dp-chart-desc'));
 for (let [name,label] of Object.entries(models)){let k=make('span'),mark=make('b',name==='block'?'━ ':name==='epoch_lme'?'┅ ':'┈ ');mark.style.color=colors[name];k.append(mark,document.createTextNode(label));key.append(k)}
 parent.append(figure);
 const svgNS='http://www.w3.org/2000/svg';
 function draw(){
  const W=Math.max(280,Math.min(900,Math.round(div.getBoundingClientRect().width)||600)),H=230,L=49,R=12,T=25,B=47;
  const svg=document.createElementNS(svgNS,'svg');svg.setAttribute('viewBox','0 0 '+W+' '+H);svg.setAttribute('role','img');
  svg.setAttribute('aria-label','Observed training and early-Test shifts, with block, epoch and spline estimates. The data tables follow.');
  function node(tag,attrs,text){let n=document.createElementNS(svgNS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.append(n);return n}
  const vals=[0,...f.raw.map(r=>r.shift),...f.cues.map(r=>r.drop),...Object.values(f.model).flat().map(r=>r.effect)].filter(finite);
  const lo=Math.min(-.05,...vals),hi=Math.max(.05,...vals),pad=(hi-lo)*.08;
  const width=W-L-R,tx=i=>L+(i-15)/54*width,yy=v=>T+(hi+pad-v)/(hi-lo+2*pad)*(H-T-B);
  const line=(x1,y1,x2,y2,c,extra={})=>node('line',{x1,y1,x2,y2,stroke:c,...extra});
  const label=(x,y,s,anchor='middle')=>node('text',{x,y,'text-anchor':anchor,fill:'#2b4146','font-size':11},s);
  node('rect',{x:tx(64.5),y:T,width:tx(69)-tx(64.5),height:H-T-B,fill:'#e5f3f0'});
  [lo,0,hi].forEach(v=>{line(L,yy(v),W-R,yy(v),v===0?'#889d98':'#d6dfdc');label(L-4,yy(v)+4,num(v,2),'end')});
  label(L,T-8,'Shift (ln units)','start');label(W-R,T-8,'Test','end');
  for(let i of (W<450?[15,30,45,60,69]:[15,20,30,40,50,60,65,69]))label(tx(i),H-21,String(i));
  label((W+L-R)/2,H-4,'Acquisition CS number');
  for(const [method,rows] of Object.entries(f.model))rows.forEach(r=>{
    if(!finite(r.effect))return;
    let a={'stroke-width':method==='block'?2.8:1.9};
    if(method==='epoch_lme')a['stroke-dasharray']='6 2';
    if(method==='spline_mixed')a['stroke-dasharray']='2 2';
    line(tx(r.start_cs),yy(r.effect),tx(r.end_cs),yy(r.effect),colors[method],a);
  });
  let ordered=[...f.raw.filter(r=>r.cs>=15).map(r=>[r.cs,r.shift]),...f.cues.map((r,i)=>[65+i,r.drop])];
  for(const [i,v] of ordered){if(finite(v))node('circle',{cx:tx(i),cy:yy(v),r:W<450?2:2.7,fill:'#243c42'});
    else {let x=tx(i),y=H-B+7;line(x-1.6,y-1.6,x+1.6,y+1.6,'#69766e');line(x-1.6,y+1.6,x+1.6,y-1.6,'#69766e')}}
  div.replaceChildren(svg);
 }
 draw();return draw;
}
let redraw=null;
function render(){
 const f=cases[sel.selectedIndex];content.replaceChildren();let index=sel.selectedIndex;
 root.querySelector('#dp-prev').disabled=index===0;root.querySelector('#dp-next').disabled=index===cases.length-1;
 root.querySelector('#dp-summary').textContent=f.fish+' · '+f.condition+' · '+f.source_experiment+' · '+f.status;
 const append=(tag,txt)=>content.append(make(tag,txt));
 if(!f.raw.length){redraw=null;append('p','This acquisition is retained in the inventory. No observational training or Test trial rows were available for the comparison.');}
 else {
  append('h4','Training and the first five Test trials');
  append('p','Each point subtracts the trial’s cue-minus-baseline median log vigor from the fish’s late-Pre median. Training uses CS 10–14 as its reference ('+frac(f.n_training_pre,5)+' measured, '+num(f.training_pre)+' ln units). The early-Test reference is '+num(f.pre_center)+' ln units ('+frac(f.n_pre,5)+' measured). Both windows require sufficient tracking and at least 10% time moving among valid samples.');
  redraw=chart(content,f);
  let rawRows=f.raw.map(r=>[r.cs,r.cs<15?'Pre':'Train',num(r.contrast),num(r.shift),r.pairs,r.reason]);
  table(content,'Observed Pre and training trials',['CS','Phase','Cue − baseline (ln)','Own Pre − trial (ln)','Prior paired US','Measurement'],rawRows);
  let rows=f.model.block.map((r,i)=>[r.start_cs+'–'+r.end_cs,r.n+'/5',...Object.keys(models).map(m=>{
    const b=f.model[m][i];return num(b.effect)+(b.supported?' · clears search cutoff':'')})]);
  table(content,'Training block estimates and coverage',['CS block','Measured','Raw median (ln)','Epoch fit (ln)','Spline fit (ln)'],rows);
  append('p','Training segments use the day-held-out fits. A block needs three usable trials and a measurable late Pre. The first training cue precedes pairing. The tables identify blocks that clear the search across the whole training phase.');
 }
 append('h4','Early-Test evidence');
 let grid=make('div',undefined,'dp-grid');content.append(grid);
 box(grid,'Repeated shifts',[f.repeat_reason,'Score '+num(f.repeat_score)+' · control tail '+num(f.repeat_tail)]);
 box(grid,'Median shift',[f.median_reason,'Shift '+num(f.median_shift)+' ln units · control tail '+num(f.median_tail)]);
 if(f.raw.length){
  append('p','Measured Test trials '+frac(f.n_test,5)+'. The provisional margin is '+num(f.margin_log)+' ln units, with '+num(f.n_reference,0)+' matched control references outside this recording day. The median shift spans '+num(f.median_delete_one_low)+' to '+num(f.median_delete_one_high)+' ln units after deleting one contributing Pre or Test trial at a time.');
  table(content,'Five ordered Test trials',['Test (CS)','Shift (ln)','Pre-cue / cue log vigor','Pre-cue / cue time moving','Cue immobile / stopped','Measurement'],
    f.cues.map((q,i)=>[(i+1)+' ('+(65+i)+')',num(q.drop),num(q.baseline_log_median)+' / '+num(q.response_log_median),
    pct(q.baseline_moving_fraction)+' / '+pct(q.response_moving_fraction),yn(q.immobile)+' / '+yn(q.stopped),q.reason]),true);
  append('p','Cue immobility occurred on '+frac(f.n_immobile,f.den_immobile)+' observable Test trials. Movement before the cue followed by complete cue immobility occurred on '+frac(f.n_stopped,f.den_stopped)+' assessable trials. The median cue-minus-baseline change in time moving was '+num(f.movement_change_pp,1)+' percentage points.');
 }
 table(content,'Original pilot decisions, including median and P90 vigor',['Pilot','Decision','Measured Pre / Train / Test','Training effect','Test score','Control tail'],
   f.pilots.map(p=>[pilots[p.method]||p.method,p.decision,[p.n_pre,p.n_train,p.n_test].map(x=>num(x,0)).join(' / '),
   num(p.train_effect),num(p.score),num(p.control_tail)]));
 append('p','The historical pilot scores keep their original definitions. The joint median and P90 pilots use own-Pre minus phase changes in ln units and require both late Train and early Test. Repeated vigor uses a weighted repeat score, the ratio pilot uses ratio units, and movement uses percentage points. A dash indicates an unavailable value.');
 let provenance=make('details');provenance.append(make('summary','Numerical sources'),make('p','The explorer reads test-fish.csv and pilot-fish.csv in delay-expression-comparison-20261207-v1 and training-estimates.csv and training-trials.parquet in its training-v2 folder. Each file is verified against its producer manifest. All displayed outcomes use the primary 100 ms event margin.'));
 content.append(provenance);
}
for(const f of cases){let o=make('option',f.fish+' · '+f.condition);o.value=f.fish;sel.append(o)}
sel.value=cases.some(f=>f.fish==='20240607_01')?'20240607_01':cases[0].fish;sel.addEventListener('change',render);
root.querySelector('#dp-prev').addEventListener('click',()=>{if(sel.selectedIndex>0){sel.selectedIndex--;render()}});
root.querySelector('#dp-next').addEventListener('click',()=>{if(sel.selectedIndex<cases.length-1){sel.selectedIndex++;render()}});
render();let width=root.clientWidth;if(typeof ResizeObserver==='function')new ResizeObserver(()=>{
 if(root.clientWidth!==width){width=root.clientWidth;if(redraw)redraw()}}).observe(root);
})();
</script></div>"""
