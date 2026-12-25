"""Publish one self-contained inspection guide with embedded, rounded display arrays."""
from .audit import *
from html import escape
import base64,gzip
NOTEBOOK=ROOT/'.agents/skills/analysis-review-guide/assets/review-notebook.js'
SECTIONS=['individual','population','precision','validation','categories','methods']
def data_packet():
    roster=pd.read_csv(OBS/'inventory.csv').set_index('fish').sort_index()
    fish=roster.index[roster.broad]
    def byfish(a,cols,length):
        assert len(a)==length*len(fish)
        np.testing.assert_array_equal(a.fish,fish.repeat(length))
        return {k:json.loads(a[k].to_json(orient='values',double_precision=5)) for k in cols.split()}
    bins=pd.read_parquet(OBS/'bins.parquet').merge(pd.read_parquet(OUT/'robustness/deletion.parquet'),
            on=['fish','trial','bin_start_s'],validate='one_to_one').sort_values(['fish','trial','bin_start_s'])
    bwin=byfish(bins,'robust_z swim_s bouts dominance max_z_change invalid_z_deletions detector_valid_nodes',3600)
    t=pd.read_parquet(OBS/'scheduled.parquet')
    t=t[t.fish.isin(fish)].merge(pd.read_parquet(PREC/'trial-precision.parquet'),on=['fish','trial'],validate='one_to_one')
    t=t.merge(pd.read_csv(STILL)[['fish','trial','state']],on=['fish','trial'],validate='one_to_one').sort_values(['fish','trial'])
    seq=byfish(t,'raw strict_raw movement state se block_se low high invalid_delete sign_flip max_change shock_overlap_100ms endpoint_relative_ms',90)
    windows=pd.read_parquet(PREC/'windows.parquet').sort_values(['fish','trial','window'])
    pairs=byfish(windows,'valid_s moving_s eligible_s median nb dom eff se delete_max delete_invalid',180)
    group=roster[['primary','broad','condition','schedule','status','review_reason']].copy()
    group['pos']=fish.get_indexer(roster.index)
    book=dict(fish=json.loads(group.to_json(orient='index')),bins=bwin,t=seq,w=pairs,curves={},population={})
    cr=pd.read_parquet(OUT/'trajectories/curves.parquet')
    pop=pd.read_csv(OUT/'comparison/population.csv')
    matched=pd.read_csv(OUT/'comparison/matched.csv')
    for key,g in cr.groupby(['cohort','kind','method']):
        name='/'.join(key)
        g=g.sort_values(['fish','trial'])
        ix=roster.index[roster[key[0]]]
        np.testing.assert_array_equal(g.fish,ix.repeat(90))
        book['curves'][name]=dict(pos={k:i for i,k in enumerate(ix)},
            **{k:json.loads(g[k].to_json(orient='values',double_precision=5)) for k in ['estimate','std','observed','reference','controls','days']})
        def keep(a):return a.loc[(a.cohort==key[0])&(a.kind==key[1])&(a.method==key[2])].sort_values('trial')
        a=keep(pop);m=keep(matched)
        book['population'][name]=dict(
             **{k:json.loads(a.loc[a.condition==k,['mean','fish']].to_json(orient='values',double_precision=5)) for k in ['Delay','Control']},
             matched=json.loads(m[['difference','days','low','high']].to_json(orient='values',double_precision=5)))
    book['epochs']=json.loads(pd.read_csv(OUT/'robustness/fish-intervals.csv').to_json(orient='records',double_precision=5))
    return base64.b64encode(gzip.compress(json.dumps(book,separators=(',',':'),allow_nan=False).encode(),mtime=0)).decode()
def table(folder,name,query,columns,n=3):
    df=pd.read_csv(OUT/folder/(name+'.csv'),keep_default_na=False,na_values=[''])
    if query:df=df.query(query)
    return '<div class="scroll">'+df[columns.split()].round(n).to_html(index=False,na_rep='—',border=0)+'</div>'
def notebook(k):
    return f"""<details class="notebook" data-section="{k}"><summary>My review notes</summary>
<label><input type="checkbox" data-field="understood"> I can explain this</label>
<select aria-label="Review position" data-field="position"><option value="unreviewed">Unreviewed</option><option value="questions">Questions</option><option value="tentative">Tentative</option><option value="ready">Ready for discussion</option></select>
<label>In my words<textarea data-field="understanding"></textarea></label>
<label>Open questions<textarea data-field="questions"></textarea></label><label>Provisional decision and reasons<textarea data-field="decision"></textarea></label><small data-local-status></small></details>"""
def main():
    names=STAGES+['audit']
    for name in names:verify(OUT/name)
    sources=[SRC/n for n in ['atlas.html','viewer.js','study.md']]+[NOTEBOOK]
    inputs=[OUT/n/'manifest.json' for n in names]
    fingerprint=hashlib.sha256(''.join(sha(p) for p in inputs).encode()).hexdigest()
    with stage('atlas',['atlas','audit','models','forecast'],inputs+sources) as folder:
        for p in sources:shutil.copyfile(p,folder/'sources'/p.name)
        html=(SRC/'atlas.html').read_text(encoding='utf-8')
        tabs={
            'contrasts':('comparison','contrasts',"test=='primary'",'cohort kind period days delay control difference low high'),
            'sensitivity':('comparison','contrasts',"cohort=='primary' & period in ['late','test']",'kind test period days difference low high deletion_low deletion_high'),
            'paired':('robustness','paired-change',"cohort=='primary'",'kind sample contrast days delay control difference low high'),
            'series':('audit','by-series',"cohort=='primary'",'kind period series days mean'),
            'coverage':('comparison','coverage',"cohort=='primary'",'condition segment scheduled overlaps moving_observable vigor floor stopped silent started'),
            'precision':('robustness','duration',"cohort=='primary' & window=='response'",'condition seconds windows fish bouts dominance valid_se median_se median_influence'),
            'cal':('calibration','calibration',"period=='All'",'cohort model fish loss90 coverage90 coverage95',5),
            'medsim':('calibration','median-coverage','','scenario nf nb valid coverage mean_se rmse'),
            'comparison':('robustness','paired',"cohort=='primary'",'kind method day_mae within_one_se vs_robust low high',5),
            'errors':('trajectories','scores',"cohort=='primary' & gap.isnull() & series.isnull() & subset=='native'",'kind method fish days predictions possible mae cover90',4),
            'simulation':('simulation','recovery',"condition=='Delay' & kind=='vigor' & method=='robust'",'case estimated coverage90 late_mae late_rate test_rate within3_per_fish'),
            'forecast':('forecast','errors',"cohort=='primary' & split=='day' & analysis=='matched' & kind=='vigor'",'condition reverse model fish days mae improvement low high',5),
            'legacy':('comparison','fractions','','cohort condition rule n assessed open flagged per_assessed'),
        }
        for k,arg in tabs.items():html=html.replace('@@table-'+k+'@@',table(*arg))
        for k in SECTIONS:html=html.replace('@@notes-'+k+'@@',notebook(k))
        config=dict(guide_id=REV,guide_version=REV,source_fingerprint=fingerprint,sections=[dict(id=k) for k in SECTIONS])
        html=html.replace('@@config@@',json.dumps(config)).replace('@@viewer@@',(SRC/'viewer.js').read_text(encoding='utf-8'))
        html=html.replace('@@notebook@@',NOTEBOOK.read_text(encoding='utf-8')).replace('@@path@@',OUT.as_uri())
        assert html.count('@@')==2
        html=html.replace('@@packet@@',data_packet())
        (folder/'study.html').write_text(html,encoding='utf-8')
        (folder/'study.md').write_text((SRC/'study.md').read_text(encoding='utf-8').replace('@@path@@',OUT.as_uri()),encoding='utf-8')
        dump(folder/'evidence.json',dict(fingerprint=fingerprint,stages={n:sha(OUT/n/'manifest.json') for n in names},root=str(OUT)))
if __name__=='__main__':main()
