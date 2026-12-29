"""Audit outcome opportunities in the three examples and reproduce a fixed Test contrast."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import vigor_reconstruction as r
from scripts.paper.figure_03 import show_vigor_reconstruction as art

v=r.v
RUN='delay-vigor-reconstructions-20261229-v02'
DATA,STUDY=v.db/RUN,v.study.parent/RUN
SOURCES=[r.DATA/'manifest.json',r.STUDY/'manifest.json']
DIGESTS=['b0a2b5c86c3de2fdfcd6c84b2c9a01f0d3fb1d9794f5a66381a79f491a335689',
         '85593f19094298a759fec1c1540bbc7e439b9855cca95e424f97be414414ba5a']


def verify():
    for path,h in zip(SOURCES,DIGESTS):
        assert v.sha(path)==h
        rec=v.get(path)
        assert rec['status']=='complete'
        for key in ['files','source_sha256','input_sha256']:
            assert all(v.sha(f)==d for f,d in rec.get(key,{}).items())
    assert v.sha(art.__file__)==v.sha(r.STUDY/'renderer.py')
    return v.get(SOURCES[0])


def fixed_test(obs,ids):
    """Independent joint GLS calculation conditioning on a focal fish's Pre rows.
    Uses retained REML variances. Including observed Pre directly in the design
    gives the same prediction as sequential conditioning. No episode search.
    """
    folder=r.walk.V
    decisions=pd.read_csv(folder/'decisions.csv')
    fits=pd.read_csv(folder/'fits.csv').set_index('fit')
    results=[]
    for f in ids:
        d=decisions[(decisions.fish==f)&(decisions.scenario=='Tests 1-5')].iloc[0]
        fit=fits.loc[d.fit]
        assert f not in set(fit.contributors.split('|'))
        a=obs[obs.trial.isin([10,11,12,13,14,65,66,67,68,69]) & obs.included].copy()
        other=a[(a.condition=='Control')&(a.fish!=f)]
        assert set(other.fish)==set(fit.contributors.split('|')) and len(other)==fit.n
        focal=a[a.fish==f].sort_values('trial')
        assert len(focal)==10
        full=pd.concat([other,focal],ignore_index=True)
        phase=full.trial.ge(65).to_numpy()
        position=full.trial.to_numpy()-10-50*phase
        design=np.column_stack([np.eye(10)[position],np.eye(2)[phase.astype(int)]*(full.series.to_numpy()==2024)[:,None]])
        fish=np.equal.outer(full.fish.to_numpy(),full.fish.to_numpy())
        same=np.equal.outer(full.day.to_numpy(),full.day.to_numpy())
        err=np.where(phase,fit.v_test,fit.v_pre)+full.se.to_numpy()**2
        V=fit.v_day*same+fit.v_fish*fish+fit.v_phase*(fish&np.equal.outer(phase,phase))+np.diag(err)
        X=design[:-5]
        A=V[:-5,:-5]
        H=np.linalg.solve(A,X)
        R=np.linalg.solve(A,V[:-5,-5:])
        W=design[-5:]-R.T@X
        weights=R+H@np.linalg.solve(X.T@H,W.T)
        mu=weights.T@full.raw.to_numpy()[:-5]
        cov=V[-5:,-5:]-V[-5:,:-5]@R+W@np.linalg.solve(X.T@H,W.T)
        w=1/err[-5:]
        w/=w.sum()
        y=w@focal.raw.to_numpy()[-5:]
        pred=w@mu
        sd=np.sqrt(w@cov@w)
        tail=stats.t.cdf((y-pred)/sd,fit.df)
        np.testing.assert_allclose([pred,sd,y,tail],[d.predicted,d.pred_sd,d.test,d['tail']],atol=1.e-10)
        results.append(dict(fish=f,source_fit=d.fit,contributing_controls=fit.n_fish,days=fit.days,
                   test=y,prediction=pred,individual_sd=sd,df=fit.df,lower_tail=tail,
                   pre_supported=d.pre_ok,own_drop_z=d.drop_z,original_category=d.category))
    return pd.DataFrame(results)


def paired(obs,peers,ids):
    rows=[]
    grouped={f:z.sort_values('trial') for f,z in obs.groupby('fish')}
    for f in ids:
        for j in peers[(peers.fish==f)&peers.matched].itertuples():
            pair=[grouped[k] for k in (f,j.control)]
            Y,S=[np.stack([x[col].where(x.included) for x in pair]) for col in ('raw','se')]
            pre=np.nanmean(Y[:,5:10],axis=1)+[0,j.pre_shift]
            assert abs(np.diff(pre)[0])<=.10000001
            # Keep original Pre and year alignment, pair only on outcome opportunities.
            shared=np.isfinite(Y).all(0)
            Y[:,~shared]=np.nan
            S[:,~shared]=np.nan
            C=np.stack([r.reconstruct(y,s)[0] for y,s in zip(Y,S)])
            for kind in ['Test','Training','Joint']:
                pairs,used,eligible,mean,scale,*_=r.candidates(kind,C,S)
                np.testing.assert_array_equal(eligible[0],eligible[1])
                np.testing.assert_array_equal(used[0],used[1])
                delta={'Test':j.early_shift,'Training':j.train_shift,'Joint':(j.early_shift+j.train_shift)/2}[kind]
                for m,method in enumerate(r.METHODS):
                    valid=eligible[0,m]
                    row=dict(fish=f,control=j.control,day=j.day,method=method,endpoint=kind,
                             windows=valid.sum(),shared_training=shared[10:60].sum(),
                             shared_test=shared[60:65].sum(),shared_last40=shared[20:60].sum())
                    rows.append(row)
                    if not valid.any():
                        continue
                    aligned=mean[:,m,valid]+np.array([0.,delta])[:,None]
                    for stat,x in [('level',-aligned),('change',pre[:,None]-aligned)]:
                        q=x*scale[:,m,valid]
                        focal,other=q.max(1)
                        row[stat+'_focal']=focal
                        row[stat+'_peer']=other
                        row[stat+'_matched']=int(other>=focal-1.e-12)
                        for i,tag in enumerate(['focal','peer']):
                            lo,hi=pairs[valid][np.argmax(q[i])]
                            row[stat+'_'+tag+'_cs']=f'{lo+5}-{hi+4}'
    return pd.DataFrame(rows)


def draw_comparison(ex,ids):
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(203/25.4,159/25.4),facecolor='white')
    art.tex(fig,.023,.965,'The first five Test cues',10.8,bold=True)
    art.tex(fig,.98,.963,'Vigor relative to each immediate baseline',7.9,art.MUTED,align='right')
    for j,(f,title) in enumerate(zip(ids,['Fish 7  ·  Delay','Held-out control','Fish 5  ·  Delay'])):
        data=ex[ex.fish==f]
        left=.208+.262*j
        for m,method in enumerate(r.METHODS):
            d=data[data.method==method]
            bottom=.756-.129*m
            if j==0:
                art.tex(fig,.017,bottom+.071,art.NAMES[m],7.7,bold=True)
                art.tex(fig,.017,bottom+.038,art.NOTES[m],6.1,art.MUTED)
            part=(65,69,left,.247,title)
            ax=art.build_axis(fig,d,part,bottom,.12,(-.45,.32),[-30,-15,0,15,30],
                         j==0,m==0,m==5,small=True)
            ax.set_xlim(64.55,69.45)
    art.tex(fig,.022,.052,'●  Measured',7.6,art.INK,True)
    art.tex(fig,.217,.052,'—  Individual fit',7.6,art.GREEN,True)
    art.tex(fig,.466,.052,'—  Matched controls, median and middle 50%',7.6,art.BLUE,True)
    art.tex(fig,.022,.021,'Bars show 95% whole-bout resampling ranges. All five points contribute. Training and later Test are excluded.',7.1,art.MUTED)
    return art.export(fig)


def main():
    start=r.START()
    assert __debug__ and Path.cwd()==v.root
    for target in [DATA,STUDY]:
        assert target.parent.resolve(strict=True)==target.parent and not target.exists()
    parent=verify()
    styles,measures=v.style_review([])
    assert styles==parent['style_refs']
    ids=[r.EXAMPLES[0],parent['control_example'],r.EXAMPLES[1]]
    obs=pd.read_csv(r.DATA/'trials.csv').query("scenario=='Main'")
    controls=pd.read_csv(r.DATA/'controls.csv')
    ex=pd.read_csv(r.DATA/'examples.csv')
    evidence=fixed_test(obs,ids)
    pair=paired(obs,controls,ids)
    summary=pair.groupby(['fish','endpoint','method']).agg(available=('control','size'),supported=('level_focal','count'),
                   peer_as_low=('level_matched','sum'),peer_as_large_drop=('change_matched','sum'),
                   median_common_last40=('shared_last40','median')).reset_index()
    fish7=summary[summary.fish.eq(ids[0])&summary.method.eq('Observed')].set_index('endpoint')
    assert list(fish7.loc[['Test','Training','Joint'],'supported'])==[16,17,13]
    assert not fish7[['peer_as_low','peer_as_large_drop']].to_numpy().any()
    image=draw_comparison(ex,ids)
    common=dict(revision=RUN,command=sys.orig_argv,head=v.git('rev-parse','HEAD'),chat=os.environ.get('CODEX_THREAD_ID'),
                started_utc=start,status='complete',source_sha256={str(Path(__file__)):v.sha(__file__)},
                parent_sha256={str(k):h for k,h in zip(SOURCES,DIGESTS)},versions=parent['versions'])
    data={'producer.py':Path(__file__).read_bytes()}
    for key,frame in [('pairs',pair),('summary',summary),('fixed-test',evidence)]:
        data[key+'.csv']=frame.to_csv(index=False).encode()
    DATA.mkdir()
    for path,b in data.items():
        (DATA/path).write_bytes(b)
    rec=dict(common,completed_utc=r.START(),files={str(DATA/f):v.sha(DATA/f) for f in data},
            method='Post hoc sensitivity. Original Pre match and control-only series offsets. Mask both fish to the same usable outcome slots and refit each smoother independently. Repeat identical timing searches and minimum coverage. Compare level and drop maxima separately without biological gates. No new classification or independent validation. Fixed Test audit uses the saved REML variances and joint GLS prediction conditioning on late Pre for Tests 1-5 only, separate from the rank search.')
    (DATA/'manifest.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
    STUDY.mkdir()
    path=STUDY/'early-test.png'
    path.write_bytes(image)
    rec=dict(common,completed_utc=r.START(),files={str(path):v.sha(path)},style_refs=styles,
        numerical_manifest={str(DATA/'manifest.json'):v.sha(DATA/'manifest.json')},
        legend='Early Test from the original v01 fits, in order Fish 7, held-out unpaired control, Fish 5. All 15 contrasts are measured. Green fits use only Test 1–5. Blue is the median and interquartile range across matched control histories at supported positions, not an individual test. Bars show whole-bout resampling ranges. No authority for classification. The pair-masked sensitivity is tabulated separately.')
    (STUDY/'manifest.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
    print(RUN,v.sha(DATA/'manifest.json'),v.sha(STUDY/'manifest.json'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
