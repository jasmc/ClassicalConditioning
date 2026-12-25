"""Fish-local smoothing. All inputs have shape (fish, scheduled time)."""
from .common import *
import warnings
from scipy.interpolate import BSpline
from scripts.paper.figure_03.delay_interpolated_vigor import fit_segment

OBS,PREC,CAL=[OUT/n for n in ('observations','precision','calibration')]
STILL=DB/'delay-stillness-20261207-v1/points.csv'
PHASES=[slice(i,j) for i,j in [(0,10),(10,11),(11,60),(60,65),(65,90)]]
TR=PHASES[2]
SCALE={'vigor':.17,'still':10.}
BASIC=['blocks','linear','pchip','step','spline','walk','robust','jumps']
EXTRA={'vigor':['strict','bout','empirical'],'still':['occupancy']}
def med(x,k=1):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.where(np.isfinite(x).sum(1)>=k,np.nanmedian(x,axis=1),np.nan)

def load_data(cohort):
    inv=pd.read_csv(OBS/'inventory.csv').set_index('fish')
    ro=inv.loc[inv[cohort]].sort_index()
    def subset(t):
        a=t[t.fish.isin(ro.index)].sort_values(['fish','trial'])
        assert a.set_index(['fish','trial']).index.equals(pd.MultiIndex.from_product([ro.index,np.arange(5,95)]))
        return a
    t=subset(pd.read_parquet(OBS/'scheduled.parquet'))
    def matrix(x):return x.to_numpy(dtype=float).reshape(len(ro),90)
    still=matrix(subset(pd.read_csv(STILL)).shift_pp)
    np.testing.assert_allclose(still,-matrix(t.movement),atol=1e-8,equal_nan=True)
    se=matrix(subset(pd.read_parquet(PREC/'trial-precision.parquet')).se)
    w=pd.read_parquet(CAL/'reference-error.parquet')
    err=[matrix(subset(w[(w.cohort==cohort)&(w.window==side)]).q90) for side in ['baseline','response']]
    # Overdispersed working variance of a difference in proportions.
    # Fixed positive intracluster correlation. Each probability uses Pre only.
    v=0
    for side in ['baseline','response']:
        n=matrix(t[side+'_valid_nodes_100ms'])
        m=matrix(t[side+'_moving_nodes_100ms'])
        p=(np.nansum(m[:,:10],1,keepdims=True)+.5)/(np.nansum(n[:,:10],1,keepdims=True)+1)
        v+=1e4*p*(1-p)*(.035+.965/np.maximum(n,1))
    return ro,t,dict(vigor=-matrix(t.raw),strict=-matrix(t.strict_raw),still=still,
        bout=se,empirical=np.hypot(*err)/1.645,occupancy=np.sqrt(v),
        untrimmed=-matrix(t.log_difference_screened_0ms),overlap=matrix(t.shock_overlap_100ms))

def span(y):
    f=np.isfinite(y)
    return np.maximum.accumulate(f,axis=1)&np.maximum.accumulate(f[:,::-1],axis=1)[:,::-1]

def rts(y,R,Q,start):
    # Diffuse zero-centred prior. Missing observations propagate process variance.
    m=np.zeros(len(y));p=np.full(len(y),start**2,dtype=float)
    a=np.empty_like(y);b=np.empty_like(y)
    for i in range(y.shape[1]):
        p=p+Q[:,i]
        k=np.where(np.isfinite(y[:,i]),p/(p+R[:,i]),0.)
        m=m+k*(np.where(np.isfinite(y[:,i]),y[:,i],0)-m)
        p=p*(1-k)
        a[:,i]=m;b[:,i]=p
    for i in range(y.shape[1]-2,-1,-1):
        den=b[:,i]+Q[:,i+1];g=b[:,i]/den
        a[:,i]+=g*(a[:,i+1]-a[:,i])
        b[:,i]+=g*g*(b[:,i+1]-den)
    return a,b

def walk(y,r,sigma,robust,jumps):
    R=r*r;Q=np.full_like(y,(.18*sigma)**2)
    a,b=rts(y,R,Q,10*sigma)
    if robust:
        for i in range(3):
            # IRLS, Student t4 measurement likelihood and optional t2 increments.
            V=R*(4+np.nan_to_num((y-a)**2/R,nan=0.))/5
            q=Q
            if jumps:
                q=Q*(2+np.diff(a,axis=1,prepend=a[:,:1])**2/Q)/3
            a,b=rts(y,V,q,10*sigma)
    return a,b

def fit(y,name,sigma,support=None):
    inside=span(y)
    n,m=y.shape
    x=np.arange(m);obs=np.isfinite(y);z=np.nan_to_num(y)
    r=np.full_like(y,sigma)
    if name in ('bout','empirical','occupancy'):
        # Keep unsupported points at ordinary noise, report support separately.
        floor=.55 if name=='occupancy' else .80
        r=np.where(np.isfinite(support),np.hypot(floor*sigma,support),sigma)
    var=np.full_like(y,np.nan)
    if name=='raw':a=y.copy()
    elif name=='blocks':
        a=np.full_like(y,np.nan)
        for i in range(0,m,5):
            a[:,i:i+5]=med(y[:,i:i+5])[:,None]
    elif name=='pchip':
        a=np.stack([fit_segment(x,row).curve.to_numpy() for row in y])
    elif name=='step':
        # One unrestricted change, both sides at least four observations. BIC penalty.
        k=obs.cumsum(1);tot=k[:,-1:]
        u=z.cumsum(1);end=u[:,-1:]
        l=u/k.clip(1);h=(end-u)/(tot-k).clip(1)
        gain=(l-h)**2*k*(tot-k)/tot.clip(1)
        score=np.where((k>=4)&(tot-k>=4),gain,-1)
        idx=score.argmax(1);ridx=np.arange(n)
        a=np.where(x<=idx[:,None],l[ridx,idx,None],h[ridx,idx,None])
        a=np.where(score.max(1,keepdims=True)>2*sigma**2*np.log(tot.clip(2)),a,end/tot.clip(1))
    elif name in ['linear','spline']:
        # Gaussian random coefficients. Prior shared across fish, fixed hyperparameters.
        t=np.linspace(0,1,m)
        X=np.column_stack([np.ones(m)*10,(t-.5)*1.5])
        if name=='spline':
            knot=np.r_[np.zeros(4),.25,.5,.75,np.ones(4)]
            X=np.column_stack([X,.65*BSpline(knot,np.eye(7),3)(t)])
        cov=np.linalg.inv(np.eye(X.shape[1])+np.einsum('ij,ki,il->kjl',X,obs,X))
        a=np.einsum('ij,kjl,kl->ki',X,cov,z@X)
        var=sigma**2*np.einsum('ij,kjl,il->ki',X,cov,X)
    else:
        if name not in ['walk','robust','jumps','strict','bout','empirical','occupancy']:raise KeyError(name)
        a,var=walk(y,r,sigma,name!='walk',name=='jumps')
    return np.where(inside,a,np.nan),np.where(inside,np.sqrt(var),np.nan)

def curves(data,kind,name):
    sigma=SCALE[kind]
    y=data['strict' if name=='strict' else kind]
    a=np.empty_like(y);b=a.copy()
    for sl in PHASES:
        a[:,sl],b[:,sl]=fit(y[:,sl],name,sigma,data[name][:,sl] if name in EXTRA[kind] else None)
    base=med(y[:,:10],3)
    # Approximate median uncertainty under the working Gaussian model. Descriptive only.
    eps=sigma*1.253/np.sqrt(np.isfinite(y[:,:10]).sum(1).clip(1))
    std=np.hypot(b,eps[:,None])
    std[:,:10]=np.nan
    return y,a-base[:,None],np.where(np.isfinite(base[:,None]),std,np.nan),base

def validate(data,ro,kind):
    methods=BASIC+EXTRA[kind]
    sigma=SCALE[kind];rows=[]
    y=data[kind][:,TR]
    for width in (1,3,5,10):
        for centre in (8,18,29,39):
            mask=np.abs(np.arange(49)-centre+.5*(width%2==0))<=(width-1)/2
            assert mask.sum()==width
            pred={}
            for name in methods:
                yy=(data['strict'][:,TR] if name=='strict' else y).copy()
                yy[:,mask]=np.nan
                z=data[name][:,TR].copy() if name in EXTRA[kind] else None
                if z is not None:z[:,mask]=np.nan
                pred[name]=fit(yy,name,sigma,z)
            common=np.logical_and.reduce([np.isfinite(p[0]) for p in pred.values()])
            i,j=np.where(np.isfinite(y)&mask)
            for name,(a,b) in pred.items():
                err=a[i,j]-y[i,j]; band=1.645*np.hypot(sigma,b[i,j])
                rows.append(pd.DataFrame(dict(fish=ro.index[i],trial=j+16,centre=centre+16,gap=width,
                    kind=kind,method=name,observed=y[i,j],predicted=a[i,j],common=common[i,j],
                    error=err,mae=abs(err),mse=err**2,half90=band,
                    cover90=np.where(np.isfinite(band),abs(err)<=band,np.nan))))
    return pd.concat(rows,ignore_index=True).join(ro[['day','series','condition']],on='fish')

def scoreboard(raw):
    results=[]
    for subset,x in [('native',raw),('common',raw[raw.common])]:
        for labels in [[],['condition','gap'],['series']]:
            keys=['cohort','kind','method']+labels
            z=x.dropna(subset=['error'])
            a=z.groupby(keys+['day','fish'])[['error','mae','mse','cover90','half90']].mean()
            b=a.groupby(keys+['day']).mean()
            g=b.groupby(keys)
            res=g.mean().join(g.mae.sem().rename('day_se')).join(g.size().rename('days'))
            res=res.join(a.groupby(keys).size().rename('fish')).join(z.groupby(keys).size().rename('predictions'))
            res=res.join(x.groupby(keys).size().rename('possible'))
            results.append(res.reset_index().assign(subset=subset))
    return pd.concat(results,ignore_index=True)
