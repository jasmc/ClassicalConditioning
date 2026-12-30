"""Descriptive inter-pass checks. Index units stay local to each anatomical stack."""
import struct

import numpy as np
from scipy import fft, ndimage


def saved_stack(buf):
    """Uncompressed, single-strip, zero-based planes from this acquisition series."""
    if buf[:4]!=b'II*\0':
        raise ValueError("Unexpected fine-stack signature")
    pos=struct.unpack_from('<I',buf,4)[0]
    seen=set()
    images=[]
    while pos:
        if pos in seen:
            raise ValueError("Circular IFD chain")
        seen.add(pos)
        n=struct.unpack_from('<H',buf,pos)[0]
        end=pos+2+n*12
        t={k:v for k,fmt,count,v in struct.iter_unpack('<HHII',buf[pos+2:end]) if count==1}
        if (t[256],t[257],t[258],t[259],t[339],t[279])!=(625,398,64,1,3,1990000):
            raise ValueError("Unexpected fine stack storage")
        images.append(np.frombuffer(buf,dtype='<f8',count=398*625,offset=t[273]).reshape(398,625))
        pos=struct.unpack_from('<I',buf,end)[0]
    if len(images)!=153:
        raise ValueError("Unexpected number of fine planes")
    return np.array(images)


def filtered(image):
    return ndimage.median_filter(image.astype("f4"),size=3)


def stable_mask(newest, variant="current"):
    """Match the historical direction of time and Boolean derivative expression."""
    old=variant=="earlier"
    if variant not in ("earlier","current","symmetric","strict") or len(newest)!=(79 if old else 119):
        raise ValueError("Unexpected history")
    def mean(a):
        return a.mean(axis=1).mean(axis=1)
    all_light=mean(newest)
    if all_light.mean()<=0:
        return np.zeros(len(newest),bool)
    threshold,derivative=(2,3) if variant=="strict" else (6,10)
    good=(abs(all_light-all_light.mean())/all_light.mean()*100)<threshold
    if not old:
        for edge in (newest[:,:50],newest[:,-50:],newest[:,:,:50],newest[:,:,-50:]):
            good[1:] &= abs(np.diff(mean(edge)))<derivative
        delta=np.diff(all_light)
        good[1:] &= (abs(delta) if variant=="symmetric" else delta)<derivative
    good[:3]=False
    good[-3:]=False
    length=42 if old else 40
    positions=np.flatnonzero(np.convolve(good[::-1],np.ones(length,int),"valid")==length)
    keep=np.zeros_like(good)
    if len(positions):
        start=positions[0]+int(old)
        keep[start:start+40]=True
    return keep[::-1]


def coefficient(full, kernel):
    """Mathematical TM_CCOEFF_NORMED over every valid translation, float64."""
    h,w=kernel.shape
    def sums(arr):
        a=np.pad(arr.cumsum(0).cumsum(1),((1,0),(1,0)))
        return a[h:,w:]-a[:-h,w:]-a[h:,:-w]+a[:-h,:-w]
    x=full.astype(float)
    ref=kernel.astype(float)
    ref-=ref.mean()
    scale=(sums(x*x)-sums(x)**2/ref.size)*np.sum(ref*ref)
    if np.min(scale)<=0:
        raise ValueError("No contrast")
    spec=fft.rfft2(x)*fft.rfft2(ref,s=x.shape).conj()
    return fft.irfft2(spec,s=x.shape)[:scale.shape[0],:scale.shape[1]]/np.sqrt(scale)


def old_peak(mean,stack,prior,half):
    kernel=filtered(mean)[19:-19,31:-31]
    scores=[]
    for z in range(max(0,prior-half),min(len(stack),prior+half+1)):
        a=coefficient(stack[z],kernel)
        y,x=np.unravel_index(a.argmax(),a.shape)
        scores.append((a[y,x],z,a[0].argmax(),a[1].argmax(),y,x))
    scores.sort(key=lambda t:-t[0])
    r,z,x0,x1,y,x=scores[0]
    return dict(z=z,r=r,margin=r-scores[1][0],x0=x0,x1=x1,joint_row=y,joint_col=x)


def request_um(observed,reference):
    return int(np.clip(3*(observed-reference),-5,5))


def small_band(a):
    s=np.log1p(a[:396,:624].reshape(132,3,208,3).mean(axis=(1,3)))
    return ndimage.gaussian_filter(s,.72)-ndimage.gaussian_filter(s,3.8)


class Profiles:
    """Fix the template crop across depth. Cache its Fourier transform per plane."""
    def __init__(self,layers,margin):
        self.margin=margin
        self.z=np.array(list(layers))
        self.templates=[]
        for a in layers.values():
            self.shape=a.shape
            ref=a[margin:-margin,margin:-margin].astype(float)
            ref-=ref.mean()
            self.h,self.w=ref.shape
            self.templates.append(fft.rfft2(ref/np.sqrt((ref*ref).sum()),s=self.shape).conj())

    def score(self,image):
        x=image.astype(float)
        assert x.shape==self.shape
        h,w=self.h,self.w
        def sums(arr):
            p=np.pad(arr.cumsum(0).cumsum(1),((1,0),(1,0)))
            return p[h:,w:]-p[:-h,w:]-p[h:,:-w]+p[:-h,:-w]
        scale=np.sqrt(np.maximum(0,sums(x*x)-sums(x)**2/(h*w)))
        if np.any(scale==0):
            raise ValueError("No contrast")
        spectrum=fft.rfft2(x)
        n=2*self.margin+1
        values=[]
        for spec in self.templates:
            block=fft.irfft2(spectrum*spec,s=x.shape)[:n,:n]/scale
            i,j=np.unravel_index(block.argmax(),block.shape)
            values.append((block[i,j],i-self.margin,j-self.margin))
        return np.asarray(values)


def peak(z,profile):
    scores=profile[:,0]
    i=scores.argmax()
    edge=i==0 or i==len(scores)-1
    pos=float(z[i])
    if not edge:
        l,m,r=scores[i-1:i+2]
        if l-2*m+r<0:
            pos+=.5*(l-r)/(l-2*m+r)
    return dict(z=int(z[i]),pos=pos,r=scores[i],gap=scores[i]-np.partition(scores,-2)[-2],
                dy=int(profile[i,1]),dx=int(profile[i,2]),edge=bool(edge))


def split(t,y):
    """Exploratory change point. The candidate is the first page after a split."""
    t=np.asarray(t)
    y=np.asarray(y,dtype=float)
    if len(t)!=len(y) or not np.isfinite(y).all() or np.any(np.diff(t)<=0):
        raise ValueError("Invalid trace")
    rms=lambda a:float(np.sqrt(np.mean(a*a)))
    fits=[]
    for start in range(-4,19):
        a,b=y[t<start],y[t>=start]
        if min(len(a),len(b))<8:
            continue
        fits.append((rms(y-np.where(t<start,a.mean(),b.mean())),start,a.mean(),b.mean()))
    if not fits:
        raise ValueError("Insufficient page support")
    error,first,before,after=min(fits)
    return dict(first=first,before=before,after=after,change=after-before,step_rmse=error,
                flat_rmse=rms(y-y.mean()),line_rmse=rms(y-np.polyval(np.polyfit(t,y,1),t)))
