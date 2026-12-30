import os,numpy as np,time
from scipy.signal import butter,sosfiltfilt,find_peaks
from joblib import Parallel,delayed
W=os.environ['CS_WORKDIR'];C=W+'/.cache'
src='''
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks
SOS=butter(3,[.5,40],btype='band',fs=100,output='sos')
SQ=butter(3,[8,25],btype='band',fs=100,output='sos')
def beat(x):
    """x: 1000 x 12 at 100 Hz in microvolts. Median beat (12 leads, -250 to +450 ms) and rhythm features, in mV."""
    x=np.nan_to_num(x.astype(float))/1000;x=sosfiltfilt(SOS,x,axis=0)
    e=np.convolve(np.abs(sosfiltfilt(SQ,x[:,[0,1,6,7,8,9,10,11]],axis=0)).sum(1),np.ones(9)/9,'same')
    pk,_=find_peaks(e,height=.35*np.quantile(e,.98),distance=30)
    pk=pk[(pk>=27)&(pk<=950)]
    if len(pk)<3: return None
    q=[p-4+np.argmax(np.abs(x[p-4:p+5,1]-np.median(x[:,1]))+np.abs(x[p-4:p+5,7])) for p in pk]
    q=[p for p in q if p>=25 and p<=954]
    if len(q)<3: return None
    b=np.median([x[p-25:p+45] for p in q],0);b=b-np.median(b[8:14],0)
    rr=np.diff(q)/100;res=np.median([np.abs(x[p-25:p+45]-np.median(x[p-20:p-10],0)-b).mean() for p in q])
    amp=np.r_[b.max(0),b.min(0),np.abs(np.diff(b,axis=0)).max(0),b[33:37].mean(0),b[45:65].max(0),b[45:65].min(0)]
    w=(np.abs(np.diff(b,axis=0)).sum(1)>.25*np.abs(np.diff(b,axis=0)).sum(1).max()).sum()
    return np.r_[b.T.ravel(),amp,np.median(rr),rr.std(),np.abs(np.diff(rr)).mean() if len(rr)>1 else 0,w,res].astype(np.float32)
'''
exec(src);open(W+'/paper2/ecg_features.py','w').write(src)
d=np.load(C+'/ptbxl100.npz');x=d['x'];t=time.time()
def chunk(a): return [beat(r) for r in a]
o=sum(Parallel(4)(delayed(chunk)(a) for a in np.array_split(x,60)),[])
ok=np.array([r is not None for r in o]);X=np.stack([r for r in o if r is not None])
np.savez(C+'/f_ptb.npz',X=X,id=d['id'][ok]);print(X.shape,(~ok).sum(),np.isfinite(X).all(),time.time()-t)
