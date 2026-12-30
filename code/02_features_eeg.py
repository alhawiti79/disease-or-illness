import os,io,time,urllib.request,numpy as np,concurrent.futures as cf,pandas as pd
from scipy.io import loadmat
from scipy.signal import welch
C=os.environ['CS_WORKDIR']+'/.cache';O='https://s3.amazonaws.com/openneuro.org/ds004504/'
def rd(u):
    for i in range(5):
        try: return urllib.request.urlopen(u,timeout=300).read()
        except Exception as e: err=e;time.sleep(1+i)
    raise err
m=pd.read_csv(io.BytesIO(rd(O+'participants.tsv')),sep='\t')
def f(s):
    b=rd(O+f'derivatives/{s}/eeg/{s}_task-eyesclosed_eeg.set')
    e=loadmat(io.BytesIO(b),struct_as_record=False,squeeze_me=True);e=e.get('EEG') if 'EEG' in e else e
    g=(lambda k:e[k]) if isinstance(e,dict) else (lambda k:getattr(e,k))
    x=np.asarray(g('data'),float);fs=float(g('srate'));
    ff,P=welch(x,fs,nperseg=int(2*fs),axis=1)
    bd=[(.5,4),(4,8),(8,10),(10,13),(13,25),(25,45)];k=(ff>=.5)&(ff<45);tot=P[:,k].sum(1)
    rel=np.array([P[:,(ff>=a)&(ff<b)].sum(1)/tot for a,b in bd])
    q=(ff>=4)&(ff<=13);cog=(P[:,q]*ff[q]).sum(1)/P[:,q].sum(1)
    pr=P[:,k]/tot[:,None];H=-(pr*np.log(pr)).sum(1)
    return np.r_[np.log(rel+1e-9).ravel(),cog,H],x.shape,fs
with cf.ThreadPoolExecutor(3) as ex: R=list(ex.map(f,m.participant_id))
X=np.array([r[0] for r in R]);print(X.shape,np.isfinite(X).all(),R[0][1:],{r[2] for r in R})
np.savez(C+'/f_eeg.npz',X=X,g=m.Group.values.astype(str),age=m.Age.values.astype(float),sex=(m.Gender=='M').values.astype(float),mmse=m.MMSE.values.astype(float))
print(m.groupby('Group')[['Age','MMSE']].mean(),m.groupby('Group').size())
