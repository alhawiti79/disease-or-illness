import os,glob,re,numpy as np,pandas as pd
from scipy.signal import welch
from scipy.stats import skew,kurtosis
C=os.environ['CS_WORKDIR']+'/.cache'
D=C+'/parkinsons-disease-smartwatch/1.0.0/preprocessed/'
fl=pd.read_csv(D+'file_list.csv')
print(fl.condition.value_counts(), fl.id.is_unique)
print(fl.disease_comment.value_counts().head(25))
def pf(i):
    x=np.fromfile(D+f'movement/{i:03d}_ml.bin','<f4').reshape(132,-1).astype(float)
    f,P=welch(x,100,nperseg=400,axis=1)
    bands=[(.5,3),(3,5),(5,7),(7,9),(9,12),(12,20)]
    tot=P[:,(f>=.5)&(f<=20)].sum(1)+1e-12
    F=[np.log(x.std(1)+1e-8),np.log(np.abs(x).max(1)+1e-8),np.log(np.abs(np.diff(x,axis=1)).mean(1)+1e-8),kurtosis(x,axis=1),np.log(tot)]
    F+=[np.log(P[:,(f>=a)&(f<b)].sum(1)+1e-12) for a,b in bands]
    F=np.array(F).reshape(-1,11,2,6)            # feature,task,wrist,axis
    acc=F[...,:3].mean(-1);gyr=F[...,3:].mean(-1)
    G=np.stack([acc,gyr],-1)                     # feature,task,wrist,sensor
    s=G.mean(2);a=np.abs(G[:,:,0]-G[:,:,1])     # mean and side asymmetry
    return np.r_[s.ravel(),a.ravel()]
X=np.array([pf(i) for i in fl.id]);print(X.shape,np.isfinite(X).all())
np.savez(C+'/f_pads.npz',X=X,g=fl.condition.astype(str).values,age=fl.age.values.astype(float),sex=(fl.gender=='male').values.astype(float))
# gait
G0=C+'/gaitndd/1.0.0/'
d=pd.read_csv(G0+'subject-description.txt',sep='\t');d.columns=['id','group','age','h','w','sex','speed','sev'];d=d.dropna(subset=['id'])
def gf(i):
    a=np.loadtxt(G0+i.strip()+'.ts');a=a[a[:,0]>=20]
    # columns: time, L/R stride, L/R swing, L/R swing%, L/R stance, L/R stance%, double support, double %
    a=a[(a[:,1]<np.median(a[:,1])*1.5)&(a[:,2]<np.median(a[:,2])*1.5)]
    o=[]
    for c in range(1,13):
        v=a[:,c];o+=[np.median(v),v.std()/abs(v.mean()),np.abs(np.diff(v)).mean()/abs(v.mean())]
    o+=[abs(o[0]-o[3]),abs(np.median(a[:,3])-np.median(a[:,4]))]
    return o
X=np.array([gf(i) for i in d.id]);print(X.shape,np.isfinite(X).all(),d.group.value_counts().to_dict(),d.groupby('group').age.mean())
np.savez(C+'/f_gait.npz',X=X,g=d.group.astype(str).values,age=d.age.values.astype(float),sex=(d.sex.str.strip().str.lower()=='m').values.astype(float),sev=pd.to_numeric(d.sev,errors='coerce').values)
# voice
V0=C+'/voiced/1.0.0/';R=[]
for f in sorted(glob.glob(V0+'*-info.txt')):
    t=open(f,errors='ignore').read();g=lambda k:re.search(k+r':\s*(.*)',t).group(1).strip()
    R.append((os.path.basename(f)[:8],g('Diagnosis').lower(),g('Age'),g('Gender').lower()))
v=pd.DataFrame(R,columns=['id','dx','age','sex']);print(v.dx.value_counts());print(open(V0+'voice001.hea').read())
v.to_csv(C+'/voiced_meta.csv',index=False)

from scipy.fft import dct
v=pd.read_csv(C+'/voiced_meta.csv')
def vf(i):
    x=np.fromfile(V0+i+'.dat','<i4').astype(float);x-=x.mean();x/=x.std();fs=8000
    n=int(.04*fs);h=int(.01*fs);fr=np.lib.stride_tricks.sliding_window_view(x,n)[::h]*np.hanning(n)
    A=np.fft.irfft(np.abs(np.fft.rfft(fr,1024,axis=1))**2,axis=1);w=np.hanning(n);aw=np.fft.irfft(np.abs(np.fft.rfft(w,1024))**2)
    r=(A[:,:160]/aw[:160])/(A[:,[0]]/aw[0]);lo,hi=int(fs/450),int(fs/65)
    k=r[:,lo:hi].argmax(1)+lo;pk=np.clip(r[np.arange(len(r)),k],.01,.999);f0=fs/k
    hnr=10*np.log10(pk/(1-pk));rms=np.sqrt((fr**2).mean(1))
    S=np.abs(np.fft.rfft(fr,512,axis=1))**2;ff=np.fft.rfftfreq(512,1/fs)
    mel=lambda z:2595*np.log10(1+z/700);im=lambda z:700*(10**(z/2595)-1)
    e=im(np.linspace(mel(50),mel(4000),28));fb=np.array([np.clip(np.minimum((ff-a)/(b-a),(c-ff)/(c-b)),0,None) for a,b,c in zip(e,e[1:],e[2:])])
    M=dct(np.log(S@fb.T+1e-10),norm='ortho')[:,:13]
    lb=S[:,(ff<1000)].sum(1)/S.sum(1);cen=(S*ff).sum(1)/S.sum(1)
    T=1/f0
    return np.r_[M.mean(0),M.std(0),np.median(f0),np.std(np.log(f0)),np.abs(np.diff(T)).mean()/T.mean(),np.abs(np.diff(rms)).mean()/rms.mean(),hnr.mean(),hnr.std(),lb.mean(),lb.std(),cen.mean(),cen.std()]
X=np.array([vf(i) for i in v.id]);print(X.shape,np.isfinite(X).all())
g=v.dx.str.extract(r'^(healthy|hyperkinetic|hypokinetic|reflux)')[0].values.astype(str);print(pd.Series(g).value_counts().to_dict(),v.groupby(g).age.mean().to_dict(),v.groupby(g).sex.apply(lambda s:(s=='m').mean()).to_dict())
np.savez(C+'/f_voice.npz',X=X,g=g,age=v.age.values.astype(float),sex=(v.sex=='m').values.astype(float))
import urllib.request
