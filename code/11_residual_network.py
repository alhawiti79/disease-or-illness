
import os,time,glob,numpy as np,pandas as pd,torch,torch.nn as nn,pickle
C=os.environ['CS_WORKDIR']+'/.cache';torch.set_num_threads(4)
P=pd.read_pickle(C+'/ptb_P.pkl');d=np.load(C+'/ptbxl100.npz')
def prep(x): x=x.astype(np.float32)/1000;x=x-np.median(x,1,keepdims=True);return torch.from_numpy(np.clip(x,-5,5).transpose(0,2,1).copy())
X=prep(d['x'][P.row.values])
class B(nn.Module):
    def __init__(s,a,b,st):
        super().__init__();s.f=nn.Sequential(nn.Conv1d(a,b,7,st,3,bias=False),nn.BatchNorm1d(b),nn.ReLU(),nn.Dropout(.1),nn.Conv1d(b,b,7,1,3,bias=False),nn.BatchNorm1d(b));s.k=nn.Sequential(nn.Conv1d(a,b,1,st,bias=False),nn.BatchNorm1d(b))
    def forward(s,x): return torch.relu(s.f(x)+s.k(x))
def net(): return nn.Sequential(nn.Conv1d(12,32,11,2,5,bias=False),nn.BatchNorm1d(32),nn.ReLU(),B(32,48,2),B(48,64,2),B(64,96,2),B(96,128,2),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(128,1))
fold=P.strat_fold.values;CL=['MI','STTC','CD','HYP'];out=pickle.load(open(C+'/cnn_scores.pkl','rb'))
def fit(sel,y,ep=10,seed=0):
    torch.manual_seed(seed);m=net();i=np.where(sel)[0];Y=torch.tensor(y.astype(np.float32));opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2);n=int(np.ceil(len(i)/128));sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=ep*n);r=np.random.default_rng(seed)
    L=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((~y[i]).sum()/y[i].sum())))
    for e in range(ep):
        m.train()
        for b in np.array_split(r.permutation(i),n):
            opt.zero_grad();L(m(X[b])[:,0],Y[b]).backward();opt.step();sch.step()
    return m
def pred(m,X):
    m.eval()
    with torch.no_grad(): return np.concatenate([m(X[j:j+512])[:,0].numpy() for j in range(0,len(X),512)])
t0=time.time()
for T in CL:
    t=P[T].values.astype(bool);h=P.nrm.values.astype(bool);o=~t&~h&(P[CL].sum(axis=1)>0).values;out.setdefault(T,{})
    for c,s in (('h',t|h),('m',t|h|o)):
        if c in out[T]: continue
        m=fit((fold<=8)&s,t);out[T][c]=pred(m,X);torch.save(m.state_dict(),C+f'/cnn_{T}_{c}.pt');pickle.dump(out,open(C+'/cnn_scores.pkl','wb'));print(T,c,round(time.time()-t0),flush=True)
ch=pd.read_pickle(C+'/chap_meta.pkl');xs=np.concatenate([np.load(f)['x'] for f in sorted(glob.glob(C+'/chap/[0-9][0-9].npz'))])[ch.pos.values];sx={T:{} for T in CL}
for T in CL:
    for c in 'hm':
        m=net();m.load_state_dict(torch.load(C+f'/cnn_{T}_{c}.pt'));sx[T][c]=np.concatenate([pred(m,prep(xs[j:j+4000])) for j in range(0,len(xs),4000)])
pickle.dump(sx,open(C+'/cnn_chap.pkl','wb'));print('done',time.time()-t0)
