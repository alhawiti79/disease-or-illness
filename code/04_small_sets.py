import warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_score
from joblib import Parallel,delayed
src2='''
def mk(kind,a=100.,seed=0):
    if kind=='LR': return make_pipeline(StandardScaler(),LogisticRegression(alpha=a,class_weight='balanced',max_iter=2000))
    return RandomForestClassifier(400,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=seed,n_jobs=1)
def lin(m,X):
    if hasattr(m,'decision_function'): return m.decision_function(X)
    p=np.clip(m.predict_proba(X)[:,1],1e-3,1-1e-3);return np.log(p/(1-p))
def one_repeat(X,y,rest,kind,seed,k=5):
    """y: 1 target, 0 control, -1 not used in training (scored only). Everybody is scored by models that never saw them."""
    s=np.full(len(y),np.nan);tr=np.where(y>=0)[0];rng=np.random.default_rng(seed);ot=rng.permutation(np.where(y<0)[0])
    for j,(a,b) in enumerate(StratifiedKFold(k,shuffle=True,random_state=seed).split(tr,rest[tr])):
        A,Bv=tr[a],np.r_[tr[b],ot[j::k]];al=100.
        if kind=='LR':
            al=max([1.,10.,100.,1000.],key=lambda c:cross_val_score(mk('LR',c),X[A],y[A],cv=StratifiedKFold(4,shuffle=True,random_state=seed),scoring='roc_auc').mean())
        s[Bv]=lin(mk(kind,al,seed).fit(X[A],y[A]),X[Bv])
    return s
def scores(X,g,target,healthy,kind,mixed=False,R=20):
    y=np.where(g==target,1,np.where(g==healthy,0,0 if mixed else -1))
    S=np.array(Parallel(4)(delayed(one_repeat)(X,y,g if mixed else y.astype(str),kind,s) for s in range(R)))
    return S.mean(0)
def gow(g,Z,groups):
    """Generalised overlap weights that give the groups the same age and sex distribution."""
    k=np.isin(g,groups);F=np.c_[Z[:,0],Z[:,0]**2,Z[:,1]];F=StandardScaler().fit(F[k]).transform(F)
    m=LogisticRegression(alpha=1e-3,max_iter=5000).fit(F[k],g[k]);e=np.clip(m.predict_proba(F),1e-6,1)
    h=1/(1/e).sum(1);w=np.zeros(len(g))
    for c,q in zip(m.classes_,e.T): w[g==c]=(h/q)[g==c]
    return w
'''
exec(src2);open(W+'/paper2/training.py','w').write('import numpy as np\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.model_selection import StratifiedKFold, cross_val_score\nfrom joblib import Parallel, delayed\n'+src2)
def load(n):
    d=np.load(C+f'/f_{n}.npz',allow_pickle=True);return d['X'],d['g'].astype(str),np.c_[d['age'],d['sex']]
cfgD={'pads':('Healthy',["Parkinson's"]),'eeg':('C',['A','F']),'voice':('healthy',['hyperkinetic','hypokinetic','reflux']),'gait':('control',['park','hunt','subjects'])}
SC={};import time;t0=time.time()
for n,(h,Ts) in cfgD.items():
    X,g,Z=load(n)
    for T in Ts:
        for kind in ('LR','RF'):
            for mixed in (False,True):
                SC[(n,T,kind,mixed)]=scores(X,g,T,h,kind,mixed,R=20 if n!='pads' else 10)
        print(n,T,round(time.time()-t0),flush=True)
import pickle;pickle.dump(SC,open(C+'/small_scores.pkl','wb'))
rows=[]
for (n,T,kind,mixed),s in SC.items():
    X,g,Z=load(n);h=cfgD[n][0]
    for o in sorted(set(g)-{T,h}):
        d=split(s[g==T],s[g==h],s[g==o]);ok=np.isfinite(Z).all(1);w=gow(g[ok],Z[ok],[T,h,o]);gg=g[ok];ss=s[ok]
        a=split(*[ss[gg==q] for q in (T,h,o)],*[w[gg==q] for q in (T,h,o)])
        rows.append((n,T,o,kind,'mixed' if mixed else 'healthy',(g==T).sum(),(g==h).sum(),(g==o).sum(),d['AH'],d['B'],d['share'],d['A'],d['pred'],a['AH'],a['B'],a['share'],a['A']))
small=pd.DataFrame(rows,columns='data target other model controls nT nH nO AH B share A pred AH_adj B_adj share_adj A_adj'.split())
small.to_csv(W+'/paper2/small_split.csv',index=False);print(small.round(3).to_string())
