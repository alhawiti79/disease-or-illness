import ast,lightgbm as lgb
db=pd.read_csv(C+'/ptbxl_database.csv');sc=pd.read_csv(C+'/scp_statements.csv',index_col=0);sc=sc[sc.diagnostic==1]
F=np.load(C+'/f_ptb.npz');db=db.set_index(db.ecg_id.astype(int)).loc[F['id']].reset_index(drop=True);XP=F['X']
sup=[set(sc.diagnostic_class[k] for k in ast.literal_eval(d) if k in sc.index) for d in db.scp_codes]
db['sup']=[','.join(sorted(s)) for s in sup];CL=['MI','STTC','CD','HYP']
for c in CL+['NORM']: db[c]=[c in s for s in sup]
db['age']=db.age.where(db.age<=120,90).fillna(db.age.median());db['nrm']=[s=={'NORM'} for s in sup]
use=np.array([len(s)>0 for s in sup]);first=~db.patient_id.duplicated().values
# one record per patient, first with a diagnostic label
idx=db[use].sort_values('ecg_id').drop_duplicates('patient_id').index.values
P=db.loc[idx].copy();XF=XP[idx];print(len(P),P[CL].sum().to_dict(),P.nrm.sum(),P['sup'].value_counts().head(12).to_dict())
fold=P.strat_fold.values
def gb(X,y,seed=0):
    return lgb.LGBMClassifier(n_estimators=500,learning_rate=.04,num_leaves=31,min_child_samples=30,subsample=.8,subsample_freq=1,colsample_bytree=.2,reg_lambda=5,n_jobs=4,random_state=seed,verbose=-1).fit(X,y)
ES={}
tr=fold<=8
for T in CL:
    t=P[T].values;h=P.nrm.values;o=~t&~h&(P[CL].sum(1)>0).values
    m1=gb(XF[tr&(t|h)],t[tr&(t|h)]);m2=gb(XF[tr&(t|h|o)],t[tr&(t|h|o)])
    l=lambda m:m.predict_proba(XF,raw_score=True)
    ES[T]=dict(h=l(m1),m=l(m2),model=m1)
te=fold>8;rows=[]
for T in CL:
    t=P[T].values;h=P.nrm.values
    for c in ('h','m'):
        s=ES[T][c]
        for O in [x for x in CL if x!=T]:
            o=(P['sup']==O).values
            g=np.where(t,'T',np.where(h,'H',np.where(o,'O','-')));k=te&(g!='-')
            d=split(*[s[k&(g==q)] for q in 'THO']);w=gow(g[k],P[['age','sex']].values[k].astype(float),['T','H','O']);gg=g[k];ss=s[k]
            a=split(*[ss[gg==q] for q in 'THO'],*[w[gg==q] for q in 'THO'])
            rows.append((T,O,c,(k&t).sum(),(k&h).sum(),(k&o).sum(),d['AH'],d['B'],d['share'],d['A'],d['pred'],a['AH'],a['B'],a['share'],a['A']))
ecg=pd.DataFrame(rows,columns='target other controls nT nH nO AH B share A pred AH_adj B_adj share_adj A_adj'.split());print(ecg.round(3).to_string())
ecg.to_csv(W+'/paper2/ptb_split.csv',index=False)

src3='''
def transport(sT,sH,sM,xT,xH,xM,pi=None):
    """Label-free target AUC under covariate shift (Li et al. 2023): outcome model, inverse-odds weighting, doubly robust."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.optimize import brentq
    x=np.r_[xT,xH];s=np.r_[sT,sH];y=np.r_[np.ones(len(sT)),np.zeros(len(sH))]
    st=StandardScaler().fit(np.r_[x,xM]);x,xm=st.transform(x),st.transform(xM)
    om=LogisticRegression(alpha=1.,max_iter=3000).fit(x,y);lp,lm=om.decision_function(x),om.decision_function(xm)
    sg=lambda v:1/(1+np.exp(-v));p,pm=sg(lp),sg(lm)
    f=lambda q,w=1.:auc(sM,sM,q*w,(1-q)*w)
    se=LogisticRegression(alpha=1.,max_iter=3000).fit(np.r_[x,xm],np.r_[np.zeros(len(x)),np.ones(len(xm))])
    w=np.exp(np.clip(se.decision_function(x),-8,8))
    iow=auc(s,s,y*w,(1-y)*w)
    # doubly robust: outcome-model value plus weighted correction for pairs in the source
    def parts(sa,wa,sb,wb): return auc(sa,sb,wa,wb)*wa.sum()*wb.sum(),wa.sum()*wb.sum()
    w=w*len(xm)/w.sum();n1,d1=parts(sM,pm,sM,1-pm);n2,d2=parts(s,y*w,s,(1-y)*w);n3,d3=parts(s,p*w,s,(1-p)*w)
    out=dict(OM=n1/d1,IOW=iow,DR=(n1+n2-n3)/(d1+d2-d3))
    if pi is not None:
        c=brentq(lambda c:sg(lm+c).mean()-pi,-60,60);out['OM_prev']=f(sg(lm+c))
    return out
'''
exec(src3);open(W+'/paper2/transport_baseline.py','w').write('import numpy as np\nfrom illness_split import auc\n'+src3)
from sklearn.decomposition import PCA
pc=PCA(5,random_state=0).fit(StandardScaler().fit_transform(XF[tr]));XC=pc.transform(StandardScaler().fit(XF[tr]).transform(XF))
AS=P[['age','sex']].values.astype(float);evl=np.where(te)[0]
def run(T,ctrl,scen,seed):
    r=np.random.default_rng(seed);t=P[T].values;h=P.nrm.values;s=ES[T][ctrl]
    lab=np.array([(P[c].values)[evl] for c in CL]).any(0)|h[evl]
    e=r.permutation(evl[lab]);dv,cl=e[:len(e)//2],e[len(e)//2:]
    if scen=='ill': cl=cl[~h[cl]]
    if scen=='low':            # target thinned to one in ten patients, no healthy people
        cl=cl[~h[cl]];a=cl[t[cl]];b=cl[~t[cl]];cl=np.r_[a[:max(20,int(len(b)/9))],b]
    pi=t[cl].mean();truth=auc(s[cl][t[cl]],s[cl][~t[cl]])
    dt,dh=dv[t[dv]],dv[h[dv]];est,sd=clinic_auc(s[dt],s[cl],pi);cv=lambda i:np.c_[s[i],XC[i],AS[i]]
    tp=transport(s[dt],s[dh],s[cl],cv(dt),cv(dh),cv(cl),pi)
    return dict(target=T,controls=ctrl,scenario=scen,pi=pi,truth=truth,healthy=auc(s[dt],s[dh]),ours=est,se=sd,TT=auc(s[dt],s[cl][t[cl]]),**tp)
res=pd.DataFrame(Parallel(4,prefer='threads')(delayed(run)(T,c,k,i) for T in CL for c in ('h','m') for k in ('ill','low','all') for i in range(100)))
res.to_csv(W+'/paper2/clinic_ptb.csv',index=False)
def summ(res,keys):
    ms=['healthy','OM','OM_prev','IOW','DR','ours'];g=res.groupby(keys)
    return pd.concat([g[['pi','truth']+ms].mean(),pd.DataFrame({'mae_'+m:(res[m]-res.truth).abs().groupby([res[k] for k in keys]).mean() for m in ms})],axis=1)
print(summ(res,['controls','scenario','target']).round(3).to_string());print(summ(res,['controls','scenario']).round(3).to_string())

pickle.dump({T:{k:ES[T][k] for k in 'hm'} for T in CL},open(C+'/ptb_scores.pkl','wb'));P.assign(row=idx).to_pickle(C+'/ptb_P.pkl')
for T in CL: ES[T]['model'].booster_.save_model(C+f'/lgb_{T}_h.txt')
np.save(C+'/ptb_XC.npy',XC)
print(res.groupby(['controls','scenario']).apply(lambda d:pd.Series(dict(cover=((d.ours-d.truth).abs()<1.96*np.hypot(d.se,0)).mean(),TT=d.TT.mean()))))
# prevalence and severity errors, closed form against data
d=res[(res.controls=='h')&(res.scenario=='ill')];print('slope (A-.5)/(1-pi)',((d.ours-.5)/(1-d.pi)).groupby(d.target).mean().round(2).to_dict())

# coverage of the pooled (population) value, and which part of the target set moves the estimate
def pool(T,c,scen):
    t=P[T].values[evl];h=P.nrm.values[evl];lab=np.array([(P[k].values)[evl] for k in CL]).any(0)|h;s=ES[T][c][evl]
    o=lab&~t&(~h if scen!='all' else True);return auc(s[lab&t],s[o])
res['pool']=[pool(*k) for k in zip(res.target,res.controls,res.scenario)]
print(res.groupby(['controls','scenario']).apply(lambda d:pd.Series(dict(cover_pool=((d.ours-d.pool).abs()<1.96*d.se).mean(),se=d.se.mean(),sd=d.groupby('target').ours.std().mean()))).round(3))
# bootstrap intervals for the splits, small data (LR, healthy vs mixed) and ECG
BI=[]
for (n,T,kind,mixed),s in SC.items():
    X,g,Z=load(n);h=cfgD[n][0]
    for o in sorted(set(g)-{T,h}):
        b=boot(split,[s[g==T],s[g==h],s[g==o]],1000);BI.append((n,T,o,kind,'mixed' if mixed else 'healthy',*sum([list(b[k]) for k in ('AH','B','share','A','disease')],[])))
t_=lambda O:(P['sup']==O).values
for T in CL:
    for c in 'hm':
        s=ES[T][c]
        for O in CL:
            if O!=T: b=boot(split,[s[te&P[T].values],s[te&P.nrm.values],s[te&t_(O)&~P[T].values]],1000);BI.append(('ptb',T,O,'GB','mixed' if c=='m' else 'healthy',*sum([list(b[k]) for k in ('AH','B','share','A','disease')],[])))
bi=pd.DataFrame(BI,columns=['data','target','other','model','controls']+[f'{k}_{q}' for k in ('AH','B','share','A','dis') for q in ('lo','hi')])
e2=ecg.assign(data='ptb',model='GB',controls=ecg.controls.map({'h':'healthy','m':'mixed'}))
full=pd.concat([small,e2]).merge(bi,on=['data','target','other','model','controls']);full.to_csv(W+'/paper2/split_all.csv',index=False)
q=full[full.controls=='healthy'];q=q[q.AH_lo>.6]
print(len(q),'pairs AH_lo>.6; share median',q.share.median(),'range',q.share.min(),q.share.max(),'share>.5:',(q.share>.5).mean())
print('pred vs obs: MAE',(q.pred-q.A).abs().mean(),'r',np.corrcoef(q.pred,q.A)[0,1]);print(q.groupby('data').apply(lambda d:pd.Series(dict(n=len(d),share=d.share.median(),share_adj=d.share_adj.median(),AH=d.AH.mean(),A=d.A.mean(),mae=(d.pred-d.A).abs().mean()))).round(3))
print(full[(full.model!='RF')&(full.AH_lo>.6)&(full.controls=='healthy')][['data','target','other','AH','AH_lo','AH_hi','B','share','share_lo','share_hi','A','A_lo','A_hi','A_adj']].round(2).to_string())
