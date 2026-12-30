import inspect
def run_small(n,T,kind,mixed,seed):
    X,g,Z=load(n);s=SC[(n,T,kind,mixed)];h=cfgD[n][0];r=np.random.default_rng(seed);dv=np.zeros(len(g),bool)
    for q in np.unique(g):
        i=r.permutation(np.where(g==q)[0]);dv[i[:len(i)//2]]=1
    cl=r.permutation(np.where(~dv&(g!=h))[0]);a=cl[g[cl]==T];b=cl[g[cl]!=T]
    k={'pads':len(b),'eeg':len(b),'voice':len(a)}[n];cl=np.r_[a[:k],b]          # target at most half of the clinic
    dt=np.where(dv&(g==T))[0];dh=np.where(g==h)[0]
    pi=(g[cl]==T).mean();truth=auc(s[cl][g[cl]==T],s[cl][g[cl]!=T]);oth=(g!=T)&(g!=h)
    Zs=np.nan_to_num(Z,nan=60.);cv=lambda i:np.c_[s[i],Zs[i]]
    est,se=clinic_auc(s[dt],s[cl],pi);tp=transport(s[dt],s[dh],s[cl],cv(dt),cv(dh),cv(cl),pi)
    return dict(data=n,target=T,model=kind,controls='m' if mixed else 'h',scenario='ill',pi=pi,n_t=len(dt),n_c=len(cl),truth=truth,pool=auc(s[g==T],s[oth]),healthy=auc(s[dt],s[dh]),ours=est,se=se,**tp)
rs=pd.DataFrame(Parallel(2,prefer='threads')(delayed(run_small)(n,T,'LR',m,i) for n,T in (('pads',"Parkinson's"),('eeg','A'),('voice','hypokinetic')) for m in (False,True) for i in range(200)))
rs.to_csv(W+'/paper2/clinic_small.csv',index=False)
print(summ(rs,['data','controls']).round(3).to_string());print(rs.groupby(['data','controls']).apply(lambda d:pd.Series(dict(nt=d.n_t.mean(),nc=d.n_c.mean(),pool=d.pool.mean(),cover=((d.ours-d.pool).abs()<1.96*d.se).mean(),se=d.se.mean(),sd=d.ours.std()))).round(3))
