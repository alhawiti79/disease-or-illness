
import pickle
from joblib import Parallel,delayed
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
b=None
ESc=pickle.load(open(C+'/cnn_scores.pkl','rb'));SXc=pickle.load(open(C+'/cnn_chap.pkl','rb'))
print([len(SXc[T]['h']) for T in CL],len(ch),len(ESc['MI']['h']),len(P))
P=pd.read_pickle(C+'/ptb_P.pkl');rows=[]
for T in CL:
    t=P[T].values.astype(bool);hh=P.nrm.values.astype(bool)
    for c in 'hm':
        sc_=np.asarray(ESc[T][c],float)
        for O in CL:
            if O==T: continue
            o=(P['sup']==O).values&~t;d=split(sc_[te&t],sc_[te&hh],sc_[te&o]);bb=boot(split,[sc_[te&t],sc_[te&hh],sc_[te&o]],1000)
            rows.append(dict(target=T,other=O,controls=c,**d,share_lo=bb['share'][0],share_hi=bb['share'][1],A_lo=bb['A'][0],A_hi=bb['A'][1]))
cn=pd.DataFrame(rows);print(cn.round(3).to_csv(index=False,sep='|'));print(cn.groupby('controls')[['AH','share','A']].median(),(cn.pred-cn.A).abs().groupby(cn.controls).mean())
ESo=ES;ES=ESc
rc=pd.DataFrame(Parallel(4,prefer='threads')(delayed(run)(T,c,k,i) for T in CL for c in ('h','m') for k in ('ill','low','all') for i in range(100)));ES=ESo
print(summ(rc,['controls','scenario']).round(3).to_string())
xsc,xcc=external({T:{c:np.asarray(ESc[T][c],float) for c in 'hm'} for T in CL},{T:{c:np.asarray(SXc[T][c],float) for c in 'hm'} for T in CL},'CNN')
e=xsc[~xsc.other.isin(['MI','HYP'])];print(e.round(3).to_csv(index=False,sep='|'));print(e.groupby('controls').share.agg(['median','min','max']))
print(xcc[xcc.scenario=='ill'][['target','controls','pi','truth','healthy','ours','local','local_mae','local_cover','shift','OM','DR']].round(3).to_string())
for n,d_ in (('split',cn),('clinic',rc),('chapman_split',xsc),('chapman_clinic',xcc)): d_.to_csv(W+f'/paper2/cnn_{n}.csv',index=False)
