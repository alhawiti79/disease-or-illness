SX=pickle.load(open(C+'/chap_scores.pkl','rb'));KS=['MI','STTC','CD','HYP','RHY']
only=lambda k:ch[k].values&~ch[[x for x in KS if x!=k]].any(axis=1).values&~ch.VOLT.values
Zc=np.nan_to_num(ch[['age','sex']].values.astype(float),nan=60.);XCc=pc.transform(StandardScaler().fit(XF[tr]).transform(XCh))
def external(ES_,SX_,tag,Bptb=None,tp_=True):
    rows=[];cl2=[]
    for T in CL:
        t=ch[T].values&A;h=ch.nrm.values&A
        for c in 'hm':
            s=SX_[T][c];sd=ES_[T][c]
            for O in KS:
                if O==T: continue
                o=only(O)&A;g=np.where(t,'T',np.where(h,'H',np.where(o,'O','-')));d=split(s[t],s[h],s[o]);w=gow(g,Zc,['T','H','O']);a=split(s[t],s[h],s[o],w[t],w[h],w[o])
                rows.append((T,O,c,t.sum(),h.sum(),o.sum(),d['AH'],d['B'],d['share'],d['A'],d['pred'],a['share'],a['A']))
            dt=evl[P[T].values[evl]];dh=evl[P.nrm.values[evl]]
            for scen in ('ill','all'):
                ci=np.where(A&((~h) if scen=='ill' else np.ones(len(h),bool))&~((T=='HYP')&ch.VOLT.values&~ch.HYP.values))[0];ct=t[ci];pi=ct.mean()
                r=np.random.default_rng(0);cs=ci[r.permutation(len(ci))[:3000]]
                est,se=clinic_auc(sd[dt],s[ci],pi);loc=[clinic_auc(s[r.choice(ci[ct],100,replace=False)],s[ci],pi) for _ in range(200)]
                tp=transport(sd[dt],sd[dh],s[cs],np.c_[sd[dt],XC[dt],AS[dt]],np.c_[sd[dh],XC[dh],AS[dh]],np.c_[s[cs],XCc[cs],Zc[cs]],pi)
                tru=auc(s[ci][ct],s[ci][~ct]);L=np.array(loc)
                cl2.append(dict(target=T,controls=c,scenario=scen,n=len(ci),pi=pi,truth=tru,healthy=auc(sd[dt],sd[dh]),ours=est,se=se,local=L[:,0].mean(),local_sd=L[:,0].std(),local_mae=np.abs(L[:,0]-tru).mean(),local_cover=(np.abs(L[:,0]-tru)<1.96*L[:,1]).mean(),shift=auc(sd[dt],s[t]),**tp))
    xs=pd.DataFrame(rows,columns='target other controls nT nH nO AH B share A pred share_adj A_adj'.split()).assign(model=tag);xc=pd.DataFrame(cl2).assign(model=tag)
    return xs,xc
xs,xc=external(ES,SX,'GB')
xs.to_csv(W+'/paper2/chapman_split.csv',index=False);xc.to_csv(W+'/paper2/chapman_clinic.csv',index=False)
print(xs.drop(columns='model').round(3).to_string());print(xc.drop(columns='model').round(3).to_string())
