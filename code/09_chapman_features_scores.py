exec(open(W+'/paper2/ecg_features.py').read())
t0=time.time();fs=sorted(glob.glob(C+'/chap/*.npz')) if 'glob' in globals() and hasattr(glob,'glob') else sorted(_glob.glob(C+'/chap/*.npz'))
def feat(f):
    d=np.load(f);return d['id'],d['age'],d['sex'],d['dx'],[beat(x) if np.abs(x).max()>0 else None for x in d['x']]
R=Parallel(4)(delayed(feat)(f) for f in fs)
cid,cage,csex,cdx=[np.concatenate([r[i] for r in R]) for i in range(4)];ff=sum([r[4] for r in R],[]);ok=np.array([x is not None and np.isfinite(x).all() for x in ff])
XCh=np.stack([x for x,k in zip(ff,ok) if k]);ch=pd.DataFrame(dict(id=cid,age=pd.to_numeric(pd.Series(cage),errors='coerce'),sex=(csex=='Male').astype(float),dx=cdx,pos=np.arange(len(cid))))[ok].reset_index(drop=True)
np.savez(C+'/f_chap.npz',X=XCh);ch.to_pickle(C+'/chap_meta.pkl');print(len(ok),(~ok).sum(),time.time()-t0)
n_=pd.read_csv(urllib.request.urlopen('https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0/ConditionNames_SNOMED-CT.csv'));print(n_.to_string())
cnt=Counter=__import__('collections').Counter(c for d in ch.dx for c in d.split(','));print(cnt.most_common(70))

MAP={'MI':'164865005 54329005 57054005','STTC':'164934002 59931005 429622005 428750005 55930002 164930006 164931005',
'CD':'270492004 713427006 713426002 59118001 164909002 733534002 6374002 445118002 698252002 233917008 195042002 54016002 28189009 27885002 74390002 195060002','HYP':'164873001 89792004 446358003','VOLT':'55827005',
'RHY':'164889003 164890007 426761007 427084000 713422000 233896004 233897008'}
MAP={k:set(v.split()) for k,v in MAP.items()};ds=[set(d.split(',')) for d in ch.dx]
for k,v in MAP.items(): ch[k]=[bool(d&v) for d in ds]
ch['nrm']=[d<={'426783006','426177001'} for d in ds];A=(ch.age>=18).values
print('adults',A.sum(),ch[A][list(MAP)+['nrm']].sum().to_dict())
import lightgbm as lgb
SX={}
for T in CL:
    t=P[T].values;h=P.nrm.values;o=~t&~h&(P[CL].sum(1)>0).values;m2=gb(XF[tr&(t|h|o)],t[tr&(t|h|o)]);assert np.allclose(m2.predict_proba(XF[:50],raw_score=True),ES[T]['m'][:50])
    SX[T]=dict(h=ES[T]['model'].predict_proba(XCh,raw_score=True),m=m2.predict_proba(XCh,raw_score=True))
pickle.dump(SX,open(C+'/chap_scores.pkl','wb'));ch.to_pickle(C+'/chap_meta.pkl')
KS=['MI','STTC','CD','HYP','RHY'];only=lambda k:ch[k].values&~ch[[x for x in KS if x!=k]].any(axis=1).values&~ch.VOLT.values
