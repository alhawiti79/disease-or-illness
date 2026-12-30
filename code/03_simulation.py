W=os.environ['CS_WORKDIR'];os.makedirs(W+'/paper2',exist_ok=True)
src='''"""Splitting a healthy-control AUC into illness and disease parts, and projecting it to a clinic."""
import numpy as np
from scipy.stats import norm, rankdata

def auc(a, b, wa=None, wb=None):
    """P(a > b) + 0.5 P(a = b), optionally weighted."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if wa is None and wb is None:
        r = rankdata(np.r_[a, b]); n, m = len(a), len(b)
        return (r[:n].sum() - n * (n + 1) / 2) / (n * m)
    wa = np.ones(len(a)) if wa is None else np.asarray(wa, float)
    wb = np.ones(len(b)) if wb is None else np.asarray(wb, float)
    o = np.argsort(b); bs = b[o]; c = np.r_[0, np.cumsum(wb[o])]
    lo = c[np.searchsorted(bs, a, "left")]; hi = c[np.searchsorted(bs, a, "right")]
    return float((wa * (lo + hi) / 2).sum() / (wa.sum() * wb.sum()))

def z(p, n=None):
    e = 1e-4 if n is None else 1 / (2 * n)
    return norm.ppf(np.clip(p, e, 1 - e))

def split(t, h, o, wt=None, wh=None, wo=None):
    """Healthy-control AUC (AH), illness AUC (B), observed and predicted AUC against the other disease."""
    AH, B, A = auc(t, h, wt, wh), auc(o, h, wo, wh), auc(t, o, wt, wo)
    return dict(AH=AH, B=B, A=A, illness=B - .5, disease=AH - B, share=(B - .5) / (AH - .5), pred=norm.cdf(z(AH) - z(B)))

def boot(fun, groups, n=2000, seed=0):
    """Percentile intervals from resampling persons within each group."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append(fun(*[g[rng.integers(0, len(g), len(g))] for g in groups]))
    if isinstance(out[0], dict):
        return {k: np.nanpercentile([d[k] for d in out], [2.5, 97.5]) for k in out[0]}
    return np.nanpercentile(out, [2.5, 97.5], axis=0)

def clinic_auc(t, m, pi):
    """Clinic AUC from development target scores t, unlabelled clinic scores m and prevalence pi.
    Returns estimate and standard error (placement values, DeLong type)."""
    t, m = np.asarray(t, float), np.asarray(m, float); ms, ts = np.sort(m), np.sort(t)
    v = (np.searchsorted(ms, t, "left") + np.searchsorted(ms, t, "right")) / (2 * len(m))
    u = 1 - (np.searchsorted(ts, m, "left") + np.searchsorted(ts, m, "right")) / (2 * len(t))
    U = v.mean(); se = np.sqrt(v.var(ddof=1) / len(t) + u.var(ddof=1) / len(m))
    return (U - pi / 2) / (1 - pi), se / (1 - pi)
'''
open(W+'/paper2/illness_split.py','w').write(src)
exec(src)
# checks and simulation of the clinic estimator and the split
rng=np.random.default_rng(1)
def dist(kind,mu,sd,n):
    e=rng.standard_normal(n)
    if kind=='skew': e=(rng.gamma(4,1,n)-4)/2
    if kind=='t5': e=rng.standard_t(5,n)/np.sqrt(5/3)
    return mu+sd*e
from scipy.stats import norm
def true(kind,a,b,N=1_000_000): return auc(dist(kind,*a,N),dist(kind,*b,N))
cfg={'equal':((0,1),(1.8,1),[(1.3,1),(.5,1)]),'unequal':((0,1),(2.2,1.5),[(1.5,1.3),(.6,1.2)])}
rows=[]
for shape in ['normal','skew','t5']:
  for nm,(H,T,O) in cfg.items():
    AH=true(shape,T,H);Aj=[true(shape,T,o) for o in O];Bj=[true(shape,o,H) for o in O]
    for a,b in zip(Aj,Bj): rows.append((shape,nm,AH,b,(b-.5)/(AH-.5),a,norm.cdf(norm.ppf(AH)-norm.ppf(b))))
r=pd.DataFrame(rows,columns='shape var AH B share A pred'.split());print(r.round(3).to_string());print('max |pred-A|',(r.pred-r.A).abs().max())
sim=[]
for shape in ['normal','skew','t5']:
  for nm,(H,T,O) in cfg.items():
    A=.5*true(shape,T,O[0])+.5*true(shape,T,O[1])
    for pi in (.05,.2,.4):
      for nt,nm_ in ((50,200),(200,1000)):
        E=[]
        for _ in range(1000):
            t=dist(shape,*T,nt);k=rng.random(nm_)<pi;w=rng.random(nm_)<.5
            m=np.where(k,dist(shape,*T,nm_),np.where(w,dist(shape,*O[0],nm_),dist(shape,*O[1],nm_)))
            E.append(clinic_auc(t,m,pi))
        E=np.array(E);sim.append((shape,nm,pi,nt,nm_,A,E[:,0].mean()-A,E[:,0].std(),E[:,1].mean(),(np.abs(E[:,0]-A)<1.96*E[:,1]).mean()))
sim=pd.DataFrame(sim,columns='shape var pi n_t n_clinic A bias sd se cover'.split());print(sim.round(4).to_string())
sim.to_csv(W+'/paper2/sim_clinic.csv',index=False);r.to_csv(W+'/paper2/sim_split.csv',index=False)
