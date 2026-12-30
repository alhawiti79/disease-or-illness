import numpy as np
from illness_split import auc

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
