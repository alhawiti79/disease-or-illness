import os
W=os.environ['CS_WORKDIR']

import matplotlib.pyplot as plt
def apply_figure_style(): plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
def panel_letter(ax, letter, dx=-.18, dy=1.02): ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
def check_figure(*a, **k): pass
import matplotlib.pyplot as plt
from scipy.stats import norm
apply_figure_style()
FG=W+'/paper2/figures/';os.makedirs(FG,exist_ok=True)
CH,CO,CT='#7A8594','#D9770B','#1F4E9E'
import pandas as pd, numpy as np
D=W+'/paper2/'
s=pd.read_csv(D+'split_all.csv');cs=pd.read_csv(D+'chapman_split.csv');cc=pd.read_csv(D+'chapman_clinic.csv');cp=pd.read_csv(D+'clinic_ptb.csv')
for m in ['healthy','ours','OM','IOW','DR','OM_prev']: cp['e_'+m]=(cp[m]-cp.truth).abs()
q2=cp.groupby(['controls','scenario']).mean(numeric_only=True);b=np.linspace(.5,.99,300)
def arr(x0,x1,y,t,c):
    a.annotate('',(x1,y),(x0,y),arrowprops=dict(arrowstyle='<->',color=c,lw=1.1,shrinkA=0,shrinkB=0));a.text((x0+x1)/2,y-.018,t,ha='center',va='top',fontsize=8,color=c)

fig,ax=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained')
a=ax[0];x=np.linspace(-3.2,6.6,500);mu=dict(H=0,O=1.7,T=3.4)
for k,c,ls in (('H',CH,'-'),('O',CO,'--'),('T',CT,'-')):
    y=norm.pdf(x-mu[k]);a.plot(x,y,color=c,lw=1.8,ls=ls);a.fill_between(x,y,color=c,alpha=.13,lw=0)
for k,t,c,dx in (('H','Healthy','#5A6472',-.1),('O','Other\ndisease','#A85B06',0),('T','Target\ndisease',CT,.15)): a.text(mu[k]+dx,.415,t,ha='center',color=c)
for k,c in (('H',CH),('O',CO),('T',CT)): a.plot([mu[k]]*2,[0,-.04],color=c,lw=.8,ls=':')
arr(0,1.65,-.05,'illness',"#A85B06");arr(1.75,3.4,-.05,'disease',CT);arr(0,3.4,-.145,'what the healthy-control AUC sees','#333333')
a.set_ylim(-.22,.52);a.set_xlim(-3.2,6.6);a.set_yticks([]);a.set_xticks([]);a.set_xlabel('Classifier score');a.spines['left'].set_visible(False);panel_letter(a,'a',dx=-.02)
a=ax[1]
for AH,c,ls in ((.98,'#12305F','-'),(.95,'#1F4E9E','--'),(.90,'#4F7FC9','-.'),(.85,'#6F94CC',':')): a.plot(b,norm.cdf(norm.ppf(AH)-norm.ppf(b)),color=c,ls=ls,lw=1.8,label=f'{AH:.2f}')
a.axhline(.5,color='#6B6B6B',lw=.7);a.set_xlabel('AUC, other disease against healthy');a.set_ylabel('AUC, target against other disease')
a.set_ylim(0,1.02);a.set_xlim(.485,1.0);a.legend(title='AUC, target against healthy',loc='lower left',alignment='left',ncols=2);panel_letter(a,'b')
fig.savefig(FG+'fig1.png');check_figure(fig,FG+'fig1.png',7.2,7);plt.close(fig)

from matplotlib.lines import Line2D

# Methods: fig2.png
# 1. Healthy-control training; logistic regression on the small sets, boosted trees on PTB-XL
# 2. Keep pairs whose AUC against healthy has a lower 95% limit above 0.60
# 3. Bars are 95% percentile intervals from 1,000 bootstrap samples of persons
nm={"Parkinson's":"Parkinson's",'Atypical Parkinsonism':'atypical parkinsonism','Essential Tremor':'essential tremor','Multiple Sclerosis':'multiple sclerosis','Other Movement Disorders':'other movement disorders','A':"Alzheimer's",'F':'frontotemporal dementia','park':"Parkinson's",'hunt':"Huntington's",'subjects':'ALS','STTC':'ST/T change','CD':'conduction','HYP':'hypertrophy','MI':'infarction'}
lab=lambda k:nm.get(k,k)
f2=s[(s.controls=='healthy')&(s.AH_lo>.6)&(s.model!='RF')].copy()
secs=[('pads','Smartwatch'),('gait','Gait'),('eeg','EEG'),('voice','Voice'),('ptb','ECG (PTB-XL)')]
mk_={'pads':('o','Smartwatch'),'gait':('s','Gait'),'eeg':('^','EEG'),'voice':('D','Voice'),'ptb':('v','PTB-XL')}
cl_={'pads':'#D9770B','gait':'#6B6B6B','eeg':'#8E44AD','voice':'#0F8B8D','ptb':'#1F4E9E'}
C1=cs[(cs.controls=='h')&~cs.other.isin(['MI','HYP'])]
q=f2;p1=s[s.data=='ptb'].pivot(index=['target','other'],columns='controls',values=['AH','share','A'])

def fig2():
    fig,ax=plt.subplots(1,2,figsize=(6.95,6.8),layout='constrained',sharey=True)
    y=0;yt=[];yl=[]
    for d_,t in secs:
        g=f2[f2.data==d_];ax[0].text(-.74,y,t,va='center',ha='left',fontsize=9,fontweight='bold',bbox=dict(fc='white',ec='none',pad=1.2),zorder=5);y+=1
        for r in g.itertuples():
            T=lab(r.target);T=T[0].upper()+T[1:];yt.append(y);yl.append(f'{T} v {lab(r.other)}')
            ax[0].plot([r.share_lo,min(r.share_hi,1.75)],[y,y],color=CO,lw=1.2)
            if r.share_hi>1.75: ax[0].plot(1.75,y,'>',color=CO,ms=4)
            ax[0].plot(r.share,y,'o',color=CO,ms=4.5)
            ax[1].plot([r.A_lo,r.A_hi],[y,y],color=CT,lw=1.2);ax[1].plot([r.AH_lo,r.AH_hi],[y,y],color=CH,lw=1.2);ax[1].plot(r.AH,y,'D',mfc='white',mec=CH,ms=5);ax[1].plot(r.A,y,'o',color=CT,ms=4)
            y+=1
        y+=.35
    ax[0].set_yticks(yt,yl);ax[0].set_ylim(y-.4,-.8)
    ax[0].axvline(0,color='#6B6B6B',lw=.7);ax[0].axvline(1,color='#6B6B6B',lw=.7,ls='--');ax[1].axvline(.5,color='#6B6B6B',lw=.7)
    ax[0].set_xlim(-.78,1.85);ax[0].set_xlabel('Illness share');ax[1].set_xlabel('AUC');ax[1].set_xlim(.1,1.03)
    for a in ax: a.grid(axis='x',color='#E6E6E6',lw=.6);a.set_axisbelow(True);a.tick_params(axis='y',length=0)
    fig.legend(handles=[Line2D([],[],marker='D',mfc='white',mec=CH,color=CH,ms=5,label='AUC against healthy'),Line2D([],[],marker='o',color=CT,ms=4,label='AUC against the other disease')],loc='outside lower right',ncols=2)
    panel_letter(ax[0],'a',dx=-.05,dy=1.0);panel_letter(ax[1],'b',dx=-.05,dy=1.0)
    fig.savefig(FG+'fig2.png');check_figure(fig,FG+'fig2.png',7.2,7);plt.close(fig)
def fig3():
    fig,ax=plt.subplots(1,3,figsize=(7.0,3.05),layout='constrained',width_ratios=[1.2,1,1]);a=ax[0]
    a.plot([.15,1],[.15,1],color='#6B6B6B',lw=.7);H=[]
    for d_,(m,l) in mk_.items(): g=q[q.data==d_];H+=a.plot(g.pred,g.A,m,ms=4.5,mfc=cl_[d_],mec='white',mew=.5,label=l)
    H+=a.plot(C1.pred,C1.A,'X',ms=5.5,mfc='#12305F',mec='white',mew=.5,label='Chapman')
    a.set_xlabel('Predicted AUC');a.set_ylabel('Observed AUC');a.set_xlim(.15,1.02);a.set_ylim(.15,1.02);a.set_xticks([.2,.4,.6,.8,1]);a.set_yticks([.2,.4,.6,.8,1])
    for a,k,c,l in ((ax[1],'share',CO,'Illness share'),(ax[2],'A',CT,'AUC against other disease')):
        for i in range(len(p1)): a.plot([0,1],[p1[k,'healthy'].iloc[i],p1[k,'mixed'].iloc[i]],color=c,lw=.9,alpha=.55,marker='o',ms=3)
        a.plot([0,1],[p1[k,'healthy'].median(),p1[k,'mixed'].median()],color='black',lw=2.2,marker='_',ms=12,mew=2.2)
        a.set_xticks([0,1],['healthy','mixed']);a.set_xlabel('Training controls');a.set_ylabel(l);a.set_xlim(-.25,1.25)
    ax[1].set_ylim(-.03,1.02);fig.legend(handles=H,loc='outside lower left',ncols=6,columnspacing=1,handletextpad=.2)
    for a,l in zip(ax,'abc'): panel_letter(a,l,dx=-.2)
    fig.savefig(FG+'fig3.png');check_figure(fig,FG+'fig3.png',7.2,7);plt.close(fig)
fig2();fig3()
# fig4 clinic estimates, PTB-XL
# Methods: fig4.png
# 1. 100 random halves of the PTB-XL test folds: development half (labels used) and clinic half (labels hidden)
# 2. Each point is the mean estimate over the 100 splits; the tick is the labelled clinic AUC
S1=[('truth','Labelled clinic AUC','|','black'),('healthy','Healthy-control AUC','D',CH),('OM','Transport, outcome model','s','#D9770B'),('DR','Transport, doubly robust','^','#A85B06'),('ours','Proposed, no clinic labels','o',CT)]
def fig4():
    fig,ax=plt.subplots(1,3,figsize=(7.0,3.0),layout='constrained',width_ratios=[1,1,1.05])
    for a,c,l in ((ax[0],'h','healthy-trained'),(ax[1],'m','mixed-trained')):
        g=cp[(cp.controls==c)&(cp.scenario=='ill')].groupby('target').mean(numeric_only=True).loc[['MI','STTC','CD','HYP']]
        for i,(T,r) in enumerate(g.iterrows()):
            for (k,_,m,col),dy in zip(S1,(0,.0,-.2,.2,0)):
                a.plot(r[k],i+dy,m,color=col,mfc=('white' if k=='healthy' else col),ms=(15 if k=='truth' else 5),mew=(2 if k=='truth' else 1.1),zorder=(1 if k=='truth' else 3))
        a.set_yticks(range(4),['Infarction','ST/T change','Conduction','Hypertrophy'] if c=='h' else ['']*4);a.set_ylim(3.5,-.5);a.set_xlim(.68,1.0);a.set_xlabel('Clinic AUC');a.set_title(l);a.grid(axis='x',color='#E6E6E6',lw=.6);a.set_axisbelow(True)
    a=ax[2];ms=['healthy','OM','DR','ours']
    for j,(sc,l) in enumerate((('all','all patients'),('ill','ill patients'),('low','ill, 10%\nprevalence'))):
        r=q2.loc[('h',sc)]
        for k,off in zip(ms,(-.27,-.09,.09,.27)):
            sp=[z_ for z_ in S1 if z_[0]==k][0];a.bar(j+off,r['e_'+k],.17,color=('white' if k=='healthy' else sp[3]),edgecolor=sp[3],hatch={'OM':'//','DR':'..'}.get(k,''),lw=1) if False else a.plot([j+off]*2,[0,r['e_'+k]],color=sp[3],lw=1);a.plot(j+off,r['e_'+k],sp[2],color=sp[3],mfc=('white' if k=='healthy' else sp[3]),ms=5)
    a.set_xticks([0,1,2],['all\npatients','ill\nonly','ill, 10%\ntarget']);a.set_ylabel('Mean absolute error');a.set_ylim(0,.26);a.set_xlabel('Clinic, healthy-trained')
    fig.legend(handles=[Line2D([],[],marker=m,color=c,mfc=('white' if k=='healthy' else c),ls='',ms=(9 if k=='truth' else 5),mew=(2 if k=='truth' else 1.1),label=l) for k,l,m,c in S1],loc='outside lower center',ncols=3)
    for a,l in zip(ax,'abc'): panel_letter(a,l,dx=-.1)
    fig.savefig(FG+'fig4.png');check_figure(fig,FG+'fig4.png',7.2,7);plt.close(fig)
fig4()


# Methods: fig5.png
# 1. PTB-XL classifiers scored 42,963 Chapman adults, no refitting
# 2. a: illness share per target-comparator pair by training controls; rhythm disorders were not among PTB-XL training controls
# 3. b: AUC among ill patients; bars on the last series are +/-1.96 SD over 200 draws of 100 local cases
def fig5():
    fig,ax=plt.subplots(1,2,figsize=(7.0,3.1),layout='constrained',width_ratios=[1,1.5]);a=ax[0]
    pv=cs[~cs.other.isin(['MI','HYP'])].pivot(index=['target','other'],columns='controls',values='share')
    for (T,O),r in pv.iterrows():
        u=O=='RHY';a.plot([0,1],[r.h,r.m],color=('#8E44AD' if u else CO),ls=('--' if u else '-'),marker=('s' if u else 'o'),ms=4,lw=1.2)
    a.set_xticks([0,1],['healthy','mixed']);a.set_xlim(-.25,1.25);a.set_ylim(0,1.0);a.set_xlabel('Training controls');a.set_ylabel('Illness share in Chapman')
    a.legend(handles=[Line2D([],[],color=CO,marker='o',ms=4,label='disease in training controls'),Line2D([],[],color='#8E44AD',ls='--',marker='s',ms=4,label='rhythm, absent from training')],loc='upper center',bbox_to_anchor=(.45,-.24))
    a=ax[1];g=cc[(cc.controls=='h')&(cc.scenario=='ill')].set_index('target').loc[['MI','STTC','CD','HYP']]
    for i,(T,r) in enumerate(g.iterrows()):
        a.plot(r.truth,i,'|',color='black',ms=26,mew=2);a.plot(r.healthy,i-.24,'D',color=CH,mfc='white',ms=5);a.plot(r.OM,i-.08,'s',color='#D9770B',ms=5);a.plot(r.ours,i+.08,'o',color=CT,mfc='white',ms=5,mew=1.2)
        a.plot([r.local-1.96*r.local_sd,r.local+1.96*r.local_sd],[i+.25]*2,color=CT,lw=1.2);a.plot(r.local,i+.25,'o',color=CT,ms=5)
    a.set_yticks(range(4),['Infarction','ST/T change','Conduction','Hypertrophy']);a.set_ylim(3.6,-.6);a.set_xlim(.7,1.0);a.set_xlabel('AUC among ill patients in Chapman');a.grid(axis='x',color='#E6E6E6',lw=.6);a.set_axisbelow(True)
    a.legend(handles=[Line2D([],[],marker='|',color='black',ls='',ms=9,mew=2,label='labelled clinic AUC'),Line2D([],[],marker='D',color=CH,mfc='white',ls='',ms=5,label='healthy-control AUC'),Line2D([],[],marker='s',color='#D9770B',ls='',ms=5,label='transport, outcome model'),Line2D([],[],marker='o',color=CT,mfc='white',ls='',ms=5,label='proposed, PTB-XL cases'),Line2D([],[],marker='o',color=CT,ms=5,label='proposed, 100 local cases')],loc='upper center',bbox_to_anchor=(.45,-.18),ncols=2,columnspacing=1)
    panel_letter(ax[0],'a',dx=-.2);panel_letter(ax[1],'b',dx=-.08)
    fig.savefig(FG+'fig5.png');check_figure(fig,FG+'fig5.png',7.2,7);plt.close(fig)
    e=pv.h-pv.m;print(e.groupby(level='other').mean(),e[e.index.get_level_values(1)=='RHY'].mean(),e[e.index.get_level_values(1)!='RHY'].mean(),pv.round(2))
fig5()
