# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, json, time, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pipeline import train,val,FEATS,CO,TGT,SEG,BANDS,RNG,woe_table

obj_val=(val[SEG]=="objetivo").values
yv=val[TGT][obj_val].values.astype(int)
Vval={c:val[c].values for c in FEATS}
CENTERS=[0.005,0.0125,0.0225,0.0375,0.0625,0.115,0.225,0.42]
BOUNDS=np.array([np.sqrt(CENTERS[i]*CENTERS[i+1]) for i in range(7)])
CATS=np.array([b[0] for b in BANDS]); LO=np.array([b[1] for b in BANDS]); HI=np.array([b[2] for b in BANDS])
lt=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def ks(y,s):
    o=np.argsort(s); y=y[o]; cb=np.cumsum(y)/max(y.sum(),1); cg=np.cumsum(1-y)/max((1-y).sum(),1)
    return float(np.max(np.abs(cg-cb)))
def pcter(g):
    pin=0
    for i,nm in enumerate(CATS):
        m=g==nm; n=m.sum()
        if n==0: continue
        r=yv[m].mean(); ok=(r<=HI[i]+1e-12) if nm=="t1" else (r>LO[i]-1e-12 and r<=HI[i]+1e-12)
        if ok: pin+=n
    return pin/len(g)
_ivs={c:woe_table(train[c],train[TGT],c in CO)[1] for c in FEATS}
SEL=[c for c in FEATS if _ivs[c]>=0.02]; SPEC={c:(c in CO) for c in SEL}

def woe_fit(x,y,sp):
    neg=x<0 if sp else np.zeros(len(x),bool)
    xb=x[~neg]; yb=y[~neg]; tg=max((y==0).sum(),1); tb=max((y==1).sum(),1)
    qs=np.unique(np.quantile(xb,np.linspace(0,1,9)))
    if len(qs)<3: qs=np.array([xb.min(),xb.max()+1e-9])
    edges=qs.copy(); edges[0]=-np.inf; edges[-1]=np.inf; nb=len(edges)-1
    idx=np.clip(np.searchsorted(edges,xb,side="right")-1,0,nb-1)
    good=np.bincount(idx[yb==0],minlength=nb); bad=np.bincount(idx[yb==1],minlength=nb)
    woe=np.log(((good+0.5)/tg)/((bad+0.5)/tb))
    wsp=0.0
    if sp and neg.any():
        g=(y[neg]==0).sum(); b=(y[neg]==1).sum(); wsp=np.log(((g+0.5)/tg)/((b+0.5)/tb))
    return edges,woe,wsp
def woe_apply(x,edges,woe,wsp,sp):
    idx=np.clip(np.searchsorted(edges,x,side="right")-1,0,len(woe)-1); out=woe[idx]
    if sp: out=np.where(x<0,wsp,out)
    return out
def fit_eval(df):
    y=df[TGT].values; obj=(df[SEG].values=="objetivo")
    Xtr=np.empty((len(df),len(SEL))); Xv=np.empty((len(val),len(SEL)))
    for j,c in enumerate(SEL):
        e,w,ws=woe_fit(df[c].values,y,SPEC[c])
        Xtr[:,j]=woe_apply(df[c].values,e,w,ws,SPEC[c]); Xv[:,j]=woe_apply(Vval[c],e,w,ws,SPEC[c])
    lg=LogisticRegression(max_iter=400,C=1.0).fit(Xtr,y)
    s_tr=lg.predict_proba(Xtr)[:,1]; s_v=lg.predict_proba(Xv)[:,1]
    pl=LogisticRegression(max_iter=200).fit(lt(s_tr[obj]).reshape(-1,1),y[obj])
    cvo=pl.predict_proba(lt(s_v[obj_val]).reshape(-1,1))[:,1]
    g=CATS[np.clip(np.searchsorted(np.r_[BOUNDS,np.inf],cvo,side="right"),0,7)]
    return pcter(g), roc_auc_score(yv,s_v[obj_val]), ks(yv,s_v[obj_val])

import sys; B=int(sys.argv[1]) if len(sys.argv)>1 else 120
rng=np.random.default_rng(RNG); n=len(train); res=[]; t0=time.time()
for b in range(B):
    res.append(fit_eval(train.iloc[rng.integers(0,n,n)].reset_index(drop=True)))
res=np.array(res); pct,auc,k=res[:,0],res[:,1],res[:,2]
st=lambda a:dict(media=round(float(a.mean()),4),sd=round(float(a.std()),4),
   p5=round(float(np.percentile(a,5)),4),p50=round(float(np.percentile(a,50)),4),p95=round(float(np.percentile(a,95)),4))
out=dict(B=B,segundos=round(time.time()-t0),pct_en_rango=st(pct),AUC=st(auc),KS=st(k),
   prob_mayor_80=round(float((pct>=.80).mean()),3),prob_mayor_85=round(float((pct>=.85).mean()),3),
   prob_mayor_90=round(float((pct>=.90).mean()),3))
json.dump(out,open("montecarlo.json","w"),indent=2,ensure_ascii=False)
print(json.dumps(out,ensure_ascii=False))
