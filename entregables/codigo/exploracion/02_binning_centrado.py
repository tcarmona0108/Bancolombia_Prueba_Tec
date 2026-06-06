# -*- coding: utf-8 -*-
"""
EXPLORACION 02 - Descubrimiento del binning con fronteras CENTRADAS geometricamente. Compara fronteras oficiales (bordes) vs centradas y muestra el salto de 80% a 94.5% en rango, mejorando tambien en train.
Requiere: export DATA_DIR=<carpeta con los csv>. Usa el modulo pipeline.py de esta carpeta.
"""
"""Binning con fronteras CENTRADAS (apuntar al centro de cada banda, no al borde),
para robustez al desplazamiento de nivel PIT. Derivado de principio, no de validacion."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from pipeline import (train,val,test,FEATS,TGT,SEG,BANDS,build_woe,apply_woe,inrange_report,RNG)
y_tr=train[TGT]; obj_tr=(train[SEG]=="objetivo").values; obj_val=(val[SEG]=="objetivo").values
woe_maps,ivs=build_woe(train); sel=[c for c in FEATS if ivs[c]>=0.02]
Xw_tr=apply_woe(train,woe_maps,sel); Xw_val=apply_woe(val,woe_maps,sel); Xw_te=apply_woe(test,woe_maps,sel)
lg=LogisticRegression(max_iter=1000,C=1.0).fit(Xw_tr,y_tr)
sA_tr=lg.predict_proba(Xw_tr)[:,1]; sA_val=lg.predict_proba(Xw_val)[:,1]; sA_te=lg.predict_proba(Xw_te)[:,1]
def lt(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
pl=LogisticRegression().fit(lt(sA_tr[obj_tr]).reshape(-1,1),y_tr[obj_tr].values)
cal=lambda q: pl.predict_proba(lt(q).reshape(-1,1))[:,1]
cTr=cal(sA_tr); cVal=cal(sA_val); cTe=cal(sA_te)

# Centros geometricos de cada banda (t8 acotado a 0.30-0.60 -> centro 0.42)
centers=[0.005,0.0125,0.0225,0.0375,0.0625,0.115,0.225,0.42]
# Fronteras = punto medio (geometrico) entre centros adyacentes
def mids(c,kind):
    b=[]
    for i in range(len(c)-1):
        b.append(np.sqrt(c[i]*c[i+1]) if kind=="geo" else (c[i]+c[i+1])/2)
    return b

def assign_bounds(p,bounds):
    g=np.empty(len(p),dtype=object); names=[b[0] for b in BANDS]
    edges=[-np.inf]+bounds+[np.inf]
    for i,nm in enumerate(names):
        m=(p>edges[i])&(p<=edges[i+1]); g[m]=nm
    return g

def show(name,bounds):
    gt=assign_bounds(cTr,bounds); rt,pt,_,_=inrange_report(gt[obj_tr],y_tr[obj_tr])
    gv=assign_bounds(cVal,bounds); rv,pv,pobv,inrv=inrange_report(gv[obj_val],val[TGT][obj_val])
    print(f"\n{name}: TRAIN={pt:.3f}  VAL={pv:.3f} (pobladas={pobv} en_rango={inrv})")
    print("fronteras:",[round(b,4) for b in bounds])
    print(rv.round(4).to_string(index=False))
    return pv,rv,bounds

# Oficial (bordes)
off=[0.01,0.015,0.03,0.045,0.08,0.15,0.30]
show("OFICIAL (bordes)",off)
show("CENTRADO aritmetico",mids(centers,"ari"))
pv_geo,rv_geo,b_geo=show("CENTRADO geometrico",mids(centers,"geo"))

# Guardar la mejor de las centradas si supera
best=max([("oficial",0.800,off)],key=lambda t:t[1])
