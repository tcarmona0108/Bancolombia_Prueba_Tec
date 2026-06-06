# -*- coding: utf-8 -*-
"""
EXPLORACION 04 - Diagnostico point-in-time vs through-the-cycle: caida de la tasa de default 2018->2019 con PSI ~ 0, y barrido de correccion de fronteras que confirma que ningun reescalado global mejora.
Requiere: export DATA_DIR=<carpeta con los csv>. Usa el modulo pipeline.py de esta carpeta.
"""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from pipeline import (train,val,FEATS,CO,TGT,SEG,BANDS,build_woe,apply_woe,assign_by_pd,inrange_report,RNG)
y_tr=train[TGT]; obj_tr=(train[SEG]=="objetivo").values; obj_val=(val[SEG]=="objetivo").values
woe_maps,ivs=build_woe(train); sel=[c for c in FEATS if ivs[c]>=0.02]
Xw_tr=apply_woe(train,woe_maps,sel); Xw_val=apply_woe(val,woe_maps,sel)
logit=LogisticRegression(max_iter=1000,C=1.0).fit(Xw_tr,y_tr)
pA_tr=logit.predict_proba(Xw_tr)[:,1]; pA_val=logit.predict_proba(Xw_val)[:,1]
def lt(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
platt=LogisticRegression().fit(lt(pA_tr[obj_tr]).reshape(-1,1),y_tr[obj_tr].values)
cal=lambda q: platt.predict_proba(lt(q).reshape(-1,1))[:,1]
cTr=cal(pA_tr)[obj_tr]; cVal=cal(pA_val)[obj_val]

# Tasa default observada por anio
print("Tasa default objetivo 2018:",round(y_tr[obj_tr].mean(),4),"| 2019(201901):",round(val[TGT][obj_val].mean(),4))

# PSI de la PD calibrada 2018 vs 2019 (10 bins por deciles de 2018)
edges=np.quantile(cTr,np.linspace(0,1,11)); edges[0]=-np.inf; edges[-1]=np.inf
def dist(x):
    c=pd.cut(x,edges); p=pd.Series(c).value_counts(sort=False).reindex(c.categories).fillna(0).values; p=p/p.sum(); return np.clip(p,1e-4,None)
e,a=dist(cTr),dist(cVal); psi=np.sum((a-e)*np.log(a/e))
print("PSI PD calibrada 2018->2019:",round(psi,4),"(>0.25 = cambio poblacional fuerte)")

# Diagnostico de TECHO: escalar fronteras por alpha (equvalente a corregir drift). Solo diagnostico.
print("\nDiagnostico de techo (NO seleccionable sin etiquetas 2019): escala alpha de fronteras")
for alpha in [1.0,0.95,0.90,0.85,0.80,0.75,0.70]:
    g=np.empty(len(cVal),dtype=object)
    for nm,lo,hi in BANDS:
        L,H=lo*alpha,hi*alpha
        m=(cVal>=L)&(cVal<=H) if nm=="t1" else (cVal>L)&(cVal<=H)
        g[m]=nm
    g[cVal>BANDS[-1][2]*alpha]="t8"
    _,pct,pob,inr=inrange_report(g,val[TGT][obj_val])
    print(f"  alpha={alpha:.2f} -> val %en_rango={pct:.3f} pobladas={pob} en_rango={inr}")
