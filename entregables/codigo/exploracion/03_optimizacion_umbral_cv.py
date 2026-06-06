# -*- coding: utf-8 -*-
"""
EXPLORACION 03 - Por que la optimizacion LIBRE de umbrales sobreajusta. La validacion cruzada interna en 2018 da hasta 100% pero colapsa out-of-time. Justifica preferir el ajuste con fundamento (centrado) en vez del libre.
Requiere: export DATA_DIR=<carpeta con los csv>. Usa el modulo pipeline.py de esta carpeta.
"""
"""Optimizacion de umbrales con MARGEN INTERNO y seleccion por validacion cruzada
dentro de 2018 (robustez al drift PIT/TTC). Compara contra bandas oficiales en 201901."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from pipeline import (train,val,test,FEATS,CO,TGT,SEG,BANDS,build_woe,apply_woe,
    assign_by_pd,inrange_report,RNG)

y_tr=train[TGT]; obj_tr=(train[SEG]=="objetivo").values; obj_val=(val[SEG]=="objetivo").values
woe_maps,ivs=build_woe(train); sel=[c for c in FEATS if ivs[c]>=0.02]
Xw_tr=apply_woe(train,woe_maps,sel); Xw_val=apply_woe(val,woe_maps,sel); Xw_te=apply_woe(test,woe_maps,sel)
logit=LogisticRegression(max_iter=1000,C=1.0).fit(Xw_tr,y_tr)
pA_tr=logit.predict_proba(Xw_tr)[:,1]; pA_val=logit.predict_proba(Xw_val)[:,1]; pA_te=logit.predict_proba(Xw_te)[:,1]
def logit_t(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
platt=LogisticRegression().fit(logit_t(pA_tr[obj_tr]).reshape(-1,1), y_tr[obj_tr].values)
cal=lambda q: platt.predict_proba(logit_t(q).reshape(-1,1))[:,1]
cA_tr=cal(pA_tr); cA_val=cal(pA_val); cA_te=cal(pA_te)

def optimize_cuts_margin(score, y, margin):
    """Cortes monotonicos sobre PD calibrada que maximizan poblacion en rango en train,
    exigiendo que la tasa del bin caiga dentro del rango ENCOGIDO por 'margin' (robustez)."""
    order=np.argsort(score); ys=y[order]; s_sorted=score[order]; n=len(ys)
    cum=np.concatenate([[0],np.cumsum(ys)])
    rate=lambda i,j: np.nan if j<=i else (cum[j]-cum[i])/(j-i)
    grid=np.unique(np.linspace(0,n,300).astype(int))
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def best(gi,band):
        i=grid[gi]
        if band==len(BANDS) or i>=n: return (0,())
        name,lo,hi=BANDS[band]; span=hi-lo
        ilo=lo+margin*span if name!="t1" else lo
        ihi=hi-margin*span if name!="t8" else hi
        bv,bp=best(gi,band+1)              # dejar banda vacia
        for gj in range(gi+1,len(grid)):
            j=grid[gj]; r=rate(i,j)
            inr=(r<=ihi+1e-12) if name=="t1" else (r>ilo-1e-12 and r<=ihi+1e-12)
            seg=(j-i) if inr else 0
            sv,sp=best(gj,band+1); tot=seg+sv
            if tot>bv: bv=tot; bp=((name,i,j),)+sp
        return (bv,bp)
    _,path=best(0,0); cuts=[]
    for name,i,j in path:
        lo_s=-np.inf if i==0 else s_sorted[i]
        hi_s= np.inf if j>=n else s_sorted[j-1]
        cuts.append((name,lo_s,hi_s))
    return cuts

def apply_cuts(score,cuts):
    g=np.array(["__"]*len(score),dtype=object)
    for name,lo_s,hi_s in cuts:
        m=(score<=hi_s) if np.isneginf(lo_s) else (score>lo_s)&(score<=hi_s)
        g[m]=name
    # residuales (por encima del ultimo corte) -> banda mas alta usada
    if (g=="__").any():
        last=cuts[-1][0]; g[g=="__"]=last
    return g

# Baseline: bandas oficiales
g_base=assign_by_pd(cA_val); rep_b,pct_b,pob_b,inr_b=inrange_report(g_base[obj_val],val[TGT][obj_val])

# Seleccion de margin por CV dentro de 2018 (objetivo)
skf=StratifiedKFold(5,shuffle=True,random_state=RNG)
margins=[0.0,0.10,0.15,0.20,0.25,0.30]
cv_scores={m:[] for m in margins}
cA_obj=cA_tr[obj_tr]; y_obj=y_tr[obj_tr].reset_index(drop=True).values
for trI,teI in skf.split(cA_obj,y_obj):
    for m in margins:
        cuts=optimize_cuts_margin(cA_obj[trI],y_obj[trI],m)
        g=apply_cuts(cA_obj[teI],cuts)
        _,pct,_,_=inrange_report(g,pd.Series(y_obj[teI]))
        cv_scores[m].append(pct)
cv_mean={m:np.mean(v) for m,v in cv_scores.items()}
print("CV (2018, objetivo) %en_rango por margin:")
for m in margins: print(f"  margin={m:.2f} -> CV={cv_mean[m]:.3f}")
best_m=max(cv_mean,key=cv_mean.get)
print(f"Mejor margin por CV = {best_m:.2f}")

# Ajuste final con todo 2018-objetivo usando best_m, evaluar en val
cuts_final=optimize_cuts_margin(cA_obj,y_obj,best_m)
g_opt_val=apply_cuts(cA_val,cuts_final)
rep_o,pct_o,pob_o,inr_o=inrange_report(g_opt_val[obj_val],val[TGT][obj_val])

print(f"\n=== BASELINE bandas oficiales | VAL 201901: %en_rango={pct_b:.3f} pobladas={pob_b} en_rango={inr_b}")
print(rep_b.round(4).to_string(index=False))
print(f"\n=== OPTIMIZADO margin={best_m:.2f} | VAL 201901: %en_rango={pct_o:.3f} pobladas={pob_o} en_rango={inr_o}")
print(rep_o.round(4).to_string(index=False))

# Tambien probar cada margin directo en val (diagnostico, no para seleccion)
print("\nDiagnostico: %en_rango val por margin (cortes ajustados en todo 2018):")
val_by_m={}
for m in margins:
    cuts=optimize_cuts_margin(cA_obj,y_obj,m); g=apply_cuts(cA_val,cuts)
    _,pct,pob,inr=inrange_report(g[obj_val],val[TGT][obj_val]); val_by_m[m]=(pct,pob,inr)
    print(f"  margin={m:.2f} -> val %en_rango={pct:.3f} pobladas={pob} en_rango={inr}")

json.dump({"baseline_val":pct_b,"cv_mean":{f"{k:.2f}":round(v,4) for k,v in cv_mean.items()},
  "best_margin":best_m,"opt_val":pct_o,"opt_pob":pob_o,"opt_inr":inr_o,
  "val_by_margin":{f"{k:.2f}":[round(x,4) if i==0 else x for i,x in enumerate(v)] for k,v in val_by_m.items()},
  "cuts_final":[(n,float(a),float(b)) for n,a,b in cuts_final],
  "opt_table":rep_o.round(4).to_dict(orient="records")}, open("opt_summary.json","w"), indent=2)
print("\nsaved opt_summary.json")
