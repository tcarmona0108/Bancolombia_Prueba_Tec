# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from pipeline import (train,val,FEATS,TGT,SEG,BANDS,build_woe,apply_woe,inrange_report,RNG)
NAVY="#003C71"; GOLD="#E0A800"; GREEN="#1A7F37"; RED="#D1242F"; GREY="#9AA4B2"
y_tr=train[TGT]; obj_tr=(train[SEG]=="objetivo").values; obj_val=(val[SEG]=="objetivo").values
woe_maps,ivs=build_woe(train); sel=[c for c in FEATS if ivs[c]>=0.02]
Xw_tr=apply_woe(train,woe_maps,sel); Xw_val=apply_woe(val,woe_maps,sel)
lg=LogisticRegression(max_iter=1000,C=1.0).fit(Xw_tr,y_tr)
sTr=lg.predict_proba(Xw_tr)[:,1]; sVal=lg.predict_proba(Xw_val)[:,1]
def lt(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
pl=LogisticRegression().fit(lt(sTr[obj_tr]).reshape(-1,1),y_tr[obj_tr].values)
platt=lambda q: pl.predict_proba(lt(q).reshape(-1,1))[:,1]
iso=IsotonicRegression(out_of_bounds="clip"); iso.fit(sTr[obj_tr],y_tr[obj_tr].values)
cVal_platt=platt(sVal)[obj_val]; cVal_iso=iso.predict(sVal)[obj_val]; cVal_raw=sVal[obj_val]
yv=val[TGT][obj_val].values
BNAMES=[b[0].upper() for b in BANDS]; LO=[b[1] for b in BANDS]; HI=[b[2] for b in BANDS]

# ---------- FIG 1: Curva de fiabilidad (predicho vs observado), 3 metodos ----------
def reliability(p, y, nb=10):
    q=pd.qcut(p, nb, duplicates="drop"); df=pd.DataFrame({"p":p,"y":y,"q":q})
    g=df.groupby("q",observed=True).agg(pred=("p","mean"),obs=("y","mean"),n=("y","size"))
    return g
fig,ax=plt.subplots(figsize=(7.2,6.2))
ax.plot([0,0.4],[0,0.4],"--",color=GREY,lw=1.2,label="Calibración perfecta")
for p,lbl,col,mk in [(cVal_raw,"Sin calibrar (logit crudo)",GREY,"o"),
                     (cVal_iso,"Isotónica",RED,"s"),
                     (cVal_platt,"Platt (elegida)",NAVY,"D")]:
    g=reliability(p,yv)
    ax.plot(g["pred"],g["obs"],marker=mk,color=col,lw=1.8,ms=7,label=lbl)
ax.set_xlabel("PD predicha (promedio por decil)"); ax.set_ylabel("Tasa de incumplimiento observada")
ax.set_title("Curva de fiabilidad — Validación 201901 (objetivo)\nQué tan cerca está la PD predicha de la realidad")
ax.legend(loc="upper left",fontsize=9); ax.grid(alpha=0.25); ax.set_xlim(0,0.4); ax.set_ylim(0,0.4)
plt.tight_layout(); plt.savefig("cal_fig1_fiabilidad.png",dpi=135); plt.close()

# ---------- FIG 2: Bandas OFICIAL vs CENTRADO ----------
centers=[0.005,0.0125,0.0225,0.0375,0.0625,0.115,0.225,0.42]
BOUNDS=[float(np.sqrt(centers[i]*centers[i+1])) for i in range(7)]
off=[0.01,0.015,0.03,0.045,0.08,0.15,0.30]
def assign(p,bounds):
    g=np.empty(len(p),dtype=object); names=[b[0] for b in BANDS]; e=[-np.inf]+list(bounds)+[np.inf]
    for i,nm in enumerate(names): g[(p>e[i])&(p<=e[i+1])]=nm
    return g
cVal=platt(sVal)
fig,axes=plt.subplots(1,2,figsize=(13,5.6),sharey=True)
for ax,(bnd,title) in zip(axes,[(off,"Fronteras OFICIALES (en los bordes) — 80.0%"),
                                (BOUNDS,"Fronteras CENTRADAS (geométricas) — 94.5%")]):
    rep,pct,_,_=inrange_report(assign(cVal,bnd)[obj_val],val[TGT][obj_val])
    x=np.arange(8)
    for i in range(8):
        ax.fill_between([i-0.42,i+0.42],[LO[i]]*2,[min(HI[i],0.34)]*2,color=GOLD,alpha=0.22)
    for i,r in rep.iterrows():
        idx=BNAMES.index(r["grupo"].upper())
        if r["n"]==0: continue
        col=GREEN if r["en_rango"] else RED
        ax.scatter(idx,r["tasa_obs"],color=col,s=90,zorder=5,edgecolor="white",lw=0.8)
        ax.annotate(f"{r['tasa_obs']:.1%}\n(n={int(r['n'])})",(idx,r["tasa_obs"]),
                    textcoords="offset points",xytext=(0,9),ha="center",fontsize=7.5,color=col)
    ax.set_xticks(x); ax.set_xticklabels(BNAMES); ax.set_ylim(0,0.34)
    ax.set_title(title,fontsize=11); ax.grid(axis="y",alpha=0.2)
axes[0].set_ylabel("Tasa de incumplimiento observada")
fig.suptitle("Comportamiento por banda: banda amarilla = rango permitido · verde = en rango · rojo = fuera",
             fontsize=11,y=1.02)
plt.tight_layout(); plt.savefig("cal_fig2_bandas_comparacion.png",dpi=135,bbox_inches="tight"); plt.close()

# ---------- FIG 3: % en rango por metodo (resumen) ----------
def pct_method(p,bounds): _,pc,_,_=inrange_report(assign(p,bounds)[obj_val],val[TGT][obj_val]); return pc
bars=[("Platt + bordes\n(oficial)",pct_method(platt(sVal),off),NAVY),
      ("Isotónica + bordes",pct_method(iso.predict(sVal),off),GREY),
      ("Platt + centrado\n(FINAL)",pct_method(platt(sVal),BOUNDS),GREEN)]
fig,ax=plt.subplots(figsize=(7.6,5))
xs=np.arange(len(bars)); ax.bar(xs,[b[1] for b in bars],color=[b[2] for b in bars],width=0.6)
for i,b in enumerate(bars): ax.text(i,b[1]+0.02,f"{b[1]:.1%}",ha="center",fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels([b[0] for b in bars]); ax.set_ylim(0,1.05)
ax.set_ylabel("% población objetivo en rango (val 201901)")
ax.set_title("Impacto de las decisiones de calibración y binning")
ax.grid(axis="y",alpha=0.2); plt.tight_layout(); plt.savefig("cal_fig3_resumen_metodos.png",dpi=135); plt.close()
print("Figuras generadas:")
import glob; [print(" -",f) for f in sorted(glob.glob("cal_fig*.png"))]
