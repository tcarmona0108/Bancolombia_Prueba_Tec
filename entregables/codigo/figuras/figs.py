import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
s=json.load(open("summary.json"))
COL="#003c71"; ACC="#fdc82f"
# Fig 1: IV ranking
iv=s["iv"]; items=list(iv.items())[:15][::-1]
names=[k for k,_ in items]; vals=[v for _,v in items]
plt.figure(figsize=(7,5)); plt.barh(names,vals,color=COL)
plt.axvline(0.02,color="red",ls="--",lw=1,label="Umbral IV=0.02")
plt.title("Information Value por variable (top 15)"); plt.xlabel("IV"); plt.legend()
plt.tight_layout(); plt.savefig("fig_iv.png",dpi=130); plt.close()

# Fig 2: tasa observada por banda vs rango (val)
vt=s["val_table"]; cats=[r["grupo"] for r in vt]
rates=[ (r["tasa_obs"] if r["tasa_obs"]==r["tasa_obs"] else 0) for r in vt]
los=[r["lo"] for r in vt]; his=[r["hi"] for r in vt]; ok=[r["en_rango"] for r in vt]
x=np.arange(len(cats))
plt.figure(figsize=(8,5))
for i in range(len(cats)):
    plt.fill_between([i-0.4,i+0.4],[los[i]]*2,[min(his[i],0.32)]*2,color=ACC,alpha=0.35)
plt.scatter(x,rates,color=[("#1a7f37" if o else "#d1242f") for o in ok],zorder=5,s=70)
for i,r in enumerate(rates): plt.text(i,r+0.006,f"{r:.1%}",ha="center",fontsize=8)
plt.xticks(x,[c.upper() for c in cats]); plt.ylim(0,0.32)
plt.ylabel("Tasa de incumplimiento observada"); plt.title("Calibracion por banda - Validacion 201901 (objetivo)\nBanda amarilla=rango permitido | verde=en rango, rojo=fuera")
plt.tight_layout(); plt.savefig("fig_bandas.png",dpi=130); plt.close()

# Fig 3: distribucion 201902
td=s["test_dist"]; cats=list(td.keys()); vals=list(td.values())
plt.figure(figsize=(8,4.5)); plt.bar([c.upper() for c in cats],vals,color=COL)
for i,v in enumerate(vals): plt.text(i,v+15,str(v),ha="center",fontsize=8)
plt.title("Distribucion de la poblacion por grupo de riesgo - Base prueba 201902")
plt.ylabel("# clientes"); plt.tight_layout(); plt.savefig("fig_dist.png",dpi=130); plt.close()
print("figs OK")
