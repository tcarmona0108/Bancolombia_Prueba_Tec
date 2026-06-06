# -*- coding: utf-8 -*-
"""
Prueba Analitica - Riesgo de Credito (DICAGI 2021)
Pipeline reproducible: preparacion -> WOE/IV -> modelos (Scorecard logistico + LightGBM
calibrado) -> binning a 8 bandas -> evaluacion out-of-time -> calificacion 201902.

Metrica objetivo: % de poblacion OBJETIVO 'en rango' (tasa observada del grupo dentro
de la banda de PD del grupo), evaluada sobre desembolsos 201901 (validacion).
"""
import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

RNG = 42
np.random.seed(RNG)
import os
DATA = os.environ.get("DATA_DIR", ".")  # ruta de insumos (configurable)
OUT  = os.environ.get("OUT_DIR", ".")  # ruta de salidas (configurable)

BANDS = [("t1",0.000,0.010),("t2",0.010,0.015),("t3",0.015,0.030),("t4",0.030,0.045),
         ("t5",0.045,0.080),("t6",0.080,0.150),("t7",0.150,0.300),("t8",0.300,1.000)]
ID, DATE, TGT, SEG = "num_doc","f_analisis","default","tipo_cliente"

def load(name): return pd.read_csv(f"{DATA}/{name}", sep="|")
train = load("base_train.csv"); val = load("base_validacion.csv"); test = load("base_prueba.csv")

FEATS = [c for c in train.columns if c not in [ID,DATE,TGT,SEG]]
CO    = [c for c in FEATS if c.startswith("CO")]
TRX   = [c for c in FEATS if c not in CO]

assert train[DATE].astype(str).str[:4].eq("2018").all(), "train debe ser solo 2018"
print("Periodos -> train:", sorted(train[DATE].unique())[:3],"...",
      "| val:", sorted(val[DATE].unique()), "| test:", sorted(test[DATE].unique()))
print(f"Shapes train {train.shape} val {val.shape} test {test.shape}")
print("Tasa default train obj:", round(train.loc[train[SEG]=='objetivo',TGT].mean(),4),
      "| adic:", round(train.loc[train[SEG]=='adicion',TGT].mean(),4))

def prep_gbm(df):
    X = df[FEATS].copy()
    for c in CO: X.loc[X[c] < 0, c] = np.nan
    X["seg_obj"] = (df[SEG] == "objetivo").astype(int)
    return X

def woe_table(x, y, special_neg, n_bins=8):
    df = pd.DataFrame({"x":x.values,"y":y.values})
    spec = df["x"] < 0 if special_neg else pd.Series(False, index=df.index)
    rows = []; base = df[~spec]
    try: q = pd.qcut(base["x"], n_bins, duplicates="drop")
    except Exception: q = pd.Series("all", index=base.index)
    tot_g = max((df["y"]==0).sum(),1); tot_b = max((df["y"]==1).sum(),1)
    def woe_row(mask, label, lo=None, hi=None):
        sub = df[mask]; g=(sub["y"]==0).sum(); b=(sub["y"]==1).sum()
        gd=(g+0.5)/tot_g; bd=(b+0.5)/tot_b; w=np.log(gd/bd); iv=(gd-bd)*w
        return {"label":label,"lo":lo,"hi":hi,"special":(label=="SPECIAL"),
                "n":len(sub),"bad":b,"woe":w,"iv":iv}
    if special_neg and spec.any(): rows.append(woe_row(spec,"SPECIAL"))
    for interval, idx in base.groupby(q).groups.items():
        m = pd.Series(False, index=df.index); m.loc[idx]=True
        lo = interval.left if hasattr(interval,"left") else -np.inf
        hi = interval.right if hasattr(interval,"right") else np.inf
        rows.append(woe_row(m, str(interval), lo, hi))
    tab = pd.DataFrame(rows)
    return tab, tab["iv"].sum()

def build_woe(df_tr):
    woe_maps, ivs = {}, {}; y = df_tr[TGT]
    for c in FEATS:
        tab, iv = woe_table(df_tr[c], y, c in CO); woe_maps[c]=tab; ivs[c]=iv
    return woe_maps, ivs

def apply_woe(df, woe_maps, cols):
    out = pd.DataFrame(index=df.index)
    for c in cols:
        tab=woe_maps[c]; x=df[c].values; w=np.zeros(len(df)); assigned=np.zeros(len(df),dtype=bool)
        spec_rows = tab[tab["special"]]
        if len(spec_rows):
            m = x<0; w[m]=spec_rows.iloc[0]["woe"]; assigned|=m
        bin_rows = tab[~tab["special"]].sort_values("lo")
        for _, r in bin_rows.iterrows():
            m=(~assigned)&(x>r["lo"])&(x<=r["hi"]); w[m]=r["woe"]; assigned|=m
        if (~assigned).any() and len(bin_rows):
            lowest=bin_rows.iloc[0]; highest=bin_rows.iloc[-1]
            below=(~assigned)&(x<=lowest["lo"]); above=(~assigned)&(x>highest["hi"])
            w[below]=lowest["woe"]; w[above]=highest["woe"]; assigned|=(below|above)
        out[c]=w
    return out

def assign_by_pd(pd_hat):
    g = np.empty(len(pd_hat), dtype=object)
    for name, lo, hi in BANDS:
        m = (pd_hat>=lo)&(pd_hat<=hi) if name=="t1" else (pd_hat>lo)&(pd_hat<=hi)
        g[m]=name
    g[pd.isnull(pd_hat)]="t8"
    return g

def inrange_report(groups, y):
    dfp = pd.DataFrame({"g":groups,"y":y.values}); rep=[]; pop_in=0; N=len(dfp)
    for name, lo, hi in BANDS:
        sub=dfp[dfp["g"]==name]; n=len(sub)
        if n==0: rep.append((name,0,np.nan,False,lo,hi)); continue
        rate=sub["y"].mean()
        inr=(rate<=hi+1e-12) if name=="t1" else (rate>lo-1e-12 and rate<=hi+1e-12)
        if inr: pop_in+=n
        rep.append((name,n,rate,inr,lo,hi))
    repdf=pd.DataFrame(rep, columns=["grupo","n","tasa_obs","en_rango","lo","hi"])
    pct=pop_in/N if N else 0
    return repdf, pct, int((repdf["n"]>0).sum()), int(repdf["en_rango"].sum())

def optimize_cuts(score, y):
    order=np.argsort(score); ys=y.values[order]; n=len(ys)
    cum_bad=np.concatenate([[0], np.cumsum(ys)])
    def rate(i,j): return np.nan if j<=i else (cum_bad[j]-cum_bad[i])/(j-i)
    grid=np.unique(np.linspace(0,n,400).astype(int))
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def best(gi, band):
        i=grid[gi]
        if band==len(BANDS) or i>=n: return (0, ())
        name,lo,hi=BANDS[band]
        best_val,best_path=best(gi,band+1)
        for gj in range(gi+1,len(grid)):
            j=grid[gj]; r=rate(i,j)
            inr=(r<=hi+1e-12) if name=="t1" else (r>lo-1e-12 and r<=hi+1e-12)
            val_seg=(j-i) if inr else 0
            sub_val,sub_path=best(gj,band+1); tot=val_seg+sub_val
            if tot>best_val: best_val=tot; best_path=((name,i,j,inr),)+sub_path
        return (best_val,best_path)
    val_best,path=best(0,0); s_sorted=score[order]; cuts=[]
    for name,i,j,inr in path:
        lo_s=-np.inf if i==0 else s_sorted[i]
        hi_s= np.inf if j>=n else s_sorted[j-1]
        cuts.append((name,lo_s,hi_s,i,j,inr))
    return cuts

def apply_cuts(score, cuts):
    g=np.array(["t8"]*len(score),dtype=object)
    for name,lo_s,hi_s,*_ in cuts:
        m=(score>lo_s)&(score<=hi_s)
        if np.isneginf(lo_s): m=(score<=hi_s)
        g[m]=name
    return g
print("=== Modulo cargado ===")
