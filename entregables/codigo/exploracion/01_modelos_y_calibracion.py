# -*- coding: utf-8 -*-
"""
EXPLORACION 01 - Comparacion de modelos (scorecard vs LightGBM) y de calibraciones (Platt vs isotonica). Demuestra por que Platt + scorecard es la mejor combinacion en la metrica de negocio y por que LightGBM sobreajusta out-of-time.
Requiere: export DATA_DIR=<carpeta con los csv>. Usa el modulo pipeline.py de esta carpeta.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from pipeline import (train,val,test,FEATS,CO,TGT,SEG,BANDS,build_woe,apply_woe,
    assign_by_pd,inrange_report,prep_gbm,RNG)
y_tr=train[TGT]; obj_tr=(train[SEG]=="objetivo").values; obj_val=(val[SEG]=="objetivo").values
woe_maps,ivs=build_woe(train); sel=[c for c in FEATS if ivs[c]>=0.02]
Xw_tr=apply_woe(train,woe_maps,sel); Xw_val=apply_woe(val,woe_maps,sel)
def lt(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def platt_cal(praw_tr,praw_val):
    m=LogisticRegression().fit(lt(praw_tr[obj_tr]).reshape(-1,1),y_tr[obj_tr].values)
    return m.predict_proba(lt(praw_val).reshape(-1,1))[:,1]
def iso_cal(praw_tr,praw_val):
    c=IsotonicRegression(out_of_bounds="clip"); c.fit(praw_tr[obj_tr],y_tr[obj_tr].values)
    return c.predict(praw_val)
def report(name,cal_tr,cal_val):
    gt=assign_by_pd(cal_tr); rt,pt,_,_=inrange_report(gt[obj_tr],y_tr[obj_tr])
    gv=assign_by_pd(cal_val); rv,pv,pobv,inrv=inrange_report(gv[obj_val],val[TGT][obj_val])
    print(f"{name:34s} TRAIN={pt:.3f}  VAL={pv:.3f}  (pobladas={pobv}, en_rango={inrv})")
    return pv,rv

# Scorecard base
lg=LogisticRegression(max_iter=1000,C=1.0).fit(Xw_tr,y_tr)
sA_tr=lg.predict_proba(Xw_tr)[:,1]; sA_val=lg.predict_proba(Xw_val)[:,1]
# Scorecard regularizado (mas estable)
lg2=LogisticRegression(max_iter=1000,C=0.3).fit(Xw_tr,y_tr)
sA2_tr=lg2.predict_proba(Xw_tr)[:,1]; sA2_val=lg2.predict_proba(Xw_val)[:,1]
# LightGBM
Xg_tr=prep_gbm(train); Xg_val=prep_gbm(val)
tr,es=train_test_split(np.arange(len(train)),test_size=.2,stratify=y_tr,random_state=RNG)
params=dict(objective="binary",metric="auc",learning_rate=.02,num_leaves=16,min_child_samples=120,
            feature_fraction=.7,bagging_fraction=.8,bagging_freq=1,lambda_l2=5.,verbose=-1,seed=RNG)
gbm=lgb.train(params,lgb.Dataset(Xg_tr.iloc[tr],label=y_tr.iloc[tr]),2000,
              valid_sets=[lgb.Dataset(Xg_tr.iloc[es],label=y_tr.iloc[es])],
              callbacks=[lgb.early_stopping(80,verbose=False)])
sB_tr=gbm.predict(Xg_tr); sB_val=gbm.predict(Xg_val)
print("AUC val  scorecard:",round(roc_auc_score(val[TGT][obj_val],sA_val[obj_val]),4),
      "| lgbm:",round(roc_auc_score(val[TGT][obj_val],sB_val[obj_val]),4))

print("\n--- % en rango (asignacion por PD calibrada, banda oficial) ---")
report("Scorecard C=1.0 + Platt",   platt_cal(sA_tr,sA_tr),  platt_cal(sA_tr,sA_val))
report("Scorecard C=0.3 + Platt",   platt_cal(sA2_tr,sA2_tr),platt_cal(sA2_tr,sA2_val))
report("LightGBM + Platt",          platt_cal(sB_tr,sB_tr),  platt_cal(sB_tr,sB_val))
report("LightGBM + Isotonic",       iso_cal(sB_tr,sB_tr),    iso_cal(sB_tr,sB_val))
# Ensamble: promedio de scores rank y calibrar Platt
from scipy.stats import rankdata
rE_tr=(rankdata(sA_tr)/len(sA_tr)+rankdata(sB_tr)/len(sB_tr))/2
rE_val=(rankdata(sA_val)/len(sA_val)+rankdata(sB_val)/len(sB_val))/2
print("AUC val ensamble:",round(roc_auc_score(val[TGT][obj_val],rE_val[obj_val]),4))
report("Ensamble(rank) + Platt",    platt_cal(rE_tr,rE_tr),  platt_cal(rE_tr,rE_val))
# Ensamble promedio de PD calibradas
cA=platt_cal(sA_tr,sA_val); cB=platt_cal(sB_tr,sB_val)
cAt=platt_cal(sA_tr,sA_tr); cBt=platt_cal(sB_tr,sB_tr)
pv,rv=report("Ensamble(PD Platt promedio)", (cAt+cBt)/2, (cA+cB)/2)
print("\nDetalle mejor-candidato ensamble PD:")
print(rv.round(4).to_string(index=False))
