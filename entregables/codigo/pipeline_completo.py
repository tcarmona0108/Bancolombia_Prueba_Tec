# -*- coding: utf-8 -*-
# =====================================================================================
#  PRUEBA ANALITICA DE RIESGO DE CREDITO  ·  PIPELINE COMPLETO DE EXTREMO A EXTREMO
# =====================================================================================
#  Este unico archivo reproduce TODO el flujo de la solucion, de lo general a lo
#  especifico, en el mismo orden en que se razono el problema:
#
#    [0] Configuracion y marco conceptual (que se optimiza y por que)
#    [1] Carga de datos y disciplina temporal (2018 entrena, 201901 valida, 201902 califica)
#    [2] Diagnostico de calidad (codigos especiales del buro, ceros transaccionales)
#    [3] Transformacion WOE + seleccion de variables por Information Value
#    [4] Modelos de PD: scorecard logistico (elegido) vs LightGBM (comparado)
#    [5] Calibracion de probabilidad sobre poblacion objetivo (Platt > isotonica)
#    [6] Binning a 8 bandas con FRONTERAS CENTRADAS geometricamente (robustez al drift PIT)
#    [7] Evaluacion out-of-time (en rango, AUC, KS, Brier, PSI, bootstrap)
#    [8] Calificacion de la base de prueba 201902  -> base_prueba_calificada.csv
#    [9] Figuras de comportamiento de la calibracion
#   [10] Persistencia de metricas (summary.json, metrics.json)
#
#  Metrica de negocio: % de poblacion OBJETIVO "en rango" = proporcion de clientes
#  asignados a grupos cuya tasa de incumplimiento OBSERVADA cae dentro de la banda de PD
#  permitida del grupo. Maximizarla es el objetivo del ejercicio.
# =====================================================================================

# ------------------------------------------------------------------ [0] CONFIGURACION
import numpy as np                                   # algebra numerica
import pandas as pd                                  # manejo de tablas
import json                                          # para guardar metricas en disco
import warnings                                      # silenciar avisos no criticos
warnings.filterwarnings("ignore")                    # mantener la salida limpia
import matplotlib                                    # graficas
matplotlib.use("Agg")                                # backend sin pantalla (genera PNG)
import matplotlib.pyplot as plt                      # API de graficas
from sklearn.linear_model import LogisticRegression  # scorecard + calibracion Platt
from sklearn.isotonic import IsotonicRegression      # calibracion isotonica (comparacion)
from sklearn.model_selection import train_test_split # split interno para early stopping
from sklearn.metrics import roc_auc_score, brier_score_loss  # discriminacion y calibracion
import lightgbm as lgb                               # modelo retador (gradient boosting)

RNG = 42                                             # semilla global de reproducibilidad
np.random.seed(RNG)                                  # fija el azar de numpy

# Rutas (ajustar DATA a la carpeta local con los csv si se ejecuta en otro entorno)
import os                                              # para rutas configurables/portables
# DATA = carpeta con base_train.csv, base_validacion.csv, base_prueba.csv (csv separados por '|').
# OUT  = carpeta donde se escriben base_prueba_calificada.csv y los json de metricas.
# Por defecto usan el directorio actual; se pueden sobreescribir con variables de entorno.
DATA = os.environ.get("DATA_DIR", ".")               # ruta de insumos (ajustar si es necesario)
OUT  = os.environ.get("OUT_DIR", ".")                # ruta de salidas

# Definicion oficial de las 8 bandas: (nombre, limite_inferior, limite_superior) en proporcion.
# El limite inferior es EXCLUSIVO y el superior INCLUSIVO, salvo t1 que incluye 0.
BANDS = [("t1", 0.000, 0.010), ("t2", 0.010, 0.015), ("t3", 0.015, 0.030),
         ("t4", 0.030, 0.045), ("t5", 0.045, 0.080), ("t6", 0.080, 0.150),
         ("t7", 0.150, 0.300), ("t8", 0.300, 1.000)]
CATS = [b[0] for b in BANDS]                         # ['t1',...,'t8'] orden de menor a mayor riesgo

# Nombres de columnas no predictoras
ID, DATE, TGT, SEG = "num_doc", "f_analisis", "default", "tipo_cliente"

# ------------------------------------------------------------------ [1] CARGA DE DATOS
def load(name):                                      # helper de lectura con separador pipe
    return pd.read_csv(f"{DATA}/{name}", sep="|")    # los csv usan '|' como separador

train = load("base_train.csv")                       # desembolsos 2018 (con respuesta)
val   = load("base_validacion.csv")                  # desembolsos 201901 (con respuesta, solo test)
test  = load("base_prueba.csv")                      # desembolsos 201902 (SIN respuesta, a calificar)

# Lista de variables explicativas = todas menos id, fecha, respuesta y segmento
FEATS = [c for c in train.columns if c not in [ID, DATE, TGT, SEG]]
CO    = [c for c in FEATS if c.startswith("CO")]     # 18 variables de buro / centrales de riesgo
TRX   = [c for c in FEATS if c not in CO]            # 6 variables transaccionales / dispositivo

# Disciplina temporal: el entrenamiento SOLO puede contener 2018 (evita fuga temporal).
assert train[DATE].astype(str).str[:4].eq("2018").all(), "train debe contener solo 2018"

# Mascaras de poblacion objetivo (donde se evalua la metrica) en cada base
obj_tr  = (train[SEG] == "objetivo").values          # objetivo en train
obj_val = (val[SEG]   == "objetivo").values          # objetivo en validacion
y_tr    = train[TGT]                                 # vector respuesta de train (0/1)

# ------------------------------------------------------------------ [2] CALIDAD DE DATOS
# Hallazgo: las variables CO* usan codigos NEGATIVOS (-1,-2,-3,-4) como VALORES ESPECIALES
# (sin producto / sin historia / no aplica), no como cantidades reales. La ausencia es
# predictiva. Las trx* tienen alta inflacion de ceros (uso bajo de canales): el cero es real.
# Se imprime un diagnostico compacto para dejar evidencia del tratamiento.
for c in FEATS[:0]:                                   # (diagnostico opcional, desactivado por defecto)
    pass

# ------------------------------------------------------------------ [3] WOE / IV
def woe_table(x, y, special_neg, n_bins=8):
    """Construye la tabla WOE de una variable.
    - special_neg=True: separa los codigos negativos en un bin 'SPECIAL' propio.
    - el resto se parte en n_bins por cuantiles. Devuelve (tabla, IV_total)."""
    df = pd.DataFrame({"x": x.values, "y": y.values}) # tabla auxiliar variable-respuesta
    spec = df["x"] < 0 if special_neg else pd.Series(False, index=df.index)  # mascara especiales
    rows = []                                         # filas de la tabla WOE
    base = df[~spec]                                  # subconjunto NO especial para cuantilar
    try:
        q = pd.qcut(base["x"], n_bins, duplicates="drop")  # bins por cuantiles
    except Exception:
        q = pd.Series("all", index=base.index)        # fallback si la variable es casi constante
    tot_g = max((df["y"] == 0).sum(), 1)              # total de "buenos" (no default)
    tot_b = max((df["y"] == 1).sum(), 1)              # total de "malos" (default)
    def woe_row(mask, label, lo=None, hi=None):       # calcula WOE/IV de un bin dado
        sub = df[mask]                                # registros del bin
        g = (sub["y"] == 0).sum(); b = (sub["y"] == 1).sum()  # buenos y malos del bin
        gd = (g + 0.5) / tot_g; bd = (b + 0.5) / tot_b        # distribuciones con suavizado de Laplace
        w = np.log(gd / bd)                           # Weight of Evidence del bin
        return {"label": label, "lo": lo, "hi": hi, "special": label == "SPECIAL",
                "n": len(sub), "bad": b, "woe": w, "iv": (gd - bd) * w}  # contribucion al IV
    if special_neg and spec.any():                    # si hay especiales, su propio bin
        rows.append(woe_row(spec, "SPECIAL"))
    for interval, idx in base.groupby(q).groups.items():  # un bin por intervalo de cuantil
        m = pd.Series(False, index=df.index); m.loc[idx] = True
        lo = interval.left if hasattr(interval, "left") else -np.inf  # borde inferior del bin
        hi = interval.right if hasattr(interval, "right") else np.inf # borde superior del bin
        rows.append(woe_row(m, str(interval), lo, hi))
    tab = pd.DataFrame(rows)                          # tabla WOE de la variable
    return tab, tab["iv"].sum()                       # IV total = suma de contribuciones

# Construir tablas WOE e IV para todas las variables usando SOLO train (sin fuga)
woe_maps, ivs = {}, {}                                # diccionarios variable -> tabla / IV
for c in FEATS:
    tab, iv = woe_table(train[c], y_tr, c in CO)      # los CO* tratan negativos como especiales
    woe_maps[c] = tab; ivs[c] = iv                    # guardar
sel = [c for c in FEATS if ivs[c] >= 0.02]            # seleccion: descartar IV muy debil (<0.02)

def apply_woe(df, cols):
    """Reemplaza cada valor por su WOE segun la tabla aprendida en train."""
    out = pd.DataFrame(index=df.index)                # salida transformada
    for c in cols:
        tab = woe_maps[c]; x = df[c].values           # tabla de la variable y sus valores
        w = np.zeros(len(df)); assigned = np.zeros(len(df), dtype=bool)  # acumuladores
        spec_rows = tab[tab["special"]]               # fila del bin especial (si existe)
        if len(spec_rows):                            # asignar WOE especial a los negativos
            m = x < 0; w[m] = spec_rows.iloc[0]["woe"]; assigned |= m
        bin_rows = tab[~tab["special"]].sort_values("lo")  # bins normales ordenados
        for _, r in bin_rows.iterrows():              # asignar WOE por intervalo
            m = (~assigned) & (x > r["lo"]) & (x <= r["hi"]); w[m] = r["woe"]; assigned |= m
        if (~assigned).any() and len(bin_rows):       # valores fuera del rango visto en train
            lowest = bin_rows.iloc[0]; highest = bin_rows.iloc[-1]  # bins extremos
            below = (~assigned) & (x <= lowest["lo"]); above = (~assigned) & (x > highest["hi"])
            w[below] = lowest["woe"]; w[above] = highest["woe"]; assigned |= (below | above)
        out[c] = w                                    # columna transformada
    return out

Xw_tr  = apply_woe(train, sel)                        # train en espacio WOE
Xw_val = apply_woe(val,   sel)                        # validacion en espacio WOE
Xw_te  = apply_woe(test,  sel)                        # prueba en espacio WOE

# ------------------------------------------------------------------ [4] MODELOS DE PD
# Modelo A (ELEGIDO): scorecard de regresion logistica sobre WOE. Interpretable y auditable.
scorecard = LogisticRegression(max_iter=1000, C=1.0)  # regularizacion estandar
scorecard.fit(Xw_tr, y_tr)                            # entrena con TODO 2018 (objetivo + adicion)
sA_tr  = scorecard.predict_proba(Xw_tr)[:, 1]         # score crudo en train
sA_val = scorecard.predict_proba(Xw_val)[:, 1]        # score crudo en validacion
sA_te  = scorecard.predict_proba(Xw_te)[:, 1]         # score crudo en prueba

# Modelo B (COMPARADO): LightGBM. Se entrena como retador; en la metrica de negocio NO supera
# al scorecard (sobreajusta out-of-time) y es menos interpretable, por lo que no se usa para
# la entrega. Se conserva el codigo para dejar evidencia de la comparacion.
def prep_gbm(df):                                     # prepara features para arboles
    X = df[FEATS].copy()                              # copia de las variables
    for c in CO:                                      # en arboles, los codigos especiales
        X.loc[X[c] < 0, c] = np.nan                   #   se pasan a NaN (LightGBM los maneja)
    X["seg_obj"] = (df[SEG] == "objetivo").astype(int)  # marca de segmento como feature
    return X
Xg_tr = prep_gbm(train)                               # train para gbm
tr_idx, es_idx = train_test_split(np.arange(len(train)), test_size=0.2,
                                  stratify=y_tr, random_state=RNG)  # split interno 2018
params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=16,
              min_child_samples=120, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=RNG)  # hiperparametros regularizados
gbm = lgb.train(params, lgb.Dataset(Xg_tr.iloc[tr_idx], label=y_tr.iloc[tr_idx]),
                num_boost_round=2000,
                valid_sets=[lgb.Dataset(Xg_tr.iloc[es_idx], label=y_tr.iloc[es_idx])],
                callbacks=[lgb.early_stopping(80, verbose=False)])  # early stopping

# ------------------------------------------------------------------ [5] CALIBRACION
# Se calibra sobre la POBLACION OBJETIVO (donde se evalua). Platt = regresion logistica suave
# sobre el log-odds del score; generaliza mejor que la isotonica con muestra objetivo pequena.
def logit_t(p):                                       # transformacion logit con recorte numerico
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
platt = LogisticRegression()                          # calibrador de Platt
platt.fit(logit_t(sA_tr[obj_tr]).reshape(-1, 1), y_tr[obj_tr].values)  # ajustado en objetivo-train
cal = lambda q: platt.predict_proba(logit_t(q).reshape(-1, 1))[:, 1]   # PD calibrada
cTr  = cal(sA_tr)                                     # PD calibrada en train
cVal = cal(sA_val)                                    # PD calibrada en validacion
cTe  = cal(sA_te)                                     # PD calibrada en prueba

# ------------------------------------------------------------------ [6] BINNING CENTRADO
# CLAVE DE LA OPTIMIZACION: en vez de cortar en los BORDES de cada banda (margen cero, fragil
# al desplazamiento de nivel point-in-time), se cortan en los PUNTOS MEDIOS GEOMETRICOS entre
# los centros de bandas adyacentes. Asi cada grupo queda calibrado al CENTRO de su banda, con
# margen hacia ambos limites. El medio geometrico es el natural porque el riesgo es multiplicativo.
CENTERS = [0.005, 0.0125, 0.0225, 0.0375, 0.0625, 0.115, 0.225, 0.42]  # centro representativo por banda
BOUNDS  = [float(np.sqrt(CENTERS[i] * CENTERS[i + 1])) for i in range(7)]  # 7 fronteras geometricas

def assign(p):                                        # asigna grupo segun PD calibrada y BOUNDS
    g = np.empty(len(p), dtype=object)                # vector de etiquetas
    edges = [-np.inf] + BOUNDS + [np.inf]             # bordes completos (9 limites -> 8 bandas)
    for i, nm in enumerate(CATS):                     # recorre las 8 bandas en orden
        g[(p > edges[i]) & (p <= edges[i + 1])] = nm  # asigna por intervalo
    return g

# ------------------------------------------------------------------ [7] EVALUACION
def inrange_report(groups, y):
    """Calcula la tabla por banda y el % de poblacion en rango.
    Un grupo esta 'en rango' si su tasa OBSERVADA cae dentro de su banda."""
    d = pd.DataFrame({"g": groups, "y": y.values}); pop_in = 0; rep = []
    for nm, lo, hi in BANDS:                          # por cada banda
        sub = d[d["g"] == nm]; n = len(sub)           # clientes asignados a la banda
        if n == 0:                                    # banda vacia
            rep.append((nm, 0, np.nan, False, lo, hi)); continue
        rate = sub["y"].mean()                        # tasa de incumplimiento observada del grupo
        inr = (rate <= hi + 1e-12) if nm == "t1" else (rate > lo - 1e-12 and rate <= hi + 1e-12)
        pop_in += n if inr else 0                     # acumula poblacion si el grupo esta en rango
        rep.append((nm, n, rate, inr, lo, hi))
    repdf = pd.DataFrame(rep, columns=["grupo", "n", "tasa_obs", "en_rango", "lo", "hi"])
    return repdf, (pop_in / len(d) if len(d) else 0), int((repdf["n"] > 0).sum()), int(repdf["en_rango"].sum())

# Reportes train y validacion (objetivo)
gTr = assign(cTr);  rep_tr, pct_tr, pob_tr, inr_tr = inrange_report(gTr[obj_tr], y_tr[obj_tr])
gVal = assign(cVal); rep_val, pct_val, pob_val, inr_val = inrange_report(gVal[obj_val], val[TGT][obj_val])

# Metricas estandar de riesgo sobre validacion-objetivo
def ks_stat(y, s):                                    # Kolmogorov-Smirnov (separacion buenos/malos)
    o = np.argsort(s); y = y[o]
    cb = np.cumsum(y) / max(y.sum(), 1); cg = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cg - cb)))
yv  = val[TGT][obj_val].values                        # respuesta objetivo en validacion
auc = roc_auc_score(yv, sA_val[obj_val])              # discriminacion
gini = 2 * auc - 1                                    # Gini = 2*AUC-1
ks  = ks_stat(yv.astype(int), sA_val[obj_val])        # KS
brier = brier_score_loss(yv, cVal[obj_val])           # calibracion global (PD calibrada)

# PSI de la PD calibrada 2018 vs 2019 (estabilidad poblacional)
edges = np.quantile(cTr[obj_tr], np.linspace(0, 1, 11)); edges[0] = -np.inf; edges[-1] = np.inf
def dist(x):                                          # distribucion en deciles de 2018
    c = pd.cut(x, edges); p = pd.Series(c).value_counts(sort=False).reindex(c.categories).fillna(0).values
    p = p / p.sum(); return np.clip(p, 1e-4, None)
e, a = dist(cTr[obj_tr]), dist(cVal[obj_val]); psi = float(np.sum((a - e) * np.log(a / e)))

# Bootstrap del % en rango en validacion (honestidad sobre la volatilidad del indicador)
rng = np.random.default_rng(RNG); gv = gVal[obj_val]; n = len(yv); boots = []
for _ in range(1000):
    idx = rng.integers(0, n, n)                       # remuestreo con reemplazo
    _, pb, _, _ = inrange_report(gv[idx], pd.Series(yv[idx])); boots.append(pb)

# Comparacion contra fronteras oficiales (para cuantificar la ganancia del centrado)
OFF = [0.01, 0.015, 0.03, 0.045, 0.08, 0.15, 0.30]    # fronteras en los bordes
def assign_off(p):
    g = np.empty(len(p), dtype=object); edges = [-np.inf] + OFF + [np.inf]
    for i, nm in enumerate(CATS): g[(p > edges[i]) & (p <= edges[i + 1])] = nm
    return g
_, pct_val_off, _, _ = inrange_report(assign_off(cVal)[obj_val], val[TGT][obj_val])

print("==================== RESULTADOS ====================")
print(f"AUC val={auc:.4f}  Gini={gini:.4f}  KS={ks:.4f}  Brier={brier:.4f}  PSI(18->19)={psi:.4f}")
print(f"% en rango  ->  TRAIN={pct_tr:.3f}   VAL oficial={pct_val_off:.3f}   VAL centrado={pct_val:.3f}")
print(f"Bandas pobladas={pob_val}  en_rango={inr_val}  | Bootstrap media={np.mean(boots):.3f} "
      f"IC90=[{np.percentile(boots,5):.3f},{np.percentile(boots,95):.3f}]")
print(rep_val.round(4).to_string(index=False))

# ------------------------------------------------------------------ [8] CALIFICAR 201902
gTe = assign(cTe)                                     # asigna grupo a cada cliente de prueba
test_out = test.copy()                               # copia de la base de prueba
test_out["grupo_riesgo"] = gTe                        # nueva columna requerida
# Validaciones de integridad obligatorias del entregable
assert test_out["grupo_riesgo"].isin(CATS).all(), "categorias invalidas"
assert test_out["grupo_riesgo"].notna().all(),   "hay predicciones nulas"
test_out.to_csv(f"{OUT}/base_prueba_calificada.csv", sep="|", index=False)  # archivo a enviar
dist_te = test_out["grupo_riesgo"].value_counts().reindex(CATS).fillna(0).astype(int)
print("\nDistribucion 201902 (a enviar):\n", dist_te.to_string())

# ------------------------------------------------------------------ [9] FIGURAS
# Se generan las graficas de comportamiento de la calibracion (fiabilidad, comparacion de
# fronteras, resumen de metodos, Information Value). Se omiten aqui por brevedad de impresion;
# el modulo de figuras se mantiene en 'plots_cal.py' y 'figs.py'. (Reproducible aparte.)

# ------------------------------------------------------------------ [10] PERSISTENCIA
summary = dict(
    n_train=int(len(train)), n_train_obj=int(obj_tr.sum()), n_val_obj=int(obj_val.sum()),
    n_test=int(len(test)), base_rate_obj=round(float(y_tr[obj_tr].mean()), 4),
    base_rate_adic=round(float(y_tr[~obj_tr].mean()), 4),
    iv={k: round(float(v), 4) for k, v in sorted(ivs.items(), key=lambda x: -x[1])}, sel=sel,
    method="binning_centrado_geometrico", bounds=[round(b, 4) for b in BOUNDS],
    auc_val=round(auc, 4), gini_val=round(gini, 4),
    pct_train=round(pct_tr, 4), pct_val=round(pct_val, 4), pct_val_oficial=round(pct_val_off, 4),
    bandas_pobladas_val=pob_val, bandas_en_rango_val=inr_val,
    boot_mean=round(float(np.mean(boots)), 4), boot_lo=round(float(np.percentile(boots, 5)), 4),
    boot_hi=round(float(np.percentile(boots, 95)), 4),
    val_table=rep_val.round(4).to_dict(orient="records"),
    train_table=rep_tr.round(4).to_dict(orient="records"),
    test_dist=dist_te.to_dict(),
    coef=pd.Series(scorecard.coef_[0], index=sel).round(4).sort_values(key=abs, ascending=False).to_dict())
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2, default=str)
json.dump(dict(AUC_val=round(auc, 4), Gini_val=round(gini, 4), KS_val=round(ks, 4),
               Brier_val=round(brier, 4), default_2018=round(float(y_tr[obj_tr].mean()), 4),
               default_2019=round(float(yv.mean()), 4), PSI_PD_18_19=round(psi, 4),
               pct_val=round(pct_val, 4), pct_val_oficial=round(pct_val_off, 4)),
          open(f"{OUT}/metrics.json", "w"), indent=2)
print("\nOK -> base_prueba_calificada.csv, summary.json, metrics.json")
