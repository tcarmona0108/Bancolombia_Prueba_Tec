# Prueba Analítica de Riesgo de Crédito — Entregables y trazabilidad

Solución de un modelo de **probabilidad de incumplimiento (PD)** que clasifica clientes en
ocho grupos de riesgo (T1–T8). Métrica del ejercicio: **% de población objetivo "en rango"**
(proporción de clientes en grupos cuya tasa de incumplimiento observada cae dentro de la banda
de PD del grupo).

**Resultado final (validación out-of-time 201901, población objetivo): 94.5% en rango**, con
las 8 bandas pobladas y 6 en rango. Frente al 80% que da el binning con fronteras en los bordes.

---

## 1. El flujo de extremo a extremo (de lo general a lo específico)

El pipeline completo está en `codigo/pipeline_completo.py`, comentado línea por línea. Reproduce
estas diez etapas en orden:

| # | Etapa | Qué se hace | Decisión clave |
|---|-------|-------------|----------------|
| 0 | Marco conceptual | Definir qué se optimiza (calibración + binning, no clasificación) | La métrica premia tasas observadas en rango, no AUC |
| 1 | Carga y disciplina temporal | 2018 entrena · 201901 valida · 201902 califica | Sin fuga temporal (assert de año) |
| 2 | Calidad de datos | Códigos negativos del buró = valores especiales; ceros trx = reales | Tratar la ausencia como categoría predictiva |
| 3 | WOE / IV | Transformar variables y seleccionar por Information Value ≥ 0.02 | Valores especiales como bin propio (WOE) |
| 4 | Modelos de PD | Scorecard logístico (elegido) vs LightGBM (comparado) | Interpretable y auditable; LightGBM sobreajusta out-of-time |
| 5 | Calibración | Platt sobre población objetivo | Platt > isotónica (no sobreajusta muestra pequeña) |
| 6 | Binning a 8 bandas | Fronteras en puntos medios **geométricos** entre centros | Margen hacia ambos lados → robustez al drift |
| 7 | Evaluación | En rango, AUC, KS, Brier, PSI, bootstrap | Honestidad sobre volatilidad del indicador |
| 8 | Calificación 201902 | `base_prueba_calificada.csv` con `grupo_riesgo` | 0 nulos, solo t1–t8 |
| 9 | Figuras | Fiabilidad, comparación, resumen, IV | Evidencia visual del comportamiento |
| 10 | Persistencia | `summary.json`, `metrics.json` | Métricas reproducibles |

---

## 2. La historia (investigación → proceso → optimizaciones → resultado)

**Investigación.** El problema es de calibración point-in-time (PIT) de PD, no de clasificación.
La métrica de negocio penaliza tanto pasarse por encima de una banda (asumir más riesgo del
aprobado) como por debajo (dejar buenos clientes fuera).

**Proceso técnico.** Sobre un segmento de bajo uso de canales, las variables de buró dominan la
señal. Se transformaron con WOE, se seleccionaron por IV, y se ajustó un scorecard logístico.

**Optimización 1 — Calibración.** Cambiar isotónica → Platt subió el % en rango de 55.9% a 80.0%.
La isotónica sobreajustaba la muestra objetivo; Platt generaliza.

**Diagnóstico — PIT vs TTC.** La tasa de default cayó de 9.08% (2018) a 7.25% (2019) con PSI ≈
0.004 (ranking estable). Es un desplazamiento de *nivel* del ciclo, no del modelo. Por eso las
bandas de cola caían bajo su piso.

**Optimización 2 — Binning centrado.** En vez de cortar en los bordes de banda (margen cero,
frágil al drift), se cortó en los puntos medios geométricos entre centros de banda. Esto subió
el % en rango de 80.0% a **94.5%**, mejorando **también en entrenamiento** (83.5% → 85.1%): la
señal de que es una mejora estructural, no un ajuste a la muestra de prueba. Recupera la banda T7.

**Qué queda fuera (honesto).** T2 (banda estrecha 1%–1.5%, límite de discriminación) y T8 (14
clientes, ruido de muestra). No se corrigen con umbrales; requerirían más señal o más datos.

---

## 3. Estructura de archivos

```
entregables/
├── Documento_Prueba_Riesgo_Credito.docx   (1) Documento con las 8 fases + análisis + bosquejo
├── base_prueba_calificada.csv             (2) Base 201902 calificada (grupo_riesgo, sin nulos)
├── solucion_riesgo_credito.ipynb          Notebook reproducible y narrado
├── graficas/                              Las gráficas de comportamiento de la calibración
└── codigo/                                (3) Códigos documentados
    ├── pipeline_completo.py               FLUJO PRINCIPAL (canónico, comentado línea por línea)
    ├── figuras/                           Scripts que generan las gráficas
    ├── exploracion/                       Evidencia de las optimizaciones (la historia)
    │   ├── pipeline.py                     módulo de funciones compartidas
    │   ├── 01_modelos_y_calibracion.py     comparación de modelos y calibraciones
    │   ├── 02_binning_centrado.py          descubrimiento del binning centrado
    │   ├── 03_optimizacion_umbral_cv.py    por qué el optimizador libre sobreajusta
    │   └── 04_diagnostico_pit_ttc_psi.py   diagnóstico PIT/TTC y PSI
    └── resultados/                        summary.json y metrics.json
```

## 4. Cómo reproducir

```bash
pip install numpy pandas scikit-learn lightgbm matplotlib
# Indicar dónde están los csv de entrada y dónde escribir las salidas:
DATA_DIR="/ruta/a/los/csv" OUT_DIR="/ruta/de/salida" python3 codigo/pipeline_completo.py
```
Semilla fija (RNG=42). Disciplina temporal estricta: entrena 2018, valida 201901, califica 201902.

## 5. Cobertura de los requisitos del ejercicio

1. **Documento del proceso** → `Documento_Prueba_Riesgo_Credito.docx` (8 fases, análisis avanzado,
   datos adicionales ideales con factibilidad/costo, y bosquejo del sistema).
2. **Base calificada** → `base_prueba_calificada.csv` (columna `grupo_riesgo`, t1–t8, sin nulos).
3. **Códigos documentados** → carpeta `codigo/` (pipeline canónico + exploración + figuras).
4. **Diseño del sistema de deployment** → Anexo del documento: arquitectura AWS de 6 capas (S3, Redshift/DBT, SageMaker, API Gateway/Lambda), diagrama, ciclo de vida y gobernanza (SFC).
