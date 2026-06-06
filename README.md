# Prueba Analítica de Riesgo de Crédito — Bancolombia

Modelo de **probabilidad de incumplimiento (PD)** que clasifica clientes en ocho grupos de
riesgo (T1–T8), optimizando el **% de población objetivo "en rango"** (que la tasa de
incumplimiento observada de cada grupo caiga dentro de su banda de PD).

> **Resultado (validación out-of-time 201901):** 94.5% de población en rango · 8 bandas pobladas · 6 en rango.



---

## Estructura

```
.
├── README.md                  · este archivo (landing del repo)
├── requirements.txt           · dependencias del pipeline
└── entregables/               · TODOS los entregables de la prueba
    ├── README.md              · trazabilidad detallada (de lo general a lo específico)
    ├── Documento_Prueba_Riesgo_Credito.docx   (1) documento del proceso (8 fases)
    ├── base_prueba_calificada.csv             (2) base 201902 calificada (grupo_riesgo)
    ├── solucion_riesgo_credito.ipynb          notebook narrado y reproducible
    ├── graficas/              · figuras de calibración, arquitectura y activos de marca
    └── codigo/                (3) código documentado
        ├── pipeline_completo.py     · flujo canónico de extremo a extremo
        ├── figuras/                 · scripts que generan figuras y logo
        ├── exploracion/             · evidencia de las optimizaciones (la historia)
        └── resultados/              · summary.json y metrics.json
```

## Cómo reproducir

```bash
pip install -r requirements.txt
DATA_DIR="/ruta/a/los/csv" OUT_DIR="/ruta/de/salida" python3 entregables/codigo/pipeline_completo.py
```

Semilla fija (`RNG=42`). Disciplina temporal estricta: entrena 2018, valida 201901, califica 201902.

## Cobertura de los requisitos

1. **Documento del proceso** → `entregables/Documento_Prueba_Riesgo_Credito.docx`
2. **Base calificada** → `entregables/base_prueba_calificada.csv` (`grupo_riesgo` ∈ t1…t8, sin nulos)
3. **Código documentado** → `entregables/codigo/`
4. **Diseño del sistema de deployment** → Anexo del documento (arquitectura AWS de 6 capas)

Para el detalle metodológico y la historia completa, ver **`entregables/README.md`**.
