# -*- coding: utf-8 -*-
# Genera un diagrama de arquitectura PROFESIONAL con vocabulario de diagrama
# (bucket de data lake, cilindros de base de datos, contenedor MLOps, hexagono API,
# iconos de consumo, decision y lazo de re-entrenamiento). SVG -> PNG alta resolucion.
import cairosvg

NAVY="#003C71"; BLUE="#1267A8"; LT="#E9F1F8"; AWS="#EC7211"; GREEN="#1E8E4E"
GOLD="#E0A800"; GREY="#5B6675"; RED="#C0392B"; DBBLUE="#2E6DA4"; WHITE="#FFFFFF"

def lane(x,w,title,sub,color=NAVY):
    return f'''
    <rect x="{x}" y="135" width="{w}" height="470" rx="14" fill="{LT}" stroke="{color}" stroke-width="1.6"/>
    <rect x="{x}" y="135" width="{w}" height="40" rx="14" fill="{color}"/>
    <rect x="{x}" y="158" width="{w}" height="17" fill="{color}"/>
    <text x="{x+w/2}" y="161" text-anchor="middle" fill="white" font-size="16" font-weight="700" font-family="Arial">{title}</text>
    <text x="{x+w/2}" y="190" text-anchor="middle" fill="{BLUE}" font-size="12.5" font-weight="700" font-style="italic" font-family="Arial">{sub}</text>'''

def card(x,y,w,h,lines,fill=WHITE,stroke=BLUE,tcol=NAVY,fs=12.5):
    t="".join(f'<text x="{x+w/2}" y="{y+h/2-(len(lines)-1)*8+i*16}" text-anchor="middle" fill="{tcol}" font-size="{fs}" font-family="Arial">{ln}</text>' for i,ln in enumerate(lines))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>{t}'

def doc(x,y,w,h,label):  # tarjeta tipo documento con esquina doblada
    f=14
    return f'''<path d="M{x},{y} h{w-f} l{f},{f} v{h-f} h{-w} z" fill="white" stroke="{BLUE}" stroke-width="1.5"/>
    <path d="M{x+w-f},{y} v{f} h{f} z" fill="{LT}" stroke="{BLUE}" stroke-width="1.2"/>
    <text x="{x+w/2}" y="{y+h/2+4}" text-anchor="middle" fill="{NAVY}" font-size="12.5" font-family="Arial">{label}</text>'''

def bucket(cx,cy,label,sub):  # icono AWS S3 (bucket)
    w,h=120,96; x,y=cx-w/2,cy-h/2; r=12
    return f'''<path d="M{x+10},{y} h{w-20} l8,18 v{h-30} a{w/2},14 0 0 1 {-w},0 v{-(h-30)} z" fill="{AWS}" stroke="#B95B0E" stroke-width="1.6"/>
    <ellipse cx="{cx}" cy="{y+18}" rx="{w/2-2}" ry="13" fill="#F08B3A" stroke="#B95B0E" stroke-width="1.4"/>
    <text x="{cx}" y="{cy+4}" text-anchor="middle" fill="white" font-size="15" font-weight="700" font-family="Arial">{label}</text>
    <text x="{cx}" y="{cy+24}" text-anchor="middle" fill="white" font-size="10.5" font-family="Arial">{sub}</text>'''

def cylinder(cx,cy,label,sub,fill=DBBLUE):  # base de datos (Redshift)
    w,h=120,96; x,y=cx-w/2,cy-h/2; ry=14
    return f'''<path d="M{x},{y+ry} a{w/2},{ry} 0 0 1 {w},0 v{h-2*ry} a{w/2},{ry} 0 0 1 {-w},0 z" fill="{fill}" stroke="#1c4e78" stroke-width="1.6"/>
    <ellipse cx="{cx}" cy="{y+ry}" rx="{w/2}" ry="{ry}" fill="#3f81bf" stroke="#1c4e78" stroke-width="1.4"/>
    <text x="{cx}" y="{cy+2}" text-anchor="middle" fill="white" font-size="15" font-weight="700" font-family="Arial">{label}</text>
    <text x="{cx}" y="{cy+22}" text-anchor="middle" fill="white" font-size="10.5" font-family="Arial">{sub}</text>'''

def hexagon(cx,cy,w,h,label,sub,fill=BLUE):
    o=h/2
    pts=f"{cx-w/2+o},{cy-h/2} {cx+w/2-o},{cy-h/2} {cx+w/2},{cy} {cx+w/2-o},{cy+h/2} {cx-w/2+o},{cy+h/2} {cx-w/2},{cy}"
    return f'''<polygon points="{pts}" fill="{fill}" stroke="{NAVY}" stroke-width="1.6"/>
    <text x="{cx}" y="{cy-2}" text-anchor="middle" fill="white" font-size="13.5" font-weight="700" font-family="Arial">{label}</text>
    <text x="{cx}" y="{cy+15}" text-anchor="middle" fill="white" font-size="10" font-family="Arial">{sub}</text>'''

def diamond(cx,cy,w,h,lines,fill=GREEN):
    pts=f"{cx},{cy-h/2} {cx+w/2},{cy} {cx},{cy+h/2} {cx-w/2},{cy}"
    t="".join(f'<text x="{cx}" y="{cy-2+(i-(len(lines)-1)/2)*13}" text-anchor="middle" fill="white" font-size="10.5" font-weight="700" font-family="Arial">{ln}</text>' for i,ln in enumerate(lines))
    return f'<polygon points="{pts}" fill="{fill}" stroke="#14633a" stroke-width="1.5"/>{t}'

def user_icon(cx,cy):
    return f'''<circle cx="{cx}" cy="{cy-10}" r="10" fill="{NAVY}"/>
    <path d="M{cx-16},{cy+14} a16,14 0 0 1 32,0 z" fill="{NAVY}"/>'''
def laptop_icon(cx,cy):
    return f'''<rect x="{cx-18}" y="{cy-14}" width="36" height="24" rx="2" fill="{NAVY}"/>
    <rect x="{cx-15}" y="{cy-11}" width="30" height="18" fill="{LT}"/>
    <path d="M{cx-24},{cy+14} h48 l-4,-4 h-40 z" fill="{NAVY}"/>'''
def shield_icon(cx,cy):
    return f'<path d="M{cx},{cy-16} l16,6 v10 a16,18 0 0 1 -16,16 a16,18 0 0 1 -16,-16 v-10 z" fill="{NAVY}"/>'

def arrow(x1,y1,x2,y2,color=GOLD,w=3.4,dash=""):
    d=f'stroke-dasharray="7,5"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" marker-end="url(#ah_{color[1:]})" {d}/>'

def curve(x1,y1,x2,y2,cx,cy,color=GREEN,dash=True):
    d='stroke-dasharray="8,5"' if dash else ""
    return f'<path d="M{x1},{y1} Q{cx},{cy} {x2},{y2}" fill="none" stroke="{color}" stroke-width="2.6" {d} marker-end="url(#ah_{color[1:]})"/>'

def marker(color):
    return f'<marker id="ah_{color[1:]}" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 z" fill="{color}"/></marker>'

S=[]
S.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1500 880" font-family="Arial">')
S.append(f'<defs>{marker(GOLD)}{marker(GREEN)}{marker(NAVY)}</defs>')
S.append('<rect x="0" y="0" width="1500" height="880" fill="white"/>')
# Titulo
S.append(f'<text x="750" y="48" text-anchor="middle" fill="{NAVY}" font-size="25" font-weight="800">Arquitectura de deployment del modelo de scoring crediticio</text>')
S.append(f'<text x="750" y="76" text-anchor="middle" fill="{GREY}" font-size="15">Pipeline de MLOps sobre AWS · del dato crudo al consumo en canales</text>')
S.append(f'<text x="40" y="120" fill="{GOLD}" font-size="14" font-weight="700">Flujo de datos y scoring  ───────────────►</text>')

# Lanes
S.append(lane(30,230,"1 · Fuentes","CRM · Buró · Canales"))
S.append(lane(290,210,"2 · Data Lake","AWS S3"))
S.append(lane(530,230,"3 · Staging","Redshift · DBT · Glue"))
S.append(lane(790,330,"4 · MLOps","AWS SageMaker"))
S.append(lane(1150,150,"5 · Exposición","API Gateway · Lambda"))
S.append(lane(1330,150,"6 · Consumo","Canales · BI"))

# L1 fuentes (documentos)
S.append(doc(60,230,170,58,"CRM / Core (trx*)"))
S.append(doc(60,320,170,58,"Buró (CO01/CO02)"))
S.append(doc(60,410,170,72,"Externas (macro,"))
S.append(f'<text x="145" y="462" text-anchor="middle" fill="{NAVY}" font-size="12.5">sectorial)</text>')

# L2 data lake bucket
S.append(bucket(395,340,"S3","Parquet · versionado"))
S.append(f'<text x="395" y="470" text-anchor="middle" fill="{GREY}" font-size="11">Fuente única de verdad</text>')
S.append(f'<text x="395" y="488" text-anchor="middle" fill="{GREY}" font-size="11">partición año/mes · IAM</text>')

# L3 staging cylinder + DBT tag
S.append(cylinder(645,330,"Redshift","dataset base"))
S.append(card(585,430,120,40,["DBT + Glue"],fill="#DDeeff",stroke=BLUE,fs=12))
S.append(f'<text x="645" y="492" text-anchor="middle" fill="{GREY}" font-size="11">limpieza · reglas · features</text>')

# L4 MLOps - 3 subcomponentes + decision
S.append(card(815,210,280,58,["Training Job","preproc · scorecard · Platt"],fill="#E7F0FA",stroke=NAVY,fs=12))
S.append(card(815,290,280,52,["Model Registry","versiones · fronteras · métricas"],fill="#E7F0FA",stroke=NAVY,fs=11.5))
S.append(card(815,366,280,52,["Model Monitor","data drift · concept drift"],fill="#E7F0FA",stroke=NAVY,fs=11.5))
S.append(diamond(955,500,210,80,["¿Grupo fuera de","rango 2 meses?"]))
# flechas internas MLOps
S.append(arrow(955,268,955,290,NAVY,2.4))
S.append(arrow(955,342,955,366,NAVY,2.4))
S.append(arrow(955,418,955,460,NAVY,2.4))

# L5 API hexagon + lambda + cache
S.append(hexagon(1225,300,150,66,"API Gateway","REST · OAuth2"))
S.append(card(1162,380,126,42,["Lambda"],fill=BLUE,stroke=NAVY,tcol="white",fs=13))
S.append(card(1162,432,126,40,["ElastiCache"],fill="#DDEEFF",stroke=BLUE,fs=11.5))
S.append(f'<text x="1225" y="500" text-anchor="middle" fill="{GREY}" font-size="10.5">&lt;300 ms p95 · CloudWatch</text>')

# L6 consumo iconos
for (yy,fn,lab1,lab2) in [(250,user_icon,"Riesgo / BI","QuickSight"),(360,laptop_icon,"App / Web","decisión RT"),(480,shield_icon,"Auditoría","cumplimiento")]:
    S.append(fn(1405,yy))
    S.append(f'<text x="1405" y="{yy+34}" text-anchor="middle" fill="{NAVY}" font-size="12" font-weight="700">{lab1}</text>')
    S.append(f'<text x="1405" y="{yy+50}" text-anchor="middle" fill="{GREY}" font-size="10.5">{lab2}</text>')

# Flechas de flujo entre lanes (gold)
S.append(arrow(232,340,288,340))         # 1->2
S.append(arrow(458,340,528,340))         # 2->3
S.append(arrow(708,330,788,330))         # 3->4 (a Training)
S.append(arrow(1098,300,1148,300))       # 4->5 (registry/monitor a API)  approx
S.append(arrow(1302,300,1328,300))       # 5->6

# Decision: Si -> reentrenar (curva verde a Staging),  No -> sigue sirviendo (a API)
S.append(curve(850,500,645,372,720,560,GREEN,True))   # Si: reentrenar hacia staging
S.append(f'<text x="700" y="585" text-anchor="middle" fill="{GREEN}" font-size="12" font-weight="700">Sí → re-entrenar y validar</text>')
S.append(arrow(1060,500,1150,360,GREEN,2.6,"dash"))    # No-> sirve via API
S.append(f'<text x="1120" y="520" text-anchor="middle" fill="{GREEN}" font-size="11">No → sigue sirviendo</text>')

# Banda de gobernanza
S.append(f'<rect x="30" y="640" width="1450" height="54" rx="10" fill="#FFF6DE" stroke="{GOLD}" stroke-width="1.4"/>')
S.append(f'<text x="750" y="662" text-anchor="middle" fill="#7a5c00" font-size="13.5" font-weight="700">Gobernanza transversal</text>')
S.append(f'<text x="750" y="682" text-anchor="middle" fill="#7a5c00" font-size="12">IAM / RBAC  ·  trazabilidad de cada inferencia  ·  explicabilidad SHAP  ·  separación de ambientes  ·  disaster recovery multi-región (SFC)</text>')

# Nota de ciclo de vida
S.append(f'<rect x="30" y="712" width="1450" height="48" rx="10" fill="#EAF1F8" stroke="{BLUE}" stroke-width="1.2"/>')
S.append(f'<text x="750" y="732" text-anchor="middle" fill="{NAVY}" font-size="13" font-weight="700">Ciclo de vida en producción (mensual)</text>')
S.append(f'<text x="750" y="751" text-anchor="middle" fill="{GREY}" font-size="11.5">DBT actualiza staging  →  SageMaker recalcula grupos (scoring)  →  evaluación de drift contra rangos T1–T8  →  re-entrenamiento y promoción controlada si procede</text>')

# Leyenda de formas
lx=40; ly=800
S.append(f'<text x="40" y="792" fill="{NAVY}" font-size="12" font-weight="700">Convenciones:</text>')
leg=[("bucket","Data Lake (objeto)",AWS),("cilindro","Base de datos",DBBLUE),("hexágono","Servicio / API",BLUE),("rombo","Decisión",GREEN),("documento","Fuente de datos",WHITE)]
xx=150
for shp,lbl,col in leg:
    S.append(f'<rect x="{xx}" y="792" width="16" height="14" rx="3" fill="{col}" stroke="{NAVY}" stroke-width="1"/>')
    S.append(f'<text x="{xx+22}" y="804" fill="{GREY}" font-size="11.5">{lbl}</text>')
    xx+=250
S.append('</svg>')

svg="".join(S)
open("arch_deployment.svg","w").write(svg)
cairosvg.svg2png(bytestring=svg.encode("utf-8"),write_to="arch_deployment.png",output_width=1900,output_height=1115,background_color="white")
print("PNG generado")
