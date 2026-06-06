# -*- coding: utf-8 -*-
# Reconstruccion vectorial del isotipo Bancolombia (tres barras) en 3 variantes.
import cairosvg
NEGRO="#2C2A29"; AMARILLO="#FFCD00"; BLANCO="#FFFFFF"
def bars(color):
    # tres barras paralelogramo en escalera, inclinadas (estilo Bancolombia)
    g='<g transform="rotate(-13 120 120)">'
    g+=f'<rect x="52"  y="60"  width="120" height="30" rx="8" fill="{color}"/>'
    g+=f'<rect x="40"  y="103" width="152" height="30" rx="8" fill="{color}"/>'
    g+=f'<rect x="74"  y="146" width="104" height="30" rx="8" fill="{color}"/>'
    g+='</g>'
    return g
def svg_plain(color):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">{bars(color)}</svg>'
def svg_circle(barcol,bg):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">'
            f'<circle cx="120" cy="120" r="118" fill="{bg}"/>{bars(barcol)}</svg>')
# 1) barras blancas (para fondos oscuros)
cairosvg.svg2png(bytestring=svg_plain(BLANCO).encode(),write_to="logo_white.png",output_width=600,output_height=600)
# 2) barras negras (para fondos claros)
cairosvg.svg2png(bytestring=svg_plain(NEGRO).encode(),write_to="logo_dark.png",output_width=600,output_height=600)
# 3) icono circular negro con barras blancas (portada)
cairosvg.svg2png(bytestring=svg_circle(BLANCO,NEGRO).encode(),write_to="logo_circle.png",output_width=700,output_height=700)
print("logos OK")
