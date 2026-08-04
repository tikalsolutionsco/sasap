"""Pruebas del glosario.

La primera parte NO necesita modelos ni microfono: comprueba la logica de
marcadores, la normalizacion de grafia y el aviso cuando el MT los deforma.

La segunda parte SI necesita models/opus-mt-es-en-ct2 (la salta sola si no
esta). Es la que importa de verdad, porque el bug anterior era justamente
que el marcador no sobrevivia al traductor -- algo que ningun test con un
MT simulado habria detectado.

    python test_glossary.py
"""
import sys

from config import GLOSSARY_PATH, MTConfig
from engines import Glossary

ok = 0


def check(nombre, cond, detalle=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {nombre}  {detalle}")
    assert cond, nombre
    ok += 1


print("1) marcadores y grafia (sin modelos)")
g = Glossary(terms=["SharePoint Framework", "SharePoint", "OneDrive", "SPFx"])

prot, terms = g.protect("subimos el archivo a onedrive desde sharepoint framework")
check("sustituye los terminos", "XX0XX" in prot and "XX1XX" in prot, prot)
check("no deja el termino original", "onedrive" not in prot.lower(), prot)

# El termino largo debe ganar: si "SharePoint" casara primero, quedaria
# "XX1XX Framework" y el compuesto se partiria.
check("el termino mas largo tiene prioridad",
      "framework" not in prot.lower(), prot)

restaurado = g.restore(prot, terms)
check("restaura con la grafia del glosario",
      "OneDrive" in restaurado and "SharePoint Framework" in restaurado,
      restaurado)
check("no quedan marcadores", "XX" not in restaurado, restaurado)

vacio, sin_terms = g.protect("aqui no hay ningun termino tecnico")
check("frase sin terminos queda intacta",
      vacio == "aqui no hay ningun termino tecnico" and sin_terms == {})

# Si el MT deforma un marcador, restore() debe limpiarlo igualmente en vez
# de dejar "XX0XX" saliendo por el altavoz.
sucio = g.restore("we upload it to XX9XX today", {0: "OneDrive"})
check("limpia marcadores huerfanos", "XX9XX" not in sucio, sucio)

print("\n2) glosario cargado desde glossary.txt")
gf = Glossary(path=GLOSSARY_PATH)
p2, t2 = gf.protect("vamos a usar spfx con react")
check("el archivo se leyo", len(t2) == 2, f"{t2}")
check("aplica el mapeo 'origen => destino'",
      gf.restore(p2, t2).count("SPFx") == 1, gf.restore(p2, t2))

print("\n3) integracion con el traductor real")
if not (MTConfig().model_dir / "model.bin").exists():
    print("  SALTADO: faltan los modelos (corre python setup_models.py)")
else:
    from engines import Translator

    mt = Translator(MTConfig())
    casos = [
        ("vamos a usar spfx con react y graphql", ["SPFx", "React", "GraphQL"]),
        ("el api rest devuelve el html", ["API", "REST", "HTML"]),
        ("subimos el archivo a onedrive", ["OneDrive"]),
    ]
    for src, esperados in casos:
        prot, terms = gf.protect(src)
        salida = gf.restore(mt.translate(prot), terms)
        faltan = [e for e in esperados if e not in salida]
        check(f"{src[:34]!r}", not faltan, f"-> {salida}")
        check("  sin marcadores residuales", "XX" not in salida.upper()
              or not any(c.isdigit() for c in salida), salida)

print(f"\n{ok} comprobaciones OK")
