"""Evolución histórica de las siete celdas. No genera pronósticos.

Instalar: python -m pip install pandas numpy openpyxl matplotlib
Ejecutar: python evolucion_historica_celdas.py "D:\\Datos Represa"

Abre dos figuras y muestra un resumen en la terminal. No escribe archivos por
defecto y nunca guarda imágenes. --por-celda añade siete figuras individuales.
--exportar CARPETA permite guardar voluntariamente tablas CSV y metodología JSON.

Referencia por defecto: primera fecha observada válida común a las siete celdas;
el final también es común. --referencia individual toma la primera lectura válida
de cada celda dentro del periodo elegido, con su propio final. Así se puede ver
toda la historia, aunque los periodos y puntos cero ya no sean iguales.

Cambio relativo (mm) = 1000 * [Delta(t) - Delta(fecha de referencia)].
Según la fórmula del Excel, Delta = cota de instalación - cota calculada de celda:
positivo corresponde a descenso de COTA CALCULADA respecto de la referencia;
negativo, ascenso de cota calculada. Interpretarlo como desplazamiento físico
exige confirmar consistencia de referencias y correcciones con el técnico.
No se toma el valor absoluto, no se invierte el signo y no se acumula Delta.

La mediana móvil de 90 días resume observaciones anteriores y del día, con un
mínimo de 45 lecturas. No se muestran valores de tendencia en días sin lectura.
Las pendientes anuales son ajustes lineales descriptivos, por mínimos cuadrados,
sobre las mediciones diarias del año. Se exigen 30 lecturas y un intervalo de
al menos 180 días entre primera y última. No se extrapolan ni clasifican seguridad
o estabilización. Un salto dentro del año puede dominar la pendiente.

Se conservan ATIPICO_IQR. Se excluyen objetivos ausentes o NO_EVALUABLE. Las
lecturas múltiples del mismo día se agregan por mediana. No se interpolan huecos
ni se extrapola el nivel del embalse. Se mantienen todas las amplitudes gráficas.

Los metadatos proceden del archivo 1-C-2026(1).xlsx, cabeceras de cada hoja CA.
El orden por cota no implica que los sensores formen una única columna vertical.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Orden de mayor a menor altura de instalación. Metros sobre el nivel del mar.
METADATOS = {
    "CA-6": (3728.058, "2011-09-28", "0+230"),
    "CA-5": (3727.939, "2011-09-28", "0+270"),
    "CA-7": (3727.818, "2011-09-28", "0+270"),
    "CA-4": (3714.055, "2011-02-22", "0+204"),
    "CA-3": (3713.995, "2011-02-28", "0+230"),
    "CA-2": (3713.931, "2011-02-28", "0+206"),
    "CA-1": (3705.210, "2010-11-30", "0+230"),
}


def numerica(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False),
                         errors="coerce").replace([np.inf, -np.inf], np.nan)


def leer(archivo, celda):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        d = pd.read_excel(archivo, engine="openpyxl")
    d.columns = [str(c).strip().lower() for c in d]
    necesarias = {"fecha", "instrumento", "delta_m_analisis", "cota_embalse_m"}
    if not necesarias <= set(d):
        raise ValueError(f"{archivo.name}: faltan {sorted(necesarias-set(d))}.")
    if d.columns.duplicated().any():
        raise ValueError(f"{archivo.name}: nombres de columnas repetidos.")
    if set(d.instrumento.dropna().astype(str).str.strip()) != {celda}:
        raise ValueError(f"{archivo.name}: no contiene exclusivamente {celda}.")
    d.fecha = pd.to_datetime(d.fecha, errors="coerce").dt.normalize()
    for c in ("delta_m_analisis", "cota_embalse_m"):
        d[c] = numerica(d[c])
    no_evaluables = atipicos = 0
    if "estado_iqr" in d:
        if not set(d.estado_iqr.dropna()) <= {"DENTRO_IQR", "ATIPICO_IQR", "NO_EVALUABLE"}:
            raise ValueError(f"{archivo.name}: estados IQR inesperados.")
        no_evaluables = int((d.estado_iqr == "NO_EVALUABLE").sum())
        atipicos = int((d.estado_iqr == "ATIPICO_IQR").sum())
        d.loc[d.estado_iqr == "NO_EVALUABLE", "delta_m_analisis"] = np.nan
    fechas_invalidas = int(d.fecha.isna().sum())
    validas = d.dropna(subset=["fecha"])
    diario = validas.groupby("fecha")[["delta_m_analisis", "cota_embalse_m"]].median().sort_index()
    diario.columns = ["Delta_mm", "Cota_Embalse_m"]
    diario.Delta_mm *= 1000
    if diario.Delta_mm.notna().sum() < 2:
        raise ValueError(f"{archivo.name}: menos de dos fechas válidas.")
    agua = diario.Cota_Embalse_m.dropna()
    if (agua <= 0).any():
        raise ValueError(f"{archivo.name}: revisar cotas del embalse no positivas.")
    # Las cabeceras distinguen lecturas de calibración previas a la instalación.
    instalacion = pd.Timestamp(METADATOS[celda][1])
    pre = int(diario.loc[diario.index < instalacion, "Delta_mm"].notna().sum())
    diario.loc[diario.index < instalacion, "Delta_mm"] = np.nan
    audit = dict(Instrumento=celda, Archivo=archivo.name, Filas_originales=len(d),
        SHA256=hashlib.sha256(archivo.read_bytes()).hexdigest(), Fechas_invalidas=fechas_invalidas,
        Filas_agregadas_mismo_dia=int(len(validas)-len(diario)),
        Filas_NO_EVALUABLE=no_evaluables, Filas_ATIPICO_IQR_conservadas=atipicos,
        Dias_con_delta_preinstalacion_excluidos=pre,
        Inicio_delta=diario.Delta_mm.first_valid_index(), Fin_delta=diario.Delta_mm.last_valid_index(),
        Inicio_cota=agua.first_valid_index(), Fin_cota=agua.last_valid_index())
    return diario.asfreq("D"), audit


def analizar(series, referencia="comun", desde=None, hasta=None):
    filtradas = {}
    for c, d in series.items():
        q = d.loc[desde:hasta].copy()
        if q.Delta_mm.notna().sum() < 2:
            raise ValueError(f"{c}: datos insuficientes en el periodo solicitado.")
        filtradas[c] = q
    if referencia == "comun":
        compartidas = pd.concat([d.Delta_mm.rename(c) for c,d in filtradas.items()], axis=1).dropna()
        if len(compartidas)<2:
            raise ValueError("Faltan dos fechas con lectura válida en todas las celdas.")
        inicio_comun, fin_comun = compartidas.index.min(), compartidas.index.max()
    curvas, resumen, anuales = {}, [], []
    for orden, (celda, d) in enumerate(filtradas.items(), 1):
        inicio = inicio_comun if referencia == "comun" else d.Delta_mm.first_valid_index()
        fin = fin_comun if referencia == "comun" else d.Delta_mm.last_valid_index()
        q = d.loc[inicio:fin].copy()
        referencia_mm = float(q.loc[inicio, "Delta_mm"])
        q["Cambio_relativo_mm"] = q.Delta_mm-referencia_mm
        q["Mediana_movil_90d_mm"] = q.Cambio_relativo_mm.rolling(90, min_periods=45).median().where(q.Delta_mm.notna())
        observadas = q.Cambio_relativo_mm.dropna()
        resumen.append(dict(Orden_altura=orden, Instrumento=celda,
            Cota_instalacion_m=METADATOS[celda][0], Fecha_instalacion=METADATOS[celda][1],
            Abscisa=METADATOS[celda][2], Tipo_referencia=referencia,
            Fecha_referencia=inicio, Fecha_final=fin, Dias_calendario=len(q),
            Dias_observados=len(observadas), Cobertura_pct=100*len(observadas)/len(q),
            Delta_referencia_mm=referencia_mm, Delta_final_mm=float(q.loc[fin,"Delta_mm"]),
            Cambio_neto_mm=float(observadas.iloc[-1]),
            Minimo_relativo_mm=float(observadas.min()), Fecha_minimo=observadas.idxmin(),
            Maximo_relativo_mm=float(observadas.max()), Fecha_maximo=observadas.idxmax(),
            Amplitud_mm=float(observadas.max()-observadas.min()),
            Mayor_descenso_posterior_mm=float((observadas-observadas.cummin()).max()),
            Mayor_recuperacion_posterior_mm=float((observadas.cummax()-observadas).max())))
        for ano, s in observadas.groupby(observadas.index.year):
            amplitud_dias = (s.index[-1]-s.index[0]).days
            pendiente = error = r2 = np.nan
            if len(s)>=30 and amplitud_dias>=180:
                t = (s.index-s.index[0]).days.to_numpy()/365.2425
                pendiente, intercepto = np.polyfit(t, s.to_numpy(), 1)
                residuos = s.to_numpy()-(intercepto+pendiente*t)
                error = float(np.abs(residuos).mean())
                sst = float(np.sum((s.to_numpy()-s.mean())**2))
                r2 = 1-float(np.sum(residuos**2))/sst if sst>0 else np.nan
            anuales.append(dict(Instrumento=celda, Ano=int(ano), Inicio_observado=s.index[0],
                Fin_observado=s.index[-1], N=len(s), Intervalo_observado_dias=amplitud_dias,
                Mediana_relativa_mm=float(s.median()), Cambio_primera_ultima_mm=float(s.iloc[-1]-s.iloc[0]),
                Amplitud_mm=float(s.max()-s.min()), Pendiente_descriptiva_mm_ano=float(pendiente),
                MAE_ajuste_descriptivo_mm=error, R2_ajuste_descriptivo=r2))
        curvas[celda] = q
    return curvas, pd.DataFrame(resumen), pd.DataFrame(anuales)


def formato_fechas(eje):
    import matplotlib.dates as mdates
    localizador = mdates.AutoDateLocator(minticks=3, maxticks=7)
    eje.xaxis.set_major_locator(localizador)
    eje.xaxis.set_major_formatter(mdates.ConciseDateFormatter(localizador))


def dibujar(curvas, resumen, anuales, agua, por_celda=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    def historia(eje, celda, q):
        eje.plot(q.index, q.Cambio_relativo_mm, color="black", lw=.6, alpha=.65,
                 marker=".", ms=1.4, label="Medición diaria relativa")
        eje.plot(q.index, q.Mediana_movil_90d_mm, color="tab:green", lw=1.4,
                 label="Mediana móvil histórica, 90 días")
        eje.axhline(0, color="gray", lw=.6, linestyle="--")
        eje.set(title=f"{celda} | instalación: {METADATOS[celda][0]:.3f} m s. n. m.",
                ylabel="Cambio relativo de Delta (mm)")
        eje.yaxis.set_major_locator(MaxNLocator(nbins=6))
        eje.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        eje.grid(alpha=.2)
        formato_fechas(eje)

    fig, ejes = plt.subplots(4, 2, figsize=(16, 12))
    referencia = resumen.Tipo_referencia.iloc[0]
    titulo = "referencia común" if referencia == "comun" else "referencias individuales"
    fig.suptitle(f"Evolución histórica: {titulo} | orden de mayor a menor cota", fontsize=13)
    # Recorrer por filas: de izquierda a derecha, de mayor a menor cota.
    orden_ejes = list(ejes.flat)
    for eje, (celda,q) in zip(orden_ejes, curvas.items()):
        historia(eje,celda,q)
    inicio = min(q.index.min() for q in curvas.values())
    fin = max(q.index.max() for q in curvas.values())
    for eje in orden_ejes:
        eje.set_xlim(inicio, fin)
    eau = orden_ejes[-1]
    eau.plot(agua.loc[inicio:fin].index, agua.loc[inicio:fin], color="deepskyblue", lw=1)
    eau.set(title="Cota del embalse observada", ylabel="m s. n. m.")
    eau.ticklabel_format(axis="y",style="plain",useOffset=False)
    eau.grid(alpha=.2);formato_fechas(eau)
    orden_ejes[0].legend(fontsize=7)
    fig.text(.5,.015,"Ejes verticales independientes. Positivo: descenso de cota calculada; negativo: ascenso. "
             "Huecos: datos ausentes. La mediana es un resumen, no una predicción.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.96))

    fig2, ejes2 = plt.subplots(4,2,figsize=(16,11))
    fig2.suptitle("Pendientes anuales descriptivas | se conservan saltos y recuperaciones",fontsize=13)
    for eje,(celda,q) in zip(list(ejes2.flat),curvas.items()):
        a = anuales[anuales.Instrumento==celda].set_index("Ano")
        a = a.reindex(range(int(a.index.min()),int(a.index.max())+1))
        eje.plot(a.index,a.Pendiente_descriptiva_mm_ano,color="tab:purple",marker="o",ms=3)
        eje.axhline(0,color="gray",lw=.7)
        eje.set(title=celda,ylabel="Pendiente (mm/año)")
        eje.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7));eje.grid(alpha=.2)
    list(ejes2.flat)[-1].axis("off")
    fig2.text(.5,.02,"Ajustes por año con ≥30 lecturas y ≥180 días entre extremos. "
              "Positivo: descenso de cota calculada. Un salto puede dominar la pendiente. "
              "No se clasifica estabilización.",ha="center",fontsize=8)
    fig2.tight_layout(rect=(0,.04,1,.96))

    if por_celda:
        for celda,q in curvas.items():
            fig3,eje = plt.subplots(figsize=(13,6))
            historia(eje,celda,q)
            eje_agua = eje.twinx()
            eje_agua.plot(q.index,q.Cota_Embalse_m,color="deepskyblue",alpha=.7,lw=1,
                          label="Cota del embalse")
            eje_agua.set_ylabel("Cota del embalse (m s. n. m.)",color="deepskyblue")
            eje_agua.ticklabel_format(axis="y",style="plain",useOffset=False)
            h,l=eje.get_legend_handles_labels();ha,la=eje_agua.get_legend_handles_labels()
            eje.legend(h+ha,l+la,fontsize=8)
            ref=resumen.loc[resumen.Instrumento==celda,"Fecha_referencia"].iloc[0]
            fig3.text(.5,.02,f"Referencia: {pd.Timestamp(ref).date()} | Ejes verticales independientes. "
                      "Se muestran cambios de cota calculada; confirmar interpretación física.",ha="center",fontsize=9)
            fig3.tight_layout(rect=(0,.05,1,1))
    plt.show(block=True)  # No se utiliza savefig ni se escriben imágenes.


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directorio",nargs="?",type=Path,default=Path(r"D:\Datos Represa"))
    p.add_argument("--referencia",choices=("comun","individual"),default="comun")
    p.add_argument("--desde",help="Fecha inicial, por ejemplo 2015-01-01")
    p.add_argument("--hasta",help="Fecha final, por ejemplo 2023-12-31")
    p.add_argument("--por-celda",action="store_true",help="Añade siete gráficos individuales con el embalse")
    p.add_argument("--sin-graficos",action="store_true",help="Solo imprime el resumen y exporta si se solicita")
    p.add_argument("--exportar",type=Path,help="Opcional: carpeta nueva para guardar tablas; nunca imágenes")
    args = p.parse_args()
    try:
        desde = pd.Timestamp(args.desde).normalize() if args.desde else None
        hasta = pd.Timestamp(args.hasta).normalize() if args.hasta else None
        if desde is not None and hasta is not None and desde>hasta:
            p.error("La fecha inicial debe ser anterior o igual a la final.")
    except (ValueError,TypeError):
        p.error("Fechas inválidas: utiliza AAAA-MM-DD.")
    if args.exportar is not None and args.exportar.exists() and any(args.exportar.iterdir()):
        p.error("La carpeta de exportación contiene archivos. Utiliza otra carpeta.")
    series,auditorias = {},[]
    for celda in METADATOS:
        series[celda],audit=leer(args.directorio/f"{celda}_con_embalse.xlsx",celda)
        auditorias.append(audit)
    aguas=pd.concat([d.Cota_Embalse_m.rename(c) for c,d in series.items()],axis=1)
    if ((aguas.max(axis=1)-aguas.min(axis=1)).dropna()>1e-8).any():
        raise ValueError("Las cotas del embalse difieren entre archivos para la misma fecha.")
    agua=aguas.median(axis=1,skipna=True)  # Misma fecha; no rellena días ausentes.
    curvas,resumen,anuales=analizar(series,args.referencia,desde,hasta)
    columnas=["Instrumento","Cota_instalacion_m","Fecha_referencia","Fecha_final",
              "Cambio_neto_mm","Amplitud_mm","Cobertura_pct"]
    print("\nEVOLUCIÓN HISTÓRICA — sin pronósticos")
    print(resumen[columnas].to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("\nCambio positivo: descenso de COTA CALCULADA respecto a la referencia; negativo: ascenso.")
    print("La interpretación física requiere confirmar referencias y correcciones con el técnico.")
    print("Las pendientes anuales describen los datos; no prueban estabilización ni anticipan el futuro.")
    print("Los ATIPICO_IQR se conservan. No se rellenan mediciones ni se guarda ninguna imagen.")
    if args.exportar is not None:
        args.exportar.mkdir(parents=True,exist_ok=True)
        tablas={"resumen_historico":resumen,"tendencias_anuales":anuales,"auditoria":pd.DataFrame(auditorias)}
        diarias=[]
        for celda,q in curvas.items():
            d=q.copy();d.index.name="Fecha";d=d.reset_index();d["Instrumento"]=celda
            d["Fecha_referencia"]=resumen.loc[resumen.Instrumento==celda,"Fecha_referencia"].iloc[0]
            diarias.append(d)
        tablas["series_historicas"]=pd.concat(diarias,ignore_index=True)
        for nombre,tabla in tablas.items():
            tabla.to_csv(args.exportar/f"{nombre}.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
        registro=dict(Enfoque="DESCRIPTIVO_RETROSPECTIVO_SIN_PRONOSTICOS",Referencia=args.referencia,
            Desde_solicitado=args.desde,Hasta_solicitado=args.hasta,
            Formula="Cambio_relativo_mm = Delta_mm(t) - Delta_mm(fecha_referencia)",
            Interpretacion="Positivo: descenso de cota calculada; negativo: ascenso. Confirmar referencias para interpretación física.",
            Mediana="90 días anteriores y actual; mínimo 45 lecturas; se oculta en días sin observación.",
            Modelo="Regresión lineal descriptiva por año; al menos 30 lecturas y 180 días entre extremos. Sin extrapolación.",
            Limitaciones=["Un salto puede dominar la pendiente anual.","MAE y R2 de ajuste no evalúan predicción futura.",
                "No se certifica estabilización, seguridad ni causalidad del embalse.",
                "Ordenar por altura no implica alineación vertical de los sensores.",
                "Los extremos netos pueden ser sensibles a fluctuaciones de las lecturas de referencia."],
            Metadatos=METADATOS,Entradas=auditorias,
            Versiones={n:importlib.metadata.version(n) for n in ("pandas","numpy","openpyxl","matplotlib")})
        (args.exportar/"metodologia.json").write_text(json.dumps(registro,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
        print(f"Tablas guardadas por solicitud en: {args.exportar.resolve()}")
    if not args.sin_graficos:
        dibujar(curvas,resumen,anuales,agua,args.por_celda)


if __name__ == "__main__":
    main()
