from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import (
    MultipleLocator,
    MaxNLocator,
    StrMethodFormatter,
)


# Carpeta donde están los siete Excel con la cota del embalse.
CARPETA = Path(r"D:\Datos Represa")

# Ejemplo: CA-1_con_embalse.xlsx
# Si conservaste CA-1_limpio.xlsx, cambia esta plantilla.
PLANTILLA = "{celda}_con_embalse.xlsx"
# Deja ambos en None para mostrar todo el histórico.
# Puedes escribir fechas como "2015-01-01" y "2023-12-31".
FECHA_DESDE = None
FECHA_HASTA = None


def leer_datos(archivo):
    datos = pd.read_excel(archivo, engine="openpyxl")

    # Aceptar nombres con mayúsculas o minúsculas.
    datos.columns = [
        str(columna).strip().lower()
        for columna in datos.columns
    ]

    necesarias = [
        "fecha",
        "delta_m_analisis",
        "cota_embalse_m",
    ]

    faltantes = [
        columna for columna in necesarias
        if columna not in datos.columns
    ]

    if faltantes:
        raise ValueError(
            f"{archivo.name}: faltan las columnas {faltantes}"
        )

    datos = datos[necesarias].copy()

    datos["fecha"] = pd.to_datetime(
        datos["fecha"], errors="coerce"
    ).dt.normalize()

    for columna in necesarias[1:]:
        datos[columna] = pd.to_numeric(
            datos[columna], errors="coerce"
        )

        datos[columna] = datos[columna].replace(
            [float("inf"), -float("inf")],
            float("nan"),
        )

    datos = datos.dropna(subset=["fecha"])

    # Una lectura representativa por día, mediante la mediana.
    datos = (
        datos.groupby("fecha")[
            ["delta_m_analisis", "cota_embalse_m"]
        ]
        .median()
        .sort_index()
    )

    if FECHA_DESDE is not None:
        datos = datos.loc[pd.Timestamp(FECHA_DESDE):]

    if FECHA_HASTA is not None:
        datos = datos.loc[:pd.Timestamp(FECHA_HASTA)]

    if datos.empty:
        raise ValueError(
            f"{archivo.name}: no hay datos para el periodo elegido."
        )

    # Introducir fechas ausentes como NaN para interrumpir
    # las líneas en los huecos. No se rellenan mediciones.
    return datos.asfreq("D")


from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


def mostrar_grafico(celda, datos):
    fig, eje_celda = plt.subplots(figsize=(13, 6))
    eje_embalse = eje_celda.twinx()

    COLOR_AGUA = "deepskyblue"
    COLOR_CELDA = "black"

    delta_mm = datos["delta_m_analisis"] * 1000.0

    linea_celda, = eje_celda.plot(
        datos.index,
        delta_mm,
        color=COLOR_CELDA,
        linewidth=1,
        label=f"{celda}: Delta",
    )

    linea_embalse, = eje_embalse.plot(
        datos.index,
        datos["cota_embalse_m"],
        color=COLOR_AGUA,
        linewidth=1.2,
        alpha=0.9,
        label="Cota del embalse",
    )

    eje_celda.set_title(
        f"{celda}: comportamiento histórico y nivel del embalse"
    )
    eje_celda.set_xlabel("Fecha")

    eje_celda.set_ylabel(
        "Delta de la celda (mm)",
        color=COLOR_CELDA,
    )

    # --- ESCALA AUTOMÁTICA PARA DELTA ---
    # Pasos "redondos" en mm: 1, 2, 2.5, 5, 10, 20, 25, 50...
    eje_celda.yaxis.set_major_locator(
        MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10])
    )
    # "{x:g}" evita decimales sobrantes y ceros a la derecha.
    eje_celda.yaxis.set_major_formatter(
        StrMethodFormatter("{x:g}")
    )

    # Mostrar todos los valores, con un margen visual.
    valores = delta_mm.dropna()

    if not valores.empty:
        minimo = float(valores.min())
        maximo = float(valores.max())

        amplitud = maximo - minimo
        margen = (
            0.08 * amplitud
            if amplitud > 0
            else max(abs(minimo) * 0.05, 1.0)
        )

        eje_celda.set_ylim(
            minimo - margen,
            maximo + margen,
        )

    # --- Resto igual ---
    eje_embalse.set_ylabel(
        "Cota del embalse (m s. n. m.)",
        color=COLOR_AGUA,
    )
    eje_celda.tick_params(axis="y", labelcolor=COLOR_CELDA)
    eje_embalse.tick_params(axis="y", labelcolor=COLOR_AGUA)

    eje_embalse.ticklabel_format(
        axis="y", style="plain", useOffset=False
    )

    localizador = mdates.AutoDateLocator(minticks=5, maxticks=10)
    eje_celda.xaxis.set_major_locator(localizador)
    eje_celda.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(localizador)
    )

    eje_celda.grid(True, alpha=0.25)

    eje_celda.legend(
        handles=[linea_celda, linea_embalse], loc="best"
    )

    fig.text(
        0.5, 0.02,
        "Los ejes verticales tienen escalas independientes. "
        "Los huecos representan datos ausentes.",
        ha="center", fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))


def main():
    # Comprobar primero que existan los siete archivos.
    archivos = {
        f"CA-{numero}": CARPETA / PLANTILLA.format(
            celda=f"CA-{numero}"
        )
        for numero in range(1, 8)
    }

    for archivo in archivos.values():
        if not archivo.is_file():
            raise FileNotFoundError(
                f"No se encuentra el archivo: {archivo}"
            )

    for celda, archivo in archivos.items():
        datos = leer_datos(archivo)
        mostrar_grafico(celda, datos)

        print(
            f"{celda}: "
            f"{datos['delta_m_analisis'].notna().sum()} días con Delta; "
            f"{datos['cota_embalse_m'].notna().sum()} días con cota."
        )

    print(
        "\nSe mostrarán siete gráficas. "
        "Puedes ampliar y desplazar cada una con su barra de herramientas."
    )

    # Mostrar todas las ventanas y esperar hasta que las cierres.
    plt.show(block=True)


if __name__ == "__main__":
    main()