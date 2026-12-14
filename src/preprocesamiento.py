"""Carga y validación de los datos para el modelo."""

from pathlib import Path
import pandas as pd

VARIABLES = [
    "pasajeros_dia",
    "pasajeros_hora_pico",
    "conexiones",
    "tiempo_espera",
    "nivel_congestion",
]


def cargar_datos(ruta: str | Path) -> pd.DataFrame:
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe el dataset: {ruta}. Ejecuta primero: python -m src.generar_dataset"
        )

    df = pd.read_csv(ruta)
    columnas_requeridas = {"estacion", *VARIABLES}
    faltantes = columnas_requeridas.difference(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {sorted(faltantes)}")

    if df.empty:
        raise ValueError("El dataset está vacío.")

    if df["estacion"].isna().any():
        raise ValueError("Hay estaciones sin identificador.")

    if df[VARIABLES].isna().any().any():
        raise ValueError("Hay valores nulos en las variables numéricas.")

    if not all(pd.api.types.is_numeric_dtype(df[col]) for col in VARIABLES):
        raise TypeError("Todas las variables del modelo deben ser numéricas.")

    if len(df) < 3:
        raise ValueError("Se necesitan al menos 3 registros para entrenar con 3 clusters.")

    return df
