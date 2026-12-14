"""Pruebas automatizadas del preprocesamiento y K-Means."""

import pandas as pd
import pytest

from src.generar_dataset import generar_dataset
from src.preprocesamiento import VARIABLES, cargar_datos
from src.clustering import entrenar_modelo


def test_generador_crea_dataset_con_columnas():
    df = generar_dataset(cantidad_por_grupo=5)
    assert len(df) == 15
    assert "estacion" in df.columns
    assert all(col in df.columns for col in VARIABLES)


def test_generador_es_reproducible():
    df1 = generar_dataset(cantidad_por_grupo=4, random_state=42)
    df2 = generar_dataset(cantidad_por_grupo=4, random_state=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_cargar_datos_rechaza_archivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_datos(tmp_path / "no_existe.csv")


def test_cargar_datos_rechaza_columnas_faltantes(tmp_path):
    ruta = tmp_path / "incompleto.csv"
    pd.DataFrame({"estacion": ["A"], "pasajeros_dia": [100]}).to_csv(ruta, index=False)
    with pytest.raises(ValueError, match="Faltan columnas"):
        cargar_datos(ruta)


def test_modelo_genera_tres_clusters():
    df = generar_dataset(cantidad_por_grupo=10)
    resultado, modelo, scaler, score, X_escalado = entrenar_modelo(df, n_clusters=3)

    assert len(resultado) == len(df)
    assert resultado["cluster"].nunique() == 3
    assert -1 <= score <= 1
    assert X_escalado.shape == (30, len(VARIABLES))


def test_modelo_rechaza_un_cluster():
    df = generar_dataset(cantidad_por_grupo=5)
    with pytest.raises(ValueError, match="al menos 2"):
        entrenar_modelo(df, n_clusters=1)
