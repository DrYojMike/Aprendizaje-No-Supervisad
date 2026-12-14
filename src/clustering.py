"""Entrenamiento, evaluación y visualización del modelo K-Means."""

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.preprocesamiento import VARIABLES, cargar_datos

ROOT = Path(__file__).resolve().parents[1]
RUTA_DATASET = ROOT / "data" / "raw" / "estaciones_transmilenio.csv"
RUTA_RESULTADOS = ROOT / "results"


def entrenar_modelo(df: pd.DataFrame, n_clusters: int = 3, random_state: int = 42):
    """Entrena K-Means y devuelve datos etiquetados, modelo, scaler y Silhouette."""
    if n_clusters < 2:
        raise ValueError("n_clusters debe ser al menos 2.")
    if n_clusters >= len(df):
        raise ValueError("n_clusters debe ser menor que la cantidad de registros.")

    X = df[VARIABLES].copy()
    scaler = StandardScaler()
    X_escalado = scaler.fit_transform(X)

    modelo = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )
    etiquetas = modelo.fit_predict(X_escalado)

    if len(set(etiquetas)) < 2:
        raise ValueError("K-Means generó menos de dos grupos; no se puede evaluar Silhouette.")

    puntuacion = float(silhouette_score(X_escalado, etiquetas))
    resultado = df.copy()
    resultado["cluster"] = etiquetas

    return resultado, modelo, scaler, puntuacion, X_escalado


def guardar_resultados(resultado, puntuacion, X_escalado, ruta_salida=RUTA_RESULTADOS):
    ruta_salida = Path(ruta_salida)
    ruta_salida.mkdir(parents=True, exist_ok=True)

    ruta_csv = ruta_salida / "estaciones_agrupadas.csv"
    resultado.to_csv(ruta_csv, index=False, encoding="utf-8")

    pca = PCA(n_components=2)
    componentes = pca.fit_transform(X_escalado)

    plt.figure(figsize=(10, 6))
    plt.scatter(
        componentes[:, 0],
        componentes[:, 1],
        c=resultado["cluster"],
        cmap="viridis",
        s=65,
        alpha=0.85,
    )
    plt.title("Agrupamiento de estaciones – SIR (K-Means)")
    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.colorbar(label="Cluster")
    plt.tight_layout()
    plt.savefig(ruta_salida / "grafico_clusters.png", dpi=150)
    plt.close()

    metricas = {
        "cantidad_registros": int(len(resultado)),
        "cantidad_clusters": int(resultado["cluster"].nunique()),
        "silhouette_score": round(puntuacion, 4),
        "origen_datos": sorted(resultado["origen_dato"].unique().tolist())
        if "origen_dato" in resultado.columns else ["NO_DOCUMENTADO"],
    }
    with open(ruta_salida / "metricas.json", "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, ensure_ascii=False, indent=4)

    resumen = resultado.groupby("cluster")[VARIABLES].mean().round(2)
    resumen.to_csv(ruta_salida / "resumen_clusters.csv", encoding="utf-8")

    return metricas, resumen


def ejecutar(ruta_dataset=RUTA_DATASET):
    df = cargar_datos(ruta_dataset)
    resultado, modelo, scaler, puntuacion, X_escalado = entrenar_modelo(df)
    metricas, resumen = guardar_resultados(resultado, puntuacion, X_escalado)

    print("\n=== RESULTADOS DEL MODELO SIR ===")
    print(f"Registros analizados: {metricas['cantidad_registros']}")
    print(f"Clusters encontrados: {metricas['cantidad_clusters']}")
    print(f"Silhouette Score: {metricas['silhouette_score']}")
    print("\nPromedios por cluster:")
    print(resumen)
    print("\nArchivos guardados en la carpeta results/")
    return resultado


if __name__ == "__main__":
    ejecutar()
