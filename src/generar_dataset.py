"""Genera un dataset sintético y reproducible para el proyecto SIR."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUTA_SALIDA = ROOT / "data" / "raw" / "estaciones_transmilenio.csv"


def generar_dataset(cantidad_por_grupo: int = 20, random_state: int = 42) -> pd.DataFrame:
    """Crea tres perfiles sintéticos de estaciones; no son datos oficiales."""
    if cantidad_por_grupo < 2:
        raise ValueError("cantidad_por_grupo debe ser al menos 2")

    rng = np.random.default_rng(random_state)
    perfiles = [
        # demanda baja, conexiones pocas, menor congestión
        {"pasajeros_dia": (1800, 900), "pasajeros_hora_pico": (180, 90),
         "conexiones": (1.5, 0.7), "tiempo_espera": (3.0, 0.8),
         "nivel_congestion": (18, 7)},
        # demanda media
        {"pasajeros_dia": (16000, 3500), "pasajeros_hora_pico": (1700, 350),
         "conexiones": (3.5, 0.8), "tiempo_espera": (6.0, 1.0),
         "nivel_congestion": (52, 9)},
        # demanda alta
        {"pasajeros_dia": (39000, 6000), "pasajeros_hora_pico": (4300, 650),
         "conexiones": (6.0, 1.0), "tiempo_espera": (10.0, 1.3),
         "nivel_congestion": (84, 7)},
    ]

    registros = []
    consecutivo = 1
    for perfil in perfiles:
        for _ in range(cantidad_por_grupo):
            registros.append({
                "estacion": f"Estacion_{consecutivo:03d}",
                "pasajeros_dia": max(100, int(rng.normal(*perfil["pasajeros_dia"]))),
                "pasajeros_hora_pico": max(10, int(rng.normal(*perfil["pasajeros_hora_pico"]))),
                "conexiones": max(1, int(round(rng.normal(*perfil["conexiones"])))),
                "tiempo_espera": round(float(np.clip(rng.normal(*perfil["tiempo_espera"]), 1, 20)), 2),
                "nivel_congestion": round(float(np.clip(rng.normal(*perfil["nivel_congestion"]), 0, 100)), 2),
                "origen_dato": "SIMULADO",
            })
            consecutivo += 1

    return pd.DataFrame(registros)


def guardar_dataset(ruta: Path = RUTA_SALIDA) -> pd.DataFrame:
    df = generar_dataset()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, encoding="utf-8")
    print(f"Dataset generado: {ruta}")
    print(f"Registros: {len(df)}")
    print("ADVERTENCIA: todos los registros son sintéticos.")
    return df


if __name__ == "__main__":
    guardar_dataset()
