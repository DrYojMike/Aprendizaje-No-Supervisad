# SIR – Aprendizaje No Supervisado

Proyecto académico que aplica K-Means para agrupar estaciones de transporte masivo según variables operativas.

> **Aviso sobre los datos:** el dataset inicial es sintético y reproducible. Sus valores son simulados con fines académicos; no representan mediciones oficiales de TransMilenio. Antes de presentar resultados como reales, sustituya o complemente estos datos con fuentes oficiales y documente su procedencia.

## Requisitos
- Python 3.10 o superior
- pip

## Instalación (Linux)
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Ejecutar el proyecto
Desde la raíz del repositorio:
```bash
python -m src.generar_dataset
python -m src.clustering
```

El primer comando genera `data/raw/estaciones_transmilenio.csv`.
El segundo entrena K-Means y guarda:
- `results/estaciones_agrupadas.csv`
- `results/grafico_clusters.png`
- `results/metricas.json`

## Ejecutar las pruebas
```bash
python -m pytest -v
```

Pytest descubre archivos cuyo nombre comienza con `test_` o termina con `_test.py`, y funciones cuyo nombre comienza con `test_`. Las pruebas están en `tests/test_clustering.py`.

## Estructura
```text
SIR-Aprendizaje-No-Supervisado/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── results/
├── src/
│   ├── __init__.py
│   ├── generar_dataset.py
│   ├── preprocesamiento.py
│   └── clustering.py
├── tests/
│   ├── __init__.py
│   └── test_clustering.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Variables
| Variable | Descripción | Unidad / tipo |
|---|---|---|
| estacion | Identificador de estación simulada | Texto |
| pasajeros_dia | Demanda diaria simulada | Pasajeros |
| pasajeros_hora_pico | Demanda estimada en hora pico | Pasajeros |
| conexiones | Número simulado de conexiones | Entero |
| tiempo_espera | Espera promedio estimada | Minutos |
| nivel_congestion | Índice simulado de congestión | Escala 0–100 |
| origen_dato | Procedencia del registro | Texto |

## Metodología
1. Se carga y valida el CSV.
2. Se seleccionan cinco variables numéricas.
3. Se estandarizan con `StandardScaler`.
4. Se ajusta `KMeans` con tres clusters.
5. Se calcula el coeficiente Silhouette.
6. Se proyectan los datos a dos dimensiones con PCA para visualización.
7. Se exportan los resultados.

El identificador numérico de cluster no significa por sí mismo “bajo”, “medio” o “alto”. Esa interpretación se realiza posteriormente examinando los promedios de cada grupo.

## Limitaciones
- Los datos iniciales son simulados.
- El número de grupos (K=3) es una decisión inicial para el ejercicio, no una verdad universal.
- El tiempo de espera y la congestión no son mediciones oficiales.
- PCA se usa para visualizar; el modelo se entrena con las cinco variables estandarizadas.

## Reproducibilidad
El generador usa una semilla fija (`random_state=42`), por lo que genera los mismos datos en ejecuciones sucesivas.
