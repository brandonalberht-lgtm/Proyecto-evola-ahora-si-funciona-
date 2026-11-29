# Proyecto de predicción de Ébola

## Alcance actual
Estudio retrospectivo descriptivo de los casos confirmados acumulados de Guinea, Liberia y Sierra Leona entre el 29 de agosto de 2014 y el 23 de marzo de 2016. Se integraron 776 registros epidemiológicos con datos anuales de población, superficie y densidad del Banco Mundial.

## Reproducción
```bash
pip install -r requirements.txt
python src/01_download.py
python src/02_preprocessing.py
python src/03_exploratory_analysis.py
python src/04_mlp_historical_fit.py
python src/05_comparative_heatmaps.py
python src/06_summary_figures.py
```

## Metodología
Se comparan dos MLP con capas ocultas de 32 y 16 neuronas, activación ReLU, Adam y semilla 42. Las entradas incluyen tiempo transcurrido y país codificado mediante one-hot; el segundo modelo añade densidad poblacional. Se estandarizan las entradas numéricas y la variable objetivo. Ambos modelos se ajustan y evalúan sobre los mismos 776 registros, exclusivamente con fines descriptivos.

## Resultados globales
```csv
model,evaluation,MAE,MSE,RMSE,R2,iterations
MLP_without_density,in_sample_descriptive_fit,15.027995640295439,3039.9096130486146,55.135375332436205,0.999550854097828,1368
MLP_with_density,in_sample_descriptive_fit,11.46974063269756,1292.3982805254325,35.949941314631275,0.9998090484700004,2000
```

La inclusión de densidad redujo el error de ajuste en los tres países. Liberia presentó la mayor reducción del MAE. Véase [métricas por país](results/mlp_country_fit_metrics.csv).

## Figuras
- [Casos confirmados acumulados](results/figures/01_cumulative_cases.png)
- [Casos por 100 000 habitantes](results/figures/02_cases_per_100k.png)
- [Mapa de calor histórico](results/figures/03_historical_heatmap.png)
- [Densidad poblacional](results/figures/04_population_density.png)
- [Pérdida neuronal](results/figures/05_mlp_loss.png)
- [Ajuste histórico](results/figures/06_mlp_historical_fit.png)
- [Residuos](results/figures/07_mlp_residuals.png)
- [Mapas comparativos](results/figures/08_mlp_comparative_heatmaps.png)

## Limitaciones
No existe validación independiente ni evidencia de capacidad de pronóstico. Los casos son acumulados y los intervalos de reporte son irregulares. El MLP con densidad alcanzó el máximo de 2000 iteraciones sin satisfacer el criterio de convergencia. La densidad nacional no representa condiciones distritales; la mejora de ajuste no demuestra causalidad. El mapa de calor usa el último reporte disponible de cada mes. No se trata de una herramienta clínica ni de alerta operativa.

## Fuentes
- Banco Mundial: https://data.worldbank.org/indicator/EN.POP.DNST
- Humanitarian Data Exchange: https://data.humdata.org/
- Archivo epidemiológico original: data/raw/ebola_cases.csv. La ficha de procedencia exacta y licencia del CSV requieren verificación.
