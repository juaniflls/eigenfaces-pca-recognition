# Results: archived experimental run

All numbers are derived from the committed CSV files and can be checked using `python scripts/verify_results.py`.

| Measure | Observation |
|---|---|
| Holdout size | 80 facial images, 2 for each of 40 known subjects |
| Test accuracy, PCA(100) + SVM(C=0.1) | 78/80 = **97.5%** |
| Test accuracy, original pixels + SVM(C=1) | 78/80 = **97.5%** |
| Number of differing predictions | **0** (same 80 predictions) |
| Macro-F1 | **0.9733** for both models |
| Retained variance with PCA(100) | **94.17%**, measured on training set |
| Reduction in per-photo coordinates | **97.56%**, from 4096 to 100 |
| K-means ARI, k=40 | **≈0.450**, on training data |

Two errors appear in the archived 80 predictions: real subject **04** classified as **05** and real subject **09** classified as **07**. Because the test set contains only two photographs per subject, per-subject accuracy is sensitive to any single misclassification.

## Interpretation

The results support preservation of observed predictive performance with fewer coordinates, not a claim that PCA increased accuracy or reduced execution time. Covariance/variance retention and the SVM classification objective measure different aspects of the problem.

## Reproducibility trail

- `01_inventario_datos.csv` — dataset shape and quality controls.
- `02_particion_por_sujeto.csv` — class balance in training/holdout.
- `03_asignacion_pliegues.csv` — fold assignment within training.
- `04_resultados_PCA.csv` — explained variance, dimensionality reduction, test reconstruction error.
- `05_plan_hiperparametros.csv` — models/parameters tested.
- `06_validacion_cada_pliegue.csv` — 104 validation runs.
- `07_comparacion_26_modelos.csv` — selected model comparisons.
- `08_predicciones_80_fotografias.csv` — all test decisions.
- `09_resultados_40_sujetos.csv` — performance across identities.
- `10_matriz_confusion.csv` — full 40 × 40 count matrix.
- `11_comparacion_final_contra_sin_PCA.csv` — holdout comparison.
- `12_errores_por_fotografia.csv` — two misclassification records.
- `13_kmeans_40_conglomerados.csv` — unsupervised descriptive diagnostics.
- `14_inventario_figuras.csv` — complete original figure list, including locally generated facial-image figures omitted from this public repository.
- `auditoria_experimento.json` — analysis configuration, provenance and SHA/checkpoint-ready metadata.
