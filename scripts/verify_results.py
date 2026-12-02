#!/usr/bin/env python3
"""Validate the archived numerical evidence without fetching facial images."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify() -> None:
    inventory = read_csv("01_inventario_datos.csv")
    split = read_csv("02_particion_por_sujeto.csv")
    folds = read_csv("03_asignacion_pliegues.csv")
    pca = read_csv("04_resultados_PCA.csv")
    candidates = read_csv("05_plan_hiperparametros.csv")
    validation = read_csv("06_validacion_cada_pliegue.csv")
    comparisons = read_csv("07_comparacion_26_modelos.csv")
    predictions = read_csv("08_predicciones_80_fotografias.csv")
    subjects = read_csv("09_resultados_40_sujetos.csv")
    confusion = read_csv("10_matriz_confusion.csv")
    final = read_csv("11_comparacion_final_contra_sin_PCA.csv")
    errors = read_csv("12_errores_por_fotografia.csv")
    clusters = read_csv("13_kmeans_40_conglomerados.csv")
    figures = read_csv("14_inventario_figuras.csv")
    audit = json.loads((RESULTS / "auditoria_experimento.json").read_text(encoding="utf-8"))

    assert len(inventory) >= 5, "Missing dataset inventory controls"
    assert len(split) == 40 and sum(int(r['Entrenamiento']) for r in split) == 320
    assert sum(int(r['Prueba']) for r in split) == 80
    assert all(int(r['Entrenamiento']) == 8 and int(r['Prueba']) == 2 for r in split)
    assert len(folds) == 320 and Counter(int(r['Pliegue']) for r in folds) == {1: 80, 2: 80, 3: 80, 4: 80}
    assert len(pca) == 4 and {int(r['Componentes']) for r in pca} == {10, 30, 50, 100}
    assert len(candidates) == 26 and len(comparisons) == 26
    assert len(validation) == 104 and all(int(r['Ajuste']) == 240 and int(r['Validación']) == 80 for r in validation)
    grouped = Counter(r['Configuración'] for r in validation)
    assert len(grouped) == 26 and all(v == 4 for v in grouped.values())

    assert len(predictions) == 80
    indices = [int(r['Índice_fotografía']) for r in predictions]
    assert len(set(indices)) == 80
    correct = sum(int(r['Sujeto_real']) == int(r['Sujeto_predicho']) for r in predictions)
    assert correct == 78, f"Expected 78 correct predictions, found {correct}"
    assert all(r['Acierto'].lower() == str(int(r['Sujeto_real']) == int(r['Sujeto_predicho'])).lower() for r in predictions)
    assert all(r['Sujeto_predicho'] == r['Prediccion_sin_PCA'] for r in predictions)

    actual_errors = {(int(r['Sujeto_real']), int(r['Sujeto_predicho'])) for r in predictions if r['Acierto'].lower() == 'false'}
    assert actual_errors == {(4, 5), (9, 7)}
    assert len(errors) == 2 and {(int(r['Sujeto_real']), int(r['Sujeto_predicho'])) for r in errors} == actual_errors

    assert len(subjects) == 40 and sum(int(r['Aciertos']) for r in subjects) == 78
    assert all(int(r['Fotos_prueba']) == 2 for r in subjects)
    assert len(confusion) == 40
    cols = [f'Pred_{i:02}' for i in range(40)]
    matrix = [[int(row[col]) for col in cols] for row in confusion]
    assert sum(map(sum, matrix)) == 80
    assert sum(matrix[i][i] for i in range(40)) == 78
    assert sum(matrix[i][j] for i in range(40) for j in range(40) if i != j) == 2

    assert len(final) == 2 and all(int(r['Aciertos']) == 78 and int(r['Fotografías']) == 80 for r in final)
    assert all(math.isclose(float(r['Exactitud']), 0.975, abs_tol=1e-9) for r in final)
    assert len(clusters) == 40 and sum(int(r['Fotografías']) for r in clusters) == 320
    assert len(figures) == 24, "The archived run documented 24 figures; facial images are intentionally not copied into this repository"

    entry = next(r for r in pca if int(r['Componentes']) == 100)
    assert math.isclose(float(entry['Varianza explicada (%)']), 94.17, abs_tol=0.05)
    assert math.isclose(float(entry['Reducción de coordenadas (%)']), 97.5586, abs_tol=0.01)
    assert audit['dimensiones_X'] == [400, 4096]
    assert audit['aciertos_con_PCA'] == 78 and audit['aciertos_sin_PCA'] == 78
    assert audit['predicciones_iguales'] == 80
    print('PASS: dataset 400×4096 · 40 subjects · 320/80 holdout')
    print('PASS: 26 model settings × 4 folds = 104 evaluations')
    print('PASS: 80 test predictions · 78 correct · 2 errors (04→05, 09→07)')
    print('PASS: confusion matrix, subject counts, K-means and figures reconciled')
    print('PASS: PCA(100) retains ~94.17% variance · ~97.56% fewer features')
    print('PASS: audited PCA and baseline test accuracies = 97.5%')


if __name__ == '__main__':
    verify()
