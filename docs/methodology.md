# Methodology and reproducibility

## Research objective
Assess whether an orthogonal projection of grayscale facial images using PCA preserves performance for identifying **known** subjects from a reserved set of photographs.

## Units and preprocessing
- Unit of analysis: **one face photograph** (not a distinct human being).
- Matrix: **400 observations × 4,096 pixel intensities**, from 64 × 64 grayscale inputs.
- Label: one of **40 encoded subjects** (10 photographs each).
- Input intensities are normalized between 0 and 1; array values are converted to `float64` for numerical operations.
- A stratified 80/20 split with `random_state=42` preserves **8 training + 2 test photographs per subject**.

## Leakage-resistant selection

1. Keep 80 photographs in the final holdout.
2. Partition the 320 training photographs into four stratified folds.
3. Within *each fold*, train PCA on the 240 fold-training photographs **only**, then project its 80 validation photographs.
4. Evaluate **12 PCA × SVM**, **12 PCA × KNN**, and **2 non-PCA baselines**; archive all 104 fold evaluations.
5. Select a PCA model and a no-PCA comparator from validation evidence, without consulting holdout scores.
6. Refit both on all 320 training photographs and report predictions for the untouched 80-image holdout.

The experimental comparison and the exact set of candidates are recorded in `results/05_plan_hiperparametros.csv`, `results/06_validacion_cada_pliegue.csv`, and `results/07_comparacion_26_modelos.csv`.

## Linear algebra

Let $X \in \mathbb{R}^{n \times p}$ be the numerical image matrix, with $p=4096$. PCA uses training-only centering and orthonormal component vectors $V_k$:

$$X_c=X-\mathbf{1}\mu^\top,\quad Z=X_cV_k,\quad \widehat{X}=ZV_k^\top+\mathbf{1}\mu^\top.$$

The centered covariance is $S=X_c^\top X_c/(n-1)$; principal directions satisfy $Sv_i=\lambda_i v_i$ in the covariance formulation. The notebook uses an efficient decomposition routine rather than explicitly allocating the 4096 × 4096 covariance matrix for all PCA runs.

A reconstruction MSE is computed for held-out photographs; explained variance is derived from PCA fit to training data. Neither quantity should be described as classifier accuracy.

## Models and hyperparameters

| Model | Principal components | Classifier parameter |
|--|--|--|
| PCA + linear SVM | 10, 30, 50, 100 | $C \in \{0.1,1,10\}$ |
| PCA + KNN | 10, 30, 50, 100 | $k \in \{1,3,5\}$ |
| Linear SVM (pixel baseline) | No PCA | $C=1$ |
| KNN (pixel baseline) | No PCA | $k=3$ |

Metrics: per-fold accuracy and macro-F1, holdout accuracy and macro-F1, confusion matrix, per-subject correct counts. Unsupervised K-means ($k=40$) is evaluated separately using ARI on training data.

## Reproducibility and limitations

- Random seed: **42**, fold count: **4**.
- The recorded environment was macOS, Python 3.9.6, NumPy 2.0.2, pandas 2.3.3 and scikit-learn 1.6.1; use a current compatible Python 3.10+ environment for new runs.
- PCA uses randomized SVD; results may vary slightly across library releases or numerical environments.
- The archived results reflect **one** split, not an interval-estimated population performance.
- The protocol tests different images of **people already represented during training**. It does not establish unseen-identity recognition, demographic fairness, or production authentication quality.
