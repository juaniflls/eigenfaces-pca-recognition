# Eigenfaces & PCA | Reproducible Facial Recognition Study

**An applied data-science investigation of dimensionality reduction, supervised classification, and model evaluation.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Reproducible%20notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Study](https://img.shields.io/badge/Study-Academic%20case%20study-34495E)](#scope-and-limitations)

**Juan Ignacio Garbanzo Fallas** · Costa Rica · Linear Algebra (MA-104) × Data Science

> **Research question:** How much can facial-image feature space be reduced using principal component analysis (*eigenfaces*) while preserving identification performance on a controlled dataset?

![PCA explained variance and reconstruction error](figures/02_pca_varianza_reconstruccion.png)

## Key findings

| Metric | Observed result |
|:--|--:|
| Data | **400 images · 40 known identities** |
| Image representation | **64 × 64 = 4,096 features** |
| Stratified holdout | **320 training · 80 test images** |
| Model search | **26 candidate configurations · 4 stratified folds · 104 fold evaluations** |
| Best evaluated **PCA + linear SVM** | **100 components · C = 0.1** |
| PCA variance retained (100 components) | **94.17%** (training data) |
| Feature-space reduction | **97.56%** (4,096 → 100 coordinates) |
| PCA + SVM test accuracy | **97.5%** (78 / 80) |
| Linear SVM without PCA test accuracy | **97.5%** (78 / 80) |
| Unsupervised K-means (40 clusters) | **Adjusted Rand Index ≈ 0.450** |

**Interpretation:** In this particular train/test split, the PCA-based model preserved the **same observed classification accuracy** as the uncompressed SVM baseline, with far fewer input features. **PCA did not demonstrate an accuracy improvement**, and reduced feature count is *not* a measured runtime or memory-speedup claim.

![Accuracy comparison of PCA and pixel-space baselines](figures/04_evaluacion_comparada.png)

## Research workflow

| Step | Operation | Evidence |
|:--|:--|:--|
| 01 · Ingest | Retrieve the Olivetti Faces dataset with `fetch_olivetti_faces` | 400 × 4,096 feature matrix |
| 02 · Audit | Validate intensities, missingness, class balance, and data shape | [Data inventory](results/01_inventario_datos.csv) |
| 03 · Represent | Flatten 64 × 64 grayscale images into vectors; examine matrix properties | Notebook sections 3–4 |
| 04 · Split | Stratified 80/20 holdout (8 train, 2 test images per person) | [Split counts](results/02_particion_por_sujeto.csv) |
| 05 · Transform | Fit PCA **only within training folds**; reconstruct held-out images | [PCA results](results/04_resultados_PCA.csv) |
| 06 · Compare | Tune PCA + SVM and PCA + KNN; compare with non-PCA baselines | [26 configurations](results/07_comparacion_26_modelos.csv) |
| 07 · Evaluate | Fit selected configurations on training data, then predict untouched test images | [80 predictions](results/08_predicciones_80_fotografias.csv) |
| 08 · Diagnose | Confusion matrix, per-subject errors, K-means as unsupervised contrast | [Error audit](results/12_errores_por_fotografia.csv) |

### Mathematical foundation

For a dataset of \(n\) images and \(p\) pixel intensities, we construct an observation matrix \(X \in \mathbb{R}^{n \times p}\). PCA centers the training data and projects it onto an orthonormal basis of \(k\) components:

$$
X_c = X - \mathbf{1}\mu^\top,\qquad Z = X_cV_k,\qquad \hat{X} = ZV_k^\top + \mathbf{1}\mu^\top.
$$

The columns of \(V_k\) are principal directions; reshaping them back into image coordinates yields the **eigenfaces**. The notebook connects these operations to covariance matrices, eigenvalues/eigenvectors, orthogonality, Euclidean distances, determinants, and reconstruction error. PCA is unsupervised; SVM/KNN use identity labels for supervised classification.

## Model selection: what was compared?

The 26 configurations comprise **12 PCA + linear SVM variants**, **12 PCA + KNN variants**, and **2 models without PCA**. PCA components: `10, 30, 50, 100`; SVM `C`: `0.1, 1, 10`; KNN neighbors: `1, 3, 5`.

The four stratified folds are drawn **inside the 320-image training set**. In each fold, 240 images fit PCA and the classifier, while 80 images validate the configuration. The independent 80-image holdout is not used for hyperparameter selection.

| SVM validation | KNN validation |
|:--:|:--:|
| ![SVM fold performance](figures/03a_validacion_SVM.png) | ![KNN fold performance](figures/03b_validacion_KNN.png) |

Selection uses cross-validation, **not** the held-out test set. The best observed validation mean (**95.31%**) is tied across several SVM configurations; one 100-component SVM was retained for the eigenfaces research question and the original-pixel SVM as its baseline. The holdout scores are therefore reported as **descriptive evidence for one split**, not a generalizable biometric benchmark.

## Evaluation and error analysis

![Correct identifications by subject](figures/05_resultados_por_sujeto.png)

The evaluation has **two test images for each of 40 people**. Subjects 04 and 09 each have one mistake; the other 38 subjects each have two correct predictions. The full **40 × 40 confusion matrix** is stored as [CSV](results/10_matriz_confusion.csv) and plotted below.

![40-class confusion matrix](figures/06_matriz_confusion_40x40.png)

The two incorrect identifications in the archived experiment were `04 → 05` and `09 → 07`. Identical test predictions were observed for the two reported SVM pipelines. The original test split, per-fold scores and all 80 predictions can be inspected in [`results/`](results/).

## Run locally

**Requirements:** macOS, Linux or Windows with Python 3.10+ and an internet connection for the initial dataset download. After caching, scikit-learn can reuse the dataset. **The repository does not contain the source face photographs.**

```bash
# Clone this repository once it has been published
git clone https://github.com/juaniflls/eigenfaces-pca-recognition.git
cd eigenfaces-pca-recognition

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Verify the numerical evidence included in the repository
python scripts/verify_results.py

# Open the complete research notebook
jupyter lab
```

Open **`eigenfaces_pca_study.ipynb`**, then select **Run → Restart Kernel and Run All Cells**. The notebook automatically writes `Resultados_Eigenfaces_MA104/` (figures, CSVs, audit JSON), plus a standard HTML and Markdown export. Those generated files are excluded from Git to prevent committing source face photographs inadvertently.

The experiment may take several minutes depending on the computer. The dataset download depends on external availability. A local `olivettifaces.mat` copy is also supported by the notebook but **must not be committed**.

## Project layout

```text
eigenfaces-pca-recognition/
├── README.md                     # Research summary and methodology
├── eigenfaces_pca_study.ipynb    # Complete reproducible experiment (clean outputs)
├── requirements.txt             # Python dependencies
├── publish_to_github.sh         # One-command repo creation and push via GitHub CLI
├── scripts/
│   └── verify_results.py        # Audit archived numerical results
├── figures/                    # Selected numerical charts (no face photos)
├── results/                    # 14 CSV audit tables + experiment JSON
└── docs/
    ├── methodology.md           # Experimental protocol and equations
    ├── results.md               # Evidence interpretation
    ├── data_provenance.md       # Dataset rights / source notes
    └── linkedin_post.md         # Optional portfolio announcement
```

## Scope and limitations

- **Academic research, not a production-grade biometric authentication system**. The images are controlled, grayscale, small, and historically sourced; people appear in both training and test partitions, albeit in different photographs.
- **No face photographs are redistributed** in this public repository. The notebook fetches Olivetti Faces via scikit-learn; generated image-based figures remain local.
- Four folds and one 80-image holdout describe this experiment; they do not establish generalization to unseen identities, demographics, illumination, devices, or operational environments.
- PCA explained variance measures **reconstruction information**, not classifier accuracy. The 97.56% dimensionality reduction does not measure compute speedup.
- `K-means` is an exploratory unsupervised comparison, not a replacement for the supervised 40-person classifier.

## Sources and academic context

- Sirovich, L., & Kirby, M. (1987). *Low-dimensional procedure for the characterization of human faces*. *JOSA A, 4*(3), 519–524. https://doi.org/10.1364/JOSAA.4.000519
- Turk, M., & Pentland, A. (1991). *Eigenfaces for recognition*. *Journal of Cognitive Neuroscience, 3*(1), 71–86. https://doi.org/10.1162/jocn.1991.3.1.71
- Jolliffe, I. T., & Cadima, J. (2016). *Principal component analysis: A review and recent developments*. *Phil. Trans. R. Soc. A, 374*, 20150202. https://doi.org/10.1098/rsta.2015.0202
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python*. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
- [scikit-learn: Olivetti Faces dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html)

---

**Author:** Juan Ignacio Garbanzo Fallas · An independent applied linear algebra / data-science research project at Universidad Fidélitas (MA-104), 2026. The source data and its attribution remain with the original dataset creators. No affiliation with Apple Face ID is claimed.
