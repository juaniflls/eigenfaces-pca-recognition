# Dataset provenance and distribution policy

The experiment uses **Olivetti Faces** (originally AT&T Laboratories Cambridge), obtained from scikit-learn's [`fetch_olivetti_faces`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html). There are **400 grayscale 64 × 64 photographs of 40 subjects**.

## Public repository contents

**Included:** the notebook's executable source, numerical CSV audit tables, and statistical figures that do not reproduce facial photographs.

**Not included:** the original dataset, `olivettifaces.mat`, any grayscale face-image atlas, reconstructed facial pictures, eigenface panels, or cached figures with recognizable facial images. The notebook generates these artifacts locally after data retrieval.

This conservative choice avoids presenting public redistribution rights for facial photographs that have not been verified. Dataset documentation/attribution is not equivalent to permission to redistribute source photographs. For dataset terms, consult the upstream source directly before publishing any image assets.

The project does **not** implement or claim to replicate Apple's Face ID or any commercial biometric product. The research is intended for academic analysis of PCA and supervised learning, not identity verification in live deployment.
