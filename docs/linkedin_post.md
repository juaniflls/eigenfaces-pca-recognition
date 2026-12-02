# LinkedIn project announcement — optional draft

I recently completed an applied data science research project exploring the mathematical foundations of facial recognition through **Eigenfaces, Principal Component Analysis (PCA), and supervised learning**.

Using 400 grayscale images representing 40 identities, I built a reproducible Python/Jupyter workflow that covers data validation, matrix operations, dimensionality reduction, cross-validation, hyperparameter selection, classification, and error analysis.

The key finding was not an artificial improvement in accuracy: a **100-component PCA representation retained the same 97.5% holdout accuracy (78/80 images)** as a linear SVM trained on the original 4,096 pixel values. That represents a **97.56% reduction in input coordinates**, although not a measured computational speedup.

I documented 26 model configurations, 104 cross-validation evaluations and the full 40-class confusion matrix. The repository includes the executable notebook, numerical audit tables and reproducible visualizations.

This began as an applied linear algebra project at Universidad Fidélitas and became an opportunity to connect rigorous mathematics with an end-to-end machine learning workflow. It is an educational case study, not a production biometric system.

Repository: https://github.com/juaniflls/eigenfaces-pca-recognition

#DataScience #MachineLearning #Python #PCA #LinearAlgebra #Jupyter #ComputerVision
