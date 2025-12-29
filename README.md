## Curse of Dimensionality: JL vs PCA for CIFAR-10 (Cats vs Dogs)

### Project Overview
This project implements **Johnson-Lindenstrauss (JL) Random Projection** and **Principal Component Analysis (PCA)** from scratch using only **NumPy**, followed by binary image classification on a subset of CIFAR-10 (cats vs. dogs) using **Binary Logistic Regression**. The goal is to compare both dimensionality reduction methods in terms of **test accuracy**, **variance preservation**, and **distance preservation** across different target dimensions \( k \in \{50, 100, 200, 500, 1000, 2000\} \).

### Key Results
- **PCA consistently outperforms JL** in classification accuracy:
  - **PCA**: up to **63.0%** test accuracy (at \( k = 500 \))
  - **JL**: ~52% test accuracy (near random chance for binary classification)
- **Variance analysis (PCA)**:
  - 90% variance preserved with \( k = 87 \)
  - 95% with \( k = 184 \)
  - 99% with \( k = 561 \)
- **Distance preservation**:
  - PCA maintains pairwise distances with significantly lower distortion than JL
  - Distortion decreases as \( k \) increases for both methods
- **No overfitting** observed: train and test accuracies remain close across all \( k \)

### Conclusion
PCA is superior to JL for this supervised learning task because it retains directions of **maximum data variance**, which often align with class-discriminative features. JL, while theoretically distance-preserving, does not leverage label information and performs near random guessing. For CIFAR-10 (Cats vs Dogs), **PCA with \( k \geq 500 \)** provides the best trade-off between dimensionality reduction and classification performance.

All components (JL, PCA, Logistic Regression) are implemented **from scratch** with no external ML libraries (e.g., scikit-learn, TensorFlow). Dataset loading uses only standard Python libraries.

