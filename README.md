***

# Cervical Cancer Risk Prediction using TabPFN and Neural Networks

## Overview

This repository presents an advanced, robust pipeline for early cervical cancer risk prediction:

- Combines **TabPFN** (Transformer for Tabular Data) and a regularized **Neural Network** classifier.
- Utilizes **Boruta** for automated feature selection.
- Implements data balancing strategies (**SMOTE**, **SMOTETomek**) to address class imbalance for reliable medical diagnosis.
- Achieves high accuracy and balanced detection for both classes, validated against the Kaggle cervical cancer risk factors dataset.

***

### Key Features

- **Transformer-based TabPFN Model**: Attention-driven tabular modeling for precise classification.
- **Optimized Neural Network**: Dense layers, L2 regularization, dropout.
- **Automated Feature Selection**: Boruta finds key predictors: Age, Hinselmann, Schiller, Citology.
- **Data Balancing (SMOTETomek/SMOTE)**: Mitigates bias, boosting sensitivity for minority classes.
- **End-to-End Pipeline**: Preprocessing, selection, training, model comparison.
- **State-of-the-Art Results**: Up to 98.4% accuracy and high F1 scores for both classes post-balancing.

***

## Workflow

### 1. Data Preprocessing

- Source: Kaggle Cervical Cancer (Risk Factors) dataset.
- https://www.kaggle.com/datasets/ranzeet013/cervical-cancer-dataset
- Steps: Imputation, normalization, encode categorical variables.
- Handling missing/imbalanced data via mean and hybrid sampling.

### 2. Feature Selection

- **Boruta Algorithm**: Iterative RandomForest-based method.
- Selects most informative features: "Age", "Hinselmann", "Schiller", "Citology".

### 3. Data Balancing

- **SMOTE**: Synthetic Minority Oversampling Technique for oversampling positives.
- **SMOTETomek**: Combines SMOTE with Tomek Links for class separation and noise removal.

### 4. Model Training & Evaluation

| Model               | Data Balance     | Accuracy | Precision (Pos)| Recall (Pos)| F1 (Pos) | Notes                        |
|---------------------|-----------------|----------|---------------|-------------|----------|------------------------------|
| Neural Network      | None            | 95.8%    | 0.60          | 0.90        | 0.72     | High accuracy, poor class balance |
| Neural Network      | SMOTETomek      | 96.18%    | 0.97         | 1.00        | 0.98     | Balanced, improved sensitivity  |
| TabPFN Transformer  | None            | 94.3%    | 0.60          | 0.90        | 0.72     | Strong negative detection       |
| TabPFN Transformer  | SMOTE           | 98.4%    | 0.97          | 1.00        | 0.98     | Balanced, robust performance    |

***

## Model Architectures

### TabPFN

- Transformer-style layers tuned for tabular data classification.
- Uses pseudo-attention mechanisms enabling full interaction among features.
- Automatically tunes learning rate, dropout, and regularization.
- Supports efficient, end-to-end supervised classification of clinical tabular data.

### Custom Neural Network

- Input size: 4 selected features from Boruta.
- Architecture: Dense layers with ReLU activation and L2 regularization, interleaved with dropout layers to reduce overfitting.
- Output layer uses sigmoid activation for binary classification.
- Trained using binary cross-entropy loss with L2 regularization.
- Early stopping used to optimize training and minimize overfitting.

***

## Experimental Results

- Before balancing, models had high overall accuracy but struggled with minority positive class (low precision and F1 scores).
- After balancing (SMOTE/SMOTETomek), models showed dramatic improvements in minority class detection with precision and recall near perfect.
- Validation accuracy and loss curves indicated smooth convergence and reduced overfitting.
- Results highlight the critical importance of proper data balancing in medical diagnosis datasets.


## How to Run

1. Install dependencies, including scikit-learn, pandas, numpy, tensorflow, tabpfn, boruta, and imbalanced-learn.
2. Prepare the dataset with preprocessing scripts.
3. Run Boruta for feature selection.
4. Train models using training scripts.
5. Evaluate model performance and visualize results.

***

## References

Includes peer-reviewed journal articles, WHO reports, and IEEE conference papers detailing cervical cancer detection, machine learning approaches, and transformer architectures for tabular data.

