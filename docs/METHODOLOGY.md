# Methodological Implementation

## Overview

The Python scripts provided in this repository have been organized for The implementation is intended to facilitate methodological transparency, reproducibility, and reuse of the analytical framework related to the scientific article *Predicting Sardina pilchardus Acoustic Density from Environmental Drivers Using Artificial Neural Networks Along the Moroccan Atlantic Coast*.



## Analytical Components

| Component | Implementation |
|---|---|
| Environmental data matching | Inverse distance weighting (IDW), monthly temporal matching, and integration of static bathymetric information |
| Data preprocessing | Complete-case selection, removal of anomalously high acoustic observations, log1p transformation, cyclical month encoding, and feature standardization |
| Descriptive analysis | Acoustic-density distributions and environmental correlation analysis. |
| Benchmark models | Decision Tree, Random Forest, Support Vector Regression, standard MLP, and Tweedie GAM |
| Global MLP | A multilayer perceptron trained on the complete training partition to estimate acoustic density on the log1p scale. |
| Hybrid MLP | Integration of global and region-specific predictions using K-means regionalization and regional dummy variables. |
| Hurdle MLP | Two-stage modelling combining occurrence classification and positive-density regression, with soft and hard prediction formulations. |
| Validation framework | Random 80/20 partition, Leave-One-Year-Out (LOYO), and Leave-One-Region-Out (LORO) validation. |
| Coordinate sensitivity | Comparison of model performance with and without geographical coordinates using identical validation partitions. |
| Correlation sensitivity | Pearson correlation clustering and representative covariate selection using an absolute correlation threshold of 0.80. |
| Model interpretation | SHAP-based interpretation of the positive-density regression component, including individual and grouped feature contributions. |
| Performance evaluation | Regression metrics on transformed and original scales, occurrence classification metrics, and conditional positive-density evaluation. |

## Model Configuration

The MLP implementations follow the principal architecture :

- Hidden layers: 64 and 32 neurons.
- Activation function: ReLU.
- Optimizer: Adam.
- Maximum iterations: 400.
- Random state: 42.
- Input standardization: StandardScaler.
- Regional clustering: K-means with four clusters.
- Hard hurdle probability threshold: 0.5.

## Computational Implementation

The analytical procedures are organized into separate Python scripts covering environmental matching, descriptive analysis, benchmark modelling, neural network development, validation, sensitivity analysis, and model interpretation.

The scripts have been consolidated to improve readability and reuse.

## Reproducibility

The repository supports methodological transparency and independent application of the analytical framework. 
