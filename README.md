# Predicting *Sardina pilchardus* Acoustic Density from Environmental Drivers Using Artificial Neural Networks Along the Moroccan Atlantic Coast

## 1. Overview

This repository provides the Python implementation of the analytical framework associated with the manuscript *Predicting Sardina pilchardus Acoustic Density from Environmental Drivers Using Artificial Neural Networks Along the Moroccan Atlantic Coast*.

The study investigates the application of artificial neural networks (ANNs) to predict sardine acoustic density from environmental and spatio-temporal covariates along the Moroccan Atlantic coast.

The analytical framework includes environmental data matching, data preprocessing, statistical and machine learning benchmarks, neural network modelling, spatio-temporal validation, sensitivity analyses, and model interpretation.

The scripts have been organized and adapted from the original Jupyter notebooks and the documented methodology to facilitate methodological transparency, reproducibility, and reuse.


### Analytical workflow

```mermaid
flowchart TD
    A["Fisheries-acoustic surveys<br/>NASC at 1 NM EDSUs"]
    B["CMEMS environmental covariates<br/>and GEBCO bathymetry"]
    A --> C["Environmental matching<br/>Monthly alignment and IDW"]
    B --> C
    C --> D["Merged acoustic-environmental dataset"]
    D --> E["Data preprocessing<br/>Quality control, log1p and month encoding"]
    E --> F["Descriptive analysis"]
    E --> G["Validation partitions<br/>Random 80/20, LOYO and LORO"]
    G --> H["Training-fold preprocessing<br/>Input standardization"]
    H --> I["Benchmark models<br/>DT, RF, SVR, MLP and Tweedie GAM"]
    H --> J["ANN models<br/>Global, Hybrid and Hurdle MLP"]
    I --> K["Performance evaluation<br/>Regression and classification metrics"]
    J --> K
    J --> L["Coordinate sensitivity"]
    H --> M["Correlation-aware sensitivity<br/>Full vs reduced predictors"]
    M --> N["SHAP interpretation<br/>Positive-density regression"]

    classDef input fill:#E1F1FA,stroke:#397C9C,color:#173B50
    classDef process fill:#EAF3F0,stroke:#528C80,color:#214B43
    classDef model fill:#E8ECFA,stroke:#6477AD,color:#27375D
    classDef output fill:#F8F0DF,stroke:#A58A4C,color:#5E4820
    class A,B input
    class C,D,E,G,H process
    class I,J,M model
    class F,K,L,N output
```


## 2. Study Area and Data

The study covers the Moroccan Atlantic continental shelf between 20°–36°N and 18°–6°W, using fisheries-acoustic observations collected between 2015 and 2020.

The response variable is the sardine-specific Nautical Area Scattering Coefficient (NASC, sₐ, m² nmi⁻²), integrated at one-nautical-mile Elementary Sampling Distance Units (EDSUs).

Environmental covariates were obtained from:

- **Copernicus Marine Environment Monitoring Service (CMEMS):** monthly near-surface physical, biogeochemical, biological, optical, and ocean circulation variables.
- **General Bathymetric Chart of the Oceans (GEBCO 2025):** bathymetry at a spatial resolution of 15 arc-seconds.

The modelling framework incorporates 36 environmental covariates and five spatio-temporal predictors, resulting in 41 input variables.

The response represents acoustic density rather than biomass expressed in mass units.

## 3. Repository Structure

| File or directory | Description |
|---|---|
| `README.md` | Project overview and execution instructions |
| `requirements.txt` | Python software dependencies |
| `.gitignore` | Exclusion of local data, outputs, and temporary files |
| `scripts/environmental_matching.py` | Environmental interpolation and temporal matching |
| `scripts/descriptive.py` | Descriptive statistics and correlation analysis |
| `scripts/benchmarks.py` | Statistical and machine learning benchmarks |
| `scripts/workflow.py` | ANN modelling, validation, and performance evaluation |
| `scripts/correlation.py` | Correlation-aware sensitivity analysis |
| `scripts/shap_analysis.py` | SHAP-based model interpretation |
| `docs/METHODOLOGY.md` | Methodological implementation and adaptations |
| `docs/REPRODUCIBILITY.md` | Computational verification and reproducibility limitations |

## 4. Software Requirements


| Software | Version |
|---|---|
| Python | 3.13.15 |
| Jupyter Notebook | 7.2.2 |
| NumPy | 2.1.3 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.10.0 |
| scpicy | 1.15.2 |
| statsmodels | 0.14.4 |
| shap | 0.48.0 |



### Installation

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## 5. Input Data Requirements

The analytical workflow requires a merged acoustic–environmental dataset in CSV format.

### Acoustic and spatio-temporal variables

| Variable | Description |
|---|---|
| `Sardine` | Sardine-specific acoustic density (NASC) |
| `Latitude` | Latitude in decimal degrees |
| `Longitude` | Longitude in decimal degrees |
| `Annee` | Sampling year |
| `Mois` | Sampling month |

### Environmental variables

The 36 environmental covariates are:

```text
Bathy, Alk, Ara, Cal, Chla, Density, Diatoms, Dino,
Fe, Green algae, Hapto, Micro, Nano, No3, O2, pH,
Phyc, Pico, Po4, Nppv, Prochlo, Prokar, SST, Secchi,
SH, Si, So_mean, Spco2, SM, Ue, Ugos, Uo,
Ve, Vgos, Vo, Wind
```

The historical column name `Grenn algae` is also supported through explicit column-name handling.

All required variables must be numeric. The original row order should be preserved when reproducing the seeded random partition.

The acoustic and environmental datasets are not distributed with this repository.

## 6. Data Preprocessing

The preprocessing workflow comprises:

- Removal of observations containing missing, nonnumeric, or nonfinite required values.
- Exclusion of acoustic-density values above 100,000 m² nmi⁻².
- Exclusion of negative acoustic-density values.
- Preservation of zero acoustic observations.
- Verification of sampling year and month.
- Log1p transformation of acoustic density.
- Cyclical encoding of sampling month using sine and cosine transformations.
- Standardization of model inputs using StandardScaler fitted exclusively on the training partition.


## 7. Modelling Framework

### 7.1. Benchmark Models

The benchmark framework includes:

- Decision Tree.
- Random Forest.
- Support Vector Regression.
- Standard Multilayer Perceptron.
- Tweedie Generalized Additive Model.

The Tweedie GAM incorporates environmental covariates as linear predictors and represents spatial structure using B-spline smooth functions of latitude and longitude.


### 7.2. Artificial Neural Network Models

Three MLP configurations are implemented:

| Parameter | Configuration |
|---|---|
| Hidden layers | 64 and 32 neurons |
| Activation function | ReLU |
| Optimizer | Adam |
| Maximum iterations | 400 |
| Random state | 42 |
| Input standardization | StandardScaler |
| Implementation | scikit-learn |

**Global MLP**

A single MLP regressor trained on the complete training partition to estimate sardine acoustic density on the log1p scale.

**Hybrid MLP**

A regionalized modelling framework combining global and region-specific MLP predictions. Four eco-regions are identified using K-means clustering based on latitude, longitude, and bathymetry.

Predictive clustering and regional model fitting are performed within the training partitions. Final predictions are obtained through a linear combination of global and regional model outputs.

**Hurdle MLP**

A two-stage modelling framework designed to distinguish sardine occurrence from positive acoustic density:

- An MLP classifier estimates the probability of sardine occurrence.
- An MLP regressor estimates conditional acoustic density using positive observations only.

Both soft and hard Hurdle predictions are implemented. The hard Hurdle formulation uses a probability threshold of 0.5. No additional class weighting or resampling is applied.

## 8. Validation Framework

Model performance is assessed using three complementary validation strategies.

| Validation strategy | Description |
|---|---|
| Random validation | 80/20 training–testing partition with random state 42 |
| Leave-One-Year-Out (LOYO) | Successive exclusion of each survey year |
| Leave-One-Region-Out (LORO) | Successive exclusion of each spatial eco-region |

The validation framework evaluates predictive performance within the sampled dataset and assesses temporal and geographical transferability.

Fixed LORO regions are defined using spatial and bathymetric covariates from the complete dataset, without using acoustic response values. Predictive Hybrid clustering is independently fitted within each training fold.

Individual fold results and aggregate performance statistics are retained.

## 9. Performance Evaluation

Model performance is evaluated on both the logarithmic and original acoustic-density scales.

### Regression metrics

- Coefficient of determination (R²).
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Root Mean Squared Logarithmic Error (RMSLE).

### Classification metrics

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Average Precision (AP).

Conditional positive-density performance is evaluated separately for the Hurdle regression component.

## 10. Sensitivity Analyses

### 10.1. Coordinate Sensitivity

The Global and Hurdle MLP models are evaluated with and without latitude and longitude as predictive inputs.

The comparison uses identical observations and validation partitions to assess the contribution of geographical coordinates to predictive performance.

### 10.2. Correlation-Aware Sensitivity

Environmental covariates are grouped according to pairwise Pearson correlations calculated using training observations.

A correlation threshold of |r| ≥ 0.80 is applied to identify strongly correlated variables. Representative predictors are selected from the resulting correlation groups, and the Hurdle MLP is subsequently fitted using the reduced predictor set.

The number of retained predictors is determined from the input data rather than fixed in advance.

## 11. Model Interpretation

SHapley Additive exPlanations (SHAP) are applied to the positive-density regression component of the Hurdle MLP.

The interpretation framework includes:

- Up to 100 positive training observations as the background dataset.
- Up to 300 positive testing observations for model interpretation.
- Individual predictor importance.
- Grouped SHAP contributions.
- Comparison of full and reduced predictor configurations.
- Spearman rank correlation of normalized grouped importance.


## 12. Workflow Execution

The following commands should be executed from the repository root using an appropriately formatted and authorized dataset.

### Step 1 — Environmental Data Matching

Where acoustic and environmental datasets have not already been merged:

```bash
python scripts/environmental_matching.py edsu.csv grids merged.csv --neighbors 4 --power 1 --distance degrees
```

Environmental grid inputs must already contain the appropriate monthly fields and uppermost environmental layers. 
This script does not perform direct CMEMS downloads or NetCDF depth extraction.

This component is optional when the original merged dataset is available.

### Step 2 — Descriptive Analysis

```bash
python scripts/descriptive.py /path/to/Sardinee.csv
```

### Step 3 — Benchmark Models

```bash
python scripts/benchmarks.py /path/to/Sardinee.csv --settings /path/to/confirmed.json
```

The settings file must contain the confirmed estimator parameters and GAM configuration.

### Step 4 — ANN Modelling and Validation

```bash
python scripts/workflow.py /path/to/Sardinee.csv
```

To execute only the random validation:

```bash
python scripts/workflow.py /path/to/Sardinee.csv --schemes Random
```

### Step 5 — Correlation Sensitivity

```bash
python scripts/correlation.py /path/to/Sardinee.csv
```

### Step 6 — SHAP Interpretation

```bash
python scripts/correlation.py /path/to/Sardinee.csv --shap
```

Generated results are stored locally in the `outputs/` directory and are not distributed with the repository.

## 13. Reproducibility

The repository provides a consolidated implementation of the methodological framework.

Further details regarding methodological adaptations and computational verification are provided in:

- `docs/METHODOLOGY.md`
- `docs/REPRODUCIBILITY.md`

## 14. Citation

When using or adapting this analytical framework, please cite the associated manuscript:

*Predicting Sardina pilchardus Acoustic Density from Environmental Covariates Using Artificial Neural Networks Along the Moroccan Atlantic Coast.*

*Fisheries Research.*

Full bibliographic information and the DOI will be provided upon publication.