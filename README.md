# ExoSAN — Baseline V1

Autor: Tsoy Arsan
Coautor: Darkhan Shadykul
Scientific supervisor: Darkhan Shadykul

<img width="1280" height="1024" alt="image" src="https://github.com/user-attachments/assets/d0f2b4cd-fedb-429f-af18-0347b2ec9c49" />


## Project Overview

ExoSAN is a machine learning research project focused on identifying potential exoplanet transit signals and reducing false-positive classifications using Kepler photometric data.

The current version was rebuilt from scratch following scientific mentor feedback. Its main objective is to establish a simple, interpretable, and reproducible baseline before introducing additional algorithms.

## Dataset

The original dataset contains 6,000 Kepler targets across five classes:

- Planet
- False Positive
- Eclipsing Binary
- Stellar Variability
- Quiet Star

| Dataset | Targets |
| Training | 4,200 |
| Validation | 900 |
| Testing | 900 |
| Total | 6,000 |

## Processing Pipeline

1. Kepler FITS data extraction
2. Quality filtering and normalization
3. Light curve segmentation
4. Median-filter detrending
5. Blind Box Least Squares period search (1–150 days)
6. Phase folding and binning
7. Global and local light curve representations
8. CNN classification

## Neural Network

The baseline model uses TensorFlow/Keras and contains approximately 7,909 trainable parameters.

Architecture:

- Conv1D
- MaxPooling1D
- Conv1D
- GlobalMaxPooling1D
- Dense classification layers

Global view: 1,024 bins.  
Local view: 256 bins.

Both representations contain flux and observation-mask channels.

## Changes from the Previous Version

- Removed Random Forest.
- Removed Fourier-based spectral features.
- Removed PyTorch implementations.
- Reduced BLS hypotheses from three to one.
- Simplified the CNN architecture.
- Separated processing into independently executable stages.
- Added intermediate data storage and feature map visualization.


Establish baseline performance, verify transit recovery, analyze CNN feature maps and progressively optimize individual pipeline components through controlled experiments.

Final performance metrics are not yet available.
