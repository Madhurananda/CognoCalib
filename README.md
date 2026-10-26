# CognoCalib

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-green.svg)]()
[![Status](https://img.shields.io/badge/Research-Reproducible-success.svg)]()

---

## Overview

CognoCalib is an open-source framework for neuropsychologically calibrated diagnostic relabelling of cognitive assessment datasets.

This repository accompanies the study:

**Improved automatic speech-based cognitive assessment using neuropsychologically calibrated diagnostic labels**

The project investigates whether diagnostic labels reconstructed from objective neuropsychological performance can improve automatic speech-based detection of cognitive impairment when original diagnostic annotations are uncertain, noisy, or clinically unverified.

The framework introduces several neuropsychologically informed relabelling strategies that reconstruct diagnostic labels from cognitive-domain performance (Attention, Executive Function, and Memory) and evaluates their impact on downstream speech-based classification models.

<p align="center">
<img width="1287" height="1013" alt="sortLabels_sum" src="https://github.com/user-attachments/assets/496468d2-b204-4a19-aac6-cf03494bc964" />
</p>

<p align="center">
Overview of CognoCalib. Diagnostic labels are reconstructed from neuropsychological performance before training speech-based cognitive assessment models.
</p>

---

## Features

* Neuropsychological-performance-based diagnostic relabelling
* Weak-supervision framework for uncertain diagnostic labels
* Cognitive-domain-specific calibration

  * Attention
  * Executive Function
  * Memory
* Three complementary thresholding strategies:

  * **FLAME** – externally derived clinical thresholds
  * **Cogno-G** – Gaussian distribution-based calibration
  * **Cogno-Z** – normative z-score deviation modelling
* Binary classification

  * Cognitive Impairment vs Healthy Control
* Multiclass classification

  * Dementia vs MCI vs Healthy Control
* Conventional machine-learning models
* Transformer-based language models

  * DistilBERT
  * RoBERTa
  * BART
* Statistical significance testing
* Effect-size analysis
* External validation on independent dementia speech datasets

---

## Repository Structure

```text
CognoCalib/
│
├── codes/
│   ├── prepare_labels.py
│   ├── train_ml_models.py
│   ├── train_transformers.py
│   ├── generate_figures.py
│   └── class_functions.py
│   └── main.py
│
├── data/
│   └── neuropsychological_scores.csv
│
├── envs/
│   ├── aconda_environment.yml
│   └── torch_gpu_environment.yml
│
├── LICENSE
└── README.md
```

---

## Requirements

### Software

* Python 3.10+
* Conda

Two separate Conda environments are used.

### ACONDA Environment

Used for:

* Data preparation
* Neuropsychological threshold estimation
* Statistical modelling
* Figure generation

### torch-gpu Environment

Used for:

* Transformer-based classification
* DistilBERT
* RoBERTa
* BART

Create both environments using:

```bash
conda env create -f envs/aconda_environment.yml
conda env create -f envs/torch_gpu_environment.yml
```

---

## Reproducing the Experiments

### Step 1: Data Preparation

Activate:

```bash
conda activate aconda
```

Run:

```bash
python prepare_labels.py
```

This script:

* Loads neuropsychological assessment data
* Estimates diagnostic thresholds
* Generates relabelled participant cohorts
* Creates datasets used for downstream classification

**Note:** Certain sections are executed manually depending on the experiment being reproduced.

---

### Step 2: Conventional Machine Learning Experiments

Activate:

```bash
conda activate aconda
```

Clear previous logs:

```bash
rm logs/SORTLABELS_Class_stan.txt
```

Run:

```bash
python train_ml_models.py 12 |& tee -a logs/SORTLABELS_Class_stan.txt
```

This script performs:

* Conventional machine-learning experiments
* Cross-validation
* Statistical evaluation
* Performance comparisons between original and relabelled cohorts

---

### Step 3: Transformer-Based Classification

Activate:

```bash
conda activate torch-gpu
```

Clear previous logs:

```bash
rm logs/SORTLABELS_Class_LLM.txt
```

Run:

```bash
python train_transformers.py 0,1,2,3 0 |& tee -a logs/SORTLABELS_Class_LLM.txt
```

This script trains and evaluates:

* DistilBERT
* RoBERTa
* BART

using both original and neuropsychologically reassigned labels.

---

### Step 4: Generate Figures and Tables

Activate:

```bash
conda activate aconda
```

Run:

```bash
python generate_figures.py
```

This script reproduces the figures and summary tables reported in the manuscript, including:

* Neuropsychological score distributions
* Threshold calibration analyses
* Relabelling comparisons
* Binary classification results
* Multiclass classification results
* Statistical significance testing
* Effect-size comparisons
* External validation experiments

---

### Utility Functions

```text
class_functions.py
```

Contains shared helper functions used throughout the project, including:

* Feature processing
* Statistical analysis utilities
* Evaluation metrics
* Plotting functions
* Data handling routines

---

## Example Workflow

```bash
# Create environments
conda env create -f envs/aconda_environment.yml
conda env create -f envs/torch_gpu_environment.yml

# Generate relabelled cohorts
conda activate aconda
python prepare_labels.py

# Run conventional ML experiments
python train_ml_models.py 12

# Run transformer experiments
conda activate torch-gpu
python train_transformers.py 0,1,2,3 0

# Generate manuscript figures and tables
conda activate aconda
python generate_figures.py
```

---

## External Validation

The relabelling framework was evaluated on multiple independent dementia speech datasets:

* Pitt Corpus
* ADReSS Challenge Dataset
* PROCESS-2 Dataset

These datasets were used exclusively for external validation and generalisation analysis.

---

## Reproducibility

All experiments reported in the accompanying manuscript can be reproduced using the scripts provided in this repository, subject to access restrictions on the original speech datasets.

The repository includes:

* Neuropsychological relabelling procedures
* Threshold estimation methods
* Statistical evaluation pipelines
* Figure-generation scripts
* Classification workflows

Random seeds and evaluation procedures follow those reported in the manuscript.

---

## Data Availability

The repository includes derived neuropsychological assessment data required to reproduce the relabelling procedures.

Original speech recordings, transcripts containing sensitive information, and participant-level clinical data are not distributed due to ethical, privacy, governance, and data-sharing restrictions.

Researchers interested in accessing the original datasets should consult the relevant data providers and approval procedures described in the associated publication.

---

## Related Publication

If you use this repository, please cite:

```bibtex
@article{pahar2026improved,
  title={Improved automatic speech-based cognitive assessment using neuropsychologically calibrated diagnostic labels},
  author={Pahar, Madhurananda and Illingworth, Caitlin and Hampshire, Adam and Hellyer, Peter J and Hampshire, Agata J and Blackburn, Daniel and Venneri, Annalena and Christensen, Heidi},
  journal={arXiv preprint arXiv:2610.28288},
  year={2026}
}
```

---

## License

This project is licensed under the Apache License 2.0.

See the LICENSE file for details.

---

## Disclaimer

This software is provided for research purposes only.

It is not intended for clinical diagnosis, treatment, prognosis, or medical decision-making. Any clinical use requires independent validation, regulatory approval, and oversight by qualified healthcare professionals.

---

## Contact

Madhu Pahar
Research Fellow
University of Sheffield

For questions, issues, or collaboration opportunities, please open an issue on GitHub.
