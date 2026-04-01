# Radio Signal Anomaly Detection

> MVA Deep Learning & Signal Processing course | ENS Paris-Saclay
>
> Authors: Pako Maxence TEKOU, Matéo Roinard-Chauvet

## Overview

This project tackles **open-set anomaly detection on radio signals**. A model is trained on
signal classes 0–5 and must detect at test time whether a signal belongs to an unseen class
(6, 7, or 8). Performance is evaluated in terms of AUC, precision, and recall.

## Dataset

- *Training set*: 6 signal classes (0–5) at SNR levels 0, 10, 20, 30 dB
- *Test set*: classes 0–5 (known) + classes 6–8 (anomalies, unseen at training)

## Approaches

### Baseline Isolation Forest
Isolation Forest applied directly on raw time-domain signals.

### Architecture 1 Autoencoder on handcrafted features
Features extracted from the signal amplitude and its Fourier spectrum magnitude,
then subsampled. An autoencoder is trained to compress and reconstruct these features.
Anomalies are detected via reconstruction error thresholding.

### Architecture 2 Autoencoder on scatter images
Each complex signal is converted into a 64×64 scatter plot image (real vs. imaginary parts),
log-scaled and normalized. Anomalies are detected via latent space distance or reconstruction error.

### Architecture 3  Classifier-based anomaly scoring
A CNN classifier (3 conv layers + batch norm + ReLU + max pooling, trained on classes 0–5
with data augmentation) is used as a feature extractor. Anomaly scores are computed from
the classifier output using two metrics:
- *Mahalanobis distance* in the latent space
- *Cosine similarity* to class centroids

## Repository Structure
```
├── Projet_RoinardChauvet_Tekou.ipynb   # Main project notebook
└── requirements.txt
```

## Requirements
```bash
pip install -r requirements.txt
```
