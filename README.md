# Multimodal-Intrusion-Detection-for-IoT-Systems
This repository contains implementations of a multimodal intrusion detection framework for IoT environments, covering binary, multiclass, and grouped multiclass classification settings.
Multimodal Intrusion Detection for IoT Systems

This repository provides experimental implementations for intrusion detection in IoT environments using heterogeneous data sources, including network traffic, host-level signals, and IoT telemetry. The goal is to evaluate how multimodal learning improves detection robustness across different classification granularities.

Included Experiments

Binary Intrusion Detection (Iotbinary.py)
Implements binary classification to distinguish normal and attack traffic. This experiment focuses on high attack recall and overall detection robustness.

Multiclass Intrusion Detection (IoTmulticlass.py)
Extends the framework to fine-grained attack classification, covering multiple attack categories such as DoS, DDoS, malware, and web-based attacks.

Grouped Multiclass Intrusion Detection (IoTmulticlassgrouped.py)
Groups related attack types into higher-level attack families to improve generalization and operational interpretability.

Key Features

Multimodal feature fusion across heterogeneous IoT data sources

Temporal modeling for sequential intrusion patterns

Class imbalance handling using SMOTE

Comprehensive evaluation using accuracy, F1-score, ROC, and precision–recall analysis

Explainability using SHAP for model interpretation

Purpose

These implementations are intended for research and experimental use, supporting reproducibility and comparative evaluation of intrusion detection models under different classification settings.
