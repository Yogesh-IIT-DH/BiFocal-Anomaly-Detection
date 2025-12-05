# Architectural Inductive Biases in Time-Series Anomaly Detection
## Unifying Global Context and Local Sensitivity

**Author:** Yogesh Kumar  
**Affiliation:** IIT Dharwad

This repository contains the official code implementation for the thesis **"Architectural Inductive Biases in Time-Series Anomaly Detection."** This project characterizes the trade-off between **Precision** and **Sensitivity** by modifying two state-of-the-art self-supervised frameworks: *CutAddPaste* (KDD '24) and *AnomalyBERT* (ICLR '23 Workshop).

### Repository Structure

This repository is organized into two distinct phases corresponding to the experiments in the paper.

---

### 📂 Phase 1: The Precision Specialist (CutAddPaste + TCN)
Located in: `./Phase1_CutAddPaste/`

We replaced the original CNN backbone (which suffered from resolution loss due to pooling) with a **Canonical Temporal Convolutional Network (TCN)** using dilated convolutions.

* **`models/CutAddPaste/network/tcn_model.py`**: **(Novel Code)** The implementation of the Dilated TCN backbone.
* **`cutAddPaste.py`**: The primary training script, configured to use the TCN backbone (Step 1A).

**Results:**
* Precision: **+5.7%** (TCN vs Baseline)
* Recall: -4.3% (Overspecialization)

---

### 📂 Phase 2: The Sensitivity Specialist (AnomalyBERT + Hybrid)
Located in: `./Phase2_AnomalyBERT/`

We augmented the global Transformer Encoder with a parallel **Local Refinement Head** to recover transient anomalies lost by attention smoothing.

* **`models/Conv1D_anomaly_transformer.py`**: **(The Proposed Model)** Contains the **"Bi-Focal" Hybrid Architecture** (Transformer + Shallow Conv1D, $k=3$).
* **`models/tcn_anomaly_transformer.py`**: **(Ablation Study)** The implementation of the Deep TCN Head ($d=1,2$), which suffered from receptive field overshoot.
* **`train.py`**: The training script. To switch models, modify the import statement to point to the desired model file.

**Results:**
* Recall: **+4.0%** (Conv1D-Hybrid vs Baseline)
* Precision: Maintained at 0.81

---

### 📜 Attribution & License

This code is a research modification based on the following open-source repositories:

1.  **CutAddPaste**: [https://github.com/ruiking04/CutAddPaste](https://github.com/ruiking04/CutAddPaste)
2.  **AnomalyBERT**: [https://github.com/Jhryu30/AnomalyBERT](https://github.com/Jhryu30/AnomalyBERT)

All original rights and licenses belong to the respective authors. These modifications are provided for academic research purposes.
