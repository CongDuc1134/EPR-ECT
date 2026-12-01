# Physics-Guided Eddy-Current Crack Characterization via Class-Weighted Dipole-Model Residuals with Sparse Geometry Labels

Official repository for **Physics-Guided Eddy-Current Crack Characterization via Class-Weighted Dipole-Model Residuals with Sparse Geometry Labels**.

## Overview

We propose the **Expected Physics Residual (EPR)**, a class-probability-weighted sum of shape-specific signal reconstruction residuals evaluated through a fixed differentiable Hall-array dipole forward library:

$$\mathcal{L}_{\mathrm{EPR}} = \frac{1}{B} \sum_{i=1}^{B} \sum_{k=1}^{5} p_{\theta,k}(X_i)\, r_{ik} + \lambda_{\mathrm{prior}} D_{\mathrm{KL}}(\bar{p} \parallel u)$$

Unlike selecting a single shape before reconstruction, EPR retains all five crack morphology hypotheses (**Rectangular**, **Triangular**, **Elliptical**, **Step Rectangular**, **Step Triangular**) and their candidate $(W, L, D)$ geometries so unlabeled maps inform both classification and sizing.

## Repository Structure (Selected Core Code)

This repository provides a concise subset of the model architecture, physics residual loss, and simulation pretraining loop:

- [`data/README.md`](data/README.md) — Dataset structure and data access contact.
- [`src/pfl/models/cnn.py`](src/pfl/models/cnn.py) — `MultitaskCNN` (111,220 parameters: 3-block CNN backbone, 5-class classification head, and $5 \times 3$ per-class $(W, L, D)$ regression head).
- [`src/pfl/losses/physics.py`](src/pfl/losses/physics.py) — Normalized physics residual (`normalised_residual`) and Expected Physics Residual (`expected_residual_loss`).
- [`src/pfl/semisup.py`](src/pfl/semisup.py) — Simulation pretraining pipeline (`train_sim`) for `sup`, `pseudo`, `pinn_legacy`, `pinn` (EPR), and `pinn_aug` (EPR-Aug).

## Model & Training Configuration

| Component | Configuration | Parameters |
|---|---|---:|
| Input | $32 \times 32$ map; 2 channels (baseline-corrected signal + gradient magnitude) | 0 |
| Block 1 | $3 \times 3$ conv, $2 \to 32$; BatchNorm, SiLU, $2 \times 2$ max pool, dropout $0.05$ | 672 |
| Block 2 | $3 \times 3$ conv, $32 \to 64$; BatchNorm, SiLU, $2 \times 2$ max pool, dropout $0.05$ | 18,624 |
| Block 3 | $3 \times 3$ conv, $64 \to 128$; BatchNorm, SiLU, global average pooling | 74,112 |
| Classification head | $128 \to 64 \to 5$; SiLU, dropout $0.1$ | 8,581 |
| Regression head | $128 \to 64 \to 15$; SiLU, dropout $0.1$, sigmoid, reshape to $5 \times 3$ | 9,231 |
| **Total** | **Prediction path** | **111,220** |

| Setting | Simulation Pretraining | Measured-Data Fine-Tuning |
|---|---|---|
| Optimizer; learning rate | AdamW; $10^{-3}$ | AdamW; $3 \times 10^{-4}$ |
| Training steps | 12,000 | 400 |
| LR schedule | 200-step warmup; cosine decay | Cosine decay |
| Labeled batch | 32 simulation maps | 18 measured scans + 32 replay maps |
| Unlabeled simulation batch | 128 (when used) | 64 (Physics FT) |
| Measured KL batch | — | 20 scans (Physics FT) |

## Results

### 1. Simulation Benchmark Across Label Budgets (3,306 Test Maps, 3 Seeds)

Mean $\pm$ sample SD across seeds 0, 1, and 2:

| Labels | Method | Clean Acc (%) | Perturbed Acc (%) | W MAE (mm) | L MAE (mm) | D MAE (mm) |
|---:|---|---:|---:|---:|---:|---:|
| 55 | Supervised | $76.49 \pm 0.54$ | $75.63 \pm 0.84$ | $0.317 \pm 0.014$ | $1.319 \pm 0.082$ | $0.292 \pm 0.012$ |
| 55 | Pseudo-label | $77.98 \pm 4.36$ | $77.95 \pm 4.37$ | $0.362 \pm 0.016$ | $1.379 \pm 0.195$ | $0.334 \pm 0.005$ |
| 55 | **EPR (ours)** | **$87.15 \pm 0.61$** | $83.60 \pm 0.21$ | **$0.223 \pm 0.011$** | **$0.235 \pm 0.030$** | **$0.209 \pm 0.010$** |
| 55 | **EPR-Aug (ours)** | $86.55 \pm 0.58$ | **$85.63 \pm 0.54$** | $0.240 \pm 0.008$ | $0.245 \pm 0.033$ | $0.218 \pm 0.004$ |
| 230 | Supervised | $91.49 \pm 0.30$ | $91.09 \pm 0.50$ | $0.146 \pm 0.006$ | $0.651 \pm 0.036$ | $0.165 \pm 0.011$ |
| 230 | Labeled-map physics | $91.14 \pm 0.32$ | $91.06 \pm 0.23$ | $0.146 \pm 0.009$ | $0.365 \pm 0.018$ | $0.157 \pm 0.007$ |
| 230 | Pseudo-label | $93.09 \pm 0.46$ | $92.76 \pm 0.18$ | $0.143 \pm 0.013$ | $0.568 \pm 0.027$ | $0.175 \pm 0.014$ |
| 230 | **EPR (ours)** | **$94.24 \pm 0.26$** | $92.17 \pm 0.00$ | **$0.129 \pm 0.004$** | **$0.192 \pm 0.026$** | **$0.132 \pm 0.004$** |
| 230 | **EPR-Aug (ours)** | $93.52 \pm 0.21$ | **$92.97 \pm 0.20$** | $0.135 \pm 0.005$ | $0.233 \pm 0.024$ | $0.143 \pm 0.004$ |
| 2,312 | Supervised | $97.59 \pm 0.11$ | $96.18 \pm 0.26$ | $0.104 \pm 0.005$ | $0.499 \pm 0.013$ | $0.125 \pm 0.005$ |
| 2,312 | Pseudo-label | $97.54 \pm 0.09$ | **$96.48 \pm 0.15$** | $0.107 \pm 0.002$ | $0.462 \pm 0.029$ | $0.131 \pm 0.004$ |
| 2,312 | **EPR (ours)** | **$97.66 \pm 0.09$** | $95.02 \pm 0.35$ | $0.107 \pm 0.003$ | **$0.184 \pm 0.009$** | **$0.107 \pm 0.003$** |
| 2,312 | **EPR-Aug (ours)** | $97.24 \pm 0.22$ | $96.25 \pm 0.08$ | **$0.103 \pm 0.003$** | $0.197 \pm 0.017$ | $0.113 \pm 0.008$ |

- **Half-grid library shift (230 labels, EPR-Aug):** Clean accuracy remains $93.52\%$, with W/L/D MAE changing from $0.135/0.233/0.143$ mm to $0.131/0.234/0.141$ mm.

### 2. Measured-Data LOCO Evaluation (10 Cracks, 20 Scans at 5 kHz)

Transductive leave-one-crack-out (LOCO) validation (mean $\pm$ sample SD across 3 seeds):

| Pretraining | Adaptation / Control | Seeds | Accuracy (%) | W MAE (mm) | L MAE (mm) | D MAE (mm) |
|---|---|---:|---:|---:|---:|---:|
| *230 labeled simulation maps* | | | | | | |
| EPR-Aug | No fine-tuning | 3 | $30.0 \pm 0.0$ | $0.684 \pm 0.050$ | $3.298 \pm 1.402$ | $0.647 \pm 0.334$ |
| EPR-Aug | Sup. FT | 3 | $53.3 \pm 15.3$ | $0.140 \pm 0.013$ | $1.303 \pm 0.345$ | $0.440 \pm 0.104$ |
| EPR-Aug | Entropy FT | 3 | $33.3 \pm 5.8$ | $0.109 \pm 0.011$ | $0.781 \pm 0.133$ | $0.795 \pm 0.043$ |
| **EPR-Aug** | **Physics FT** | 3 | **$76.7 \pm 5.8$** | $0.144 \pm 0.069$ | $1.488 \pm 0.386$ | $0.555 \pm 0.051$ |
| Supervised | Sup. FT | 3 | $70.0$ | $0.141$ | $1.888$ | $0.586$ |
| Supervised | Physics FT | 3 | $76.7$ | $0.146$ | $1.747$ | $0.634$ |
| Supervised | Library evidence (seed 0) | 1 | $90.0$ | $0.818$ | $6.470$ | $1.752$ |
| *2,312 labeled simulation maps* | | | | | | |
| EPR-Aug | Sup. FT | 3 | $63.3 \pm 5.8$ | $0.108 \pm 0.021$ | $1.200 \pm 0.318$ | $0.479 \pm 0.040$ |
| **EPR-Aug** | **Physics FT** | 3 | **$83.3 \pm 5.8$** | $0.109 \pm 0.010$ | $1.056 \pm 0.263$ | $0.527 \pm 0.024$ |
| *Direct library search (no CNN pretraining)* | | | | | | |
| — | Template inversion (deterministic) | — | $90.0$ | $0.396$ | $0.400$ | $0.718$ |

## Acknowledgment

This project is funded by the Vietnam National Foundation for Science and Technology Development (NAFOSTED) under grant number 103.01-2025.64.
