# PG-JARS

**Group-Adaptive Residual Shrinkage via Gated Joint Composition Matching for Budget-Constrained Object Detector Evaluation**

Official code repository for **PG-JARS** (*Pre-eval Gated Joint composition matching and group-Adaptive Residual Shrinkage*), an evaluation-blind, three-stage framework for estimating target-domain performance and selecting frozen object detectors under limited target annotation budgets ($B = 16\text{--}512$ labeled images), at identical target annotation and inference cost ($1.0\times$ forward pass per detector) to direct calibration (*DirectCal*).

> **Note:** This repository contains **core source code, configuration files, and tests only**. Datasets, pretrained weights, prediction caches, and experimental outputs are intentionally excluded.

---

## Method Overview

Evaluating a bank of $M$ frozen object detectors $\mathcal{F} = \{f_1, \dots, f_M\}$ in a new deployment domain without a large labeled benchmark is challenging because dataset-level **Average Precision (AP)** is a non-decomposable functional computed from global detection rankings across all images:

- **Direct calibration (*DirectCal*)** on a small target draw suffers high finite-sample variance and missing-class fallbacks.
- **Unconditional source importance reweighting** is vulnerable to two failure modes: (i) **joint composition mismatch** when aligning only 1D count or scale marginals ignores 2D count–scale coupling, and (ii) **conditional-invariance violation** when severe appearance shifts (e.g., low light) or architecture mismatches alter relative detector performance within a stratum.
- **Fixed-cap residual shrinkage** retains truncation bias when the calibration budget grows large.

PG-JARS addresses these limitations using only an out-of-sample labeled source pool $\mathcal{D}_S$ and a target calibration draw $\mathcal{D}_{\mathrm{Cal}}$ ($B$ images partitioned into $G$ independent operational/sequence groups), **strictly without accessing held-out evaluation data $\mathcal{D}_{\mathrm{Eval}}$**:

### Global Weighted AP
Rather than averaging per-image AP scores (which alters the metric definition and breaks on empty-category images), source image weights $\mathbf{w}$ on the probability simplex are incorporated directly into the global cumulative TP/FP counts and recall denominator.

### Stage 1 — Controlled 2D Joint Composition Matching & Zero-Inference Screen
- Normalizes images to a unified $640$-px grid and discretizes ground-truth boxes into 2D `(object count × instance scale)` strata.
- Before running target detector inference, checks a metadata-only **support-vacuum screen** via the Scheffé total-variation lower bound on strata unobserved in $\mathcal{D}_S$.
- Solves a strictly convex regularized quadratic program (QP) to obtain unique joint-matching weights $\mathbf{w}_J$, guarded by a **group effective sample size ($\mathrm{gESS}$)** feasibility threshold to prevent excessive weight concentration.
- Produces two parallel source anchors: the unweighted anchor $\mathbf{a}_{\mathrm{Unw}}$ and the joint-matched anchor $\mathbf{a}_J$.

### Stage 2 — Pre-Evaluation Gating on Source and Calibration Data
Using solely $(\mathcal{D}_S, \mathcal{D}_{\mathrm{Cal}})$, Stage 2 activates $\mathbf{a}_J$ only when both checks pass; otherwise it safely routes to $\mathbf{a}_{\mathrm{Unw}}$:
1. **Directional scale-shift check (Rule 1):** Evaluates the directed Source-to-Cal coarse scale odds ratio $\mathrm{Flip}_{S\to\mathrm{Cal}}$ across the MS COCO small-object boundary ($32^2 = 1024\ \mathrm{px}^2$), requiring $\mathrm{Flip}_{S\to\mathrm{Cal}} \ge \tau_{\mathrm{flip}}$ ($\tau_{\mathrm{flip}} = 2.0$).
2. **Centered contrast-residual check (Rule 2):** Removes uniform appearance-induced AP shifts using the centering projector $\mathbf{P} = \mathbf{I}_M - \frac{1}{M}\mathbf{1}_M\mathbf{1}_M^\top$, and verifies $\rho_{\mathrm{Cal}} = \|\mathbf{P}(\mathbf{y}^{\mathrm{Cal}} - \mathbf{a}_J)\|_2 / \|\mathbf{P}(\mathbf{y}^{\mathrm{Cal}} - \mathbf{a}_{\mathrm{Unw}})\|_2 \le \tau_\rho$ ($\tau_\rho = 0.70$), intercepting domains where conditional performance invariance breaks down.

### Stage 3 — Group-Adaptive Empirical Residual Shrinkage
- Decomposes the calibration residual $\mathbf{d} = \mathbf{y}^{\mathrm{Cal}} - \mathbf{a}_{\mathrm{gate}}$ orthogonally into a common level shift $\bar{d}\mathbf{1}_M$ and a centered contrast component $\mathbf{d}_\perp = \mathbf{P}\mathbf{d}$.
- Estimates the calibration AP covariance $\widehat{\boldsymbol{\Sigma}}_{\mathrm{Cal}}$ via $N_{\mathrm{boot}} = 128$ fixed-weight group-cluster bootstrap draws (enabled when $G \ge G_{\min} = 20$ and $\mathbf{y}^{\mathrm{Cal}}$ is full-panel evaluable; safely falls back otherwise).
- Shrinks the contrast residual with a monotonic, group-adaptive ceiling:

  $$\gamma_{\max}(G) = \frac{G}{G + c_0}, \quad c_0 = 25$$

  balancing low-budget variance reduction with asymptotic convergence as the number of independent calibration groups grows (reducing ceiling-induced contrast bias at rate $O(G^{-1})$ under bounded discrepancy).

---

## Summary of Main Empirical Findings

- **Low-budget accuracy ($B = 64$):** Across 12 core benchmark–bank pairs, PG-JARS lowers pairwise AP-gap MAE on **11/12 tasks** (**9 Holm-significant**; **5/5 independent target domains**).
- **High-budget convergence:** On nine-family ExDark at $B = 512$, the group-adaptive ceiling cuts fixed-cap truncation lag by **93%**.
- **Model-selection utility:** Reduces Top-1 selection regret by **53%** on VOC2007 and **51%** on YOLO-World-v2 open-vocabulary detection.
- **Mechanism & outer boundaries:** Matched-architecture controlled low-light experiments validate the necessity of pre-evaluation gating under appearance-driven invariance violation. Extensions demonstrate preliminary instance-segmentation generalization and clearly delineate outer applicability limits (tiny-object support vacuum, low-group aerial video streams with $G < 20$, and RGB-to-thermal cross-modal shifts).

---

## Repository Structure

```text
PG-JARS/
├── src/paper1/        # Core PG-JARS implementation
│   ├── optimization.py    # Regularized QP solver for joint/marginal weights & gESS checks
│   ├── strategies.py      # Three-stage PG-JARS estimator, pre-eval gating, residual shrinkage
│   ├── metrics.py         # Global weighted AP functional & pairwise gap/regret metrics
│   ├── statistics.py      # Group-cluster bootstrap & paired inference
│   ├── detector_baselines.py  # Comparison baselines (BoS, PCR, KMM, DC-IW, Sinkhorn OT, etc.)
│   ├── calibration.py     # Calibration sampling & support checks
│   ├── integrity.py       # Evaluation-blind isolation & leakage checks
│   └── ...                # Dataset loaders, CLI, training & reporting modules
├── tools/             # Reproducible experiment & audit scripts
├── configs/           # Benchmark, model-bank, and protocol JSON configurations
├── tests/             # Unit, gating, theory, and regression tests
├── run_paper1.py      # Main pipeline CLI entrypoint
├── pyproject.toml     # Python package metadata and dependencies
├── SETUP.ps1          # Environment setup script (Windows PowerShell)
├── RUN_ALL.ps1        # End-to-end execution helper
└── START_TRAINING.ps1 # Detector-bank training helper
```

---

## Installation & Verification

Requires Python $\ge 3.10$.

```bash
pip install -e .
# Optional extras:
pip install -e ".[inference]"   # PyTorch, torchvision, ultralytics
pip install -e ".[test]"        # pytest, PyMuPDF
```

Run the unit and gating test suite:

```bash
pytest
```

Preview an experiment plan without running inference:

```bash
python run_paper1.py plan --config configs/paper1_stage2_multidomain_12m.json
```

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{su2026pgjars,
  title   = {Group-Adaptive Residual Shrinkage via Gated Joint Composition Matching for Budget-Constrained Object Detector Evaluation},
  author  = {Su, Xin and Zhang, Heng-Ru},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (submitted)},
  year    = {2026}
}
```

**Authors:** Xin Su (Southwest Petroleum University & Chengdu Aeronautic Polytechnic University) and Heng-Ru Zhang (Corresponding Author, Southwest Petroleum University).
