# MOSAIC: Generating Physiological Signals from Incomplete Multimodal Observations

**Jiaheng Guo\*** (`jiaheng@unc.edu`) and **Zhen Xu\*** (`zhx@cs.unc.edu`)  
*\*Equal contribution*  
Course Project for **COMP 690-204: Deep Generative Models (Fall 2026)**

---

## Overview

Continuous physiological waveforms such as invasive arterial blood pressure (ABP) in the intensive care unit (ICU) and wearable continuous glucose monitoring (CGM) carry critical diagnostic cues, yet many patients lack them because the sensors are invasive, costly, or burdensome to wear all day. Meanwhile, routine measurements like heart rate, breathing rate, blood oxygen, physical activity, lab tests, and medication charts are already recorded for most patients.

**MOSAIC** learns to generate a full 24-hour distribution ($T = 288$ five-minute points) of an unmeasured target signal from incomplete routine waveforms and static clinical records alone, with zero readings from the target sensor and zero outcome labels at test time.

<p align="center">
  <img src="assets/fig1_overview.png" width="76%" alt="Motivation and two-stage design of MOSAIC"/>
</p>

### Why This Clinical Setup Is Difficult

Real hospital and wearable records combine five obstacles at once:
1. **Zero target observations at test time.** Unlike forecasting or gap imputation, the target sensor was never attached. All 288 points must be inferred across modalities.
2. **Mixed data types.** Continuous waveforms with distinct biological rhythms sit alongside static demographic, lab, questionnaire, and medication charts.
3. **Dual-level missingness.** Individual timestamps drop out irregularly inside recorded streams, and whole sensors can be unattached for an entire 24-hour window.
4. **Up to 12-fold clock mismatch.** On MIMIC-IV, nurses chart routine vitals once per hour ($T_m = 24$) while the target ABP waveform runs at five-minute resolution ($T = 288$).
5. **One-to-many physiology.** Many 24-hour blood pressure or glucose trajectories can match the same routine vitals and chart summary, so deterministic regression flattens clinically meaningful swings.

Existing conditional generators are built around single-modal inputs without dedicated irregularity handling (Figure 1A). When a single-stage denoiser is forced to impute gappy irregular streams, align mismatched clocks, fuse static patient charts, and denoise a 288-step waveform under one loss, training stalls: across six ICU tasks on MIMIC-III and MIMIC-IV, the strongest of six recent conditional baselines reaches only **0.510 to 0.566 AUROC**, barely above 0.500 random guessing. MOSAIC splits condition representation (Stage I) from flow-matching synthesis (Stage II, Figure 1B).

---

## Visual Results

### 1. Qualitative 24-Hour Glucose Stratification on AI-READI

Averaging held-out 24-hour CGM traces ($N_{\text{eval}} = 2{,}613$) by clinical diabetes stage (`study_group`, which is strictly withheld from all models at training and inference) tests whether generated waveforms preserve real physiological disease ordering and diurnal meal swings:

<p align="center">
  <img src="assets/fig3_cgm_classes.png" width="96%" alt="AI-READI 24h CGM class-averaged profiles"/>
</p>

Real CGM spans **52 mg/dL** across the four clinical stages (`Healthy` $\to$ `Pre-diabetes` $\to$ `Oral-Med. T2D` $\to$ `Insulin-Dep. T2D`). Without ever seeing the diagnosis label or retrieving a real CGM prototype, MOSAIC preserves the exact four-stage ordering and retains a **47 mg/dL** spread, compared with **37 mg/dL** for Bridge.

### 2. Cross-Cohort Benchmark Gains and Dual Static Routing

<p align="center">
  <img src="assets/fig6_benchmark_overview.png" width="98%" alt="Cross-cohort benchmark gains and dual static routing ablation"/>
</p>

- **Panel A (Cross-Cohort Downstream Benchmark):** Across all six ICU tasks on MIMIC-III and MIMIC-IV, all six single-stage baselines cluster near the 0.50 random-chance threshold (`0.484` to `0.566` AUROC). MOSAIC lifts every task by **+0.046 to +0.161 AUROC**, with its largest margins on MIMIC-IV across the 12-fold hourly-to-five-minute resolution jump (`+0.161` on sepsis, `+0.142` on mortality, `+0.127` on heart failure).
- **Panel B (Dual Static Routing):** Routing static clinical tables through attention tokens alone (`0.501`) or AdaLN alone (`0.509`) stalls near chance on MIMIC-IV mortality, whereas combining both routes jumps by **+0.193** to `0.702` AUROC.

---

## Architecture and Iterative Tuning Takeaways

Collecting public clinical cohorts was straightforward; finding an architecture that did not stall near 0.50 AUROC on irregular hospital vitals took most of our engineering effort. Four rounds of failure and redesign produced MOSAIC:

<p align="center">
  <img src="assets/fig2_architecture.png" width="98%" alt="MOSAIC two-stage architecture"/>
</p>

1. **Stage I: Per-Modality Missingness-Aware Masked Autoencoders (`mosaic/stage1_mae.py`).** Each temporal stream $(c^{(m)}, o^{(m)})$ gets its own 3-layer Transformer autoencoder ($d = 128$, 4 heads), while static descriptors are withheld from Stage I and passed directly to Stage II. On top of natural hospital gaps, we hold out an extra $\rho = 0.30$ of genuinely observed points, mark both natural gaps and held-out slots with one shared learnable `[missing]` token, and compute $\mathcal{L}_{\mathrm{AE}}$ **strictly on the extra held-out observed steps** so natural dropouts never supply fake zero targets. Stage I encoders are then frozen.
2. **Cross-Attention Query Pooling and Missing-Modality Fallback (`mosaic/conditioning.py`).** For each observed stream $i$, four trainable queries $Q^{(i)}$ cross-attend to frozen latent states $H^{(i)}$ ($T_i = 24$ or $288$) to form 4 rate-free tokens $C^{(i)}$. When an entire modality $j$ is unrecorded ($o^{(j)} = \mathbf{0}$, *Missing? = Yes*), its autoencoder is bypassed in favor of a learned missing-modality token sequence $\tilde{C}^{(j)}$.
3. **Dual Token + AdaLN Static Injection (`mosaic/conditioning.py`, `mosaic/jit_backbone.py`).** Static descriptors and explicit missingness masks pass through a trainable static encoder (`MLP Encoder_s` on MIMIC; numeric MLP + categorical Transformer on AI-READI) into $C^{(s)}$, entering both as in-context attention tokens and as Adaptive Layer Normalization modulation inside combined conditions $C$.
4. **Invertible $18 \times 18$ Delay Grid and Clean-Prediction Flow Matching (`mosaic/delay_embedding.py`, `mosaic/flow_generator.py`).** Target series ($T = 288$) map via $\mathcal{D}$ into an $18 \times 18$ 2D image $\Phi$ (288 valid cells + 36 masked padding cells). A 4-layer patch-2 DiT/SiT backbone predicts clean images $\hat{\Phi}$ from $z_t$ under a mask-normalized velocity loss with logit-normal time sampling, integrates $z_0 \sim \mathcal{N}(0, I)$ over 50 Heun ODE steps conditioned on $C$, and unfolds $\mathcal{D}^{-1}(\hat{\Phi})$.

### Ablation Visuals: Replaying the Tuning Path

| Time-Series Conditioning Interface | Stage I Extra Mask Ratio Sensitivity |
| :---: | :---: |
| <img src="assets/fig4_ts_ablation.png" width="100%" alt="Time-series conditioning ablation"/> | <img src="assets/fig5_mask_sensitivity.png" width="100%" alt="Mask ratio sensitivity"/> |

- **Left:** Holding MOSAIC's dual static route and flow backbone fixed, skipping Stage I for direct channel in-painting collapses to or below 0.50 chance on ICU sepsis and mortality, while unpooled latents or a single pooled AdaLN vector lose 5 to 10 AUROC points compared with 4 learned cross-attention queries.
- **Right:** End-to-end performance remains stable across Stage I mask ratios $\rho \in \{0.0, 0.1, 0.3, 0.5, 0.7\}$, peaking consistently around $\rho = 0.30$.

---

## Quantitative Benchmark Summary

### Cohort Scale and Conditioning Setup

| Cohort | Train / Held-Out Windows ($N$) | Split Grouping | Conditioning Inputs ($C$) | Unmeasured Target ($X$, $T=288$) |
| :--- | :--- | :--- | :--- | :--- |
| **MIMIC-III** | `17,618` / `4,538` (`3,008` subjects) | 80/20 by patient (`subject_id`) | 3 vitals (`HR`, `RR`, `SpO2`, $T_m=288$) + 27-d static | 24h mean ABP (5-min) |
| **MIMIC-IV** | `20,264` / `5,066` | 80/20 by ICU stay | 3 hourly charted vitals ($T_m=24$, **12x gap**) + 27-d static | 24h mean ABP (5-min) |
| **AI-READI** | `12,124` / `2,613` | Held-out subject split | 4 wearables (`HR`, `Cal`, `Act`, `RR`, $T_m=288$) + 18 static | 24h CGM glucose (5-min) |

### Downstream Probe Results (5-Seed Mean AUROC / AUPRC)

A 3-block 1D-CNN classifier is trained strictly on **real** training waveforms and evaluated on **synthetic** held-out waveforms generated from $C$ alone (with all outcome labels excluded from $C$):

| Cohort & Task | Metric | Diffusion-TS | ImagenTime | TimeWeaver | WaveStitch | VerbalTS | Bridge | **MOSAIC** | Gain vs. Best Baseline | Real-Valid\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-III** Sepsis | AUROC | 0.566 | 0.513 | 0.510 | 0.525 | 0.515 | 0.505 | **0.677** | **+0.111** | 0.633 |
| **MIMIC-III** Sepsis | AUPRC | 0.360 | 0.316 | 0.315 | 0.324 | 0.321 | 0.311 | **0.494** | **+0.134** | 0.436 |
| **MIMIC-III** Heart failure | AUROC | 0.523 | 0.518 | 0.503 | 0.503 | 0.501 | 0.493 | **0.650** | **+0.127** | 0.650 |
| **MIMIC-III** Heart failure | AUPRC | 0.275 | 0.276 | 0.268 | 0.269 | 0.268 | 0.262 | **0.413** | **+0.137** | 0.408 |
| **MIMIC-III** Mortality | AUROC | 0.519 | 0.501 | 0.497 | 0.553 | 0.511 | 0.515 | **0.599** | **+0.046** | 0.658 |
| **MIMIC-III** Mortality | AUPRC | 0.181 | 0.174 | 0.173 | 0.205 | 0.180 | 0.190 | **0.249** | **+0.044** | 0.316 |
| **MIMIC-IV** Sepsis | AUROC | 0.531 | 0.520 | 0.504 | 0.495 | 0.527 | 0.498 | **0.692** | **+0.161** | 0.657 |
| **MIMIC-IV** Sepsis | AUPRC | 0.175 | 0.177 | 0.160 | 0.162 | 0.168 | 0.154 | **0.286** | **+0.109** | 0.260 |
| **MIMIC-IV** Heart failure | AUROC | 0.500 | 0.510 | 0.503 | 0.498 | 0.501 | 0.503 | **0.637** | **+0.127** | 0.596 |
| **MIMIC-IV** Heart failure | AUPRC | 0.258 | 0.267 | 0.259 | 0.260 | 0.258 | 0.259 | **0.364** | **+0.097** | 0.330 |
| **MIMIC-IV** Mortality | AUROC | 0.504 | 0.560 | 0.519 | 0.535 | 0.506 | 0.484 | **0.702** | **+0.142** | 0.656 |
| **MIMIC-IV** Mortality | AUPRC | 0.118 | 0.138 | 0.117 | 0.130 | 0.116 | 0.110 | **0.236** | **+0.098** | 0.209 |
| **AI-READI** CGM only | AUROC | 0.502 | 0.519 | 0.656 | 0.604 | 0.546 | 0.715 | **0.771** | **+0.056** | 0.763 |
| **AI-READI** CGM only | AUPRC | 0.253 | 0.262 | 0.356 | 0.330 | 0.291 | 0.412 | **0.504** | **+0.092** | 0.477 |
| **AI-READI** CGM + labs | AUROC | 0.759 | 0.757 | 0.790 | 0.777 | 0.552 | 0.794 | **0.795** | **+0.001** | 0.796 |
| **AI-READI** CGM + labs | AUPRC | 0.469 | 0.466 | 0.514 | 0.500 | 0.298 | 0.525 | **0.533** | **+0.008** | 0.525 |

---

## Repository Structure

```text
COMP-690/
├── assets/                     # Visual figures and qualitative waveform dashboards
├── mosaic/
│   ├── delay_embedding.py      # Invertible 1D (T=288) <-> 2D (18x18) delay grid & valid mask
│   ├── stage1_mae.py           # Per-modality missingness-aware Transformer MAE & masked MSE
│   ├── conditioning.py         # Cross-attn query pooling, missing-sensor fallback, static encoders
│   ├── jit_backbone.py         # 2D patch-2 DiT/SiT backbone with 2D RoPE, SwiGLU, RMSNorm, AdaLN
│   ├── flow_generator.py       # Clean-prediction flow matching, EMA(0.999), 50-step Heun sampler
│   └── probe.py                # 1D-CNN & CGM+labs probes for de-leaked downstream evaluation
├── scripts/
│   └── demo_end_to_end.py      # Runnable synthetic smoke test (Stage I -> Stage II -> ODE -> Probe)
├── train_stage1.py             # CLI to pretrain Stage I per-modality masked autoencoders
├── train_stage2.py             # CLI to train Stage II MOSAIC flow-matching generator
├── evaluate_probe.py           # CLI to synthesize test traces and run 5-seed 1D-CNN probing
└── requirements.txt
```

---

## Quickstart

### 1. Install Minimal Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Self-Contained End-to-End Smoke Test

`scripts/demo_end_to_end.py` simulates a dual-resolution ICU benchmark slice (24 hourly vitals with irregular missing timestamps, wholly unattached `SpO2` sensors on 20% of windows, and a 27-d static clinical vector conditioning 288 five-minute blood pressure points) and verifies Stage I pretraining, Stage II flow matching, 50-step Heun ODE synthesis, and 1D-CNN probing in a few seconds on CPU or GPU:

```bash
python scripts/demo_end_to_end.py
```

### 3. Train and Evaluate on Prepared Clinical Window Bundles

Credentialed clinical datasets (MIMIC-III Waveform Matched Subset, MIMIC-IV on PhysioNet, and AI-READI on fairhub.io) cannot be redistributed in this repository. Once preprocessed into `.pt` split bundles with `target` `(N, 288, 1)`, `streams[m]` `(N, T_m, 1)`, `observed_masks[m]` `(N, T_m, 1)`, `static`, and `labels`:

```bash
# Stage I: Pretrain one masked autoencoder per temporal modality
for mod in hr rr spo2; do
  python train_stage1.py \
    --data data/mimic_iv_windows.pt \
    --modality "${mod}" \
    --max-missing 0.10 \
    --mask-ratio 0.30 \
    --epochs 1000 \
    --out "checkpoints/stage1_${mod}.pt"
done

# Stage II: Train MOSAIC flow-matching generator with frozen Stage I encoders
python train_stage2.py \
  --data data/mimic_iv_windows.pt \
  --cohort mimic \
  --modalities hr rr spo2 \
  --stage1-ckpts hr=checkpoints/stage1_hr.pt rr=checkpoints/stage1_rr.pt spo2=checkpoints/stage1_spo2.pt \
  --ts-cond-mode cross_attn \
  --static-mode tokens_adaln \
  --epochs 1000 \
  --out checkpoints/mosaic_stage2_ema.pt

# Downstream Evaluation: 50-step Heun synthesis + 5-seed train-on-real / test-on-synthetic probe
python evaluate_probe.py \
  --data data/mimic_iv_windows.pt \
  --ckpt checkpoints/mosaic_stage2_ema.pt \
  --label-key sepsis \
  --num-classes 2
```
