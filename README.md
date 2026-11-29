# Cartesian $O(3)$-Equivariant Vector-Scalar & 4-Head Multi-Fidelity MLIP (`B3LYP` / `PBE+vdW` / `wB97X` / `CCSD(T)/CBS`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bartekmate/BP-DL-Nagyhazi/blob/main/milestone_2_multifidelity_notebook_final_clean_v8.ipynb)

**Course:** Deep Learning (`BMEVIMIAD04`) — Budapest University of Technology and Economics (BME VIK)  
**Project Title (EN):** *Cartesian SO(3)-Equivariant Vector-Scalar Message Passing Neural Network for Quantum-Chemical Potential Energy Surfaces*  
**Project Title (HU):** *Valós térbeli SO(3)-ekvivariáns vektor-skalár "message-passing" neurális hálózat ab initio potenciálisenergia-felületek közelítésére*

---

## 1. Team Information 

| Team Name | **VisszafeléPropagálók** |
| :--- | :--- |
| **Member 1** | `Árgyelán Zsolt` — Neptun Code: `LKU627` |
| **Member 2** | `Bartek Máté` — Neptun Code: `ECIP4D` |
| **Member 3** | `Renczes Olivér` — Neptun Code: `A6JOD4` |

In accordance with the course rules, we divided up the tasks using the following table:

| Task Area | Member 1 (`Árgyelán Zsolt`) | Member 2 (`Bartek Máté`) | Member 3 (`Renczes Olivér`) |
| :--- | :---: | :---: | :---: |
| **1. Literature Review & Quantum-Chemical Theory** | — | X | X |
| **2. Data Acquisition, Cleaning & Equivariant Graph Preprocessing** | X | X | X |
| **3. Neural Network Architecture & Training Pipeline** | X | X | X |
| **4. Hyperparameter Optimization, Evaluation & Testing** | X | X | X |
| **5. Interactive 3D Visualization / Interface Integration** | — | — | X |

---

## 2. Project Overview and Notes

Approximating *ab initio* Quantum-Chemical Potential Energy Surfaces (PES) with Machine Learning Interatomic Potentials (MLIPs) accelerates energy and force prediction by five to seven orders of magnitude while preserving exact physical symmetries ($E(3)$ energy invariance, full $O(3)$ rotation/reflection force equivariance, $S_N$ permutation invariance, and size extensivity).

In this project, we have implemented a **pure-PyTorch Cartesian $O(3)$-Equivariant Vector-Scalar GNN (PaiNN-inspired)** MLIP from scratch, and evaluated its performance.

While the central focus of the project remained the implementation and evaluation of the original equivariant MLIP. the project progressed, we extended the initial implementation through four successive generations, ultimately developing a unified four-head, FiLM-conditioned multi-fidelity force field covering three DFT functionals (B3LYP, PBE+vdW, and (\omega)B97X) and Coupled-Cluster-level energies ((\mathrm{CCSD(T)/CBS})). We further explored its capabilities through a synchronized 2×2 real-time 3D molecular dynamics simulator and a two-stage multi-fidelity drug conformer screening workflow.

Importantly, these extensions were not part of the original project objective. They were undertaken as additional developments to explore the scalability, versatility, and broader applicability of our initial architecture. 


### Key Architectural & Engineering Highlights

- **Coupled Vector–Scalar Equivariant Message Passing:** Each atom maintains invariant scalar channels ($\mathbf{s}_i \in \mathbb{R}^{128}$) and $O(3)$-equivariant 3D Cartesian polar-vector channels ($\vec{\mathbf{v}}_i \in \mathbb{R}^{128 \times 3}$). Contracting channel-projected vectors via $\langle \mathbf{U}\vec{\mathbf{v}}_i, \mathbf{V}\vec{\mathbf{v}}_i \rangle_{\mathbb{R}^3}$ resolves 3-body bond angles ($\cos\theta_{jik}$ at message-passing layer $t = 1$) and multi-hop 4-body dihedral cosines (layers $t \geq 2$) with strictly linear $\mathcal{O}(N\bar{k})$ edge complexity.
- **Exact $C^1$ PES Cutoff Continuity ($C^0$ Conservative Forces) & Coordination Normalization:** Uses **bias-free radial filter projections** (`bias=False`) modulated by $K = 32$ trainable physical-range Gaussian RBFs on $[0.70, 5.00]\text{ Å}$ with a Behler–Parrinello cosine cutoff envelope (guaranteeing $C^1$-smooth energies and $C^0$-continuous conservative forces across $r_c = 5.0\text{ Å}$), $1/\sqrt{\bar{k}}$ ($\bar{k} = 16$) degree normalization, multi-scale layerwise readouts across all $L = 4$ blocks, and per-element affine calibration.
- **Leak-Free `float64` Empirical OLS Baseline (`Atomref`) Removal & Standardization:** Fitting a zero-intercept Ordinary Least Squares stoichiometric model strictly on each training split via `torch.linalg.lstsq` compresses the QM9 $U_0$ ($E_{\mathrm{BO}} + E_{\mathrm{ZPVE}}$) target standard deviation from **$1,085.8\text{ eV} \to 1.10\text{ eV}$** ($\sim 1,000\times$ standard-deviation reduction; $\sim 10^6\times$ variance reduction; OLS baseline MAE = `867.95 meV`). Each fidelity head predicts a strictly atomwise-additive standardized residual $\hat{y}_{\mathrm{std}}^{(m)}$ unstandardized via $\hat{\Delta E}^{(m)} = \sigma_{\mathrm{res}}^{(m)} \hat{y}_{\mathrm{std}}^{(m)} + \mu_{\mathrm{res}}^{(m)}$ (note: the small per-molecule constant $\mu_{\mathrm{res}}^{(m)}$, e.g. `+2.8 meV` on QM9, cancels identically in forces $-\nabla_{\mathbf{R}}\hat{E}^{(m)}$ and relative conformational energies).
- **Per-Layer Zero-Initialized Residual `FiLM` Conditioning (3-Head `FiLM` + `ANI-1x`):** Modulates *only* rotation/reflection-invariant scalar features $\mathbf{s}_i^{(t)} \leftarrow (1 + \Delta\boldsymbol{\gamma}_m^{(t)}) \odot \mathbf{s}_i^{(t)} + \boldsymbol{\beta}_m^{(t)}$ per fidelity $m$ across message-passing layers $t \in \{1, \dots, L\}$ inside the shared backbone (`+3,072` `FiLM` parameters over the `876,204`-parameter 3-head model $\to$ `879,276` total parameters, with `776,256` shared backbone parameters = `88.3%`), preserving exact $O(3)$ equivariance while letting a single shared representation adapt cleanly to different quantum-chemical levels of theory.
- **Frozen-Backbone Gold-Standard `CCSD(T)/CBS` Transfer (`4-Head CCSD(T)`, `913,616` total params):** Adds `FiLM[3]` + `Head 3` (`+34,340` params on top of `879,276`) trained on `ANI-1x` `ccsd(t)_cbs.energy` (`DLPNO-CCSD(T)*/CBS`) conformations partitioned via an `80/10/10` stoichiometry-group split (formulas in `ccsd_test_ds` are strictly unseen during `Head 3` `CCSD(T)` training) while keeping the shared backbone and `Heads 0–2` **bit-for-bit frozen (`0.00e+00` drift)** — transferring smooth DFT forces zero-shot into Coupled-Cluster energies.
- **Interactive 2×2 Linked Live 3D Molecular Dynamics (Section 33):** Plugs all 4 heads into **ASE** (`VelocityVerlet` NVE & `Langevin` NVT attaching `ase.constraints.FixCom()` *before* velocity initialization with `fixcm=False` for consistent $3N - 3$ canonical degrees of freedom from $t = 0$, shared `Head 2` pre-relaxation, and clipped axis diagnostics) and renders all 4 heads simultaneously in a camera-linked 2×2 `py3Dmol` 3D grid across 14 built-in presets (MD17, COMP6 Tripeptides, Caffeine, Ibuprofen, Paracetamol, Dopamine, Nicotine, Glucose) plus custom `H/C/N/O/F` **SMILES** strings via RDKit (`H, C, N, O` supervised across all 4 heads; `F` supported via QM9 `Head 0` and zero-shot shared-backbone transfer on `Heads 1–3`).
- **Two-Stage Multi-Fidelity Drug Conformer Screening Funnel (Section 34):** Generates diverse 3D trial conformers with single-threaded deterministic RDKit `ETKDGv3`, relaxes every candidate via ASE `BFGS` (`fmax < 0.05 eV/Å`, `MAX_OPT_STEPS = 500`) using force-calibrated **`Head 2` ($\omega\text{B97X}$)**, and re-scores all relaxed minima in milliseconds with **`Head 3` (`CCSD(T)/CBS`)** under pure `torch.no_grad()` inference (with an automatic zero-shot Fluorine notice if fluorinated SMILES are supplied).

---

## 3. Results Summary

* Technical notes: *
*All held-out test metrics, OOD benchmarks, Nicotine `NVT` MD, and Metoprolol 100-conformer screening results below were produced under strict deterministic CUDA execution (`torch.use_deterministic_algorithms(True)`) with exact IEEE `float32` precision (`allow_tf32 = False`) and are directly reproduced in `[L]` Load mode. Historical training-epoch milestones (e.g., `7.52 meV` Val at Ep 189, `12.67 meV` Stage-1/2 Val, `FiLM` Ep 255/275, `CCSD(T)` `120.92 meV` Val at Ep 198/223) and the two additional interactive Section 33.2 MD runs (Aspirin `NVE`, Fluoxetine `NVT`) were recorded during the original `[T]` training and interactive sessions.*

### 3.1 In-Distribution QM9 Benchmark (`104,664` Train / `13,083` Val / `13,084` Test)
| Model | Parameters | Held-Out Test MAE | Test RMSE | $R^2$ | vs. OLS Baseline (`867.95 meV`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Empirical OLS Stoichiometric Baseline | `5` | `867.95 meV` | — | — | `1.0x` |
| **Single-Head `EquivariantVectorScalarGNN`** | `809,572` | **`7.79 meV`** | **`26.38 meV`** | **`0.99942`** | **`111.4x` better** *(5.6× below 43.36 meV chem. acc.)* |
| **3-Head `MultiFidelityEquivariantGNN` (Head 0)** | `876,204` | **`13.04 meV`** | — | — | **`66.6x` better** *(3.3× below chem. acc.)* |
| **`FiLM` 3-Head Multi-Fidelity GNN (Head 0)** | `879,276` | **`11.73 meV`** | — | — | **`74.0x` better** *(3.7× below chem. acc.)* |
| **4-Head `CCSD(T)/CBS` Multi-Fidelity GNN (Head 0)** | `913,616` | **`11.73 meV`** | — | — | **Bit-for-bit identical (`0.00e+00` drift)** |

### 3.2 Full DFT Progression (`Single-Head QM9` $\to$ `3-Head MF` $\to$ `FiLM + ANI-1x`)
All large-molecule OOD benchmarks (`Salicylic Acid` 10 heavy, `Aspirin` 13 heavy, `Azobenzene` 14 heavy, and `COMP6 Tripeptides` 41–66 atoms) are **100% unseen across all stages and heads** (every training geometry strictly satisfies $N_{\mathrm{heavy}} \le 9$). For `ISO17 test_other.db` ($N_{\mathrm{heavy}} = 9$), all $500\text{ K}$ PBE+vdW trajectories and forces are **100% unseen**, though because ISO17's 129 $\text{C}_7\text{O}_2\text{H}_{10}$ isomers were originally drawn from QM9 and QM9 was split randomly `80/10/10`, $\sim 80\%$ of those 26 isomers had their $0\text{ K}$ B3LYP equilibrium structures in QM9 `train_idx` (`Head 0`); similarly, the 4 small MD17 molecules ($N_{\mathrm{heavy}} \le 8$) sit inside QM9's $0\text{ K}$ equilibrium space while their $500\text{ K}$ PBE+vdW trajectories are unseen by `Single-Head QM9`. *Note on MD17 evaluation windows: for the 3 large OOD molecules (`Salicylic Acid`, `Aspirin` [`303.6 meV / 1.035 eV/Å`], `Azobenzene`), all three generations are evaluated on the exact same `150` frames (`[0%–100%]`, Section 14; Section 12's separate `300`-frame Aspirin stress test yields `296.83 meV / 1.0392 eV/Å`). For the 4 small MD17 molecules (`Ethanol`, `Malonaldehyde`, `Toluene`, `Uracil`), `Single-Head QM9` uses `150` frames across `[0%–100%]` (zero-shot) whereas `3-Head MF` and `FiLM` trained on chronological `[0%–80%]` and are evaluated in-distribution on `150` frames from the held-out `[90%–100%]` block (so their frames are not a 1-to-1 match with `Single-Head QM9`).*

| Benchmark (Regime) | Head | $\Delta E$ MAE [meV] *(QM9 $\to$ `3-Head MF` $\to$ `FiLM`)* | Force MAE [eV/Å] *(QM9 $\to$ `3-Head MF` $\to$ `FiLM`)* | Force Cos Sim *(`3-Head MF` $\to$ `FiLM`)* |
| :--- | :---: | :---: | :---: | :---: |
| **QM9 Held-Out Test** *(In-Dist., B3LYP)* | `H0` | `7.79` $\to$ `13.04` $\to$ **`11.73`** | N/A ($0\text{ K}$ min.) | N/A |
| **MD17 Ethanol** *(QM9 ZS $\to$ ID 90–100%)* | `H1` | `150.8` $\to$ `8.7` $\to$ **`6.9`** | `0.910` $\to$ `0.021` $\to$ **`0.016`** | `0.999` $\to$ **`1.000`** |
| **MD17 Malonaldehyde** *(QM9 ZS $\to$ ID 90–100%)* | `H1` | `212.6` $\to$ `12.5` $\to$ **`10.9`** | `0.959` $\to$ `0.034` $\to$ **`0.028`** | `0.998` $\to$ **`0.999`** |
| **MD17 Toluene** *(QM9 ZS $\to$ ID 90–100%)* | `H1` | `213.1` $\to$ `7.1` $\to$ **`5.6`** | `0.878` $\to$ `0.020` $\to$ **`0.013`** | `0.999` $\to$ **`1.000`** |
| **MD17 Uracil** *(QM9 ZS $\to$ ID 90–100%)* | `H1` | `256.9` $\to$ `10.0` $\to$ **`5.9`** | `1.106` $\to$ `0.031` $\to$ **`0.019`** | `0.999` $\to$ **`1.000`** |
| **ISO17 Unseen PBE Isomers** *(9 heavy, OOD)* | `H1` | `369.7` $\to$ `70.8` $\to$ **`61.4`** | `1.009` $\to$ `0.073` $\to$ **`0.062`** | `0.949` $\to$ **`0.951`** |
| **MD17 Salicylic Acid** *(10 heavy, OOD)* | `H1` | `251.6` $\to$ `87.5` $\to$ **`54.6`** | `0.987` $\to$ `0.230` $\to$ **`0.169`** | `0.934` $\to$ **`0.963`** |
| **MD17 Aspirin** *(13 heavy, OOD)* | `H1` | `303.6` $\to$ `102.1` $\to$ **`84.3`** | `1.035` $\to$ `0.229` $\to$ **`0.170`** | `0.931` $\to$ **`0.963`** |
| **MD17 Azobenzene** *(14 heavy, OOD)* | `H1` | `337.9` $\to$ `173.6` $\to$ **`124.9`** | `1.091` $\to$ `0.404` $\to$ **`0.269`** | `0.864` $\to$ **`0.902`** |
| **COMP6 Tripeptides** *(41–66 atoms, OOD)* | `H2` | `727.6` $\to$ `144.5` $\to$ **`57.4`** | `1.034` $\to$ `0.169` $\to$ **`0.109`** | `0.953` $\to$ **`0.971`** |

### 3.3 Gold-Standard `CCSD(T)/CBS` Extension (Head 3)
- **Held-Out `ANI-1x CCSD(T)/CBS` (`DLPNO-CCSD(T)*/CBS`) Test Split (`3,766` conformations across `82` $\le 9$ heavy-atom formula groups unseen during `Head 3` `CCSD(T)` training):**  
  **Test Energy MAE = `87.13 meV`** | **RMSE = `137.67 meV`** | **$R^2 = 0.99598$** *(808 total `CCSD(T)` stoichiometry groups; `30,694` train / `3,927` val / `3,766` test = `38,387` total; Best Val MAE `120.92 meV` at Epoch 198 during `[T]` training; note that because the frozen backbone was pretrained on $\le 9$ heavy-atom DFT datasets, a subset of these stoichiometries was previously seen under DFT on `Heads 0–2`, motivating the strictly cross-stage unseen `Aspirin CCSD` test below)*.
- **Zero-Shot OOD `MD17 Aspirin CCSD` (`CCSD/cc-pVDZ`, `300` test frames, `21` atoms / `13` heavy atoms — 100% unseen across all stages & heads):**

| Active Head | Training Supervision | $\Delta E$ MAE [meV] | Pearson $r$ | Zero-Shot Force MAE [eV/Å] | Force Cosine Sim |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Head 0: B3LYP (QM9)** | Equilibrium Energy Only ($U_0$) | `254.46` | `0.4444` | `0.9082` | `0.4509` |
| **Head 1: PBE+vdW** | DFT Energy + Forces | `114.20` | `0.8806` | `0.2857` | `0.9299` |
| **Head 2: $\omega\text{B97X}$** | Hybrid-DFT Energy + Forces | `119.43` | `0.8969` | **`0.2022`** | **`0.9610`** |
| **Head 3: `CCSD(T)/CBS`** | **Coupled-Cluster Energy Only** | **`109.78`** | **`0.8995`** | `0.2756` | `0.9271` |

### 3.4 Live 3D Molecular Dynamics Validation (ASE + 2×2 Linked `py3Dmol`)
- **Saved Widget Snapshot in Section 33.2 — Zero-Shot Nicotine ($\text{C}_{10}\text{H}_{14}\text{N}_2$, `26` atoms / `12` heavy atoms, High-Temp `NVT` @ `700 K`, `480` steps, `FixCom` attached before velocity init):** Equilibrium-trained `Head 0` (zero off-equilibrium force labels) diverges (`Mean T = 31,104.9 K`, `E_tot std = 5,676.52 meV/atom`), whereas `Head 1` (`mean T = 596.9 K`, `E_tot std = 26.09 meV/atom`), `Head 2` (`643.7 K`, `31.72 meV/atom`), and **`Head 3 (CCSD(T))` (`609.3 K`, `25.60 meV/atom`)** maintain stable covalent dynamics at `18.6–19.7 ms/step` (`21.2 ms/step` on `H0`).
- **Additional Interactive Runs (Recorded in Interactive Section 33.2 Sessions):**
  - **Zero-Shot Aspirin (`21` atoms, Microcanonical `NVE` @ `300 K` — True Energy Conservation Test):** Equilibrium-trained `Head 0` drifted (`1.25 meV/atom`) and dissociated a `-COOH` hydrogen, whereas `Head 1` (`0.05 meV/atom`), `Head 2` (`0.07 meV/atom`), and **`Head 3 (CCSD(T))` (`0.06 meV/atom`)** remained flat and energy-conserving.
  - **Zero-Shot Fluoxetine / Prozac ($\text{C}_{17}\text{H}_{18}\text{F}_3\text{NO}$, `40` atoms, Canonical Langevin `NVT` @ `150 K`, `480` steps, `~16.4 ms/step`):** `Head 0` diverged immediately, while `Head 1` (`mean T = 134.0 K`), `Head 2` (`122.1 K`), and `Head 3` (`128.1 K`) preserved covalent topology (including $-\text{CF}_3$ bonds via zero-shot elemental transfer from QM9's `Head 0` backbone embedding, as `ANI-1x`/`MD17` contain strictly `H, C, N, O`; note that over a short `240 fs` startup window from a briefly pre-relaxed low-strain geometry [up to 20 BFGS steps on `Head 2`], `mean T` includes the initial $T_0 \to \frac{1}{2}T_0$ virial equipartition dip prior to full Langevin bath thermalization, and $E_{\mathrm{tot}}$ fluctuates naturally via canonical heat exchange).

### 3.5 Two-Stage Drug Conformer Screening Funnel (`Metoprolol`, 100 Candidates — Section 34)
- **Zero-Shot Target:** **Metoprolol** ($\text{C}_{15}\text{H}_{25}\text{NO}_3$, `44` atoms / `19` heavy atoms — $>2\times$ our $\le 9$ heavy-atom training ceiling; `9` rotatable bonds, $3^9 = 19,683$ theoretical staggered rotamers).
- **Speed & BFGS Convergence:** Relaxed all **100** `ETKDGv3` candidates with **`Head 2` ($\omega\text{B97X}$)** (`100/100` converged `< 0.05 eV/Å`, **mean `73.7` / max `500` BFGS steps**) in **`218.77 s`** (`~3.65 min`; `2.19 s`/conformer), then re-scored all 100 minima with **`Head 3` (`CCSD(T)/CBS`)** under pure `torch.no_grad()` energy-only inference in **`772.3 ms`** (`7.7 ms`/conformer).
- **Cross-Fidelity Ranking Agreement:** **Pearson $r = 0.9016$**, **Spearman $\rho = 0.8759$**, **mean-centered inter-head MAE = `35.60 meV` (`0.82 kcal/mol`)** *(minimum-anchored spread `51.20 meV` / `1.18 kcal/mol`, max `126.17 meV`, reflecting a `+38.99 meV` reference shift from anchoring `H2` to `Conf #81` vs. `H3` to `Conf #65`)*, and **perfect `6 / 6` Top-6 overlap** (`14 / 20` Top-20) — narrowing 100 candidates down to a top-3 shortlist (`#1 Conf #65`, `#2 Conf #92`, `#3 Conf #81`; `H3` prefers `#65` over `H2`'s `#81` by `27.3 meV` / `0.63 kcal/mol`) ready for final *ab initio* `CCSD(T)` + solvation confirmation *(note: `pruneRmsThresh=0.20` prunes before BFGS so relaxed conformers can occasionally converge to identical or enantiomeric minima [e.g., `#18`/`#61` within `0.08–0.23 meV`], and `argsort(argsort)` breaks exact ties arbitrarily—harmless here since all 100 `float64` energies are strictly distinct)*.

---

## 4. Repository File Structure

| File Name | Description |
| :--- | :--- |
| `milestone_2_multifidelity_notebook_final.ipynb` | **Main Complete Jupyter Notebook (Sections 1–35).** Self-contained theory, deterministic IEEE `float32` setup, automated QM9/MD17/ISO17/COMP6/ANI-1x pipelines, Single-Head QM9 $\to$ 3-Head MF $\to$ FiLM + ANI-1x $\to$ 4-Head CCSD(T)/CBS progression, shared interactive `[L] Load / [T] Train` checkpointing, local browser `.pt` downloads, 12 numbered publication figures (including the 4-generation visual synthesis in Section 32) plus the live 4-head MD diagnostic plot, the synchronized 2×2 Live 3D Neural MD simulator (Section 33), the `Head 2` $\to$ `Head 3` Metoprolol 100-conformer screening workflow (Section 34), and the final theoretical synthesis, physical limitations & consolidated references chapter (Section 35). |
| `pretrained_models/1_equivariant_mlip.pt` | Pretrained Single-Head QM9 model bundle (`7.79 meV` Test MAE, `3.12 MB`). |
| `pretrained_models/2_multifidelity_equivariant_mlip.pt` | Pretrained 3-Head Multi-Fidelity bundle (`3.39 MB`). |
| `pretrained_models/3_film_multifidelity_mlip.pt` | Pretrained `FiLM` 3-Head Multi-Fidelity bundle (`3.40 MB`). (work in progress) |
| `pretrained_models/4_ccsd_4head_mlip.pt` | Pretrained 4-Head Gold-Standard `CCSD(T)/CBS` bundle (`3.53 MB`, includes all 4 fidelity normalization tables). (work in progress)|
| `beszamolo.tex` / `beszamolo.pdf` | **Academic Project Report.** Formatted in two-column IEEE/NeurIPS academic style. (work in progress) |
| `README_.md` | **Repository Documentation.** Team details, architecture, verified results, and reproduction instructions. (this document)|

---

## 5. Software Environment & Execution Instructions

### Option A: 1-Click Execution in Google Colab (Recommended — L4 / T4 GPU)
1. Click the **`Open in Colab`** badge at the top and select a GPU runtime (**L4** recommended for fresh training; **T4** works for pretrained evaluation, live 3D MD, and conformer screening).
2. *(Optional shortcut for pretrained `.pt` checkpoints)*: Opening directly via the Colab badge loads only the `.ipynb` file into `/content/`. To avoid manually uploading the four `.pt` bundles when prompted, either upload `1_equivariant_mlip.pt`–`4_ccsd_4head_mlip.pt` to `/content/` beforehand or clone the repository in a scratch cell (`!git clone https://github.com/bartekmate/BP-DL-Nagyhazi.git && cp BP-DL-Nagyhazi/*.pt .`).
3. Select **Runtime $\rightarrow$ Run all**.
4. The notebook automatically installs `torch_geometric`, `ase`, `h5py`, `gdown`, `py3Dmol`, and `rdkit` if missing, configures strict deterministic CUDA execution (`torch.use_deterministic_algorithms(True)`, `allow_tf32 = False`) for exact IEEE `float32` reproducibility across T4/L4/A100 GPUs, and prompts you at each model stage:
   - Enter **`L`** to load/upload a saved `.pt` bundle and **skip training**. *(Note: Sections 23 & 28 still stream `ani1x-release.h5` [`~5.2 GiB / 5.59 GB`] via `gdown` to construct the held-out validation/test splits; if Google Drive's public download quota is temporarily exceeded, place/mount `ani1x-release.h5` at `/content/drive/MyDrive/ani1x-release.h5` and the notebook will detect it automatically.)*
   - Enter **`T`** to train from scratch (automatically saves and triggers a local browser download of the `.pt` bundle when finished).
5. In **Section 33**, pick any molecule (or paste any `H/C/N/O/F` SMILES string) to watch all 4 heads animate side-by-side in a synchronized 2×2 3D viewer.
6. In **Section 34**, paste any drug SMILES string (default: Metoprolol, `100` conformers, `MAX_OPT_STEPS = 500`) to run the two-stage `Head 2` BFGS relaxation $\to$ `Head 3` `CCSD(T)/CBS` re-scoring funnel!

### Option B: Local Execution
Ensure Python $\ge 3.10$ is installed, then install dependencies and launch Jupyter:

```bash
pip install torch torch_geometric ase h5py gdown matplotlib numpy py3Dmol rdkit jupyter
jupyter notebook "milestone_2_multifidelity_notebook_final_clean_v8.ipynb"
```

---

## 6. Scientific References
1. Schütt, Unke & Gastegger, *Equivariant message passing for the prediction of tensorial properties and molecular spectra (PaiNN)*, ICML 2021.
2. Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018.
3. Ramakrishnan et al., *Quantum chemistry structures and properties of 134 kilo molecules (QM9)*, Scientific Data 2014.
4. Chmiela et al., *Machine learning of accurate energy-conserving molecular force fields (MD17)*, Science Advances 2017; *Towards exact molecular dynamics simulations with machine-learned force fields*, Nature Communications 2018.
5. Schütt et al., *SchNet: A continuous-filter convolutional neural network for modeling quantum interactions (ISO17)*, NeurIPS 2017; J. Chem. Phys. 2018.
6. Smith et al., *Less is more: Sampling chemical space with active learning (COMP6)*, J. Chem. Phys. 148, 241733 (2018); *Approaching coupled cluster accuracy with a general-purpose neural network potential through transfer learning (ANI-1ccx)*, Nature Communications 2019; *The ANI-1ccx and ANI-1x data sets*, Scientific Data 2020.
7. Hjorth Larsen et al., *The atomic simulation environment (ASE)*, J. Phys.: Condens. Matter 2017.
8. Batzner et al., *E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials (NequIP)*, Nature Communications 2022.
9. Batatia et al., *MACE: Higher order equivariant message passing neural networks for fast and accurate force fields*, NeurIPS 2022.
10. Devereux et al., *Extending the applicability of the ANI deep learning molecular potential to sulfur and halogens (ANI-2x)*, J. Chem. Theory Comput. 2020.
11. Riniker & Landrum, *Better informed distance geometry (ETKDG)*, JCIM 2015; Wang et al., *ETKDGv3*, JCIM 2020.
