# Cartesian $O(3)$-Equivariant Vector-Scalar & 4-Head Multi-Fidelity MLIP (`B3LYP` / `PBE+vdW` / `wB97X` / `CCSD(T)/CBS`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bartekmate/BP-DL-Nagyhazi/blob/main/milestone_2_multifidelity_notebook.ipynb)

**Course:** Deep Learning a gyakorlatban Python és LUA alapon (`BMEVITMAV45`) — Budapest University of Technology and Economics (BME VIK)

**Project Title (EN):** *Cartesian O(3)-Equivariant Vector-Scalar Message Passing Neural Network for Quantum-Chemical Potential Energy Surfaces*  

**Project Title (HU):** *Valós térbeli O(3)-ekvivariáns vektor-skalár "message-passing" neurális hálózat ab initio potenciálisenergia-felületek közelítésére*

This project has been finalized, and is submitted for an offered grade ("Megajánlott jegyért") 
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
| **1. Literature Review & Quantum-Chemical Theory** | — | X | — |
| **2. Data Acquisition, Cleaning & Equivariant Graph Preprocessing** | X | X | X |
| **3. Neural Network Architecture & Training Pipeline** | X | X | X |
| **4. Hyperparameter Optimization, Evaluation & Testing** | X | X | X |
| **5. Interactive 3D Visualization / Interface Integration** | — | — | X |

---

## 2. Project Overview, Quickstart and Notes

Approximating *ab initio* Quantum-Chemical Potential Energy Surfaces (PES) with Machine Learning Interatomic Potentials (MLIPs) accelerates energy and force prediction by five to seven orders of magnitude while preserving exact physical symmetries ($E(3)$ energy invariance, full $O(3)$ rotation/reflection force equivariance, $S_N$ permutation invariance, and size extensivity).

In this project, we have implemented a **pure-PyTorch Cartesian $O(3)$-Equivariant Vector-Scalar GNN (PaiNN-inspired)** MLIP from scratch, and evaluated its performance.

The contents of the notebook are *(0-indexed cell numbers)*:

| Section | Purpose | Cell(s) | Execution |
|---|---|---:|---|
| 1. Theoretical foundations | Physical background, symmetries and network architecture | 2–6 | Read only |
| 2. Environment configuration | Imports, package installation, random seeds and GPU configuration | 8 | Required |
| 3. Dataset acquisition | Download and load QM9 dataset | 10 | Required |
| 4. Exploratory data analysis | Molecular composition, atom counts and energy distributions | 12 | Visualization |
| 5. Data preprocessing | Data splitting, OLS Atomref removal and target standardization | 14 | Required |
| 6. Geometric feature engineering | Gaussian RBF, cosine cutoff and geometric representations | 16 | Required |
| 7. DataLoader construction | Dataset class, sparse graph batching and atom-budget sampler | 18 | Required |
| 8. Pipeline verification | DataLoader checks and O(3)/SO(3) geometric symmetry validation | 20 | Verification |
| 9. Neural network architecture | Define Cartesian O(3)-equivariant vector–scalar GNN | 22 | Required |
| 10. Model training | Single-head QM9 training, optimization and checkpointing | 24 | Essential – Learning |
| 11. Model evaluation | Test-set evaluation, error diagnostics, plots and force differentiability | 26 | Evaluation / Visualization |
| 11.1 Model exportation | Export trained model parameters and metadata | 28 | Essential – Export |
| 12. OOD test: MD17 aspirin | Zero-shot generalization and force-alignment evaluation | 30 | Optional – Validation |
| 12.1 Interpretation | Scientific interpretation of aspirin results | — | Read only |
| 13. OOD test: ISO17 | Fixed-size non-equilibrium isomer generalization | 33 | Optional – Validation |
| 13.1 Interpretation | ISO17 results and conclusions | — | Read only |
| 14. OOD test: MD17 | Generalization across molecular sizes and rigidity | 36 | Optional – Validation |
| 14.1 Interpretation | MD17 extrapolation results | — | Read only |
| 15. OOD test: COMP6 | Tripeptide/macromolecular generalization | 39 | Optional – Validation |
| 15.1 Interpretation | COMP6 results and conclusions | — | Read only |
| 16. Milestone 2 summary | Overall architecture, results and scientific conclusions | 41 | Read only |

The notebook can be divided into four execution stages *(0-indexed cell numbers)*:

| Stage | Cells | Objective |
|---|---|---|
| A. Data preparation | 8, 10, 12, 14, 16, 18 | Initialize environment, acquire QM9, preprocess data and construct graph representations |
| B. Model development and learning | 20, 22, 24 | Verify geometry, define the network and train the neural network |
| C. Evaluation and exportation | 26, 28 | Evaluate test performance, generate diagnostic plots and export trained weights |
| D. Generalization and validation | 30, 33, 36, 39 | Test the trained model on MD17, ISO17 and COMP6 datasets |

For training and obtaining an exported model, execute the following cells:

```text
8 → 10 → 12 → 14 → 16 → 18 → 20 → 22 → 24 → 26 → 28
```
For additional out-of-distribution (OOD) validation, execute the following cells:

```text
30 → 33 → 36 → 39
```

While the central focus of the project remained the implementation and evaluation of the original equivariant MLIP (Section 16.3), the project progressed through four successive generations, ultimately resulting in a unified four-head, FiLM-conditioned multi-fidelity force field covering three DFT functionals (B3LYP, PBE+vdW, and $\omega$B97X) and coupled-cluster-level energies ($\mathrm{CCSD(T)/CBS}$).

We further explored its capabilities through a synchronized $2\times2$ real-time 3D molecular dynamics simulator and a two-stage multi-fidelity drug conformer screening workflow throughout Sections 17–35. These extensions were not part of the original project objective, and were undertaken as additional developments to explore the limits, versatility, and broader applicability of our initial architecture. For running instructions concerning multi-fidelity models, see `Section 5`.

### Key Architectural & Engineering Highlights

- **Coupled Vector–Scalar Equivariant Message Passing:** Combines invariant scalar ($128$) and $O(3)$-equivariant vector ($128\times3$) channels to capture 3-body angles and multi-hop 4-body dihedrals with $\mathcal{O}(N\bar{k})$ complexity.
- **Smooth PES and Coordination Normalization:** Uses bias-free radial filters, 32 Gaussian RBFs, a cosine cutoff at $5.0$ Å, degree normalization, multi-layer readouts, and per-element calibration to ensure smooth energies and continuous forces.
- **Leak-Free OLS Atomref Baseline:** Removes stoichiometric energy contributions using training-split-only `float64` OLS, reducing QM9 $U_0$ standard deviation from $1085.8$ eV to $1.10$ eV before residual standardization.
- **FiLM-Conditioned Multi-Fidelity Learning:** Applies zero-initialized, per-layer FiLM modulation to invariant scalar features, enabling three fidelity heads (`ANI-1x`) to share an $O(3)$-equivariant backbone.
- **Frozen-Backbone CCSD(T)/CBS Transfer:** Adds a fourth FiLM-conditioned head trained on CCSD(T)/CBS data while keeping the shared backbone and first three heads bit-for-bit frozen.
- **Interactive 2×2 Molecular Dynamics Simulator (Section 33):** Integrates all four heads with ASE NVE/NVT dynamics and synchronized, camera-linked `py3Dmol` visualizations, supporting built-in molecular presets and custom RDKit SMILES inputs.
- **Two-Stage Multi-Fidelity Conformer Screening (Section 34):** Generates conformers using RDKit ETKDGv3, optimizes them with ASE BFGS using the $\omega$B97X head, and rapidly re-scores optimized minima using the CCSD(T)/CBS head.

---

## 3. Performance

### 3.1 QM9 Benchmark

Dataset split: 104,664 training, 13,083 validation, and 13,084 test molecules.

| Model | Parameters | Test MAE | Test RMSE | R² |
|---|---:|---:|---:|---:|
| OLS stoichiometric baseline | 5 | 867.95 meV | — | — |
| Single-head equivariant GNN | 809,572 | **7.79 meV** | **26.38 meV** | **0.99942** |
| 3-head multi-fidelity GNN (Head 0) | 876,204 | 13.04 meV | — | — |
| FiLM 3-head multi-fidelity GNN (Head 0) | 879,276 | **11.73 meV** | — | — |
| 4-head CCSD(T)/CBS GNN (Head 0) | 913,616 | **11.73 meV** | — | — |

The single-head model achieves a test MAE of 7.79 meV, approximately 111 times lower than the OLS baseline.

### 3.2 Multi-Fidelity DFT Benchmark

The following table compares the single-head QM9 model, the 3-head multi-fidelity model, and the FiLM model. Energy errors are in meV and force errors in eV/Å.

| Benchmark | Regime | Energy MAE: QM9 → MF → FiLM | Force MAE: QM9 → MF → FiLM |
|---|---|---:|---:|
| QM9 test | In-distribution | 7.79 → 13.04 → **11.73** | — |
| MD17 Ethanol | In-distribution* | 150.8 → 8.7 → **6.9** | 0.910 → 0.021 → **0.016** |
| MD17 Malonaldehyde | In-distribution* | 212.6 → 12.5 → **10.9** | 0.959 → 0.034 → **0.028** |
| MD17 Toluene | In-distribution* | 213.1 → 7.1 → **5.6** | 0.878 → 0.020 → **0.013** |
| MD17 Uracil | In-distribution* | 256.9 → 10.0 → **5.9** | 1.106 → 0.031 → **0.019** |
| ISO17 | OOD | 369.7 → 70.8 → **61.4** | 1.009 → 0.073 → **0.062** |
| MD17 Salicylic Acid | OOD | 251.6 → 87.5 → **54.6** | 0.987 → 0.230 → **0.169** |
| MD17 Aspirin | OOD | 303.6 → 102.1 → **84.3** | 1.035 → 0.229 → **0.170** |
| MD17 Azobenzene | OOD | 337.9 → 173.6 → **124.9** | 1.091 → 0.404 → **0.269** |
| COMP6 Tripeptides | OOD | 727.6 → 144.5 → **57.4** | 1.034 → 0.169 → **0.109** |

*For the four small MD17 molecules, the multi-fidelity and FiLM models are evaluated on held-out trajectory frames, while the QM9 model is evaluated zero-shot. The evaluation frames are therefore not identical.*

The larger OOD molecules (Salicylic Acid, Aspirin, Azobenzene, and COMP6 tripeptides) were not present in the training data. Their results demonstrate the improvement obtained through multi-fidelity training.

### 3.3 CCSD(T)/CBS Extension

The fourth prediction head is trained on CCSD(T)/CBS-level data.

**Held-out ANI-1x CCSD(T)/CBS test set**

- 3,766 test conformations from 82 formula groups.
- Energy MAE: **87.13 meV**
- Energy RMSE: **137.67 meV**
- R²: **0.99598**

**Zero-shot Aspirin CCSD test**

The Aspirin test contains 300 configurations and 21 atoms. The molecule was not included in any training stage.

| Active head | Energy MAE (meV) | Pearson r | Force MAE (eV/Å) | Force cosine similarity |
|---|---:|---:|---:|---:|
| Head 0: B3LYP | 254.46 | 0.4444 | 0.9082 | 0.4509 |
| Head 1: PBE+vdW | 114.20 | 0.8806 | 0.2857 | 0.9299 |
| Head 2: ωB97X | 119.43 | 0.8969 | **0.2022** | **0.9610** |
| Head 3: CCSD(T)/CBS | **109.78** | **0.8995** | 0.2756 | 0.9271 |

### 3.4 Molecular Dynamics Validation

The models were tested in interactive ASE molecular dynamics simulations using a synchronized 2×2 py3Dmol viewer.

**Nicotine: NVT, 700 K, 480 steps**

The equilibrium-only Head 0 model became unstable, reaching a mean temperature of 31,104.9 K. The force-trained heads maintained stable molecular dynamics:

| Head | Mean temperature | Total energy standard deviation |
|---|---:|---:|
| Head 1: PBE+vdW | 596.9 K | 26.09 meV/atom |
| Head 2: ωB97X | 643.7 K | 31.72 meV/atom |
| Head 3: CCSD(T)/CBS | 609.3 K | 25.60 meV/atom |

**Additional interactive tests**

- **Aspirin (NVE, 300 K):** Head 0 showed energy drift and bond dissociation. Heads 1–3 maintained stable energy conservation.
- **Fluoxetine (NVT, 150 K):** Head 0 became unstable, while Heads 1–3 maintained the molecular structure.

### 3.5 Drug Conformer Screening: Metoprolol

A two-stage screening workflow was tested on 100 ETKDGv3 conformers of Metoprolol (44 atoms, 19 heavy atoms).

1. **Geometry optimization:** Head 2 (ωB97X) relaxed all 100 conformers. All converged below 0.05 eV/Å in 218.77 seconds.
2. **Energy re-ranking:** Head 3 (CCSD(T)/CBS) evaluated all 100 optimized conformers in 772.3 ms.

**Ranking agreement:**
- Pearson correlation: **0.9016**
- Spearman correlation: **0.8759**
- Top-6 overlap: **6/6**
- Top-20 overlap: **14/20**

The workflow reduces 100 initial conformers to a shortlist of three candidates for subsequent ab initio and solvation calculations.

---

## 4. Repository File Structure

| File Name | Description |
| :--- | :--- |
| `MLIP_project_notebook.ipynb` | **Main Complete Jupyter Notebook (Sections 1–35).** Self-contained theory, deterministic IEEE `float32` setup, automated QM9/MD17/ISO17/COMP6/ANI-1x pipelines, Single-Head QM9 $\to$ 3-Head MF $\to$ FiLM + ANI-1x $\to$ 4-Head CCSD(T)/CBS progression, shared interactive `[L] Load / [T] Train` checkpointing, local browser `.pt` downloads, 12 numbered publication figures (including the 4-generation visual synthesis in Section 32) plus the live 4-head MD diagnostic plot, the synchronized 2×2 Live 3D Neural MD simulator (Section 33), the `Head 2` $\to$ `Head 3` Metoprolol 100-conformer screening workflow (Section 34), and the final theoretical synthesis, physical limitations & consolidated references chapter (Section 35). |
| `pretrained_models/1_equivariant_mlip.pt` | Pretrained Single-Head QM9 model bundle (`7.79 meV` Test MAE, `3.12 MB`). |
| `pretrained_models/2_multifidelity_equivariant_mlip.pt` | Pretrained 3-Head Multi-Fidelity bundle (`3.39 MB`). |
| `pretrained_models/3_film_multifidelity_mlip.pt` | Pretrained `FiLM` 3-Head Multi-Fidelity bundle (`3.40 MB`). |
| `pretrained_models/4_ccsd_4head_mlip.pt` | Pretrained 4-Head Gold-Standard `CCSD(T)/CBS` bundle (`3.53 MB`, includes all 4 fidelity normalization tables). |
| `MLIP_project_report_végleges_megajánlott_jegyért.pdf` | **Academic Project Report.** Formatted in two-column IEEE academic style. |
| `MLIP_project_generative_AI_statement.pdf` | **Statement about the use of generative AI** As specified by the course requirements|
| `README.md` | **Repository Documentation.** Team details, architecture, verified results, and reproduction instructions (this document). |

---

## 5. Software Environment & Execution Instructions

### Option A: 1-Click Execution in Google Colab (Recommended — L4 / T4 GPU)
1. Click the **`Open in Colab`** badge at the top and select a GPU runtime (**L4** recommended for fresh training; **T4** works for pretrained evaluation, live 3D MD, and conformer screening).
2. *(Optional shortcut for pretrained `.pt` checkpoints)*: Opening directly via the Colab badge loads only the `.ipynb` file into `/content/`. To avoid manually uploading the four `.pt` bundles from `pretrained_models/` when prompted, either upload `1_equivariant_mlip.pt`–`4_ccsd_4head_mlip.pt` to `/content/` beforehand or clone the repository in a scratch cell:
   ```bash
   !git clone https://github.com/bartekmate/BP-DL-Nagyhazi.git && cp BP-DL-Nagyhazi/pretrained_models/*.pt .
   ```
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
jupyter notebook "milestone_2_multifidelity_notebook.ipynb"
```

*(When running locally from the cloned repository, copy `pretrained_models/*.pt` into the repository root directory before choosing `[L] Load`, or enter `pretrained_models/<filename>.pt` at the interactive prompt.)*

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
