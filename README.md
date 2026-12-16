<div align="center">

<img src="docs/assets/hero-banner.svg" alt="Anchor-Based Aggregation Under Label Shift — deterministic empirical artifact across 10 aggregation rules, 13 ACS states, 89 PUMAs, and 20 seeds" width="100%" />

<br />

[![License: MIT](https://img.shields.io/badge/License-MIT-6366F1?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3B82F6?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![ACS PUMS 2018](https://img.shields.io/badge/Data-ACS%20PUMS%202018-10B981?style=for-the-badge&logo=databricks&logoColor=white)](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/)
[![Deterministic Seeds](https://img.shields.io/badge/Seeds-20%20Deterministic-0891B2?style=for-the-badge&logo=target&logoColor=white)](#reproducibility)
[![Repro Check](https://img.shields.io/badge/Repro%20Check-8%2F8%20%40%201e--12-F59E0B?style=for-the-badge&logo=checkmarx&logoColor=white)](#quick-start)

<br />

**Tech Stack**

![NumPy 2.2.6](https://img.shields.io/badge/NumPy-2.2.6-013243?style=flat-square&logo=numpy&logoColor=white)
![pandas 2.3.3](https://img.shields.io/badge/pandas-2.3.3-150458?style=flat-square&logo=pandas&logoColor=white)
![SciPy >=1.15](https://img.shields.io/badge/SciPy-%3E%3D1.15-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![Matplotlib Optional](https://img.shields.io/badge/Matplotlib-optional%20(prototype)-11557C?style=flat-square&logo=plotly&logoColor=white)

<br />

[🧭 Overview](#overview) • [🧠 Method](#method) • [🏗️ Pipeline](#pipeline) • [🔬 Design](#design) • [⚙️ Install](#installation) • [🚀 Quick Start](#quick-start) • [🧪 Reproduce](#full-reproduction) • [🔧 Config](#configuration) • [🗂️ Structure](#structure) • [📝 Citation](#citation)

</div>

<details>
<summary><strong>📑 Full Table of Contents</strong></summary>

1. [🧭 Overview](#overview)
2. [🧠 Method: Mechanism & Corrections](#method)
   - [Cosine Collapse Under Label Shift (Proposition 1)](#proposition-1)
   - [Algorithmic Corrections & Release Gate](#corrections)
   - [Empirical Snapshot (Clean ACS State Federation)](#empirical-snapshot)
3. [🏗️ Reproduction Pipeline](#pipeline)
4. [🔬 Experimental Design](#design)
   - [Implemented Aggregation Rules](#aggregation-rules)
   - [Adversarial Threat Models](#threat-models)
   - [Benchmark Datasets](#benchmark-datasets)
5. [⚙️ Installation](#installation)
6. [🚀 Quick Start](#quick-start)
   - [1. Regression & Reproduction Check (~3 s)](#quick-repro)
   - [2. Proposition 1 Mechanism Check](#quick-mechanism)
   - [3. Synthetic Prototype Simulation (Requires Matplotlib)](#quick-prototype)
7. [🧪 Full Reproduction](#full-reproduction)
   - [1. Verify Raw Archive Checksums](#step-checksums)
   - [2. Data Extraction (Optional Rebuild)](#step-data)
   - [3. Experiment Execution Suite (22 Parts × 20 Seeds)](#step-experiments)
   - [4. Statistical Analysis & Table Generation](#step-analysis)
   - [5. Manuscript Figure Data Generation](#step-figures)
8. [🔧 Configuration](#configuration)
9. [🗂️ Repository Structure](#structure)
10. [🛡️ Reproducibility & Traceability](#reproducibility)
11. [⚖️ Data & Ethics](#data-ethics)
12. [⚠️ Limitations](#limitations)
13. [🩺 Troubleshooting](#troubleshooting)
14. [📝 Citation](#citation)
15. [📜 License](#license)

</details>

> **Software & Empirical Artifact for:**
> **"Anchor-based robust aggregation in federated learning excludes honest institutions whose outcome base rates differ"**
> *Toqeer Ali Syed, Muhammad Shoaib Siddiqui, and Ali Akarma*

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="overview"></a>
## 🧭 Overview

Federated aggregation rules designed to defend against Byzantine updates frequently rely on a clean, server-held **anchor dataset** (for example, FLTrust). At each round, the server computes the cosine similarity between each client's local update $g_k$ and the anchor update $g_0$, assigning trust weights proportional to $\max(0, \cos(g_k, g_0))$.

> [!IMPORTANT]
> **Core Empirical Finding:** Under outcome label shift, anchor-based cosine trust filters systematically downweight and exclude **honest** institutions solely because their local outcome base rates differ from the anchor's base rate—degrading subgroup representation, calibration-in-the-large (CITL), and fairness even when no adversary is present.

| Artifact Component | Scope in This Repository | Primary Entry Point |
| :--- | :--- | :--- |
| **Mechanism Verification** | Numerical check of Proposition 1 across rounds 1, 5, 10, 20, and 30 on ACS | [code/mechanism_check.py](code/mechanism_check.py) |
| **20-Seed Benchmark Suite** | 10 aggregation rules, 8 threat configurations, 22 modular parts, 13 ACS states + 89 PUMAs | [code/revision_experiments.py](code/revision_experiments.py) |
| **Statistical & Table Pipeline** | Paired bootstrap CIs ($B = 10{,}000$), clustered regressions, permutation tests, and 43 LaTeX tables | [code/revision_analysis.py](code/revision_analysis.py), [code/extended_analysis.py](code/extended_analysis.py) |
| **Instant Integrity Check** | Deterministic 8-case verification against committed results at tolerance $\epsilon \le 10^{-12}$ | [code/check_reproduce.py](code/check_reproduce.py) |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="method"></a>
## 🧠 Method: Mechanism & Corrections

<a id="proposition-1"></a>
### Cosine Collapse Under Label Shift (Proposition 1)

For federated logistic regression with cross-entropy loss, client $k$'s gradient takes the form $g_k = \frac{1}{n_k} \sum_{i} x_i (p_i - y_i)$. When an institution differs from the anchor primarily in its outcome base rate ($\Delta_k = \bar{y}_k - \bar{y}_0$), its residuals shift systematically by approximately $-\Delta_k$, displacing its update along the mean feature vector $m = \mathbb{E}[x]$ (whose intercept coordinate is $1$):

$$g_k \approx g_0 - \Delta_k m$$

The cosine similarity between the client update and the anchor update is then analytically governed by:

$$\cos(g_k, g_0) = \frac{1 - b d_k}{\sqrt{1 - 2 b d_k + d_k^2}}, \quad \text{where} \quad b = \frac{g_0^\top m}{\|g_0\| \|m\|}, \quad d_k = \frac{\Delta_k \|m\|}{\|g_0\|}$$

When $b \approx 0$, $\cos(g_k, g_0)$ decays monotonically with $|d_k|$. Two downstream failures follow:

1. **Honest Institutions Are Penalized or Excluded:** Institutions in lower- or higher-employment regions lose aggregation weight simply because their local outcome base rate diverges from the anchor's.
2. **Estimand Bias & Calibration Distortion:** Excluding valid institutions skews pooled predictions, inflating Calibration-in-the-Large (CITL) error and degrading subgroup utility.

<a id="corrections"></a>
### Algorithmic Corrections & Release Gate

This repository implements and evaluates three privacy-preserving remedies alongside standard robust baselines:

| Mechanism | Code Identifier | How It Works | Implementation |
| :--- | :--- | :--- | :--- |
| **Centered Trust Cosine** | `FLAGS['center']` (`--part center*`) | Projects out the base-rate direction before computing cosine alignment: $u \mapsto u - u_b m$, where $u_b = u^\top e_b$ is the intercept coordinate and $m$ is the anchor's mean feature vector | `tcos()` in [code/revision_experiments.py](code/revision_experiments.py) |
| **Coverage-Preserving Quarantine (CPQ-B)** | `cpqj` | Replaces raw exclusion of low-trust clients with a paired validation test on Youden's $J = \text{TPR} - \text{FPR}$ across subgroups using 16-cell discordant counts, a Bonferroni bound ($z = 1.96$), and greedy joint readmission checks | `agg_cpqj()` in [code/revision_experiments.py](code/revision_experiments.py) |
| **Group-Wise Release Gate** | `GATE_Z = 1.96` | Evaluates each round's candidate global model against the last released model across validation splits and blocks deployment if any subgroup's $J$ drops significantly ($\Delta J_h + z \cdot \text{se}_h < 0$) | `gate_check()` in [code/revision_experiments.py](code/revision_experiments.py) |

<a id="empirical-snapshot"></a>
### Empirical Snapshot (Clean ACS State Federation)

Committed outputs from [results/extended/mechanism_check.json](results/extended/mechanism_check.json) ($n = 600$ state-seed-round observations across rounds 1, 5, 10, 20, and 30) and [results/extended/weights_center_acs.dat](results/extended/weights_center_acs.dat) (mean normalized aggregation weight across 20 seeds, uniform share $= 1/6 \approx 0.1667$, anchor Vermont employment rate $= 0.5945$):

- **Proposition 1 alignment:** Pearson correlation between predicted and measured gradient cosines is **$r = 0.987$** (Spearman $\rho = 0.980$, MAE $= 0.068$). Removing the base-rate direction raises mean cosine alignment from **$0.115$** to **$0.695$** and reduces correlation with the base-rate gap from **$-0.917$** to **$0.094$**.

| State | Employment Rate | FLTrust (Std) | FLTrust (Centered) | Anchor (Std) | Anchor (Centered) | CPQ-B (Std) | CPQ-B (Centered) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WV** (West Virginia) | `0.4660` | `0.0521` | **`0.1891`** | `0.0458` | **`0.1885`** | `0.1001` | **`0.1737`** |
| **NM** (New Mexico) | `0.4814` | `0.0480` | **`0.1499`** | `0.0506` | **`0.1550`** | `0.0915` | **`0.1678`** |
| **MS** (Mississippi) | `0.4859` | `0.0802` | **`0.1659`** | `0.0601` | **`0.1641`** | `0.0937` | **`0.1687`** |
| **ME** (Maine) | `0.5396` | `0.2090` | `0.1844` | `0.1798` | `0.1835` | `0.1841` | `0.1731` |
| **ND** (North Dakota) | `0.6137` | `0.3611` | `0.1824` | `0.3823` | `0.1815` | `0.2752` | `0.1729` |
| **UT** (Utah) | `0.6302` | `0.2496` | `0.1283` | `0.2815` | `0.1274` | `0.2554` | `0.1438` |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="pipeline"></a>
## 🏗️ Reproduction Pipeline

<div align="center">
  <img src="docs/assets/reproduction-pipeline.gif" alt="Animated reproduction pipeline from ACS PUMS raw zips through prepare_acs.py, revision_experiments.py, revision_analysis.py, extended_analysis.py, tables/*.tex, mechanism_check.py, figure_data.py, and check_reproduce.py" width="100%" />
</div>

<details>
<summary><strong>📐 Inspectable Pipeline Diagram (Mermaid)</strong></summary>

```mermaid
flowchart LR
    RAW["data/acs/raw/*.zip (13 states + SHA256SUMS)"] --> PREP["code/prepare_acs.py"]
    PREP --> NPZ["data/acs/acs_*.npz (features, weights, ancestry)"]
    NPZ --> EXP["code/revision_experiments.py (22 parts x 20 seeds)"]
    NPZ --> MECH["code/mechanism_check.py"]
    EXP --> CSV["results/extended/runs_*.csv & env_*.json"]
    MECH --> MECHOUT["mechanism_check.json & mechanism_*.dat"]
    CSV --> REVA["code/revision_analysis.py (B=10,000 bootstrap)"]
    REVA --> SUM["summary.json, paired.json & base tables"]
    SUM --> EXTA["code/extended_analysis.py (clustered reg & tests)"]
    CSV --> EXTA
    EXTA --> OUT["results/extended/extended_numbers.json & 43 tables/*.tex"]
    CSV --> FIG["code/figure_data.py"]
    SUM --> FIG
    FIG --> DAT["weights_center_acs.dat & puma_center.dat"]
    CHECK["code/check_reproduce.py (8 core cases)"] -. "atol <= 1e-12" .-> REF["results/revision/runs.csv"]
```

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="design"></a>
## 🔬 Experimental Design

<a id="aggregation-rules"></a>
### Implemented Aggregation Rules

| Rule ID | Method Name | Description / Strategy | Category |
| :--- | :--- | :--- | :--- |
| `fedavg` | **FedAvg** | Sample-weighted parameter averaging (McMahan et al., 2017) | ![Baseline](https://img.shields.io/badge/Baseline-64748B?style=flat-square) |
| `median` | **Coordinate Median** | Dimension-wise median of client parameter updates (Yin et al., 2018) | ![Coordinate Robust](https://img.shields.io/badge/Coordinate%20Robust-3B82F6?style=flat-square) |
| `trimmed` | **Trimmed Mean** | Coordinate-wise trimmed average removing extreme client updates | ![Coordinate Robust](https://img.shields.io/badge/Coordinate%20Robust-3B82F6?style=flat-square) |
| `multikrum` | **Multi-Krum** | Distance-based selection favoring updates closest to neighbors (Blanchard et al., 2017) | ![Distance Robust](https://img.shields.io/badge/Distance%20Robust-6366F1?style=flat-square) |
| `fltrust` | **FLTrust** | Cosine similarity against anchor update with norm rescaling (Cao et al., 2021) | ![Anchor Trust](https://img.shields.io/badge/Anchor%20Trust-0891B2?style=flat-square) |
| `anchor` | **Anchor Rule** | Prototype trust filter using clipped cosine weighting against the anchor update | ![Anchor Trust](https://img.shields.io/badge/Anchor%20Trust-0891B2?style=flat-square) |
| `fedval` | **FedVal** | Validation-loss MAD scoring over server anchor splits (Valadi et al., 2023) | ![Validation](https://img.shields.io/badge/Validation-F59E0B?style=flat-square) |
| `cpq` | **CPQ-R** | Coverage-Preserving Quarantine with a recall-based paired validation check | ![Quarantine](https://img.shields.io/badge/Quarantine-10B981?style=flat-square) |
| `cpqj` | **CPQ-B** | Coverage-Preserving Quarantine with a balanced Youden's $J = \text{TPR} - \text{FPR}$ test | ![Quarantine](https://img.shields.io/badge/Quarantine-10B981?style=flat-square) |
| `singh` | **Microaggregation** | Microaggregation detector (`singh3`, $k=3$) and distance baseline (`singh1`, $k=1$) (Singh et al., 2023) | ![Anomaly Detector](https://img.shields.io/badge/Anomaly%20Detector-8B5CF6?style=flat-square) |

> [!NOTE]
> **Centered Cosine** is not a separate rule identifier—it is a trust-cosine modifier (`FLAGS['center'] = True`, executed via `--part center`, `center_anchor`, `center_puma`, and `heldout_center`) applied across `fltrust`, `anchor`, `cpq`, and `cpqj`. Ablation variants (`anchor+rw`, `anchor+int`, `anchor+rw+int`, `cpq+rw+int`, `cpqj+rw+int`, `fltrust_noscale`, `acs-icpt`, `acs-prior`, `acs-guardci`, `acs-fedval2`) are also evaluated in [code/revision_experiments.py](code/revision_experiments.py).

<a id="threat-models"></a>
### Adversarial Threat Models

Experiments run across **20 fixed seeds** (`1001`–`1020`), rotating the attacker identity across every client position (and sampling 10% of clients—9 attackers—in the 89-PUMA federation):

| Code Identifier | Attack Name | Mechanism Implemented in `poison()` / `run_one()` | Scope |
| :--- | :--- | :--- | :--- |
| `signflip` | **Sign Flip** | Replaces attacker update with $-5 \cdot u_k$ | ![Update Poisoning](https://img.shields.io/badge/Update%20Poisoning-F43F5E?style=flat-square) |
| `targeted` | **Targeted Subgroup Suppression** | Flips support-group training labels ($g=1 \Rightarrow y=0$) and boosts the resulting update by $3\times$ | ![Subgroup Attack](https://img.shields.io/badge/Subgroup%20Attack-F43F5E?style=flat-square) |
| `minmax` | **Min-Max Attack** | Perturbs updates within the maximum pairwise distance among honest updates (Shejwalkar & Houmansadr, 2021) | ![Bounded Perturbation](https://img.shields.io/badge/Bounded%20Perturbation-EA580C?style=flat-square) |
| `minmax_std` | **Min-Max (Inverse SD)** | Min-max variant scaled by the inverse coordinate-wise standard deviation (`acs-minmaxstd`) | ![Bounded Perturbation](https://img.shields.io/badge/Bounded%20Perturbation-EA580C?style=flat-square) |
| `pushpos` | **Positive Push** | Adds $+3.0 \|u_k\|$ to the output bias coordinate of an honest update to probe coverage filters | ![Filter Probe](https://img.shields.io/badge/Filter%20Probe-F59E0B?style=flat-square) |
| `liar` | **Lying Sign-Flip Reporter** | Sends sign-flipped updates ($-5 \cdot u_k$) **and** falsifies 16-cell validation reports (flipping positives/negatives) | ![Byzantine Report](https://img.shields.io/badge/Byzantine%20Report-DC2626?style=flat-square) |
| `slowflip` | **Slow-Start Sign Flip** | Submits honest updates for the first half of rounds, then switches to sign-flipped updates (`acs-slow`) | ![Delayed Attack](https://img.shields.io/badge/Delayed%20Attack-EA580C?style=flat-square) |
| `signflip2` | **Two-Attacker Stress Test** | Two simultaneously sign-flipping clients $(a, (a+1)\bmod K)$ on the 4-client synthetic benchmark (`attacks(K, two=True)`); 9 simultaneous attackers on the 89-PUMA federation | ![Multi-Attacker](https://img.shields.io/badge/Multi--Attacker-BE123C?style=flat-square) |

<a id="benchmark-datasets"></a>
### Benchmark Datasets

| Benchmark | Institutions / Clients | Anchor Configuration | Splits & Rounds |
| :--- | :--- | :--- | :--- |
| **Synthetic Proxy** | 4 synthetic institutions (`D = 10` in prototype; `D = 9` with audit label $g$ removed in main suite) | Client-2 distribution (`n = 360`) or balanced mixture (`synthetic-mixanchor`) | 480 train / 220 test per client · 16 rounds |
| **ACS Development States** | 6 states: **WV**, **ME**, **NM**, **UT**, **ND**, **MS** | **Vermont (`vt`)**, **$n_0 = 500$** records (plus per-state & pooled anchor sensitivity) | 2,000 train / 1,000 test / 500 val per state · 30 rounds |
| **ACS Held-Out States** | 6 pre-registered states: **WY**, **AK**, **SD**, **DE**, **RI**, **MT** ([heldout_prereg.md](results/extended/heldout_prereg.md)) | **Vermont (`vt`)**, **$n_0 = 500$** records | Identical to development grid · 30 rounds |
| **ACS Small-Area (PUMA)** | **89** Public Use Microdata Areas across the 6 development states | **Vermont (`vt`)**, **$n_0 = 500$** records | High-granularity spatial label shift · 30 rounds |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="installation"></a>
## ⚙️ Installation

### Dependencies

| Package | Version | Required For | Notes |
| :--- | :--- | :--- | :--- |
| **Python** | `3.10.11` (compatible with `>= 3.10`) | All scripts | Recorded in [results/extended/env.json](results/extended/env.json) |
| **NumPy** | `2.2.6` | All scripts | Pinned in [requirements.txt](requirements.txt) |
| **pandas** | `2.3.3` | Data prep, verification, analysis, figure data | Pinned in [requirements.txt](requirements.txt) |
| **SciPy** | `>= 1.15.0` | [code/extended_analysis.py](code/extended_analysis.py) (`scipy.stats`) | Not listed in `requirements.txt`; install alongside it below |
| **Matplotlib** | Built against NumPy 2.x | [code/experiment.py](code/experiment.py) **only** | Optional for the main/extended suite; required to execute the prototype script |

> [!WARNING]
> **NumPy 2.x / Matplotlib ABI Compatibility:** Because `requirements.txt` pins `numpy==2.2.6`, any pre-existing Matplotlib wheel compiled against NumPy 1.x will raise `ImportError: numpy.core.multiarray failed to import` when running `code/experiment.py`. Install a Matplotlib wheel compiled for NumPy 2.x inside a fresh virtual environment if you plan to run the prototype script.

<details open>
<summary><strong>🐧 Linux / macOS (Bash / Zsh)</strong></summary>

```bash
# Clone the repository
git clone https://github.com/aliakarma/TrustFair-Agent.git
cd TrustFair-Agent

# Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install pinned dependencies + SciPy (required by extended_analysis.py)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt scipy
```

</details>

<details>
<summary><strong>🪟 Windows (PowerShell)</strong></summary>

```powershell
# Clone the repository
git clone https://github.com/aliakarma/TrustFair-Agent.git
cd TrustFair-Agent

# Create and activate a clean virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install pinned dependencies + SciPy (required by extended_analysis.py)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt scipy
```

> [!TIP]
> If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or invoke `.venv\Scripts\python.exe` directly without activating.

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="quick-start"></a>
## 🚀 Quick Start

Run every command from the **repository root**. These lightweight checks verify environment integrity in seconds before launching the multi-hour full suite.

<a id="quick-repro"></a>
### 1. Regression & Reproduction Check (~3 seconds)

[code/check_reproduce.py](code/check_reproduce.py) executes 8 representative cases across synthetic and ACS benchmarks (`fedavg`, `cpqj`, `fltrust`, `fedval`, `anchor`, `cpq`; clean, `signflip`, and `liar`) and compares 10 output metrics per run against [results/revision/runs.csv](results/revision/runs.csv) at absolute tolerance $\epsilon \le 10^{-12}$ (exiting non-zero on any mismatch):

```bash
python code/check_reproduce.py
```

*Verified output:*

```text
acs 1001 none fedavg f1 0.7449 rel_f1 0.7449 gate 0
acs 1001 none cpqj f1 0.7408 rel_f1 0.7396 gate 3
acs 1002 signflip cpqj f1 0.7503 rel_f1 0.7503 gate 0
acs 1001 none fltrust f1 0.7293 rel_f1 0.7293 gate 0
acs 1003 liar cpqj f1 0.7391 rel_f1 0.6974 gate 30
acs 1001 none fedval f1 0.7413 rel_f1 0.7413 gate 0
synthetic 1001 signflip anchor f1 0.8128 rel_f1 0.8128 gate 0
synthetic 1004 none cpq f1 0.7953 rel_f1 0.7953 gate 0
mismatches: 0
```

<a id="quick-mechanism"></a>
### 2. Proposition 1 Mechanism Check

Compares measured gradient cosine alignments against theoretical base-rate predictions ($\Delta_k$) across rounds 1, 5, 10, 20, and 30 on the ACS state federation, writing `mechanism_check.json`, `mechanism_scatter.dat`, and `mechanism_points.dat` to `TF_OUT`:

```bash
# Linux / macOS
TF_OUT=results/extended python code/mechanism_check.py
```

```powershell
# Windows (PowerShell)
$env:TF_OUT = "results/extended"; python code/mechanism_check.py
```

<a id="quick-prototype"></a>
### 3. Synthetic Prototype Simulation (Optional — Requires Matplotlib)

[code/experiment.py](code/experiment.py) runs the standalone 4-client synthetic proxy study (5 seeds: `41, 107, 233, 509, 811`) and the 8-case deterministic capability gate check:

```bash
# Requires matplotlib built against the installed NumPy 2.x
python code/experiment.py
```

> [!WARNING]
> **Side Effects of `code/experiment.py`:** Running this script overwrites the tracked files `results/runs.csv`, `results/summary.json`, and `results/policy_checks.json`, and creates an untracked `figures/` directory (`performance.pdf`, `fairness.pdf`, `convergence.pdf`). To restore tracked files afterward, run `git checkout -- results/`.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="full-reproduction"></a>
## 🧪 Full Reproduction

Execute all commands from the **repository root**.

> [!TIP]
> **Precomputed Arrays Already Committed:** All 13 raw ACS PUMS archives have already been extracted into `data/acs/acs_<state>{,_w,_anc}.npz`. Steps 1 and 2 are optional integrity/rebuild checks.

<a id="step-checksums"></a>
### 1. Verify Raw Archive Checksums

Raw Census zip archives in `data/acs/raw/` are listed in [data/acs/raw/SHA256SUMS](data/acs/raw/SHA256SUMS) (13 states). Verify integrity before rebuilding:

<details>
<summary><strong>Linux / macOS &amp; Windows checksum verification commands</strong></summary>

```bash
# Linux / macOS
(cd data/acs/raw && sha256sum -c SHA256SUMS)
```

```powershell
# Windows (PowerShell)
Get-Content data/acs/raw/SHA256SUMS | ForEach-Object {
    $expected, $file = $_ -split ' \*'
    $actual = (Get-FileHash "data/acs/raw/$file" -Algorithm SHA256).Hash.ToLower()
    "{0}  {1}" -f ($(if ($actual -eq $expected) { "OK" } else { "MISMATCH" }), $file)
}
```

</details>

<a id="step-data"></a>
### 2. Data Extraction (Optional Rebuild)

Parses `data/acs/raw/csv_p<state>.zip` (13 states), checks equality against existing `data/acs/acs_<state>.npz` arrays without overwriting them, and rebuilds `acs_<state>_w.npz` (survey person & 80 replicate weights) and `acs_<state>_anc.npz` (with ancestry `ANC`):

```bash
python code/prepare_acs.py
```

<a id="step-experiments"></a>
### 3. Experiment Execution Suite (22 Parts × 20 Seeds)

[code/revision_experiments.py](code/revision_experiments.py) organizes the extended evaluation into **22 named `--part` modules** executed across 12 independent commands. Parts do not depend on each other and can be run in parallel across terminal sessions.

<details>
<summary><strong>📋 Part-to-Output Map &amp; Recorded Runtimes (from <code>results/extended/env_*.json</code>)</strong></summary>

| `--part` Name | Experiment Scope | Output File in `TF_OUT` | Recorded Runtime |
| :--- | :--- | :--- | :---: |
| `audit` | Prototype fallback audit (5 original seeds) | `original_fallback_audit.json` | `< 10 s` |
| `g` | Audit-label-in-input ablation ($g \in X$ vs. excluded) | `g_input_ablation.csv` | `< 10 s` |
| `main` | Core synthetic & ACS state federation grids + curves | `runs.csv`, `curves.json` | `31–41 min` |
| `anchor` | ACS anchor sensitivity (Vermont, per-state, pooled) | `runs_anchor.csv` | `~8 min` |
| `match` | Base-rate and disability-prevalence matched ACS splits | `runs_match.csv` | `~1 min` |
| `puma` | 89-PUMA federation (clean & 9 sign-flip attackers) | `runs_puma.csv`, `puma_meta.json` | `~31 min` |
| `mlp` | 1-hidden-layer ReLU MLP learner ($H = 16$) on ACS | `runs_mlp.csv`, `mlp_tuning.json` | `~41 min` |
| `sens` | CPQ sensitivity grid over $(a_0, \nu, z, \eta_1)$ | `cpq_sensitivity.csv` | `~30 min` |
| `variants` | `nobias`, `center`, `prior`, `guardci`, `fedval2`, `slowflip`, `minmax_std` | `runs_variants.csv` | `~28 min` |
| `null` | IID null federation (`acs_iid`) with `test_all=True` calibration | `runs_null.csv` | `~1 min` |
| `sens2` | CPQ-B sensitivity over $\tau \in \{0.3, 0.7\}$ and $\delta \in \{0.005, 0.02\}$ | `cpq_sensitivity2.csv` | `~10 min` |
| `center` | Centered trust cosine on ACS state federation | `runs_center.csv` | `~4 min` |
| `center_anchor` | Centered trust cosine across all anchor choices | `runs_center_anchor.csv` | `~4 min` |
| `center_puma` | Centered trust cosine on 89-PUMA federation | `runs_center_puma.csv` | `~9 min` |
| `heldout_center` | Confirmatory centered cosine on 6 held-out states (H5–H6) | `runs_heldout_center.csv` | `~4 min` |
| `weighted` | ACS survey-weighted (`PWGTP`) federation | `runs_weighted.csv` | `~10 min` |
| `anc` | ACS features augmented with ancestry (`ANC`) | `runs_anc.csv` | `~10 min` |
| `singh` | Singh et al. (2023) microaggregation ($k=1, 3$) on state & PUMA grids | `runs_singh.csv` | `~4 min` |
| `heldout` | Confirmatory replication on 6 held-out states (H1–H4) | `runs_heldout.csv` | `~36 min` |
| `disclose` | Voluntary audit-label disclosure (`mcar80/60/40`, `age`) | `runs_disclose.csv` | `~27 min` |
| `partial` | Partial client participation ($4/6$ per round) on states | `runs_partial.csv` | `~4 min` |
| `partial_puma` | Partial client participation ($50\%$ per round) on 89 PUMAs | `runs_partial_puma.csv` | `~8 min` |

</details>

<details open>
<summary><strong>🐧 Linux / macOS (Bash) — Full 12-Command Suite</strong></summary>

```bash
TF_OUT=results/extended python code/revision_experiments.py --part audit,main,g
TF_OUT=results/extended python code/revision_experiments.py --part anchor,match
TF_OUT=results/extended python code/revision_experiments.py --part puma
TF_OUT=results/extended python code/revision_experiments.py --part mlp
TF_OUT=results/extended python code/revision_experiments.py --part sens
TF_OUT=results/extended python code/revision_experiments.py --part variants,null,sens2
TF_OUT=results/extended python code/revision_experiments.py --part center,center_anchor,center_puma,heldout_center
TF_OUT=results/extended python code/revision_experiments.py --part weighted,anc,singh
TF_OUT=results/extended python code/revision_experiments.py --part heldout
TF_OUT=results/extended python code/revision_experiments.py --part disclose
TF_OUT=results/extended python code/revision_experiments.py --part partial
TF_OUT=results/extended python code/revision_experiments.py --part partial_puma
```

</details>

<details>
<summary><strong>🪟 Windows (PowerShell) — Full 12-Command Suite</strong></summary>

```powershell
$env:TF_OUT = "results/extended"
python code/revision_experiments.py --part audit,main,g
python code/revision_experiments.py --part anchor,match
python code/revision_experiments.py --part puma
python code/revision_experiments.py --part mlp
python code/revision_experiments.py --part sens
python code/revision_experiments.py --part variants,null,sens2
python code/revision_experiments.py --part center,center_anchor,center_puma,heldout_center
python code/revision_experiments.py --part weighted,anc,singh
python code/revision_experiments.py --part heldout
python code/revision_experiments.py --part disclose
python code/revision_experiments.py --part partial
python code/revision_experiments.py --part partial_puma
```

</details>

> [!NOTE]
> **Computational Budget:** Running all 22 unique parts totals approximately **5.2 CPU-hours** on the reported benchmark hardware (AMD Ryzen 5 5600H; CPU family recorded in `results/extended/env_*.json` as `AMD64 Family 25 Model 80`). Each run automatically writes timing and environment metadata to `results/extended/env_<parts>.json`. Note that running these commands with `TF_OUT=results/extended` overwrites the committed CSV/JSON outputs; pass a separate directory (for example, `TF_OUT=results/local_run`) to preserve committed files.

<a id="step-analysis"></a>
### 4. Statistical Analysis & Table Generation

Computes paired bootstrap confidence intervals ($B = 10{,}000$ resamples), clustered PUMA regressions, permutation tests, calibration summaries, `text_numbers.json`, `extended_numbers.json`, and 43 LaTeX tables in `results/extended/tables/`. Run `revision_analysis.py` first, then `extended_analysis.py`:

```bash
# Linux / macOS
TF_RES=results/extended python code/revision_analysis.py
TF_RES=results/extended python code/extended_analysis.py
```

```powershell
# Windows (PowerShell)
$env:TF_RES = "results/extended"
python code/revision_analysis.py
python code/extended_analysis.py
```

<a id="step-figures"></a>
### 5. Manuscript Figure Data Generation

Exports institution-level mean weights under standard vs. centered cosine aggregation (`weights_center_acs.dat` and `puma_center.dat`) for TikZ/PGFPlots visualization (requires outputs from Step 3 and `revision_analysis.py`):

```bash
# Linux / macOS
TF_RES=results/extended python code/figure_data.py
```

```powershell
# Windows (PowerShell)
$env:TF_RES = "results/extended"
python code/figure_data.py
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="configuration"></a>
## 🔧 Configuration

### Environment Variables

All scripts resolve the repository root relative to `__file__`, while output and input directories are controlled via two environment variables:

| Variable | Scripts Reading It | Default Value | Purpose |
| :--- | :--- | :--- | :--- |
| `TF_OUT` | [code/revision_experiments.py](code/revision_experiments.py), [code/mechanism_check.py](code/mechanism_check.py) | `results/revision` | Target directory for experiment CSVs, `env_*.json`, and mechanism-check outputs. Set to `results/extended` for the full study |
| `TF_RES` | [code/revision_analysis.py](code/revision_analysis.py) | `results/revision` | Source/target directory for base summary JSONs, `.dat` files, and `tables/` |
| `TF_RES` | [code/extended_analysis.py](code/extended_analysis.py), [code/figure_data.py](code/figure_data.py) | `results/extended` | Source/target directory for extended statistical tables, `extended_numbers.json`, and figure `.dat` files |

> [!NOTE]
> Because `revision_experiments.py` and `revision_analysis.py` default to `results/revision` whereas `extended_analysis.py` and `figure_data.py` default to `results/extended`, always pass `TF_OUT` and `TF_RES` explicitly when reproducing the extended suite. In PowerShell, `$env:TF_OUT = ...` persists for the rest of the shell session; in Bash/Zsh, prefixing a command applies only to that invocation.

### Fixed Experiment Constants

Defined at the top of [code/revision_experiments.py](code/revision_experiments.py):

- **Seeds:** `SEEDS = list(range(1001, 1021))` (20 seeds); `ORIG_SEEDS = [41, 107, 233, 509, 811]` (prototype); `TUNE_SEED = 999` (MLP learning-rate tuning only, never reported).
- **CPQ Defaults:** `c=2.0`, `a0=0.2`, `eta1=10.0`, `eta2=5.0`, `tau=0.5`, `nu=0.01`, `delta=0.01`, `z=1.96`, `MIN_CELL=20`.
- **FedVal Defaults (Valadi et al., 2023):** `s1=3.0`, `C=3.0`, `s1_avg=5.0`, `s2=3.0`, `s2_group=30.0`.
- **Release Gate:** `GATE_Z = 1.96` (one-sided Bonferroni bound over the two groups at 5%).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="structure"></a>
## 🗂️ Repository Structure

```text
.
├── code/
│   ├── check_reproduce.py       # 8-case deterministic sanity check (atol <= 1e-12)
│   ├── experiment.py            # Synthetic prototype study + capability gate (needs matplotlib)
│   ├── prepare_acs.py           # ACS 2018 PUMS zip parser -> data/acs/*.npz
│   ├── mechanism_check.py       # Numerical verification of Proposition 1
│   ├── revision_experiments.py  # 20-seed benchmark suite (22 named --part modules)
│   ├── revision_analysis.py     # Paired bootstrap CIs (B=10,000), base tables & .dat files
│   ├── extended_analysis.py     # Clustered regressions, permutation tests & extended tables
│   └── figure_data.py           # Standard vs. centered cosine weight tables for PGFPlots
├── data/
│   └── acs/
│       ├── raw/                 # ACS 2018 1-year PUMS zips (13 states) + SHA256SUMS
│       ├── acs_<state>.npz      # Model features X, label y, audit label g, PUMA IDs
│       ├── acs_<state>_w.npz    # Person weights (PWGTP) + 80 replicate weights (PWGTP1–80)
│       └── acs_<state>_anc.npz  # Features augmented with one-hot ancestry (ANC)
├── docs/
│   └── assets/                  # README visual assets (hero, pipeline GIF, divider, footer)
├── results/
│   ├── runs.csv                 # Prototype benchmark runs
│   ├── summary.json             # Prototype summary metrics
│   ├── policy_checks.json       # Prototype deterministic capability-gate checks
│   ├── revision/                # Core 20-seed runs, logs/, and 27 LaTeX tables/
│   └── extended/                # Full extended outputs (20 seeds), env_*.json, 43 tables/,
│                                # extended_numbers.json, and heldout_prereg.md
├── CITATION.cff                 # Machine-readable academic citation metadata
├── LICENSE                      # MIT License
├── requirements.txt             # Pinned Python dependencies (NumPy, pandas)
└── README.md                    # Project documentation
```

> [!NOTE]
> The LaTeX manuscript sources (`Paper/`) are maintained privately and excluded via [.gitignore](.gitignore). Running `code/experiment.py` also generates a local `figures/` directory (`performance.pdf`, `fairness.pdf`, `convergence.pdf`) that is not committed to the repository.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="reproducibility"></a>
## 🛡️ Reproducibility & Traceability

| Safeguard | Implementation Details | Verification Artifact |
| :--- | :--- | :--- |
| **Deterministic Execution** | All 20 seed sequences (`1001`–`1020`), sample permutations, attacker rotations, and MLP tuning seed (`999`) are fixed in code | [code/check_reproduce.py](code/check_reproduce.py) |
| **Traceability of Reported Numbers** | Every reported metric, bootstrap interval, and $p$-value is written programmatically to JSON and LaTeX table rows | [results/extended/extended_numbers.json](results/extended/extended_numbers.json), `results/extended/tables/*.tex` |
| **Raw Data Checksums** | SHA-256 digests for all 13 raw Census zip files are committed; verify via `sha256sum -c` (or PowerShell `Get-FileHash`) and cross-check printed hashes from `prepare_acs.py` | [data/acs/raw/SHA256SUMS](data/acs/raw/SHA256SUMS) |
| **Frozen Pre-Registration** | Hypotheses H1–H4 (and confirmatory addendum H5–H6 for centered cosine) on the 6 held-out states were frozen prior to reading held-out results | [results/extended/heldout_prereg.md](results/extended/heldout_prereg.md) |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="data-ethics"></a>
## ⚖️ Data & Ethics

The real-world benchmark uses the **American Community Survey (ACS) 2018 1-Year Public Use Microdata Sample (PUMS)** published by the United States Census Bureau:

| Aspect | Specification |
| :--- | :--- |
| **Task Definition** | Binary classification of employment status (`ESR == 1`, employed) among individuals aged 16–90, adopting the ACSEmployment formulation of Ding et al. (2021) ([code/prepare_acs.py](code/prepare_acs.py)) |
| **Subgroup Fairness Audit** | Disability indicators (`DIS` recode, `DEAR` hearing, `DEYE` vision, `DREM` cognitive) are **strictly excluded from model features ($X$)** during training and retained solely as post-hoc auditing labels (`g`) |
| **Survey & Ancestry Sensitivity** | Dedicated parts evaluate Census person/replicate weights (`--part weighted`, `PWGTP`/`PWGTP1–80`) and ancestry feature inclusion (`--part anc`, `ANC`) |

> [!CAUTION]
> **Ethical Scope:** Historical employment records reflect structural barriers and exclusion. This dataset and codebase are designed strictly as an empirical benchmark for evaluating federated aggregation mechanisms under label shift—**not** as a predictive system for real-world hiring or employment decisions.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="limitations"></a>
## ⚠️ Limitations

The following scope boundaries are documented directly in the repository source files and pre-registration protocol:

- **Synthetic Proxy Scope:** [code/experiment.py](code/experiment.py) is explicitly a synthetic proxy study with an artificial job-suitability oracle and does not represent real disability or employment outcomes.
- **Capability Gate Scope:** The policy check in [code/experiment.py](code/experiment.py) (`results/policy_checks.json`) is a deterministic capability allow-list (`job_public`, `profile_self`, `training_recommend`, `submit_human_approved`), **not** an LLM prompt-injection defense.
- **Statistical Power Across 6 States:** As documented in [results/extended/heldout_prereg.md](results/extended/heldout_prereg.md), exact permutation rank-correlation tests across six states with narrow base-rate spread have inherently limited power; the 89-PUMA federation complements state-level tests with higher spatial resolution.
- **Manuscript LaTeX Sources:** The compiled manuscript and TikZ plot wrappers live in an excluded `Paper/` directory; this repository supplies the `.dat` and `.tex` table inputs rather than the full manuscript PDF.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="troubleshooting"></a>
## 🩺 Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `ImportError: numpy.core.multiarray failed to import` when running `code/experiment.py` | Installed `matplotlib` was compiled against NumPy 1.x, conflicting with pinned `numpy==2.2.6` | Install/upgrade `matplotlib` in a fresh venv (`pip install --upgrade matplotlib`) so a NumPy 2.x wheel is selected; note `matplotlib` is not needed for any other script |
| `ModuleNotFoundError: No module named 'scipy'` in `extended_analysis.py` | `scipy` is not listed in `requirements.txt` | Run `pip install scipy` (tested with `scipy>=1.15.0`) |
| `FileNotFoundError: code/check_reproduce.py` | Command was invoked outside the repository root | `cd` to the repository root directory before running `python code/...` |
| PowerShell blocks `.venv\Scripts\Activate.ps1` | Windows default execution policy restricts local scripts | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` or invoke `.venv\Scripts\python.exe` directly |
| Local run modified tracked files in `results/` | Running `experiment.py` or setting `TF_OUT=results/extended` writes into tracked paths | Use a separate `TF_OUT` directory for test runs, or restore committed outputs with `git checkout -- results/` |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="citation"></a>
## 📝 Citation

If you use this codebase, empirical benchmarks, or algorithmic corrections in your research, please cite the associated manuscript:

```bibtex
@misc{syed2026labelshift,
  title     = {Anchor-based robust aggregation in federated learning excludes honest institutions whose outcome base rates differ},
  author    = {Syed, Toqeer Ali and Siddiqui, Muhammad Shoaib and Akarma, Ali},
  year      = {2026},
  note      = {Software and data repository: \url{https://github.com/aliakarma/TrustFair-Agent}}
}
```

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="license"></a>
## 📜 License

- **Source Code:** Released under the [MIT License](LICENSE).
- **Census Microdata:** ACS 2018 1-Year PUMS files in `data/acs/raw/` are published by the US Census Bureau as public-domain United States Government works.

<br />

<div align="center">
  <img src="docs/assets/footer-banner.svg" alt="Anchor-Based Aggregation Under Label Shift — Code, data and results by Syed, Siddiqui and Akarma, MIT License" width="100%" />
</div>
