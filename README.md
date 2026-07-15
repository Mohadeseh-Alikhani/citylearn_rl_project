# Smart Urban Energy Management using Deep Reinforcement Learning in CityLearn

---

## Project Overview
This repository implements and evaluates Deep Reinforcement Learning (DRL) agents (**PPO** and **SAC**) against a traditional **Rule-Based Control (RBC)** baseline within the **CityLearn** simulation environment. The goal is to optimize smart urban energy grids by reducing peak load (peak shaving), electricity costs, and grid ramping penalties across five distinct development phases.

---

## Project Phases

* **Phase 1: Standard Baseline**
  Implemented RBC as a benchmark and trained initial PPO and SAC agents with default environment rewards for 2,000,000 steps.
* **Phase 2: Custom Reward Design**
  Designed a multi-objective reward function factoring in grid peak load, ramping, and electricity cost to guide agent behavior.
* **Phase 3: Hyperparameter Tuning**
  Optimized key hyperparameters (learning rate, buffer size, batch size) to stabilize policy convergence.
* **Phase 4: No-PV Scenario (NP)**
  Evaluated agent resilience and load-shifting capacity in an environment with solar (PV) generation disabled.
* **Phase 5: Reward Scaling & Normalization**
  Implemented a dedicated Reward Class with a `scale_factor` and applied vector normalization (`vec_normalize`) to stabilize the training process.

---

## Repository Directory Tree

```text
citylearn_rl_project/
│
├── .gitignore                      # Git exclusion rules (ignores venv/ and caches)
├── README.md                       # Comprehensive project documentation
├── requirements.txt                # Python package dependencies
│
├── .vscode/
│   └── settings.json               # IDE workspace settings
│
├── citylearn_wrappers/
│   ├── __init__.py                 # Package initializer
│   └── env_wrappers.py             # Core Gymnasium wrapper classes
│
├── src/
│   ├── __init__.py                 # Package initializer
│   └── make_env.py                 # Core environment building & wrapper assembly
│
└── notebooks/
    ├── 00_test_env.ipynb           # Preliminary environment testing & verification
    ├── 01_rbc.ipynb                # Rule-Based Control (RBC) baseline extraction
    ├── 02_train_ppo.ipynb          # PPO Agent Training (all phases)
    ├── 03_train_sac.ipynb          # SAC Agent Training (all phases)
    ├── 04_comparison.ipynb         # Results aggregation, plotting & comparison
    │
    ├── ppo_logs/
    │   └── monitor.csv             # Training progress logs for PPO
    ├── sac_logs/
    │   └── monitor.csv             # Training progress logs for SAC
    │
    └── results/
        ├── metrics/                # Saved performance evaluation arrays (.npy files)
        │
        ├── ppo/                    # Saved PPO checkpoints & normalization files
        │   ├── ppo_citylearn_500k.zip
        │   ├── ppo_citylearn_1M.zip
        │   ├── ppo_citylearn_2M.zip
        │   ├── ppo_citylearn_CustomReward_500k.zip
        │   ├── ppo_citylearn_CustomReward_2M.zip
        │   ├── ppo_citylearn_betherCustomReward_2M.zip
        │   ├── ppo_citylearn_betherCustomReward_NP_2M.zip  # No-PV Scenario
        │   ├── ppo_citylearn_bestCustomReward_2M.zip
        │   └── vec_normalize_bestCustomReward_2M.pkl      # Normalization state
        │
        └── sac/                    # Saved SAC checkpoints & normalization files
            ├── sac_citylearn_500k.zip
            ├── sac_citylearn_1M.zip
            ├── sac_citylearn_2M.zip
            ├── sac_citylearn_CustomReward_500k.zip
            ├── sac_citylearn_CustomReward_2M.zip
            ├── sac_citylearn_betherCustomReward_2M.zip
            ├── sac_citylearn_betherCustomReward_NP_2M.zip  # No-PV Scenario
            ├── sac_citylearn_bestCustomReward_2M.zip
            └── vec_normalize_bestCustomReward_2M.pkl      # Normalization state
```

---

## Requirements & Environment

* **Language:** Python 3.10.19
* **Key Dependencies:**
  * `citylearn==2.1.2` (Smart city grid simulation environment)
  * `stable-baselines3==2.7.1` (PPO and SAC algorithms)
  * `gymnasium==1.2.3` (Standard environment interface)
  * `numpy==1.23.5` (Numerical computation)
  * `pandas==1.5.3` (Data manipulation)
  * `matplotlib==3.5.3` (Visualization)

---

## Setup & Execution

### 1. Installation
Set up the virtual environment and install the required dependencies:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install all requirements
pip install -r requirements.txt
```

### 2. Running the Project
To replicate the results, run the Jupyter notebooks in the `notebooks/` directory in this specific order:

1. **`01_rbc.ipynb`**: Run first to extract baseline metrics using the rule-based controller.
2. **`02_train_ppo.ipynb`**: Train PPO agents across the different training phases (saves weights to `results/ppo/`).
3. **`03_train_sac.ipynb`**: Train SAC agents (saves weights to `results/sac/`).
4. **`04_comparison.ipynb`**: Run last to load metrics from `results/metrics/`, process comparative plots, and analyze agent performance against the RBC.

---

## Key Observations

* **Reward Sparsity Mitigation:** Designing a multi-objective reward function successfully guided agents to proactively charge and discharge batteries during optimal hours, mitigating early training plateaus.
* **Algorithmic Convergence:** SAC demonstrated smoother early-stage convergence. However, PPO combined with vector normalization and targeted scaling (`scale_factor`) showed greater policy stability in later epochs.
* **Robustness in No-PV Scenario:** When solar generation was disabled (`NP`), both DRL agents successfully adapted load-shifting behaviors to manage peak shaving, outperforming the static RBC.

## Citation

If you use this repository or find our work helpful for your research, please cite it as follows:

```bibtex
@misc{citylearn_rl_project2026,
  author        = {Alikhani, Mohadeseh},
  title        = {Smart Urban Energy Management using Deep Reinforcement Learning in CityLearn},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub Repository},
  howpublished = {\url{[https://github.com/Mohadeseh-Alikhani/citylearn_rl_project](https://github.com/Mohadeseh-Alikhani/citylearn_rl_project)}}
}