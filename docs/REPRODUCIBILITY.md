# Reproducibility

## Environment and configuration

Install CPU PyTorch and project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Central CIFAR-10 configuration lives in `config/config.yaml` (10 clients, 10 rounds, 2 local epochs, batch size 64, SGD lr 0.02, momentum 0.9, weight decay 0.0005, seed 42). All experiments run on CPU and seed the RNG prior to model construction (`set_seed(seed)`).

## Reproducing the Paper's Experimental Suites

1. **Table 5 — 15-cell CIFAR-10 single-client legacy matrix (5 seeds $\times$ IID, Dir. 0.5, Dir. 0.1):**
   ```powershell
   python scripts/run_full_research_pipeline.py --full --seeds 42 43 44 45 46
   ```
   Completed output: `logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/`.

2. **Table 6 — 5-seed CIFAR-10 two-client (`{0, 1}`) Momentum FedEraser:**
   ```powershell
   python scripts/run_cifar10_momentum_validation.py
   ```
   Output: `logs/review_fixes/cifar10_momentum_validation.json`.

3. **Table 7 — 5-seed UCI Digits two-client (`{0, 1}`) matrix (`CIFAR10CNN` & `SmallResNet`), DP-FedAvg, & 50-event ML linkage:**
   ```powershell
   python scripts/run_comprehensive_validation.py
   python scripts/run_final_upgrades_validation.py
   ```
   Outputs: `logs/review_fixes/comprehensive_validation.json`, `logs/review_fixes/final_upgrades_validation.json`.

4. **Tables 9, 10, 12, 13 — Certificate audit, 3-model MIA, frozen-threshold adaptive evasion, API queries, & 120-event RF linkage:**
   ```powershell
   python scripts/evaluate_review_fixes.py
   python scripts/run_targeted_improvements.py
   python scripts/run_phase3_phase4.py
   python scripts/run_certificate_composition_attack.py
   python scripts/run_repeated_client_composition.py
   ```
   Outputs: `logs/review_fixes/{verification_results,targeted_improvements_validation,phase3_phase4_validation}.json`.

5. **Tables 8, 11, 14 & Figs. 2–4 — Client-count scaling ($N \in \{5, 10, 20\}$ on WBCD, UCI Letter, UCI Digits), crypto compute/comm cost, & weight-leakage mitigations:**
   ```powershell
   python scripts/run_professor_revisions_eval.py
   python scripts/plot_professor_revisions.py
   ```
   Outputs: `logs/review_fixes/professor_revisions_validation.json` and `paper/fig_{client_scaling_heterogeneous,crypto_comm_compute,weight_mitigation}.png`.

6. **1,000-event naive vs. incremental registry benchmark:**
   ```powershell
   python scripts/benchmark_certificate_registry.py --event-counts 1000 --repeats 2
   ```

## Running Tests

```powershell
# Run unittest-compatible regression suites (159 tests)
python -m unittest discover -s tests -p "test_review_fixes.py" -v
python -m unittest discover -s tests -p "test_certificate.py" -v
python -m unittest discover -s tests -p "test_protected_certificate.py" -v
python -m unittest discover -s tests -p "test_attacks.py" -v
python -m unittest discover -s tests -p "test_verify_unlearning.py" -v
python -m unittest discover -s tests -p "test_leakage_analysis.py" -v
python -m unittest discover -s tests -p "test_results_log.py" -v

# Full suite (requires pytest)
python -m pytest tests/ -q
```
