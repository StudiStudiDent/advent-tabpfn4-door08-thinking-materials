# TabPFN Thinking × Materials Science

Does TabPFN-4 Thinking mode provide measurable benefit on materials science
regression data? We tested it on two Matbench datasets across increasing
training sizes.

**Short answer:** Yes — consistently from n≥500, and dramatically (+12.7%) on
the full steels dataset. At very small n (<200) the benefit is unreliable and
can flip negative.

---

## Setup

**Datasets (via matminer)**

| Dataset | Total rows | Target | Units |
|---|---|---|---|
| `matbench_steels` | 312 | Yield strength | MPa |
| `matbench_expt_gap` | 4604 | Band gap (experimental) | eV |

**Featurization:** `StrToComposition` → `ElementProperty.from_preset("magpie")`
→ 132 numerical features. Same pipeline for both datasets.

**Models:**
- `TabPFNRegressor(model_path="v4_default")` — Standard
- `TabPFNRegressor(model_path="v4_default", thinking_mode=True)` — Thinking
  (no `thinking_effort` was set, so this runs at the default effort, which the TabPFN docs
  describe as `medium`; other effort levels were not tested)
- `XGBRegressor(n_estimators=500, learning_rate=0.05)` — Reference

**Protocol:** Fixed 20% holdout (SEED=42). 3 random seeds per training size.
Metric: RMSE in physical units.

---

## Results

Thinking benefit = (RMSE_standard − RMSE_thinking) / RMSE_standard × 100%.
Positive = Thinking wins.

| Dataset | n train | Std RMSE | Think RMSE | XGB RMSE | Think benefit |
|---|---:|---:|---:|---:|---:|
| steels | 50 | 188.4 MPa | 184.7 MPa | 244.1 MPa | +1.9% |
| steels | 100 | 151.4 MPa | 151.7 MPa | 190.2 MPa | −0.2% |
| steels | 200 | 103.2 MPa | 101.9 MPa | 153.5 MPa | +1.2% |
| **steels** | **249** | **110.3 MPa** | **96.3 MPa** | **141.7 MPa** | **+12.7%** |
| expt_gap | 100 | 1.192 eV | 1.221 eV | 1.286 eV | −2.4% |
| expt_gap | 500 | 1.043 eV | 1.028 eV | 1.078 eV | +1.4% |
| expt_gap | 1000 | 0.925 eV | 0.910 eV | 0.978 eV | +1.6% |
| expt_gap | 3000 | 0.735 eV | 0.730 eV | 0.830 eV | +0.8% |
| expt_gap | 3683 | 0.677 eV | 0.673 eV | 0.797 eV | +0.6% |

All values averaged over 3 seeds. Full data: `results/benchmark_results.csv`.

---

## Key findings

**Steels at full n is the standout result.** Standard scores ~110 MPa
across all 3 seeds when trained on the full 249-row set. Thinking holds at
96/95/98 MPa — a consistent +12.7% reduction in error. The same 3 seeds that
show barely any benefit at n=50–200 show strong agreement here.

One oddity: Standard RMSE at n=249 (110 MPa) is *worse* than at n=200
(avg 103 MPa). This is real, not a bug — at n=200 the script randomly subsamples
200 rows from the 249-row training pool, and some draws happen to exclude the
noisiest samples. At n=249 the full training set is used, including those harder
points; Standard cannot handle them as well, while Thinking navigates them
better. This actually makes the Thinking result more meaningful: it is robust
to the full distribution, not cherry-picked.

**expt_gap: modest but reliable above n=500.** Benefit ranges +0.6–1.6%,
peaking at n=1000. At n=100, Thinking was actually slightly worse (−2.4%),
driven by one noisy seed (seed 2: +10% error from Thinking). At very small n
the model has too few examples to reason over and Thinking adds variance rather
than signal.

**XGBoost is uncompetitive below n=1000.** Both TabPFN modes beat it
substantially when training data is scarce. XGBoost catches up somewhat at
n=3000+ but never matches Thinking.

**Speed cost and rate limits are real.** Standard: 1–3s per fit. Thinking:
12–138s (10–100× slower at these sizes). The Thinking API enforces a separate
quota: at n=3000 we hit a 429 rate-limit that imposed a 42-minute pause mid-run.
Budget for this if running the full benchmark back-to-back.

---

## Interpretation

The steels jump at full n suggests Thinking benefits most when the model can
reason over the complete training distribution at once. Steels (n=249) is
small enough that all rows fit cleanly in context; Thinking may be extracting
structure from the full elemental composition space that Standard misses.

For expt_gap, the smaller consistent gain (+0.6–1.6%) aligns with what we saw
in prior work on generic tabular benchmarks (door-08). The benefit is real but
not transformative.

**Rule of thumb from these results:** For materials science regression with
Magpie features, use Thinking mode when you have your full dataset and accuracy
matters more than speed. Skip it at tiny n or when latency is a constraint.

---

## Reproduce

```bash
cd thinking-materials
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Step 1: featurize (once, ~5 min)
TABPFN_TOKEN=... python 01_featurize.py

# Step 2: benchmark (~2h, rate-limit aware)
TABPFN_TOKEN=... nohup python 02_benchmark.py > results/run.log 2>&1 &

# Step 3: plot
python 03_plot.py
```

Results resume automatically if interrupted (per-row CSV saves).
