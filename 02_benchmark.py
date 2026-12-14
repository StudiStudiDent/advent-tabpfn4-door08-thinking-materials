"""
02_benchmark.py — TabPFN-4 Thinking benchmark on materials science datasets.

Compares TabPFN-4 Standard, TabPFN-4 Thinking, and XGBoost on two Matbench
regression tasks across increasing training sizes.

Usage:
    TABPFN_TOKEN=<token> python 02_benchmark.py

Output:
    results/ablation_steels.csv
    results/ablation_expt_gap.csv
    results/benchmark_results.csv    (combined)

Runtime: ~1–2.5h (Thinking rate-limited to 30 req/h).
Resumable: re-running skips already-scored (n, seed, model) combos.
"""

import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import tabpfn_client
from tabpfn_client import TabPFNRegressor

_token = os.environ.get("TABPFN_TOKEN", "")
if _token:
    tabpfn_client.set_access_token(_token)

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_SEEDS = 3

DATASETS = [
    {
        "name": "steels",
        "file": "steels_featurized.csv",
        "target": "yield strength",
        "sizes": [50, 100, 200],  # + full pool size appended below
    },
    {
        "name": "expt_gap",
        "file": "gap_featurized.csv",
        "target": "gap expt",
        "sizes": [100, 500, 1000, 3000],  # + full pool size appended below
    },
]


def _retry_wait(msg: str) -> int:
    m = re.search(r"Retry in (\d+)s", str(msg))
    if m:
        return int(m.group(1)) + 2
    m2 = re.search(r"retry after (\d+)", str(msg), re.IGNORECASE)
    if m2:
        return int(m2.group(1)) + 2
    return 65


def eval_one(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    mode: str, seed: int,
) -> tuple[float, float]:
    t0 = time.time()

    if mode == "xgboost":
        model = xgb.XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            random_state=seed, verbosity=0, n_jobs=1,
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        return float(np.sqrt(mean_squared_error(y_te, y_pred))), time.time() - t0

    if mode == "standard":
        reg = TabPFNRegressor(model_path="v4_default")
    else:
        reg = TabPFNRegressor(
            model_path="v4_default",
            thinking_mode=True,
        )

    for attempt in range(5):
        try:
            reg.fit(X_tr, y_tr)
            y_pred = reg.predict(X_te)
            return float(np.sqrt(mean_squared_error(y_te, y_pred))), time.time() - t0
        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate" in msg.lower():
                wait = _retry_wait(msg)
                print(f"      429 rate-limit → sleeping {wait}s ...", flush=True)
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"Gave up after 5 retries on {mode} seed={seed}")


def run_ablation(
    csv_path: Path, target_col: str, name: str, sizes: list[int]
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].values.astype(float)
    y = df[target_col].values.astype(float)

    print(f"\n{'=' * 60}")
    print(f"ABLATION  |  {name}  |  n={len(X)}  |  target: {target_col}")

    ss = ShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    pool_idx, test_idx = next(ss.split(X))
    X_pool, X_test = X[pool_idx], X[test_idx]
    y_pool, y_test = y[pool_idx], y[test_idx]

    all_sizes = [s for s in sizes if s <= len(X_pool)] + [len(X_pool)]

    # Resume support
    out_csv = RESULTS_DIR / f"ablation_{name}.csv"
    done: set[tuple[int, int, str]] = set()
    results: list[dict] = []
    if out_csv.exists():
        df_done = pd.read_csv(out_csv)
        for _, row in df_done.iterrows():
            done.add((int(row["n"]), int(row["seed"]), row["model"]))
        results = df_done.to_dict("records")
        print(f"  Resuming — {len(done)} entries already done")

    for n in all_sizes:
        print(f"\n  n={n}", flush=True)
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed * 100 + 7)
            chosen = rng.choice(len(X_pool), size=n, replace=False)
            X_tr, y_tr = X_pool[chosen], y_pool[chosen]

            for mode in ["standard", "thinking", "xgboost"]:
                if (n, seed, mode) in done:
                    continue
                try:
                    rmse, t = eval_one(X_tr, y_tr, X_test, y_test, mode, seed)
                    print(f"    {mode:20s}  RMSE={rmse:.4f}  t={t:.1f}s", flush=True)
                except Exception as e:
                    print(f"    {mode} seed={seed} FAILED: {e}", flush=True)
                    rmse, t = float("nan"), float("nan")

                results.append({
                    "dataset": name, "n": n, "seed": seed,
                    "model": mode, "rmse": rmse, "elapsed_s": t,
                })
                done.add((n, seed, mode))
                pd.DataFrame(results).to_csv(out_csv, index=False)

    return pd.DataFrame(results)


def main() -> None:
    all_dfs: list[pd.DataFrame] = []
    for ds in DATASETS:
        csv_path = DATA_DIR / ds["file"]
        if not csv_path.exists():
            print(f"MISSING: {ds['file']} — run 01_featurize.py first")
            continue
        df_res = run_ablation(csv_path, ds["target"], ds["name"], ds["sizes"])
        all_dfs.append(df_res)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(RESULTS_DIR / "benchmark_results.csv", index=False)
        print(f"\nSaved: results/benchmark_results.csv ({len(combined)} rows)")
        print("Next: python 03_plot.py")


if __name__ == "__main__":
    main()
