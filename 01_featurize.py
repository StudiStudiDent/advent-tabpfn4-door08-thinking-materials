"""
01_featurize.py — download and featurize Matbench composition datasets.

Loads two Matbench regression datasets via matminer and applies Magpie
ElementProperty featurization (132 numerical features from composition).
Saves featurized CSVs so 02_benchmark.py can run without matminer installed.

Datasets:
  matbench_steels  — n≈312, yield strength (MPa)
  matbench_expt_gap — n≈4604, experimental band gap (eV)

Usage:
    pip install matminer
    python 01_featurize.py

No TabPFN token needed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def featurize_and_save(dataset_name: str, target_col: str, out_name: str) -> None:
    out_path = DATA_DIR / out_name
    if out_path.exists():
        df = pd.read_csv(out_path)
        print(f"  {out_name} already exists ({len(df)} rows, {df.shape[1]} cols) — skipping.")
        return

    print(f"\nLoading {dataset_name} from matminer...")
    from matminer.datasets import load_dataset  # noqa: PLC0415

    df = load_dataset(dataset_name)
    print(f"  Loaded: {len(df)} rows, columns: {list(df.columns)}")

    # compositions are strings → need to convert first
    print("  Converting strings to pymatgen Composition objects...")
    from matminer.featurizers.conversions import StrToComposition  # noqa: PLC0415
    from matminer.featurizers.composition import ElementProperty  # noqa: PLC0415

    stc = StrToComposition(target_col_id="composition_obj")
    df = stc.featurize_dataframe(df, col_id="composition", ignore_errors=True)
    df = df[df["composition_obj"].notna()].copy()
    print(f"  Featurizing with Magpie ElementProperty ({len(df)} rows)...")
    featurizer = ElementProperty.from_preset("magpie")
    featurizer.fit(df)
    df_feat = featurizer.featurize_dataframe(
        df, col_id="composition_obj", ignore_errors=True
    )

    # Drop non-numeric columns (pymatgen objects, etc.), keep target
    feature_cols = [
        c for c in df_feat.columns
        if c not in ("composition", "composition_obj", "structure") and c != target_col
    ]
    numeric_cols = df_feat[feature_cols].select_dtypes(include="number").columns.tolist()

    df_out = df_feat[numeric_cols + [target_col]].copy()
    n_before = len(df_out)
    df_out = df_out.dropna()
    n_after = len(df_out)

    print(f"  Features: {len(numeric_cols)}")
    print(f"  Rows: {n_before} → {n_after} after NaN-drop")
    df_out.to_csv(out_path, index=False)
    print(f"  Saved: data/{out_name}")


def main() -> None:
    print("=" * 60)
    print("Matbench Featurization — Magpie ElementProperty")
    print("=" * 60)

    featurize_and_save(
        dataset_name="matbench_steels",
        target_col="yield strength",
        out_name="steels_featurized.csv",
    )
    featurize_and_save(
        dataset_name="matbench_expt_gap",
        target_col="gap expt",
        out_name="gap_featurized.csv",
    )

    print("\n=== Done ===")
    for f in sorted(DATA_DIR.glob("*.csv")):
        df = pd.read_csv(f)
        print(f"  {f.name}: {df.shape[0]} rows × {df.shape[1]} cols")
    print("\nNext: TABPFN_TOKEN=... python 02_benchmark.py")


if __name__ == "__main__":
    main()
