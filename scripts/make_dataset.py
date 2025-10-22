import argparse, pandas as pd
from oslink.data import generate_synthetic_cohort

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/processed/synth.csv")
    args = ap.parse_args()
    df = generate_synthetic_cohort(n=args.n, seed=args.seed)
    out = args.out
    import os; os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out} with shape {df.shape}")
