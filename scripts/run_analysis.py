import argparse, json, os, pandas as pd
from sklearn.model_selection import train_test_split
from oslink.preprocess import build_preprocess
from oslink.models import sklearn_logit, rf_model, eval_binary
from oslink.survival import cox_fit, km_plot

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data)
    target = 'periodontitis'
    X = df.drop(columns=[target])
    y = df[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pre = build_preprocess(df)

    logit = sklearn_logit(pre, Xtr, ytr)
    rf = rf_model(pre, Xtr, ytr)

    m1 = eval_binary(logit, Xte, yte, os.path.join(args.out, "logit"))
    m2 = eval_binary(rf, Xte, yte, os.path.join(args.out, "rf"))
    json.dump({"logit": m1, "rf": m2}, open(os.path.join(args.out, "metrics.json"), "w"))

    # Survival: tooth loss
    cph = cox_fit(df)
    cph.print_summary()
    cph.plot().figure.savefig(os.path.join(args.out, "cox_coeffs.png"), bbox_inches='tight')
    km_plot(df, out_path=os.path.join(args.out, "km.png"))
    print("Analysis complete.")
