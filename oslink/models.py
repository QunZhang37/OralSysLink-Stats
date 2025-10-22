import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import statsmodels.api as sm

def fit_logit(X, y):
    Xc = sm.add_constant(X, has_constant='add')
    model = sm.Logit(y, Xc).fit(disp=False)
    return model

def sklearn_logit(preprocess, X_train, y_train):
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([('pre', preprocess),
                     ('clf', LogisticRegression(max_iter=1000, n_jobs=None))])
    pipe.fit(X_train, y_train)
    return pipe

def rf_model(preprocess, X_train, y_train):
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([('pre', preprocess),
                     ('rf', RandomForestClassifier(n_estimators=300, random_state=42))])
    pipe.fit(X_train, y_train)
    return pipe

def eval_binary(model, X_test, y_test, out_prefix):
    proba = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, proba)
    brier = brier_score_loss(y_test, proba)
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10)
    plt.figure(); plt.plot([0,1],[0,1],'--'); plt.plot(mean_pred, frac_pos, marker='o')
    plt.xlabel('Predicted'); plt.ylabel('Observed'); plt.title('Reliability')
    plt.savefig(f"{out_prefix}_reliability.png", bbox_inches='tight'); plt.close()
    return {'auc': float(auc), 'brier': float(brier)}
