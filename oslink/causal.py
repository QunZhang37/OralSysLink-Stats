import numpy as np
from sklearn.linear_model import LogisticRegression

def propensity_scores(X, T):
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X, T)
    ps = lr.predict_proba(X)[:,1]
    ps = np.clip(ps, 1e-3, 1-1e-3)
    return ps

def iptw_weights(T, ps):
    w = T/ps + (1-T)/(1-ps)
    return w
