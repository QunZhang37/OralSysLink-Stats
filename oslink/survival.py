import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib.pyplot as plt

def cox_fit(df, duration_col='t_years', event_col='event', covariates=None):
    cph = CoxPHFitter()
    cols = covariates or ['periodontitis','diabetes','age','bmi','smoker']
    cph.fit(df[[duration_col, event_col] + cols], duration_col=duration_col, event_col=event_col)
    return cph

def km_plot(df, group_col='periodontitis', out_path='km.png'):
    kmf = KaplanMeierFitter()
    plt.figure()
    for g, sub in df.groupby(group_col):
        kmf.fit(sub['t_years'], sub['event'], label=f"{group_col}={g}")
        kmf.plot(ci_show=False)
    plt.title('Tooth Loss: Kaplan–Meier by group')
    plt.savefig(out_path, bbox_inches='tight'); plt.close()
