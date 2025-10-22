import pandas as pd, seaborn as sns, matplotlib.pyplot as plt

def pairplot(df, out_path):
    g = sns.pairplot(df[['age','bmi','hba1c','periodontitis','diabetes']], hue='periodontitis')
    g.savefig(out_path, bbox_inches='tight'); plt.close()

def corr_heatmap(df, out_path):
    ax = sns.heatmap(df.select_dtypes(include='number').corr(), annot=False)
    ax.figure.savefig(out_path, bbox_inches='tight'); plt.close()
