import matplotlib.pyplot as plt, json

def reliability_plot(bins_json, out_path):
    d = json.loads(bins_json) if isinstance(bins_json, str) else bins_json
    plt.figure()
    plt.plot([0,1],[0,1],'--')
    plt.plot(d['mean_pred'], d['frac_pos'], marker='o')
    plt.xlabel('Predicted'); plt.ylabel('Observed'); plt.title('Reliability')
    plt.savefig(out_path, bbox_inches='tight'); plt.close()
