import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS = os.path.join(ROOT, 'plots'); RES = os.path.join(ROOT, 'results')
COL = {'Q4': '#555555', 'Q6': '#1f6fb5', 'QM6': '#e07b1a', 'ref': '#2a9d55', 'bad': '#c0392b'}
MK = {'Q4': 's', 'Q6': 'o', 'QM6': '^'}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11, 'legend.fontsize': 9.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': '#dddddd', 'grid.linewidth': 0.6, 'figure.dpi': 110, 'savefig.dpi': 220,
    'savefig.bbox': 'tight', 'lines.linewidth': 1.6})


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name + '.png'))
    fig.savefig(os.path.join(PLOTS, name + '.pdf'))
    plt.close(fig)


def store(key, data):
    p = os.path.join(RES, 'summary.json')
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[key] = data
    json.dump(d, open(p, 'w'), indent=1)
