"""Group F: a compliant positioning stage (flexures), leaf springs and notch hinges."""
import json
import numpy as np
import fem, flexure as Fx
from style import plt, save, store, COL, MK
from matplotlib.collections import PolyCollection

FORMS = ['Q4', 'Q6', 'QM6']
OUT = {}


def rich(v):
    r = (v[-2] - v[-3]) / (v[-1] - v[-2])
    return v[-1] + (v[-1] - v[-2]) / (r - 1)


def leaf_surface_stress(r, y):
    P = r['pts']; vals = []
    for x in (0.0, Fx.B):
        m = (np.abs(P[:, 3] - x) < 1e-9) & (np.abs(P[:, 4] - y) < 1e-9)
        vals.append(P[m, 6].mean())
    return 0.5 * (vals[0] - vals[1])        # bending part (removes the small axial stress)


def neck_stress(r):
    P = r['pts']; vals = []
    for xc in (Fx.BN / 2, Fx.BN + Fx.GAP + Fx.BN / 2):
        for yc in Fx.YC:
            for sg in (-1, 1):
                m = (np.abs(P[:, 3] - (xc + sg * Fx.TN / 2)) < 1e-9) & (np.abs(P[:, 4] - yc) < 1e-9)
                vals.append(abs(P[m, 6].mean()))
    return max(vals)


# ------------------------------------------------------------------ leaf stage
nl = [1, 2, 4, 8, 16, 32]
leaf = {f: [Fx.stage('leaf', n, f) for n in nl] for f in FORMS}
k_leaf = {f: [r['k'] for r in leaf[f]] for f in FORMS}
kref_leaf = rich(k_leaf['QM6'][-3:])
kbeam_leaf = Fx.k_leaf_beam()
y4 = 10.0                                                    # L/4, a node on every mesh with n >= 2
s_leaf = {f: [leaf_surface_stress(r, y4) if n >= 2 else np.nan for n, r in zip(nl, leaf[f])] for f in FORMS}
s_beam_y4 = 0.5 * (Fx.L / 2 - y4) * (Fx.B / 2) / (Fx.W * Fx.B ** 3 / 12)
# root hypothesis: longer leaves
Ls = [40.0, 80.0, 160.0]
root = []
for Lv in Ls:
    Fx.L = Lv
    ks = [Fx.stage('leaf', n, 'QM6')['k'] for n in (4, 8, 16)]
    kr = rich(ks); kb = Fx.k_leaf_beam()
    root.append(dict(L=Lv, k=kr, kbeam=kb, ratio=kr / kb, dL=Lv * ((kb / kr) ** (1 / 3) - 1)))
Fx.L = 40.0

# ------------------------------------------------------------------ notch stage
nn = [1, 2, 4, 8, 16, 32]
notch = {f: [Fx.stage('notch', n, f) for n in nn] for f in FORMS}
k_notch = {f: [r['k'] for r in notch[f]] for f in FORMS}
kref_notch = rich(k_notch['QM6'][-3:])
kbeam_notch, kpw_notch = Fx.k_notch_beam(), Fx.k_notch_beam(simple=True)
s_neck = {f: [neck_stress(r) if n >= 2 else np.nan for n, r in zip(nn, notch[f])] for f in FORMS}
l_h = Fx.YC[1] - Fx.YC[0]
s_nom = 6 * (Fx.F / 2 * l_h / 2) / (Fx.W * Fx.TN ** 2)
# thick hinge hypothesis: thinner necks
thick = []
for tn in (2.0, 1.0, 0.5, 0.25):
    Fx.TN, Fx.BN = tn, tn + 2 * Fx.R
    ks = [Fx.stage('notch', n, 'QM6')['k'] for n in (4, 8, 16)]
    kr = rich(ks)
    thick.append(dict(t=tn, k=kr, kbeam=Fx.k_notch_beam(), kpw=Fx.k_notch_beam(True), ratio=kr / Fx.k_notch_beam()))
Fx.TN, Fx.BN = 1.0, 1.0 + 2 * Fx.R

# ------------------------------------------------------------------ figure 1: the two stages
def polys(ax, nodes, elems, vals=None, cmap='magma_r', vmax=None, lw=0.2, ec='#333'):
    pc = PolyCollection([nodes[np.array(e) - 1] for e in elems], edgecolor=ec, linewidth=lw,
                        facecolor='#f0eee9' if vals is None else None, cmap=cmap)
    if vals is not None:
        pc.set_array(vals); pc.set_clim(0, vmax)
    ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.axis('off')
    return pc


def vm_c(r):
    s = r['sig_c']
    return np.sqrt(s[:, 0] ** 2 - s[:, 0] * s[:, 1] + s[:, 1] ** 2 + 3 * s[:, 2] ** 2)


fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1, 1, 0.75], 'wspace': 0.08})
for ax, r, title, sc in [(axs[0], leaf['QM6'][2], 'leaf spring stage, QM6', 15), (axs[1], notch['QM6'][3], 'notch hinge stage, QM6', 60)]:
    v = vm_c(r)
    polys(ax, r['nodes'], r['elems'], lw=0.0, ec='none')
    for c in ax.collections: c.set_facecolor('#e7e7e7')
    pc = polys(ax, r['nodes'] + sc * r['u'], r['elems'], v, vmax=np.percentile(v, 99.5), lw=0.1)
    xr = r['nodes'][:, 0].max()
    ax.plot([-2, xr + 2], [-0.4, -0.4], color='k', lw=3)
    ax.annotate('', (xr / 2 + 7, Fx.L + Fx.HP + 2.5), (xr / 2 - 7, Fx.L + Fx.HP + 2.5), arrowprops=dict(arrowstyle='->', lw=1.4), annotation_clip=False)
    ax.text(xr / 2 + 8.5, Fx.L + Fx.HP + 2.5, 'F', ha='left', va='center')
    ax.set_ylim(-1.5, Fx.L + Fx.HP + 5)
    ax.set_title(f'{title} (displacement ×{sc})', fontsize=10)
    cb = fig.colorbar(pc, ax=ax, orientation='horizontal', shrink=0.7, pad=0.02, aspect=30)
    cb.set_label('von Mises stress for F = 1 N [MPa]', fontsize=8.5)
r = notch['QM6'][2]
ax = axs[2]
polys(ax, r['nodes'], r['elems'], vm_c(r), vmax=45, lw=0.4)
ax.set_xlim(-0.5, Fx.BN + 0.5); ax.set_ylim(Fx.YC[0] - 6, Fx.YC[0] + 6)
ax.set_title('the lower left hinge, 4 elements\nacross the neck (trapezoids)', fontsize=10)
save(fig, 'F1_stages')

# ------------------------------------------------------------------ figure 2: leaf stage
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={'wspace': 0.33})
ax = axs[0]
for f in FORMS:
    ax.semilogx(nl, np.array(k_leaf[f]) / kref_leaf, MK[f], color=COL[f], label={'Q4': 'Q4', 'Q6': 'Q6 = QM6', 'QM6': None}[f], base=2,
                ls='-' if f != 'QM6' else '--', ms=5 if f != 'QM6' else 4)
ax.axhline(kbeam_leaf / kref_leaf, color=COL['ref'], ls=':', lw=1.2, label='beam theory')
ax.set_yscale('log'); ax.minorticks_off(); ax.set_yticks([1, 1.5, 2, 3, 5, 7]); ax.set_yticklabels(['1', '1.5', '2', '3', '5', '7'])
ax.set_xticks(nl); ax.set_xticklabels(nl)
ax.set_xlabel('elements across the leaf'); ax.set_ylabel('stiffness / converged stiffness')
ax.set_title('stage stiffness', fontsize=10.5, loc='left'); ax.legend(loc='upper right')
ax = axs[1]
for f in ['Q4', 'QM6']:
    ax.semilogx(nl[1:], np.array(s_leaf[f][1:]) / s_beam_y4, '-' + MK[f], color=COL[f], base=2, label=f if f == 'Q4' else 'Q6 = QM6')
ax.axhline(1, color=COL['ref'], ls=':', lw=1.2, label='beam theory')
ax.set_xticks(nl[1:]); ax.set_xticklabels(nl[1:]); ax.set_ylim(0, 1.15)
ax.set_xlabel('elements across the leaf'); ax.set_ylabel('bending stress / beam theory')
ax.set_title('bending stress in the leaf at y = L/4', fontsize=10.5, loc='left'); ax.legend(loc='lower right')
ax = axs[2]
Lv = np.array([d['L'] for d in root]); dev = 1 - np.array([d['ratio'] for d in root])
ax.loglog(Lv, 100 * dev, 'o', color=COL['QM6'], ms=7, label='converged QM6')
LL = np.linspace(35, 180, 50); dLm = np.mean([d['dL'] for d in root])
ax.loglog(LL, 100 * (1 - (LL / (LL + dLm)) ** 3), color='#999', ls='--', label=f'leaf {dLm:.2f} mm longer')
ax.set_xlabel('leaf length L [mm]'); ax.set_ylabel('softer than beam theory [%]')
ax.minorticks_off(); ax.set_xticks(Ls); ax.set_xticklabels([f'{v:.0f}' for v in Ls]); ax.set_yticks([1, 2, 5]); ax.set_yticklabels(['1', '2', '5'])
ax.set_title('where the extra softness comes from', fontsize=10.5, loc='left'); ax.legend(loc='upper right')
save(fig, 'F2_leaf')

# ------------------------------------------------------------------ figure 3: notch stage
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={'wspace': 0.3})
ax = axs[0]
for f in FORMS:
    ax.semilogx(nn, k_notch[f], '-' + MK[f], color=COL[f], label=f, base=2)
ax.axhline(kbeam_notch, color=COL['ref'], ls=':', lw=1.2, label='beam theory (Paros and Weisbord)')
ax.axhline(kref_notch, color='#777', ls='--', lw=1, label='converged FE')
ax.set_xticks(nn); ax.set_xticklabels(nn); ax.set_ylim(9, 27)
ax.set_xlabel('elements across the neck'); ax.set_ylabel('stage stiffness [N/mm]')
ax.set_title('stage stiffness', fontsize=10.5, loc='left'); ax.legend(loc='upper right')
ax = axs[1]
tr = np.array([d['t'] for d in thick]) / Fx.R; dv = 1 - np.array([d['ratio'] for d in thick])
ax.loglog(tr, 100 * dv, 'o', color=COL['QM6'], ms=7, label='converged QM6')
c = np.mean(dv / tr)
tt = np.linspace(0.04, 0.5, 20); ax.loglog(tt, 100 * c * tt, color='#999', ls='--', label='proportional to t/R')
ax.minorticks_off(); ax.set_xticks([0.05, 0.1, 0.2, 0.4]); ax.set_xticklabels(['0.05', '0.1', '0.2', '0.4'])
ax.set_yticks([2, 5, 10, 20]); ax.set_yticklabels(['2', '5', '10', '20'])
ax.set_xlabel('neck thickness / notch radius, t/R'); ax.set_ylabel('softer than beam theory [%]')
ax.set_title('the thicker the neck, the worse beam theory', fontsize=10.5, loc='left'); ax.legend(loc='upper left')
save(fig, 'F3_notch')

# ------------------------------------------------------------------ numbers
dofs_leaf = [r['ndof'] for r in leaf['QM6']]
dofs_notch = [r['ndof'] for r in notch['QM6']]
OUT = dict(
    material=dict(E=Fx.E, nu=Fx.NU, W=Fx.W, F=Fx.F),
    leaf=dict(n=nl, dofs=dofs_leaf, k=k_leaf, kref=kref_leaf, kbeam=kbeam_leaf, stress=s_leaf, s_beam=s_beam_y4,
              tilt={f: [r['tilt'] for r in leaf[f]] for f in FORMS}, root=root),
    notch=dict(n=nn, dofs=dofs_notch, k=k_notch, kref=kref_notch, kbeam=kbeam_notch, kpw=kpw_notch, stress=s_neck,
               s_nom=s_nom, tilt={f: [r['tilt'] for r in notch[f]] for f in FORMS}, thick=thick, slope_c=c),
)
OUT = json.loads(json.dumps(OUT, default=float))
store('F', OUT)
print(json.dumps({k: OUT[k] for k in ('leaf', 'notch')}, indent=0)[:3000])
