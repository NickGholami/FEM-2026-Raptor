"""Compact versions of the figures used in the report (plots/report/R*.pdf).
Same data as tests_C, tests_D and tests_E (runs are reused), but sized for the
17 cm text width with fonts close to the report's own size."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import fem, elem, examples as X
from style import COL, MK, ROOT

OUT = os.path.join(ROOT, 'plots', 'report'); os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5,
    'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e2e2e2',
    'grid.linewidth': 0.5, 'lines.linewidth': 1.2, 'lines.markersize': 4, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'legend.frameon': True, 'legend.framealpha': 0.9, 'legend.edgecolor': '#cccccc'})
W = 6.5   # inches, a bit less than the 17 cm text width


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf')); fig.savefig(os.path.join(OUT, name + '.png'), dpi=200)
    plt.close(fig)


def polys(ax, nodes, elems, values=None, cmap='RdBu_r', vmin=None, vmax=None, lw=0.25, fc='#f3f1ec', ec='#444'):
    pc = PolyCollection([np.asarray(nodes)[np.array(e) - 1] for e in elems], edgecolor=ec, linewidth=lw,
                        facecolor=fc if values is None else None, cmap=cmap)
    if values is not None:
        pc.set_array(np.asarray(values)); pc.set_clim(vmin, vmax)
    ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.axis('off')
    return pc


# ================================================================== R1 patch test map (C1)
def patch2x2(mx, my):
    return [(0, 0), (1, 0), (2, 0), (0, 1), (mx, my), (2, 1), (0, 2), (1, 2), (2, 2)], \
           [(1, 2, 5, 4), (2, 3, 6, 5), (4, 5, 8, 7), (5, 6, 9, 8)]


def detj(Xe, xi, eta):
    dN = 0.25 * np.array([elem.XI_N * (1 + elem.ETA_N * eta), elem.ETA_N * (1 + elem.XI_N * xi)])
    return np.linalg.det(dN @ Xe)


g = np.linspace(0.3, 1.7, 29)
M = {f: np.full((len(g), len(g)), np.nan) for f in ['Q6', 'QM6']}
for i, my in enumerate(g):
    for j, mx in enumerate(g):
        nodes, elems = patch2x2(mx, my); P_ = np.array(nodes, float)
        if all(detj(P_[np.array(e) - 1], a, b) > 0.05 for e in elems for a in (-1, 1) for b in (-1, 1)):
            for f in M:
                M[f][i, j] = fem.patch(nodes, elems, f, name=f'rmap_{f}_{i}_{j}')['err']
fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={'width_ratios': [1.3, 1], 'wspace': 0.12})
ax = axs[0]
im = ax.pcolormesh(g, g, 100 * M['Q6'], cmap='magma_r', shading='auto', rasterized=True)
cs = ax.contour(g, g, 100 * M['Q6'], levels=[1, 5, 10, 20, 40], colors='white', linewidths=0.6)
ax.clabel(cs, fmt='%g %%', fontsize=6.5)
ax.plot(1, 1, 'o', color=COL['ref'], ms=5)
ax.set_aspect('equal'); ax.grid(False)
ax.set_xlabel('$x$ of the middle node'); ax.set_ylabel('$y$ of the middle node')
cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03); cb.set_label('largest stress error of Q6 (%)')
ax = axs[1]
nodes, elems = patch2x2(0.6, 1.35)
r6 = fem.patch(nodes, elems, 'Q6', name='rex_Q6')
polys(ax, nodes, elems, lw=0.8, ec='k')
pts = r6['pts']; err = np.abs(pts[:, 5] - 1)
ax.scatter(pts[:, 3], pts[:, 4], c=100 * err, cmap='magma_r', vmin=0, vmax=100 * np.nanmax(M['Q6']), s=10, ec='k', lw=0.25, zorder=3)
ax.plot(0.6, 1.35, 'o', color=COL['Q6'], ms=6, zorder=4)
ax.set_title(f'middle node at (0.6, 1.35): Q6 error {100 * r6["err"]:.0f} %', fontsize=8)
save(fig, 'R1_patch')
print('R1', np.nanmax(M['Q6']), np.nanmax(M['QM6']), np.isfinite(M['Q6']).sum())

# ================================================================== R2 convergence on the cantilever (D1)
D = S['D']; dofs = np.array(D['dofs']); e = D['errors']
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, gridspec_kw={'wspace': 0.08})
for ax, kind, title in [(axs[0], 'rect', 'rectangular elements'), (axs[1], 'zig', 'distorted elements')]:
    forms = ['Q4', 'Q6'] if kind == 'rect' else ['Q4', 'Q6', 'QM6']
    for f in forms:
        v = np.array(e[f'{kind}_{f}'])
        lab = 'Q6 = QM6' if (kind == 'rect' and f == 'Q6') else f
        ax.loglog(dofs, np.abs(v), '-', color=COL[f], label=lab)
        for d_, v_ in zip(dofs, v):
            ax.loglog(d_, abs(v_), MK[f], color=COL[f], mfc=COL[f] if v_ < 0 else 'white', mew=1)
    ax.axhline(0.01, color='#999', ls=':', lw=0.8)
    ax.set_title(title, loc='left'); ax.set_xlabel('degrees of freedom')
    ax.legend(loc='lower left')
axs[0].set_ylabel(r'$|\delta - \delta_{ref}|\,/\,\delta_{ref}$')
axs[0].text(50, 0.0115, '1 %', fontsize=7, color='#777')
ins = axs[1].inset_axes([0.55, 0.74, 0.43, 0.2])
nodes, elems, _ = fem.grid(10, 2, 10, 1, fem.zigzag_shift(10, 2, 10, 1, 0.3))
polys(ins, nodes, elems, lw=0.4)
save(fig, 'R2_convergence')

# ================================================================== R3 Cook's membrane (E1, normal material)
E1 = S['E']['E1']; ns = E1['ns']; ref = E1['ps_ref_richardson']
fig, axs = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw={'width_ratios': [0.75, 1, 1], 'wspace': 0.42})
nodes, elems, nid = X.cook_mesh(8)
r = X.cook(8, 'QM6')
polys(axs[0], nodes, elems, lw=0.3)
polys(axs[0], nodes + 0.25 * r['u'], elems, lw=0.45, fc='none', ec=COL['QM6'])
axs[0].plot([0, 0], [-2, 46], color='k', lw=2.5)
axs[0].annotate('', (52, 62), (52, 46), arrowprops=dict(arrowstyle='->', color='k', lw=1))
axs[0].text(54, 53, '$F$'); axs[0].set_xlim(-3, 60)
q = nodes[nid(8, 4) - 1] + 0.25 * r['u'][nid(8, 4) - 1]
axs[0].plot(*q, 'o', color='k', ms=3); axs[0].text(q[0] - 7, q[1] + 3, 'Q', fontsize=8)
ax = axs[1]
for f in ['Q4', 'Q6', 'QM6']:
    ax.semilogx(ns, E1['ps'][f], '-' + MK[f], color=COL[f], label=f, base=2)
ax.axhline(23.96, color=COL['ref'], ls='--', lw=0.9, label='literature')
ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.grid(True, which='minor', alpha=0)
ax.set_xlabel('elements per side'); ax.set_ylabel('vertical displacement of Q'); ax.legend(loc='lower right')
ax = axs[2]
dofs_c = np.array([2 * (n + 1) ** 2 for n in ns])
for f in ['Q4', 'Q6', 'QM6']:
    ax.loglog(dofs_c[:-1], np.abs(np.array(E1['ps'][f][:-1]) - ref) / ref, '-' + MK[f], color=COL[f], label=f)
ax.axhline(0.01, color='#999', ls=':', lw=0.8)
ax.set_xlabel('degrees of freedom'); ax.set_ylabel('relative error'); ax.legend(loc='lower left')
save(fig, 'R3_cook')

# ================================================================== R4 thick curved beam (E3)
E3 = S['E']['E3']
fig, axs = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw={'width_ratios': [0.8, 1, 1], 'wspace': 0.45})
r = X.curved(16, 4, 'QM6')
cent = np.array([r['nodes'][np.array(el_) - 1].mean(0) for el_ in r['elems']])
th = np.arctan2(cent[:, 1], cent[:, 0]); s_ = r['sig_c']
hoop = s_[:, 0] * np.sin(th) ** 2 + s_[:, 1] * np.cos(th) ** 2 - 2 * s_[:, 2] * np.sin(th) * np.cos(th)
pc = polys(axs[0], r['nodes'], r['elems'], hoop, vmin=-25, vmax=25, lw=0.25)
axs[0].annotate('', (4.4, -0.3), (2.6, -0.3), arrowprops=dict(arrowstyle='->', lw=1), annotation_clip=False)
axs[0].text(3.5, -0.55, '$P$', ha='center', va='top')
axs[0].set_ylim(-1.0, 4.1); axs[0].set_xlim(-0.1, 4.6)
ax = axs[1]
rr = np.linspace(X.CB_A, X.CB_B, 201)
sex = X.curved_stress(0 * rr, rr)[:, 0]
N_, M_ = E3['N'], E3['M']; hgt = X.CB_B - X.CB_A
ax.plot(sex, rr, color=COL['ref'], lw=1.6, label='exact')
ax.plot(N_ / hgt + M_ * (rr - 3.5) / (hgt ** 3 / 12), rr, color='#999', ls='--', lw=1, label='beam formula')
for f in ['Q4', 'QM6']:
    rf = X.curved(8, 2, f); Pp = rf['pts']; m = np.abs(Pp[:, 3]) < 1e-9; o = np.argsort(Pp[m, 4])
    ax.plot(Pp[m, 5][o], Pp[m, 4][o], MK[f], color=COL[f], ms=3, label=f'{f}, $8\\times 2$')
ax.axvline(0, color='#ccc', lw=0.5)
ax.set_xlabel(r'hoop stress at $\theta = 90^\circ$'); ax.set_ylabel('radius $r$'); ax.legend(loc='lower left', fontsize=6.8)
ax = axs[2]
for f in ['Q4', 'Q6', 'QM6']:
    ax.loglog(E3['dofs'], E3['err'][f], '-' + MK[f], color=COL[f], label=f)
ax.set_xlabel('degrees of freedom'); ax.set_ylabel('stress error (energy norm)'); ax.legend(loc='lower left')
save(fig, 'R4_curved')
print('done')
