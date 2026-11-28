"""Group D: convergence studies (bullet 6, my elements Q4, Q6, QM6)."""
import numpy as np
import fem
from style import plt, save, store, COL, MK

# ------------------------------------------------------------------ reference value
fine = [(160, 16), (320, 32), (640, 64)]
d = np.array([fem.cantilever(nx, ny, 'Q6')['tip'] for nx, ny in fine])
r = (d[1] - d[0]) / (d[2] - d[1]); p_obs = np.log2(r)
REF = d[2] + (d[2] - d[1]) / (r - 1)
REF_Q4 = fem.cantilever(640, 64, 'Q4')['tip']
beam = fem.beam_theory()

# ------------------------------------------------------------------ D1 + D2: tip deflection convergence
series = [(10, 1), (20, 2), (40, 4), (80, 8), (160, 16), (320, 32), (640, 64)]
dofs = np.array([2 * (nx + 1) * (ny + 1) for nx, ny in series])
res = {}
for lab, s in [('rect', 0.0), ('zig', 0.3)]:
    for f in ['Q4', 'Q6', 'QM6']:
        if lab == 'rect' and f == 'QM6':
            res[(lab, f)] = res[(lab, 'Q6')]; continue
        res[(lab, f)] = np.array([(fem.cantilever(nx, ny, f, s, pattern='zigzag')['tip'] - REF) / REF for nx, ny in series])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, lab, title in [(axs[0], 'rect', 'rectangular elements'), (axs[1], 'zig', 'distorted elements (every element the same trapezoid)')]:
    for f in (['Q4', 'Q6'] if lab == 'rect' else ['Q4', 'Q6', 'QM6']):
        e = res[(lab, f)]
        ax.loglog(dofs, np.abs(e), '-', color=COL[f], label=f + (' = QM6' if lab == 'rect' and f == 'Q6' else ''))
        neg = e < 0
        ax.loglog(dofs[neg], np.abs(e[neg]), MK[f], color=COL[f], ms=6)
        ax.loglog(dofs[~neg], np.abs(e[~neg]), MK[f], mfc='white', color=COL[f], ms=7, mew=1.5)
    ax.set_xlabel('degrees of freedom'); ax.set_title(title, loc='left', fontsize=11)
    ax.axhline(0.01, color='#999', lw=0.8, ls=':'); ax.text(dofs[0], 0.0115, '1 %', fontsize=8, color='#777')
axs[0].set_ylabel(r'$|\delta_{FE}-\delta_{ref}|\ /\ \delta_{ref}$')
axs[1].annotate('Q6 overshoots and\nthe error grows again', (dofs[-1], abs(res[('zig', 'Q6')][-1])), (dofs[-4], 2.5e-5),
                fontsize=9, color=COL['Q6'], arrowprops=dict(arrowstyle='->', color=COL['Q6'], lw=0.8))
axs[0].legend(loc='lower left'); axs[1].legend(loc='lower left')
fig.text(0.5, -0.03, 'filled markers: too stiff (below the reference),  open markers: too soft (above)', ha='center', fontsize=9, color='#555')
ins = axs[1].inset_axes([0.62, 0.66, 0.36, 0.3])
nodes, elems, _ = fem.grid(10, 2, 10, 1, fem.zigzag_shift(10, 2, 10, 1, 0.3))
for e in elems:
    q = nodes[np.array(e) - 1]; ins.fill(q[:, 0], q[:, 1], color='#f3f1ec', ec='k', lw=0.5)
ins.set_aspect('equal'); ins.axis('off')
save(fig, 'D1_convergence')

def rate(e, k=3):  # slope over the last k points, error vs element size h ~ dofs^-1/2
    return -2 * np.polyfit(np.log(dofs[-k:]), np.log(np.abs(e[-k:])), 1)[0]

def dofs_for(e, target=0.01):
    a = np.abs(e)
    for k in range(len(a)):
        if a[k] <= target:
            if k == 0: return int(dofs[0])
            t = (np.log(target) - np.log(a[k - 1])) / (np.log(a[k]) - np.log(a[k - 1]))
            return int(round(np.exp(np.log(dofs[k - 1]) + t * (np.log(dofs[k]) - np.log(dofs[k - 1])))))
    return None

# ------------------------------------------------------------------ D3: patch test under refinement
def subdiv(n, mx=0.6, my=1.35):
    C = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [mx, my], [2, 1], [0, 2], [1, 2], [2, 2]], float)
    coarse = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]
    pts, nodes, elems = {}, [], []
    def add(p):
        k = (round(p[0], 10), round(p[1], 10))
        if k not in pts: pts[k] = len(nodes) + 1; nodes.append(tuple(p))
        return pts[k]
    for c in coarse:
        X = C[list(c)]
        mp = lambda a, b: 0.25 * np.array([(1 - a) * (1 - b), (1 + a) * (1 - b), (1 + a) * (1 + b), (1 - a) * (1 + b)]) @ X
        for i in range(n):
            for j in range(n):
                a0, a1, b0, b1 = -1 + 2 * i / n, -1 + 2 * (i + 1) / n, -1 + 2 * j / n, -1 + 2 * (j + 1) / n
                elems.append((add(mp(a0, b0)), add(mp(a1, b0)), add(mp(a1, b1)), add(mp(a0, b1))))
    return nodes, elems

ns = [1, 2, 4, 8, 16, 32]
D3 = {f: [fem.patch(*subdiv(n), f, name=f'sub_{f}')['err'] for n in ns] for f in ['Q4', 'Q6', 'QM6']}
hs = 1.0 / np.array(ns)
fig = plt.figure(figsize=(11.5, 3.6)); gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.8, 1.4], wspace=0.35)
for k, n in enumerate([1, 4]):
    ax = fig.add_subplot(gs[k]); nodes, elems = subdiv(n); P = np.array(nodes)
    for e in elems:
        q = P[np.array(e) - 1]; ax.fill(q[:, 0], q[:, 1], color='#f3f1ec', ec='k', lw=0.6)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(f'{4*n*n} elements: Q6 error {100*D3["Q6"][ns.index(n)]:.0f} %', fontsize=10)
ax = fig.add_subplot(gs[2])
ax.loglog(hs, 100 * np.array(D3['Q6']), 'o-', color=COL['Q6'], label='Q6')
sl = np.polyfit(np.log(hs), np.log(D3['Q6']), 1)[0]
ax.text(hs[3], 100 * D3['Q6'][3] * 0.55, f'slope {sl:.2f}: error halves\nwith every subdivision', color=COL['Q6'], fontsize=9)
ax.text(0.04, 0.80, f'Q4 and QM6: below {max(max(D3["Q4"]), max(D3["QM6"])):.0e} at every level', transform=ax.transAxes, fontsize=9, color=COL['QM6'])
ax.set_xlabel('element size (1 = the original 4 elements)'); ax.set_ylabel('largest stress error in %')
ax.set_title('patch test while subdividing the same patch', fontsize=10, loc='left'); ax.legend(loc='upper left')
save(fig, 'D3_patch_refined')

out = {'REF': REF, 'p_obs_fine': p_obs, 'REF_Q4_640': REF_Q4, 'beam_theory': beam,
       'beam_vs_ref_percent': 100 * (beam - REF) / REF, 'fine_Q6': list(d), 'dofs': dofs.tolist(),
       'errors': {f'{a}_{b}': list(map(float, v)) for (a, b), v in res.items()},
       'rates_last3': {f'{a}_{b}': rate(v) for (a, b), v in res.items()},
       'dofs_for_1pct': {f'{a}_{b}': dofs_for(v) for (a, b), v in res.items()},
       'D3': {'h': hs.tolist(), **{f: list(map(float, v)) for f, v in D3.items()}, 'Q6_slope': sl}}
store('D', out)
import json; print(json.dumps({k: out[k] for k in ['REF', 'p_obs_fine', 'REF_Q4_640', 'beam_vs_ref_percent', 'rates_last3', 'dofs_for_1pct']}, indent=1, default=float))
for k, v in out['errors'].items(): print(k, ['%+.2e' % x for x in v])
