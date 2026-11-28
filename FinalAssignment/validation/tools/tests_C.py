"""Group C: skewed elements, Q6 vs QM6 (game plan step 4)."""
import numpy as np
import fem, elem
from style import plt, save, store, COL
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

# ------------------------------------------------------------------ C1: patch test map
def patch2x2(mx, my):
    nodes = [(0, 0), (1, 0), (2, 0), (0, 1), (mx, my), (2, 1), (0, 2), (1, 2), (2, 2)]
    elems = [(1, 2, 5, 4), (2, 3, 6, 5), (4, 5, 8, 7), (5, 6, 9, 8)]
    return nodes, elems

def detj(X, xi, eta):
    dN = 0.25 * np.array([elem.XI_N * (1 + elem.ETA_N * eta), elem.ETA_N * (1 + elem.XI_N * xi)])
    return np.linalg.det(dN @ X)

g = np.linspace(0.3, 1.7, 29)
C1 = {f: np.zeros((len(g), len(g))) for f in ['Q4', 'Q6', 'QM6']}
for i, my in enumerate(g):
    for j, mx in enumerate(g):
        nodes, elems = patch2x2(mx, my)
        P_ = np.array(nodes, float)
        ok = all(detj(P_[np.array(e) - 1], a_, b_) > 0.05 for e in elems for a_ in (-1, 1) for b_ in (-1, 1))
        for f in C1:
            C1[f][i, j] = fem.patch(nodes, elems, f, name=f'map_{f}')['err'] if ok else np.nan
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axs[0]
im = ax.pcolormesh(g, g, 100 * C1['Q6'], cmap='magma_r', shading='auto')
cs = ax.contour(g, g, 100 * C1['Q6'], levels=[1, 5, 10, 20, 40], colors='white', linewidths=0.7)
ax.clabel(cs, fmt='%g %%', fontsize=8)
ax.plot(1, 1, 'o', color=COL['ref'], ms=7)
ax.annotate('all four elements\nare squares: error 0', (1, 1), (1.12, 0.45), color='k', fontsize=9,
            arrowprops=dict(arrowstyle='->', color='k', lw=0.8))
ax.set_aspect('equal'); ax.set_xlabel('$x$ of the middle node'); ax.set_ylabel('$y$ of the middle node')
ax.set_title('Q6: largest stress error in the patch', loc='left', fontsize=11); ax.grid(False)
fig.colorbar(im, ax=ax, label='error in %', shrink=0.85)
# right: one example mesh
nodes, elems = patch2x2(0.6, 1.35)
r6 = fem.patch(nodes, elems, 'Q6', name='ex_Q6'); r4 = fem.patch(nodes, elems, 'Q4', name='ex_Q4'); rm = fem.patch(nodes, elems, 'QM6', name='ex_QM6')
ax = axs[1]; ax.set_aspect('equal'); ax.axis('off')
P = np.array(nodes, float)
for e in elems:
    q = P[np.array(e) - 1]; ax.fill(q[:, 0], q[:, 1], color='#f3f1ec', ec='k', lw=1)
pts = r6['pts']; err = np.abs(pts[:, 5] - 1)
sc = ax.scatter(pts[:, 3], pts[:, 4], c=100 * err, cmap='magma_r', vmin=0, vmax=100 * np.nanmax(C1['Q6']), s=28, ec='k', lw=0.3)
ax.plot(0.6, 1.35, 'o', color=COL['Q6'], ms=9)
ax.set_title(f'middle node at (0.6, 1.35)\nQ6 max error {100*r6["err"]:.1f} %,  Q4 and QM6 {r4["err"]:.0e}', fontsize=10)
save(fig, 'C1_patch_map')
C1max = {f: float(np.nanmax(C1[f])) for f in C1}

# ------------------------------------------------------------------ C2: which shapes fail?
def mesh3(kind):
    n = 3; nodes = []
    rng = np.random.default_rng(4)
    for i in range(n + 1):
        for j in range(n + 1):
            x, y = float(i), float(j)
            if kind == 'parallelogram':
                x += 0.45 * y
            if kind == 'trapezoid' and 0 < i < n:
                x += 0.3 * (1 if i % 2 else -1) * (y - 1.5)
            if kind == 'random' and 0 < i < n and 0 < j < n:
                x += rng.uniform(-.3, .3); y += rng.uniform(-.3, .3)
            nodes.append((x, y))
    nid = lambda i, j: i * (n + 1) + j + 1
    elems = [(nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)) for i in range(n) for j in range(n)]
    return nodes, elems

kinds = ['rectangle', 'parallelogram', 'trapezoid', 'random']
loads = {'sx': (1, 0, 0), 'sy': (0, 1, 0), 'txy': (0, 0, 1)}
C2 = {k: {f: max(fem.patch(*mesh3(k), f, sig0=s, name=f'c2_{k}_{f}_{l}')['err'] for l, s in loads.items())
          for f in ['Q4', 'Q6', 'QM6']} for k in kinds}
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
fmt = lambda v: '0' if v < 1e-9 else f'{100*v:.0f}'
vmax = max(C2[k]['Q6'] for k in kinds)
for ax, k in zip(axs, kinds):
    nodes, elems = mesh3(k); P = np.array(nodes)
    pe = np.zeros(len(elems))
    for l, s0 in loads.items():
        r = fem.patch(nodes, elems, 'Q6', sig0=s0, name=f'c2v_{k}_{l}')
        pe = np.maximum(pe, [np.abs(r['pts'][r['pts'][:, 0] == e + 1][:, 5:8] - list(s0)).max() for e in range(len(elems))])
    polys = [P[np.array(e) - 1] for e in elems]
    pc = PolyCollection(polys, array=100 * np.array(pe), cmap='magma_r', edgecolors='k', linewidths=0.8)
    pc.set_clim(0, 100 * vmax); ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(f'{k}\nQ6 {fmt(C2[k]["Q6"])} %,  QM6 {fmt(C2[k]["QM6"])} %', fontsize=10)
fig.colorbar(pc, ax=axs, label='Q6 stress error in %\n(worst of three load cases)', shrink=0.8)
save(fig, 'C2_which_shapes_fail')

# ------------------------------------------------------------------ C3: skewed cantilever
REF = 4.024238
ss = np.linspace(0, 0.5, 11)
C3 = {}
for nx, ny in [(10, 2), (20, 4)]:
    for f in ['Q4', 'Q6', 'QM6']:
        C3[f'{f}_{nx}x{ny}'] = [fem.cantilever(nx, ny, f, s)['tip'] / REF for s in ss]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
for f in ['Q4', 'Q6', 'QM6']:
    ax.plot(ss, C3[f'{f}_10x2'], '-', marker=fem and {'Q4': 's', 'Q6': 'o', 'QM6': '^'}[f], color=COL[f], label=f'{f}, 10×2')
    ax.plot(ss, C3[f'{f}_20x4'], '--', color=COL[f], label=f'{f}, 20×4')
ax.axhline(1, color=COL['ref'], ls=':', lw=1)
ax.set_xlabel('distortion $s$ (tilt of the vertical lines / element length)'); ax.set_ylabel(r'$\delta_{FE}/\delta_{ref}$')
ax.legend(ncol=3, fontsize=8.5, loc='lower left'); ax.set_ylim(0, 1.08)
ins = ax.inset_axes([0.58, 0.17, 0.4, 0.2]); nodes, elems, _ = fem.grid(10, 2, 10, 1, fem.trapezoid_shift(10, 2, 10, 1, 0.4))
for e in elems:
    q = nodes[np.array(e) - 1]; ins.fill(q[:, 0], q[:, 1], color='#f3f1ec', ec='k', lw=0.5)
ins.set_aspect('equal'); ins.axis('off'); ins.set_title('$s$ = 0.4', fontsize=8)
save(fig, 'C3_skewed_cantilever')

# ------------------------------------------------------------------ C4: the gaps, drawn
def draw_deformed(ax, nodes, elems, u, form, E, nu, scale, color):
    nodes = np.asarray(nodes, float); s = np.linspace(-1, 1, 25)
    for e in elems:
        idx = np.array(e) - 1; xe = nodes[idx].ravel(); de = u[idx].ravel()
        a = elem.bumps(xe, de, E, nu, form)
        for path in ([(t, -1) for t in s], [(1, t) for t in s], [(t, 1) for t in s[::-1]], [(-1, t) for t in s[::-1]]):
            pu = np.array([np.concatenate(elem.field(xe, de, a, *q)) for q in path])
            ax.plot(pu[:, 0] + scale * pu[:, 2], pu[:, 1] + scale * pu[:, 3], color=color, lw=1.1)

def max_gap(nodes, elems, u, form, E, nu, xmin=-1, xmax=1e9):
    """Largest mismatch between two neighbours along their shared edge (checked at 9 points),
    only for elements with xmin <= x <= xmax."""
    nodes = np.asarray(nodes, float); edge = {}; side = {0: lambda t: (t, -1), 1: lambda t: (1, t), 2: lambda t: (-t, 1), 3: lambda t: (-1, -t)}
    gap = 0.0
    for e in elems:
        idx = np.array(e) - 1
        if nodes[idx, 0].min() < xmin or nodes[idx, 0].max() > xmax:
            continue
        xe = nodes[idx].ravel(); de = u[idx].ravel(); a = elem.bumps(xe, de, E, nu, form)
        for k in range(4):
            key = tuple(sorted((e[k], e[(k + 1) % 4])))
            vals = np.array([elem.field(xe, de, a, *side[k](t))[1] for t in np.linspace(-1, 1, 9)])
            if e[k] > e[(k + 1) % 4]:
                vals = vals[::-1]
            if key in edge:
                gap = max(gap, np.abs(edge[key] - vals).max())
            else:
                edge[key] = vals
    return gap

fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={'width_ratios': [1, 1, 1.3], 'wspace': 0.3})
nodes, elems = patch2x2(0.6, 1.35)
for ax, f, r in [(axs[0], 'Q6', r6), (axs[1], 'QM6', rm)]:
    P = np.array(nodes, float)
    for e in elems:
        q = P[np.array(e) - 1]; ax.fill(q[:, 0], q[:, 1], color='#f6f5f1', ec='#bbb', lw=0.8)
    draw_deformed(ax, nodes, elems, r['u'] - 0, f, 1.0, 0.3, 0.0, COL[f])
    ax.set_aspect('equal'); ax.axis('off')
# magnify only the bump part, so the mismatch is visible
for ax, f, r in [(axs[0], 'Q6', r6), (axs[1], 'QM6', rm)]:
    for line in list(ax.lines): line.remove()
    P = np.array(nodes, float); s = np.linspace(-1, 1, 25); g_ = 0
    for e in elems:
        idx = np.array(e) - 1; xe = P[idx].ravel(); de = r['u'][idx].ravel(); a = elem.bumps(xe, de, 1.0, 0.3, f)
        g_ = max(g_, np.abs(a).max())
        for path in ([(t, -1) for t in s], [(1, t) for t in s], [(t, 1) for t in s[::-1]], [(-1, t) for t in s[::-1]]):
            pts_ = []
            for q in path:
                p, _ = elem.field(xe, de, a, *q); bump = np.array([(1 - q[0]**2) * a[0] + (1 - q[1]**2) * a[1], (1 - q[0]**2) * a[2] + (1 - q[1]**2) * a[3]])
                pts_.append(p + 1.0 * bump)
            pts_ = np.array(pts_); ax.plot(pts_[:, 0], pts_[:, 1], color=COL[f], lw=1.4)
    ax.set_title(f'{f} edges under a uniform stress\nlargest bump height {g_:.2g}'.replace('0e+00', '0'), fontsize=10)
gap_rows = []
for nx, ny in [(10, 2), (20, 4), (40, 8), (80, 16), (160, 32)]:
    r = fem.cantilever(nx, ny, 'Q6')
    gap_rows.append((10 / nx, max_gap(r['nodes'], r['elems'], r['u'], 'Q6', 1000.0, 0.3) / r['tip'],
                     max_gap(r['nodes'], r['elems'], r['u'], 'Q6', 1000.0, 0.3, 3.0, 8.0) / r['tip']))
H, Gall, Gmid = np.array(gap_rows).T
ax = axs[2]
ax.loglog(H, Gall, 'o-', color=COL['bad'], label='whole beam (worst at the clamped corner)')
ax.loglog(H, Gmid, 'o-', color=COL['Q6'], label='away from the ends, 3 < $x$ < 8')
slope = np.polyfit(np.log(H), np.log(Gall), 1)[0]; slope_mid = np.polyfit(np.log(H[1:]), np.log(Gmid[1:]), 1)[0]
ax.text(H[2], Gall[2] * 1.8, f'slope {slope:.1f}', color=COL['bad'], fontsize=9)
ax.text(H[2], Gmid[2] * 0.25, f'slope {slope_mid:.1f}', color=COL['Q6'], fontsize=9)
ax.set_xlabel('element length $h$'); ax.set_ylabel('largest gap / tip deflection')
ax.set_title('Q6 cantilever: the gaps close as $h \\to 0$', fontsize=10); ax.legend(fontsize=8, loc='lower right')
save(fig, 'C4_gaps')

store('C', {'C1_max_err': C1max, 'C2': C2, 'C3': {'s': list(ss), **{k: [round(v, 4) for v in vals] for k, vals in C3.items()}},
            'C4_gap_vs_h': gap_rows, 'C4_slope_all': slope, 'C4_slope_mid': slope_mid, 'example_errors': {'Q4': r4['err'], 'Q6': r6['err'], 'QM6': rm['err']}})
print('C1', C1max); print('C2', C2); print('C3', {k: [round(v, 3) for v in vals] for k, vals in C3.items()}); print('C4', gap_rows, slope, slope_mid)
