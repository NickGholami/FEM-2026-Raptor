"""Group A: shear locking and the Q6 fix (game plan steps 1 and 2)."""
import numpy as np
import fem, elem
from style import plt, save, store, COL, MK

E, ref_nu = 1000.0, 0.3

# ------------------------------------------------------------------ A1
def single(r, form, nu):
    """One element, length 2r, height 2, pure moment M = F*2b with F = 1."""
    nodes = [(0, -1), (2 * r, -1), (2 * r, 1), (0, 1)]
    name = f'bend_{form}_r{r:g}_nu{nu:g}'
    fem.write_input(name, nodes, [(1, 2, 3, 4)], form, E, nu, 1.0,
                    disp=[(1, 'UX', 0), (1, 'UY', 0), (4, 'UX', 0)],
                    forces=[(2, 'FX', -1.0), (3, 'FX', 1.0)])
    u = fem.run(name)['u']
    theta = (u[2, 0] - u[1, 0]) / 2.0
    exact = 2.0 * (2 * r) / (E * 8 / 12)
    return theta / exact

rs = [0.25, 0.5, 1, 1.5, 2, 3, 4, 5]
A1 = {f'{f}_nu{nu}': [single(r, f, nu) for r in rs] for f, nu in
      [('Q4', 0.3), ('Q4', 0.0), ('Q6', 0.3), ('QM6', 0.3), ('Q6', 0.0)]}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
x = np.linspace(0, 5.2, 300)
ax.plot(x, (1 - .09) / (1 + .35 * x ** 2), color='k', lw=1.2, label=r'Cook (3.6-11), $\nu=0.3$')
ax.plot(x, 1 / (1 + .5 * x ** 2), color='k', lw=1.2, ls='--', label=r'Cook (3.6-11), $\nu=0$')
ax.plot(rs, A1['Q4_nu0.3'], 's', color=COL['Q4'], label=r'Q4, $\nu=0.3$')
ax.plot(rs, A1['Q4_nu0.0'], 's', mfc='white', color=COL['Q4'], label=r'Q4, $\nu=0$')
ax.plot(rs, A1['Q6_nu0.3'], 'o', color=COL['Q6'], label='Q6 (= QM6 here)')
ax.axhline(0.91, color='#999', ls=':', lw=1)
ax.text(4.0, 0.895, r'$1-\nu^2$ (missing Poisson effect)', ha='center', va='top', fontsize=9, color='#666')
ax.set_xlabel(r'element aspect ratio $a/b$'); ax.set_ylabel(r'$\theta_{FE}/\theta_{exact}$')
ax.set_xlim(0, 5.2); ax.set_ylim(0, 1.1); ax.legend(loc='center right')
save(fig, 'A1_lock_ratio')
store('A1', {'r': rs, **{k: [round(v, 5) for v in vals] for k, vals in A1.items()},
             'max_dev_from_cook': max(abs(v - (1 - .09) / (1 + .35 * r * r)) for v, r in zip(A1['Q4_nu0.3'], rs))})

# ------------------------------------------------------------------ A2
REF, REF0 = 4.024238, 4.024045  # fine mesh references for nu = 0.3 and nu = 0, see group D
arr = [(40, 1), (20, 2), (10, 4), (5, 8)]
A2 = {f: [fem.cantilever(nx, ny, f)['tip'] / REF for nx, ny in arr] for f in ['Q4', 'Q6', 'QM6']}
A2['Q4_nu0'] = [fem.cantilever(nx, ny, 'Q4', nu=0.0)['tip'] / REF0 for nx, ny in arr]
fig, ax = plt.subplots(figsize=(6.8, 3.7))
w = 0.2; xs = np.arange(len(arr))
series = [('Q4', 'Q4, $\\nu=0.3$', dict(color=COL['Q4'])),
          ('Q4_nu0', 'Q4, $\\nu=0$', dict(color='white', edgecolor=COL['Q4'], hatch='////')),
          ('Q6', 'Q6 = QM6', dict(color=COL['Q6']))]
for k, (f, lab, kw) in enumerate(series):
    ax.bar(xs + (k - 1) * w, A2[f], w, label=lab, **kw)
    for xi, v in zip(xs + (k - 1) * w, A2[f]):
        ax.text(xi, v + 0.015, f'{100*v:.0f}' if f != 'Q6' else f'{100*v:.1f}', ha='center', fontsize=7.5)
ax.set_xticks(xs, [f'{nx}×{ny}\n$a/b$ = {10*ny/nx:g}' for nx, ny in arr])
ax.set_ylabel(r'$\delta_{FE}/\delta_{ref}$'); ax.set_ylim(0, 1.32)
ax.axhline(1, color=COL['ref'], lw=1, ls='--')
ax.set_title('The same 40 elements, arranged four ways', loc='left')
ax.legend(loc='upper center', ncol=3, framealpha=0.95, bbox_to_anchor=(0.5, 1.0))
save(fig, 'A2_same_elements')
store('A2', {'meshes': arr, **{f: [round(v, 4) for v in A2[f]] for f in A2}})

# ------------------------------------------------------------------ A3
xe = np.array([0, 0, 2, 0, 2, 1, 0, 1.0])
fig, axs = plt.subplots(2, 5, figsize=(10, 3.4))
A3 = {}
for row, f in enumerate(['Q4', 'Q6']):
    K = elem.ke(xe, E, ref_nu, 1.0, f)
    w_, V = np.linalg.eigh(K)
    A3[f] = [round(v, 1) for v in w_]
    for c, m in enumerate(range(3, 8)):
        ax = axs[row, c]; ax.set_aspect('equal'); ax.axis('off')
        d = V[:, m] / np.abs(V[:, m]).max() * 0.35
        a = elem.bumps(xe, d, E, ref_nu, f)
        s = np.linspace(-1, 1, 21)
        for path in ([(t, -1) for t in s], [(1, t) for t in s], [(t, 1) for t in s[::-1]], [(-1, t) for t in s[::-1]]):
            P = np.array([elem.field(xe, d, a, *q)[0] for q in path]); U = np.array([elem.field(xe, d, a, *q)[1] for q in path])
            ax.plot(P[:, 0], P[:, 1], color='#bbb', lw=0.8)
            ax.plot(P[:, 0] + U[:, 0], P[:, 1] + U[:, 1], color=COL[f], lw=1.6)
        ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 1.5)
        ax.set_title(f'{w_[m]:.0f}', fontsize=10, color=COL[f])
    axs[row, 0].text(-0.75, 0.5, f, fontsize=12, ha='right', va='center', color=COL[f])
for c, lab in enumerate(['bending', 'stretch', 'bending', 'shear', 'expansion']):
    axs[1, c].text(1.0, -0.75, lab, ha='center', va='top', fontsize=10,
                   color=COL['bad'] if lab == 'bending' else '#666')
save(fig, 'A3_element_modes')
store('A3', A3)

# ------------------------------------------------------------------ A4
def python_solve(res, form, condense):
    nodes, elems = res['nodes'], res['elems']; nn = len(nodes); ne = len(elems)
    ndof = 2 * nn + (0 if condense else 4 * ne)
    K = np.zeros((ndof, ndof)); F = np.zeros(ndof)
    for k, e in enumerate(elems):
        xe = np.concatenate([nodes[i - 1] for i in e])
        dofs = np.array([[2 * (i - 1), 2 * (i - 1) + 1] for i in e]).ravel()
        if condense:
            K[np.ix_(dofs, dofs)] += elem.ke(xe, E, ref_nu, 1.0, form)
        else:
            krr, krc, kcc = elem.blocks(xe, E, ref_nu, 1.0, form)
            bd = 2 * nn + 4 * k + np.arange(4)
            K[np.ix_(dofs, dofs)] += krr; K[np.ix_(dofs, bd)] += krc
            K[np.ix_(bd, dofs)] += krc.T; K[np.ix_(bd, bd)] += kcc
    nid = res['nid']; nx = round(max(n[0] for n in nodes) / 10 * 0) or None
    xs = nodes[:, 0]
    tipn = np.where(np.isclose(xs, xs.max()))[0]; fix = np.where(np.isclose(xs, 0))[0]
    ny = len(tipn) - 1
    for j, n in enumerate(sorted(tipn, key=lambda i: nodes[i, 1])):
        F[2 * n + 1] = -1.0 / ny * (0.5 if j in (0, ny) else 1.0)
    free = np.setdiff1d(np.arange(ndof), np.concatenate([2 * fix, 2 * fix + 1]))
    D = np.zeros(ndof); D[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    return -D[2 * tipn + 1].mean(), ndof

A4 = []
for (nx, ny, s, f) in [(10, 2, 0, 'Q6'), (10, 2, 0.3, 'Q6'), (10, 2, 0.3, 'QM6'), (20, 4, 0.3, 'QM6')]:
    r = fem.cantilever(nx, ny, f, s)
    pc, nc = python_solve(r, f, True); pf, nf = python_solve(r, f, False)
    A4.append({'mesh': f'{nx}x{ny}', 's': s, 'elem': f, 'fortran': r['tip'], 'py_condensed': pc,
               'py_full': pf, 'dofs_condensed': nc, 'dofs_full': nf,
               'diff_fortran_py': abs(r['tip'] - pc) / r['tip'], 'diff_cond_full': abs(pc - pf) / pc})
store('A4', A4)
for a in A4: print(a)
print('A1 max dev', max(abs(v - (1 - .09) / (1 + .35 * r * r)) for v, r in zip(A1['Q4_nu0.3'], rs)))
print('A2', A2); print('A3', A3)
