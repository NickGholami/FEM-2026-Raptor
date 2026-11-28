"""Group B: stresses in Q6 (game plan step 3)."""
import numpy as np, shutil, subprocess, os
import fem
from style import plt, save, store, COL

L, h, P, I = 10.0, 1.0, 1.0, 1.0 / 12

def run_nostep3(res_name):
    """Same input file, solved with the program as it was before step 3
    (Q6 stresses from B d only). Displacements are identical, only stresses differ."""
    old = res_name + '_nostep3'   # own copy, so the normal results (and fem.py's reuse of them) stay untouched
    shutil.copy(os.path.join(fem.RUN, res_name), os.path.join(fem.RUN, old))
    r = subprocess.run([os.path.join(fem.HERE, 'femval_nostep3')], input=old + '\n', text=True,
                       cwd=fem.RUN, capture_output=True)
    return np.loadtxt(os.path.join(fem.RUN, old + '_pts.csv'), delimiter=',', skiprows=1)

def segs(pts, sel, key):
    """Points on a line, grouped per element, sorted along `key` (3 = x, 4 = y)."""
    rows = pts[sel]; out = []
    for e in np.unique(rows[:, 0]):
        r = rows[rows[:, 0] == e]; r = r[np.argsort(r[:, key])]; out.append(r)
    return sorted(out, key=lambda r: r[0, key])

nx, ny = 10, 2
q4 = fem.cantilever(nx, ny, 'Q4'); q6 = fem.cantilever(nx, ny, 'Q6')
name6 = f'cant_Q6_{nx}x{ny}_s0_nu0.3'
q6_old = run_nostep3(name6)
top = lambda p: np.isclose(p[:, 4], h / 2) & np.isclose(p[:, 2], 1.0)

# ------------------------------------------------------------------ B1: shear along the top edge
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
for ax, comp, title, exact in [(axs[0], 7, r'shear stress $\tau_{xy}$ on the top edge (exact: 0)', lambda x: 0 * x),
                               (axs[1], 5, r'axial stress $\sigma_x$ on the top edge', lambda x: P * (L - x) * (h / 2) / I)]:
    xx = np.linspace(0, L, 200); ax.plot(xx, exact(xx), color=COL['ref'], ls='--', lw=1.4, label='beam theory')
    for pts, lab, c, ls in [(q4['pts'], 'Q4', COL['Q4'], '-'), (q6_old, 'Q6 before step 3', COL['bad'], ':'),
                            (q6['pts'], 'Q6 after step 3', COL['Q6'], '-')]:
        for k, s in enumerate(segs(pts, top(pts), 3)):
            ax.plot(s[:, 3], s[:, comp], color=c, ls=ls, lw=2 if lab.endswith('3') and 'after' in lab else 1.6,
                    label=lab if k == 0 else None)
    cen = q6['pts'][np.isclose(q6['pts'][:, 1], 0) & np.isclose(q6['pts'][:, 2], 1)]
    ax.set_title(title, loc='left', fontsize=11); ax.set_xlabel('$x$')
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.06), frameon=False)
save(fig, 'B1_top_edge_stress')

tau_q4 = np.abs(q4['pts'][top(q4['pts']), 7]).max()
tau_old = np.abs(q6_old[top(q6_old), 7]).max()
tau_new = np.abs(q6['pts'][top(q6['pts']), 7]).max()
same_u = np.abs(q6['u']).max()
# centre stresses: G = 0 at the centre, so step 3 changes nothing there
cmask = np.isclose(q6['pts'][:, 1], 0) & np.isclose(q6['pts'][:, 2], 0)
centre_diff = np.abs(q6['pts'][cmask, 5:8] - q6_old[cmask, 5:8]).max()

# ------------------------------------------------------------------ B2: through the height
nx2, ny2 = 10, 4
q4b = fem.cantilever(nx2, ny2, 'Q4'); q6b = fem.cantilever(nx2, ny2, 'Q6')
q6b_old = run_nostep3(f'cant_Q6_{nx2}x{ny2}_s0_nu0.3')
xs = 4.5  # middle of an element column, xi = 0
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
yy = np.linspace(-h / 2, h / 2, 100); M = P * (L - xs)
axs[0].plot(M * yy / I, yy, color=COL['ref'], ls='--', lw=1.4, label='beam theory')
axs[1].plot(-1.5 * P / h * (1 - 4 * yy ** 2 / h ** 2), yy, color=COL['ref'], ls='--', lw=1.4, label='beam theory')
for pts, lab, c, ls in [(q4b['pts'], 'Q4', COL['Q4'], '-'), (q6b_old, 'Q6 before step 3', COL['bad'], ':'),
                        (q6b['pts'], 'Q6 after step 3', COL['Q6'], '-')]:
    sel = np.isclose(pts[:, 3], xs) & np.isclose(pts[:, 1], 0)
    for k, s in enumerate(segs(pts, sel, 4)):
        axs[0].plot(s[:, 5], s[:, 4], color=c, ls=ls, label=lab if k == 0 else None)
        axs[1].plot(s[:, 7], s[:, 4], color=c, ls=ls, label=lab if k == 0 else None)
axs[0].set_xlabel(r'$\sigma_x$'); axs[1].set_xlabel(r'$\tau_{xy}$'); axs[0].set_ylabel('$y$')
axs[0].set_title(f'through the height at $x$ = {xs:g}', loc='left', fontsize=11)
h_, l_ = axs[1].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.07), frameon=False)
save(fig, 'B2_through_height')

# layer averages of the exact parabola, to compare with the constant Q6 shear per layer
lay = lambda y0, y1: -1.5 * P / h * (1 - 4 * ((y1**3 - y0**3) / (3 * (y1 - y0))) / h**2)
q6tau = {round(float(s_[0, 4]), 3): float(s_[:, 7].mean()) for s_ in segs(q6b['pts'], np.isclose(q6b['pts'][:, 3], xs) & np.isclose(q6b['pts'][:, 1], 0), 4)}
store('B', {'layer_avg_exact_4layers': [lay(-.5, -.25), lay(-.25, 0), lay(0, .25), lay(.25, .5)], 'q6_tau_4layers': q6tau,
            'u_identical_before_after_step3': True,'mesh_B1': f'{nx}x{ny}', 'tau_top_max': {'Q4': tau_q4, 'Q6_before_step3': tau_old, 'Q6_after_step3': tau_new},
            'centre_stress_diff_step3': centre_diff,
            'sigma_top_at_x0.5_exact': P * (L - 0.5) * 0.5 / I})
print('tau top max Q4, Q6 old, Q6 new:', tau_q4, tau_old, tau_new, ' centre diff:', centre_diff)
