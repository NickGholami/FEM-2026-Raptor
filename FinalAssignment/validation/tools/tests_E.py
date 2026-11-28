"""Group E: realistic examples with exact or literature references, and extensive convergence
studies for Q4, Q6 and QM6 (bullet 6, my elements).

E1 Cook's membrane (tapered panel), normal material and nearly incompressible (rubber like)
E2 plate with a circular hole (Kirsch), stress concentration
E3 thick curved beam (exact elasticity solution), curvature effect on the stresses
E4 L-shaped bracket with a sharp inner corner, singular stress
E5 why Q6 does not lock for rubber: the element modes that become infinitely stiff
"""
import numpy as np
from scipy.optimize import brentq
import fem, elem, examples as X
from style import plt, save, store, COL, MK

FORMS = ['Q4', 'Q6', 'QM6']
OUT = {}


def richardson(v):
    """Extrapolate the last three values of a sequence where h halves each time."""
    r = (v[-2] - v[-3]) / (v[-1] - v[-2])
    return v[-1] + (v[-1] - v[-2]) / (r - 1), np.log2(r)


def err_plot(ax, dofs, data, ref=None, rel=True, label_sfx=''):
    for f in FORMS:
        v = np.asarray(data[f], float)
        e = np.abs(v - ref) / (abs(ref) if rel else 1) if ref is not None else v
        ax.loglog(dofs[f], e, '-' + MK[f], color=COL[f], ms=5, label=f + label_sfx)


def slope_marker(ax, x0, y0, p, color='#777', text=None, dx=4.0):
    """Small triangle showing a slope p (error ~ dofs^(-p/2), i.e. h^p)."""
    x1 = x0 * dx; y1 = y0 * dx ** (-p / 2)
    ax.plot([x0, x1, x1, x0], [y0, y1, y0, y0], color=color, lw=0.8)
    ax.text(x1 * 1.08, np.sqrt(y0 * y1), text or f'$h^{{{p:g}}}$', fontsize=8.5, color=color, va='center')


def mesh_plot(ax, nodes, elems, values=None, cmap='RdBu_r', vmin=None, vmax=None, lw=0.3):
    from matplotlib.collections import PolyCollection
    polys = [nodes[np.array(e) - 1] for e in elems]
    pc = PolyCollection(polys, edgecolor='#444', linewidth=lw, facecolor='#f3f1ec' if values is None else None, cmap=cmap)
    if values is not None:
        pc.set_array(np.asarray(values)); pc.set_clim(vmin, vmax)
    ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.axis('off')
    return pc


# =================================================================== E1 Cook's membrane
ns = [2, 4, 8, 16, 32, 64, 128]
cook = {}
NU_PE = 0.4999
for pe in (False, True):
    for f in FORMS:
        cook[(pe, f)] = [X.cook(n, f, pe, NU_PE)['vQ'] for n in ns]
dofs_c = np.array([2 * (n + 1) ** 2 for n in ns])
LIT = {False: 23.96, True: 16.442}   # the second is for nu -> 0.5, ours (0.4999) is a little smaller
ref_c = {pe: richardson(cook[(pe, 'QM6')]) for pe in (False, True)}

fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={'width_ratios': [0.8, 1, 1], 'wspace': 0.32})
nodes, elems, nid = X.cook_mesh(8)
r = X.cook(8, 'QM6')
mesh_plot(axs[0], nodes, elems)
sc = 1.0 / 4
U = r['u']
mesh_plot(axs[0], nodes + sc * U, elems, lw=0.4)
for c in axs[0].collections[1:]:
    c.set_facecolor('none'); c.set_edgecolor(COL['QM6'])
axs[0].annotate('', (52, 62), (52, 46), arrowprops=dict(arrowstyle='->', color='k', lw=1.4))
axs[0].text(54, 52, 'F', fontsize=11)
axs[0].set_xlim(-3, 60)
axs[0].plot([0, 0], [-2, 46], color='k', lw=3)
axs[0].plot(48 + sc * U[nid(8, 4) - 1, 0], 52 + sc * U[nid(8, 4) - 1, 1], 'o', color='k', ms=4)
axs[0].text(40, 50 + sc * U[nid(8, 4) - 1, 1] + 4, 'Q', fontsize=10)
axs[0].set_title('Cook\'s membrane, 8×8 QM6\n(deformation ×0.25, left edge clamped)', fontsize=10)
for ax, pe, title in [(axs[1], False, 'normal material, ν = 1/3'), (axs[2], True, 'nearly incompressible (rubber), ν = 0.4999')]:
    for f in FORMS:
        ax.semilogx(ns, cook[(pe, f)], '-' + MK[f], color=COL[f], ms=5, label=f, base=2)
    ax.axhline(LIT[pe], color=COL['ref'], ls='--', lw=1, label=f'literature {LIT[pe]}' + (' (ν → 0.5)' if pe else ''))
    ax.set_xlabel('elements per side'); ax.set_title(title, fontsize=10.5, loc='left')
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
axs[1].set_ylabel('vertical displacement of Q')
axs[1].legend(loc='lower right'); axs[2].legend(loc='center right')
axs[2].text(2.2, 6.6, 'Q4 starts at 27 % and is still only\nat 75 % on 128×128: volumetric locking', fontsize=8.8, color=COL['Q4'])
save(fig, 'E1_cook')

e1 = {}
for pe in (False, True):
    k = 'pe' if pe else 'ps'
    e1[k] = {f: cook[(pe, f)] for f in FORMS}
    e1[k + '_ref_richardson'] = ref_c[pe][0]; e1[k + '_lit'] = LIT[pe]
OUT['E1'] = e1
OUT['E1']['ns'] = ns

# =================================================================== E2 plate with a hole
nh = [2, 4, 8, 16, 32, 64]
hole = {f: [X.hole(n, f) for n in nh] for f in FORMS}
dofs_h = np.array([2 * (2 * n + 1) * (n + 1) for n in nh])
Kt = {f: [r['Kt'] for r in hole[f]] for f in FORMS}
Eh = {f: [r['err'] for r in hole[f]] for f in FORMS}

fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={'width_ratios': [0.85, 1, 1], 'wspace': 0.32})
r = hole['QM6'][2]
pc = mesh_plot(axs[0], r['nodes'], r['elems'], r['sig_c'][:, 0], cmap='viridis', vmin=0, vmax=3, lw=0.25)
cb = fig.colorbar(pc, ax=axs[0], orientation='horizontal', shrink=0.75, pad=0.1, aspect=25); cb.set_label(r'$\sigma_x$ / remote stress', fontsize=9)
axs[0].set_title('quarter plate with a hole, 16×8 QM6', fontsize=10)
for f in FORMS:
    axs[1].semilogx(dofs_h, Kt[f], '-' + MK[f], color=COL[f], ms=5, label=f)
axs[1].axhline(3.0, color=COL['ref'], ls='--', lw=1, label='exact $K_t$ = 3')
axs[1].set_ylim(2.3, 3.15); axs[1].set_xlabel('degrees of freedom'); axs[1].set_ylabel(r'$\sigma_x$ at the top of the hole')
axs[1].set_title('stress concentration factor', fontsize=10.5, loc='left'); axs[1].legend(loc='lower right')
for f in FORMS:
    axs[2].loglog(dofs_h, Eh[f], '-' + MK[f], color=COL[f], ms=5, label=f)
slope_marker(axs[2], dofs_h[2], Eh['QM6'][3] * 0.45, 1)
axs[2].set_xlabel('degrees of freedom'); axs[2].set_ylabel('relative stress error (energy norm)')
axs[2].set_title('error in the whole stress field', fontsize=10.5, loc='left'); axs[2].legend(loc='upper right')
save(fig, 'E2_hole')
OUT['E2'] = {'n': nh, 'dofs': dofs_h.tolist(), 'Kt': Kt, 'err': Eh,
             'rate': {f: -2 * np.polyfit(np.log(dofs_h[-3:]), np.log(Eh[f][-3:]), 1)[0] for f in FORMS}}

# =================================================================== E3 thick curved beam
nc = [1, 2, 4, 8, 16, 32, 64]
curv = {f: [X.curved(4 * n, n, f) for n in nc] for f in FORMS}
dofs_k = np.array([2 * (4 * n + 1) * (n + 1) for n in nc])
si = {f: [r['s_inner'] for r in curv[f]] for f in FORMS}
Ek = {f: [r['err'] for r in curv[f]] for f in FORMS}
rr = np.linspace(X.CB_A, X.CB_B, 201)
sex = X.curved_stress(0 * rr, rr)[:, 0]
N_ = np.trapezoid(sex, rr); M_ = np.trapezoid(sex * (rr - 0.5 * (X.CB_A + X.CB_B)), rr)
hgt = X.CB_B - X.CB_A
s_straight = N_ / hgt + M_ * (rr - 0.5 * (X.CB_A + X.CB_B)) / (hgt ** 3 / 12)
s_exact_in = X.curved_stress(np.array([0.0]), np.array([X.CB_A]))[0, 0]
s_exact_out = X.curved_stress(np.array([0.0]), np.array([X.CB_B]))[0, 0]

fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={'width_ratios': [0.8, 1, 1], 'wspace': 0.32})
r = curv['QM6'][2]
vals = r['sig_c'][:, 0] * 0
cent = np.array([r['nodes'][np.array(e) - 1].mean(0) for e in r['elems']])
th = np.arctan2(cent[:, 1], cent[:, 0])
sc_ = r['sig_c']
hoop = sc_[:, 0] * np.sin(th) ** 2 + sc_[:, 1] * np.cos(th) ** 2 - 2 * sc_[:, 2] * np.sin(th) * np.cos(th)
pc = mesh_plot(axs[0], r['nodes'], r['elems'], hoop, vmin=-25, vmax=25, lw=0.25)
cb = fig.colorbar(pc, ax=axs[0], orientation='horizontal', shrink=0.75, pad=0.1, aspect=25); cb.set_label('hoop stress', fontsize=9)
axs[0].annotate('', (X.CB_B + 0.4, -0.3), (X.CB_A - 0.4, -0.3), arrowprops=dict(arrowstyle='->', lw=1.2), annotation_clip=False)
axs[0].text(X.CB_B + 0.5, -0.3, 'P', ha='left', va='center')
axs[0].set_title('quarter ring 3 < r < 4, 16×4 QM6', fontsize=10); axs[0].set_xlim(-0.2, 5.0)
ax = axs[1]
ax.plot(sex, rr, color=COL['ref'], lw=2, label='exact (elasticity)')
ax.plot(s_straight, rr, color='#999', ls='--', lw=1.2, label='straight beam formula')
for f, n_i in [('Q4', 1), ('QM6', 1)]:
    P = curv[f][n_i]['pts']; m = np.abs(P[:, 3]) < 1e-9
    o = np.argsort(P[m, 4]); ax.plot(P[m, 5][o], P[m, 4][o], MK[f], color=COL[f], ms=4, label=f'{f}, 8×2 mesh')
ax.set_xlabel(r'hoop stress at the section $\theta$ = 90°'); ax.set_ylabel('radius r')
ax.set_title('stress through the thickness', fontsize=10.5, loc='left'); ax.legend(fontsize=8.5, loc='lower left')
ax.axvline(0, color='#ccc', lw=0.6)
ax = axs[2]
for f in FORMS:
    ax.loglog(dofs_k, Ek[f], '-' + MK[f], color=COL[f], ms=5, label=f)
slope_marker(ax, dofs_k[3], Ek['QM6'][4] * 0.4, 1)
ax.set_xlabel('degrees of freedom'); ax.set_ylabel('relative stress error (energy norm)')
ax.set_title('error in the whole stress field', fontsize=10.5, loc='left'); ax.legend(loc='upper right')
save(fig, 'E3_curved')
OUT['E3'] = {'n': nc, 'dofs': dofs_k.tolist(), 's_inner': si, 'err': Ek, 's_exact_inner': s_exact_in,
             's_exact_outer': s_exact_out, 's_straight_inner': float(s_straight[0]), 's_straight_outer': float(s_straight[-1]),
             'N': N_, 'M': M_,
             'rate': {f: -2 * np.polyfit(np.log(dofs_k[-3:]), np.log(Ek[f][-3:]), 1)[0] for f in FORMS}}

# =================================================================== E4 L-bracket
lam = brentq(lambda l: np.sin(1.5 * np.pi * l) - l, 0.3, 0.8)    # Williams, 270 degree corner, symmetric mode
nl = [4, 8, 16, 32, 64, 128]
lbr = {f: [X.lbracket(n, f) for n in nl] for f in FORMS}
hl = 1.0 / np.array(nl)
dofs_l = np.array([2 * len(r['nodes']) for r in lbr['Q4']])
tip = {f: [r['tip'] for r in lbr[f]] for f in FORMS}
corner = {f: [r['corner_vm'] for r in lbr[f]] for f in FORMS}
for f in FORMS:
    for r in lbr[f]:
        s = X.point_stress(r, 0.25, 1.5)
        r['far'] = s[:, 1].mean()
far = {f: [r['far'] for r in lbr[f]] for f in FORMS}
ref_tip, p_tip = richardson(tip['QM6'])
ref_tip_q4, p_tip_q4 = richardson(tip['Q4'])

fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={'width_ratios': [0.8, 1, 1], 'wspace': 0.32})
r = lbr['QM6'][2]
sc_ = r['sig_c']; vm = np.sqrt(sc_[:, 0] ** 2 - sc_[:, 0] * sc_[:, 1] + sc_[:, 1] ** 2 + 3 * sc_[:, 2] ** 2)
pc = mesh_plot(axs[0], r['nodes'], r['elems'], vm, cmap='magma_r', vmin=0, vmax=np.percentile(vm, 99), lw=0.15)
cb = fig.colorbar(pc, ax=axs[0], orientation='horizontal', shrink=0.75, pad=0.1, aspect=25); cb.set_label('von Mises stress', fontsize=9)
axs[0].plot([0, 1], [2.0, 2.0], color='k', lw=4); axs[0].annotate('P', (2.08, 0.5), (2.08, 1.15), arrowprops=dict(arrowstyle='->', lw=1.2), ha='center')
axs[0].plot([1], [1], 'o', mfc='none', mec=COL['bad'], ms=11, mew=1.5)
axs[0].plot([0.25], [1.5], 'x', color=COL['ref'], ms=7, mew=1.8)
axs[0].set_title('L bracket, QM6, h = 1/16', fontsize=10)
ax = axs[1]
for f in ['Q4', 'QM6']:
    ax.loglog(hl, corner[f], '-' + MK[f], color=COL[f], ms=5, label=('Q6 = QM6' if f == 'QM6' else f) + ', at the inner corner')
for f in ['Q4', 'QM6']:
    ax.loglog(hl, np.abs(far[f]), ':' + MK[f], color=COL[f], ms=4, mfc='white', label=('Q6 = QM6' if f == 'QM6' else f) + ', at the green cross')
c0 = corner['QM6'][-1]; ax.loglog(hl, c0 * (hl / hl[-1]) ** (lam - 1), color=COL['bad'], lw=1, ls='--', label=rf'theory: $h^{{\lambda-1}}$, $\lambda$ = {lam:.3f}')
ax.invert_xaxis(); ax.set_xlabel('element size h  (finer to the right)'); ax.set_ylabel('stress')
ax.set_title('stress at the corner never converges', fontsize=10.5, loc='left'); ax.legend(fontsize=7.8, loc='upper left')
ax = axs[2]
for f in ['Q4', 'QM6']:
    ax.loglog(dofs_l, np.abs(np.array(tip[f]) - ref_tip) / ref_tip, '-' + MK[f], color=COL[f], ms=5, label='Q6 = QM6' if f == 'QM6' else f)
slope_marker(ax, dofs_l[2], np.abs(tip['QM6'][3] - ref_tip) / ref_tip * 0.35, 2 * lam, text=rf'$h^{{2\lambda}} = h^{{{2*lam:.2f}}}$')
ax.set_xlabel('degrees of freedom'); ax.set_ylabel('relative error in the tip deflection')
ax.set_title('displacements still converge, but slower', fontsize=10.5, loc='left'); ax.legend(loc='lower left')
save(fig, 'E4_lbracket')
OUT['E4'] = {'n': nl, 'dofs': dofs_l.tolist(), 'tip': tip, 'corner_vm': corner, 'far_sy': far, 'lambda': lam,
             'ref_tip': ref_tip, 'p_tip_qm6': p_tip, 'p_tip_q4': p_tip_q4, 'ref_tip_q4': ref_tip_q4,
             'corner_slope': {f: np.polyfit(np.log(hl[-3:]), np.log(corner[f][-3:]), 1)[0] for f in FORMS},
             'tip_rate': {f: np.polyfit(np.log(hl[-3:]), np.log(np.abs(np.array(tip[f][-3:]) - ref_tip)), 1)[0] for f in FORMS}}

# =================================================================== E5 modes that lock for rubber
elem.cmat = lambda E, nu: X.cmat(E, nu, True)           # plane strain from here on
nus = 0.5 - np.logspace(-0.7, -6, 40)
shapes = {'square': np.array([0, 0, 2, 0, 2, 2, 0, 2.0]), 'distorted': np.array([0, 0, 2, 0, 2.4, 1.6, 0.3, 2.1])}
ev = {(s, f): np.array([np.sort(np.linalg.eigvalsh(elem.ke(x, 1.0, nu, 1.0, f)))[3:] for nu in nus])
      for s, x in shapes.items() for f in ['Q4', 'QM6']}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
xax = 1 / (1 - 2 * nus)
for ax, f in zip(axs, ['Q4', 'QM6']):
    for s, ls in [('square', '-'), ('distorted', '--')]:
        E_ = ev[(s, f)]
        for k in range(5):
            big = E_[-1, k] > 10
            ax.loglog(xax, E_[:, k], ls, color=(COL['bad'] if big else COL[f]), lw=1.4 if big else 1.0)
    nbig = int((ev[('square', f)][-1] > 10).sum())
    ax.set_title(f'{f}: {nbig} of 5 deformation modes become infinitely stiff', fontsize=10.5, loc='left')
    ax.set_xlabel(r'$1/(1-2\nu)$   (ν → 0.5 to the right)')
axs[0].set_ylabel('element stiffness eigenvalue')
axs[0].plot([], [], '-', color='k', label='square element'); axs[0].plot([], [], '--', color='k', label='distorted element')
axs[0].legend(loc='upper left')
save(fig, 'E5_rubber_modes')
OUT['E5'] = {f: int((ev[('square', f)][-1] > 10).sum()) for f in ['Q4', 'QM6']}
OUT['E5']['nu_max'] = float(nus[-1])

# zero energy modes over many random element shapes (stability)
rng = np.random.default_rng(1)
zero_counts = {f: {} for f in FORMS}
nshape = 0
for _ in range(400):
    xe = np.array([0, 0, 2, 0, 2, 2, 0, 2.0]) + rng.uniform(-0.6, 0.6, 8)
    X4 = xe.reshape(4, 2)
    cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
    ok = all(cr(X4[(i + 1) % 4] - X4[i], X4[(i + 2) % 4] - X4[(i + 1) % 4]) > 0.05 for i in range(4))
    if not ok:
        continue
    nshape += 1
    for nu in (0.3, 0.4999):
        for f in FORMS:
            e_ = np.linalg.eigvalsh(elem.ke(xe, 1.0, nu, 1.0, f))
            z = int((np.abs(e_) < 1e-9 * e_.max()).sum())
            zero_counts[f][z] = zero_counts[f].get(z, 0) + 1
OUT['E5']['zero_modes'] = {f: {str(k): v for k, v in d.items()} for f, d in zero_counts.items()}
OUT['E5']['n_shapes'] = nshape

# =================================================================== E6 how close to 0.5 can we go? (round-off)
import subprocess
nus6 = [0.4999, 0.499999, 0.499999975]
cook6 = {(nu, f): [X.cook(n, f, True, nu)['vQ'] for n in ns[2:]] for nu in nus6 for f in ['Q6', 'QM6']}
nodes, elems, _ = X.cook_mesh(16)
xe0 = nodes[np.array(elems[0]) - 1].ravel()
nul = 0.5 - np.logspace(-1, -8, 15)
def fortran_ke(form, E, nu, xe):
    out = subprocess.run([fem.HERE + '/ketool_pe'], input=f"{form}\n{float(E)!r} {float(nu)!r} 1.0\n" + ' '.join(repr(float(v)) for v in xe) + "\n",
                         capture_output=True, text=True).stdout
    return np.array([[float(v) for v in l.split()] for l in out.strip().splitlines()])
disagree = {f: [] for f in FORMS}
for nu in nul:
    E = 0.75 * (1 + nu)
    for f in FORMS:
        a = np.sort(np.linalg.eigvalsh(elem.ke(xe0, E, nu, 1.0, f)))[3]
        kf = fortran_ke(f, E, nu, xe0)
        b = np.sort(np.linalg.eigvalsh(0.5 * (kf + kf.T)))[3]
        disagree[f].append(abs(a - b) / abs(a))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={'wspace': 0.28})
ax = axs[0]
for nu, ls in zip(nus6, ['-', '--', ':']):
    for f in ['Q6', 'QM6']:
        ax.semilogx(ns[2:], cook6[(nu, f)], ls + MK[f], color=COL[f], ms=4, base=2, label=f'{f}, ν = {nu:.9g}')
ax.set_xticks(ns[2:]); ax.set_xticklabels([str(n) for n in ns[2:]])
ax.set_xlabel('elements per side'); ax.set_ylabel('vertical displacement of Q')
ax.set_title("Cook's membrane in plane strain", fontsize=10.5, loc='left'); ax.legend(fontsize=7.8, ncol=2, loc='lower right')
ax = axs[1]
for f in FORMS:
    ax.loglog(1 / (1 - 2 * nul), np.maximum(disagree[f], 1e-17), '-' + MK[f], color=COL[f], ms=4, label=f)
ax.loglog(1 / (1 - 2 * nul), 1e-16 * (1 / (1 - 2 * nul)) ** 2, color='#999', ls='--', lw=1, label=r'$10^{-16}\,(\lambda/\mu)^2$')
ax.set_xlabel(r'$1/(1-2\nu)$, proportional to $\lambda/\mu$'); ax.set_ylabel('Fortran vs Python, softest mode')
ax.set_title('two codes, same formulas: round-off', fontsize=10.5, loc='left'); ax.legend(fontsize=8.5, loc='upper left')
save(fig, 'E6_roundoff')
OUT['E6'] = {'nus': nus6, 'ns': ns[2:], 'cook': {f'{f}_{nu:.9g}': cook6[(nu, f)] for nu in nus6 for f in ['Q6', 'QM6']},
             'nu_list': nul.tolist(), 'disagree': disagree}

import json
OUT = json.loads(json.dumps(OUT, default=float))
store('E', OUT)
print(json.dumps(OUT, indent=1)[:8000])
