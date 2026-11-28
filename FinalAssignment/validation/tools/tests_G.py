"""Group G: a cantilever snap fit. Force against strain, designing with Q4, taper, and the root."""
import numpy as np
from scipy.optimize import brentq
import snapfit as S
from style import plt, save, store, COL, MK
from matplotlib.collections import PolyCollection

FORMS = ['Q4', 'Q6', 'QM6']
NS = [1, 2, 4, 8, 16, 32]
OUT = {}


def rich(v):
    r = (v[-2] - v[-3]) / (v[-1] - v[-2])
    return v[-1] + (v[-1] - v[-2]) / (r - 1)


def converged(t0=S.T0, taper=1.0):
    R = [S.arm(n, 'QM6', t0=t0, taper=taper) for n in (8, 16, 32)]
    return rich([r['k'] for r in R]), rich([r['s_max'] * r['k'] for r in R])   # N/mm, MPa per mm


# ------------------------------------------------------------------ 1. arm: force against strain
arm = {}
for tp in (1.0, 0.5):
    R = {f: [S.arm(n, f, taper=tp) for n in NS] for f in FORMS}
    kref, sref = converged(taper=tp)
    arm[tp] = dict(
        kref=kref, sref=sref,
        k_ratio={f: [r['k'] / kref for r in R[f]] for f in FORMS},
        e_ratio={f: [r['s_max'] * r['k'] / sref for r in R[f]] for f in FORMS},        # strain per deflection
        s_ratio={f: [r['s_max'] / (sref / kref) for r in R[f]] for f in FORMS},        # stress per force
        P=kref * S.Y, W=S.mating_force(kref * S.Y), eps=sref * S.Y / S.E,
        surf=S.arm(32, 'QM6', taper=tp)['surf'])
    arm[tp]['surf_eps'] = arm[tp]['surf'][:, 1] * S.arm(32, 'QM6', taper=tp)['k'] * S.Y / S.E
beam_c = S.beam_arm(); beam_t = S.beam_arm(taper=0.5)
OUT['arm'] = {str(tp): {k: v for k, v in d.items() if k not in ('surf', 'surf_eps')} for tp, d in arm.items()}
OUT['beam'] = dict(defl_const=beam_c[0], defl_taper=beam_t[0], s_root=beam_c[1],
                   k_const=1 / beam_c[0], k_taper=1 / beam_t[0])
# beam theory with the load at the very tip, constant against tapered (stress per mm deflection)
x = np.linspace(0, S.L, 200001)
tipload = {}
for tp in (1.0, 0.5):
    I = S.B * S.thick(x, S.T0, tp) ** 3 / 12
    d = np.trapezoid((S.L - x) ** 2 / (S.E * I), x)
    tipload[tp] = 6 * S.L / (S.B * S.T0 ** 2) / d
OUT['taper_gain_tipload_beam'] = tipload[1.0] / tipload[0.5]
OUT['taper_gain_fe'] = arm[1.0]['sref'] / arm[0.5]['sref']

# ------------------------------------------------------------------ 2. designing with a coarse Q4 mesh
WT = 25.0
design = []
for n in (1, 2):
    f = lambda t: S.mating_force(S.arm(n, 'Q4', t0=t)['k'] * S.Y) - WT
    t = round(brentq(f, 0.8, 4, xtol=1e-5), 4)
    q = S.arm(n, 'Q4', t0=t)
    k, s = converged(t)
    design.append(dict(mesh=f'Q4, {n} across', t0=t, W_model=S.mating_force(q['k'] * S.Y),
                       eps_model=q['s_max'] * q['k'] * S.Y / S.E, W_true=S.mating_force(k * S.Y), eps_true=s * S.Y / S.E))
f = lambda t: S.mating_force(converged(round(t, 4))[0] * S.Y) - WT
t = round(brentq(f, 1.2, 3, xtol=1e-4), 4)
k, s = converged(t)
design.append(dict(mesh='QM6 converged', t0=t, W_model=S.mating_force(k * S.Y), eps_model=s * S.Y / S.E,
                   W_true=S.mating_force(k * S.Y), eps_true=s * S.Y / S.E))
OUT['design'] = design

# ------------------------------------------------------------------ 3. the root: wall, sharp corner, fillets
MS = [1, 2, 4, 8, 16, 32]
RS = [0.0, 0.25, 0.5, 1.0]
rootres = {r: [S.root(m, r, 'QM6') for m in MS] for r in RS}
OUT['root'] = {str(r): dict(Kt=[q['s1_max'] / q['s_nom'] for q in rootres[r]],
                            soft=rootres[r][-1]['delta'] * beam_c[0] ** -1,
                            eps_Y=[q['s1_max'] / q['delta'] * S.Y / S.E for q in rootres[r]],
                            k=1 / rootres[r][-1]['delta'], at=list(rootres[r][-1]['s1_at']),
                            ndof=rootres[r][-1]['ndof']) for r in RS}
OUT['root_elem_r0.5'] = {f: [S.root(m, 0.5, f)['s1_max'] / S.root(m, 0.5, f)['s_nom'] for m in MS] for f in FORMS}
OUT['root_taper'] = {str(r): dict(eps_Y=[(lambda q: q['s1_max'] / q['delta'] * S.Y / S.E)(S.root(m, r, 'QM6', taper=0.5)) for m in (8, 16, 32)],
                                  k=1 / S.root(32, r, 'QM6', taper=0.5)['delta']) for r in (0.5, 1.0)}
for r in (0.5, 1.0):
    OUT['root_taper'][str(r)]['W'] = S.mating_force(OUT['root_taper'][str(r)]['k'] * S.Y)
    OUT['root'][str(r)]['W'] = S.mating_force(OUT['root'][str(r)]['k'] * S.Y)
sl = np.array(OUT['root']['0.0']['Kt'])
OUT['sharp_growth'] = list(sl[1:] / sl[:-1])

# ------------------------------------------------------------------ figure G1
def draw(ax, nodes, elems, vals=None, vmax=None, lw=0.25):
    pc = PolyCollection([nodes[np.array(e) - 1] for e in elems], edgecolor='#555', linewidth=lw,
                        facecolor='#ece9e2' if vals is None else None, cmap='magma_r')
    if vals is not None:
        pc.set_array(vals); pc.set_clim(0, vmax)
    ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.axis('off')
    return pc


fig = plt.figure(figsize=(10, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[0.82, 1], hspace=0.2, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
q = S.root(2, 1.0, 'QM6')
draw(ax, q['nodes'], q['elems'], lw=0.3)
DC = '#222'
def dim(ax, p0, p1, label, off, ext_from=None, tx=0.0, ty=0.0, rot=0, ha='center', va='center'):
    """Dimension line from p0 to p1, shifted by off (dx, dy), with extension lines from the part."""
    p0, p1, off = np.array(p0, float), np.array(p1, float), np.array(off, float)
    q0, q1 = p0 + off, p1 + off
    u = off / (np.linalg.norm(off) + 1e-12)
    for p, q in ((p0, q0), (p1, q1)):
        if np.linalg.norm(q - p) > 1e-9:
            ax.plot(*np.c_[p + 0.12 * u, q + 0.18 * u], color=DC, lw=0.7)
    ax.annotate('', xy=q1, xytext=q0, arrowprops=dict(arrowstyle='<|-|>', color=DC, lw=0.8,
                                                      shrinkA=0, shrinkB=0, mutation_scale=9))
    m = 0.5 * (q0 + q1)
    ax.text(m[0] + tx, m[1] + ty, label, ha=ha, va=va, rotation=rot, fontsize=9.5, color=DC,
            bbox=dict(fc='white', ec='none', pad=0.6))

dim(ax, (0, -1), (12, -1), 'L = 12 mm', (0, -1.6), ty=-0.55)
dim(ax, (12, -1), (12, 1), 't = 2 mm', (1.0, 0), tx=0.4, ha='left')
dim(ax, (12, 1), (12, 2), 'Y = 1 mm (undercut)', (1.0, 0), tx=0.4, ha='left')
dim(ax, (10, 2), (12, 2), '2 mm', (0, 0.75), ty=0.45)
dim(ax, (-4, 5), (0, 5), '4 mm', (0, 0.75), ty=0.45)
dim(ax, (-4, -5), (-4, 5), '10 mm', (-1.1, 0), tx=-0.45, rot=90)
# clamped back face of the wall
for yy in np.linspace(-4.8, 4.8, 17):
    ax.plot([-4, -4.35], [yy, yy - 0.35], color=DC, lw=0.6)
ax.text(-2.0, -5.75, 'wall, clamped at the back', ha='center', fontsize=9.5)
# fillet radius
c = np.array([1.0, 2.0]); pt = c + np.array([-np.sqrt(0.5), -np.sqrt(0.5)])
ax.annotate('r = 1 mm', xy=pt, xytext=(2.6, 3.6), fontsize=9.5, color=DC, ha='center',
            arrowprops=dict(arrowstyle='-|>', color=DC, lw=0.8, shrinkA=2, shrinkB=0, mutation_scale=8))
# load
ax.annotate('', xy=(10.25, 2.08), xytext=(8.4, 4.4), arrowprops=dict(arrowstyle='-|>', color=COL['bad'], lw=1.8))
ax.text(8.6, 4.55, 'push from the mating part', color=COL['bad'], fontsize=9.5, ha='center', va='bottom')
ax.text(6.0, 0, 'arm', ha='center', va='center', fontsize=9.5, bbox=dict(fc='white', ec='none', pad=0.5))
ax.set_xlim(-7.5, 17.5); ax.set_ylim(-6.3, 6.6)
ax.set_title('(a) Root model, coarsest mesh. Arm width 5 mm out of the plane', fontsize=11)

ax = fig.add_subplot(gs[1, 0])
d = arm[1.0]
for f in ('Q4', 'QM6'):
    ax.plot(NS, d['k_ratio'][f], '-' + MK[f], color=COL[f], label=f'{f}: deflection force')
    ax.plot(NS, d['e_ratio'][f], '--' + MK[f], color=COL[f], mfc='white', label=f'{f}: strain at full undercut')
ax.axhline(1, color=COL['ref'], lw=1)
ax.set_xscale('log', base=2); ax.set_xticks(NS); ax.set_xticklabels(NS)
ax.set_xlabel('elements across the arm'); ax.set_ylabel('model / converged')
ax.set_title('(b) Force and strain for the same undercut')
ax.legend(frameon=False, fontsize=8.5)

ax = fig.add_subplot(gs[1, 1])
for tp, lab, c in ((1.0, 'constant, t = 2 mm', COL['Q4']), (0.5, 'tapered to 1 mm', COL['QM6'])):
    sx = arm[tp]['surf'][:, 0]
    ux = np.unique(np.round(sx, 9)); ue = np.array([arm[tp]['surf_eps'][np.abs(sx - u) < 1e-9].mean() for u in ux])
    keep = (ux >= 0.25) & (ux <= S.L - S.LH - 0.25)
    ax.plot(ux[keep], 100 * ue[keep], color=c, label=lab)
ax.axhline(100 * S.EPS_ALLOW, color=COL['bad'], lw=1, ls=':')
ax.text(9.8, 100 * S.EPS_ALLOW + 0.05, 'permissible 2.5 %', color=COL['bad'], ha='right', fontsize=9)
ax.set_xlabel('distance from the root  [mm]'); ax.set_ylabel('surface strain at full undercut  [%]')
ax.set_title('(c) Where the arm is strained'); ax.set_ylim(0, 2.9); ax.set_xlim(0, 10)
ax.legend(frameon=False, loc='lower left')
save(fig, 'G1_snapfit')

# ------------------------------------------------------------------ figure G2
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.25))
ax = axs[0]
hs = S.T0 / 2 / np.array(MS)
lab = {0.0: 'sharp corner', 0.25: 'r = 0.25 mm', 0.5: 'r = 0.5 mm', 1.0: 'r = 1 mm'}
cols = {0.0: COL['bad'], 0.25: '#8e5ea2', 0.5: COL['Q6'], 1.0: COL['QM6']}
for r in RS:
    ax.loglog(hs, OUT['root'][str(r)]['Kt'], '-o', ms=4, color=cols[r], label=lab[r])
ax.loglog(hs[2:], 1.9 * (hs[2:] / hs[3]) ** (-0.456), ':', color='#888', lw=1.2)
ax.text(hs[3] * 0.9, 1.9 * (hs[3] / hs[3]) ** (-0.456) * 1.22, r'slope $-0.456$', color='#666', fontsize=9, ha='right')
ax.invert_xaxis()
ax.set_xticks(hs); ax.set_xticklabels([f'{v:.2g}' for v in hs]); ax.minorticks_off()
ax.set_xlabel('element size at the root  [mm]'); ax.set_ylabel(r'peak stress / beam theory')
ax.set_yticks([1, 1.5, 2, 3]); ax.set_yticklabels(['1', '1.5', '2', '3'])
ax.set_title('(a) Peak stress at the root, QM6')
ax.legend(frameon=False, fontsize=8.5, loc='upper left')
ax = axs[1]
q = S.root(8, 0.5, 'QM6')
P = q['pts']
s1 = 0.5 * (P[:, 5] + P[:, 6]) + np.sqrt((0.5 * (P[:, 5] - P[:, 6])) ** 2 + P[:, 7] ** 2)
emax = np.array([s1[25 * k:25 * k + 25].max() for k in range(len(q['elems']))]) / q['s_nom']
pc = draw(ax, q['nodes'], q['elems'], emax, vmax=1.5, lw=0.2)
ax.set_xlim(-1.6, 2.4); ax.set_ylim(-0.3, 2.6); ax.axis('on'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.02); cb.set_label('largest principal stress / beam theory', fontsize=9)
ax.set_title('(b) Fillet r = 0.5 mm, upper corner')
save(fig, 'G2_root')

store('G', OUT)
