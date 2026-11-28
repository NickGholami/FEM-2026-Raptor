"""
Compliant positioning stage: a platform carried by two legs that bend.
Leaf version: the legs are thin leaf springs.
Notch version: the legs are stiff bars with a circular notch hinge at each end.

Units: mm, N, MPa. Plane stress with sheet thickness W. Aluminium.
All finite element numbers come from the Fortran program (fem.run).
"""
import numpy as np
import fem

E, NU, W = 70000.0, 0.33, 1.0         # aluminium, sheet thickness 1 mm
F = 1.0                               # lateral force on the platform [N]

# geometry shared by both stages
L = 40.0           # leg length
GAP = 30.0         # clear distance between the two legs
HP = 8.0           # platform height

# leaf stage
B = 1.0            # leaf thickness

# notch stage
R, TN = 5.0, 1.0   # notch radius, thinnest neck
BN = TN + 2 * R    # leg width (the notch circles touch the leg edges)
YC = (R + 1.0, L - R - 1.0)   # notch centres (1 mm of full width at each end)


def halfwidth(y, kind):
    if kind == 'leaf':
        return np.full_like(np.asarray(y, float), B / 2)
    h = np.full_like(np.asarray(y, float), BN / 2)
    for yc in YC:
        d = np.asarray(y, float) - yc
        m = np.abs(d) < R
        h = np.where(m, TN / 2 + R - np.sqrt(np.maximum(R ** 2 - d ** 2, 0)), h)
    return h


def ycoords(kind, n):
    """Node heights along the legs. n is the number of elements across the leg."""
    if kind == 'leaf':
        m = int(round(L / (4 * B / n)))           # element aspect ratio 4 in the leaf
        return np.linspace(0, L, m + 1)
    # notch: dense at the neck, coarse in the stiff middle part
    nn = 4 * n                                     # elements over one notch (2R)
    u = np.linspace(-1, 1, nn + 1)
    notch = lambda yc: yc + R * np.sinh(2.2 * u) / np.sinh(2.2)
    segs = [np.linspace(0, YC[0] - R, 2), notch(YC[0]),
            np.linspace(YC[0] + R, YC[1] - R, max(3, n) + 1), notch(YC[1]),
            np.linspace(YC[1] + R, L, 2)]
    y = np.concatenate(segs)
    return np.unique(np.round(y, 12))


def stage(kind, n, elem, nplat=None, force=F):
    """Build, run and post-process one stage. n = elements across a leg."""
    width = B if kind == 'leaf' else BN
    x_left = 0.0
    x_right = width + GAP
    s = np.linspace(-1, 1, n + 1)                         # across a leg
    ng = max(2, int(round(GAP / (width / n) / 4)))        # gap columns in the platform
    yl = ycoords(kind, n)
    npl = nplat or max(2, n)
    yp = np.linspace(L, L + HP, npl + 1)[1:]
    ys = np.concatenate([yl, yp])
    # columns: (kind, parameter) -> x(y)
    cols = [('leg', x_left + width / 2, si) for si in s] + \
           [('gap', x_left + width + GAP * k / ng, None) for k in range(1, ng)] + \
           [('leg', x_right + width / 2, si) for si in s]
    nodes, idx = [], {}
    for j, y in enumerate(ys):
        hw = halfwidth(np.array([min(y, L)]), kind)[0] if y <= L else width / 2
        for i, (ck, xc, si) in enumerate(cols):
            if ck == 'gap' and y < L - 1e-12:
                continue
            x = xc + si * hw if ck == 'leg' else xc
            idx[(i, j)] = len(nodes) + 1
            nodes.append((x, y))
    elems = []
    nyl = len(yl)
    for j in range(len(ys) - 1):
        for i in range(len(cols) - 1):
            in_leg = j < nyl - 1
            if in_leg:
                ok = cols[i][0] == 'leg' and cols[i + 1][0] == 'leg' and abs(cols[i][1] - cols[i + 1][1]) < 1e-12
            else:
                ok = True
            if ok and all(k in idx for k in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]):
                elems.append((idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))
    nodes = np.array(nodes)
    base = [k + 1 for k, (x, y) in enumerate(nodes) if abs(y) < 1e-12]
    top = [k + 1 for k, (x, y) in enumerate(nodes) if abs(y - (L + HP)) < 1e-12]
    disp = [(k, d, 0.0) for k in base for d in ('UX', 'UY')]
    # lateral force spread evenly over the top edge of the platform
    xt = np.array([nodes[k - 1, 0] for k in top]); o = np.argsort(xt); top = list(np.array(top)[o]); xt = xt[o]
    wts = np.zeros(len(top)); seg = np.diff(xt)
    wts[:-1] += seg / 2; wts[1:] += seg / 2; wts *= force / wts.sum()
    forces = [(k, 'FX', w_) for k, w_ in zip(top, wts)]
    name = f'flex_{kind}_{elem}_{n}'
    fem.write_input(name, nodes, elems, elem, E, NU, W, disp, forces)
    res = fem.run(name)
    u = res['u']
    ti = np.array(top) - 1
    res['delta'] = u[ti, 0].mean()
    res['k'] = force / res['delta']
    res['tilt'] = np.polyfit(nodes[ti, 0], u[ti, 1], 1)[0]          # platform rotation [rad]
    res['nodes'], res['elems'], res['ndof'] = nodes, elems, 2 * len(nodes)
    P = res['pts']
    vm = np.sqrt(P[:, 5] ** 2 - P[:, 5] * P[:, 6] + P[:, 6] ** 2 + 3 * P[:, 7] ** 2)
    leg = P[:, 4] <= L
    res['vm_max'] = vm[leg].max()
    res['vm_pts'] = vm
    return res


# ---------------------------------------------------------------- references
def k_leaf_beam():
    I = W * B ** 3 / 12
    return 2 * 12 * E * I / L ** 3          # two guided leaves


def sigma_leaf_beam(force=F):
    """Root bending stress of a guided leaf, M = (force/2) L / 2."""
    M = force / 2 * L / 2
    return M * (B / 2) / (W * B ** 3 / 12)


def hinge_compliance(simple=False):
    """Rotational compliance of one circular notch hinge.
    simple: Paros and Weisbord's thin hinge formula. Otherwise the beam theory integral
    of 12/(E W t(x)^3) over the notch, which is what their full formula evaluates."""
    if simple:
        K = 2 * E * W * TN ** 2.5 / (9 * np.pi * np.sqrt(R))
        return 1 / K
    x = np.linspace(-R, R, 20001)
    t = 2 * (TN / 2 + R - np.sqrt(R ** 2 - x ** 2))
    return np.trapezoid(12 / (E * W * t ** 3), x)


def k_notch_beam(simple=False):
    l = YC[1] - YC[0]                     # distance between the hinge centres
    return 4 / hinge_compliance(simple) / l ** 2
