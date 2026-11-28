"""
Cantilever snap fit in a PC/ABS part.

Two models:
  arm(...)   the arm alone, root held like a beam root (ux = 0 on the root face, uy = 0 at
             the centre line only, so the root is free to contract sideways), a hook block at
             the tip, constant or tapered thickness. Used for stiffness, force and strain.
  root(...)  the arm joined to a wall, with a sharp inner corner or a fillet of radius r.
             Used for the peak stress at the root.

Units: mm, N, MPa. Plane stress, sheet thickness = arm width B.
All finite element numbers come from the Fortran program (fem.run).
"""
import numpy as np
import fem

E, NU = 2300.0, 0.35        # PC/ABS
B = 5.0                     # arm width (out of plane)
L = 12.0                    # arm length, wall to tip
T0 = 2.0                    # root thickness
LH = 2.0                    # hook length along the arm
H = 1.0                     # hook height = undercut
Y = 1.0                     # undercut: deflection needed to snap
EPS_ALLOW = 0.025           # permissible strain, one time assembly (PC/ABS)
MU, ALPHA = 0.5, np.radians(30.0)   # friction and ramp angle for the mating force


def thick(x, t0, taper):
    """Arm thickness. taper = tip thickness / root thickness."""
    return t0 * (1 - (1 - taper) * x / L)


def _orient(nodes, e):
    p = nodes[np.array(e) - 1]
    a = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    return tuple(e) if a > 0 else tuple(e[::-1])


def _cols(n, t0, aspect):
    """Node x positions along the arm: element length = aspect * t0 / n, with a node at L - LH."""
    le = aspect * t0 / n
    n1 = max(1, int(np.ceil((L - LH) / le)))
    n2 = max(1, int(np.ceil(LH / le)))
    return np.concatenate([np.linspace(0, L - LH, n1 + 1), np.linspace(L - LH, L, n2 + 1)[1:]])


# =================================================================== arm model
def arm(n, elem, t0=T0, taper=1.0, aspect=2.0, P=1.0, tag=''):
    """n = elements across the arm thickness at the root."""
    xs = _cols(n, t0, aspect)
    s = np.linspace(-1, 1, n + 1)
    nh = max(1, int(round(H / (t0 / n))))
    ytop_hook = thick(L, t0, taper) / 2 + H
    nodes, idx = [], {}
    for i, x in enumerate(xs):
        h = thick(x, t0, taper) / 2
        for j, sj in enumerate(s):
            idx[(i, j)] = len(nodes) + 1; nodes.append((x, sj * h))
        if x >= L - LH - 1e-12:
            for j in range(1, nh + 1):
                idx[(i, n + j)] = len(nodes) + 1
                nodes.append((x, h + (ytop_hook - h) * j / nh))
    nodes = np.array(nodes)
    elems = []
    for i in range(len(xs) - 1):
        for j in range(n + nh):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if all(k in idx for k in q):
                elems.append(_orient(nodes, [idx[k] for k in q]))
    root = [idx[(0, j)] for j in range(n + 1)]
    disp = [(k, 'UX', 0.0) for k in root]
    # uy = 0 at the centre line node, or the middle of the centre element for odd n
    if n % 2 == 0:
        disp.append((idx[(0, n // 2)], 'UY', 0.0))
    else:
        disp += [(idx[(0, n // 2)], 'UY', 0.0), (idx[(0, n // 2 + 1)], 'UY', 0.0)]
    # load: total P pushing the hook back (-y), spread on the hook top face
    top = [idx[(i, n + nh)] for i in range(len(xs)) if (i, n + nh) in idx]
    xt = nodes[np.array(top) - 1, 0]
    w = np.zeros(len(top)); seg = np.diff(xt); w[:-1] += seg / 2; w[1:] += seg / 2; w /= w.sum()
    forces = [(k, 'FY', -P * wi) for k, wi in zip(top, w)]
    name = f'snap_arm_{elem}_{n}_t{t0:g}_tp{taper:g}_a{aspect:g}{tag}'
    fem.write_input(name, nodes, elems, elem, E, NU, B, disp, forces)
    res = fem.run(name)
    u = res['u']
    res['delta'] = -np.sum(w * u[np.array(top) - 1, 1])      # work conjugate deflection
    res['k'] = P / res['delta']
    # bending stress on the root face (top and bottom surface points)
    pts = res['pts']
    m0 = np.abs(pts[:, 3]) < 1e-9
    st = pts[m0 & (np.abs(pts[:, 4] - t0 / 2) < 1e-9), 5].mean()
    sb = pts[m0 & (np.abs(pts[:, 4] + t0 / 2) < 1e-9), 5].mean()
    res['s_root'] = 0.5 * (st - sb)        # hook pushed down: top face in tension
    # largest bending stress anywhere on the top surface of the arm (outside the hook)
    on = (np.abs(pts[:, 4] - thick(pts[:, 3], t0, taper) / 2) < 1e-6) & (pts[:, 3] <= L - LH + 1e-9)
    i = np.argmax(np.where(on, pts[:, 5], -np.inf))
    res['s_max'], res['x_smax'] = pts[i, 5], pts[i, 3]
    res['surf'] = pts[on][np.argsort(pts[on, 3])][:, [3, 5]]
    res['nodes'], res['elems'], res['ndof'] = nodes, elems, 2 * len(nodes)
    res['P'] = P
    return res


# ---------------------------------------------------------------- beam theory for the arm
def beam_arm(t0=T0, taper=1.0, P=1.0, shear=True):
    """Work conjugate deflection and root stress for the load spread evenly on [L-LH, L].
    Hook part treated with thickness t + H (it is much stiffer, so this barely matters)."""
    x = np.linspace(0, L, 200001)
    q = P / LH
    a = L - LH
    M = np.where(x < a, P * (L - LH / 2 - x), q * (L - x) ** 2 / 2)
    V = np.where(x < a, P, q * (L - x))
    t = thick(x, t0, taper) + np.where(x < a, 0.0, H)
    I = B * t ** 3 / 12
    G = E / (2 * (1 + NU))
    d = np.trapezoid(M ** 2 / (P * E * I), x)
    if shear:
        d += np.trapezoid(V ** 2 / (P * 5 / 6 * G * B * t), x)
    s_root = 6 * P * (L - LH / 2) / (B * t0 ** 2)
    return d, s_root


def mating_force(P):
    """Push needed on the ramp to create the deflection force P."""
    return P * (MU + np.tan(ALPHA)) / (1 - MU * np.tan(ALPHA))


# =================================================================== root model
LW, HW = 4.0, 5.0     # wall: depth into the wall, half height of the wall face


def graded(length, s0, ratio=1.25, smax=None):
    """Node positions 0..length, first spacing about s0, growing by ratio up to smax."""
    smax = smax or length
    sizes, tot = [], 0.0
    s = s0
    while tot < length - 1e-12:
        sizes.append(s); tot += s; s = min(s * ratio, smax)
    sizes = np.array(sizes) * length / tot
    return np.concatenate([[0.0], np.cumsum(sizes)])


def tfi(bot, top, left, right):
    """Transfinite (Coons) patch from four node rows. bot/top: nu+1 points, left/right: nv+1."""
    nu, nv = len(bot) - 1, len(left) - 1
    def par(a, b):
        ca = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]; ca /= ca[-1]
        cb = np.r_[0, np.cumsum(np.hypot(*np.diff(b, axis=0).T))]; cb /= cb[-1]
        return 0.5 * (ca + cb)
    xi, eta = par(bot, top), par(left, right)
    X = np.zeros((nu + 1, nv + 1, 2))
    for i in range(nu + 1):
        for j in range(nv + 1):
            u, v = xi[i], eta[j]
            X[i, j] = ((1 - v) * bot[i] + v * top[i] + (1 - u) * left[j] + u * right[j]
                       - ((1 - u) * (1 - v) * bot[0] + u * (1 - v) * bot[-1]
                          + (1 - u) * v * top[0] + u * v * top[-1]))
    return X


def line(p, q, ts):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return np.array([p + (q - p) * t for t in ts])


def root_mesh(m, r, taper=1.0):
    """Top half of arm + wall, mirrored. m = elements across the arm half thickness.
    Returns nodes, elems, and tags of the tip face and clamped face nodes."""
    h = T0 / 2
    s0 = h / m                              # element size at the hot spot
    patches = []
    rows_arm = np.linspace(0, 1, m + 1)
    if r > 0:
        a = h + r
        # fillet patch F: O'(-a,0) C(r,0) Q(r,h) P(0,h+r)
        narc = max(2, int(np.ceil(0.5 * np.pi * r / s0 * 1.5)))
        phi = np.linspace(np.pi / 2, 0, narc + 1)           # from P to Q
        arc = np.c_[r * (1 - np.sin(phi)), h + r * (1 - np.cos(phi))]
        botF = line((-a, 0), (r, 0), np.linspace(0, 1, narc + 1))
        leftF = line((-a, 0), (0, h + r), rows_arm)
        rightF = line((r, 0), (r, h), rows_arm)
        patches.append(tfi(botF, arc, leftF, rightF))
        x_arm0 = r
        # wall patch W1: (-LW,0) (-a,0) (0,h+r) (-LW,h+r)
        tw = graded(LW, s0 * 1.5, 1.3, 2 * h)               # distances from P, going left
        xt = np.sort(-tw)
        xb = np.sort(-a - tw / LW * (LW - a))
        topW = np.c_[xt, np.full(len(xt), h + r)]
        botW = np.c_[xb, np.zeros(len(xb))]
        leftW = line((-LW, 0), (-LW, h + r), rows_arm)
        rightW = leftF
        patches.append(tfi(botW, topW, leftW, rightW))
        y_face0 = h + r
        xw_top = xt
    else:
        x_arm0 = 0.0
        xw_top = -np.sort(graded(LW, s0, 1.25, 2 * h))[::-1]
        xw_top = np.sort(xw_top)
        botW = np.c_[xw_top, np.zeros_like(xw_top)]
        topW = np.c_[xw_top, np.full(len(xw_top), h)]
        patches.append(tfi(botW, topW, line((-LW, 0), (-LW, h), rows_arm), line((0, 0), (0, h), rows_arm)))
        y_face0 = h
    # wall patch W2 above: x in [-LW, 0], y in [y_face0, HW]
    yw = y_face0 + graded(HW - y_face0, s0 * (1.5 if r > 0 else 1.0), 1.3, 2 * h)
    bot2 = np.c_[xw_top, np.full(len(xw_top), y_face0)]
    top2 = np.c_[xw_top, np.full(len(xw_top), HW)]
    patches.append(tfi(bot2, top2, np.c_[np.full(len(yw), -LW), yw], np.c_[np.zeros(len(yw)), yw]))
    # arm patch: x in [x_arm0, L], rows uniform across the half thickness
    xa = x_arm0 + graded(L - LH - x_arm0, s0 * (1.5 if r > 0 else 1.0), 1.25, max(h, 2 * s0))
    ht = lambda x: h * (1 - (1 - taper) * (np.asarray(x) - x_arm0) / (L - x_arm0))   # taper starts after the fillet
    bA = np.c_[xa, np.zeros_like(xa)]; tA = np.c_[xa, ht(xa)]
    patches.append(tfi(bA, tA, line((x_arm0, 0), (x_arm0, h), rows_arm), line((L - LH, 0), (L - LH, ht(L - LH)), rows_arm)))
    # hook end of the arm, x in [L-LH, L], and the hook block on top (top half only)
    nhx = max(2, int(np.ceil(LH / max(h, 2 * s0))))
    xh = np.linspace(L - LH, L, nhx + 1)
    patches.append(tfi(np.c_[xh, 0 * xh], np.c_[xh, ht(xh)],
                       line((L - LH, 0), (L - LH, ht(L - LH)), rows_arm), line((L, 0), (L, ht(L)), rows_arm)))
    nhy = max(1, int(round(H / s0)))
    ytop = ht(L) + H
    hook = tfi(np.c_[xh, ht(xh)], np.c_[xh, ytop + 0 * xh],
               line((L - LH, ht(L - LH)), (L - LH, ytop), np.linspace(0, 1, nhy + 1)),
               line((L, ht(L)), (L, ytop), np.linspace(0, 1, nhy + 1)))
    # assemble with mirror
    key = {}; nodes = []; elems = []
    def nid(p):
        k = (round(p[0], 9), round(p[1], 9))
        if k not in key:
            key[k] = len(nodes) + 1; nodes.append((p[0], p[1]))
        return key[k]
    for sgn in (1, -1):
        for X in patches:
            Xs = X.copy(); Xs[..., 1] *= sgn
            nu, nv = X.shape[0] - 1, X.shape[1] - 1
            ids = [[nid(Xs[i, j]) for j in range(nv + 1)] for i in range(nu + 1)]
            for i in range(nu):
                for j in range(nv):
                    elems.append([ids[i][j], ids[i + 1][j], ids[i + 1][j + 1], ids[i][j + 1]])
    ids = [[nid(hook[i, j]) for j in range(hook.shape[1])] for i in range(hook.shape[0])]
    for i in range(hook.shape[0] - 1):
        for j in range(hook.shape[1] - 1):
            elems.append([ids[i][j], ids[i + 1][j], ids[i + 1][j + 1], ids[i][j + 1]])
    nodes = np.array(nodes)
    elems = [_orient(nodes, e) for e in elems]
    return nodes, elems


def root(m, r, elem, P=1.0, taper=1.0):
    nodes, elems = root_mesh(m, r, taper)
    h = T0 / 2
    ytop = h * taper + H
    clamp = [k + 1 for k, (x, y) in enumerate(nodes) if abs(x + LW) < 1e-9]
    tip = [k + 1 for k, (x, y) in enumerate(nodes) if abs(y - ytop) < 1e-9 and x > L - LH - 1e-9]   # hook top face
    yt = nodes[np.array(tip) - 1, 0]; o = np.argsort(yt); tip = list(np.array(tip)[o]); yt = yt[o]
    w = np.zeros(len(tip)); seg = np.diff(yt); w[:-1] += seg / 2; w[1:] += seg / 2; w /= w.sum()
    disp = [(k, d, 0.0) for k in clamp for d in ('UX', 'UY')]
    forces = [(k, 'FY', -P * wi) for k, wi in zip(tip, w)]
    name = f'snap_root_{elem}_m{m}_r{r:g}_hook' + (f'_tp{taper:g}' if taper != 1 else '')
    fem.write_input(name, nodes, elems, elem, E, NU, B, disp, forces)
    res = fem.run(name)
    pts = res['pts']
    s1 = 0.5 * (pts[:, 5] + pts[:, 6]) + np.sqrt((0.5 * (pts[:, 5] - pts[:, 6])) ** 2 + pts[:, 7] ** 2)
    near = (pts[:, 3] > -1.0) & (pts[:, 3] < 2.0 + r)
    i = np.argmax(np.where(near, s1, -np.inf))
    res['s1_max'], res['s1_at'] = s1[i], pts[i, 3:5]
    res['delta'] = -np.sum(w * res['u'][np.array(tip) - 1, 1])
    res['s_nom'] = 6 * P * (L - LH / 2) / (B * T0 ** 2)   # beam theory stress at the wall face
    res['nodes'], res['elems'], res['ndof'] = nodes, elems, 2 * len(nodes)
    return res
