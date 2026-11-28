"""
Meshes, exact solutions and error measures for the realistic examples (group E).

Every finite element number still comes from the Fortran program (fem.run).
This file only builds the input (geometry, supports, loads) and evaluates the
results against exact solutions where one exists.
"""
import numpy as np
import fem

# 5 x 5 points per element written by pointstress.f90 (xi, eta = -1, -0.5, 0, 0.5, 1).
# Boole's rule on these points integrates polynomials up to degree 5 exactly.
Q5 = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
W5 = np.array([7, 32, 12, 32, 7]) / 90.0 * 2.0


def cmat(E, nu, pstrain=False):
    if pstrain:
        f = E / ((1 + nu) * (1 - 2 * nu))
        return f * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])
    return E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def detj(xe, xi, eta):
    X = xe.reshape(4, 2)
    xn = np.array([-1, 1, 1, -1.0]); en = np.array([-1, -1, 1, 1.0])
    dN = 0.25 * np.array([xn * (1 + en * eta), en * (1 + xn * xi)])
    return np.linalg.det(dN @ X)


def energy_error(res, nodes, elems, exact, E, nu):
    """Relative error in the energy norm, ||sigma_h - sigma|| / ||sigma||, with
    ||s||^2 = integral of s^T C^-1 s over the mesh. sigma_h is the Fortran stress
    at the 25 points per element (bumps included), sigma the exact stress there."""
    Ci = np.linalg.inv(cmat(E, nu))
    pts = res['pts']
    num = den = 0.0
    nodes = np.asarray(nodes, float)
    for k, e in enumerate(elems):
        xe = nodes[np.array(e) - 1].ravel()
        P = pts[25 * k:25 * k + 25]
        sh = P[:, 5:8]
        se = exact(P[:, 3], P[:, 4])
        d = sh - se
        w = np.array([W5[a] * W5[b] * detj(xe, Q5[a], Q5[b]) for a in range(5) for b in range(5)])
        num += np.sum(w * np.einsum('ij,jk,ik->i', d, Ci, d))
        den += np.sum(w * np.einsum('ij,jk,ik->i', se, Ci, se))
    return np.sqrt(num / den)


def traction_loads(nodes, edges, stress):
    """Consistent nodal forces f_a = int N_a (sigma n) ds on straight boundary edges
    (pairs of node numbers, walked with the material on the left), 3 point Gauss."""
    nodes = np.asarray(nodes, float)
    F = np.zeros((len(nodes), 2))
    g, w = np.polynomial.legendre.leggauss(3)
    for a, b in edges:
        pa, pb = nodes[a - 1], nodes[b - 1]
        d = pb - pa; Ls = np.hypot(*d)
        n = np.array([d[1], -d[0]]) / Ls
        for gi, wi in zip(g, w):
            s = (gi + 1) / 2
            p = pa + s * d
            sx, sy, txy = stress(np.array([p[0]]), np.array([p[1]]))[0]
            t = np.array([[sx, txy], [txy, sy]]) @ n
            F[a - 1] += wi / 2 * Ls * (1 - s) * t
            F[b - 1] += wi / 2 * Ls * s * t
    return F


def force_list(F, tol=1e-15):
    return [(k + 1, d, F[k, c]) for k in range(len(F)) for c, d in enumerate(('FX', 'FY')) if abs(F[k, c]) > tol]


def point_stress(res, x, y, tol=1e-9):
    """All element stresses (sx, sy, txy) evaluated at the point (x, y) (it must be one of
    the 25 points of the elements, for example a node). One row per element touching it."""
    P = res['pts']
    m = (np.abs(P[:, 3] - x) < tol) & (np.abs(P[:, 4] - y) < tol)
    return P[m, 5:8]


def rate(h, err, k=3):
    """Slope of log(err) against log(h) over the last k meshes."""
    return np.polyfit(np.log(h[-k:]), np.log(np.abs(err[-k:])), 1)[0]


def renumber(nodes, elems):
    used = sorted({n for e in elems for n in e})
    new = {o: i + 1 for i, o in enumerate(used)}
    return np.asarray(nodes, float)[np.array(used) - 1], [tuple(new[n] for n in e) for e in elems], new


# =================================================================== E1 Cook's membrane
def cook_mesh(n):
    """Tapered panel (0,0) (48,44) (48,60) (0,44), n x n elements."""
    nodes = []
    for i in range(n + 1):
        x = 48.0 * i / n
        yb, yt = 44.0 * x / 48.0, 44.0 + 16.0 * x / 48.0
        for j in range(n + 1):
            nodes.append((x, yb + (yt - yb) * j / n))
    nid = lambda i, j: i * (n + 1) + j + 1
    elems = [(nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)) for i in range(n) for j in range(n)]
    return np.array(nodes), elems, nid


def cook(n, elem, pstrain=False, nu_pe=0.499999975):
    """Clamped left edge, total vertical force F spread evenly on the right edge.
    Plane stress: E = 1, nu = 1/3, F = 1 (literature value at the middle of the loaded edge: 23.96).
    Nearly incompressible plane strain: same shear modulus, nu = 0.499999975 (literature: 16.442).
    Returns the vertical displacement of the middle of the loaded edge (48, 52) and of the top corner."""
    E, nu, F = (0.75 * (1 + nu_pe), nu_pe, 1.0) if pstrain else (1.0, 1 / 3, 1.0)   # shear modulus 0.375 in both
    nodes, elems, nid = cook_mesh(n)
    disp = [(nid(0, j), d, 0.0) for j in range(n + 1) for d in ('UX', 'UY')]
    forces = [(nid(n, j), 'FY', F / n * (0.5 if j in (0, n) else 1.0)) for j in range(n + 1)]
    name = f'cook_{"pe" if pstrain else "ps"}_{elem}_{n}' + (f'_nu{nu_pe:g}' if pstrain else '')
    fem.write_input(name, nodes, elems, elem, E, nu, 1.0, disp, forces, pstrain=pstrain)
    res = fem.run(name)
    res['vC'] = res['u'][nid(n, n) - 1, 1]
    res['vQ'] = res['u'][nid(n, n // 2) - 1, 1]
    res['nodes'], res['elems'] = nodes, elems
    return res


# =================================================================== E2 plate with a hole (Kirsch)
HOLE_A, HOLE_B = 1.0, 4.0


def kirsch_stress(x, y, a=HOLE_A, s0=1.0):
    """Exact stresses in an infinite plate with a circular hole of radius a, remote stress s0 in x."""
    r = np.hypot(x, y); t = np.arctan2(y, x)
    q2, q4 = a ** 2 / r ** 2, a ** 4 / r ** 4
    sx = s0 * (1 - q2 * (1.5 * np.cos(2 * t) + np.cos(4 * t)) + 1.5 * q4 * np.cos(4 * t))
    sy = s0 * (-q2 * (0.5 * np.cos(2 * t) - np.cos(4 * t)) - 1.5 * q4 * np.cos(4 * t))
    txy = s0 * (-q2 * (0.5 * np.sin(2 * t) + np.sin(4 * t)) + 1.5 * q4 * np.sin(4 * t))
    return np.column_stack([sx, sy, txy])


def hole_mesh(n, a=HOLE_A, b=HOLE_B, grade=1.5):
    """Quarter of a square plate (side 2b) with a hole of radius a. 2n elements around
    the quarter circle, n from the hole to the outer edge, graded towards the hole.
    The grading is the same function on every mesh, so refinement keeps the element shapes."""
    nodes = []
    for k in range(2 * n + 1):
        th = 0.5 * np.pi * k / (2 * n)
        pin = a * np.array([np.cos(th), np.sin(th)])
        pout = np.array([b, b * np.tan(th)]) if k <= n else np.array([b / np.tan(th) if k < 2 * n else 0.0, b])
        for j in range(n + 1):
            s = (j / n) ** grade
            nodes.append(pin + s * (pout - pin))
    nid = lambda k, j: k * (n + 1) + j + 1
    elems = [(nid(k, j), nid(k, j + 1), nid(k + 1, j + 1), nid(k + 1, j)) for k in range(2 * n) for j in range(n)]
    return np.array(nodes), elems, nid


def hole(n, elem, E=1.0, nu=0.3):
    nodes, elems, nid = hole_mesh(n)
    # symmetry: v = 0 on y = 0 (k = 0), u = 0 on x = 0 (k = 2n)
    disp = [(nid(0, j), 'UY', 0.0) for j in range(n + 1)] + [(nid(2 * n, j), 'UX', 0.0) for j in range(n + 1)]
    # exact Kirsch tractions on the outer edges, walked with the material on the left
    edges = [(nid(k, n), nid(k + 1, n)) for k in range(2 * n)]
    F = traction_loads(nodes, edges, kirsch_stress)
    name = f'hole_{elem}_{n}'
    fem.write_input(name, nodes, elems, elem, E, nu, 1.0, disp, force_list(F))
    res = fem.run(name)
    res['nodes'], res['elems'], res['nid'] = nodes, elems, nid
    res['Kt'] = point_stress(res, 0.0, HOLE_A)[:, 0].max()
    res['err'] = energy_error(res, nodes, elems, kirsch_stress, E, nu)
    return res


# =================================================================== E3 thick curved beam
CB_A, CB_B = 3.0, 4.0


def curved_coeffs(a=CB_A, b=CB_B, P=1.0):
    """Timoshenko and Goodier, curved bar bent by a force at the end: stress function
    phi = (A r^3 + B/r + C r + D r ln r) sin(theta). sigma_r and tau vanish on r = a and r = b,
    and the shear on the end theta = 0 adds up to P."""
    g = lambda r: [2 * r, -2 / r ** 3, 1 / r]          # sigma_r / sin(theta) = 2Ar - 2B/r^3 + D/r
    M = np.array([g(a), g(b), [b ** 2 - a ** 2, 1 / b ** 2 - 1 / a ** 2, np.log(b / a)]])
    return np.linalg.solve(M, [0.0, 0.0, P])


def curved_stress(x, y, a=CB_A, b=CB_B):
    A, B, D = curved_coeffs(a, b)
    r = np.hypot(x, y); t = np.arctan2(y, x)
    sr = (2 * A * r - 2 * B / r ** 3 + D / r) * np.sin(t)
    st = (6 * A * r + 2 * B / r ** 3 + D / r) * np.sin(t)
    tr = -(2 * A * r - 2 * B / r ** 3 + D / r) * np.cos(t)
    c, s = np.cos(t), np.sin(t)
    return np.column_stack([sr * c * c + st * s * s - 2 * tr * s * c,
                            sr * s * s + st * c * c + 2 * tr * s * c,
                            (sr - st) * s * c + tr * (c * c - s * s)])


def curved_mesh(nt, nr, a=CB_A, b=CB_B):
    nodes = []
    for k in range(nt + 1):
        th = 0.5 * np.pi * k / nt
        for j in range(nr + 1):
            r = a + (b - a) * j / nr
            nodes.append((r * np.cos(th), r * np.sin(th)))
    nid = lambda k, j: k * (nr + 1) + j + 1
    elems = [(nid(k, j), nid(k, j + 1), nid(k + 1, j + 1), nid(k + 1, j)) for k in range(nt) for j in range(nr)]
    return np.array(nodes), elems, nid


def curved(nt, nr, elem, E=1000.0, nu=0.3):
    """Quarter ring a < r < b. Exact tractions on both ends (inner and outer edge are free),
    only rigid body motion held, so the exact elasticity solution is the answer."""
    nodes, elems, nid = curved_mesh(nt, nr)
    edges = [(nid(0, j), nid(0, j + 1)) for j in range(nr)]               # end theta = 0
    edges += [(nid(nt, j + 1), nid(nt, j)) for j in range(nr)]            # end theta = 90 deg
    F = traction_loads(nodes, edges, curved_stress)
    i0, i1 = nid(nt, 0), nid(nt, nr)                                      # the two corners of the 90 deg end
    disp = [(i0, 'UX', 0.0), (i0, 'UY', 0.0), (i1, 'UX', 0.0)]
    name = f'curved_{elem}_{nt}x{nr}'
    fem.write_input(name, nodes, elems, elem, E, nu, 1.0, disp, force_list(F))
    res = fem.run(name)
    res['nodes'], res['elems'], res['nid'] = nodes, elems, nid
    res['err'] = energy_error(res, nodes, elems, curved_stress, E, nu)
    res['s_inner'] = point_stress(res, 0.0, CB_A)[:, 0].mean()   # hoop stress = sigma_x on the end x = 0
    res['s_outer'] = point_stress(res, 0.0, CB_B)[:, 0].mean()
    return res


# =================================================================== E4 L-shaped bracket
def lbracket_mesh(n):
    """L shape: [0,2] x [0,2] without the square (1,2) x (1,2). Square elements of size 1/n.
    The inner (re-entrant) corner is at (1, 1)."""
    N = 2 * n
    nodes = [(i / n, j / n) for i in range(N + 1) for j in range(N + 1)]
    nid = lambda i, j: i * (N + 1) + j + 1
    elems = [(nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1))
             for i in range(N) for j in range(N) if not (i >= n and j >= n)]
    nodes, elems, new = renumber(nodes, elems)
    return nodes, elems, (lambda i, j: new[nid(i, j)])


def lbracket(n, elem, E=1000.0, nu=0.3, P=1.0):
    """Top of the vertical arm (y = 2) clamped, total force P downwards spread on the
    end of the horizontal arm (x = 2)."""
    nodes, elems, nid = lbracket_mesh(n)
    disp = [(nid(i, 2 * n), d, 0.0) for i in range(n + 1) for d in ('UX', 'UY')]
    forces = [(nid(2 * n, j), 'FY', -P / n * (0.5 if j in (0, n) else 1.0)) for j in range(n + 1)]
    name = f'lbr_{elem}_{n}'
    fem.write_input(name, nodes, elems, elem, E, nu, 1.0, disp, forces)
    res = fem.run(name)
    res['nodes'], res['elems'] = nodes, elems
    tip = [nid(2 * n, j) - 1 for j in range(n + 1)]
    res['tip'] = -res['u'][tip, 1].mean()
    s = point_stress(res, 1.0, 1.0)
    vm = np.sqrt(s[:, 0] ** 2 - s[:, 0] * s[:, 1] + s[:, 1] ** 2 + 3 * s[:, 2] ** 2)
    res['corner_vm'] = vm.max()
    s2 = point_stress(res, 0.5, 0.5)   # a point away from the corner, inside the bend
    res['far_sy'] = s2[:, 1].mean()
    return res
