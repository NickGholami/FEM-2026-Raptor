"""
Independent Python version of the Q4, Q6 and QM6 elements, written from the
formulas (Cook 6.6, 6.7), not from the Fortran. Used for two checks:
it must give the same element matrices as the Fortran code, and it lets us
keep the bumps as global unknowns (no condensation) to check that static
condensation changes nothing. It is also used to draw the bump shapes.
"""
import numpy as np

GP = np.array([-1.0, 1.0]) / np.sqrt(3.0)
XI_N = np.array([-1, 1, 1, -1.0]); ETA_N = np.array([-1, -1, 1, 1.0])


def cmat(E, nu):
    return E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def shape(xe, xi, eta):
    N = 0.25 * (1 + XI_N * xi) * (1 + ETA_N * eta)
    dN = 0.25 * np.array([XI_N * (1 + ETA_N * eta), ETA_N * (1 + XI_N * xi)])  # d/dxi, d/deta
    X = xe.reshape(4, 2)
    J = dN @ X
    Gam = np.linalg.inv(J)
    dNx = Gam @ dN
    B = np.zeros((3, 8))
    B[0, 0::2] = dNx[0]; B[1, 1::2] = dNx[1]
    B[2, 0::2] = dNx[1]; B[2, 1::2] = dNx[0]
    return N, B, np.linalg.det(J), Gam


def gmat(xi, eta, Gam):
    d1 = Gam @ np.array([-2 * xi, 0.0])   # P1 = 1 - xi^2
    d2 = Gam @ np.array([0.0, -2 * eta])  # P2 = 1 - eta^2
    return np.array([[d1[0], d2[0], 0, 0],
                     [0, 0, d1[1], d2[1]],
                     [d1[1], d2[1], d1[0], d2[0]]])


def gbar(xe):
    s, A = np.zeros((3, 4)), 0.0
    for xi in GP:
        for eta in GP:
            _, _, dJ, Gam = shape(xe, xi, eta)
            s += gmat(xi, eta, Gam) * dJ; A += dJ
    return s / A


def blocks(xe, E, nu, t, form):
    C = cmat(E, nu)
    gb = gbar(xe) if form == 'QM6' else np.zeros((3, 4))
    krr = np.zeros((8, 8)); krc = np.zeros((8, 4)); kcc = np.zeros((4, 4))
    for xi in GP:
        for eta in GP:
            _, B, dJ, Gam = shape(xe, xi, eta)
            G = gmat(xi, eta, Gam) - gb
            krr += B.T @ C @ B * dJ * t
            krc += B.T @ C @ G * dJ * t
            kcc += G.T @ C @ G * dJ * t
    return krr, krc, kcc


def ke(xe, E, nu, t, form):
    krr, krc, kcc = blocks(xe, E, nu, t, form)
    if form == 'Q4':
        return krr
    return krr - krc @ np.linalg.solve(kcc, krc.T)


def bumps(xe, de, E, nu, form):
    if form == 'Q4':
        return np.zeros(4)
    _, krc, kcc = blocks(xe, E, nu, 1.0, form)
    return -np.linalg.solve(kcc, krc.T @ de)


def field(xe, de, a, xi, eta):
    """Position and displacement of the point (xi, eta), bumps included."""
    N, _, _, _ = shape(xe, xi, eta)
    X = xe.reshape(4, 2); D = de.reshape(4, 2)
    p = N @ X
    u = N @ D + np.array([(1 - xi ** 2) * a[0] + (1 - eta ** 2) * a[1],
                          (1 - xi ** 2) * a[2] + (1 - eta ** 2) * a[3]])
    return p, u
