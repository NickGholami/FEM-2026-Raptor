import numpy             as np
import scipy.sparse      as sps
import scipy.linalg      as spl
import matplotlib.pyplot as plt
import re
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plotsupports    import plotsupports
from src.plotloads       import plotloads

np.set_printoptions(precision=3, suppress=True)


class Fea:
    def __init__(self, input_file):
        # Read input in the standard Matlab format and convert to python variables
        with open(input_file, 'r') as file:
            inp = file.read()

        # scalars first (nincr, Pfinal, ...) because the matrices can use them by name
        matches = re.findall(r'(?:\n|^)\s*(\w+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?:;|\n)', inp, re.DOTALL)
        for name, content in matches:
            setattr(self, name, float(content.strip()))

        def number(token):
            # a matrix entry is either a number or the name of a scalar from above
            sign = -1.0 if token.startswith('-') else 1.0
            token = token.lstrip('+-')
            if hasattr(self, token):
                return sign * float(getattr(self, token))
            return sign * float(token)

        matches = re.findall(r'(?:\n|^)\s*(\w+)\s*=\s*\[\s*([\s\S]*?)\s*\]', inp, re.DOTALL)
        for name, content in matches:
            vals = content.strip().split('\n')
            vals = np.array([[number(val) for val in row.strip().split()] for row in vals])
            setattr(self, name, vals)

        for requiredvar in ("X", "IX", "mprop", "bound", "loads", "plotdof", "nincr"):
            assert hasattr(self, requiredvar), \
                   f"Error in input file. Could not read variable {requiredvar}."
        X, IX, mprop = self.X, self.IX, self.mprop
        bound, loads = self.bound, self.loads

        neqn = 2 * X.shape[0]   # number of DOFs (2 per node)
        ne = IX.shape[0]        # number of elements
        print(f'Number of DOF {neqn} Number of elements {ne}')

        P = buildload(neqn, loads)   # the final (total) load
        nincr = int(self.nincr)
        pdof = int(self.plotdof) - 1
        method = int(getattr(self, 'method', 0))   # 0 = run all of them
        print(f'Non-linear analysis, {nincr} increments, method = {method}')

        if method in (0, 3, 4):
            assert hasattr(self, 'imax'), "Newton-Raphson needs 'imax' in the input file"
            imax = int(self.imax)
            eps_stop = float(getattr(self, 'eps_stop', 1e-8))

        curves = []   # (name, history) for the force-displacement plot

        if method in (0, 1):
            D, hist = euler(X, IX, mprop, bound, P, nincr, pdof)
            print_residual('Euler', X, IX, mprop, bound, D, P)
            curves.append(('Euler', hist))

        if method in (0, 2):
            D, hist = euler_correction(X, IX, mprop, bound, P, nincr, pdof)
            print_residual('Euler + correction', X, IX, mprop, bound, D, P)
            curves.append(('Euler + correction', hist))

        if method in (0, 3):
            D, hist = newton_raphson(X, IX, mprop, bound, P, nincr, imax, eps_stop, pdof)
            print_residual('Newton-Raphson', X, IX, mprop, bound, D, P)
            curves.append(('Newton-Raphson', hist))

        if method in (0, 4):
            D, hist = modified_newton_raphson(X, IX, mprop, bound, P, nincr, imax, eps_stop, pdof)
            print_residual('Modified Newton-Raphson', X, IX, mprop, bound, D, P)
            curves.append(('Modified NR', hist))

        # D is from the last method that ran
        strain, stress = recover(X, IX, mprop, D)

        # the analytical solution is only for the single bar made of 2 elements
        analytical = analytical_curve(X, IX, mprop, curves[-1][1]) if ne == 2 else None
        PlotForceDisplacement(curves, analytical)
        PlotStructure(X, IX, neqn, bound, loads, D, stress)


# ---------------------------------------------------------------------
# Funtioner der lbvier brugt af alle metoderne
# ---------------------------------------------------------------------

def global_dof(node, local_dof):
    # node and local_dof are numbered from 1, the result from 0
    return 2*(node - 1) + (local_dof - 1)


def fixed_dofs(bound):
    return [global_dof(int(node), int(ldof)) for node, ldof, _ in bound]


def element(X, IX, mprop, e):
    # dofs, B0, length, area and rubber constants for element e
    n1, n2, propno = IX[e].astype(int)
    E, A, c1, c2, c3, c4 = mprop[propno - 1]

    dx = X[n2-1, 0] - X[n1-1, 0]
    dy = X[n2-1, 1] - X[n1-1, 1]
    L0 = np.sqrt(dx**2 + dy**2)

    B0 = np.array([[-dx], [-dy], [dx], [dy]]) / L0**2
    edof = [2*n1-2, 2*n1-1, 2*n2-2, 2*n2-1]

    return edof, B0, L0, A, (c1, c2, c3, c4)


def buildload(neqn, loads):
    P = np.zeros((neqn, 1))
    for node, local_dof, force in loads:
        P[global_dof(int(node), int(local_dof))] = force
    return P


def enforce(K, P, bound):
    # Put the known displacements into P, then zero the rows/columns
    # of the constrained dofs in K and put 1 on the diagonal
    K = K.tolil()
    dofs = []

    for i in range(bound.shape[0]):
        node = int(bound[i, 0])
        ldof = int(bound[i, 1])
        disp = bound[i, 2]        # prescribed displacement
        dof = global_dof(node, ldof)
        dofs.append(dof)

        # move the known displacement over to the right hand side
        column = K[:, dof].toarray()
        column[dof] = 0
        P = P - disp * column
        P[dof] = disp

    for dof in dofs:
        K[dof, :] = 0
        K[:, dof] = 0
        K[dof, dof] = 1

    return K.tocsc(), P


# ---------------------------------------------------------------------
# Signorini
# ---------------------------------------------------------------------

def sigma(eps, c1, c2, c3, c4):
    # stress, eq. (2.21)
    lam = 1 + c4 * eps
    return ( c1 * (lam - lam**-2)
           + c2 * (1 - lam**-3)
           + c3 * (1 - 3*lam + lam**3 - 2*lam**-3 + 3*lam**-2) )


def tangent_modulus(eps, c1, c2, c3, c4):
    # Et = dsigma/deps, eq. (2.22)
    lam = 1 + c4 * eps
    return c4 * ( c1 * (1 + 2*lam**-3)
                + 3 * c2 * lam**-4
                + 3 * c3 * (-1 + lam**2 - 2*lam**-3 + 2*lam**-4) )


def build_tangent(X, IX, mprop, D):
    neqn = 2 * X.shape[0]
    K = sps.lil_matrix((neqn, neqn))
    for e in range(IX.shape[0]):
        edof, B0, L0, A, c = element(X, IX, mprop, e)
        eps = (B0.T @ D[edof]).item()
        Et = tangent_modulus(eps, *c)
        K[np.ix_(edof, edof)] += Et * A * L0 * (B0 @ B0.T)
    return K.tocsc()


def internal_force(X, IX, mprop, D):
    # Rint = sum of B0 * N * L0 over all elements
    neqn = 2 * X.shape[0]
    Rint = np.zeros((neqn, 1))
    for e in range(IX.shape[0]):
        edof, B0, L0, A, c = element(X, IX, mprop, e)
        eps = (B0.T @ D[edof]).item()
        N = A * sigma(eps, *c)
        Rint[edof] += B0 * N * L0
    return Rint


def recover(X, IX, mprop, D):
    ne = IX.shape[0]
    strain = np.zeros((ne, 1))
    stress = np.zeros((ne, 1))

    for e in range(ne):
        edof, B0, L0, A, c = element(X, IX, mprop, e)
        strain[e] = (B0.T @ D[edof]).item()
        stress[e] = sigma(strain[e, 0], *c)

    print(f"Strain:\n{strain}")
    print(f"Stress:\n{stress}")
    return strain, stress


def print_residual(name, X, IX, mprop, bound, D, P):
    # how far from equilibrium we ended up (supports not included)
    R = internal_force(X, IX, mprop, D) - P
    R[fixed_dofs(bound)] = 0
    print(f'Final ||R|| ({name}) = {np.linalg.norm(R):.6e}')


# ---------------------------------------------------------------------
# Exercise 2.1: Pure Euler
# ---------------------------------------------------------------------

def euler(X, IX, mprop, bound, P_final, nincr, pdof):
    neqn = 2 * X.shape[0]
    D = np.zeros((neqn, 1))
    P = np.zeros((neqn, 1))
    dP = P_final / nincr

    u_hist = [0.0]
    P_hist = [0.0]

    for n in range(nincr):
        P = P + dP
        K = build_tangent(X, IX, mprop, D)
        K, rhs = enforce(K, dP, bound)
        dD = np.linalg.solve(K.toarray(), rhs)   # Kt dD = dP
        D = D + dD

        u_hist.append(D[pdof, 0])
        P_hist.append(P[pdof, 0])

    return D, (np.array(u_hist), np.array(P_hist))


# ---------------------------------------------------------------------
# Exercise 2.2: Euler with equilibrium correction
# ---------------------------------------------------------------------

def euler_correction(X, IX, mprop, bound, P_final, nincr, pdof):
    neqn = 2 * X.shape[0]
    D = np.zeros((neqn, 1))
    P = np.zeros((neqn, 1))
    R = np.zeros((neqn, 1))   # residual from the step before
    dP = P_final / nincr

    u_hist = [0.0]
    P_hist = [0.0]

    for n in range(nincr):
        P = P + dP
        K = build_tangent(X, IX, mprop, D)
        K, rhs = enforce(K, dP - R, bound)
        dD = np.linalg.solve(K.toarray(), rhs)   # Kt dD = dP - R
        D = D + dD

        R = internal_force(X, IX, mprop, D) - P

        u_hist.append(D[pdof, 0])
        P_hist.append(P[pdof, 0])

    return D, (np.array(u_hist), np.array(P_hist))


# ---------------------------------------------------------------------
# Exercise 2.3: Newton-Raphson
# ---------------------------------------------------------------------

def newton_raphson(X, IX, mprop, bound, P_final, nincr, imax, eps_stop, pdof):
    neqn = 2 * X.shape[0]
    D = np.zeros((neqn, 1))
    P = np.zeros((neqn, 1))
    dP = P_final / nincr
    tol = eps_stop * np.linalg.norm(P_final)
    fixed = fixed_dofs(bound)

    u_hist = [0.0]
    P_hist = [0.0]

    for n in range(1, nincr + 1):
        P = P + dP

        for i in range(imax + 1):
            R = internal_force(X, IX, mprop, D) - P
            R[fixed] = 0   # no residual at the supports
            res = np.linalg.norm(R)
            if res <= tol:
                break
            if i == imax:
                print(f'  WARNING: increment {n} did not converge in {imax} iterations (||R|| = {res:.3e})')
                break

            # new tangent in every iteration
            K = build_tangent(X, IX, mprop, D)
            K, rhs = enforce(K, -R, bound)
            dD = np.linalg.solve(K.toarray(), rhs)   # Kt dD = -R
            D = D + dD

        print(f'  NR increment {n:3d}: {i} iterations, ||R|| = {res:.3e}')

        u_hist.append(D[pdof, 0])
        P_hist.append(P[pdof, 0])

    return D, (np.array(u_hist), np.array(P_hist))


# ---------------------------------------------------------------------
# Exercise 2.4: modified Newton-Raphson
# ---------------------------------------------------------------------

def modified_newton_raphson(X, IX, mprop, bound, P_final, nincr, imax, eps_stop, pdof):
    neqn = 2 * X.shape[0]
    D = np.zeros((neqn, 1))
    P = np.zeros((neqn, 1))
    dP = P_final / nincr
    tol = eps_stop * np.linalg.norm(P_final)
    fixed = fixed_dofs(bound)

    u_hist = [0.0]
    P_hist = [0.0]

    for n in range(1, nincr + 1):
        P = P + dP

        # the tangent is only built and LU factorized once per load step
        K = build_tangent(X, IX, mprop, D)
        K, _ = enforce(K, np.zeros((neqn, 1)), bound)
        lu = spl.lu_factor(K.toarray())

        for i in range(imax + 1):
            R = internal_force(X, IX, mprop, D) - P
            R[fixed] = 0
            res = np.linalg.norm(R)
            if res <= tol:
                break
            if i == imax:
                print(f'  WARNING: increment {n} did not converge in {imax} iterations (||R|| = {res:.3e})')
                break

            dD = spl.lu_solve(lu, -R)   # reuse the factorization
            D = D + dD

        print(f'  Modified NR increment {n:3d}: {i} iterations, ||R|| = {res:.3e}')

        u_hist.append(D[pdof, 0])
        P_hist.append(P[pdof, 0])

    return D, (np.array(u_hist), np.array(P_hist))


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------

def analytical_curve(X, IX, mprop, hist):
    # a single bar: P = A * sigma(eps), with eps = u / L
    E, A, c1, c2, c3, c4 = mprop[0]

    L = 0
    for e in range(IX.shape[0]):
        L += element(X, IX, mprop, e)[2]

    eps_max = 1.05 * max(hist[0]) / L   # go a bit past the last FE point
    eps = np.linspace(0, eps_max, 400)
    return eps * L, A * sigma(eps, c1, c2, c3, c4)


def PlotForceDisplacement(curves, analytical=None):
    plt.figure(2)
    if analytical is not None:
        u, P = analytical
        plt.plot(u, P, 'k-', linewidth=2, label='Analytical')
    for label, (u, P) in curves:
        plt.plot(u, P, 'o--', linewidth=2, markersize=4, label=label)
    plt.xlabel('Displacement at plotdof, u')
    plt.ylabel('Applied force, P')
    plt.title('Force-displacement curve')
    plt.grid(True)
    plt.legend()


def PlotStructure(X, IX, neqn, bound, loads, D, stress):
    plt.figure(1)

    for e in range(IX.shape[0]):
        n1 = int(IX[e, 0]) - 1
        n2 = int(IX[e, 1]) - 1

        x = X[[n1, n2], 0]
        y = X[[n1, n2], 1]
        u = D[[2*n1,     2*n2    ], 0]
        v = D[[2*n1 + 1, 2*n2 + 1], 0]

        # blue = tension, red = compression, green = (almost) no stress
        s = stress[e, 0]
        if s > 1e-9:
            color = 'b'
        elif s < -1e-9:
            color = 'r'
        else:
            color = 'g'

        plt.plot(x, y, 'k:', linewidth=1)
        plt.plot(x + u, y + v, color, linewidth=3.5)

    # empty plots, only used to get the legend entries
    plt.plot([], [], 'k:', label='Undeformed')
    plt.plot([], [], 'b',  label='Tension')
    plt.plot([], [], 'r',  label='Compression')
    plt.plot([], [], 'g',  label='Non-Loaded')
    plt.plot([], [], 'm',  label='Force')
    plt.legend(loc="upper right")

    Xnew, dsup = plotsupports(X, D, neqn, bound)
    plotloads(loads, Xnew, dsup)
    plt.axis('equal')
    plt.show(block=True)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    Fea('Assigment1_exercise2.m')
