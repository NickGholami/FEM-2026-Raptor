import numpy             as np
import scipy.sparse      as sps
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

        matches = re.findall(r'(?:\n|^)\s*(\w+)\s*=\s*\[\s*([\s\S]*?)\s*\]', inp, re.DOTALL)
        for name, content in matches:
            vals = content.strip().split('\n')
            vals = np.array([[float(val) for val in row.strip().split()] for row in vals])
            setattr(self, name, vals)

        matches = re.findall(r'(?:\n|^)\s*(\w+)\s*=\s*(\d+)\s*(?:;|\n)', inp, re.DOTALL)
        for name, content in matches:
            setattr(self, name, float(content.strip()))

        for requiredvar in ("X", "IX", "mprop", "bound", "loads"):
            assert hasattr(self, requiredvar), \
                   f"Error in input file. Could not read variable {requiredvar}."
            
        X, IX, mprop = self.X, self.IX, self.mprop
        bound, loads = self.bound, self.loads

        neqn = 2 * X.shape[0]   # number of DOFs (2 per node)
        ne = IX.shape[0]        # number of elements
        print(f'Number of DOF {neqn} Number of elements {ne}')

        P = buildload(neqn, loads)
        K = buildstiff(X, IX, mprop, neqn)

        # save K and P before the boundary conditions change them,
        # they are needed to find the reactions
        K0 = K.copy()
        P0 = P.copy()

        K, P = enforce(K, P, bound)
        D = get_displacements(K, P)
        strain, stress = recover(X, IX, mprop, D)
        get_reactions(K0, D, P0, bound)

        PlotStructure(X, IX, neqn, bound, loads, D, stress)


def global_dof(node, local_dof):
    # node and local_dof are numbered from 1, the result from 0
    return 2*(node - 1) + (local_dof - 1)


def element(X, IX, mprop, e):
    # Returner hva vi har brug for for et elements nemlgi dofs, B0, E, A and length
    n1, n2, propno = IX[e].astype(int)
    E, A = mprop[propno - 1, 0:2]

    dx = X[n2-1, 0] - X[n1-1, 0]
    dy = X[n2-1, 1] - X[n1-1, 1]
    L0 = np.sqrt(dx**2 + dy**2)

    B0 = np.array([[-dx], [-dy], [dx], [dy]]) / L0**2
    edof = [2*n1-2, 2*n1-1, 2*n2-2, 2*n2-1]

    return edof, B0, E, A, L0


def buildload(neqn, loads):
    P = np.zeros((neqn, 1))
    for node, local_dof, force in loads:
        P[global_dof(int(node), int(local_dof))] = force
    return P


def buildstiff(X, IX, mprop, neqn):
    K = sps.lil_matrix((neqn, neqn))

    for e in range(IX.shape[0]):
        edof, B0, E, A, L0 = element(X, IX, mprop, e)
        ke = A * E * L0 * (B0 @ B0.T)
        K[np.ix_(edof, edof)] += ke


    return K.tocsc()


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


def get_displacements(K, P):

    D = np.linalg.solve(K.toarray(), P)
    print(f"Displacements:\n{D}")

    return D


def get_reactions(K0, D, P0, bound):
    R = K0 @ D - P0

    print("Reaction forces:")
    for node, ldof, _ in bound:
        node, ldof = int(node), int(ldof)
        direction = 'x' if ldof == 1 else 'y'
        print(f"  node {node} ({direction}): R = {float(R[global_dof(node, ldof)]):.6g}")

    # reaktioner og påførte last brude give 0
    sum_x = R[0::2].sum() + P0[0::2].sum()
    sum_y = R[1::2].sum() + P0[1::2].sum()
    
    print(f"Sum Fx = {sum_x:.3e}, Sum Fy = {sum_y:.3e} (should be ~0)")
    return R


def recover(X, IX, mprop, D):
    ne = IX.shape[0]
    strain = np.zeros((ne, 1))
    stress = np.zeros((ne, 1))

    for e in range(ne):
        edof, B0, E, A, L0 = element(X, IX, mprop, e)
        d = D[edof]
        strain[e] = B0.T @ d
        stress[e] = E * strain[e]

    print(f"Strain:\n{strain}")
    print(f"Stress:\n{stress}")
    return strain, stress


def PlotStructure(X, IX, neqn, bound, loads, D, stress):
    plt.figure(1)

    for e in range(IX.shape[0]):
        n1 = int(IX[e, 0]) - 1
        n2 = int(IX[e, 1]) - 1

        x = X[[n1, n2], 0]
        y = X[[n1, n2], 1]
        u = D[[2*n1,     2*n2    ], 0]
        v = D[[2*n1 + 1, 2*n2 + 1], 0]

        # blue = tension, red = compression, green = no stress
        s = stress[e, 0]
        if s > 1e-5:
            color = 'b'
        elif s < -1e-5:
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
    Fea('Assignment1_Exercise1.m')
