# %%

import numpy             as np
import scipy             as sp
import scipy.sparse      as sps
import matplotlib.pyplot as plt
import math
import re
from scipy.sparse.linalg import spsolve

from src.plotsupports    import plotsupports
from src.plotloads       import plotloads

class Fea:
    def __init__(self, input_file):       
        # Read input in the standard Matlab format and convert to python variables
        with open(input_file, 'r') as file:
            inp = file.read()

            matches = re.findall(r'(?:\n|^)\s*(\w+)\s*=\s*\[\s*([\s\S]*?)\s*\]', inp, re.DOTALL)
            for name,content in matches:
                vals = content.strip().split('\n')
                vals = np.array([[float(val) for val in row.strip().split()] for row in vals])
                setattr(self, name, vals)     # this is for storing a variable in a class

            matches = re.findall(r'(?:\n|^)\s*(\w+)\s*=\s*(\d+)\s*(?:;|\n)', inp, re.DOTALL)
            for name,content in matches:
                setattr(self, name, float(content.strip()))

            for requiredvar in ("X", "IX", "mprop", "bound", "loads", "plotdof"):
                assert hasattr(self, requiredvar), \
                       f"Error in input file. Could not read variable {requiredvar}."
            X = self.X; IX = self.IX; mprop = self.mprop
            bound = self.bound; loads = self.loads; plotdof = self.plotdof


        # Calculate problem size
        neqn = X.shape[0] * X.shape[1]   # Number of equations
        ne = IX.shape[0]                 # Number of elements
        print(f'Number of DOF {neqn} Number of elements {ne}')

        # Initialize arrays
        Kmatr = sps.lil_matrix((neqn, neqn)) # Stiffness matrix
        P = np.zeros((neqn,1))           # Force vector
        D = np.zeros((neqn,1))           # Displacement vector
        R = np.zeros((neqn,1))           # Residual vector
        strain = np.zeros((ne,1))        # Element strain vector
        stress = np.zeros((ne,1))        # Element stress vector

        # Calculate displacements
        u_history = [0.0]
        P_history = [0.0]
        Pfinal = self.Pfinal
        nincr = int(self.nincr)
        DeltaP = Pfinal / nincr
        delta_P_vec = buildload(X, IX, ne, P.copy(), loads, mprop) * DeltaP

        eps_stop = 10**-8
        max_iter = 1000
        # k = 0.01 # Exercise 3.2
        # Newton Rahpson loop
        for n in range(nincr):
            P = P + delta_P_vec
            for i in range(max_iter):
                R_int = np.zeros((neqn, 1))
                strain, stress, R_int = recover(mprop, X, IX, D, ne, strain, stress, R_int)
                # R_int[3, 0] += k * D[3, 0] # Exercise 3.2
                R = R_int - P
                rhs_BC = enforce_rhs(R, Kmatr, bound)
                if np.linalg.norm(rhs_BC) <= eps_stop * np.linalg.norm(nincr * delta_P_vec):
                    break
                Kmatr = sps.lil_matrix((neqn, neqn))
                Kmatr = buildstiff(X, IX, ne, mprop, Kmatr, D)
                # Kmatr[3, 3] += k  # Add spring stiffness
                Kmatr = enforce_matrix(Kmatr, bound)                

                deltaD = solve_displacements(Kmatr, -rhs_BC)    
                D = D + deltaD
            else:
                raise RuntimeError(f"Did not converge within max iterations")

            u_history.append(D[int(plotdof - 1), 0])
            P_history.append(-(P[80, 0] + P[82, 0]))


        # For exercise 3.1 - 3.2
        # E = mprop[0,0]
        # A = mprop[0,1]
        # a = abs(X[1, 1] - X[0, 1])
        # L0 = np.linalg.norm(X[1] - X[0])

        # plotcomparison(u_history, P_history, E, A, a, L0)

        # Plot results
        PlotStructure(X, IX, ne, neqn, bound, loads, D, stress)  # Plot structure

        Plot_force_displacement(np.abs(np.array(u_history)), np.array(P_history))
        # F = abs(P_history[50])
        # delta = abs(u_history[50])
        # print(f"Force: {F:.3e}")
        # print(f"displacement: {delta:.3e}")
        # EI_effective = F * 20**3 / (3 * delta)
        # print(f"E_effective: {EI_effective:.3e}")
        # P_critical = np.pi**2 * EI_effective / (4 * 20**2)
        # print(f"P_critical: {P_critical:.3e}")
        

# %%

def buildload(X, IX, ne, P, loads, mprop):
    for i in range(loads.shape[0]):
        n, d, pe = loads[i]
        P[int(2 * n - 2 + d - 1)] = pe
    return P

def buildstiff(X, IX, ne, mprop, K, D):
    Rint = np.zeros((K.shape[0], 1)) # Internal forces
    for e in range(ne):
        n1, n2, mat_id = IX[ e ].astype( int )
        dofs = np.array([n1 * 2 - 2, n1 * 2 - 1, n2 * 2 - 2, n2 * 2 - 1])
        x1 = X[n1 - 1, 0]
        x2 = X[n2 - 1, 0]
        y1 = X[n1 - 1, 1]
        y2 = X[n2 - 1, 1]
        dx = x2 - x1
        dy = y2 - y1
        L0 = math.sqrt(dx**2 + dy**2)
        Ee = mprop[mat_id - 1, 0]
        Ae = mprop[mat_id - 1, 1]
        B0 = 1 / (L0**2) * np.array([[-dx, -dy, dx, dy]]).T
        d = D[dofs]
        matr = np.array([[1, 0, -1, 0],[0, 1, 0, -1], [-1, 0, 1, 0], [0, -1, 0, 1]])
        Bd =  (1 / (L0**2)) * matr @ d
        Bbar = B0 + Bd 
        epsG = (B0.T + 1/2*Bd.T) @ d    
        NG = Ae * Ee * epsG
        k_sigma = 1 / (L0**2) * matr * NG * L0 
        k0 = Ae * Ee * L0 * B0 @ B0.T
        kd = Ae * Ee * L0 * (B0 @ Bd.T) + Ae * Ee * L0 *(Bd @ B0.T) + Ae * Ee * L0 * (Bd @ Bd.T)
        ke = k_sigma + k0 + kd 
        
        # Dobbelt loop:
        for i in range(len(dofs)):
            for j in range(len(dofs)):
                K[dofs[i], dofs[j]] += ke[i,j]
#        print("Debug stop")
    return K

def enforce_matrix(K, bound):
    ndof = 2
    for i in range(bound.shape[0]):
        dof = int((bound[i,0] - 1) * ndof + (bound[i,1] - 1))

        K[dof,:] = 0 # Zero the row
        K[:,dof] = 0 # Zero the column
        K[dof,dof] = 1 # Diagonal to 1
#        print("Debug stop")
    return K

def enforce_rhs(rhs, K, bound):
    ndof = 2
    rhs_BC = rhs.copy()
    for i in range(bound.shape[0]):
        dof = int((bound[i,0] - 1) * ndof + (bound[i,1] - 1))
        u = bound[i,2]
        rhs_BC-= K[:, [dof]].toarray() * u # If displacement is not zero p. 40-41
        rhs_BC[dof,0] = u # Prescribed displacement
    return rhs_BC

def solve_displacements(K,P):
    D = np.linalg.solve(K.toarray(), P)
    return D

def recover(mprop, X, IX, D, ne, strain, stress, R_int):
    for e in range(ne):
        n1, n2, mat_id = IX[e].astype(int)
        dofs = np.array([n1 * 2 - 2, n1 * 2 - 1, n2 * 2 - 2, n2 * 2 - 1])
        x1 = X[n1 - 1, 0]
        x2 = X[n2 - 1, 0]
        y1 = X[n1 - 1, 1]
        y2 = X[n2 - 1, 1]
        dx = x2 - x1
        dy = y2 - y1
        L0 = math.sqrt(dx**2 + dy**2)
        Ee = mprop[mat_id - 1, 0]
        Ae = mprop[mat_id - 1, 1]
        B0 = 1 / (L0**2) * np.array([[-dx, -dy, dx, dy]]).T
        d = D[dofs]
        matr = np.array([[1, 0, -1, 0],[0, 1, 0, -1], [-1, 0, 1, 0], [0, -1, 0, 1]])
        Bd =  (1 / (L0**2)) * matr @ d
        Bbar = B0 + Bd 
        epsG = (B0.T + 1/2*Bd.T) @ d
        strain[e] = epsG
        stress[e] = Ee * epsG
        NG = Ae * stress[e, 0]
        R_int[dofs] += Bbar * NG * L0
    return strain, stress, R_int

def PlotStructure(X, IX, ne, neqn, bound, loads, D, stress):
    from matplotlib.lines import Line2D

    # Plot settings
    plt.figure(1)
    plt.clf()
    lw = 3.5
    scale = 1.0

    # Tolerance for deciding whether a bar is unloaded
    max_stress = np.max(np.abs(stress))
    if max_stress > 0:
        stress_tol = 1e-6 * max_stress
    else:
        stress_tol = 1e-12

    # Plot elements
    for e in range(ne):
        xx = X[IX[e, 0:2].astype(int) - 1, 0]
        yy = X[IX[e, 0:2].astype(int) - 1, 1]
        plt.plot(xx, yy, "k:", linewidth=1)

        # Get element displacement
        n1, n2 = IX[e, 0:2].astype(int)
        edof = np.array([2*n1, 2*n1 + 1, 2*n2, 2*n2 + 1])
        xx_def = xx + scale * D[edof[0:4:2] - 2, 0]
        yy_def = yy + scale * D[edof[1:4:2] - 2, 0]

        # Choose color based on stress
        sigma = float(stress[e, 0])
        if sigma > stress_tol:
            color = "blue"       # Tension
        elif sigma < -stress_tol:
            color = "red"        # Compression
        else:
            color = "green"      # Essentially zero stress
        plt.plot(xx_def, yy_def, color=color, linewidth=lw)

    # Legend
    legend_elements = [
        Line2D([0], [0], color="black", linestyle=":", linewidth=1, label="Undeformed"),
        Line2D([0], [0], color="blue", linewidth=lw, label="Tension"),
        Line2D([0], [0], color="red", linewidth=lw, label="Compression"),
        Line2D([0], [0], color="green", linewidth=lw, label="No tension/compression")
    ]
    plt.legend(handles=legend_elements, loc="upper right")

    # Plot supports and loads
    Xnew, dsup = plotsupports(X, D, neqn, bound)
    plotloads(loads, Xnew, dsup)
    plt.axis("equal")
    plt.show(block=True)

def Plot_force_displacement(u_history, P_history):

    plt.figure()
    plt.plot(u_history, P_history, "r-", label="Newton-Raphson")
    plt.xlabel("Vertical displacement of end, D [m]")
    plt.ylabel("Force, P")
    plt.axhline(
    0.003073,
    color="black",
    linestyle="--",
    label="Euler critical load"
)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# def PlotStructure(X, IX, ne, neqn, bound, loads, D, stress):
#         # Plot the deformed and undeformed structure

#         # Plot settings
#         plt.figure(1)
#         lw = 3.5        # Linewidth for plotting bars
#         scale = 1.0     # Displacement scaling

#         for e in range(ne):
#             xx = X[IX[e, 0:2].astype(int)-1, 0]
#             yy = X[IX[e, 0:2].astype(int)-1, 1]
#             # Plot undeformed solution
#             plt.plot(xx, yy, 'k:', linewidth=1)
#             # Get displacements in x and y
#             n1, n2 = IX[e, 0:2].astype(int)
#             edof = np.array([2*n1, 2*n1 + 1, 2*n2, 2*n2 + 1])
#             xx_def = xx + scale*D[edof[0:4:2]-2,0]
#             yy_def = yy + scale*D[edof[1:4:2]-2,0]
#             plt.plot(xx_def, yy_def, 'b', linewidth=lw)

#         plt.legend(["Undeformed", "Deformed"], loc="upper right")

#         # Plot supports and loads 
#         Xnew, dsup = plotsupports(X, D, neqn, bound)
#         plotloads(loads, Xnew, dsup)
#         plt.axis('equal')
#         plt.show(block=True)

def plotcomparison(u_history, P_history, E, A, a, L0,):
    # Mange forskydninger giver en glat analytisk kurve
    u_max = max(2.5 * a, 1.1 * max(u_history))
    u_ref = np.linspace(0.0, u_max, 500)
    # k = 0.01 # Exercise 3.1
    # Analytisk last for hver forskydning
    q = u_ref / a
    P_ref = 2 * E * A * (a / L0)**3 * (
        q - 1.5 * q**2 + 0.5 * q**3
    )

    # Tegn analytisk kurve og numeriske resultater
    plt.figure()
    plt.plot(u_ref, P_ref, "k-", label="Analytisk løsning")
    plt.plot(u_history, P_history, "ro-", label="Newton-Raphson")

    plt.xlabel("Lodret forskydning af midterknuden, D [m]")
    plt.ylabel("Last, P")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
# %%
