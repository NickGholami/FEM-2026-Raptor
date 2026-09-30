import numpy             as np
import scipy             as sp
import scipy.sparse      as sps
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
        u_history1 = [0.0]
        u_history2 = [0.0]
        P_history = [0.0]
        D_history = [D.copy()]
        stress_history = [stress.copy()]
        Pfinal = 1
        nincr = 100
        DeltaP = Pfinal / nincr
        delta_P_vec = buildload(X, IX, ne, P.copy(), loads, mprop) * DeltaP
        eps_stop = 10**-8
        max_iter = 1000
        plotdof1 = 1
        plotdof2 = 110

        # Newton Rahpson loop
        for n in range(nincr):
            P = P + delta_P_vec
            for i in range(max_iter):
                R_int = np.zeros((neqn, 1))
                strain, stress, R_int = recover(mprop, X, IX, D, ne, strain, stress, R_int)
                R = R_int - P
                rhs_BC = enforce_rhs(R, Kmatr, bound)
                if np.linalg.norm(rhs_BC) <= eps_stop * np.linalg.norm(nincr * delta_P_vec):
                    break
                Kmatr = sps.lil_matrix((neqn, neqn))
                Kmatr = buildstiff(X, IX, ne, mprop, Kmatr, D)
                Kmatr = enforce_matrix(Kmatr, bound)                

                deltaD = solve_displacements(Kmatr, -rhs_BC)    
                D = D + deltaD
            else:
                raise RuntimeError(f"Did not converge within max iterations")

            P_total = P[93, 0] + P[109, 0]
            u_history1.append(D[int(plotdof1 - 1), 0])
            u_history2.append(D[int(plotdof2 - 1), 0])
            P_history.append(P_total)
            D_history.append(D.copy())
            stress_history.append(stress.copy())

        # Exercise 1 - With small force, repsone is linear. I used P_final = 1e-3
        # F = P_history[-1]
        # v55 = u_history2[-1]
        # k_eff = F/v55
        # u1 = u_history1[-1]
        # eps_axial = v55 / 10
        # eps_trans = -u1 / 10 
        # nu = -eps_trans / eps_axial

        # Print statements for Exercise 1:
        # print(f"Effective Stiffness: k_eff = {k_eff:.3e}")
        # print(f"Posion Ratio: nu = {nu:.3e}")


        # Finding the transition load - Exercise 2 and 3.
        u1 = np.array(u_history1)
        j = np.argmax(np.abs(np.diff(u1))) + 1
        print(f"The load right before it jumps: {P_history[j-1]:.3e}")
        print(f"Horizontal displacement before: {u_history1[j-1]:.3e}")
        print(f"Horizontal displacement after: {u_history1[j]:.3e}")
        print(f"Vertical displacement before: {u_history2[j-1]:.3e}")
        print(f"Vertical displacement after: {u_history2[j]:.3e}")

        # Structure before and after jump
        for i in [j - 1, j]:
            PlotStructure(
                X, IX, ne, neqn, bound, loads,
                D_history[i],
                stress_history[i]
            )

        # For Plotting Different E together. Change in input fil and activate corresponding line.
        v55 = np.array(u_history2[1:])
        u1 = np.array(u_history1[1:])
        F = np.array(P_history[1:])
        nu = u1 / v55
        # E2 = 0.5
        # np.savez("result_E2_05.npz", F=F, nu=nu)
        # E2 = 1
        # np.savez("result_E2_1.npz", F=F, nu=nu)
        # E2 = 2
        # np.savez("result_E2_2.npz", F=F, nu=nu)

        # # Plotting different E_2
        # plt.figure()
        # for filename, label in [
        #     ("result_E2_05.npz", "E2 = 0.5"),
        #     ("result_E2_1.npz", "E2 = 1"),
        #     ("result_E2_2.npz", "E2 = 2"),]:
        #     data = np.load(filename)
        #     plt.plot(
        #         data["F"], data["nu"], "o-",
        #         markersize=3,
        #         markerfacecolor="none",
        #         linewidth=0.8,
        #         markevery=5,
        #         label=label
        #     )
        # plt.xlabel("Total tensile load")
        # plt.ylabel("Poisson's ratio")
        # plt.grid(True)
        # plt.legend()
        # plt.show()

        # Plotting current run Poisson's ratio curve:
        plt.figure()
        plt.plot(F, nu, label="Poisson's ratio")
        plt.xlabel("Total load")
        plt.ylabel("Poisson's ratio")
        plt.grid(True)
        plt.legend()
        plt.show()

        # Plot Structures and force-displacement curves
        PlotStructure(X, IX, ne, neqn, bound, loads, D, stress)  # Plot Cell of structure
        PlotStructure_full(X, IX, ne, neqn, bound, loads, D, stress ) # Plot full structure 

        #Plot_force_displacement(np.array(u_history1), np.array(P_history)) # Plot force displacemnt at node 1
        Plot_force_displacement(np.array(u_history2), np.array(P_history)) # Plot force displacemnt at node 55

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
        rhs_BC-= K[:, [dof]].toarray() * u # Nonzero displacement p. 40-41. Not sure it works for Newton Rhaphson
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

def PlotStructure_full(X, IX, ne, neqn, bound, loads, D, stress):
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
        plt.plot(xx, -yy, "k:", linewidth=1)
        plt.plot(20 -xx, yy, "k:", linewidth=1)
        plt.plot(20 - xx, -yy, "k:", linewidth=1)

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
        plt.plot(xx_def, - yy_def, color=color, linewidth=lw)
        plt.plot(20 - xx_def, yy_def, color=color, linewidth=lw)
        plt.plot(20 - xx_def, - yy_def, color=color, linewidth=lw)

    # Legend
    legend_elements = [
        Line2D([0], [0], color="black", linestyle=":", linewidth=1, label="Undeformed"),
        Line2D([0], [0], color="blue", linewidth=lw, label="Tension"),
        Line2D([0], [0], color="red", linewidth=lw, label="Compression"),
        Line2D([0], [0], color="green", linewidth=lw, label="No tension/compression")
    ]
    plt.legend(handles=legend_elements, loc="upper right")

    # Plot supports and loads
    Xnew, dsup = plotsupports(X, D, neqn, bound[:0])
    plotloads(loads, Xnew, dsup)
    plt.axis("equal")
    plt.show(block=True)

def Plot_force_displacement(u_history, P_history):
    plt.figure()
    plt.plot(u_history, P_history, "ro-",
            markersize=3, markerfacecolor="black",
            linewidth=0.8, markevery=1,
            label="Newton–Raphson")
    plt.title("Force-displacement - Compression")
    plt.xlabel(r"Vertical displacement at node 55, $v_{55}$")
    plt.ylabel(r"Total vertical load, $P$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()