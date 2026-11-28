"""
Small helper used by all validation tests.

It writes ANSYS-style input files for the course program, runs the program
(tools/femval = the course program plus a step that writes stresses at a
5 x 5 grid of points in every element), and reads the results back.

Nothing in here changes the finite element calculation itself: every number
in the tests comes from the Fortran program.
"""
import os
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, 'femval')
RUN = os.path.join(os.path.dirname(HERE), 'runs')
os.makedirs(RUN, exist_ok=True)

ET = {'Q4': 'PLANE42', 'Q6': 'PLANE42Q6', 'QM6': 'PLANE42QM6'}


# ---------------------------------------------------------------- meshes
def grid(nx, ny, L=10.0, h=1.0, shift=None):
    """Structured nx x ny mesh of a beam [0, L] x [-h/2, h/2].
    shift(i, j, x, y) may return a new (x, y) for node (i, j)."""
    nodes = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            x, y = L * i / nx, -h / 2 + h * j / ny
            if shift is not None:
                x, y = shift(i, j, x, y)
            nodes.append((x, y))
    nid = lambda i, j: i * (ny + 1) + j + 1
    elems = [(nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1))
             for i in range(nx) for j in range(ny)]
    return np.array(nodes), elems, nid


def trapezoid_shift(nx, ny, L, h, s):
    """Interior vertical lines tilt alternately left/right, so the elements
    become trapezoids (never parallelograms). s = tilt as a fraction of the
    element length. The beam ends stay vertical."""
    dx = L / nx
    def f(i, j, x, y):
        if i == 0 or i == nx:
            return x, y
        sign = 1 if i % 2 else -1
        return x + sign * s * dx * (y / (h / 2)) / 2, y
    return f


def zigzag_shift(nx, ny, L, h, s):
    """Every element becomes the same trapezoid (mirrored), at every mesh size:
    interior vertical lines zigzag by +-s/2 element lengths from one node row to the next.
    Refining this mesh keeps the distortion, unlike trapezoid_shift."""
    dx = L / nx
    def f(i, j, x, y):
        if i == 0 or i == nx:
            return x, y
        return x + (1 if i % 2 else -1) * s * dx * ((j % 2) - 0.5), y
    return f


# ---------------------------------------------------------------- input files
def write_input(name, nodes, elems, elem='Q4', E=1000.0, nu=0.3, t=1.0,
                disp=(), forces=(), pstrain=False):
    path = os.path.join(RUN, name)
    import io
    with io.StringIO() as f:
        f.write(f'/TITLE, {name}\n/PREP7\n')
        if pstrain:
            f.write('PSTRAIN\n')
        f.write(f'ET,1,{ET[elem]},,,3\nR,1,{t:.10g}\nMP,EX,1,{E:.10g}\nMP,PRXY,1,{nu:.10g}\n')
        for k, (x, y) in enumerate(nodes, 1):
            f.write(f'N,{k},{x:.14g},{y:.14g},0.\n')
        for k, e in enumerate(elems, 1):
            f.write(f'EN,{k},{e[0]},{e[1]},{e[2]},{e[3]}\n')
        for n, dof, v in disp:
            f.write(f'D,{n},{dof},{v:.14g}\n')
        for n, dof, v in forces:
            f.write(f'F,{n},{dof},{v:.14g}\n')
        f.write('FINISH\n')
        text = f.getvalue()
    # keep the old file (and its results) if nothing changed, so reruns only redo the plots
    if not (os.path.exists(path) and open(path).read() == text):
        open(path, 'w').write(text)
    return name


def run(name):
    """Run the course program on runs/<name>. Returns dict with
    u (nn x 2 displacements), sig_c (ne x 3 centre stresses) and
    pts (rows e, xi, eta, x, y, sx, sy, txy)."""
    out = os.path.join(RUN, name + '.txt')
    pts_file = os.path.join(RUN, name + '_pts.csv')
    inp = os.path.join(RUN, name)
    fresh = all(os.path.exists(p) and os.path.getmtime(p) > max(os.path.getmtime(inp), os.path.getmtime(EXE))
                for p in (out, pts_file))
    if not fresh:
        r = subprocess.run([EXE], input=name + '\n', text=True, cwd=RUN, capture_output=True)
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(inp):
        raise RuntimeError('the program wrote no new output for ' + name)
    u, sig = [], []
    mode = None
    def num(v):  # very large values are printed as *** by the course program
        try:
            return float(v)
        except ValueError:
            return np.nan
    for line in open(out):
        p = line.split()
        if 'Displacements' in line:
            mode = 'u'; continue
        if 'Element strain' in line:
            mode = 's'; continue
        if mode == 'u' and len(p) == 5 and p[0].isdigit():
            u.append((num(p[1]), num(p[2])))
        if mode == 's' and len(p) == 7 and p[0].isdigit():
            sig.append(tuple(num(v) for v in p[4:7]))
    pts = np.loadtxt(os.path.join(RUN, name + '_pts.csv'), delimiter=',', skiprows=1)
    return {'u': np.array(u), 'sig_c': np.array(sig), 'pts': pts}


# ---------------------------------------------------------------- the cantilever
L_BEAM, H_BEAM, E_BEAM, NU_BEAM, P_TIP = 10.0, 1.0, 1000.0, 0.3, 1.0


def beam_theory(nu=NU_BEAM):
    I = H_BEAM ** 3 / 12
    G = E_BEAM / (2 * (1 + nu))
    return P_TIP * L_BEAM ** 3 / (3 * E_BEAM * I) + P_TIP * L_BEAM / (5 / 6 * G * H_BEAM)


def cantilever(nx, ny, elem, s=0.0, nu=NU_BEAM, tag='', pattern='trapezoid'):
    """Clamped at x = 0, total load P down at x = L, shared equally per edge.
    Returns the tip deflection (average of the tip nodes, positive down) and the run data."""
    shift = (zigzag_shift if pattern == 'zigzag' else trapezoid_shift)(nx, ny, L_BEAM, H_BEAM, s) if s else None
    nodes, elems, nid = grid(nx, ny, L_BEAM, H_BEAM, shift)
    disp = [(nid(0, j), d, 0.0) for j in range(ny + 1) for d in ('UX', 'UY')]
    forces = []
    for j in range(ny + 1):
        w = 0.5 if j in (0, ny) else 1.0
        forces.append((nid(nx, j), 'FY', -P_TIP / ny * w))
    name = f'cant_{elem}_{nx}x{ny}_s{s:g}_nu{nu:g}{tag}' + ('_zz' if pattern == 'zigzag' and s else '')
    write_input(name, nodes, elems, elem, E_BEAM, nu, 1.0, disp, forces)
    res = run(name)
    tip = [nid(nx, j) - 1 for j in range(ny + 1)]
    res['tip'] = -res['u'][tip, 1].mean()
    res['nodes'], res['elems'], res['nid'] = nodes, elems, nid
    return res


# ---------------------------------------------------------------- patch tests
def patch(nodes, elems, elem, sig0=(1.0, 0.0, 0.0), E=1.0, nu=0.3, name='patch'):
    """Uniform stress patch test on any mesh. The boundary gets the exact
    tractions t = sigma0 * n as consistent nodal forces, and only rigid body
    motion is held. Returns the largest stress error and the run data."""
    nodes = np.asarray(nodes, float)
    edges = {}
    for e in elems:
        for a, b in zip(e, e[1:] + e[:1]):
            k = tuple(sorted((a, b)))
            edges[k] = edges.get(k, 0) + 1
    sx, sy, txy = sig0
    S = np.array([[sx, txy], [txy, sy]])
    F = np.zeros((len(nodes), 2))
    for e in elems:  # walk boundary edges counter clockwise, outward normal = (dy, -dx)
        for a, b in zip(e, e[1:] + e[:1]):
            if edges[tuple(sorted((a, b)))] != 1:
                continue
            pa, pb = nodes[a - 1], nodes[b - 1]
            dxy = pb - pa
            n = np.array([dxy[1], -dxy[0]])  # outward normal times edge length
            t = S @ n
            F[a - 1] += t / 2
            F[b - 1] += t / 2
    # hold rigid body motion: lowest-left node fixed, one more node fixed in y
    i0 = int(np.lexsort((nodes[:, 1], nodes[:, 0]))[0])
    i1 = int(np.argmax(nodes[:, 0] - 1e-9 * nodes[:, 1]))
    disp = [(i0 + 1, 'UX', 0.0), (i0 + 1, 'UY', 0.0), (i1 + 1, 'UY', 0.0)]
    forces = [(k + 1, d, F[k, c]) for k in range(len(nodes)) for c, d in enumerate(('FX', 'FY'))
              if abs(F[k, c]) > 1e-15]
    write_input(name, nodes, elems, elem, E, nu, 1.0, disp, forces)
    res = run(name)
    err = np.abs(res['pts'][:, 5:8] - np.array([sx, sy, txy])).max()
    res['err'] = err / max(abs(sx), abs(sy), abs(txy))
    return res
