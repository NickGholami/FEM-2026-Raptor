"""Additional report experiments. Run with NumPy and gfortran on PATH.

python report_checks.py > report_checks.json
"""
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter

import numpy as np

import elem
import examples
import fem


def condensation(nx, ny):
    nodes, elements, nid = fem.grid(nx, ny)
    nd = 2 * len(nodes)
    size = nd + 4 * len(elements)
    full = np.zeros((size, size))
    reduced = np.zeros((nd, nd))
    recovery = []
    for k, element in enumerate(elements):
        ids = np.array(element) - 1
        d = (2 * ids[:, None] + np.arange(2)).ravel()
        a = nd + 4 * k + np.arange(4)
        rr, rc, cc = elem.blocks(nodes[ids].ravel(), 1000., 0.3, 1., 'Q6')
        T = np.linalg.solve(cc, rc.T)
        reduced[np.ix_(d, d)] += rr - rc @ T
        indices = np.r_[d, a]
        full[np.ix_(indices, indices)] += np.block([[rr, rc], [rc.T, cc]])
        recovery.append((a, d, T))
    f = np.zeros(size)
    for j in range(ny + 1):
        f[2 * nid(nx, j) - 1] = -(0.5 if j in (0, ny) else 1.) / ny
    nfixed = 2 * (ny + 1)

    def solve(K):
        # Identical dense storage and nodal ordering. Time the free solve only.
        A = np.ascontiguousarray(K[nfixed:, nfixed:])
        b = f[nfixed:len(K)]
        z = np.zeros(len(K))
        times = []
        for repeat in range(8):
            start = perf_counter()
            z[nfixed:] = np.linalg.solve(A, b)
            if repeat:
                times.append(perf_counter() - start)
        return z, median(times) * 1000

    z, full_ms = solve(full)
    d, reduced_ms = solve(reduced)
    recovered = np.zeros(size)
    recovered[:nd] = d
    for aidx, didx, T in recovery:
        recovered[aidx] = -T @ d[didx]
    rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
    reactions = (full @ z - f)[:nfixed]
    eq = full @ recovered - f
    return dict(mesh=[nx, ny], dofs=[size, nd], full_ms=full_ms, reduced_ms=reduced_ms,
                nodal=rel(d, z[:nd]), internal=rel(recovered[nd:], z[nd:]),
                energy=rel(d @ reduced @ d, z @ full @ z),
                reaction=rel((reduced @ d - f[:nd])[:nfixed], reactions),
                residual=float(np.linalg.norm(eq[nfixed:]) / np.linalg.norm(f)),
                free_condition=([float(np.linalg.cond(K[nfixed:, nfixed:]))
                                 for K in (full, reduced)] if nx == 10 else None))


def hook(a, nt, nr, form):
    b = a + 1.
    nodes, elements, nid = examples.curved_mesh(nt, nr, a, b)
    def stress(x, y):
        return examples.curved_stress(x, y, a, b)
    edges = [(nid(0, j), nid(0, j + 1)) for j in range(nr)]
    edges += [(nid(nt, j + 1), nid(nt, j)) for j in range(nr)]
    force = examples.traction_loads(nodes, edges, stress)
    supports = [(nid(nt, 0), 'UX', 0.), (nid(nt, 0), 'UY', 0.),
                (nid(nt, nr), 'UX', 0.)]
    name = f'rs_{int(a)}_{nt}_{nr}_{form}'
    fem.write_input(name, nodes, elements, form, 1000., 0.3, 1., supports,
                    examples.force_list(force))
    res = fem.run(name)
    exact = stress(np.array([0.]), np.array([a]))[0, 0]
    inner = examples.point_stress(res, 0., a)[:, 0].mean()
    # The inner-face straight-beam tension under the same section resultants.
    straight = 1. + 6. * (a + 0.5)
    return dict(a=a, mesh=[nt, nr], form=form, exact=float(exact),
                straight=straight, inner=float(inner), ratio=float(inner / exact))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    files = ['types.f90', 'fedata.f90', 'numeth.f90', 'processor.f90', 'link1.f90',
             'plane42.f90', 'fea.f90', 'validation/tools/pointstress.f90']
    with tempfile.TemporaryDirectory() as work:
        fem.EXE = str(Path(work) / 'femval')
        fem.RUN = work
        subprocess.run(['gfortran', '-O2', '-ffree-line-length-none', '-o', fem.EXE,
                        *(root / file for file in files)], cwd=work, check=True)
        data = dict(condensation=[condensation(nx, ny) for nx, ny in [(10, 2), (20, 4), (40, 8)]],
                    hook=[hook(a, nt, nr, form) for a in [1., 2., 3., 6., 12.]
                          for nt, nr in [(8, 2), (16, 4), (32, 8)] for form in ['Q4', 'QM6']])
        # At H=1 and nr=2, this angular count makes mid-radius arc length
        # divided by radial cell depth exactly pi/4 for every hook radius.
        data['aspect_control'] = [hook(a, 4 * a + 2, 2, form)
                                  for a in [1, 2, 3, 6, 12] for form in ['Q4', 'QM6']]
        print(json.dumps(data, indent=2))
