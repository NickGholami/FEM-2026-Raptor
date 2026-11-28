"""Builds Validation-tests-explained.html from the plots and results/summary.json."""
import base64, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))
img = lambda n: 'data:image/png;base64,' + base64.b64encode(open(os.path.join(ROOT, 'plots', n + '.png'), 'rb').read()).decode()
pc = lambda v, d=1: f'{100*v:.{d}f} %'
A1, A2, A3, A4, B, C, D = S['A1'], S['A2'], S['A3'], S['A4'], S['B'], S['C'], S['D']
e = D['errors']

def test(tid, title, question, why, predict, did, fig, result, means, report, files=''):
    return f'''
<section class="test" id="{tid}">
 <h3><span class="tid">{tid}</span>{title}</h3>
 <div class="q"><b>The question</b>{question}</div>
 <div class="grid">
  <div><h4>Why this test</h4>{why}</div>
  <div><h4>What we expected before running it</h4>{predict}</div>
 </div>
 <h4>What we did</h4>{did}
 <figure><img src="{img(fig)}" alt="{title}"><figcaption>File: <code>plots/{fig}.png</code> (and <code>.pdf</code> for the report)</figcaption></figure>
 <h4>What came out</h4>{result}
 <div class="means"><b>What it tells us</b>{means}</div>
 <div class="rep"><b>For the report</b>{report}</div>
 {f'<p class="files">Script: <code>{files}</code></p>' if files else ''}
</section>'''

a4rows = ''.join(f"<tr><td>{r['elem']}</td><td>{r['mesh']}</td><td>{r['s']}</td><td>{r['fortran']:.9f}</td><td>{r['py_condensed']:.9f}</td><td>{r['py_full']:.9f}</td><td>{r['dofs_condensed']} vs {r['dofs_full']}</td><td>{r['diff_cond_full']:.0e}</td></tr>" for r in A4)
c2rows = ''.join(f"<tr><td>{k}</td><td>{v['Q4']:.0e}</td><td><b>{pc(v['Q6'],0) if v['Q6']>1e-9 else '0'}</b></td><td>{v['QM6']:.0e}</td></tr>" for k, v in C['C2'].items())
ct = D['dofs_for_1pct']


# ------------------------------------------------------------------ group E numbers
EE = S['E']
E1, E2, E3, E4, E5, E6 = EE['E1'], EE['E2'], EE['E3'], EE['E4'], EE['E5'], EE['E6']
import numpy as np
FORMS = ['Q4', 'Q6', 'QM6']


def dofs_for(dofs, err, target=0.01):
    """Unknowns needed for the given relative error (log interpolation between meshes)."""
    a = np.abs(np.asarray(err, float)); d = np.asarray(dofs, float)
    for k in range(len(a)):
        if a[k] <= target:
            if k == 0:
                return f'≤ {int(d[0])}'
            t = (np.log(target) - np.log(a[k - 1])) / (np.log(a[k]) - np.log(a[k - 1]))
            return f'{int(round(np.exp(np.log(d[k - 1]) + t * (np.log(d[k]) - np.log(d[k - 1]))))):,}'.replace(',', '\u00a0')
    return 'not reached'


def hrate(dofs, err, k=3):
    """Convergence rate in terms of the element size h (error ~ h^p, dofs ~ h^-2)."""
    return -2 * np.polyfit(np.log(np.asarray(dofs[-k:], float)), np.log(np.abs(np.asarray(err[-k:], float))), 1)[0]


ns_c = E1['ns']; dofs_c = [2 * (n + 1) ** 2 for n in ns_c]
rel = lambda v, r: [(x - r) / r for x in v]
cook_err = {k: {f: rel(E1[k][f], E1[k + '_ref_richardson']) for f in FORMS} for k in ('ps', 'pe')}
tipL_err = {f: rel(E4['tip'][f], E4['ref_tip']) for f in FORMS}
D_dofs = [44, 126, 410, 1458, 5474, 21186, 83330]

studies = [
    ('D1', 'cantilever, rectangles', 'tip deflection', '2, less at the clamp corners', D_dofs, {f: e['rect_' + ('Q6' if f == 'QM6' else f)] for f in FORMS}),
    ('D1', 'cantilever, every element the same trapezoid', 'tip deflection', 'as above', D_dofs, {f: e['zig_' + f] for f in FORMS}),
    ('E1', "Cook's membrane, ν = 1/3", 'displacement of Q', '2, less at the clamp corners', dofs_c, cook_err['ps']),
    ('E1', "Cook's membrane, ν = 0.4999", 'displacement of Q', '2, less at the clamp corners', dofs_c, cook_err['pe']),
    ('E2', 'plate with a hole', 'whole stress field (energy norm)', '1', E2['dofs'], E2['err']),
    ('E3', 'thick curved beam', 'whole stress field (energy norm)', '1', E3['dofs'], E3['err']),
    ('E4', 'L bracket, sharp inner corner', 'tip deflection', f"2λ = {2 * E4['lambda']:.2f}", E4['dofs'], tipL_err),
]
ov_rows = ''
for tid, case, qty, pred, dofs, errs in studies:
    rates = ' / '.join(f'{hrate(dofs, errs[f]):.2f}' for f in FORMS)
    need = ''.join(f'<td>{dofs_for(dofs, errs[f])}</td>' for f in FORMS)
    ov_rows += f'<tr><td>{tid}</td><td>{case}</td><td>{qty}</td><td>{pred}</td><td>{rates}</td>{need}</tr>'


def r1(v, d=2):
    return f'{v:.{d}f}'


def tst(*a, **k):
    return test(*a, **k)


C4_new = test('C4', 'Seeing the incompatibility: the gaps between Q6 elements',
 'Q6 elements can open small gaps between each other. In section 1.5 the report says this is fine, because the gaps disappear when the mesh is refined. Is that actually true, and how fast does it happen?',
 'This test checks a sentence in our own theory section instead of just stating it. If the gaps did not get smaller, Q6 could not converge, and every convergence study below would make no sense. So it is the bridge between the theory of an incompatible element and the convergence results.',
 '<p>Under a uniform stress QM6 should have no bumps at all, so its edges stay straight. Q6 should have bumps on distorted elements, so two neighbours bend their shared edge in different ways.</p><p>In the cantilever the gaps should shrink fast. The bump height in one element is roughly the bending in that element times h². Two neighbours have almost the same bending, so the difference between their bumps, which is the gap, is one power of h smaller again: about h³. Halving the element size should make the gaps about 8 times smaller.</p>',
 '<p><b>Left and middle:</b> the distorted 2×2 patch from C1 under a uniform stress σ<sub>x</sub>. Only the bump part of the displacement is drawn, enlarged, so the gaps can be seen. The grey lines are the undeformed elements.</p><p><b>Right:</b> the Q6 cantilever refined five times, from 10×2 to 160×32 elements. For every mesh we find the largest mismatch between two neighbours along their shared edge, divided by the tip deflection. The red line is the worst gap anywhere in the beam. The blue line only looks at the middle of the beam, 3 &lt; x &lt; 8, away from the clamp and the load.</p>',
 'C4_gaps',
 f'Patch: Q6 bumps up to 0.26, QM6 bumps 10⁻¹⁷ (zero up to round-off). Cantilever: away from the ends the gaps shrink with slope {C["C4_slope_mid"]:.2f}. The worst gap, which is always at the clamped corner, shrinks with slope {C["C4_slope_all"]:.2f}.',
 '<p>Each part of the claim in 1.5 is now measured. The gaps are real (left). QM6 removes them for a uniform stress (middle). In the smooth part of the beam they close like h³, exactly the predicted rate (right, blue).</p><p>The red line is the honest limitation. At the clamped corner the true stress is infinite (the same kind of corner as in E4), so the strain inside the corner element never becomes uniform and the gap there closes slowly. This does not stop the tip deflection from converging (D1), because the corner is a tiny part of the beam. So the gaps are a normal discretisation error, as the report says, and they behave the way the theory predicts.</p>',
 'One sentence with the h³ result after the incompatibility paragraph in 1.5, pointing to the right panel. The left two panels fit next to C1 if there is room.',
 'tools/tests_C.py')

D1_new = test('D1', 'Convergence on rectangular and on distorted meshes',
 'When the mesh is made finer and finer, how fast does each element get to the right answer, and does it get to the right answer at all?',
 '<p>This is the convergence study that bullet 6 asks for, on the beam from the report. We use two kinds of mesh.</p><p>Rectangles are the easy case. The second mesh is the hard case: every element is the same trapezoid at every refinement, so the elements never turn into parallelograms. From C1 we know that this is exactly the shape Q6 cannot handle. A normal refinement would hide the problem, because splitting elements makes them more and more like parallelograms (that is D3).</p>',
 'Q4 should start far off because of locking and then improve steadily. Q6 should be far better on coarse meshes. If the patch test failure matters in practice, Q6 should stop improving on the trapezoid mesh, while QM6 should keep improving.',
 '<p>Seven meshes from 10×1 to 640×64 elements (44 to 83 000 unknowns). Each mesh is twice as fine as the one before in both directions. For each mesh we take the tip deflection δ and compute the error |δ − δ<sub>ref</sub>| / δ<sub>ref</sub>.</p><p><b>How to read the plot:</b> the x axis is the number of unknowns (the cost), the y axis is the error (the accuracy), both on log scales. A lower line means more accuracy for the same cost. A steeper line means the error falls faster when the mesh is refined. A filled marker means the answer is too small (too stiff), an open marker means it is too large.</p>',
 'D1_convergence',
 f'''<table><tr><th></th><th>rate (last 3 meshes)</th><th>unknowns for 1 % error</th><th>error on 640×64</th></tr>
<tr><td>Q4, rectangles</td><td>{D["rates_last3"]["rect_Q4"]:.2f}</td><td>{ct["rect_Q4"]}</td><td>{e["rect_Q4"][-1]:+.1e}</td></tr>
<tr><td>Q6 = QM6, rectangles</td><td>{D["rates_last3"]["rect_Q6"]:.2f}</td><td>{ct["rect_Q6"]}</td><td>{e["rect_Q6"][-1]:+.1e}</td></tr>
<tr><td>Q4, distorted</td><td>{D["rates_last3"]["zig_Q4"]:.2f}</td><td>{ct["zig_Q4"]}</td><td>{e["zig_Q4"][-1]:+.1e}</td></tr>
<tr><td>Q6, distorted</td><td><b>{D["rates_last3"]["zig_Q6"]:.2f}</b></td><td>{ct["zig_Q6"]}</td><td><b>{e["zig_Q6"][-1]:+.1e}</b></td></tr>
<tr><td>QM6, distorted</td><td>{D["rates_last3"]["zig_QM6"]:.2f}</td><td>{ct["zig_QM6"]}</td><td>{e["zig_QM6"][-1]:+.1e}</td></tr></table>''',
 f'''<p><b>Rectangles (left).</b> Q6 reaches 1 % error with {ct["rect_Q6"]} unknowns, Q4 needs {ct["rect_Q4"]}, which is 27 times more. That is the whole point of Q6 in one number. On the finest meshes the Q6 line is a bit less steep than the Q4 line (rate 1.4 against 1.9). This is not a weakness. Q6's error is already so small that what is left comes from the two corners at the clamp, where the true stress is infinite. That limits every element to the same rate in the end (E4 shows this effect on purpose). Q4 is only steeper because it is still getting rid of its locking error.</p>
<p><b>Distorted (right).</b> Q6 starts best, crosses the reference somewhere between 5 000 and 20 000 unknowns, and then its error grows again. On the finest mesh it is 0.04 % too large and still moving away. So Q6 converges to a slightly wrong answer on this mesh. QM6 keeps converging at rate 1.9. This is what failing the patch test means in practice, and it also explains C3: Q6's better coarse results on distorted meshes come from a defect, not from accuracy.</p>''',
 'The main convergence figure, with its table. The overview table at the end of group E puts it next to the realistic examples.',
 'tools/tests_D.py')

D3_new = test('D3', 'Does Q6 pass the patch test when a distorted patch is refined the normal way?',
 'D1 showed Q6 failing when every element keeps its trapezoid shape. That mesh was built on purpose. On a normal mesh, refined by splitting every element into smaller ones, does Q6 pass the patch test in the end?',
 'This is how meshes are refined in practice. When a distorted element is split into four, the four pieces are closer to parallelograms than the original was. If the parallelogram rule is right, Q6\'s patch test error should then shrink. Together with D1, this tells us when Q6 can be trusted.',
 'The Q6 error should roughly halve each time the elements are split, because the part of each element that is "not a parallelogram" shrinks with its size. Q4 and QM6 should be exact (only round-off) at every level.',
 'The distorted 2×2 patch from C1. Every element is split into 2×2, 4×4, up to 32×32 pieces, so from 4 to 4096 elements. The same uniform stress σ<sub>x</sub> = 1 is applied as boundary tractions. We record the largest stress error anywhere in the patch.',
 'D3_patch_refined',
 f'Q6 error: {", ".join(pc(v,1) for v in D["D3"]["Q6"])}. Slope {D["D3"]["Q6_slope"]:.2f}, so it halves when h halves. Q4 and QM6 stay below 10⁻¹¹ at every level.',
 'Q6 does pass the patch test in the limit, but only slowly: the error halves when the element size halves. So on a normal mesh Q6 converges to the right answer, with an extra error that dies out slowly. Together with D1 the picture is complete: whether Q6 converges depends on how the mesh is refined, while QM6 is exact on every mesh from the start. That is the practical reason QM6 exists.',
 'One sentence with the numbers next to C1, or the small plot next to D1.',
 'tools/tests_D.py')

E1_t = test('E1', "Cook's membrane: a tapered panel, for steel and for rubber",
 'Do the improved elements still pay off on a skewed, tapered part where no element is a rectangle? And what happens when the material is nearly incompressible, like rubber?',
 '<p>Cook\'s membrane is the standard test from Cook\'s own work: a tapered panel, clamped on the left and loaded upwards on the right. It is a short, deep cantilever, so it is dominated by bending with some shear. Every element in the mesh is a trapezoid.</p><p>Most importantly, other people have computed it. That gives us a reference we did not make ourselves, and it lets us check single numbers from our program against published tables.</p>',
 '<p>ν = 1/3: Q4 too stiff on coarse meshes because of shear locking. Q6 and QM6 much closer. All three should end at the same value.</p><p>ν close to 0.5: a nearly incompressible material cannot change its volume. Q4 should lock badly, because its bending mode changes the volume (E5 shows why). Q6 and QM6 should not, because their bending mode with a₃ and a₄ keeps the volume constant.</p>',
 '<p>The mesh has n×n elements, n from 2 to 128. We read the vertical displacement of the point Q in the middle of the loaded edge, which is the point used in the literature.</p><p>Normal material: E = 1, ν = 1/3, plane stress, total load 1. Rubber: plane strain with ν = 0.4999 and the same shear modulus. Plane strain is the natural case for rubber, because a thick rubber block cannot get thinner in the third direction either.</p>',
 'E1_cook',
 f'''<p><b>Single numbers against the literature.</b> On the 2×2 mesh our Q4 gives {E1["ps"]["Q4"][0]:.2f} and our QM6 gives {E1["ps"]["QM6"][0]:.2f}. The published values for the compatible and the incompatible element are 11.85 and 21.05 (<a href="https://media.enercalc.com/ec3d_verification/c-04-(cook-membrane-problem).htm">verification table</a>). Both match to all printed digits. Our converged value is {E1["ps_ref_richardson"]:.2f} (Richardson extrapolation of the three finest QM6 meshes), the literature value is 23.96.</p>
<p><b>ν = 1/3.</b> On 2×2 elements Q4 has {pc(E1["ps"]["Q4"][0]/E1["ps_ref_richardson"],0)} of the answer, Q6 {pc(E1["ps"]["Q6"][0]/E1["ps_ref_richardson"],0)}, QM6 {pc(E1["ps"]["QM6"][0]/E1["ps_ref_richardson"],0)}.</p>
<p><b>Rubber.</b> Q4 starts at {pc(E1["pe"]["Q4"][0]/E1["pe_ref_richardson"],0)} and is still only at {pc(E1["pe"]["Q4"][-1]/E1["pe_ref_richardson"],0)} on 128×128 elements (33 000 unknowns). Q6 and QM6 are within 1.5 % from 16×16, within 0.6 % from 32×32, and converge to {E1["pe_ref_richardson"]:.2f} (literature 16.442 for ν → 0.5).</p>''',
 '<p>The match with the published 2×2 values is the strongest independent check we have: a different program, by different people, gives the same numbers for both Q4 and QM6. So our QM6 is the standard incompatible element, not just something that passes our own tests.</p><p>The rubber case shows a second kind of locking that Q6 fixes without being designed for it. The cause is not shear but volume. In plain words: Q4 can only bend by turning into a trapezoid, which squeezes one side and stretches the other. That changes the volume, and rubber refuses to change volume, so the element refuses to bend. Q6 bends into an arc and thins or thickens with a₄, which keeps the volume constant (see E5). For the real world this matters for rubber seals and mounts, for soft tissue, and for metals in plastic flow, which also keep their volume. Ulrik\'s SRI and B-bar elements are made for exactly this problem, so this case is the natural place to compare all five elements.</p>',
 'A strong candidate for the "realistic example" in 2.3: one figure, two materials, and a literature check. The rubber panel is shared ground with Ulrik\'s part.',
 'tools/tests_E.py, tools/examples.py')

E2_t = test('E2', 'A plate with a hole: the stress concentration',
 'Can the elements predict the peak stress at the edge of a hole, and how good is the whole stress field around it?',
 '<p>A hole in a loaded plate is one of the most common details in real structures (bolt holes, rivets, cut-outs), and the stress at its edge is what decides if the part fails. For a small hole in a large plate there is an exact solution (Kirsch): the stress at the top of the hole is exactly 3 times the remote stress, whatever the size of the hole.</p><p>The mesh around a circle is full of curved, non-parallelogram elements, so this is also a realistic version of the patch test question from C1.</p>',
 'All elements should get close to K<sub>t</sub> = 3. This is not a bending problem, so Q4 should not lock here and the improved elements should not win by much. But the elements are trapezoids everywhere, so if the patch test failure matters, Q6\'s stresses should be worse than QM6\'s.',
 '<p>A quarter of the plate (symmetry), hole radius 1, outer size 4. To make the answer exact and not just "approximately an infinite plate", we put the exact Kirsch stresses on the outer edges as loads. Then the exact solution of our finite model is the Kirsch solution, and we know the true stress at every point.</p><p>Six meshes from 4×2 to 128×64 elements. We record two things: σ<sub>x</sub> at the top of the hole (K<sub>t</sub>), and the error in the whole stress field. For the second, we compare the FE stresses with the exact stresses at 25 points in every element and add up the squared differences, weighted with the area (the energy norm). The result is one number: 0.01 means the stresses are about 1 % off on average over the whole plate.</p>',
 'E2_hole',
 f'''<p>K<sub>t</sub> on the 16×8 mesh: Q4 {E2["Kt"]["Q4"][2]:.3f}, Q6 {E2["Kt"]["Q6"][2]:.3f}, QM6 {E2["Kt"]["QM6"][2]:.3f}. Finest mesh: {E2["Kt"]["Q4"][-1]:.4f}, {E2["Kt"]["Q6"][-1]:.4f}, {E2["Kt"]["QM6"][-1]:.4f}.</p>
<p>Stress field error on the finest mesh: Q4 {pc(E2["err"]["Q4"][-1],2)}, Q6 {pc(E2["err"]["Q6"][-1],2)}, QM6 {pc(E2["err"]["QM6"][-1],2)}. All three converge with rate {E2["rate"]["QM6"]:.2f}.</p>''',
 f'''<p>The physics comes out right: all elements find the factor 3. Q4 overshoots to 3.04 on the coarse meshes before coming down, so a coarse Q4 result looks safe but is not "converged". Q6 and QM6 stay within 0.5 % of 3 from about 600 unknowns.</p>
<p>The stress field shows the patch test in a real part. On every mesh Q6's stresses are about {E2["err"]["Q6"][-1]/E2["err"]["Q4"][-1]:.1f} times worse than Q4's, and QM6's are the best. So on a curved mesh Q6 is not an improvement at all for stresses, while QM6 is. All three have the same rate (1, the expected rate for stresses from linear elements), so the element formulation changes the level of the line, not its slope.</p>
<p>A fair conclusion for the report: in a problem without bending, the improved elements give little, and Q6 can even be worse. That is exactly what the theory says they are for.</p>''',
 'A realistic example with an exact solution and a physical number everybody knows. The right panel is a good companion to C1.',
 'tools/tests_E.py, tools/examples.py')

E3_t = test('E3', 'A thick curved beam: what curvature does to the stresses',
 'Can the elements reproduce the stresses in a strongly curved beam, where the simple beam formula is no longer right?',
 '<p>Curved members are everywhere: crane hooks, chain links, frames, pipe bends. In a thick curved beam the bending stress is not a straight line through the thickness. It is higher on the inside of the curve and lower on the outside, and the neutral axis moves towards the inside. This is a classical result from elasticity (Timoshenko and Goodier), so we have an exact solution.</p><p>It is also a bending problem on a mesh of trapezoids (ring sectors), so it combines the two topics of this assignment: locking and distorted elements.</p>',
 'Q4 should lock on the coarse meshes and miss the inner stress badly. Q6 and QM6 should get close to the exact curve even with two elements through the thickness. Q6 and QM6 should be almost equal here, because the trapezoids are mild and become rectangles quickly when refined.',
 '<p>A quarter ring with inner radius 3 and outer radius 4, loaded by a force at one end. As in E2, the exact stresses are put on both ends as loads, so the exact elasticity solution is the answer of our model. Seven meshes from 4×1 to 256×64 elements.</p><p>We look at the hoop stress through the thickness at the section θ = 90°, where the bending moment is largest, and compare it with the exact solution and with the straight beam formula σ = N/A + My/I. We also compute the error in the whole stress field as in E2.</p>',
 'E3_curved',
 f'''<p>Exact stress at the inner edge: {E3["s_exact_inner"]:.2f}, at the outer edge: {E3["s_exact_outer"]:.2f}. The straight beam formula gives {E3["s_straight_inner"]:.2f} and {E3["s_straight_outer"]:.2f}.</p>
<p>Inner edge stress on the 8×2 mesh: Q4 {E3["s_inner"]["Q4"][1]:.2f} ({pc(E3["s_inner"]["Q4"][1]/E3["s_exact_inner"]-1,0)}), QM6 {E3["s_inner"]["QM6"][1]:.2f} ({pc(E3["s_inner"]["QM6"][1]/E3["s_exact_inner"]-1,0)}). On 16×4: Q4 {pc(E3["s_inner"]["Q4"][2]/E3["s_exact_inner"]-1,1)}, QM6 {pc(E3["s_inner"]["QM6"][2]/E3["s_exact_inner"]-1,1)}.</p>
<p>Stress field error on the finest mesh: Q4 {pc(E3["err"]["Q4"][-1],2)}, Q6 {pc(E3["err"]["Q6"][-1],2)}, QM6 {pc(E3["err"]["QM6"][-1],2)}.</p>''',
 f'''<p>The physics: the curvature raises the inner stress by {pc(E3["s_exact_inner"]/E3["s_straight_inner"]-1,0)} compared with the straight beam formula and lowers the outer one by {pc(1-abs(E3["s_exact_outer"])/abs(E3["s_straight_outer"]),0)}. A designer using the straight beam formula for a hook would underestimate the critical stress by about 10 %.</p>
<p>The elements: QM6 sees this effect on a 8×2 mesh. Q4 on the same mesh is even below the straight beam value, so it misses both the size of the stress and the curvature effect. Over all meshes Q6 and QM6 have about 3.6 times smaller stress error than Q4 for the same number of unknowns, which means Q4 needs about 13 times more unknowns for the same accuracy.</p>''',
 'A good realistic example with a physical interpretation that is easy to explain. The middle panel alone could be the figure.',
 'tools/tests_E.py, tools/examples.py')

E4_t = test('E4', 'An L-shaped bracket: a sharp corner that no element can fix',
 'What happens at a sharp inside corner, where the exact stress is infinite? Does a better element help?',
 '<p>Real brackets, shafts with shoulders and welded joints all have inside corners. In linear elasticity the stress at a sharp inside corner is infinite, and theory (Williams) tells us exactly how fast it grows: like r<sup>λ−1</sup>, where r is the distance to the corner and λ = 0.544 for a 270° corner. So we can predict what the FE program should do before running it.</p><p>The same kind of corner exists at the clamped end of our cantilever, so this test also explains the reduced rate in D1.</p>',
 f'<p>The FE stress at the corner should keep growing as the mesh is refined, like h<sup>λ−1</sup> = h<sup>{E4["lambda"]-1:.2f}</sup>, for every element. A stress a bit away from the corner should converge normally. The tip deflection should converge, but slower than for a smooth problem: like h<sup>2λ</sup> = h<sup>{2*E4["lambda"]:.2f}</sup> instead of h².</p>',
 '<p>An L shape, 2 by 2 with one quarter cut away, clamped at the top and loaded downwards at the right end. Square elements of size h = 1/4 to 1/128 (up to 49 000 elements). The elements are squares, so Q6 and QM6 are the same element here.</p><p>We record the von Mises stress at the inner corner (red circle), σ<sub>y</sub> at a point away from the corner (green cross), and the tip deflection. The reference for the tip deflection is extrapolated from the finest meshes.</p>',
 'E4_lbracket',
 f'''<p>Corner stress, QM6: {", ".join(f"{v:.1f}" for v in E4["corner_vm"]["QM6"])}. It never settles. Measured slope {E4["corner_slope"]["QM6"]:.2f} (Q4 {E4["corner_slope"]["Q4"]:.2f}), predicted {E4["lambda"]-1:.2f}.</p>
<p>Stress at the green cross, QM6: {", ".join(f"{v:.3f}" for v in E4["far_sy"]["QM6"])}. Converged to 4 digits.</p>
<p>Tip deflection: rate {E4["tip_rate"]["QM6"]:.2f} for QM6 and {E4["tip_rate"]["Q4"]:.2f} for Q4, predicted {2*E4["lambda"]:.2f}.</p>''',
 '<p>All three predictions come true, with numbers from a theory that has nothing to do with our elements. The corner stress grows forever, at the predicted speed, with every element. A better element only moves the line, it cannot remove the singularity. The deflection converges at the reduced rate, which is also why the cantilever in D1 does not reach rate 2.</p><p>The practical meaning: an FE stress at a sharp corner is a number that depends on the mesh, not a result. Engineers either round the corner (a fillet, which makes the stress finite) or read the stress a bit away from it. A program that is refined until "the peak stress converges" would refine forever here.</p>',
 'A good example of judgement and critical assessment. One figure, a prediction from theory, and a clear practical conclusion.',
 'tools/tests_E.py, tools/examples.py')

E5_t = test('E5', 'Why Q6 does not lock for rubber, and why it is stable',
 'In E1 Q4 locked badly for rubber while Q6 did not. Can we see the reason inside one element, without any load case?',
 '<p>The stiffness eigenvalues of k<sub>e</sub> are the stiffness of the element\'s own deformation modes (as in A3). As ν → 0.5, any mode that changes the volume becomes infinitely stiff. If a mode the element needs for bending is among them, the element locks.</p><p>The same eigenvalues also answer the stability question: an element with more than 3 zero eigenvalues has a deformation mode that costs no energy (an hourglass mode), and a mesh of such elements can deform in a zig-zag pattern without any resistance.</p>',
 'Q4: the pure volume change and the two bending modes (trapezoid shapes, one side squeezed and one stretched) should all blow up. Q6/QM6: only the pure volume change should, because the arc plus the thickness change a₄ bends without changing the volume. Exactly 3 zero eigenvalues for all elements and all shapes.',
 f'Eigenvalues of k<sub>e</sub> in plane strain for a square and a distorted element, ν from 0.3 to 0.499999. For stability: {E5["n_shapes"]} random convex element shapes, each with ν = 0.3 and ν = 0.4999, and the zero eigenvalues counted for all three elements.',
 'E5_rubber_modes',
 f'Q4: {E5["Q4"]} of 5 deformation modes grow like 1/(1 − 2ν). QM6: only {E5["QM6"]}, the pure volume change. The same on the distorted element. Zero eigenvalues: exactly 3 for every one of the {2*E5["n_shapes"]} cases, for Q4, Q6 and QM6.',
 '<p>This is the mechanism behind E1, seen directly. Q4\'s two bending modes become as stiff as the volume change, so a Q4 mesh of rubber can hardly bend at all. In Q6 the bumps take over the bending, and a₄ adds exactly the thickness change that keeps the volume constant. That is the same a₄ that fixed the "missing Poisson effect" in shear locking. One mode, two kinds of locking fixed.</p><p>The stability check is clean: no element shape and no ν gives an extra zero eigenvalue, so Q6 and QM6 have no hourglass modes. That is worth saying because the other common fix for locking, reduced integration (Ulrik\'s SRI), has to be checked for exactly this.</p>',
 'A small figure next to E1, or two sentences. The stability count is one sentence for the "stability issues" asked for on page 1.',
 'tools/tests_E.py')

E6_t = test('E6', 'How close to 0.5 can we go? A round-off limit',
 'Can we make ν as close to 0.5 as we like, or does the computer stop us?',
 '<p>The literature version of the rubber panel uses ν = 0.499999975. When we ran that, QM6 gave numbers that jumped up and down with refinement. Instead of hiding that, we looked for the cause.</p><p>Condensation computes k<sub>e</sub> = k<sub>rr</sub> − k<sub>rc</sub>k<sub>cc</sub>⁻¹k<sub>cr</sub>. For rubber both parts are huge (size λ) and the answer for bending is small (size μ). Subtracting two huge, nearly equal numbers to get a small one loses digits. A computer keeps about 16 digits, and λ/μ = 2·10⁷ eats about half of them.</p>',
 'Results should be smooth for ν up to some limit and then become noisy. The noise should grow with λ/μ, and QM6, which does one more subtraction (G − Ḡ), may be hit first. Two codes with the same formulas but different rounding should start to disagree.',
 'Left: the rubber panel with Q6 and QM6 for ν = 0.4999, 0.499999 and 0.499999975. Right: the softest deformation mode of one element, computed by the Fortran program and by the independent Python code (same formulas, different order of operations), for ν from 0.4 to 0.49999999.',
 'E6_roundoff',
 f'Up to ν = 0.499999 all curves are smooth and agree. At ν = 0.499999975 QM6 gives {E6["cook"]["QM6_0.499999975"][-2]:.2f} on 64×64 and {E6["cook"]["QM6_0.499999975"][-1]:.2f} on 128×128 (the smooth curves give 16.41 and 16.43). The two codes agree to 10⁻¹⁴ for normal materials, and the disagreement grows roughly like (λ/μ)² until it reaches {pc(E6["disagree"]["QM6"][-1],0)} for QM6.',
 '<p>This is a real stability issue of all elements that use static condensation, and a clear example of ill conditioning. It is not a bug: both codes are right to the precision the computer has, and they disagree only because rounding happens in a different order.</p><p>The practical rule: with these elements in double precision, ν = 0.4999 (λ/μ = 5 000) is safe, which is close enough to model rubber. For truly incompressible materials a mixed formulation with pressure as an extra unknown is needed, which is beyond this assignment.</p>',
 'Two sentences in the discussion, or the right panel if there is room. It shows judgement: we found an odd result, explained it and turned it into a rule.',
 'tools/tests_E.py, tools/ketool_pe.f90')

blk = {}
blk['A1'] = test('A1', 'Locking ratio against element shape',
 'Does our Q4 lock exactly as much as Cook\'s formula says, and does Q6 not lock at all?',
 'This is the cleanest possible check: one element, one load, one formula. If the program and the theory agree here, every later test rests on solid ground.',
 'Q4 should follow θ<sub>el</sub>/θ<sub>b</sub> = (1 − ν²)/(1 + (1 − ν)(a/b)²/2) exactly. With ν = 0 the curve should start at 1, with ν = 0.3 at 0.91. Q6 should give exactly 1 for every shape.',
 'One element of length 2a and height 2b, bent by two opposite forces at the right end. We read θ = (u₃ − u₂)/2b and divide by the exact rotation M·2a/EI. 8 aspect ratios, Q4 and Q6 with two Poisson\'s ratios and QM6 with one: 40 runs.',
 'A1_lock_ratio',
 f'All 16 Q4 points sit on Cook\'s curves. The largest difference is {A1["max_dev_from_cook"]:.1e}. Q6 and QM6 give 1.0000 at every aspect ratio, for both values of ν.',
 'The formula has two parts and the plot separates them. The $(a/b)^2$ term is the fake shear and kills long elements. The 1 − ν² is the missing Poisson effect and limits even very short elements. Q6 fixes both: a₃ removes the shear and a₄ adds the Poisson thickness change. If a₄ did not work, Q6 would stop at 0.91 like a short Q4.',
 'Replaces the three numbers in the single element paragraph of 2.1 (it is already Figure 2 there). One sentence on the ν = 0 curve is worth adding.',
 'tools/tests_A.py')

blk['A2'] = test('A2', 'The same 40 elements, arranged four ways',
 'Is a Q4 result bad because there are too few elements, or because they have the wrong shape?',
 'Usually more elements means a better answer. Here the number is kept fixed at 40, so only the arrangement changes. That isolates the shape from the number.',
 'From A1: Q4 should be best where a/b is close to 1 and terrible for long elements. Q6 should be good everywhere, a little worse for very long elements because the moment changes a lot along one element.',
 'Cantilevers with 40×1, 20×2, 10×4 and 5×8 elements, so the element aspect ratio a/b goes from 0.25 to 16. Q4 with ν = 0.3 and ν = 0, Q6 and QM6. Divided by δ<sub>ref</sub>.',
 'A2_same_elements',
 f'Q4: {", ".join(pc(v,0) for v in A2["Q4"])}. Q4 with ν = 0: {", ".join(pc(v,0) for v in A2["Q4_nu0"])}. Q6 = QM6: {", ".join(pc(v,1) for v in A2["Q6"])}.',
 '<p>Two things stand out. First, 40×1 and 20×2 give the same Q4 result (89 %) for different reasons. 40×1 has short elements, so the fake shear is small, but every element still misses the Poisson effect, and 89 % is almost exactly the 1 − ν² = 0.91 limit from A1. Setting ν = 0 lifts it to 97 %. For 20×2 (square elements) ν hardly matters, again as A1 predicts. So the two Q4 errors show up on a real structure, not only in one element.</p><p>Second, Q6 at 40×1 gives 100.03 %, slightly above the converged answer. An incompatible element is not guaranteed to be too stiff (Cook 3.10), and this is that effect, measured.</p>',
 'A good creative test for 2.1: it shows that we understand where the Q4 error comes from, not only how big it is.',
 'tools/tests_A.py')

blk['A3'] = test('A3', 'What condensation actually changes: the element modes',
 'Q6 is "softer in bending". Can we see exactly which deformations got softer and which did not?',
 'The eigenvalues of k<sub>e</sub> are the stiffness of the element\'s natural deformation modes. The eigenvectors show what those modes look like. Comparing Q4 and Q6 shows the effect of condensation without any load case.',
 'From the theory: k<sub>e</sub> = k<sub>rr</sub> − k<sub>rc</sub>k<sub>cc</sub>⁻¹k<sub>cr</sub>, and the subtracted part is zero for uniform strains. So only modes that activate the bumps, the bending modes, should change. There should still be exactly 3 zero eigenvalues (rigid body motion).',
 'One 2×1 element (a/b = 2). Eigenvalues and eigenvectors of k<sub>e</sub> for Q4 and Q6. For Q6 we draw the modes with the bumps added back, so the curved edges show.',
 'A3_element_modes',
 f'Q4: {", ".join(f"{v:.1f}" for v in A3["Q4"][3:])}. Q6: {", ".join(f"{v:.1f}" for v in A3["Q6"][3:])}. Both have 3 zeros. Only the two bending modes changed.',
 'The picture says it all: Q4 "bends" by tilting into a trapezoid, Q6 bends into an arc. The stretch, shear and expansion modes are identical to the last digit. That is the theory statement "condensation can only remove energy, and only where the bumps are activated" made visible.',
 'Fits the "Q6 is never stiffer than Q4" paragraph in 1.6, or as a small figure in 2.1. Replaces the eigenvalue sentence there.',
 'tools/tests_A.py')

blk['A4'] = test('A4', 'Independent checks: a second code, and no condensation',
 'Is the Fortran element right, and is static condensation really exact?',
 'All other tests use the same Fortran code. Here we write the elements a second time in Python, directly from the formulas, and solve the same cantilevers in two ways: with the bumps condensed, and with the bumps kept as extra global unknowns.',
 'If both codes are right, all three answers should agree to rounding error. Condensation only changes the order of the elimination, so condensed and full solves must agree.',
 'Four cantilevers (rectangular and distorted, Q6 and QM6). The element matrices of the two codes were also compared directly for a skewed element: they agree to 10⁻¹⁶.',
 'A2_same_elements' if False else 'A1_lock_ratio',
 f'<table><tr><th>element</th><th>mesh</th><th>s</th><th>Fortran</th><th>Python, condensed</th><th>Python, bumps global</th><th>unknowns</th><th>difference</th></tr>{a4rows}</table>',
 'The Fortran and the independent code agree to the 9 digits the Fortran prints. Keeping the bumps as global unknowns more than doubles the system size (66 → 146) and gives the same answer to 10⁻¹². So condensation saves work and changes nothing.',
 'One sentence and this table in the static condensation part of the validation. It is exactly the "alternative calculation" the teachers ask for.',
 'tools/tests_A.py, tools/elem.py').replace(f'<figure><img src="{img("A1_lock_ratio")}" alt="Independent checks: a second code, and no condensation"><figcaption>File: <code>plots/A1_lock_ratio.png</code> (and <code>.pdf</code> for the report)</figcaption></figure>', '')

blk['B1'] = test('B1', 'Shear and axial stress along the top edge',
 'Do the bump strains G·a really matter for the stresses, and where?',
 'The top edge of the beam is free, so the true shear stress there is exactly zero. That makes it a sharp test: any shear we see is fake.',
 'Q4 should show large fake shear that changes sign along each element (it grows towards the element ends). Q6 before step 3 should look like Q4, even though its displacements are right. Q6 after step 3 should be close to zero.',
 'The 10×2 cantilever. Stresses at 5 points along the top edge of each element, from <code>plane42_ss_point</code>. "Before step 3" is the same input run with the program version from before step 3. Its displacements are identical (difference 0).',
 'B1_top_edge_stress',
 f'Largest |τ<sub>xy</sub>| on the top edge: Q4 {B["tau_top_max"]["Q4"]:.1f}, Q6 before step 3 {B["tau_top_max"]["Q6_before_step3"]:.1f}, Q6 after step 3 {B["tau_top_max"]["Q6_after_step3"]:.2f}. Centre stresses are identical before and after step 3 (difference {B["centre_stress_diff_step3"]:.0e}).',
 '<p>Without step 3, Q6 has the right displacements and wrong stresses: the fake shear is even larger than for Q4, because Q6 bends more and B·d alone cannot see the bumps that cancel the shear. After step 3 the shear is a constant −1.0 along the edge. That is not zero, but it is exactly the average of the true parabolic shear over the top element layer (−V/A over half the height). A constant shear per element is the best Q6 can do, and it gets that best answer.</p><p>The centre values do not change at all, because the bump slopes are zero at ξ = η = 0. This is why the stress table in the output file looked the same before and after step 3.</p>',
 'The key figure for step 3. It shows prediction, failure and fix in one plot.',
 'tools/tests_B.py')

blk['B2'] = test('B2', 'Stresses through the height',
 'How close do the element stresses come to beam theory across a section?',
 'Beam theory gives a linear σ<sub>x</sub> and a parabolic τ<sub>xy</sub> through the height. A good element should reproduce the first and approximate the second.',
 'Q4 σ<sub>x</sub> should be too small (too stiff) and jump between layers. Q6 should follow the straight line. A constant shear per element cannot follow a parabola, but should get the average of each layer.',
 '10×4 cantilever, section x = 4.5 (the middle of an element column), 5 points per element through the height.',
 'B2_through_height',
 f'Q6 σ<sub>x</sub> lies on the beam theory line. Q6 shear per layer: {", ".join(f"{v:.3f}" for v in B["q6_tau_4layers"].values())}. Exact layer averages of the parabola: {", ".join(f"{v:.3f}" for v in B["layer_avg_exact_4layers"])}.',
 'The Q6 shear in each layer is within 0.04 of the exact layer average, and the four layers add up to the full shear force exactly. The element cannot draw a parabola, but it distributes the force correctly. Q4 is off by about 25 % in σ<sub>x</sub>, matching its 72 % stiffness for this mesh.',
 'Optional second stress figure, or a sentence with the numbers.',
 'tools/tests_B.py')

blk['C1'] = test('C1', 'A map of where Q6 fails the patch test',
 'How badly does Q6 fail the patch test, and does it depend on how distorted the elements are?',
 'The usual patch test is one mesh and one yes or no. By moving the middle node of a 2×2 patch over a grid of 500 positions we get the whole picture at once.',
 'Zero error only where all four elements are parallelograms, which for this patch is only the centre point. The error should grow with distortion. Q4 and QM6 should be exact everywhere.',
 'A 2×2 patch, middle node moved over a 29×29 grid (positions that make an element non-convex are left out). Uniform stress σ<sub>x</sub> = 1 applied as exact boundary tractions, only rigid body motion held. Error = largest stress error at 25 points per element.',
 'C1_patch_map',
 f'Q6: up to {pc(C["C1_max_err"]["Q6"],0)}, zero only at the centre. Q4: {C["C1_max_err"]["Q4"]:.0e}. QM6: {C["C1_max_err"]["QM6"]:.0e}, everywhere.',
 'The map turns "Q6 fails the patch test on skewed elements" into something you can read off: about 10 % if the node is moved 10 % of the element size up or down, and 40 % at 35 %. Moving the node sideways hurts less than up and down, because then the elements stay closer to parallelograms for a horizontal stress. QM6 is exact on every single one of the 500 meshes.',
 'The main figure for bullet 4. Replaces the single number from patch2.',
 'tools/tests_C.py')

blk['C2'] = test('C2', 'Which shapes fail? Testing the parallelogram rule',
 'The theory says Q6 only fails when G does not average to zero, which happens for every shape except parallelograms. Is that exactly the boundary?',
 'This tests the explanation, not only the element. A parallelogram is "skewed" but should pass. A trapezoid looks almost rectangular but should fail.',
 'Rectangles and parallelograms: Q6 exact. Trapezoids and random shapes: Q6 fails. QM6 exact on all four.',
 'Four 3×3 meshes. Each is tested with σ<sub>x</sub>, σ<sub>y</sub> and τ<sub>xy</sub> as uniform stress, and the worst error is kept.',
 'C2_which_shapes_fail',
 f'<table><tr><th>mesh</th><th>Q4</th><th>Q6</th><th>QM6</th></tr>{c2rows}</table>',
 'The rule is exact. The heavily sheared parallelogram mesh passes to 10⁻¹⁵, while the trapezoid mesh, which looks less distorted, fails by 110 %. So the problem is not "skew", it is "not a parallelogram", exactly as the Ḡ argument says: in a parallelogram det J is constant, so the plus and minus parts of the bump slopes cancel.',
 'A strong small figure for the QM6 section. It shows we understand why, not only that.',
 'tools/tests_C.py')

blk['C3'] = test('C3', 'The skewed cantilever',
 'How sensitive is each element to distortion in bending?',
 'Real meshes are never perfect. This shows how the three elements react when the vertical lines of the cantilever mesh are tilted by an increasing amount.',
 'Q4 locks anyway and should get a bit worse. Q6 and QM6 should start equal (rectangles) and lose some accuracy with distortion. Which one loses more is not obvious beforehand.',
 'Cantilever meshes 10×2 and 20×4, interior vertical lines tilted alternately left and right by s element lengths, s from 0 to 0.5.',
 'C3_skewed_cantilever',
 f'At s = 0.3 on 10×2: Q4 {pc(C["C3"]["Q4_10x2"][6],0)}, Q6 {pc(C["C3"]["Q6_10x2"][6],0)}, QM6 {pc(C["C3"]["QM6_10x2"][6],0)}. On 20×4 all distortion effects are much smaller.',
 '<p>A surprise: on the coarse mesh QM6 looks worse than Q6. This is an honest result and an important one. Q6 is softer than QM6 on a distorted mesh, but that extra softness comes from the same defect that makes it fail the patch test: its bumps switch on when they should not. Here that spurious softness happens to cancel part of the locking, so Q6 looks better.</p><p>Test D1 shows that this is luck and not accuracy: on a refined mesh that stays distorted, Q6 overshoots and converges to the wrong value, while QM6 converges to the right one.</p>',
 'Show it together with D1. On its own it could give the wrong conclusion, which is exactly the point to make in the report.',
 'tools/tests_C.py')



body = f'''
<header>
<p class="kick">FEM final assignment · group 18 · bullets 3, 4, 5 and my part of 6</p>
<h1>Validation tests: what we tested, why, and what we learned</h1>
<p class="lead">Every number and plot on this page comes from our own Fortran program, run on input files that the scripts in <code>validation/tools</code> generate. Each test starts with a question, says what we expected before running it, and ends with what the result tells us. Group E is new: realistic examples with exact or published references, and together with D1 they are the extensive convergence study. The plots are ready for the report as PDF files in <code>validation/plots</code>.</p>
</header>

<section class="head">
<h2>The main findings</h2>
<ol>
<li><b>Q6 only changes bending.</b> Two eigenvalues drop, the other six are untouched (A3).</li>
<li><b>Step 3 matters for stresses, not displacements.</b> Without it Q6 shows a fake shear of 23 on a free edge, with it the right average (B1).</li>
<li><b>Q6 fails the patch test on every non-parallelogram, QM6 never.</b> Up to {pc(C["C1_max_err"]["Q6"],0)} error over 500 meshes for Q6, below 10⁻¹⁴ for QM6 (C1).</li>
<li><b>Q6's gaps close like h³ where the stress is smooth</b>, as the theory in 1.5 predicts, but slowly at a singular corner (C4).</li>
<li><b>On a mesh that stays distorted, Q6 converges to the wrong answer and QM6 does not</b> (D1). Under normal refinement Q6's patch error halves with h (D3).</li>
<li><b>Our Q4 and QM6 match published values for Cook's membrane to all printed digits</b> (11.85 and 21.05), and for rubber Q4 is at 75 % even on 128×128 elements while Q6 and QM6 are within 1.5 % from 16×16 (E1).</li>
<li><b>On a curved mesh Q6 gives worse stresses than Q4</b>, QM6 the best. All elements find K<sub>t</sub> = 3 at a hole (E2).</li>
<li><b>In a thick curved beam QM6 sees the 10 % curvature effect on an 8×2 mesh</b>, Q4 needs about 13 times more unknowns for the same stress accuracy (E3).</li>
<li><b>A sharp corner beats every element.</b> The corner stress grows like h<sup>−0.43</sup>, theory says h<sup>−0.46</sup> (E4).</li>
<li><b>Q6 does not lock for rubber because a₄ lets it bend without changing volume</b>, and it has no hourglass modes. Near ν = 0.5 round-off sets a limit, QM6 first (E5, E6).</li>
</ol>
</section>

<section class="setup">
<h2>The common test case and how we measure error</h2>
<p>Groups A to D use the cantilever from the report: length L = 10, height h = 1, E = 1000, ν = 0.3, clamped at x = 0 and loaded by P = 1 at the tip. We use two references.</p>
<ul>
<li><b>Beam theory (Timoshenko)</b>: δ = PL³/3EI + PL/κGA = {D['beam_theory']:.4f}.</li>
<li><b>A converged FE value</b>: Q6 on 160×16, 320×32 and 640×64 elements, extrapolated with Richardson's method: δ<sub>ref</sub> = {D['REF']:.5f}. Q4 on 640×64 gives {D['REF_Q4_640']:.5f} and is still approaching the same value from below.</li>
</ul>
<p class="means"><b>A small finding on its own</b>The converged FE value is {D['beam_vs_ref_percent']:.2f} % below beam theory, because the clamp holds the whole end section and beam theory does not. This is why the convergence studies use the FE reference: otherwise the errors would stop at 0.17 % and hide the convergence rate.</p>
</section>

<h2 class="grp">A · The Q6 element itself (steps 1 and 2)</h2>
{blk['A3']}

<h2 class="grp">B · Stresses in Q6 (step 3)</h2>
{blk['B1']}

<h2 class="grp">C · Skewed elements: Q6 against QM6 (step 4)</h2>
{blk['C1']}
{blk['C3']}
{C4_new}

<h2 class="grp">D · Convergence on the cantilever (bullet 6)</h2>
{D1_new}
{D3_new}

<h2 class="grp">E · Realistic examples and the extensive convergence study (bullet 6)</h2>
<section class="setup">
<p>The assignment asks for "more advanced and realistic examples with complex geometries and physical interpretations and discussions of the results and stability issues", and for "extensive convergence studies". Each example below has a reference we did not compute ourselves: a published value, an exact elasticity solution, or a prediction from theory. Each is run on 6 or 7 meshes with all three elements. Together with D1 that is 7 convergence studies and about 130 runs.</p>
<p>For the plate and the curved beam we put the exact stresses on the boundary as loads. Then the exact solution is also the exact answer of our finite model, so every error we measure is the element\'s error and nothing else.</p>
</section>
{E1_t}
{E2_t}
{E3_t}
{E4_t}
{E5_t}
{E6_t}

<section class="map">
<h2>All convergence studies in one table</h2>
<p>Rate p means the error falls like h<sup>p</sup> (h = element size). "Unknowns for 1 %" is read off the curves (the cost of a 1 % answer).</p>
<table class="ov"><tr><th>test</th><th>case</th><th>measured quantity</th><th>expected rate</th><th>rate Q4 / Q6 / QM6</th><th>unknowns for 1 %: Q4</th><th>Q6</th><th>QM6</th></tr>{ov_rows}</table>
<div class="means"><b>What the table says</b><p>Four things, each confirmed more than once.</p>
<p>1. In bending (D1, E1, E3) the improved elements reach 1 % with about 7 to 27 times fewer unknowns than Q4. Without bending (E2) the gain is small.</p>
<p>2. The element changes how high the error line is, not how steep it is in the end. The slope is set by the problem: 2 for deflections and 1 for stresses when everything is smooth, and less where the geometry has a corner with infinite stress (E4, and the clamped corners in D1 and E1).</p>
<p>3. Q6 is the only element that can fail: it converges to a wrong value on the trapezoid mesh (D1, rate 0.05) and gives worse stresses than Q4 on a curved mesh (E2). QM6 never fails, apart from round-off when ν is extremely close to 0.5 (E6).</p>
<p>4. Q4 can fail in a different way: for rubber (E1) it never reaches 1 % on any mesh we ran.</p></div>
<p>Ulrik\'s SRI and B-bar elements can be added as two more columns by adding their element names to <code>fem.py</code> and the element lists in the scripts, which would make the table the comparison of "the various approaches" that bullet 6 asks for.</p>
</section>

<section class="map">
<h2>Where each test goes in the report</h2>
<table>
<tr><th>Report section</th><th>Tests</th><th>Suggested figures</th></tr>
<tr><td>Q6 and condensation (steps 1, 2)</td><td>A3</td><td>A3, or one sentence</td></tr>
<tr><td>Q6 stresses (step 3)</td><td>B1</td><td>B1</td></tr>
<tr><td>Distorted elements, QM6 (step 4)</td><td>C1, C3, C4</td><td>C1, C3 next to D1</td></tr>
<tr><td>1.5 incompatibility paragraph</td><td>C4</td><td>one sentence with the h³ result, or the right panel</td></tr>
<tr><td>2.3 Convergence studies</td><td>D1, D3, the overview table</td><td>D1 and the overview table</td></tr>
<tr><td>Realistic examples</td><td>E1 to E6</td><td>E1 and one of E2, E3, E4. E5 and E6 as sentences</td></tr>
</table>
<p>That is about 6 to 8 figures for my part. Not everything has to go in: each test also works as one sentence with its numbers.</p>
</section>

<details class="hidden">
<summary>Other tests (hidden: A1, A2, A4, B2, C2). Still valid, not planned for the report. Click to show.</summary>
{blk['A1']}
{blk['A2']}
{blk['A4']}
{blk['B2']}
{blk['C2']}
</details>

<section class="map">
<h2>The folder</h2>
<table>
<tr><td><code>validation/plots</code></td><td>every figure as PNG (for viewing) and PDF (for the report)</td></tr>
<tr><td><code>validation/results/summary.json</code></td><td>every number on this page</td></tr>
<tr><td><code>validation/tools/fem.py</code></td><td>writes input files, runs the program, reads the results (and reuses results if an input file did not change)</td></tr>
<tr><td><code>validation/tools/examples.py</code></td><td>meshes, loads and exact solutions for group E</td></tr>
<tr><td><code>validation/tools/tests_A.py … tests_E.py</code></td><td>one script per group, each makes its plots and numbers</td></tr>
<tr><td><code>validation/tools/elem.py</code></td><td>the independent Python version of Q4, Q6 and QM6</td></tr>
<tr><td><code>validation/tools/pointstress.f90</code>, <code>ketool_pe.f90</code></td><td>the course program plus one loop that writes the stresses at 25 points per element, and a tool that prints one element matrix in plane strain</td></tr>
</table>
<p>No existing file of the course program was changed for these tests. See <code>validation/README.md</code> for how to rerun everything.</p>
</section>
'''

css = '''
:root{color-scheme:light dark;--bg:light-dark(#fbfaf7,#15171a);--card:light-dark(#fff,#1c1f23);--ink:light-dark(#1d1d1f,#e8e6e1);--muted:light-dark(#5e5e63,#a9a7a1);--line:light-dark(#e1ded6,#34373d);--acc:#1f6fb5;--q6:#1f6fb5;--qm6:#e07b1a;--ok:#2a9d55;--soft:light-dark(#eef4fb,#1b2633);--warm:light-dark(#fdf6e7,#2a2618)}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 "Source Serif 4",Georgia,serif}
main{max-width:980px;margin:0 auto;padding:36px max(4vw,14px) 80px}
h1{font-size:clamp(28px,4vw,40px);line-height:1.1;margin:6px 0 12px;text-wrap:balance}
h2{font-size:24px;margin:40px 0 12px}
h2.grp{border-top:2px solid var(--ink);padding-top:18px}
h3{font-size:20px;margin:0 0 12px;display:flex;gap:12px;align-items:baseline}
h4{font:600 14px "Source Sans 3",system-ui,sans-serif;color:var(--muted);margin:14px 0 4px;text-transform:none}
.kick{font:600 14px "Source Sans 3",system-ui,sans-serif;color:var(--muted);margin:0}
.lead{color:var(--muted);font-size:18px;max-width:70ch}
.tid{font:700 15px "Source Sans 3",system-ui,sans-serif;background:var(--ink);color:var(--bg);border-radius:6px;padding:2px 8px}
section.test,section.head,section.setup,section.map{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin:18px 0}
section>h2{margin-top:0}section.head ol{padding-left:22px}section.head li{margin:6px 0}
.q{background:var(--soft);border-radius:10px;padding:10px 14px;font-size:17px}
.q b,.means b,.rep b{display:block;font:600 13px "Source Sans 3",system-ui,sans-serif;color:var(--muted);margin-bottom:2px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:4px 22px}
figure{margin:14px 0}figure img{width:100%;height:auto;background:#fff;border-radius:8px;border:1px solid var(--line)}
figcaption{font:13px "Source Sans 3",system-ui,sans-serif;color:var(--muted);margin-top:4px}
.means{background:var(--warm);border-radius:10px;padding:10px 14px;margin:12px 0}
.means p{margin:6px 0}
.rep{border-left:3px solid var(--ok);padding:4px 12px;margin:10px 0}
.files{font-size:13px;color:var(--muted);margin:6px 0 0}
code{font:14px ui-monospace,Menlo,monospace;background:light-dark(#f1efe8,#262a30);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;font:15px "Source Sans 3",system-ui,sans-serif;margin:8px 0;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:5px 10px;text-align:left;white-space:nowrap}
th{color:var(--muted);font-weight:600}
table.ov{display:table;font-size:14px}table.ov th,table.ov td{white-space:normal;padding:5px 7px}
details.hidden{margin:30px 0;border:1px dashed var(--line);border-radius:14px;padding:10px 16px}
details.hidden>summary{cursor:pointer;font:600 15px "Source Sans 3",system-ui,sans-serif;color:var(--muted);padding:6px 0}
a{color:var(--acc)}
'''
html = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Validation tests explained</title>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet">
<style>{css}</style></head><body><main>{body}</main></body></html>'''
html = html.replace('$(a/b)^2$', '(a/b)²')
out = os.path.join(ROOT, 'Validation-tests-explained.html')
open(out, 'w').write(html)
print(out, len(html))