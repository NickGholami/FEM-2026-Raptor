"""Builds validation/Snapfit-section.html: a draft report section on a cantilever snap fit."""
import base64, json, os, re
import numpy as np
from style import ROOT
import snapfit as S

G = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))['G']
A, T = G['arm']['1.0'], G['arm']['0.5']
D = G['design']
R = G['root']; RT = G['root_taper']


def img(name):
    b = base64.b64encode(open(os.path.join(ROOT, 'plots', name + '.png'), 'rb').read()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{name}">'


pct = lambda v: f'{100 * v:.2f}'.rstrip('0').rstrip('.')
a = S.L - S.LH / 2
I = S.B * S.T0 ** 3 / 12
P_beam = 3 * S.E * I * S.Y / a ** 3
eps_beam = 3 * S.T0 * S.Y / (2 * a ** 2)
M1 = (a - 2.0) / a                         # moment at the middle of a 4 mm first element, relative to the root
kq, eq = A['k_ratio']['Q4'], A['e_ratio']['Q4']
km, em = A['k_ratio']['QM6'], A['e_ratio']['QM6']
growth = G['sharp_growth']

body = f'''
<header>
<p class="kick">Draft for Section 3 · not in the report yet</p>
<h1>A cantilever snap fit</h1>
</header>

<div class="note"><b>About this draft.</b> Written as it would stand in the report, in the same style as the rest. It would replace 3.1 (the curved beam), and is about 2.5 pages with the two figures and the table, or about 2 if Figure G1c is dropped. All numbers come from the Fortran program through <code>validation/tools/snapfit.py</code> and <code>tests_G.py</code>, and the figures are <code>plots/G1_snapfit.png</code> and <code>plots/G2_root.png</code>. It links back to the shear locking test in 2.1 and to the L-bracket corner in 3.2. One new reference is needed, the Bayer snap fit design guide.</div>

<article>
<h2>3.1 A cantilever snap fit</h2>

<p>Battery lids and plastic enclosures are often held together by snap fits, a short plastic arm with a hook that is pushed aside by the mating part and springs back behind an edge. For a model this is an unusual load case, because the deflection is given. The hook must move the height of the undercut Y, whatever the design. Two numbers then decide whether the joint works. The deflection force sets how hard the parts are to push together and how firmly they hold, and the strain at the root sets whether the arm breaks. The arm is a short beam in bending, where Q4 locks, so the question is which of the two numbers survives the locking.</p>

<p>The arm in Figure G1a is L = {S.L:g} mm long, t = {S.T0:g} mm thick and {S.B:g} mm wide, with an undercut of Y = {S.Y:g} mm on a hook over the last {S.LH:g} mm. The material is PC/ABS with E = {S.E / 1000:g} GPa and ν = {S.NU:g}, and the permissible strain is taken as {pct(S.EPS_ALLOW)} % <span class="cite">[Bayer]</span>. In the arm model the root is held like the root of a beam. In the root model the arm grows out of a 4 mm wall clamped at its back, with a sharp inner corner or a fillet of radius r. Beam theory with the load at the middle of the hook, a = {a:g} mm from the root, gives P = 3EIY/a³ = {P_beam:.1f} N and ε = 3tY/(2a²) = {pct(eps_beam)} %, and the converged arm model gives {A['P']:.1f} N and {pct(A['eps'])} %. The arm thus sits just below the strain limit, which makes the accuracy of both numbers matter.</p>

<figure>{img('G1_snapfit')}<figcaption><b>Figure G1.</b> (a) Root model with a 1 mm fillet, coarsest mesh. (b) Arm model: deflection force and largest strain for the full undercut against the mesh, relative to converged values. Q6 equals QM6 here since all elements are rectangles. (c) Surface strain at full undercut for a constant and a tapered arm.</figcaption></figure>

<h3>The force is wrong, the strain is not</h3>

<p>With the elements twice as long as they are high, Q4 predicts a deflection force {kq[0]:.1f} times too high with one element across the arm and {100 * (kq[1] - 1):.0f} % too high with two, see Figure G1b. The strain from the same meshes is only {100 * (1 - eq[0]):.1f} % and {100 * (1 - eq[1]):.1f} % too low. The undercut prescribes the bent shape of the arm, and the bending strain follows from that shape. Locking adds a stiff shear term that costs force but barely changes the shape. For a part loaded by a known force the same mesh would give only {100 * A['s_ratio']['Q4'][0]:.0f} % of the root stress, so which Q4 result can be trusted depends on whether the load is a force or a displacement. QM6 has the force within {100 * (km[0] - 1):.0f} % on one element but the strain {100 * (1 - em[0]):.0f} % low. That is not locking. A 4 mm long element only sees roughly the average bending over its length, and the moment at its middle is already {100 * (1 - M1):.0f} % below the root value.</p>

<p>To see what the force error means, the thickness was adjusted until each model predicted a mating force of 25 N, with W = P(μ + tan α)/(1 − μ tan α) for a 30° ramp and an assumed friction coefficient μ = {S.MU:g}. A designer trusting Q4 with one element across would choose a {D[0]['t0']:.2f} mm arm that really closes at {D[0]['W_true']:.0f} N, see Table G1. If the retention face is angled so the joint can be opened, the opening force falls by the same factor and the lid comes off just as easily. The strain check would never reveal this, since Q4 has the strain right for every arm in the table.</p>

<table>
<tr><th>Model used for the design</th><th>Thickness</th><th>Mating force, model</th><th>Mating force, real</th><th>Strain, model</th><th>Strain, real</th></tr>
{''.join(f"<tr><td>{d['mesh'].replace('Q4, 1 across', 'Q4, 1 element across').replace('Q4, 2 across', 'Q4, 2 elements across')}</td><td>{d['t0']:.2f} mm</td><td>{d['W_model']:.0f} N</td><td>{d['W_true']:.1f} N</td><td>{100 * d['eps_model']:.2f} %</td><td>{100 * d['eps_true']:.2f} %</td></tr>" for d in D)}
</table>
<p class="tabcap"><b>Table G1.</b> Arm thickness chosen so that each model predicts a mating force of 25 N. Real values from the converged QM6 model of the chosen arm.</p>

<h3>Spreading the strain with a taper</h3>

<p>In the constant arm only the root is near the limit, see Figure G1c. Tapering the thickness linearly from 2 mm to 1 mm lowers the largest strain to {pct(T['eps'])} % and makes it almost constant over the first half of the arm, so {100 * (G['taper_gain_fe'] - 1):.0f} % more undercut would be possible. Beam theory with the load at the very tip gives {100 * (G['taper_gain_tipload_beam'] - 1):.0f} %, close to the more than 60 % quoted by <span class="cite">[Bayer]</span>. The smaller gain here comes from the stiff hook, which keeps the outer part of the arm from bending. The taper also changes how Q4 fails. With one element across, the strain is now {100 * (T['e_ratio']['Q4'][0] - 1):.0f} % too high. The elements become thinner towards the hook and lock harder there, which pushes the bending towards the root. The cancellation seen for the constant arm only works when the locking is even along the arm.</p>

<h3>The root decides</h3>

<p>Both models so far have an ideal root. With a sharp corner at the wall the peak stress grows by {100 * (growth[0] - 1):.0f} % to {100 * (growth[-1] - 1):.0f} % each time the elements are halved, see Figure G2a, approaching the factor 2<sup>0.456</sup> = 1.37 set by the corner exponent λ = 0.544, as for the L-bracket in Section 3.2. The peak stress of a sharp corner model is decided by the mesh, not by the arm. With a fillet it converges, changing by less than 1 % between the two finest meshes, and the peak sits on the fillet close to the arm, see Figure G2b. Relative to beam theory the factor is {R['0.25']['Kt'][-1]:.2f}, {R['0.5']['Kt'][-1]:.2f} and {R['1.0']['Kt'][-1]:.2f} for r = 0.25, 0.5 and 1 mm. Q4, Q6 and QM6 agree within about 1 % there on fine meshes, even though the fillet elements are distorted.</p>

<figure>{img('G2_root')}<figcaption><b>Figure G2.</b> (a) Peak stress at the root relative to beam theory against the element size, QM6. The dotted line has the slope of the corner singularity. (b) Largest principal stress around a 0.5 mm fillet.</figcaption></figure>

<p>The wall also gives a little, making the arm {100 * (R['0.5']['soft'] - 1):.0f} % softer with a 0.5 mm fillet, which lowers the strain for a given undercut but not enough to offset the fillet. At full undercut the constant arm reaches {pct(R['0.5']['eps_Y'][-1])} % with r = 0.5 mm and {pct(R['1.0']['eps_Y'][-1])} % with r = 1 mm, both above the permissible {pct(S.EPS_ALLOW)} %. The arm that passed on beam theory is overstrained at the root. The tapered arm reaches {pct(RT['0.5']['eps_Y'][-1])} % and {pct(RT['1.0']['eps_Y'][-1])} % and passes, with a mating force of {RT['1.0']['W']:.0f} N.</p>

<p>A snap fit can therefore mislead in two separate ways. Q4 gets the force wrong by a factor of two while the strain looks right, and no element gets the strain right when the root is idealised. Whether the joint holds is a question for the element, and whether it breaks is a question for the geometry of the root.</p>

<p class="refs"><b>Reference for this section.</b> Bayer MaterialScience, <i>Snap Fit Joints for Plastics, A Design Guide</i>, Bayer MaterialScience LLC, Pittsburgh.</p>
</article>
'''

css = open(os.path.join(os.path.dirname(__file__), 'build_flexure_html.py')).read().split("css = '''")[1].split("'''")[0]
html = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A cantilever snap fit (draft)</title><style>{css}</style></head><body>{body}</body></html>'
out = os.path.join(ROOT, 'Snapfit-section.html')
open(out, 'w').write(html)
txt = re.sub(r'<[^>]+>', ' ', body.split('<article>')[1])
txt = re.sub(r'data:image[^"]+', '', txt)
print(out, len(html), 'words', len(txt.split()))
for bad in [';', '—', '–', ' we ', ' our ', ' us ', 'Conclusion']:
    if bad in txt:
        print('CHECK', repr(bad), [m.start() for m in re.finditer(re.escape(bad), txt)][:5])
print(re.findall(r'\w+-\w+', txt))
