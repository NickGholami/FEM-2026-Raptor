"""Builds validation/Flexure-stage-section.html: a draft report section on the compliant stage."""
import base64, json, os
from style import ROOT

S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))['F']
L, N = S['leaf'], S['notch']


def img(name):
    b = base64.b64encode(open(os.path.join(ROOT, 'plots', name + '.png'), 'rb').read()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{name}">'


r = lambda f, i: L['k'][f][i] / L['kref']
rn = lambda f, i: N['k'][f][i] / N['kref']
s_leaf_mm = 60.0 * L['kref']                       # nominal root stress per N times stiffness
s_neck_mm = N['stress']['QM6'][-1] * N['kref']
stroke_leaf, stroke_notch = 100 / s_leaf_mm, 100 / s_neck_mm
l_h = 28.0
drop_leaf = 0.6 * stroke_leaf ** 2 / 40 * 1000
drop_notch = stroke_notch ** 2 / (2 * l_h) * 1000
tilt_leaf = -L['tilt']['QM6'][-1] * L['kref'] * 1e6
tilt_notch = -N['tilt']['QM6'][-1] * N['kref'] * 1e6
dL = sum(x['dL'] for x in L['root']) / 3

body = f'''
<header>
<p class="kick">Draft for Section 3 · not in the report yet</p>
<h1>A compliant positioning stage</h1>
</header>

<div class="note"><b>About this draft.</b> This is written as it would stand in the report, in the same style as the rest (no we, no semicolons or dashes, no "Conclusion" labels). It would replace 3.1 (the curved beam). With the three figures it is about 2.5 pages, or about 2 pages if Figure F1 is left out or made smaller. All numbers come from the Fortran program, using <code>validation/tools/flexure.py</code> and <code>tests_F.py</code>. The two hypothesis tests (longer leaves, thinner necks) were done for this section and are not in Section 2.</div>

<article>
<h2>3.1 A compliant positioning stage</h2>

<p>Precision stages in microscopes, measuring machines and lithography equipment often move without any bearings. The motion comes from the elastic deformation of thin parts, called flexures, so there is no friction, no backlash and no wear <span class="cite">[Smith 2000]</span>. In a finite element model of such a mechanism three numbers matter. The stiffness sets the force the actuator must deliver, the stress in the flexures sets the allowed stroke, and the parasitic motion sets the accuracy. Flexures are thin and they bend, which is exactly where Q4 locks, so this is where the choice of element should matter most.</p>

<p>Two versions of a simple parallel stage were modelled, see Figure F1. In both, a platform is carried by two legs clamped at the base, and a lateral force F = 1 N on top of the platform moves it sideways. In the leaf spring stage the legs are leaves with length L = 40 mm and thickness b = 1 mm. In the notch hinge stage the legs are 11 mm wide bars with a circular notch at each end, with radius R = 5 mm and a neck of thickness t = 1 mm, so the bars stay almost rigid and all bending happens in the four necks. The material is aluminium with E = 70 GPa and ν = 0.33, in plane stress with a sheet thickness of 1 mm. The meshes were refined by the number of elements across the leaf or the neck, from 1 to 32, with an element aspect ratio of 4 in the leaves and elements graded towards each neck.</p>

<figure>{img('F1_stages')}<figcaption><b>Figure F1.</b> The two stages under a lateral force on the platform, with the undeformed shape in grey and the von Mises stress for F = 1 N. Right: the mesh around one notch hinge, where the elements are trapezoids.</figcaption></figure>

<h3>The leaf spring stage</h3>

<p>Beam theory treats each leaf as clamped at the base and guided at the platform, which gives a stage stiffness of k = 2·12EI/L³ = {L['kbeam']:.2f} N/mm. With one element across the leaf, Q4 is {r('Q4', 0):.1f} times too stiff, and with four elements it is still {100 * (r('Q4', 2) - 1):.0f} % too stiff, see Figure F2. Q6 and QM6, which are the same element here because all elements are rectangles, are within {100 * (r('QM6', 0) - 1):.0f} % with a single element. An actuator sized from a Q4 model with two elements across the leaf would be designed for {r('Q4', 1):.1f} times the force that is really needed.</p>

<p>The stress is wrong in a way that is easier to miss. For the same force, Q4 with two elements across the leaf gives a bending stress at y = L/4 of only {100 * L['stress']['Q4'][1] / L['s_beam']:.0f} % of the beam theory value, and with four elements it is still {100 * (1 - L['stress']['Q4'][2] / L['s_beam']):.0f} % too low. For a stage driven by a force this error is on the unsafe side. Flexures fail by fatigue, so the stage would be loaded harder than predicted and fail much earlier. Many stages are instead driven by a prescribed stroke, for example from a piezo actuator, and then the two Q4 errors nearly cancel. The stiffness is too high and the stress per newton too low by almost the same factor, so the stress per millimetre of stroke comes out within {100 * abs(L['stress']['Q4'][1] / L['stress']['QM6'][1] * L['k']['Q4'][1] / L['k']['QM6'][1] - 1):.0f} % with two elements across the leaf. Whether a coarse Q4 model is dangerous therefore depends on how the stage is driven, while QM6 gives the right stress in both cases with any number of elements.</p>

<p>Even the converged model is {100 * (1 - L['root'][0]['ratio']):.0f} % softer than beam theory, so something is missing in the beam model. A likely cause is the junction between leaf and platform. Beam theory assumes a perfect clamp there, while in the model the platform material around the root of the leaf deforms as well. If that is the cause, the missing compliance is a fixed amount at the root, independent of the leaf length, and the difference to beam theory should halve every time L is doubled. With L = 80 and 160 mm the difference was {100 * (1 - L['root'][1]['ratio']):.1f} % and {100 * (1 - L['root'][2]['ratio']):.1f} %, and in all three cases it corresponds to the leaf being {dL:.2f} mm longer than it is. The root therefore acts as if it adds about 0.7 leaf thicknesses to the length, which matters when a short flexure is designed from beam theory.</p>

<figure>{img('F2_leaf')}<figcaption><b>Figure F2.</b> Leaf spring stage. Left: stiffness relative to the converged value. Middle: bending stress in the leaf at y = L/4 for the same force, relative to beam theory. Right: difference between the converged model and beam theory for three leaf lengths, compared with a leaf that is {dL:.2f} mm longer.</figcaption></figure>

<h3>The notch hinge stage</h3>

<p>For a notch hinge the beam theory stiffness follows from integrating the bending compliance over the varying thickness of the neck, which is what the formula of Paros and Weisbord does <span class="cite">[Paros and Weisbord 1965]</span>. For four hinges with centres l = 28 mm apart it gives k = 4K/l² = {N['kbeam']:.1f} N/mm. The elements around each neck are trapezoids, see the right part of Figure F1. With one element across the neck Q4 is again far too stiff, by a factor of {rn('Q4', 0):.1f}, see Figure F3. Q6 and QM6 now differ slightly. On the two element mesh Q6 is {100 * (rn('Q6', 1) - 1):.0f} % too stiff and QM6 {100 * (rn('QM6', 1) - 1):.0f} %, so the failed patch test makes Q6 a little softer, which helps on a coarse mesh where every element is too stiff. With four elements all three are within 10 %. The locking is less severe than in the leaf because the bending is concentrated in a short neck, where the elements are short as well.</p>

<p>The converged stiffness is {N['kref']:.2f} N/mm, which is {100 * (1 - N['kref'] / N['kbeam']):.0f} % below beam theory. Beam theory assumes that plane sections stay plane, which is only reasonable when the neck is thin compared with the notch. The test was therefore repeated with t/R from 0.05 to 0.4. The difference to beam theory grows in direct proportion to t/R, as {N['slope_c']:.2f}·t/R, from {100 * (1 - N['thick'][3]['ratio']):.0f} % for the thinnest neck to {100 * (1 - N['thick'][0]['ratio']):.0f} % for the thickest, see Figure F3. Beam theory is therefore only a good model of a notch hinge when the neck is much thinner than the notch radius. For the present hinge with t/R = 0.2 a finite element model is needed to get the stiffness better than about 10 %.</p>

<p>The largest stress is at the thinnest point of the neck, where the moment M = (F/2)(l/2) gives a nominal stress of 6M/(Wt²) = {N['s_nom']:.0f} MPa. The converged model gives {N['stress']['QM6'][-1]:.1f} MPa, so the stress concentration factor of the smooth notch is only {N['stress']['QM6'][-1] / N['s_nom']:.2f}. The stress is high because the neck is thin, not because of the notch shape.</p>

<figure>{img('F3_notch')}<figcaption><b>Figure F3.</b> Notch hinge stage. Left: stage stiffness against the number of elements across the neck. Right: difference between the converged model and beam theory for necks of different thickness.</figcaption></figure>

<h3>What the two designs give</h3>

<table>
<tr><th></th><th>Leaf springs</th><th>Notch hinges</th></tr>
<tr><td>Stiffness, converged model</td><td>{L['kref']:.2f} N/mm</td><td>{N['kref']:.2f} N/mm</td></tr>
<tr><td>Stiffness, beam theory</td><td>{L['kbeam']:.2f} N/mm</td><td>{N['kbeam']:.2f} N/mm</td></tr>
<tr><td>Q4 with 2 elements across, relative to converged</td><td>{r('Q4', 1):.2f}</td><td>{rn('Q4', 1):.2f}</td></tr>
<tr><td>QM6 with 2 elements across, relative to converged</td><td>{r('QM6', 1):.2f}</td><td>{rn('QM6', 1):.2f}</td></tr>
<tr><td>Largest stress per mm of stroke</td><td>{s_leaf_mm:.0f} MPa</td><td>{s_neck_mm:.0f} MPa</td></tr>
<tr><td>Stroke for 100 MPa</td><td>{stroke_leaf:.2f} mm</td><td>{stroke_notch:.2f} mm</td></tr>
<tr><td>Tilt of the platform per mm of stroke</td><td>{tilt_leaf:.0f} µrad</td><td>{tilt_notch:.0f} µrad</td></tr>
<tr><td>Second order drop of the platform at that stroke</td><td>{drop_leaf:.0f} µm</td><td>{drop_notch:.1f} µm</td></tr>
</table>
<p class="tabcap"><b>Table F1.</b> The two stages for F = 1 N. The leaf stress is the beam theory value at the root, since the sharp corner where the leaf meets the platform gives a stress that depends on the mesh, as in Section 3.2.</p>

<p>The notch hinge stage is five times stiffer than the leaf spring stage of the same size, which suits a fast stage with a high resonance frequency. The price is the stress. Per millimetre of stroke the necks carry {s_neck_mm:.0f} MPa against {s_leaf_mm:.0f} MPa in the leaves, so with an allowed fatigue stress of 100 MPa the notch stage can move {stroke_notch:.2f} mm and the leaf stage {stroke_leaf:.1f} mm. Both platforms also tilt slightly, because the force acts above the legs and pulls one leg while it pushes the other. The model is linear, so it cannot show the parasitic motion that matters most in a real stage. As the legs rotate, the platform also moves down by a second order amount, about 0.6δ²/L for guided leaves and δ²/(2l) for rigid legs, which at full stroke is about {drop_leaf:.0f} µm for the leaf stage and {drop_notch:.1f} µm for the notch stage. That is far larger than the motion from the tilt, and it needs a geometrically nonlinear model.</p>

<p>Taken together, the stage shows in a real mechanism what the earlier sections showed on test problems. With the one or two elements that fit across a thin flexure, Q4 gets the stiffness wrong by a factor of two to seven, and for a force driven stage also the stress, on the unsafe side, while Q6 and QM6 are within a few percent. The converged models then make it possible to test where beam theory stops working, at the root of a leaf and in a thick notch hinge.</p>

<p class="refs"><b>References for this section.</b> S. T. Smith, <i>Foundations of Ultraprecision Mechanism Design</i>, Gordon and Breach, 2000. J. M. Paros and L. Weisbord, How to design flexure hinges, <i>Machine Design</i> 37, 151–156, 1965.</p>
</article>
'''

css = '''
:root{--ink:#1f2328;--muted:#5d646d;--line:#e3e0d8;--bg:#fbfaf7;--acc:#1f6fb5}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.62 "Source Serif 4",Georgia,serif}
header,article,.note{max-width:860px;margin:0 auto;padding:0 24px}
header{padding-top:46px}.kick{font:600 13px system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:var(--acc);margin:0}
h1{font-size:34px;margin:.2em 0 .6em}h2{font-size:25px;margin:1.4em 0 .5em}h3{font-size:19px;margin:1.5em 0 .4em}
.note{background:#eef4fb;border:1px solid #cfe0f2;border-radius:10px;padding:14px 18px;font:15px/1.5 system-ui,sans-serif;margin-bottom:10px}
figure{margin:22px -40px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px}
figure img{width:100%;display:block}figcaption{font-size:14.5px;color:var(--muted);margin-top:8px}
table{border-collapse:collapse;width:100%;font:15px/1.4 system-ui,sans-serif;margin-top:16px;background:#fff}
td,th{border-bottom:1px solid var(--line);padding:7px 10px;text-align:left}th{color:var(--muted);font-weight:600}
.tabcap{font-size:14.5px;color:var(--muted)}.cite{color:var(--muted)}.refs{font-size:14px;color:var(--muted);margin:30px 0 60px}
code{font-size:.9em;background:#f0ede6;padding:1px 4px;border-radius:4px}
@media(max-width:900px){figure{margin:22px 0}}
'''
html = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A compliant positioning stage (draft)</title><style>{css}</style></head><body>{body}</body></html>'
out = os.path.join(ROOT, 'Flexure-stage-section.html')
open(out, 'w').write(html)
print(out, len(html))
