"""Write the two vector figures in the report from the archived JSON (ReportLab)."""
import json
from math import log10
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / 'plots'
INK = '#232c32'
GRID = '#d8dee1'
Q4, QM6 = '#555555', '#c36612'


def label(c, x, y, value, align='left', size=10, bold=False, color=INK):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    draw = {'left': c.drawString, 'center': c.drawCentredString, 'right': c.drawRightString}
    draw[align](x, y, str(value))


def line(c, x1, y1, x2, y2, color=GRID, width=0.6):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)


def condensation(rows):
    c = Canvas(str(PLOTS / 'condensation_cost.pdf'), pagesize=(480, 150))
    c.setTitle('Cost retained after Q6 static condensation')
    label(c, 10, 137, 'Condensed system as a percentage of the full system', size=11, bold=True)
    colors = ['#214e77', '#50879a', '#aa611a']
    groups = [106, 248, 390]
    bottom, scale = 21, 1.5
    for i in range(0, 51, 10):
        y = bottom + i * scale
        label(c, 37, y - 3, f'{i}%', 'right', 9)
        line(c, 42, y, 469, y)
    for x, row in zip(groups, rows):
        full, reduced = row['dofs']
        proportion = reduced / full
        values = [proportion, proportion**2, row['reduced_ms'] / row['full_ms']]
        for offset, color, value in zip([-37, 0, 37], colors, values):
            value *= 100
            c.setFillColor(HexColor(color))
            c.rect(x + offset - 12, bottom, 24, value * scale, fill=1, stroke=0)
            label(c, x + offset, bottom + value * scale + 3, f'{value:.1f}', 'center', 9)
        nx, ny = row['mesh']
        label(c, x, 5, f'{nx} × {ny}', 'center', 10)
    for x, name, color in zip([57, 197, 347], ['Global unknowns', 'Dense matrix bytes', 'Dense solve time'], colors):
        c.setFillColor(HexColor(color))
        c.rect(x, 116, 10, 7, stroke=0, fill=1)
        label(c, x + 15, 115, name)
    c.save()


def hook(rows, controls):
    c = Canvas(str(PLOTS / 'hook_aspect_control.pdf'), pagesize=(482, 192))
    c.setTitle('Inner-fibre stress shortfall at fixed mesh count and fixed aspect ratio')
    label(c, 9, 180, 'Underprediction of inner-fibre tension relative to elasticity', size=11, bold=True)
    low, high = 0.04, 100
    def ypos(value):
        return 34 + 110 * log10(value / low) / log10(high / low)

    datasets = [[r for r in rows if r['mesh'] == [8, 2]], controls]
    for i, (dataset, heading) in enumerate(zip(datasets, ['Eight angular elements', 'Fixed arc-length / radial depth'])):
        left = 48 + 231 * i
        def xpos(radius):
            return left + 155 * log10(radius) / log10(12)
        label(c, left, 159, heading, size=11, bold=True)
        for tick in [0.05, 0.1, 1, 10, 100]:
            y = ypos(tick)
            line(c, left, y, left + 155, y)
            if i == 0:
                label(c, left - 5, y - 3, f'{tick:g}%', 'right', 9)
        for a in [1, 2, 3, 6, 12]:
            x = xpos(a)
            line(c, x, 31, x, 34, INK)
            label(c, x, 19, a, 'center', 9)
        for form, color in [('Q4', Q4), ('QM6', QM6)]:
            selected = sorted((r for r in dataset if r['form'] == form), key=lambda r: r['a'])
            points = [(xpos(r['a']), ypos(100 * (1 - r['ratio']))) for r in selected]
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                line(c, x1, y1, x2, y2, color, 1.8)
            c.setFillColor(HexColor(color))
            for x, y in points:
                if form == 'Q4':
                    c.rect(x - 2.5, y - 2.5, 5, 5, stroke=0, fill=1)
                else:
                    c.circle(x, y, 2.8, stroke=0, fill=1)
            x, y = points[-1]
            label(c, x + 5, y - 3, form, size=9, bold=True, color=color)
    label(c, 245, 3, 'Inner radius / section depth', 'center', 10)
    c.save()


if __name__ == '__main__':
    data = json.loads((ROOT / 'results' / 'report_checks.json').read_text())
    condensation(data['condensation'])
    hook(data['hook'], data['aspect_control'])
