"""Shared SVG helpers for the paper figures (copy of scripts/figures/figlib.py of the first submission; only the
flow JSON path differs: the revision export img_data/flow_T3_S14_5_rep.json, or $FLOW_JSON).
_legib copy of img_figlib.py: the colour of the phase class "other" is that of the other figures."""
import json, os, re
from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.environ.get('FLOW_JSON') or os.path.join(HERE, '..', '..', '..', 'manuscript_rev', 'figures', 'img_data', 'flow_T3_S14_5_rep.json')))

SANS = "Helvetica, Arial, sans-serif"
SERIF = "'Times New Roman', Times, serif"
INK, MUTED, LINE = '#1f2328', '#4f575f', '#3d4349'
BLUE = ('#3f6aa1', '#eef3f9', '#c9d8ec')
TEAL = ('#23897d', '#eaf5f2', '#cfe9e3')
ORNG = ('#c8741c', '#fdf4ea', '#f6dcbf')
PURP = ('#5e4f8c', '#f2f0f7', '#ddd7ec')
SUP, SUPT = '#e0620d', '#fdeadb'
GOLD = '#e5a100'
PH_NAMES = ['gypsum', 'halite', 'other']
PH_COL = ['#e64033', '#338ce6', '#f2cc26']        # marks: PH_COL of img_common.py (all image and result figures)
PH_TXT = ['#e64033', '#338ce6', '#8a6d00']        # coloured phase names: the yellow of 'other' darkened (as fig_analysis(b))
EL_COL = {'C': '#555555', 'Ca': '#d6336c', 'Cl': '#2f9e44', 'Mg': '#7048e8',
          'Na': '#1c7ed6', 'O': '#e8590c', 'S': '#c9a400'}

_F = {}
def font(size, bold=False, serif=False):
    key = (size, bold, serif)
    if key not in _F:
        if serif:
            _F[key] = ImageFont.truetype('/System/Library/Fonts/Times.ttc', size, index=2 if bold else 0)
        else:
            _F[key] = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', size, index=1 if bold else 0)
    return _F[key]

def tw(s, size, bold=False, serif=False):
    """Width of plain (markup-free) text."""
    import html
    return font(size, bold, serif).getlength(html.unescape(re.sub(r'<[^>]+>', '', s)))


class Fig:
    def __init__(self, W, H, width_attr=None, height_attr=None, min_text=25):
        self.W, self.H, self.min_text = W, H, min_text
        self.out = []
        wa = width_attr or W; ha = height_attr or H
        self.add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{wa}" height="{ha}" viewBox="0 0 {W} {H}">')
        self.boxes = []

    def add(self, s): self.out.append(s)

    def defs(self, aw=3.0):
        a = 4.2 * aw
        mk = lambda id_, col: (f'<marker id="{id_}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{a:.1f}" '
                               f'markerHeight="{a:.1f}" orient="auto" markerUnits="userSpaceOnUse">'
                               f'<path d="M0,1 L10,5 L0,9 z" fill="{col}"/></marker>')
        self.add('<defs>' + mk('arr', LINE) + mk('arrg', '#8c949c') + mk('arro', ORNG[0]) + '</defs>')
        self.rect(0, 0, self.W, self.H, fill='#ffffff', rx=0)

    def text(self, x, y, s, size, anchor='start', fill=INK, weight='normal', family=SANS,
             italic=False, raw=False, extra=''):
        assert size >= self.min_text - 0.01 or 'sub' in extra, (s, size)
        st = ' font-style="italic"' if italic else ''
        body = s if raw else s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
                 f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}"{st} {extra}>{body}</text>')

    def rect(self, x, y, w, h, fill='none', stroke='none', sw=3, rx=8, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def img(self, uri, x, y, w, h=None, frame=None, fw=3):
        h = h or w
        self.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                 f'preserveAspectRatio="none" href="{uri}"/>')
        if frame: self.rect(x, y, w, h, stroke=frame, sw=fw, rx=0)

    def path(self, d, stroke=LINE, sw=3, arrow=True, dash=None, marker='arr'):
        a = f' marker-end="url(#{marker})"' if arrow else ''
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{ds}{a} stroke-linejoin="round"/>')

    def line(self, x1, y1, x2, y2, stroke='#c9ced4', sw=3, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{ds}/>')

    def poly(self, pts, fill, stroke, sw=3):
        p = ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)
        self.add(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>')

    def dot(self, cx, cy, r, fill, stroke='none', sw=1, op=1):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}" fill-opacity="{op}"/>')

    def save(self, base, png_width=None):
        import subprocess
        self.add('</svg>')
        open(base + '.svg', 'w').write('\n'.join(self.out))
        subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', base + '.pdf', base + '.svg'], check=True)
        cmd = ['rsvg-convert', '-b', 'white', '-o', base + '.png', base + '.svg']
        if png_width: cmd[1:1] = ['-w', str(png_width)]
        subprocess.run(cmd, check=True)


def sub(s, size=25, shift=-7): return f'<tspan baseline-shift="{shift}" font-size="{size}">{s}</tspan>'
def sup(s, size=25, shift=12): return f'<tspan baseline-shift="{shift}" font-size="{size}">{s}</tspan>'
def it(s): return f'<tspan font-style="italic">{s}</tspan>'
def m(s, size): return f'<tspan font-family="{SERIF}" font-style="italic" font-size="{size}">{s}</tspan>'
