#!/usr/bin/env python3
"""Architecture figure v3: multi-panel method figure (overview + 3 detail panels).

(a) overview with numbered method blocks 1-7, (b) differentiable region competition,
(c) prototype phase classifier with radial prior, (d) gated-attention concept aggregation.
All thumbnails / numbers come from the real test droplet T3_S14_5_rep.
Usage:  python3 make_arch_readme.py   -> architecture_readme.svg / .pdf / .png (2x)
"""
import json, math, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', '..', 'results', 'analysis', 'flow', 'T3_S14_5_rep.json')
D = json.load(open(DATA))

W, H = 2000, 1622
SANS = "Helvetica, Arial, sans-serif"
SERIF = "'Times New Roman', Times, serif"
INK, MUTED, LINE = '#1f2328', '#5b636b', '#3d4349'
BLUE = ('#3f6aa1', '#eef3f9', '#c9d8ec')
TEAL = ('#23897d', '#eaf5f2', '#cfe9e3')
ORNG = ('#c8741c', '#fdf4ea', '#f6dcbf')
PURP = ('#5e4f8c', '#f2f0f7', '#ddd7ec')
SUP, SUPT = '#e0620d', '#fdeadb'
GOLD = '#e5a100'
PH_NAMES = ['gypsum', 'halite', 'other']
PH_COL = ['#e64033', '#338ce6', '#e0b51c']
EL_COL = {'C': '#555555', 'Ca': '#d6336c', 'Cl': '#2f9e44', 'Mg': '#7048e8',
          'Na': '#1c7ed6', 'O': '#e8590c', 'S': '#c9a400'}
PANEL_STROKE = '#d3d8de'

out = []
def add(s): out.append(s)
def esc(s): return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def text(x, y, s, size=15, anchor='start', fill=INK, weight='normal', family=SANS,
         italic=False, raw=False, halo=None, extra=''):
    st = ' font-style="italic"' if italic else ''
    h = (f' stroke="{halo}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"'
         if halo else '')
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
        f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}"{st}{h} {extra}>'
        f'{s if raw else esc(s)}</text>')

def subend(s, size=14, dy=5):
    return f'<tspan baseline-shift="{-dy}" font-size="{size}">{s}</tspan>'
def sup(s, size=14, dy=-8):
    return f'<tspan baseline-shift="{-dy}" font-size="{size}">{s}</tspan>'
def m(s, size=19):
    return f'<tspan font-family="{SERIF}" font-style="italic" font-size="{size}">{s}</tspan>'
def it(s): return f'<tspan font-style="italic">{s}</tspan>'
def k_(s='k'): return subend(it(s))

def rect(x, y, w, h, fill='none', stroke='none', sw=1, rx=6, dash=None, extra=''):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} {extra}/>')

def img(uri, x, y, w, h=None, frame=None, fw=1.2):
    h = h or w
    add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'preserveAspectRatio="none" href="{uri}"/>')
    if frame: rect(x, y, w, h, stroke=frame, sw=fw, rx=0)

def path(d, stroke=LINE, sw=1.6, arrow=True, dash=None, marker='arr'):
    a = f' marker-end="url(#{marker})"' if arrow else ''
    ds = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{ds}{a} stroke-linejoin="round"/>')

def line(x1, y1, x2, y2, stroke='#c9ced4', sw=1, dash=None):
    ds = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{ds}/>')

def poly(pts, fill, stroke, sw=0.9):
    p = ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)
    add(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>')

def dot(cx, cy, r, fill, stroke='none', sw=1, op=1):
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}" fill-opacity="{op}"/>')

def badge(cx, cy, n, col, r=13):
    dot(cx, cy, r, col)
    text(cx, cy + 5.5, str(n), size=16, anchor='middle', fill='#ffffff', weight='bold')

def tag(x, y, name, anchor='start'):
    w = 30 + 8.6 * len(name)
    x0 = x if anchor == 'start' else x - w
    rect(x0, y - 13, w, 26, fill=SUPT, stroke=SUP, sw=1.2, rx=13)
    add(f'<text x="{x0 + 11:.1f}" y="{y + 5:.1f}" font-family="{SERIF}" font-style="italic" '
        f'font-size="19" fill="#a8430a">ℒ<tspan baseline-shift="-4" font-size="14" '
        f'font-family="{SANS}" font-style="normal">{name}</tspan></text>')
    return (x0, y - 13, w, 26)

def capsule(x, y, s, stroke=INK, fill='#ffffff', raw=False, size=15):
    w = 24 + 7.3 * len(s if not raw else s.split('|')[0])
    rect(x, y - 14, w, 28, fill=fill, stroke=stroke, sw=1.1, rx=14)
    text(x + w / 2, y + 5, s if not raw else s.split('|')[1], size=size, anchor='middle', raw=raw)
    return x + w

def block(x, y, w, h, col, n, name_lines, desc_lines):
    """Method block: white card, numbered badge, bold name, short description. Returns y below text."""
    rect(x, y, w, h, fill='#ffffff', stroke=col[0], sw=1.2)
    badge(x + 22, y + 24, n, col[0])
    yy = y + 30
    for ln in name_lines:
        text(x + 44, yy, ln, size=17, weight='bold', fill=INK); yy += 21
    yy += 1
    for ln in desc_lines:
        text(x + 44, yy, ln, size=14, fill=MUTED, raw=True); yy += 18
    return yy

def band(x, y, w, h, col, title, right=False):
    rect(x, y, w, h, fill=col[1])
    if right:
        text(x + w - 12, y + 20, title, size=15, fill=col[0], weight='bold', anchor='end')
    else:
        text(x + 12, y + 20, title, size=15, fill=col[0], weight='bold')

def panel(x, y, w, h, letter, n, col, title):
    rect(x, y, w, h, fill='#ffffff', stroke=PANEL_STROKE, sw=1.2)
    text(x + 16, y + 32, f'({letter})', size=19, weight='bold')
    badge(x + 62, y + 26, n, col[0])
    text(x + 84, y + 32, title, size=18, weight='bold', fill=col[0])

# ------------------------------------------------------------------ header
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add('<defs>'
    f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto" markerUnits="userSpaceOnUse"><path d="M0,1 L10,5 L0,9 z" fill="{LINE}"/></marker>'
    f'<marker id="arrg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
    f'orient="auto" markerUnits="userSpaceOnUse"><path d="M0,1 L10,5 L0,9 z" fill="#8c949c"/></marker>'
    f'<marker id="arro" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto" markerUnits="userSpaceOnUse"><path d="M0,1 L10,5 L0,9 z" fill="{ORNG[0]}"/></marker>'
    '</defs>')
rect(0, 0, W, H, fill='#ffffff', rx=0)

maps = D['maps']
seeds_img, regions_img, phase_img = D['seeds']['img'], D['regions']['img'], D['phase']['img']

def seeds_crop(x, y, s):
    img(seeds_img, x, y, s, frame=GOLD, fw=1.6)
    for (r_, c_) in D['seeds_xy']:
        dot(x + c_ / 112 * s, y + r_ / 112 * s, max(2.0, s / 42), '#ffd60a', stroke='#1f2328', sw=0.6)

# ================================================================== (a) OVERVIEW
from figlib import tw as _tw
def fits(s, size, x0, x1, bold=False):
    w = _tw(s, size, bold=bold)
    assert x0 + w <= x1, (s, x0 + w, x1)
def specs(x, y, rows, x1, size=14, lh=20, fill=INK):
    """rows: list of (markup, colour or None). Checks width against x1."""
    for i, r_ in enumerate(rows):
        s_, c_ = (r_, None) if isinstance(r_, str) else r_
        fits(s_, size, x, x1)
        text(x, y + i * lh, s_, size=size, raw=True, fill=c_ or fill)
    return y + len(rows) * lh
def hdr(x, y, s, col):
    text(x, y, s, size=14, weight='bold', fill=col)

text(20, 30, '(a)', size=19, weight='bold')
text(54, 30, 'Overview', size=18, weight='bold')
A_TOP, A_BOT = 44, 900
# --- input
SX, SY, SS = 22, 262, 120
text(SX + SS / 2, SY - 30, 'SEM image', size=16, anchor='middle', weight='bold')
text(SX + SS / 2, SY - 10, m('x'), size=15, anchor='middle', raw=True)
img(D['sem']['img'], SX, SY, SS, frame='#9aa1a8', fw=0.8)
zx0, zy0, zs = D['zoom_box']; sc = SS / 448
rect(SX + zx0 * sc, SY + zy0 * sc, zs * sc, zs * sc, stroke=GOLD, sw=1.8, rx=0)
text(SX + SS / 2, SY + SS + 22, '3 × 448 × 448', size=14, anchor='middle', fill=MUTED)
CZ0 = SY + SS + 70
add(f'<path d="M{SX + zx0 * sc:.1f},{SY + (zy0 + zs) * sc:.1f} L{SX:.1f},{CZ0:.1f} '
    f'M{SX + (zx0 + zs) * sc:.1f},{SY + (zy0 + zs) * sc:.1f} L{SX + SS:.1f},{CZ0:.1f}" stroke="{GOLD}" stroke-width="1" fill="none"/>')
img(seeds_img, SX, CZ0, SS, frame=GOLD, fw=1.8)
text(SX + SS / 2, CZ0 + SS + 20, 'zoom used in ④–⑥', size=14, anchor='middle', fill=MUTED)

# --- (1) backbone
band(156, A_TOP, 380, A_BOT - A_TOP, BLUE, 'Backbone')
B1 = (170, 70, 352, 816)
block(*B1, BLUE, 1, ['EDS-pretrained U-Net'],
      ['SEM → per-pixel features ' + m('F', 17), 'smp U-Net, ResNet-34 encoder · 24.4 M'])
YC = 272
def hres(r): return 31 * math.log2(r / 7.0)
def tch(c):  return 2.2 + 1.7 * math.log2(c / 8.0)
slabs = [('enc0', 64, 224), ('enc1', 64, 112), ('enc2', 128, 56), ('enc3', 256, 28),
         ('enc4', 512, 14), ('d0', 256, 28), ('d1', 128, 56), ('d2', 64, 112),
         ('d3', 32, 224), ('dec', 16, 448)]
geo = {}; x = 188
for k, c, r in slabs:
    h = hres(r); t = tch(c); ox, oy = 0.15 * h, -0.13 * h
    geo[k] = dict(x=x, t=t, h=h, ox=ox, oy=oy, y0=YC - h / 2)
    x += t + ox + 7
assert x - 7 < B1[0] + B1[2] - 12, x
for k, _, _ in slabs:
    g = geo[k]; x0, y0, t, h, ox, oy = g['x'], g['y0'], g['t'], g['h'], g['ox'], g['oy']
    poly([(x0, y0), (x0 + ox, y0 + oy), (x0 + t + ox, y0 + oy), (x0 + t, y0)], '#e6edf6', BLUE[0])
    poly([(x0, y0), (x0 + t, y0), (x0 + t, y0 + h), (x0, y0 + h)], BLUE[2], BLUE[0])
    xs = x0 + t
    add(f'<image x="0" y="0" width="1" height="1" preserveAspectRatio="none" '
        f'transform="matrix({ox:.3f},{oy:.3f},0,{h:.3f},{xs:.2f},{y0:.2f})" href="{D[k]["img"]}"/>')
    poly([(xs, y0), (xs + ox, y0 + oy), (xs + ox, y0 + oy + h), (xs, y0 + h)], 'none', BLUE[0])
def topc(k):
    g = geo[k]; return g['x'] + (g['t'] + g['ox']) / 2, g['y0'] + g['oy']
for e, d_ in [('enc0', 'd3'), ('enc1', 'd2'), ('enc2', 'd1'), ('enc3', 'd0')]:
    (ex, ey), (dx, dy) = topc(e), topc(d_)
    ys = min(ey, dy) - 10
    path(f'M{ex:.1f},{ey - 2:.1f} V{ys:.1f} H{dx:.1f} V{dy - 3:.1f}', stroke='#8c949c', sw=1.1, marker='arrg')
LY = YC + hres(448) / 2 + 20
for i, (k, c, r) in enumerate(slabs):
    g = geo[k]; cx = g['x'] + (g['t'] + g['ox']) / 2
    ty = LY + (0 if i % 2 == 0 else 38)
    if i % 2: line(cx, YC + g['h'] / 2 + 3, cx, ty - 14, stroke='#c3ccd8', sw=0.8)
    text(cx, ty, str(c), size=14, anchor='middle')
    text(cx, ty + 16, f'{r}²', size=14, anchor='middle', fill=MUTED)
gF = geo['dec']
text(gF['x'] + (gF['t'] + gF['ox']) / 2, gF['y0'] + gF['oy'] - 10, m('F'), size=15, anchor='middle', raw=True)
# stage table
TX = B1[0] + 16; TXR = B1[0] + B1[2] - 14
ty0 = LY + 84
line(TX, ty0 - 22, TXR, ty0 - 22, stroke='#dfe5ec')
hdr(TX, ty0, 'Encoder (ResNet-34)', BLUE[0])
text(TXR, ty0, 'C × H²', size=14, anchor='end', fill=BLUE[0], weight='bold')
enc_rows = [('stem', 'Conv7×7 s2 (3→64), BN, ReLU', '64 × 224²'),
            ('layer1', 'MaxPool + 3 BasicBlocks', '64 × 112²'),
            ('layer2', '4 BasicBlocks, s2', '128 × 56²'),
            ('layer3', '6 BasicBlocks, s2', '256 × 28²'),
            ('layer4', '3 BasicBlocks, s2', '512 × 14²')]
for i, (a_, b_, c_) in enumerate(enc_rows):
    yy = ty0 + 22 + i * 20
    text(TX, yy, a_, size=14, fill=MUTED)
    fits(b_, 14, TX + 58, TXR - 70)
    text(TX + 58, yy, b_, size=14)
    text(TXR, yy, c_, size=14, anchor='end')
dy0 = ty0 + 22 + 5 * 20 + 14
hdr(TX, dy0, 'Decoder: 5 blocks', BLUE[0])
specs(TX, dy0 + 21, ['each: ↑2 nearest, ⊕ skip, 2×(Conv3×3-BN-ReLU)',
                     'block 1 in: 512 + 256 = 768 ch → 256 × 28²',
                     '→ 128 × 56² → 64 × 112² → 32 × 224²',
                     '→ ' + m('F', 16) + ' = 16 × 448²'], TXR)
# pretraining pictogram
PY0 = dy0 + 21 + 4 * 20 + 6
line(TX, PY0 - 8, TXR, PY0 - 8, stroke='#dfe5ec')
hdr(TX, PY0 + 12, 'Encoder init: SEM → EDS map model', BLUE[0])
text(TX, PY0 + 30, '(trained on the same fold)', size=14, fill=MUTED)
img(D['sem']['img'], TX + 20, PY0 + 42, 74, frame='#9aa1a8', fw=0.8)
path(f'M{TX + 102},{PY0 + 79} H{TX + 140}')
for i, j in enumerate([1, 2, 6]):
    img(maps[j]['eds'], TX + 150 + i * 16, PY0 + 42 + i * 6, 62, frame='#c9b8a6', fw=0.8)
text(TX + 262, PY0 + 84, 'EDS', size=14, fill=MUTED)
assert PY0 + 42 + 74 < B1[1] + B1[3] - 4, PY0
path(f'M{SX + SS + 4},{YC} H{geo["enc0"]["x"] - 3:.1f}')

# --- concept band (2)(3)
CB = (550, A_TOP, 960, 380)
band(*CB, TEAL, 'Concept prediction', right=True)
B2 = (564, 80, 268, 332)
yb2 = block(*B2, TEAL, 2, ['Coffee-ring radial frame'], ['droplet mask → radial coord. ' + m('r', 17)])
img(D['drop']['img'], B2[0] + 16, yb2 + 2, 104, frame=TEAL[0])
zx = B2[0] + 132
text(zx, yb2 + 20, m('d&#x302;') + ', ' + m('r'), size=15, raw=True)
text(zx, yb2 + 44, 'radial zones', size=14, fill=MUTED)
for i, (lab, col) in enumerate([('r < 0.5', '#bfe3dc'), ('0.5 – 0.85', '#6cbfb1'), ('≥ 0.85', TEAL[0])]):
    rect(zx, yb2 + 54 + i * 20, 12, 12, fill=col, rx=2)
    text(zx + 18, yb2 + 65 + i * 20, lab, size=14)
fy2 = yb2 + 130
specs(B2[0] + 16, fy2, [it('d&#x302;') + ' = σ(droplet logit)',
                        it('c') + ' = Σ' + it('p d&#x302;') + ' / Σ' + it('d&#x302;') + '  (soft centroid)',
                        it('ρ') + ' = √(Σ' + it('d&#x302;') + ' / π)  (eq. radius)',
                        it('r') + '(' + it('p') + ') = ‖' + it('p') + ' − ' + it('c') + '‖ / ' + it('ρ')],
      B2[0] + B2[2] - 8, size=15, lh=21)
text(B2[0] + 16, B2[1] + B2[3] - 17, 'BCE + Dice', size=14, fill='#a8430a')
tag(B2[0] + B2[2] - 10, B2[1] + B2[3] - 22, 'drop', anchor='end')

B3 = (846, 80, 650, 332)
yb3 = block(*B3, TEAL, 3, ['Physics-aware element maps'],
            ['7 maps ' + m('M&#x302;', 17) + ', Poisson NLL + correlation loss'])
TS, TG = 64, 6
TX0 = B3[0] + 16
for row, key in enumerate(['img', 'eds']):
    for i, mp in enumerate(maps):
        x0 = TX0 + i * (TS + TG); y0 = yb3 + 2 + row * (TS + 6)
        img(mp[key], x0, y0, TS, frame='#b9c3c9' if row == 0 else '#d9c2ad', fw=0.8)
        text(x0 + 3, y0 + 15, mp['el'], size=14, fill=EL_COL[mp['el']], weight='bold')
lx3 = TX0 + 7 * (TS + TG) + 4
text(lx3, yb3 + 2 + TS / 2 + 5, 'pred. ' + m('M&#x302;', 17), size=14, raw=True)
text(lx3, yb3 + 8 + TS + TS / 2 + 5, 'EDS (target)', size=14, fill='#a8430a')
fy3 = yb3 + 2 + 2 * TS + 6 + 24
specs(TX0, fy3, ['head: Conv3×3 16→7 + sigmoid → ' + m('M&#x302;', 16) + ' ∈ [0,1]' + sup('7×448²'),
                 'composition ' + m('c', 16) + ' = log((' + m('M&#x302;', 16) + ' + ε) / (droplet-mean ' + m('M&#x302;', 16) + ' + ε))',
                 'map loss = Poisson NLL (' + m('M&#x302;', 16) + ' − ' + m('E', 16) + ' log ' + m('M&#x302;', 16) + ')'],
      B3[0] + B3[2] - 8, lh=21)
text(TX0 + 76, fy3 + 3 * 21, '+ 2·(1 − Pearson(' + m('G', 16) + subend('σ2') + '∗' + m('M&#x302;', 16) + ', '
     + m('G', 16) + subend('σ2') + '∗' + m('E', 16) + '))', size=14, raw=True)
tag(B3[0] + B3[2] - 10, B3[1] + B3[3] - 22, 'map', anchor='end')

# --- crystal band (4)(5)(6)
RB = (550, CB[1] + CB[3] + 12, 960, A_BOT - (CB[1] + CB[3] + 12))
band(*RB, ORNG, 'Crystal reasoning', right=True)
RY = RB[1] + 36
RH = A_BOT - 14 - RY
CS_ = 110
B4 = (564, RY, 268, RH)
yb4 = block(*B4, ORNG, 4, ['Seed detection'], ['crystal seeds by peak picking'])
seeds_crop(B4[0] + 16, yb4 + 4, CS_)
text(B4[0] + 138, yb4 + 50, m('ŝ') + ' → ' + m('K'), size=15, raw=True)
text(B4[0] + 138, yb4 + 70, 'seeds', size=14, fill=MUTED)
sx4 = B4[0] + 16; sy4 = yb4 + CS_ + 28
hdr(sx4, sy4, 'Aux head on ' + m('F', 16), ORNG[0]) if False else text(sx4, sy4, 'Aux head on ' + m('F', 16), size=14, weight='bold', fill=ORNG[0], raw=True)
specs(sx4, sy4 + 20, ['Conv3×3 16→32, BN, ReLU', 'Conv1×1 32→11 ch: droplet,', 'film, seed logits + 8-d ' + m('e', 16)],
      B4[0] + B4[2] - 8)
text(sx4, sy4 + 92, 'Peak picking', size=14, weight='bold', fill=ORNG[0])
specs(sx4, sy4 + 112, ['5×5 local max of ' + m('ŝ', 16) + '·[' + m('d&#x302;', 16) + ' > 0.5]',
                       m('ŝ', 16) + ' > 0.5, 3×3 core, ≤ 800 seeds', 'epochs 1–5: SEM crystal instances'],
      B4[0] + B4[2] - 8)
text(sx4, B4[1] + B4[3] - 17, 'BCE, pos_weight 3', size=14, fill='#a8430a')
tag(B4[0] + B4[2] - 10, B4[1] + B4[3] - 22, 'seed', anchor='end')

B5 = (846, RY, 312, RH)
yb5 = block(*B5, ORNG, 5, ['Differentiable region', 'competition'],
            ['seeds grow into crystal regions;', 'soft, end-to-end trainable'])
img(regions_img, B5[0] + 16, yb5 + 4, CS_, frame=GOLD, fw=1.6)
text(B5[0] + 138, yb5 + 50, m('A') + k_(), size=15, raw=True, family=SERIF)
text(B5[0] + 138, yb5 + 70, 'soft regions', size=14, fill=MUTED)
sx5 = B5[0] + 16; sy5 = yb5 + CS_ + 28
text(sx5, sy5, 'Competition', size=14, weight='bold', fill=ORNG[0])
specs(sx5, sy5 + 20, ['window ' + m('R', 16) + ' = 10 px → 317 offsets / seed',
                      'softmax over seeds ∪ film',
                      'seed cores clamped to win',
                      '2 rounds; round 2 adds',
                      '−' + m('g', 16) + ' Σ' + subend(it('j')) + ' ' + m('π', 16) + subend(it('kj')) + ' ‖' + m('c', 16)
                      + ' − ' + m('P', 16) + subend(it('j')) + '‖' + sup('2') + '/' + m('τ', 16)], B5[0] + B5[2] - 8)
text(sx5, B5[1] + B5[3] - 17, 'grow · purity · comp. · coverage', size=14, fill='#a8430a')
tag(B5[0] + B5[2] - 10, B5[1] + B5[3] - 46, 'grow', anchor='end')

B6 = (1172, RY, 324, RH)
yb6 = block(*B6, ORNG, 6, ['Prototype phase classifier', 'with radial prior'],
            ['each crystal → gypsum / halite / other'])
PCS = 88
img(phase_img, B6[0] + 16, yb6 + 4, PCS, frame=GOLD, fw=1.6)
text(B6[0] + 16, yb6 + PCS + 24, m('π') + k_() + ' per region', size=14, raw=True)
# prototype heatmap 3 x 7
Pm = D['prototypes']['P']; Pel = D['prototypes']['el']
hx0 = B6[0] + 166; hy0 = yb6 + 22
text(B6[0] + 112, hy0 - 6, 'prototypes ' + m('P', 16) + subend(it('j')), size=14, weight='bold',
     fill=ORNG[0], raw=True)
def divcol2(v, lim=1.5):
    t_ = max(-1, min(1, v / lim))
    a_, b_ = ((255, 255, 255), (214, 64, 50)) if t_ >= 0 else ((255, 255, 255), (51, 120, 200))
    t_ = abs(t_)
    return '#%02x%02x%02x' % tuple(int(a_[q] + (b_[q] - a_[q]) * t_) for q in range(3))
CW, CHh = 22, 19
for e_i, el in enumerate(Pel):
    text(hx0 + e_i * CW + CW / 2 - 1, hy0 + 14, el, size=14 if len(el) == 1 else 14, anchor='middle', weight='bold', fill=EL_COL[el], extra='letter-spacing="-0.5"')
for j in range(3):
    text(hx0 - 6, hy0 + 20 + j * CHh + 14, PH_NAMES[j], size=14, anchor='end', fill=PH_COL[j], weight='bold')
    for e_i in range(7):
        rect(hx0 + e_i * CW, hy0 + 20 + j * CHh, CW - 2, CHh - 2, fill=divcol2(Pm[j][e_i]), rx=0)
text(hx0, hy0 + 20 + 3 * CHh + 16, 'log enrichment', size=14, fill=MUTED)
sy6 = yb6 + PCS + 52
specs(B6[0] + 16, sy6, [m('π', 16) + subend(it('k')) + ' = softmax(−mean‖' + m('μ', 16) + subend(it('k')) + ' − '
                        + m('P', 16) + subend(it('j')) + '‖' + sup('2') + '/' + m('τ', 16) + subend(it('p')),
                        '   + radialMLP(' + m('r', 16) + subend(it('k')) + ') + residualMLP[·])',
                        'radial MLP 1→16→3; residual MLP',
                        '33→32→3 (zero-init); ' + m('P', 16) + subend(it('j')) + ' init: EDS centroids'],
      B6[0] + B6[2] - 8)
text(B6[0] + 16, B6[1] + B6[3] - 17, 'weighted CE (1, 1, 10)', size=14, fill='#a8430a')
tag(B6[0] + B6[2] - 10, B6[1] + B6[3] - 22, 'phase', anchor='end')

# --- arrows inside overview
TRUNK = 543
fx = gF['x'] + gF['t'] + gF['ox']; fy = YC + gF['oy'] / 2
path(f'M{fx + 2:.1f},{fy:.1f} H{TRUNK}', arrow=False)
YTOP = 68
path(f'M{TRUNK},{yb4 + 4 + CS_ / 2} V{YTOP} H{B3[0] + 120} V{B3[1] - 3}')
path(f'M{B2[0] + 120},{YTOP} V{B2[1] - 3}')
ya = yb4 + 4 + CS_ / 2
path(f'M{TRUNK},{ya} H{B4[0] - 3}')
dot(TRUNK, fy, 3, LINE)
path(f'M{B4[0] + B4[2]},{ya} H{B5[0] - 3}')
path(f'M{B5[0] + B5[2]},{ya} H{B6[0] - 3}')
cx_ = B5[0] + 270
path(f'M{cx_},{B3[1] + B3[3]} V{B5[1] - 3}')
text(cx_ + 7, CB[1] + CB[3] + 8, m('c', 17), size=15, raw=True)

# --- (7) concentration band
KB = (1524, A_TOP, 461, A_BOT - A_TOP)
band(*KB, PURP, 'Concentration', right=True)
B7 = (1538, 80, 433, 488)
yb7 = block(*B7, PURP, 7, ['Gated-attention concept', 'aggregation'],
            ['crystal tokens + concept maps + ring stats', '+ global feature + SEM branch → ' + m('ŷ', 17)])
toks = sorted(D['tokens_all'], key=lambda t: -t['att'])[:12]
amax = max(t['att'] for t in toks)
tx0, tyb = B7[0] + 16, yb7 + 52
for i, t in enumerate(toks):
    ph = max(range(3), key=lambda j: t['pi'][j])
    bh = t['att'] / amax * 40
    rect(tx0 + i * 15, tyb - bh, 9, bh, fill='#b3abd0', rx=0)
    rect(tx0 + i * 15, tyb + 3, 11, 11, fill=PH_COL[ph], rx=2)
text(tx0 + 12 * 15 + 10, tyb - 22, m('t', 16) + k_() + ' ∈ ℝ' + sup('35') + ': ' + m('μ', 16) + ' 7, ' + m('π', 16)
     + ' 3, log area, ' + m('r', 16) + ',', size=14, raw=True)
text(tx0 + 12 * 15 + 10, tyb - 3, 'map means 7, decoder feat. 16', size=14)
text(tx0 + 12 * 15 + 10, tyb + 16, 'token MLP 35→64→64 (GELU)', size=14, fill=MUTED)
specs(tx0, tyb + 40, ['gated attn: ' + m('V', 16) + ', ' + m('U', 16) + ' 64→64, ' + m('w', 16) + ' 64→1  ⇒  '
                      + m('z', 16) + ' ∈ ℝ' + sup('64')], B7[0] + B7[2] - 8)
# stream list
sy7 = tyb + 72
text(tx0, sy7, 'Streams (⊕)', size=14, weight='bold', fill=PURP[0])
text(B7[0] + B7[2] - 14, sy7, 'dim', size=14, weight='bold', fill=PURP[0], anchor='end')
streams7 = [('concept CNN on 12 ch @224²: 12→32→64, pool 8/4', 1024, '#5e4f8c'),
            ('gated-attention pooled tokens ' + m('z', 16), 64, '#a397c9'),
            ('ring stats: 7 maps × 4 zones + log area = 29 → 64', 64, '#7d70a8'),
            ('phase area fractions ×3 + log seed count', 4, '#b9b0d8'),
            ('global: GAP(512 × 14²) → Linear 512→128', 128, '#6f63a0'),
            ('SEM branch: ResNet-50 (224²), 2048 → 256', 256, '#8f86b8')]
for i, (lab, dim, col) in enumerate(streams7):
    yy = sy7 + 22 + i * 21
    rect(tx0, yy - 11, 10, 13, fill=col, rx=2)
    fits(lab, 14, tx0 + 16, B7[0] + B7[2] - 52)
    text(tx0 + 16, yy, lab, size=14, raw=True)
    text(B7[0] + B7[2] - 14, yy, str(dim), size=14, anchor='end', fill=MUTED)
hy7 = sy7 + 22 + 6 * 21 + 8
line(tx0, hy7 - 14, B7[0] + B7[2] - 14, hy7 - 14, stroke='#ddd7ec')
text(tx0, hy7 + 4, 'Head', size=14, weight='bold', fill=PURP[0])
specs(tx0, hy7 + 24, ['⊕ 1540 → Linear 256 · LayerNorm · GELU · Dropout 0.2',
                      '→ Linear 256→7 → ' + m('ŷ', 16) + ' (standardised) → mM'], B7[0] + B7[2] - 8)
text(tx0, B7[1] + B7[3] - 17, 'Huber vs known concentrations', size=14, fill='#a8430a')
tag(B7[0] + B7[2] - 10, B7[1] + B7[3] - 22, 'conc', anchor='end')
# inputs to (7)
path(f'M{B3[0] + B3[2]},{B3[1] + 60} H{B7[0] - 3}')
EX = 1514
path(f'M{B6[0] + B6[2]},{ya} H{EX} V{B7[1] + B7[3] - 60} H{B7[0] - 3}')

# --- output chart + element table
salts = ['NaHCO' + subend('3'), 'CaCl' + subend('2'), 'MgSO' + subend('4')]
cc = D['conc']; sp, stt = cc['salt_pred'], cc['salt_true']
OY = B7[1] + B7[3] + 44
path(f'M{B7[0] + 120},{B7[1] + B7[3]} V{OY - 26}')
text(1552, OY, 'Output: 3 salts', size=15, weight='bold', fill=PURP[0])
BX0, BY0, BX1, BY1 = 1582, OY + 30, 1768, OY + 182
for v in (0, 1, 2):
    yy = BY1 - v / 2 * (BY1 - BY0)
    line(BX0, yy, BX1, yy, stroke='#d5d0e4', sw=1)
    text(BX0 - 8, yy + 5, str(v), size=14, anchor='end', fill=MUTED)
gw = (BX1 - BX0) / 3
for i in range(3):
    cx = BX0 + gw * (i + .5); hp = sp[i] / 2 * (BY1 - BY0); ht = stt[i] / 2 * (BY1 - BY0)
    rect(cx - 24, BY1 - hp, 22, hp, fill=PURP[0], rx=1)
    rect(cx + 2, BY1 - ht, 22, ht, fill='#fff', stroke='#7b8188', sw=1.3, rx=1)
    text(cx, BY1 + 22, salts[i], size=15, anchor='middle', raw=True)
lgx, lgy = BX0 + 6, BY0 + 18
rect(lgx, lgy - 11, 12, 12, fill=PURP[0], rx=1); text(lgx + 17, lgy, 'pred.', size=14)
rect(lgx, lgy + 9, 12, 12, fill='#fff', stroke='#7b8188', sw=1.3, rx=1)
text(lgx + 17, lgy + 20, 'true', size=14)
text(BX1, BY1 + 44, 'mM, this test droplet', size=14, anchor='end', fill=MUTED, italic=True)
TX0_, TY0_ = 1800, OY + 4
rect(TX0_ - 10, TY0_ - 18, 184, 182, fill='#ffffff', stroke='#d5d0e4', sw=1)
text(TX0_, TY0_, 'el.', size=14, weight='bold', fill=PURP[0])
text(TX0_ + 96, TY0_, 'pred.', size=14, weight='bold', fill=PURP[0], anchor='end')
text(TX0_ + 160, TY0_, 'true', size=14, weight='bold', fill=PURP[0], anchor='end')
line(TX0_ - 4, TY0_ + 7, TX0_ + 166, TY0_ + 7, stroke='#d5d0e4')
for i, (el, pv, tv) in enumerate(zip(cc['el'], cc['pred'], cc['true'])):
    yy = TY0_ + 27 + i * 21
    text(TX0_, yy, el, size=14, weight='bold', fill=EL_COL[el])
    text(TX0_ + 96, yy, f'{pv:.2f}', size=14, anchor='end')
    text(TX0_ + 160, yy, f'{tv:.2f}', size=14, anchor='end', fill=MUTED)
assert BY1 + 44 < A_BOT - 6

# --- training & inference band
TB0, TB1 = A_BOT + 12, A_BOT + 152
rect(20, TB0, 1965, TB1 - TB0, fill='#fff8f1')
text(36, TB0 + 28, 'Training & inference', size=16, weight='bold', fill='#a8430a')
xx = 230
for s in ['multi-task supervision: 5 EDS losses + conc.', 'end-to-end + EMA 0.99', '7-run ensemble',
          'test time: SEM only']:
    xx = capsule(xx, TB0 + 22, s, stroke=SUP) + 12
text(xx + 14, TB0 + 28, m('ℒ', 18) + ' = Σ' + subend(it('i')) + ' ' + m('λ', 18) + subend(it('i')) + ' ' + m('ℒ', 18)
     + subend(it('i')), size=15, raw=True)
cols = [('Optimisation', ['AdamW, weight decay 1e-4, cosine, 60 epochs',
                          'lr 3e-4 heads · 3e-5 backbone (frozen ep. 1–5)',
                          'batch 8 · bf16 AMP · EMA 0.99']),
        ('Loss weights ' + m('λ', 16), ['drop 0.5 · map 1 · seed 1 · grow 1 · comp 1',
                                        'purity 0.5 · coverage 0.5 · phase 0.5',
                                        'conc 1 (Huber)']),
        ('Augmentation', ['rot90 + flips, applied jointly',
                          'to every spatial tensor',
                          'SEM brightness / contrast jitter']),
        ('Size &amp; speed', ['U-Net 24.4 M · SEM branch 23.5 M',
                          'total 49.0 M parameters / model',
                          'about 15–20 ms / image on one RTX 5090'])]
cx0s = [36, 520, 990, 1350]
cx1s = [500, 970, 1330, 1975]
for (h_, rows_), x0, x1 in zip(cols, cx0s, cx1s):
    text(x0, TB0 + 66, h_, size=14, weight='bold', fill='#a8430a', raw=True)
    specs(x0, TB0 + 87, rows_, x1)

# ================================================================== (b) region competition
P_Y0, P_Y1 = 1064, 1612
PB = (20, P_Y0, 668, P_Y1 - P_Y0)
panel(*PB, 'b', 5, ORNG, 'Differentiable region competition')
gp = D['growth_params']
# seeds crop
sx, sy, ss = PB[0] + 22, P_Y0 + 100, 112
seeds_crop(sx, sy, ss)
# window around one seed: highlight R=10 px circle (crop is 112 px)
r0, c0 = D['seeds_xy'][9]
wx, wy = sx + c0 / 112 * ss, sy + r0 / 112 * ss
add(f'<circle cx="{wx:.1f}" cy="{wy:.1f}" r="{10 / 112 * ss:.1f}" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="3 2"/>')
text(sx + ss / 2, sy + ss + 22, 'seeds (④)', size=14, anchor='middle')
text(sx + ss / 2, sy + ss + 40, 'window ' + m('R', 17) + f' = {gp["R"]} px', size=14, anchor='middle', raw=True, fill=MUTED)
# evidence tiles
EX0, EW, EH, EG = PB[0] + 164, 230, 84, 8
EY0 = P_Y0 + 62
ev = [
    ('distance', '−' + it('d') + sup('2') + '/2' + it('s') + sup('2'), f's = {gp["s"]:.2f}', 'dist'),
    ('composition', '−‖' + it('c') + '(' + it('p') + ')−' + it('μ') + k_() + '‖' + sup('2') + '/' + it('τ'),
     f'τ = {gp["tau"]:.2f}', 'comp'),
    ('embedding', '−‖' + it('e') + '(' + it('p') + ')−' + it('ν') + k_() + '‖' + sup('2'), '', 'emb'),
    ('seed prior', '+' + it('κ') + ' ' + it('ŝ') + '(' + it('p') + ')', f'κ = {gp["kappa"]:.2f}', 'seed'),
]
ev_y = []
for i, (nm, fm, par, kind) in enumerate(ev):
    y0 = EY0 + i * (EH + EG); ev_y.append(y0 + EH / 2)
    rect(EX0, y0, EW, EH, fill=ORNG[1], stroke='#e7c9a6', sw=1)
    ix, iy, isz = EX0 + 8, y0 + 7, EH - 14
    if kind == 'dist':
        rect(ix, iy, isz, isz, fill='#ffffff', stroke='#c9ced4', rx=0)
        for rr, op in [(26, .15), (18, .3), (10, .55)]:
            dot(ix + isz / 2, iy + isz / 2, rr * isz / 56, ORNG[0], op=op)
        dot(ix + isz / 2, iy + isz / 2, 2.5, '#ffd60a', stroke=INK, sw=0.6)
    elif kind == 'comp':
        img(maps[1]['img'], ix, iy, isz, frame='#c9ced4', fw=0.8)
    elif kind == 'emb':
        img(D['emb']['img'], ix, iy, isz, frame='#c9ced4', fw=0.8)
    else:
        img(D['seedp']['img'], ix, iy, isz, frame='#c9ced4', fw=0.8)
    text(ix + isz + 10, y0 + 32, nm, size=14, weight='bold')
    text(ix + isz + 10, y0 + 64, fm, size=18, family=SERIF, raw=True)
# seed -> tiles bus
bx = EX0 - 16
path(f'M{sx + ss + 2},{sy + ss / 2:.1f} H{bx}', arrow=False)
path(f'M{bx},{ev_y[0]:.1f} V{ev_y[-1]:.1f}', arrow=False)
for yv in ev_y: path(f'M{bx},{yv:.1f} H{EX0 - 3}')
# tiles -> sum -> softmax
bx2 = EX0 + EW + 14
for yv in ev_y: path(f'M{EX0 + EW},{yv:.1f} H{bx2}', arrow=False)
path(f'M{bx2},{ev_y[0]:.1f} V{ev_y[-1]:.1f}', arrow=False)
ymid = (ev_y[0] + ev_y[-1]) / 2
SMX, SMW, SMH = bx2 + 16, 96, 92
path(f'M{bx2},{ymid:.1f} H{SMX - 3}')
rect(SMX, ymid - SMH / 2, SMW, SMH, fill='#ffffff', stroke=ORNG[0], sw=1.4)
text(SMX + SMW / 2, ymid - 18, 'Σ → softmax', size=15, anchor='middle', weight='bold')
text(SMX + SMW / 2, ymid + 6, 'over', size=14, anchor='middle', fill=MUTED)
text(SMX + SMW / 2, ymid + 28, '{' + it('k') + '} ∪ {film}', size=17, anchor='middle', family=SERIF, raw=True)
# result: regions crop
RX_ = PB[0] + PB[2] - 18 - 100
path(f'M{SMX + SMW},{ymid:.1f} H{RX_ - 3}')
img(regions_img, RX_, ymid - 50, 100, frame=GOLD, fw=1.6)
text(RX_ + 50, ymid + 72, 'regions ' + m('A', 17) + k_(), size=14, anchor='middle', raw=True)
# loop arrow: 2 rounds
ly = EY0 + 4 * (EH + EG) + 14
path(f'M{RX_ + 50},{ymid + 82} V{ly} H{EX0 + EW / 2} V{EY0 + 4 * (EH + EG) - EG + 3}', stroke=ORNG[0], sw=1.6, marker='arro')
text((EX0 + EW / 2 + RX_ + 50) / 2, ly + 22, f'×{gp["iters"]} rounds: update ' , size=15, anchor='end', weight='bold', fill=ORNG[0])
text((EX0 + EW / 2 + RX_ + 50) / 2 + 4, ly + 22, m('μ', 18) + k_() + ', ' + m('ν', 18) + k_() + ', ' + m('π', 18) + k_(),
     size=15, raw=True, fill=ORNG[0])
# stats from this droplet
stx = SMX
for j, s_ in enumerate([m('K', 17) + f' = {D["meta"]["K"]} seeds', f'{D["meta"]["offsets"]} pixel offsets',
                        'per seed window', f'{gp["iters"]} rounds']):
    text(stx, ymid + 84 + j * 20, s_, size=14, raw=True, fill=MUTED if j else INK)
# full logit
FY = ly + 58
text(PB[0] + 24, FY, 'logit' + k_() + '(' + it('p') + ') = −' + it('d') + sup('2') + '/2' + it('s') + sup('2')
     + ' − ‖' + it('c') + '(' + it('p') + ')−' + it('μ') + k_() + '‖' + sup('2') + '/' + it('τ')
     + ' − ‖' + it('e') + '(' + it('p') + ')−' + it('ν') + k_() + '‖' + sup('2') + ' + ' + it('κ') + ' ' + it('ŝ') + '(' + it('p') + ')',
     size=18, family=SERIF, raw=True)
text(PB[0] + 24, FY + 26, 'learned:  ' + m('s', 17) + f' = {gp["s"]:.2f},  ' + m('τ', 17) + f' = {gp["tau"]:.2f},  ' + m('κ', 17)
     + f' = {gp["kappa"]:.2f};  phase-consistency weight ' + m('g', 17) + f' = {gp["g"]:.2f};  ' + m('p', 17) + ' within ' + m('R', 17) + ' of seed ' + m('k', 17),
     size=14, raw=True, fill=MUTED)

# ================================================================== (c) phase classifier
PC = (702, P_Y0, 640, P_Y1 - P_Y0)
panel(*PC, 'c', 6, ORNG, 'Prototype phase classifier')
toks_all = D['tokens_all']; Pm = D['prototypes']['P']
proj = lambda v: ((v[1] + v[6]) / 2, (v[2] + v[4]) / 2)
# scatter
SX0, SY0, SW_, SH_ = PC[0] + 74, P_Y0 + 84, 250, 250
xr = (-0.8, 2.4); yr = (-0.6, 2.2)
X = lambda v: SX0 + (v - xr[0]) / (xr[1] - xr[0]) * SW_
Y = lambda v: SY0 + SH_ - (v - yr[0]) / (yr[1] - yr[0]) * SH_
rect(SX0, SY0, SW_, SH_, fill='#ffffff', stroke='#b8bec5', sw=1, rx=0)
for v in (0, 1, 2):
    line(X(v), SY0, X(v), SY0 + SH_, stroke='#eceef1')
    line(SX0, Y(v), SX0 + SW_, Y(v), stroke='#eceef1')
    text(X(v), SY0 + SH_ + 18, str(v), size=14, anchor='middle', fill=MUTED)
    text(SX0 - 8, Y(v) + 5, str(v), size=14, anchor='end', fill=MUTED)
for t in toks_all:
    ph = max(range(3), key=lambda j: t['pi'][j]); px, py = proj(t['mu'])
    dot(X(px), Y(py), 3.6, PH_COL[ph], stroke='#ffffff', sw=0.6, op=0.85)
for j, P in enumerate(Pm):
    px, py = proj(P); cx, cy = X(px), Y(py); r = 10
    poly([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], '#ffffff', PH_COL[j], 2.4)
    text(cx + 14, cy + 5, m('P', 17) + subend(str(j + 1)), size=14, raw=True)
text(SX0 + SW_ / 2, SY0 + SH_ + 40, 'Ca+S enrichment (log)', size=14, anchor='middle')
add(f'<text transform="translate({SX0 - 34},{SY0 + SH_ / 2}) rotate(-90)" font-family="{SANS}" '
    f'font-size="14" text-anchor="middle" fill="{INK}">Cl+Na enrichment (log)</text>')
text(SX0, SY0 - 12, f'{len(toks_all)} regions ' + m('μ', 17) + k_() + ' and prototypes', size=14, raw=True, fill=MUTED)
# radial prior
rp = D['radial_prior']
LX0, LY0, LW, LH = PC[0] + 400, SY0, 214, 250
rr_ = (0, 1.4); lr = (-0.7, 0.7)
LXf = lambda v: LX0 + (v - rr_[0]) / (rr_[1] - rr_[0]) * LW
LYf = lambda v: LY0 + LH - (v - lr[0]) / (lr[1] - lr[0]) * LH
rect(LX0, LY0, LW, LH, fill='#ffffff', stroke='#b8bec5', sw=1, rx=0)
for v in (-0.5, 0, 0.5):
    line(LX0, LYf(v), LX0 + LW, LYf(v), stroke='#eceef1' if v else '#c9ced4')
    text(LX0 - 8, LYf(v) + 5, f'{v:g}', size=14, anchor='end', fill=MUTED)
for v in (0, 0.5, 1, 1.4):
    text(LXf(v), LY0 + LH + 18, f'{v:g}', size=14, anchor='middle', fill=MUTED)
line(LXf(1), LY0, LXf(1), LY0 + LH, stroke=INK, sw=1.2, dash='5 3')
text(LXf(1) - 5, LY0 + 18, 'rim', size=14, anchor='end', fill=INK)
for j in range(3):
    pts = ' '.join(f'{LXf(r):.1f},{LYf(lg[j]):.1f}' for r, lg in zip(rp['r'], rp['logit']))
    add(f'<polyline points="{pts}" fill="none" stroke="{PH_COL[j]}" stroke-width="2.4" stroke-linejoin="round"/>')
text(LX0 + LW / 2, LY0 + LH + 40, 'radial position ' + m('r', 17) + ' (0 = centre)', size=14, anchor='middle', raw=True)
add(f'<text transform="translate({LX0 - 44},{LY0 + LH / 2}) rotate(-90)" font-family="{SANS}" '
    f'font-size="14" text-anchor="middle" fill="{INK}">learned prior logit</text>')
text(LX0, LY0 - 12, 'radial prior(' + m('r', 17) + ')', size=14, raw=True, fill=MUTED)
# legend + formula
LGY = SY0 + SH_ + 76
xx = PC[0] + 74
for j in range(3):
    dot(xx + 6, LGY - 5, 5, PH_COL[j]); text(xx + 16, LGY, PH_NAMES[j], size=14); xx += 92
poly([(xx + 6, LGY - 13), (xx + 14, LGY - 5), (xx + 6, LGY + 3), (xx - 2, LGY - 5)], '#ffffff', INK, 1.6)
text(xx + 22, LGY, 'learned prototype ' + m('P', 17) + subend(it('j')), size=14, raw=True)
FY2 = LGY + 48
text(PC[0] + 24, FY2, it('π') + k_() + ' = softmax( −dist(' + it('μ') + k_() + ', ' + it('P') + subend(it('j'))
     + ') / ' + it('τ') + subend(it('p')) + ' + prior(' + it('r') + k_() + ') + MLP )',
     size=19, family=SERIF, raw=True)
text(PC[0] + 24, FY2 + 28, 'the learned prior raises the gypsum logit toward the rim', size=14, fill=MUTED)
text(PC[0] + 24, FY2 + 50, 'radial MLP 1→16→3 · residual MLP 33→32→3 (zero-init) · CE weights 1 / 1 / 10', size=14, fill=MUTED)

# ================================================================== (d) gated attention
PD = (1356, P_Y0, 629, P_Y1 - P_Y0)
panel(*PD, 'd', 7, PURP, 'Gated-attention concept aggregation')
# token bars (top 12 by attention)
TBX, TBY = PD[0] + 70, P_Y0 + 196
amax = max(t['att'] for t in toks)
aax = lambda v: TBY - v / 0.02 * 110
for v in (0, 0.01, 0.02):
    line(TBX - 6, aax(v), TBX + 12 * 20, aax(v), stroke='#eceef1' if v else '#c9ced4')
    text(TBX - 12, aax(v) + 5, f'{v:g}', size=14, anchor='end', fill=MUTED)
for i, t in enumerate(toks):
    ph = max(range(3), key=lambda j: t['pi'][j])
    rect(TBX + i * 20, aax(t['att']), 13, TBY - aax(t['att']), fill='#a79fcb', rx=0)
    rect(TBX + i * 20, TBY + 6, 13, 13, fill=PH_COL[ph], rx=2)
add(f'<text transform="translate({TBX - 50},{TBY - 55}) rotate(-90)" font-family="{SERIF}" '
    f'font-size="18" font-style="italic" text-anchor="middle" fill="{INK}">a<tspan baseline-shift="-4" font-size="14">k</tspan></text>')
text(TBX, TBY + 42, 'top-12 of ' + str(len(toks_all)) + ' crystal tokens ' + m('t', 17) + k_(),
     size=14, raw=True)
text(TBX, TBY + 60, f'{D["att_phase"][0] * 100:.0f}% of attention on gypsum tokens', size=14, fill=MUTED)
text(TBX, TBY - 128, m('t', 17) + k_() + ' = [' + m('μ', 17) + k_() + ', ' + m('π', 17) + k_()
     + ', log area, ' + m('r', 17) + k_() + ', map means]', size=14, raw=True, fill=MUTED)
# attention formula
AF = TBY + 104
text(PD[0] + 24, AF, it('a') + k_() + ' = softmax' + subend(it('k')) + '( ' + it('w') + sup('T')
     + '(tanh(' + it('V') + it(' h') + k_() + ') ⊙ σ(' + it('U') + it(' h') + k_() + ')) )',
     size=18, family=SERIF, raw=True)
text(PD[0] + 24, AF + 32, it('z') + ' = Σ' + subend(it('k')) + ' ' + it('a') + k_() + ' ' + it('h') + k_() + ',  ' + it('h') + k_() + ' = MLP(' + it('t') + k_() + ')',
     size=19, family=SERIF, raw=True)

# token composition heatmap (top-12 tokens x 7 elements, log-enrichment mu)
HY = AF + 56
text(TBX - 40, HY, 'top-12 token compositions ' + m('μ', 17) + k_() + ':  red = enriched, blue = depleted', size=14, raw=True)
def divcol(v, lim=2.5):
    t_ = max(-1, min(1, v / lim))
    if t_ >= 0:
        a_, b_ = (255, 255, 255), (214, 64, 50)
    else:
        a_, b_ = (255, 255, 255), (51, 120, 200); t_ = -t_
    c_ = tuple(int(a_[q] + (b_[q] - a_[q]) * t_) for q in range(3))
    return '#%02x%02x%02x' % c_
CH_ = 15
for e_i, el in enumerate(D['prototypes']['el']):
    yy = HY + 10 + e_i * CH_
    text(TBX - 8, yy + 11, el, size=14, anchor='end', fill=EL_COL[el], weight='bold') if e_i % 1 == 0 else None
    for i, t in enumerate(toks):
        rect(TBX + i * 20, yy, 18, CH_ - 1, fill=divcol(t['mu'][e_i]), rx=0)
for j_, s_ in enumerate(['token MLP 35→64→64 (GELU)', m('V', 16) + ', ' + m('U', 16) + ': 64→64 · ' + m('w', 16) + ': 64→1',
                         'pooled ' + m('z', 16) + ' ∈ ℝ' + sup('64')]):
    text(TBX + 12 * 20 + 26, HY + 40 + j_ * 21, s_, size=14, raw=True, fill=MUTED)
# streams and concat
hd = D['head_dims']
streams = [('attn. pooled ' + m('z', 17), hd['tokens']), ('concept CNN', hd['concept_cnn']),
           ('ring stats ×4 zones', hd['ring_stats']), ('area fractions', hd['stats']),
           ('global feature ' + m('g', 17), hd['glob']), ('SEM branch (ResNet-50)', hd['sem_branch'])]
SBX, SBW, SBH, SDY = PD[0] + 342, 220, 30, 40
SY0_ = P_Y0 + 70
sy_ = [SY0_ + i * SDY for i in range(len(streams))]
SC = ['#a397c9', '#5e4f8c', '#7d70a8', '#b9b0d8', '#6f63a0', '#8f86b8']
for (lab, dim), y, col in zip(streams, sy_, SC):
    rect(SBX, y, SBW, SBH, fill='#ffffff', stroke=PURP[0], sw=1)
    text(SBX + 10, y + 21, lab, size=14, raw=True)
    text(SBX + SBW - 8, y + 21, str(dim), size=14, anchor='end', fill=MUTED)
    rect(SBX + SBW + 14, y - 4, 14, SDY - 2, fill=col, rx=2)
    path(f'M{SBX + SBW},{y + SBH / 2} H{SBX + SBW + 11}', sw=1.2)
CXc = SBX + SBW + 21
text(CXc, SY0_ - 12, '⊕', size=20, anchor='middle', family=SERIF)
# z from formula to first stream
path(f'M{PD[0] + 300},{AF + 25} H{SBX - 16} V{sy_[0] + SBH / 2} H{SBX - 3}')
# concat -> MLP -> yhat (downwards)
cb = sy_[-1] + SDY - 6
mlx = CXc
path(f'M{mlx},{cb} V{cb + 18}')
poly([(mlx - 40, cb + 20), (mlx + 40, cb + 20), (mlx + 22, cb + 56), (mlx - 22, cb + 56)], PURP[2], PURP[0], 1.2)
text(mlx, cb + 43, 'MLP', size=14, anchor='middle', weight='bold', fill=PURP[0])
path(f'M{mlx},{cb + 58} V{cb + 78}')
text(mlx, cb + 100, m('ŷ') + ' ∈ ℝ' + sup('7'), size=15, anchor='middle', raw=True)
text(mlx - 46, cb + 100, 'dims:', size=14, anchor='end', fill=MUTED) if False else None
# stoichiometry note
NY = P_Y1 - 46
rect(PD[0] + 20, NY - 22, PD[2] - 40, 56, fill=PURP[1], rx=6)
text(PD[0] + 34, NY, '7 elements → 3 salts:', size=14, weight='bold', fill=PURP[0])
text(PD[0] + 196, NY, 'NaHCO' + subend('3') + ' ← C, Na  ·  CaCl' + subend('2') + ' ← Ca, Cl  ·  MgSO'
     + subend('4') + ' ← Mg, S', size=15, raw=True)
text(PD[0] + 34, NY + 22, 'final model = average of 7 independently trained runs', size=14, fill=MUTED)

add('</svg>')
svg = '\n'.join(o for o in out if o)
base = os.path.join(HERE, 'architecture_readme')
open(base + '.svg', 'w').write(svg)
subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', base + '.pdf', base + '.svg'], check=True)
subprocess.run(['rsvg-convert', '-z', '2', '-b', 'white', '-o', base + '.png', base + '.svg'], check=True)
print('wrote', base + '.{svg,pdf,png}')
