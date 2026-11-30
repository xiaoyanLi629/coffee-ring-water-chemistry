#!/usr/bin/env python3
"""Revision copy of make_fig_arch_paper_v4.py (first submission), adapted to the revision model: input 896 x 896, tensor
shapes, seed window 9x9, growth radius 20 px (1257 offsets), seed logit in the growth cost, real phase fractions and
phase probabilities in the small bar icons, recipe (not "true") concentrations.  Runs on macOS (fonts, rsvg-convert).

Architecture overview v4: one dense left-to-right pipeline in the style of CV/ML overview figures.
Single visual language: tensor = 3D slab, layer = rounded box, data = thin black arrow,
loss = dashed orange arrow + capsule; colour only as light group tints + element/phase swatches.
Every tensor / arrow carries its shape (C×H×W, grey mono). A bounding-box pass asserts that no text
intersects any other element except its own container.

  fig_architecture_paper_v4.{svg,pdf,png}   180 x 159 mm, 1 unit = 0.1 mm, text >= 25 units (7 pt)
Usage: [FLOW_JSON=...] [OUT_DIR=...] python3 img_make_arch_legib.py

_legib copy of img_make_arch_fix.py: (1) symbols and normalisers as in Eqs. (1)-(7) and the text of the revised
manuscript (centroid c0 against composition c; logits l_d, l_f, l_s; s, d, M without hats; q_k, s_g, t_c, t_p, gamma and
the factors 7 and 8; crystal tokens tau_k; attention weights alpha_k because a_k is the region area);
(2) one colour for the phase class "other" in all figures. No plotted value changes.
"""
import os, math, re, html
from PIL import ImageFont
from img_figlib_legib import (D, Fig, tw, sub, sup, it, m, SANS, SERIF, INK, MUTED, LINE, BLUE, TEAL,
                    ORNG, PURP, SUP, PH_NAMES, PH_COL, PH_TXT, EL_COL)

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1800, 1598
S, MT = 25, 27
GREY = '#8a9198'
FILM = '#c4c9ce'
MONO = "Menlo, 'DejaVu Sans Mono', monospace"
TINT = {'blue': '#e9eff6', 'teal': '#e5f2ef', 'orng': '#fbf0e2', 'purp': '#eeecf5'}
SLAB_TOP, SLAB_SIDE, SLAB_EDGE = '#eef1f4', '#d8dde3', '#3d4349'
LOSS = '#d9570c'
maps = D['maps']
EL = D['prototypes']['el']
toks = D['tokens_all']
argmax = lambda v: max(range(len(v)), key=lambda j: v[j])
amax = max(t['att'] for t in toks)

f = Fig(W, H, '180mm', '159.8mm')
f.defs(2.6)
f.add(f'<defs><marker id="arrl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="10.9" markerHeight="10.9" '
      f'orient="auto" markerUnits="userSpaceOnUse"><path d="M0,1 L10,5 L0,9 z" fill="{LOSS}"/></marker></defs>')

# ------------------------------------------------------------------ bbox registry + overlap check
ELEMS = []
_uid = [0]
_owner = [None]
_mono = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', 25)


def uid(p='u'):
    _uid[0] += 1
    return f'{p}{_uid[0]}'


def reg(kind, x0, y0, x1, y1, label='', owner=None, id_=None):
    e = dict(kind=kind, x0=min(x0, x1), y0=min(y0, y1), x1=max(x0, x1), y1=max(y0, y1), label=label, owner=owner,
             id=id_ or uid(kind[0]))
    ELEMS.append(e)
    return e['id']


def plain(s):
    return html.unescape(re.sub(r'<[^>]+>', '', s))


def measure(s, size, bold=False, serif=False, mono=False):
    if mono:
        return _mono.getlength(plain(s)) * size / 25
    return tw(s, size, bold=bold, serif=serif)


_text0 = f.text


def text(x, y, s, size, anchor='start', fill=INK, weight='normal', family=SANS, italic=False, raw=False, extra=''):
    _text0(x, y, s, size, anchor=anchor, fill=fill, weight=weight, family=family, italic=italic, raw=raw, extra=extra)
    if 'transform' in extra:
        return
    w = measure(s, size, bold=(weight == 'bold'), serif=('Times' in family), mono=('Menlo' in family))
    x0 = x if anchor == 'start' else (x - w if anchor == 'end' else x - w / 2)
    reg('text', x0, y - 0.72 * size, x0 + w, y + 0.26 * size, label=plain(s)[:28], owner=_owner[0])


f.text = text


def lerp(c1, c2, t):
    a = tuple(int(c1[i:i + 2], 16) for i in (1, 3, 5))
    b = tuple(int(c2[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % tuple(int(a[q] + (b[q] - a[q]) * t) for q in range(3))


# ------------------------------------------------------------------ one visual language
BH = 36


def box(x, y, s, w=None, fill='#ffffff', col=LINE, size=S):
    w = w or measure(s, size) + 20
    id_ = uid('b')
    f.rect(x, y, w, BH, fill=fill, stroke=col, sw=2.5, rx=7)
    reg('box', x, y, x + w, y + BH, label=plain(s), id_=id_)
    _owner[0] = id_
    f.text(x + w / 2, y + BH / 2 + size * 0.36, s, size, anchor='middle', raw=True)
    _owner[0] = None
    return (x, y, w, BH)


def op(cx, cy, sym_, r=17, size=27):
    id_ = uid('o')
    f.dot(cx, cy, r, '#ffffff', stroke=LINE, sw=2.5)
    reg('op', cx - r, cy - r, cx + r, cy + r, label=sym_, id_=id_)
    _owner[0] = id_
    f.text(cx, cy + size * 0.36, sym_, size, anchor='middle', family=SERIF, raw=True)
    _owner[0] = None


def darr(d, head=True):
    f.path(d, stroke=LINE, sw=2.5, arrow=head, marker='arr')


def larr(d, head=True):
    f.path(d, stroke=LOSS, sw=2.5, arrow=head, dash='7 5', marker='arrl')


def cap(cx, cy, name):
    w = 12 + tw('ℒ', 28, serif=True) + 3 + tw(name, S) + 12
    x0 = cx - w / 2
    id_ = uid('L')
    f.rect(x0, cy - 17, w, 34, fill='#ffffff', stroke=LOSS, sw=2.5, rx=17, dash='7 5')
    reg('cap', x0, cy - 17, x0 + w, cy + 17, label='L_' + name, id_=id_)
    _owner[0] = id_
    f.text(x0 + 12, cy + 8, 'ℒ' + f'<tspan font-family="{SANS}" font-style="normal" font-size="{S}" '
           f'baseline-shift="-6">{name}</tspan>', 28, family=SERIF, italic=True, fill=LOSS, raw=True)
    _owner[0] = None
    return (x0, cy - 17, w, 34)


def rimg(uri, x, y, s, rx=4, op_=1, label='img'):
    cid = uid('c')
    f.add(f'<clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" rx="{rx}"/></clipPath>')
    f.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" preserveAspectRatio="none" opacity="{op_}" '
          f'clip-path="url(#{cid})" href="{uri}"/>')
    f.rect(x, y, s, s, stroke=SLAB_EDGE, sw=2.5, rx=rx)
    reg('img', x, y, x + s, y + s, label=label)


def tile(uri, x, y, s, label='tile', opacity=1, frame=SLAB_EDGE, dash=None):
    f.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" preserveAspectRatio="none" opacity="{opacity}" href="{uri}"/>')
    f.rect(x, y, s, s, stroke=frame, sw=2.5, rx=0, dash=dash)
    reg('img', x, y, x + s, y + s, label=label)


SIZE = {448: 110, 224: 90, 112: 72, 56: 58, 28: 46, 14: 36}
DEPTH = {1: 3, 3: 4, 7: 5, 11: 6, 12: 6, 16: 7, 32: 13, 64: 19, 128: 27, 256: 35, 512: 45}


def slab(x, cy, s, ch, uri=None, label='slab'):
    d = DEPTH[ch]
    dx, dy = d * 0.6, d * 0.5
    y = cy - s / 2
    f.poly([(x + s, y), (x + s + dx, y - dy), (x + s + dx, y + s - dy), (x + s, y + s)], SLAB_SIDE, SLAB_EDGE, 2.5)
    f.poly([(x, y), (x + dx, y - dy), (x + s + dx, y - dy), (x + s, y)], SLAB_TOP, SLAB_EDGE, 2.5)
    if uri:
        cid = uid('c')
        f.add(f'<clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}"/></clipPath>')
        f.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" preserveAspectRatio="none" clip-path="url(#{cid})" href="{uri}"/>')
        f.rect(x, y, s, s, stroke=SLAB_EDGE, sw=2.5, rx=0)
    else:
        f.rect(x, y, s, s, fill='#ffffff', stroke=SLAB_EDGE, sw=2.5, rx=0)
    reg('slab', x, y - dy, x + s + dx, y + s, label=label)
    return dict(x=x, y=y, s=s, dx=dx, dy=dy, right=x + s + dx, top=y - dy, cy=cy, topc=(x + s / 2 + dx / 2, y - dy))


def mod(x, y, w, h, tint, title, purpose):
    f.rect(x, y, w, h, fill=TINT[tint], rx=8)
    f.text(x + 14, y + 30, title, 27, weight='bold')
    px = x + 14 + tw(title, 27, bold=True) + 14
    f.text(px, y + 30, purpose, S, fill=MUTED)
    assert px + tw(purpose, S) < x + w - 8, purpose


def lab(x, y, s, anchor='start', fill=INK, size=S):
    f.text(x, y, s, size, anchor=anchor, raw=True, fill=fill)


def sym(x, y, s, anchor='start', size=MT):
    f.text(x, y, s, size, anchor=anchor, raw=True)


def dim(x, y, s, anchor='start'):
    """tensor shape in C×H×W notation: grey mono"""
    f.text(x, y, s, S, anchor=anchor, fill=MUTED, family=MONO)


def rowarrow(x, y0, y1, label, shape=None):
    darr(f'M{x},{y0} V{y1 - 2}')
    yl = (y0 + y1) / 2 + 9
    sym(x + 12, yl, label)
    if shape:
        dim(x + 12 + measure(label, MT) + 14, yl, shape)


def seeds_draw(x, y, s, label='seeds'):
    rimg(D['seeds']['img'], x, y, s, label=label)
    for (r_, c_) in D['seeds_xy']:
        f.dot(x + c_ / 112 * s, y + r_ / 112 * s, 3.6, '#ffd60a')


# ================================================================== ROW 1: backbone
R1 = (8, 16, 1784, 330)
mod(*R1, 'blue', '① EDS-pretrained U-Net', 'features from SEM · encoder = BasicBlock stages, decoder = 5 up-blocks')
cy = 190
items = [('sem', 448, 3, 'SEM ' + m('x', MT), '3×896²'), ('enc0', 224, 64, '7×7 s2', '64×448²'),
         ('enc1', 112, 64, '3× BB', '64×224²'), ('enc2', 56, 128, '4× BB', '128×112²'),
         ('enc3', 28, 256, '6× BB', '256×56²'), ('enc4', 14, 512, '3× BB', '512×28²'),
         ('d0', 28, 256, 'dec 1', '256×56²'), ('d1', 56, 128, 'dec 2', '128×112²'), ('d2', 112, 64, 'dec 3', '64×224²'),
         ('d3', 224, 32, 'dec 4', '32×448²'), ('dec', 448, 16, 'dec 5 → ' + m('F', MT), '16×896²')]
G = []
x = 30
for key, res, ch, tag, shp in items:
    g = slab(x, cy, SIZE[res], ch, D[key]['img'], label=key)
    g['tag'], g['shp'] = tag, shp
    G.append(g)
    x = g['right'] + (34 if res <= 56 else 24)
for a, b in zip(G[:-1], G[1:]):
    darr(f'M{a["right"] + 3},{cy} H{b["x"] - 2}')
for i, (ea, da) in enumerate([(1, 9), (2, 8), (3, 7), (4, 6)]):
    (x1, y1), (x2, y2) = G[ea]['topc'], G[da]['topc']
    yt = min(y1, y2) - (72 - 16 * i)
    f.path(f'M{x1},{y1 - 2} C{x1},{yt} {x2},{yt} {x2},{y2 - 2}', stroke=GREY, sw=2.5, arrow=True, dash='7 5', marker='arrg')
lab(G[1]['topc'][0] - 10, G[1]['topc'][1] - 14, 'skip', anchor='end', fill=GREY)
LY = cy + 55 + 32
for i, g in enumerate(G):
    cxg = g['x'] + g['s'] / 2
    lab(cxg, LY, g['tag'], anchor='middle')
    dim(cxg, LY + 28 + (30 if (2 <= i <= 8 and i % 2 == 1) else 0), g['shp'], anchor='middle')
bx0 = G[-1]['right'] + 22


def chain(x, y, label, parts, skip_from=None, skip_to=None, skip_lab=None):
    lab(x, y + BH / 2 + 9, label, fill=MUTED)
    x += tw(label, S) + 10
    xs_ = []
    for kind, s_ in parts:
        if kind == 'box':
            w_ = tw(s_, S) + 12
            box(x, y, s_, w=w_, fill=BLUE[1])
        else:
            w_ = 34
            op(x + 17, y + BH / 2, s_)
        xs_.append((x, w_))
        darr(f'M{x + w_ + 2},{y + BH / 2} H{x + w_ + 6}', head=False)
        x += w_ + 7
    if skip_from is not None:
        xa = xs_[skip_from][0] - 6
        xb = xs_[skip_to][0] + 17
        darr(f'M{xa},{y + BH / 2} V{y - 10} H{xb} V{y - 2}')
        lab((xa + xb) / 2, y - 16, skip_lab, anchor='middle', fill=MUTED)
    return x


xe = chain(bx0, 108, 'BB', [('box', '3×3'), ('box', 'BN'), ('box', 'ReLU'), ('box', '3×3'), ('box', 'BN'), ('op', '+'), ('box', 'ReLU')],
           skip_from=0, skip_to=5, skip_lab='id')
assert xe < R1[0] + R1[2] - 4, xe
xe = chain(bx0, 196, 'dec', [('box', '↑2'), ('op', '⊕'), ('box', '3×3·BN·ReLU'), ('box', '3×3·BN·ReLU')])
assert xe < R1[0] + R1[2] - 4, xe
lab(bx0 + 70, 182, 'skip', fill=MUTED)
lab(bx0, 284, 'pretrained SEM→EDS · 24.4 M params', fill=MUTED)

# ================================================================== ROW 2: concept prediction
R2Y, R2H = 382, 334
P2 = (8, R2Y, 510, R2H)
P3 = (530, R2Y, 590, R2H)
P4 = (1132, R2Y, 660, R2H)
for P in (P2, P3, P4):
    rowarrow(P[0] + 120, R1[1] + R1[3], R2Y, m('F', MT), '16×896²')

# ---- ② radial frame
mod(*P2, 'teal', '② Radial frame', 'droplet geometry')
hx = P2[0] + 16
yy = R2Y + 62
op(hx + 12, yy, '④', r=12, size=25)
darr(f'M{hx + 27},{yy} H{hx + 44}')
op(hx + 62, yy, 'σ')
darr(f'M{hx + 80},{yy} H{hx + 96}')
sym(hx + 102, yy + 9, m('d', MT))
dim(hx + 128, yy + 9, '1×896²')
T2 = 120
rimg(D['drop']['img'], hx, yy + 24, T2, label='drop')
larr(f'M{hx + T2 / 2},{yy + 24 + T2 + 2} V{yy + 24 + T2 + 18}')
cap(hx + T2 / 2, yy + 24 + T2 + 36, 'drop')
cxd, cyd, RHO = P2[0] + 262, R2Y + 184, 72
darr(f'M{hx + T2 + 6},{cyd} H{cxd - RHO - 22}')
pts = []
for k in range(180):
    th = 2 * math.pi * k / 180
    rr = RHO * (1 + 0.045 * math.cos(2 * th + 0.6) + 0.025 * math.sin(3 * th))
    pts.append((cxd + rr * math.cos(th), cyd + rr * math.sin(th)))
f.add('<polygon points="' + ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts) +
      f'" fill="{TEAL[1]}" stroke="{TEAL[0]}" stroke-width="2.5" stroke-linejoin="round"/>')
reg('draw', cxd - RHO * 1.07, cyd - RHO * 1.07, cxd + RHO * 1.07, cyd + RHO * 1.07, label='droplet')
for rr in (0.85, 0.5):
    f.add(f'<circle cx="{cxd}" cy="{cyd}" r="{RHO * rr}" fill="none" stroke="{TEAL[0]}" stroke-width="2.5" stroke-dasharray="7 5"/>')
_owner[0] = ELEMS[-1]['id']            # labels inside the droplet drawing belong to it
for rr, s_ in [(0.5, '0.5'), (0.85, '0.85')]:
    f.text(cxd + 6, cyd - RHO * rr - 6, s_, S, fill=TEAL[0])
f.dot(cxd, cyd, 5, INK)
sym(cxd - 2, cyd + 28, m('c', MT) + sub('0'), anchor='middle')
ang = math.radians(205)
f.path(f'M{cxd},{cyd} L{cxd + RHO * math.cos(ang):.1f},{cyd + RHO * math.sin(ang):.1f}', stroke=INK, sw=2.5, arrow=False)
sym(cxd + RHO * 0.55 * math.cos(ang) - 4, cyd + RHO * 0.55 * math.sin(ang) + 24, m('ρ', MT), anchor='end')
ang = math.radians(-35)
px_, py_ = cxd + 0.72 * RHO * math.cos(ang), cyd + 0.72 * RHO * math.sin(ang)
darr(f'M{cxd + 6},{cyd - 4} L{px_ - 6:.1f},{py_ + 4:.1f}')
f.rect(px_ - 6, py_ - 6, 12, 12, fill=ORNG[0], rx=1)
sym(px_ + 12, py_ + 2, m('p', MT))
sym((cxd + px_) / 2 + 8, (cyd + py_) / 2 + 26, m('r', MT))
_owner[0] = None
fx = P2[0] + 350
sym(fx, R2Y + 100, m('m', S) + ' = max(Σ' + m('d', S) + ', 1)', size=S)
sym(fx, R2Y + 148, m('c', S) + sub('0') + ' = Σ' + m('d', S) + m('p', S) + ' / ' + m('m', S), size=S)
sym(fx, R2Y + 196, m('ρ', S) + ' = √(' + m('m', S) + '/π)', size=S)
sym(fx, R2Y + 244, m('r', S) + ' = ‖' + m('p', S) + '−' + m('c', S) + sub('0') + '‖/' + m('ρ', S), size=S)
dim(fx, R2Y + 292, 'r 1×896²')

# ---- ③ element maps
mod(*P3, 'teal', '③ Element maps', 'where each element is')
hx = P3[0] + 16
TS3, DX3, DY3 = 56, 43, 6
x0s, y0s = P3[0] + 263, R2Y + 134
yc = y0s + TS3 / 2
g3 = slab(hx, yc, 32, 16, label='F3')
sym(hx + 16, yc + 50, m('F', MT), anchor='middle')
darr(f'M{g3["right"] + 3},{yc} H{hx + 52}')
bb = box(hx + 54, yc - BH / 2, '3×3 16→7')
darr(f'M{bb[0] + bb[2] + 2},{yc} H{bb[0] + bb[2] + 14}')
op(bb[0] + bb[2] + 32, yc, 'σ')
darr(f'M{bb[0] + bb[2] + 50},{yc} H{x0s - 3}')
assert bb[0] + bb[2] + 54 < x0s, (bb, x0s)
for i, mp in enumerate(maps):
    tile(mp['img'], x0s + i * DX3, y0s - i * DY3, TS3, label='map ' + mp['el'])
for i, mp in enumerate(maps):
    f.text(x0s + i * DX3 + 16, y0s - 6 * DY3 - 14, mp['el'], S, anchor='middle', fill=EL_COL[mp['el']])
sym(x0s + 8, y0s + TS3 + 32, m('M', MT))
dim(x0s + 42, y0s + TS3 + 32, '7×896²')
assert x0s + 6 * DX3 + TS3 + 4 < P3[0] + P3[2] - 4
TSg, DXg, DYg = 42, 17, 5
x0g, y0g = x0s + 6 * DX3 + TS3 - (6 * DXg + TSg), R2Y + R2H - 6 - TSg
for i, mp in enumerate(maps):
    tile(mp['eds'], x0g + i * DXg, y0g - i * DYg, TSg, label='eds', opacity=0.55, frame=LOSS, dash='6 4')
lab(x0g - 8, y0g + TSg - 2, 'EDS', anchor='end', fill=LOSS)
lx_ = x0g + 6 * DXg + TSg / 2 + 4
larr(f'M{lx_},{y0s - 6 * DY3 + TS3 + 4} V{y0g - 6 * DYg - 4}')
cap(lx_ - 62, (y0s + TS3 + y0g - 6 * DYg) / 2 + 6, 'map')
sym(hx, R2Y + 256, m('c', MT) + ' = log (' + m('M', MT) + '+' + m('ε', MT) + ')/(' + m('M&#x304;', MT) + '+' + m('ε', MT) + ') → ⑤ ⑦', size=MT)
dim(hx, R2Y + 296, '7×896²')
lab(hx + 104, R2Y + 296, 'composition per pixel', fill=MUTED)

# ---- ④ seed detection
mod(*P4, 'orng', '④ Seed detection', 'candidate crystal centres')
hx = P4[0] + 16
yc = R2Y + 100
g4 = slab(hx, yc, 32, 16, label='F4')
sym(hx + 16, yc + 46, m('F', MT), anchor='middle')
darr(f'M{g4["right"] + 3},{yc} H{hx + 52}')
b41 = box(hx + 54, yc - BH / 2, '3×3, 16→32')
darr(f'M{b41[0] + b41[2] + 2},{yc} H{b41[0] + b41[2] + 14}')
b42 = box(b41[0] + b41[2] + 16, yc - BH / 2, '1×1, 32→11')
darr(f'M{b42[0] + b42[2] + 2},{yc} H{b42[0] + b42[2] + 14}')
sx = b42[0] + b42[2] + 18
ch_y = yc - 56
for k, cc in enumerate([TEAL[0], '#8a9198', ORNG[0]]):
    f.rect(sx, ch_y + k * 28, 40, 22, fill=cc, rx=2)
for k in range(8):
    f.rect(sx, ch_y + 90 + k * 4, 40, 3, fill=lerp(PURP[0], '#c9c0e6', k / 7), rx=0)
reg('draw', sx, ch_y, sx + 40, ch_y + 122, label='channels')
sym(sx + 48, ch_y + 19, m('ℓ', S) + sub(it('d')), size=S)
sym(sx + 48, ch_y + 28 + 19, m('ℓ', S) + sub(it('f')), size=S)
sym(sx + 48, ch_y + 56 + 19, m('ℓ', S) + sub(it('s')), size=S)
sym(sx + 48, ch_y + 90 + 19, m('e', S) + ' 8-d', size=S)
cp4 = cap(sx + 196, ch_y + 56 + 11, 'seed')
larr(f'M{cp4[0] - 2},{ch_y + 67} H{sx + 48 + tw("ℓs", S, serif=True) + 12}')
assert cp4[0] + cp4[2] < P4[0] + P4[2] - 6
T4 = 100
cy4 = R2Y + 166
for k, (key, lb, sh) in enumerate([('seedp', m('s', MT), '1×896²'),
                                    ('emb', m('e', MT), '8×896²'), ('film', 'film', '1×896²')]):
    xk = hx + k * (T4 + 12)
    rimg(D[key]['img'], xk, cy4, T4, label=key)
    lab(xk + T4 / 2, cy4 + T4 + 30, lb, anchor='middle')
    dim(xk + T4 / 2, cy4 + T4 + 58, sh, anchor='middle')
xg = hx + 3 * (T4 + 12) + 20
darr(f'M{hx + 3 * (T4 + 12) - 8},{cy4 + T4 / 2} H{xg - 3}')
CELL = 14
gy0 = cy4 + (T4 - 5 * CELL) / 2
heat = [[0.05, 0.1, 0.2, 0.1, 0.05], [0.1, 0.35, 0.55, 0.3, 0.1], [0.2, 0.55, 1.0, 0.5, 0.15],
        [0.1, 0.3, 0.5, 0.3, 0.1], [0.05, 0.1, 0.15, 0.1, 0.05]]
for r_ in range(5):
    for c_ in range(5):
        f.rect(xg + c_ * CELL + 1, gy0 + r_ * CELL + 1, CELL - 2, CELL - 2, fill=lerp('#ffffff', ORNG[0], heat[r_][c_]), rx=0)
f.rect(xg + 2 * CELL, gy0 + 2 * CELL, CELL, CELL, fill='none', stroke='#ffd60a', sw=3.5, rx=0)
f.rect(xg, gy0, 5 * CELL, 5 * CELL, fill='none', stroke=SLAB_EDGE, sw=2.5, rx=0)
reg('draw', xg, gy0, xg + 5 * CELL, gy0 + 5 * CELL, label='grid')
lab(xg + 2.5 * CELL, cy4 + T4 + 30, 'max 9×9', anchor='middle')
darr(f'M{xg + 5 * CELL + 6},{cy4 + T4 / 2} H{xg + 5 * CELL + 36}')
xs4 = xg + 5 * CELL + 40
seeds_draw(xs4, cy4, T4)
lab(xs4 + T4 / 2, cy4 + T4 + 30, m('K', MT) + ' ≤ 800', anchor='middle')
dim(xs4 + T4 / 2, cy4 + T4 + 58, 'K×2', anchor='middle')
assert xs4 + T4 + 20 < P4[0] + P4[2] and cy4 + T4 + 65 < R2Y + R2H, (xs4, cy4)

# ================================================================== ROW 3: crystal reasoning
R3Y, R3H = 764, 372
P5 = (8, R3Y, 940, R3H)
P6 = (1036, R3Y, 756, R3H)
rowarrow(P2[0] + 120, R2Y + R2H, R3Y, m('d', MT) + ', ' + m('r', MT), '1×896²')
rowarrow(P3[0] + 120, R2Y + R2H, R3Y, m('c', MT), '7×896²')
darr(f'M{P4[0] + 120},{R2Y + R2H} V{R2Y + R2H + 24} H{P5[0] + 880} V{R3Y - 2}')
sym(P4[0] + 132, R2Y + R2H + 24 + 9, m('ℓ', MT) + sub(it('s')) + ', ' + m('e', MT) + ', ' + m('ℓ', MT) + sub(it('f')) + ', seeds')
dim(P4[0] + 132 + measure('ℓs, e, ℓf, seeds', MT) + 14, R2Y + R2H + 24 + 9, '1, 8, 1 ×896² · K×2')

# ---- ⑤ region competition
mod(*P5, 'orng', '⑤ Region competition', 'pixels compete for crystals')
hx = P5[0] + 20
ROWS = [R3Y + 70 + i * 50 for i in range(5)]
ic = 40
y = ROWS[0]
for rr, o_ in [(18, 0.25), (12, 0.5), (6, 0.9)]:
    f.dot(hx + ic / 2, y, rr, ORNG[0], op=o_)
f.dot(hx + ic / 2, y, 3, INK)
reg('draw', hx, y - 18, hx + ic, y + 18, label='icon dist')
sym(hx + ic + 14, y + 9, '−‖' + m('p', MT) + '−' + m('q', MT) + sub(it('k')) + '‖' + sup('2') + '/2' + m('s', MT) + sub(it('g')) + sup('2'))
y = ROWS[1]
for k, el in enumerate(EL):
    f.rect(hx + k * 6 - 1, y - 11, 5, 22, fill=EL_COL[el], rx=0)
reg('draw', hx - 1, y - 11, hx + 41, y + 11, label='icon comp')
sym(hx + ic + 14, y + 9, '−‖' + m('c', MT) + '−' + m('μ', MT) + sub(it('k')) + '‖' + sup('2') + '/7' + m('t', MT) + sub(it('c')))
y = ROWS[2]
for k in range(8):
    f.rect(hx + k * 5, y - 11, 5, 22, fill=lerp(PURP[0], TEAL[0], k / 7), rx=0)
reg('draw', hx, y - 11, hx + 40, y + 11, label='icon emb')
sym(hx + ic + 14, y + 9, '−‖' + m('e', MT) + '−' + m('ν', MT) + sub(it('k')) + '‖' + sup('2') + '/8')
y = ROWS[3]
f.rect(hx, y - 16, ic, 32, fill='#d9dde1', rx=3)
f.dot(hx + ic / 2, y, 6, '#ffd60a')
reg('draw', hx, y - 16, hx + ic, y + 16, label='icon seed')
sym(hx + ic + 14, y + 9, '+' + m('κ', MT) + ' ' + m('ℓ', MT) + sub(it('s')))
y = ROWS[4]
for k in range(3):
    cxk = hx + 8 + k * 12
    f.poly([(cxk, y - 8), (cxk + 7, y), (cxk, y + 8), (cxk - 7, y)], PH_COL[k], '#ffffff', 1)
reg('draw', hx, y - 8, hx + 40, y + 8, label='icon proto')
sym(hx + ic + 14, y + 9, '−' + m('γ', MT) + ' Σ' + sub(it('j')) + m('π', MT) + sub(it('kj')) + '‖' + m('c', MT) + '−' + m('P', MT)
    + sub(it('j')) + '‖' + sup('2') + '/7' + m('t', MT) + sub(it('c')))
lab(hx + ic + 14, y + 42, 'round 2', fill=MUTED)
busx = hx + 300
for y in ROWS:
    darr(f'M{hx + 276},{y} H{busx}', head=False)
f.path(f'M{busx},{ROWS[0]} V{ROWS[-1]}', stroke=LINE, sw=2.5, arrow=False)
ymid = ROWS[2]
op(busx + 26, ymid, '+')
darr(f'M{busx},{ymid} H{busx + 8}')
smc = box(busx + 58, ymid - BH / 2, 'softmax')
darr(f'M{busx + 44},{ymid} H{busx + 56}')
lab(smc[0] + smc[2] / 2, ymid + 50, '{' + m('k', MT) + '} ∪ film', anchor='middle', fill=MUTED)
R_, CELL = 10, 7
gcx, gcy = smc[0] + smc[2] + 36 + (2 * R_ + 1) * CELL / 2, ymid
darr(f'M{smc[0] + smc[2] + 2},{ymid} H{gcx - (R_ + 1) * CELL - 3}')
sg = 5.0
for i in range(-R_, R_ + 1):
    for j in range(-R_, R_ + 1):
        if i * i + j * j > R_ * R_:
            continue
        d2 = i * i + j * j
        u, v = (i * math.cos(0.6) + j * math.sin(0.6)), (-i * math.sin(0.6) + j * math.cos(0.6))
        inside = (u / 6.5) ** 2 + (v / 3.8) ** 2 < 1
        logit = -d2 / (2 * sg * sg) + (1.6 if inside else -1.8) + (1.25 if d2 == 0 else 0)
        pk = 1 / (1 + math.exp(-logit))
        f.rect(gcx + (j - 0.5) * CELL, gcy + (i - 0.5) * CELL, CELL, CELL, fill=lerp(FILM, ORNG[0], pk), rx=0)
f.dot(gcx, gcy, 4.5, '#ffd60a')
RD = (R_ + 1) * CELL
f.dot(gcx, gcy, RD, 'none', stroke=SLAB_EDGE, sw=2.5)
reg('draw', gcx - RD, gcy - RD, gcx + RD, gcy + RD, label='disc')
lab(gcx, gcy + RD + 32, m('R', MT) + ' = 20 px at 896', anchor='middle', fill=MUTED)
lgx = gcx - 52
lgy = gcy + RD + 48
for k in range(8):
    f.rect(lgx + k * 13, lgy, 13, 13, fill=lerp(FILM, ORNG[0], k / 7), rx=0)
reg('draw', lgx, lgy, lgx + 104, lgy + 13, label='film ramp')
lab(lgx - 8, lgy + 12, 'film', anchor='end', fill=MUTED)
sym(lgx + 8 * 13 + 8, lgy + 13, m('A', MT) + sub(it('k')))
lx0 = gcx + RD + 6
f.path(f'M{lx0},{gcy - 24} C{lx0 + 50},{R3Y + 52} {busx - 60},{R3Y + 46} {busx + 26},{ymid - 19}', stroke=LINE, sw=2.5,
       arrow=True, dash='7 5', marker='arr')
lab(P5[0] + 640, R3Y + 38, '×2 · update ' + m('μ', MT) + sub(it('k')) + ' ' + m('ν', MT) + sub(it('k')) + ' ' + m('π', MT) + sub(it('k')),
    fill=MUTED)
T5 = 104
ex5 = P5[0] + 722
seeds_draw(ex5, R3Y + 52, T5, label='seeds5')
lab(ex5 + T5 + 8, R3Y + 52 + T5 / 2 + 9, 'seeds')
darr(f'M{ex5 + T5 / 2},{R3Y + 52 + T5 + 3} V{R3Y + 52 + T5 + 26}')
ry = R3Y + 52 + T5 + 30
rimg(D['regions']['img'], ex5, ry, T5, label='regions5')
lab(ex5 + T5 + 8, ry + T5 / 2 - 14, 'regions')
sym(ex5 + T5 + 8, ry + T5 / 2 + 16, m('A', MT) + sub(it('k')))
dim(ex5 + T5 + 8, ry + T5 / 2 + 46, 'K×%d' % D['growth_params']['offsets'])
yb5 = ry + T5
larr(f'M{ex5 + T5 / 2},{yb5 + 3} V{yb5 + 16}')
cap(ex5 + T5 / 2, yb5 + 34, 'grow')
assert yb5 + 52 < R3Y + R3H and ex5 + T5 + 8 + measure('K×%d' % D['growth_params']['offsets'], S, mono=True) < P5[0] + P5[2] - 4
gx56 = (P5[0] + P5[2] + P6[0]) / 2
darr(f'M{P5[0] + P5[2] + 2},{R3Y + 236} H{P6[0] - 3}')
sym(gx56, R3Y + 236 - 12, m('μ', MT) + sub(it('k')) + ', ' + m('ν', MT) + sub(it('k')), anchor='middle')
dim(gx56, R3Y + 236 + 30, 'K×7', anchor='middle')
dim(gx56, R3Y + 236 + 58, 'K×8', anchor='middle')

# ---- ⑥ phase classifier
mod(*P6, 'orng', '⑥ Phase classifier', 'which phase each crystal is')
hx = P6[0] + 20
SC = 170
sx0, sy0 = hx + 34, R3Y + 56
f.rect(sx0, sy0, SC, SC, fill='#ffffff', stroke=SLAB_EDGE, sw=2.5, rx=0)
sc_id = reg('draw', sx0, sy0, sx0 + SC, sy0 + SC, label='scatter')
XR, YR = (-0.9, 2.5), (-0.6, 2.2)
tox = lambda v: sx0 + (v - XR[0]) / (XR[1] - XR[0]) * SC
toy = lambda v: sy0 + SC - (v - YR[0]) / (YR[1] - YR[0]) * SC
for t in toks:
    mu = t['mu']
    f.dot(tox((mu[1] + mu[6]) / 2), toy((mu[2] + mu[4]) / 2), 4, PH_COL[argmax(t['pi'])], op=0.9)
for j, P in enumerate(D['prototypes']['P']):
    px, py = tox((P[1] + P[6]) / 2), toy((P[2] + P[4]) / 2)
    f.poly([(px, py - 11), (px + 11, py), (px, py + 11), (px - 11, py)], PH_COL[j], '#1f2328', 2.5)
    if j == 1:
        _owner[0] = sc_id
        sym(px + 14, py + 8, m('P', MT) + sub(it('j')))
        _owner[0] = None
lab(sx0 + SC / 2, sy0 + SC + 32, '(Ca + S)/2', anchor='middle', fill=MUTED)
f.text(0, 0, '(Cl + Na)/2', S, anchor='middle', fill=MUTED, extra=f'transform="translate({sx0 - 14},{sy0 + SC / 2}) rotate(-90)"')
reg('text', sx0 - 32, sy0 + SC / 2 - 60, sx0 - 7, sy0 + SC / 2 + 60, label='(Cl+Na)/2 rot')
for j in range(3):
    f.dot(sx0 + 6, sy0 + SC + 62 + j * 28, 6, PH_COL[j])
    f.text(sx0 + 18, sy0 + SC + 70 + j * 28, PH_NAMES[j], S, fill=PH_TXT[j], weight='bold')
assert sy0 + SC + 70 + 56 < R3Y + R3H
rx0 = sx0 + SC + 26
sym(rx0, sy0 + 18, '−‖' + m('μ', MT) + sub(it('k')) + '−' + m('P', MT) + sub(it('j')) + '‖' + sup('2') + '/7' + m('t', MT) + sub(it('p')))
rp = D['radial_prior']
ry0, RW, RH = sy0 + 36, 140, 78
f.rect(rx0, ry0, RW, RH, fill='#ffffff', stroke=SLAB_EDGE, sw=2.5, rx=0)
reg('draw', rx0, ry0, rx0 + RW, ry0 + RH, label='prior')
rr_ = rp['r']; lg = rp['logit']
lo, hi = min(min(v) for v in lg), max(max(v) for v in lg)
for j in range(3):
    pts = [(rx0 + r_ / 1.4 * RW, ry0 + RH - (lg[i][j] - lo) / (hi - lo) * (RH - 12) - 6) for i, r_ in enumerate(rr_)]
    f.add('<polyline points="' + ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts) +
          f'" fill="none" stroke="{PH_COL[j]}" stroke-width="3" stroke-linejoin="round"/>')
for v in (0.5, 0.85, 1.0):
    f.line(rx0 + v / 1.4 * RW, ry0, rx0 + v / 1.4 * RW, ry0 + RH, stroke='#d5dbe2', sw=2.5, dash='5 4')
lab(rx0 + RW / 2, ry0 + RH + 30, m('r', MT) + sub(it('k')) + ' → 1→16→3', anchor='middle', fill=MUTED)
my = ry0 + RH + 46
mb = box(rx0, my, '17→32→3', w=RW)
lab(rx0, my + BH + 34, '[' + m('μ', MT) + sub(it('k')) + ', ' + m('ν', MT) + sub(it('k')) + ', ' + m('r', MT) + sub(it('k')) + ',', fill=MUTED)
lab(rx0 + 10, my + BH + 64, 'log max(' + m('a', MT) + sub(it('k')) + '/4, 1)]', fill=MUTED)
darr(f'M{rx0 + RW / 2},{my + BH + 10} V{my + BH + 2}', head=False)
plx = rx0 + RW + 40
f.path(f'M{plx},{sy0 + 10} V{my + BH / 2}', stroke=LINE, sw=2.5, arrow=False)
for ye, xs_ in ((sy0 + 10, rx0 + RW + 33), (ry0 + RH / 2, rx0 + RW + 4), (my + BH / 2, rx0 + RW + 4)):
    darr(f'M{xs_},{ye} H{plx}', head=False)                        # the upper stub starts right of the longer formula
plus_y = ry0 + RH / 2
op(plx, plus_y, '+')
darr(f'M{plx + 17},{plus_y} H{plx + 32}')
smx = plx + 34
sm6 = box(smx, plus_y - BH / 2, 'softmax')
scx = smx + sm6[2] / 2
darr(f'M{scx},{plus_y + BH / 2 + 2} V{plus_y + BH / 2 + 22}')
pby = plus_y + BH / 2 + 80
sym(scx - 20, pby - 8, m('π', MT) + sub(it('k')), anchor='end')
for j, v in enumerate(D['pi_top']):
    f.rect(scx - 8 + j * 16, pby - max(50 * v, 1.0), 12, max(50 * v, 1.0), fill=PH_COL[j], rx=1)
f.line(scx - 12, pby, scx + 42, pby, stroke=LINE, sw=2.5)
reg('draw', scx - 12, pby - 50, scx + 42, pby + 2, label='pi bars')
dim(scx + 50, pby - 8, 'K×3')
larr(f'M{scx + 14},{pby + 4} V{pby + 18}')
cap(scx + 44, pby + 36, 'phase')
T6 = 100
ex6 = P6[0] + P6[2] - 16 - T6
assert ex6 > smx + sm6[2] + 10, (ex6, smx + sm6[2])
rimg(D['regions']['img'], ex6, R3Y + 48, T6, label='regions6')
lab(ex6 + T6 / 2, R3Y + 48 + T6 + 30, 'regions', anchor='middle')
darr(f'M{ex6 + T6 / 2},{R3Y + 48 + T6 + 40} V{R3Y + 48 + T6 + 60}')
rimg(D['phase']['img'], ex6, R3Y + 48 + T6 + 64, T6, label='phase6')
lab(ex6 + T6 / 2, R3Y + 48 + 2 * T6 + 64 + 30, 'phase', anchor='middle')
assert R3Y + 48 + 2 * T6 + 64 + 34 < R3Y + R3H

# ================================================================== ROW 4: head
R4Y, R4H = 1172, 350
P7 = (8, R4Y, 1784, R4H)
rowarrow(P5[0] + 500, R3Y + R3H, R4Y, 'regions ' + m('A', MT) + sub(it('k')) + ' → token inputs', 'K×%d → K×19' % D['growth_params']['offsets'])
rowarrow(P6[0] + 300, R3Y + R3H, R4Y, m('π', MT) + sub(it('k')) + ', phase maps', 'K×3, 3×896²')
mod(*P7, 'purp', '⑦ Concentration head', 'weigh evidence → concentrations')
TY0 = R4Y + 60
BOXY = TY0 + 174
cols = [('(i) concept maps', 20, 250), ('(ii) tokens · gated attention', 262, 612), ('(iii) rings', 622, 772),
        ('(iv) fractions', 782, 942), ('(v) global', 952, 1092), ('(vi) SEM branch', 1102, 1292)]
dims = [1024, 64, 64, 4, 128, 256]
ends = []
for t_, xa, xb in cols:
    assert tw(t_, S, bold=True) < xb - xa, t_
    f.text(xa, TY0, t_, S, weight='bold')
# (i)
xa, xb = cols[0][1], cols[0][2]
stx, sty, STS = xa + 8, TY0 + 20, 56
for k in range(3):
    f.rect(stx + (3 - k) * 8, sty + (3 - k) * 7, STS, STS, fill=[TEAL[2], '#f3e3b8', '#f7d4cf'][k], stroke=SLAB_EDGE, sw=2.5, rx=0)
rimg(D['concept']['img'], stx, sty, STS, rx=0, label='concept')
reg('draw', stx, sty, stx + STS + 24, sty + STS + 21, label='concept stack')
dim(stx + 34, sty + STS + 21 + 32, '12×224²', anchor='middle')
lab(stx - 6, sty + STS + 21 + 60, '[' + m('M', MT) + ', ' + m('d', MT) + ', ' + m('rd', MT) + ', ' + m('Φ', MT) + ']', fill=MUTED)
darr(f'M{stx + STS + 26},{sty + 30} H{stx + STS + 38}')
c1 = box(stx + STS + 40, sty + 12, '3×3→32')
c2 = box(stx + STS + 40, sty + 70, '3×3→64')
darr(f'M{c1[0] + c1[2] / 2},{c1[1] + BH + 2} V{c2[1] - 2}')
assert c1[0] + c1[2] + 4 < xb, (c1, xb)
ends.append((c2[0] + c2[2] / 2, c2[1] + BH))
# (ii)
xa, xb = cols[1][1], cols[1][2]
tk = sorted(toks, key=lambda t: -t['att'])[:8:2] + sorted(toks, key=lambda t: t['att'])[:2]
tk = sorted(tk, key=lambda t: t['cx'])
NT, PT = len(tk), 30
tx0, tyb = xa + 10, TY0 + 70
for k, t in enumerate(tk):
    cxk = tx0 + k * PT
    hgt = 6 + 32 * t['att'] / amax
    f.rect(cxk, tyb - hgt - 14, 20, hgt, fill=PURP[0], rx=2)
    f.rect(cxk - 2, tyb - 10, 24, 24, fill=lerp('#ffffff', PH_COL[argmax(t['pi'])], 0.75), stroke=PH_COL[argmax(t['pi'])], sw=2.5, rx=5)
f.line(tx0 - 6, tyb - 14, tx0 + NT * PT, tyb - 14, stroke=LINE, sw=2.5)
reg('draw', tx0 - 6, tyb - 52, tx0 + NT * PT, tyb + 14, label='tokens')
darr(f'M{tx0 + NT * PT + 2},{tyb + 2} H{tx0 + NT * PT + 14}')
tb = box(tx0 + NT * PT + 16, tyb + 2 - BH / 2, '19→64', w=tw('19→64', S) + 14)
sym(tb[0] + tb[2] + 6, tyb + 10, m('τ', MT) + sub(it('k')))
assert tb[0] + tb[2] + 36 < xb
dl = TY0 + 118
lab(tx0, dl, 'input')
dim(tx0 + 62, dl, 'K×19')
sym(tx0 + 146, dl, m('τ', MT) + sub(it('k')))
dim(tx0 + 182, dl, 'K×64')
sym(tx0 + 262, dl, m('α', MT) + sub(it('k')))
dim(tx0 + 298, dl, 'K')
sym(tx0, TY0 + 149, m('z', MT) + ' = Σ' + sub(it('k')) + ' ' + m('α', MT) + sub(it('k')) + m('τ', MT) + sub(it('k')))
dim(tx0 + 150, TY0 + 149, '64')
gy1, gy2 = TY0 + 187, TY0 + 235
gym = (gy1 + gy2) / 2
gx = xa + 4
sym(gx, gym + 9, m('τ', MT) + sub(it('k')))
gx += 26
darr(f'M{gx},{gym} H{gx + 8} V{gy1} H{gx + 18}')
darr(f'M{gx + 8},{gym} V{gy2} H{gx + 18}')
vb = box(gx + 20, gy1 - BH / 2, m('V', MT), w=32)
ub = box(gx + 20, gy2 - BH / 2, m('U', MT), w=32)
darr(f'M{vb[0] + vb[2] + 2},{gy1} H{vb[0] + vb[2] + 10}')
darr(f'M{ub[0] + ub[2] + 2},{gy2} H{ub[0] + ub[2] + 10}')
tcx = vb[0] + vb[2] + 34
op(tcx, gy1, 'tanh', r=23, size=25)
op(tcx, gy2, 'σ', r=18)
ocx = tcx + 50
darr(f'M{tcx + 23},{gy1} H{ocx - 10} V{gym - 14}', head=False)
darr(f'M{tcx + 18},{gy2} H{ocx - 10} V{gym + 14}', head=False)
op(ocx, gym, '⊙', r=14)
darr(f'M{ocx + 14},{gym} H{ocx + 24}')
wb = box(ocx + 24, gym - BH / 2, m('w', MT), w=32)
darr(f'M{wb[0] + wb[2] + 2},{gym} H{wb[0] + wb[2] + 10}')
sm7 = box(wb[0] + wb[2] + 12, gym - BH / 2, 'softmax', w=tw('softmax', S) + 12)
rx7 = sm7[0] + sm7[2] + 10
assert rx7 < xb, (rx7, xb)
darr(f'M{sm7[0] + sm7[2] + 2},{gym} H{rx7} V{TY0 + 22} H{tx0 + NT * PT + 6}')
sym(rx7 - 8, TY0 + 50, m('α', MT) + sub(it('k')), anchor='end')
ends.append((sm7[0] + sm7[2] / 2, gym + BH / 2))
# (iii)
xa, xb = cols[2][1], cols[2][2]
rcx, rcy, RR = xa + 52, TY0 + 72, 40
f.dot(rcx, rcy, RR + 8, '#ffffff', stroke='#b9c3c9', sw=2.5)
for rr, fill in [(RR, TEAL[2]), (RR * 0.85, '#ffffff'), (RR * 0.5, TEAL[2])]:
    f.dot(rcx, rcy, rr, fill)
for rr in (RR, RR * 0.85, RR * 0.5):
    f.dot(rcx, rcy, rr, 'none', stroke=TEAL[0], sw=2.5)
reg('draw', rcx - RR - 8, rcy - RR - 8, rcx + RR + 8, rcy + RR + 8, label='ring droplet')
for k, el in enumerate(EL):
    f.rect(xa + 120, TY0 + 22 + k * 14, 12, 11, fill=EL_COL[el], rx=2)
reg('draw', xa + 120, TY0 + 22, xa + 132, TY0 + 22 + 7 * 14, label='el column')
lab(xa + 126, TY0 + 22 + 7 * 14 + 26, '×7', anchor='middle', fill=MUTED)
lab(rcx, rcy + RR + 36, '4 zones', anchor='middle', fill=MUTED)
b3_ = box(xa + 20, BOXY, '29→64', w=120)
ends.append((b3_[0] + b3_[2] / 2, b3_[1] + BH))
# (iv)
xa, xb = cols[3][1], cols[3][2]
fx, fy = xa + 16, TY0 + 100
for j, v in enumerate([q / sum(D['phase_frac']) for q in D['phase_frac']]):     # shares of the three phase areas of this droplet
    f.rect(fx + j * 24, fy - max(70 * v, 1.5), 18, max(70 * v, 1.5), fill=PH_COL[j], rx=2)
f.line(fx - 4, fy, fx + 70, fy, stroke=LINE, sw=2.5)
reg('draw', fx - 4, fy - 70, fx + 70, fy + 2, label='frac bars')
lab(fx + 34, fy + 32, 'area ×3', anchor='middle', fill=MUTED)
lab(fx + 34, fy + 60, '+ log ' + m('K', MT), anchor='middle', fill=MUTED)
dim(fx + 34, fy + 90, '4', anchor='middle')
ends.append((fx + 34, fy + 96))
# (v)
xa, xb = cols[4][1], cols[4][2]
g5 = slab(xa + 14, TY0 + 64, 48, 512, D['enc4']['img'], label='layer4')
lab(xa + 40, TY0 + 124, 'layer4 ①', anchor='middle', fill=MUTED)
dim(xa + 40, TY0 + 152, '512×28²', anchor='middle')
darr(f'M{g5["right"] + 4},{TY0 + 64} H{g5["right"] + 18}')
px5 = g5['right'] + 22
for k in range(10):
    f.rect(px5, TY0 + 64 - 36 + k * 7, 12, 6, fill=lerp(BLUE[2], BLUE[0], (k * 7 % 10) / 10), rx=0)
reg('draw', px5, TY0 + 28, px5 + 12, TY0 + 98, label='pooled')
lab(px5 + 18, TY0 + 124, 'GAP', anchor='middle', fill=MUTED)
b5_ = box(xa + 12, BOXY, '512→128', w=130)
ends.append((b5_[0] + b5_[2] / 2, b5_[1] + BH))
# (vi)
xa, xb = cols[5][1], cols[5][2]
rimg(D['sem']['img'], xa + 30, TY0 + 14, 60, label='sem6')
dim(xa + 98, TY0 + 50, '3×224²')
darr(f'M{xa + 60},{TY0 + 78} V{TY0 + 96}')
b6a = box(xa + 12, TY0 + 98, 'ResNet-50', w=132)
darr(f'M{xa + 60},{TY0 + 98 + BH + 2} V{BOXY - 2}')
dim(xa + 70, TY0 + 160, '2048')
b6_ = box(xa + 12, BOXY, '2048→256', w=132)
ends.append((b6_[0] + b6_[2] / 2, b6_[1] + BH))
# concat bar with dims
BY0 = TY0 + 259
BX0, BX1 = 40, 1180
widths = [max(42 if d_ >= 10 else 30, d_ / 1540 * (BX1 - BX0)) for d_ in dims]
scale = (BX1 - BX0) / sum(widths)
widths = [w__ * scale for w__ in widths]
segx = BX0
bar_id = uid('B')
for k, (w__, (cx_, ye_)) in enumerate(zip(widths, ends)):
    f.rect(segx, BY0, w__, 26, fill=lerp(PURP[2], PURP[0], 0.1 + 0.14 * k), stroke='#ffffff', sw=2.5, rx=0)
    if segx + 10 < cx_ < segx + w__ - 10:
        f.path(f'M{cx_},{ye_ + 2} V{BY0 - 2}', stroke=LINE, sw=2.5, arrow=False)
    else:
        f.path(f'M{cx_},{ye_ + 2} L{segx + w__ / 2},{BY0 - 2}', stroke=LINE, sw=2.5, arrow=False)
    _owner[0] = bar_id
    f.text(segx + w__ / 2, BY0 + 19, str(dims[k]), S, anchor='middle', fill='#ffffff' if k > 2 else INK)
    _owner[0] = None
    segx += w__
f.rect(BX0, BY0, BX1 - BX0, 26, fill='none', stroke=SLAB_EDGE, sw=2.5, rx=0)
reg('draw', BX0, BY0, BX1, BY0 + 26, label='concat bar', id_=bar_id)
f.text(BX0 - 8, BY0 + 20, '⊕', 27, anchor='end', family=SERIF)
dim(BX1 + 8, BY0 + 19, '1540')
mx0 = BX1 + 8 + measure('1540', S, mono=True) + 14
darr(f'M{BX1 + 8 + measure("1540", S, mono=True) + 4},{BY0 + 13} H{mx0 - 2}')
MW = 168
f.poly([(mx0, BY0 - 9), (mx0 + MW, BY0 - 1), (mx0 + MW, BY0 + 27), (mx0, BY0 + 35)], '#ffffff', LINE, 2.5)
mlp_id = reg('draw', mx0, BY0 - 9, mx0 + MW, BY0 + 35, label='mlp')
_owner[0] = mlp_id
f.text(mx0 + MW / 2, BY0 + 22, '1540→256→7', S, anchor='middle')
_owner[0] = None
lab(mx0 + MW / 2, BY0 - 22, 'LN · GELU · drop 0.2', anchor='middle', fill=MUTED)
ob = box(mx0 + MW + 16, BY0 - 5, '×' + m('σ', MT) + sub(it('y')) + ' + ' + m('μ', MT) + sub(it('y')))
darr(f'M{mx0 + MW + 2},{BY0 + 13} H{ob[0] - 2}')
OX0 = ob[0] + ob[2] + 58
OX1 = P7[0] + P7[2] - 16
OY0, OY1 = R4Y + 70, R4Y + R4H - 66
darr(f'M{ob[0] + ob[2] + 2},{BY0 + 13} H{OX0 - 34} V{OY1 - 40} H{OX0 - 4}')
sp, st_ = D['conc']['salt_pred'], D['conc']['salt_true']
for v in (0, 1, 2):
    yv = OY1 - v / 2 * (OY1 - OY0)
    f.line(OX0, yv, OX1, yv, stroke='#d5d0e4', sw=2.5)
    lab(OX0 - 6, yv + 8, str(v), anchor='end', fill=MUTED)
gwb = (OX1 - OX0) / 3
for i in range(3):
    cx = OX0 + gwb * (i + .5)
    hp, ht = sp[i] / 2 * (OY1 - OY0), st_[i] / 2 * (OY1 - OY0)
    f.rect(cx - 16, OY1 - hp, 15, hp, fill=PURP[0], rx=1)
    f.rect(cx + 1, OY1 - ht, 15, ht, fill='#fff', stroke='#6b7178', sw=2.5, rx=1)
reg('draw', OX0, OY0, OX1, OY1 + 2, label='output bars')
dim(OX0, OY1 + 30, '7 → 3 salts')
f.rect(OX1 - 158, OY1 + 46, 13, 13, fill=PURP[0], rx=1); lab(OX1 - 139, OY1 + 58, 'pred')
f.rect(OX1 - 74, OY1 + 46, 13, 13, fill='#fff', stroke='#6b7178', sw=2.5, rx=1); lab(OX1 - 54, OY1 + 58, 'recipe')
reg('draw', OX1 - 158, OY1 + 46, OX1 - 145, OY1 + 59, label='sw pred')
reg('draw', OX1 - 74, OY1 + 46, OX1 - 61, OY1 + 59, label='sw true')
larr(f'M{OX0 + gwb * 1.5 - 8},{OY1 - sp[1] / 2 * (OY1 - OY0) - 4} V{OY0 - 14}')
cap(OX0 + gwb * 1.5 + 14, OY0 - 32, 'conc')
lab(OX0 - 6, OY0 - 20, 'mM', anchor='end', fill=MUTED)
assert OX1 - OX0 > 150 and OY1 + 64 < R4Y + R4H, (OX0, OX1, OY1)
# attention overlay = worked example
OV = 118
ox, oy = mx0 + 44, TY0 + 20
cid = uid('c')
f.add(f'<clipPath id="{cid}"><rect x="{ox}" y="{oy}" width="{OV}" height="{OV}" rx="4"/></clipPath>')
f.add(f'<image x="{ox}" y="{oy}" width="{OV}" height="{OV}" preserveAspectRatio="none" clip-path="url(#{cid})" href="{D["sem"]["img"]}"/>')
f.add(f'<rect x="{ox}" y="{oy}" width="{OV}" height="{OV}" rx="4" fill="#ffffff" fill-opacity="0.5"/>')
for t in sorted(toks, key=lambda t: t['att']):
    rr = 1.5 + 3 * t['att'] / amax
    f.dot(ox + t['cx'] / 448 * OV, oy + t['cy'] / 448 * OV, round(rr, 2), PH_COL[argmax(t['pi'])])
f.rect(ox, oy, OV, OV, stroke=SLAB_EDGE, sw=2.5, rx=4)
reg('img', ox, oy, ox + OV, oy + OV, label='overlay')
lab(ox + OV / 2, oy + OV + 28, m('α', MT) + sub(it('k')) + ' on ' + m('x', MT), anchor='middle')
lab(ox + OV / 2, oy + OV + 56, 'size ∝ ' + m('α', MT) + sub(it('k')), anchor='middle', fill=MUTED)
assert ox + OV + 20 < OX0 - 24 and ox > cols[-1][2] + 6, (ox, OX0)

# ================================================================== legend + training strip
LY_ = 1544
lx = 20
slab(lx, LY_ + 2, 22, 64, label='legend slab')
lab(lx + 50, LY_ + 10, 'tensor', fill=MUTED); lx += 50 + tw('tensor', S) + 22
f.rect(lx, LY_ - 14, 44, 30, fill='#ffffff', stroke=LINE, sw=2.5, rx=7)
reg('box', lx, LY_ - 14, lx + 44, LY_ + 16, label='legend box')
lab(lx + 52, LY_ + 10, 'layer', fill=MUTED); lx += 52 + tw('layer', S) + 22
darr(f'M{lx},{LY_} H{lx + 40}')
lab(lx + 48, LY_ + 10, 'data', fill=MUTED); lx += 48 + tw('data', S) + 22
larr(f'M{lx},{LY_} H{lx + 40}')
lab(lx + 48, LY_ + 10, 'loss, training only', fill=MUTED); lx += 48 + tw('loss, training only', S) + 22
dim(lx, LY_ + 9, 'C×H×W'); lx += measure('C×H×W', S, mono=True) + 8
lab(lx, LY_ + 10, 'shape', fill=MUTED); lx += tw('shape', S) + 26
for el in EL:
    f.rect(lx, LY_ - 10, 14, 20, fill=EL_COL[el], rx=2)
    reg('draw', lx, LY_ - 10, lx + 14, LY_ + 10, label='sw ' + el)
    f.text(lx + 22, LY_ + 9, el, S, fill=EL_COL[el], weight='bold')
    lx += 22 + tw(el, S, bold=True) + 12
lx += 10
for j in range(3):
    f.dot(lx + 6, LY_, 6, PH_COL[j])
    reg('draw', lx, LY_ - 6, lx + 12, LY_ + 6, label='dot ' + PH_NAMES[j])
    f.text(lx + 22, LY_ + 9, PH_NAMES[j], S, fill=PH_TXT[j], weight='bold')
    lx += 22 + tw(PH_NAMES[j], S, bold=True) + 14
assert lx < 1784, lx
tr = 'training: AdamW · cosine · 60 ep · EMA 0.99 · 9 weighted losses ' + it('ℒ') + ' = Σ' + sub(it('λ')) + sub(it('i')) + it('ℒ') + sub(it('i')) + ' · single model 49.0 M params (7-run ensemble 342.8 M)'
f.text(20, LY_ + 44, tr, S, fill=MUTED, raw=True)
assert LY_ + 48 < H

# ================================================================== overlap check
MARGIN = 6


def hit(a, b, mg):
    return not (a['x1'] + mg <= b['x0'] or b['x1'] + mg <= a['x0'] or a['y1'] + mg <= b['y0'] or b['y1'] + mg <= a['y0'])


viol = []
texts = [e for e in ELEMS if e['kind'] == 'text']
for t in texts:
    for e in ELEMS:
        if e is t or e['id'] == t['owner']:
            continue
        if e['kind'] == 'text' and e['owner'] is not None and e['owner'] == t['owner']:
            continue
        if hit(t, e, 3 if e['kind'] == 'text' else MARGIN):
            key = tuple(sorted([t['id'], e['id']]))
            if key not in {v[0] for v in viol}:
                viol.append((key, f"text '{t['label']}' ({t['x0']:.0f},{t['y0']:.0f}) vs {e['kind']} '{e['label']}' ({e['x0']:.0f},{e['y0']:.0f})"))
for t in texts:
    if t['x0'] < 6 or t['x1'] > W - 6 or t['y1'] > H - 2:
        viol.append(((t['id'],), f"text '{t['label']}' leaves the page ({t['x0']:.0f}..{t['x1']:.0f})"))
for _, v in viol:
    print('OVERLAP:', v)
print(f'{len(texts)} texts, {len(ELEMS)} elements, {len(viol)} violations')
assert not viol, 'overlaps remain'

f.save(os.path.join(os.environ.get('OUT_DIR') or os.path.join(HERE, '..', '..', '..', 'manuscript_rev', 'figures'), 'fig_architecture_paper_v4'), png_width=2126)
print('ok')
