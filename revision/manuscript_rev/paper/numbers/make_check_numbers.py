#!/usr/bin/env python3
"""Macros and tables of the check on particles annotated by one author. Reads only files in ms_rev/analysis/author_check/
(result files of the three evaluation runs, the merged click export, the provenance record, the three click logs) and writes
ms_rev/numbers_check.tex, tables/tab_s_check.tex and tables/tab_s_check_windows.tex.
usage: python3 -I make_check_numbers.py <ms_rev>
"""
import json
import math
import sys
from datetime import datetime
from pathlib import Path

M = Path(sys.argv[1]).resolve()
A = M / 'analysis/author_check'
au = json.loads((A / 'crystal_manualB_author.json').read_text())
co = json.loads((A / 'crystal_manualB_completed.json').read_text())
ad = json.loads((A / 'crystal_manualB_added.json').read_text())
pr = json.loads((A / 'b_provenance.json').read_text())
ex = json.loads((A / 'b_author.json').read_text())
LOGS = ['click_log_first.jsonl', 'click_log_B09.jsonl', 'click_log_B10_B13.jsonl']
G = dict(model=[f'model_s{s}' for s in range(5)], eds_z3=['eds_z3'], eds_z4=['eds_z4'], eds_z5=['eds_z5'])
FIRST = ['B01', 'B02', 'B03', 'B05']
WINS = list(au['windows'])
assert WINS == FIRST + ['B09', 'B10', 'B11', 'B12', 'B13'] and au['set'] == 'author' and co['set'] == 'completed' and ad['set'] == 'added'


def diam(p):
    a = sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))
    return 2 * math.sqrt(abs(a) / 2 / math.pi)


def det(res, wins, uncertain=False, phase=None, drop=()):
    """-> {group: (mean number detected over the sources of the group, number of reference particles)}, per particle."""
    out = {}
    for g, srcs in G.items():
        counts, den = [], 0
        for s in srcs:
            n = d = 0
            for w in wins:
                v = res['windows'][w]
                for j, r in enumerate(v['refs']):
                    if (w, j) in drop or (r['uncertain'] and not uncertain) or (phase and r['phase'] != phase):
                        continue
                    d += 1
                    n += int(v['pred'][s]['det'][j])
            counts.append(n)
            den = d
        out[g] = (sum(counts) / len(counts), den)
    return out


def rate(x):
    return 'n/a' if not x[1] else f'{x[0] / x[1]:.2f}'


def cell(g, x):
    if not x[1]:
        return '--'
    n = f'{x[0]:.1f}' if g == 'model' else f'{x[0]:.0f}'
    return f'{rate(x)} ({n})'


# ---- cross-check against the tables stored by the evaluation script
for res, unc, name in ((au, False, 'certain particles'), (au, True, 'including uncertain'), (co, True, 'including uncertain'), (ad, True, 'including uncertain')):
    mine = det(res, WINS, unc)
    for g in G:
        stored = res['tables'][name]['pooled'][g]['detection, large']['value']
        assert abs(mine[g][0] / mine[g][1] - stored) < 1e-12, (res['set'], name, g)

all_ = det(au, WINS)
phases = {p: det(au, WINS, phase=p) for p in ('gypsum', 'halite', 'other')}
assert sum(phases[p]['model'][1] for p in phases) == all_['model'][1]
large13 = [i for i in ex['windows']['B13']['items'] if diam(i['poly']) >= 40]
dup = [n for n, i in enumerate(large13) if i['id'] == 'B13-3']
assert len(dup) == 1 and len(large13) == len(au['windows']['B13']['refs'])
nodup = det(au, WINS, drop={('B13', dup[0])})
rim = [w for w in WINS if au['windows'][w]['kind'] == 'rim']
inside = [w for w in WINS if au['windows'][w]['kind'] == 'interior']
assert len(rim) + len(inside) == len(WINS)
drim, dint = det(au, rim), det(au, inside)
comp = det(co, WINS, True)
comp_certain = det(co, WINS, False)
assert comp_certain == all_, 'the certain particles of the completed set must be those of the author set'
added = det(ad, WINS, True)


def stored(res, metric, g, name='certain particles'):
    return res['tables'][name]['pooled'][g][metric]['value']


seconds, prompts = 0.0, 0
for f in LOGS:
    rows = [json.loads(l) for l in (A / f).read_text().split('\n') if l.strip()]
    t = sorted(datetime.fromisoformat(r['t'].replace('Z', '+00:00')) for r in rows if r['event'] == 'prompt')
    seconds += (t[-1] - t[0]).total_seconds()
    prompts += len(t)
items = [i for w in WINS for i in ex['windows'][w]['items']]
assert all(i['source'] == 'click' and not i['uncertain'] and i['tool']['option'] == 0 and i['tool']['switched'] == 0 for i in items)
assert len(items) == pr['total']['author_export']['outlines'] and all_['model'][1] == pr['total']['author_export']['large_certain']
hand = pr['author_exports'][0]['blank_hand_page']['windows']
old = pr['author_exports'][0]['old_blank_page']['windows']
assert all(v['outlines'] == 0 for v in hand.values()) and all(v['outlines'] == 0 and v['seconds'] == 0 for v in old.values())
hand_sec = {w: v['seconds'] for w, v in hand.items() if v['seconds']}
assert len(hand_sec) == 1
nested = {w: p for w in WINS for p in pr['windows'][w]['overlapping_in_author_export']}
big_pair = nested['B13']
assert sorted(nested) == ['B01', 'B13'] and min(big_pair['a_diameter'], big_pair['b_diameter']) >= 40 and nested['B01']['a_diameter'] < 40
assert not any(pr['windows'][w]['reviewed'] for w in WINS)

mac = []


def m(name, value, src):
    mac.append(f'\\newcommand{{\\Chk{name}}}{{{value}}}   % {src}')


src = 'analysis/author_check/crystal_manualB_author.json'
m('Nwin', len(WINS), src)
m('Nfirst', len(FIRST), src)
m('Nfurther', len(WINS) - len(FIRST), src)
m('Noutline', len(items), 'b_author.json')
m('Nsmall', len(items) - all_['model'][1], 'b_author.json')
m('Nlarge', all_['model'][1], src)
m('ModelDet', rate(all_['model']), src)
m('ModelN', f'{all_["model"][0]:.1f}', src)
for g, name in (('eds_z3', 'Zthree'), ('eds_z4', 'Zfour'), ('eds_z5', 'Zfive')):
    m(f'{name}Det', rate(all_[g]), src)
    m(f'{name}N', f'{all_[g][0]:.0f}', src)
m('ModelMatch', f'{stored(au, "matched at IoU 0.3, large", "model"):.2f}', src)
m('ZfourMatch', f'{stored(au, "matched at IoU 0.3, large", "eds_z4"):.2f}', src)
m('ZthreeMatch', f'{stored(au, "matched at IoU 0.3, large", "eds_z3"):.2f}', src)
m('OtherN', phases['other']['model'][1], src)
assert phases['other']['model'][0] == 0 and all(phases['other'][g][0] == 0 for g in G), 'text says neither detected any particle without phase signature'
m('NoDupN', nodup['model'][1], src)
m('NoDupModel', rate(nodup['model']), src)
m('NoDupZfour', rate(nodup['eds_z4']), src)
m('RimN', drim['model'][1], src)
m('RimModel', rate(drim['model']), src)
m('RimZfour', rate(drim['eds_z4']), src)
m('IntN', dint['model'][1], src)
m('IntModel', rate(dint['model']), src)
m('IntZfour', rate(dint['eds_z4']), src)
m('CompN', comp['model'][1], 'crystal_manualB_completed.json')
m('CompModel', rate(comp['model']), 'crystal_manualB_completed.json')
m('CompZfour', rate(comp['eds_z4']), 'crystal_manualB_completed.json')
m('AddAll', pr['total']['ai-added']['outlines'], 'b_provenance.json')
m('AddLarge', pr['total']['ai-added']['large'], 'b_provenance.json')
assert pr['total']['ai-added']['large_certain'] == 0 and added['model'][1] == pr['total']['ai-added']['large'] and all(added[g][0] == 0 for g in G)
m('ClickMin', f'{seconds / 60:.0f}', 'click logs: first to last request, summed over the three sessions')
m('Prompts', prompts, 'click logs')
page_sec = sum(v['seconds'] for v in ex['windows'].values())
assert len(ex['windows']) == 9 and page_sec == 940
m('PageMin', f'{page_sec / 60:.0f}', 'b_author.json: page timer, all nine windows')
m('HandSec', list(hand_sec.values())[0], 'b_provenance.json: blank_hand_page')
m('NestSmall', f'{min(big_pair["a_diameter"], big_pair["b_diameter"]):.0f}', 'b_provenance.json')
m('NestBig', f'{max(big_pair["a_diameter"], big_pair["b_diameter"]):.0f}', 'b_provenance.json')
(M / 'numbers_check.tex').write_text('% generated by numbers/make_check_numbers.py -- do not edit\n' + '\n'.join(mac) + '\n')

# ---- pooled table
head = ['% generated by numbers/make_check_numbers.py -- do not edit', '% source: analysis/author_check/crystal_manualB_*.json']
L = head + [r'\begin{tabular}{@{}lrcccc@{}}', r'\toprule',
            r' & & Model & \multicolumn{3}{c}{EDS hot spots (reference threshold)}\\', r'\cmidrule(l){4-6}',
            r'Measure & particles & (mean of 5 runs) & $z{=}3$ & $z{=}4$ & $z{=}5$\\', r'\midrule',
            r'\multicolumn{6}{@{}l}{\emph{Particles annotated by the author (all marked certain)}}\\']


def pooled_row(res, table, metric, label, n_particles):
    cells = []
    for g in G:
        e = res['tables'][table]['pooled'][g][metric]
        v = f'{e["value"]:.2f}'
        if metric.startswith('matched'):
            k = sum(e['numerator']) / len(e['numerator'])
            v += f' ({k:.1f})' if g == 'model' else f' ({k:.0f})'
        cells.append(v)
    return f'{label} & {n_particles if n_particles is not None else ""} & ' + ' & '.join(cells) + r'\\'


def row(label, d):
    return f'{label} & {d["model"][1]} & ' + ' & '.join(cell(g, d[g]) for g in G) + r'\\'


L.append(row('Detected, large ($\\geq 40$ px)', all_))
for p, lab in (('gypsum', 'gypsum-like'), ('halite', 'halite-like'), ('other', 'other')):
    L.append(row(f'Detected, large {lab}', phases[p]))
for metric, lab in (('matched at IoU 0.3, large', 'Matched at IoU $\\geq 0.3$'), ('mean IoU of matched pairs, large', 'Mean IoU of matched pairs')):
    cells = []
    for g in G:
        e = au['tables']['certain particles']['pooled'][g][metric]
        v = f'{e["value"]:.2f}'
        if metric.startswith('matched'):
            n = sum(e['numerator']) / len(e['numerator'])
            v += f' ({n:.1f})' if g == 'model' else f' ({n:.0f})'
        cells.append(v)
    L.append(f'{lab} & {all_["model"][1] if metric.startswith("matched") else ""} & ' + ' & '.join(cells) + r'\\')
L += [r'\midrule', r'\multicolumn{6}{@{}l}{\emph{With the outlines added by the AI search (not verified by the author)}}\\',
      row('Detected, large, including uncertain', comp), row('Detected, large additions only (all uncertain)', added),
      pooled_row(co, 'including uncertain', 'matched at IoU 0.3, large', 'Matched at IoU $\\geq 0.3$, including uncertain', comp['model'][1]),
      pooled_row(co, 'including uncertain', 'mean IoU of matched pairs, large', 'Mean IoU of matched pairs, including uncertain', None),
      r'\midrule', r'\multicolumn{6}{@{}l}{\emph{Post hoc, particles annotated by the author}}\\',
      row(f'Without the nested outline of {min(big_pair["a_diameter"], big_pair["b_diameter"]):.0f} px', nodup),
      row(f'Rim windows ({len(rim)})', drim), row(f'Interior windows ({len(inside)})', dint),
      r'\bottomrule',
      r'\multicolumn{6}{@{}p{0.60\textwidth}@{}}{\footnotesize Fraction detected, with the number of detected (or matched) particles in brackets (model: mean over five runs). '
      r'A particle is detected when predicted regions, or hot spots, cover at least 25\% of it. Particles annotated by one author by clicking; outlines generated by '
      r'Segment Anything from these clicks and accepted by the author. Overlap values depend on that tool. Precision is not defined; no interval is given.}',
      r'\end{tabular}']
(M / 'tables/tab_s_check.tex').write_text('\n'.join(L) + '\n')

# ---- per-window table
L = head + [r'\begin{tabular}{@{}llrrcccccr@{}}', r'\toprule',
            r' & & \multicolumn{2}{c}{Author outlines} & \multicolumn{4}{c}{Detected of the large ones} & \multicolumn{2}{c}{AI additions}\\',
            r'\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(l){9-10}',
            r'Window & position & all & $\geq 40$ px & model & $z{=}3$ & $z{=}4$ & $z{=}5$ & all & $\geq 40$ px\\', r'\midrule']
for w in WINS:
    if w == 'B09':
        L.append(r'\addlinespace')
    d = det(au, [w])
    n = len(au['windows'][w]['refs'])
    cells = []
    for g in G:
        cells.append('--' if not n else (f'{d[g][0]:.1f}' if g == 'model' else f'{d[g][0]:.0f}'))
    p = pr['windows'][w]
    assert p['author_export_large'] == n
    L.append(f'{w} & {au["windows"][w]["kind"]} & {p["author_export_outlines"]} & {n} & ' + ' & '.join(cells)
             + f' & {p["ai-added"]["outlines"]} & {p["ai-added"]["large"]}' + r'\\')
t = pr['total']
L += [r'\midrule', f'All & & {t["author_export"]["outlines"]} & {t["author_export"]["large"]} & {all_["model"][0]:.1f} & {all_["eds_z3"][0]:.0f} & '
                   f'{all_["eds_z4"][0]:.0f} & {all_["eds_z5"][0]:.0f} & {t["ai-added"]["outlines"]} & {t["ai-added"]["large"]}' + r'\\',
      r'\bottomrule',
      r'\multicolumn{10}{@{}p{0.50\textwidth}@{}}{\footnotesize B01, B02, B03 and B05 are spare windows of the original draw; B09--B13 were drawn afterwards by continuing the same seeded procedure. '
      r'Large: equivalent diameter of at least 40 native pixels. AI additions: outlines of at least 20 pixels added by the search for further particles; those of at least 40 pixels are marked uncertain.}',
      r'\end{tabular}']
(M / 'tables/tab_s_check_windows.tex').write_text('\n'.join(L) + '\n')

# ---- matching window by window (author set)
L = head + [r'\begin{tabular}{@{}lr cccc cccc@{}}', r'\toprule',
            r' & & \multicolumn{4}{c}{Matched at IoU $\geq 0.3$} & \multicolumn{4}{c}{Mean IoU of matched pairs}\\',
            r'\cmidrule(lr){3-6}\cmidrule(l){7-10}',
            r'Window & $\geq 40$ px & model & $z{=}3$ & $z{=}4$ & $z{=}5$ & model & $z{=}3$ & $z{=}4$ & $z{=}5$\\', r'\midrule']
for w in WINS:
    if w == 'B09':
        L.append(r'\addlinespace')
    n = len(au['windows'][w]['refs'])
    cells = []
    for metric in ('matched at IoU 0.3, large', 'mean IoU of matched pairs, large'):
        for g in G:
            e = au['tables']['certain particles']['windows'][w][g][metric]
            if metric.startswith('matched'):
                k = sum(e['numerator']) / len(e['numerator'])
                cells.append('--' if not n else (f'{k:.1f}' if g == 'model' else f'{k:.0f}'))
            else:
                v = e['value']
                cells.append('--' if v is None or v != v else f'{v:.2f}')
    L.append(f'{w} & {n} & ' + ' & '.join(cells) + r'\\')
L += [r'\bottomrule',
      r'\multicolumn{10}{@{}p{0.53\textwidth}@{}}{\footnotesize Number of the large particles matched one to one at IoU 0.3 or more, and the mean IoU of the matched pairs. '
      r'A dash means no reference particle, or, for the mean IoU, no matched pair (model: in at least one of the five runs). Both depend on the tool that drew the outlines. '
      r'Results by phase and window, and those with the AI additions, are in the result files.}',
      r'\end{tabular}']
(M / 'tables/tab_s_check_matching.tex').write_text('\n'.join(L) + '\n')
print(len(mac), 'macros; rim', rim, 'interior', inside)
for line in mac:
    print(line.split('   %')[0])
