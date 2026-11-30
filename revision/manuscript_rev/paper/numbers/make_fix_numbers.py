#!/usr/bin/env python
"""Additional macros used by the revised manuscript that numbers_rev.tex does not provide. Writes ms_rev/numbers_fix.tex.

Result numbers are read from result files; the annotation-record counts are copied from draft/annotation_facts.md (audit of
the annotation logs, section given for each) because no result file holds them.
usage: python3 make_fix_numbers.py --ms_rev <ms_rev> --rev_eval <results/rev_eval> --rev_extra <results/rev_eval_extra>
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--ms_rev', required=True)
ap.add_argument('--rev_eval', required=True)
ap.add_argument('--rev_extra', required=True)
a = ap.parse_args()
M = Path(a.ms_rev)
dup = json.loads((M / 'analysis/dup_sensitivity.json').read_text())
ens = json.loads((M / 'analysis/ens_boot_check.json').read_text())
cry = json.loads((Path(a.rev_eval) / 'crystal.json').read_text())
ivj = json.loads((Path(a.rev_extra) / 'interventions.json').read_text())


def tx(s):
    return s.replace('-', '$-$')


def ci(d):
    return tx(f'{d["delta"]:+.3f} [{d["ci95"][0]:.3f}, {d["ci95"][1]:.3f}]')


out = []


def mac(name, value, src):
    out.append(f'\\newcommand{{\\{name}}}{{{value}}}   % {src}')


r = dup['splits']['recipe']['rows']
s = dup['splits']['session']['rows']
src = 'analysis/dup_sensitivity.json'
mac('FixDupRecN', r['without all droplets with identical files']['n_test'], src)
mac('FixDupRecD', ci(r['without all droplets with identical files']['diff']['R2_mean3']), src)
mac('FixDupPairD', ci(r['without the pair sharing all EDS maps']['diff']['R2_mean3']), src)
mac('FixDupDayN', s['without all droplets with identical files']['n_test'], src)
mac('FixDupDayD', ci(s['without all droplets with identical files']['diff']['R2_mean3']), src)
don = dup['donors_other_table']['R5']
mac('FixDonPairs', f'{don["other_table_pairs"]:,}'.replace(',', '{,}'), src + ': donors, R5, other table')
mac('FixDonSameDay', don['same_day'], src)

sw = ens['Swin-T, 7-run ensemble']
lows = sw['seeds1to20_lower']
src = 'analysis/ens_boot_check.json (post hoc check of the bootstrap random stream)'
mac('FixEnsSwinLoMin', tx(f'{min(lows):.4f}'), src)
mac('FixEnsSwinLoMax', tx(f'{max(lows):.4f}'), src)
mac('FixEnsSwinNBelow', sum(x <= 0 for x in lows), src)
others = [v for k, v in ens.items() if k.endswith('ensemble') and not k.startswith('Swin')]
mac('FixEnsOtherLoMin', tx(f'{min(min(v["seeds1to20_lower"]) for v in others):.3f}'), src)

r1, r2 = cry['review_round1'], cry['review']
mac('FixCrysAIPresentedTwo', r2['ai_total'] - r1['added'], 'rev_eval/crystal.json: review.ai_total - review_round1.added')
mac('FixCrysNewSecond', r2['ai_total'] - r1['outlines'], 'rev_eval/crystal.json: review.ai_total - review_round1.outlines')

x = [r for r in ivj['swap']['main_recipe']['rows'] if r['condition'] == 'X_full' and r['set'] == 'R5' and r['donor_table'] == 'other']
assert len(x) == 1
mac('FixSwFullOtherNa', f"{x[0]['salts']['NaHCO3']['tau']['value']:.3f}", 'rev_eval_extra/interventions.json: swap.main_recipe, X_full, R5, other table, NaHCO3 tau')

AF = 'draft/annotation_facts.md'
for name, value, sec in [
        ('FixCrysCertFirst', 161, '1.9: main windows, certain, >=20 px, from the first AI pass'),
        ('FixCrysCertSecond', 251, '1.9: same, from the second AI pass'),
        ('FixCrysCertAuthor', 3, '1.9: same, added by the author'),
        ('FixCrysUncertainMain', 163, '1.9: main windows, uncertain particles'),
        ('FixCrysSecondTotal', 480, '1.9: outlines of the final reference from the second AI pass'),
        ('FixCrysCutWindows', 6, '1.4: main windows with at least one cut-off pass'),
        ('FixCrysCutBoth', 3, '1.4: main windows with both passes cut off'),
        ('FixMaskTrusted', 491, '2.1: droplets whose old EDS mask was used as a label, round 1'),
        ('FixMaskTrustedTwo', 478, '2.1: same, round 2'),
        ('FixDrefTracedSep', 17, '3.2: droplets traced by separate instances'),
        ('FixDrefRechecked', 16, '3.2: droplets examined by a second instance'),
        ('FixDrefRedrawn', 12, '3.2: of those, redrawn'),
        ('FixDrefCoord', 33, '3.2: droplets traced by the coordinating instance'),
        ('FixDrefExtended', 10, '3.2: outlines extended to dark deposit chains'),
        ('FixTimerRoneMain', 35, '1.6: page timers, first review, seconds over the 16 main windows'),
        ('FixTimerRtwoMain', 185, '1.9 table: page timers, second review, seconds over the 16 main windows'),
        ('FixTimerRtwoOne', 150, '1.8: second review, seconds on window A01')]:
    mac(name, value, f'{AF} section {sec}')


# ---- second editing round (post hoc re-analyses and corrections)
sec = json.loads((Path(a.rev_eval) / 'secondary.json').read_text())['splits']['recipe']
res = json.loads((Path(a.rev_extra) / 'resolution.json').read_text())
lv = json.loads((Path(a.rev_extra) / 'levels.json').read_text())['splits']['recipe']['objects']
cost = json.loads((Path(a.rev_extra) / 'cost_rev.json').read_text())
der = json.loads((M / 'numbers/derived.json').read_text())
w = json.loads((M / 'analysis/within_day_hardness.json').read_text())
ph = json.loads((M / 'analysis/crystal_posthoc.json').read_text())
f3 = lambda x: tx(f'{x:.3f}')
f2 = lambda x: tx(f'{x:.2f}')
pct = lambda x: f'{100 * x:.0f}\\%'
src = 'analysis/within_day_hardness.json (post hoc)'
mac('FixWDTwoN', w['n_two'], src); mac('FixWDOneN', w['n_all'] - w['n_two'], src)
mac('FixWDShareNineteen', pct(w['share_of_within_day_variation']['2021-08-19']), src)
for tag, key in (('Ours', 'Ours (single model)'), ('Ens', 'Ours, 7-run ensemble'), ('Swin', 'Swin-T'), ('Eff', 'EfficientNetV2-S')):
    mac(f'FixWD{tag}R', f2(w['models'][key]['R2_two']), src)
    mac(f'FixWD{tag}MAE', f3(w['models'][key]['MAE_two']), src)
for tag, day in (('Sixteen', '2021-08-16'), ('Nineteen', '2021-08-19'), ('Twentythree', '2021-08-23')):
    mac(f'FixWDOursR{tag}', f2(w['models']['Ours (single model)']['by_day'][day]['R2']), src)
    mac(f'FixWDOursMAE{tag}', f3(w['models']['Ours (single model)']['by_day'][day]['MAE']), src)
    mac(f'FixWDDayMAE{tag}', f3(w['day_predictor']['by_day'][day]['MAE']), src)
mac('FixWDDayR', f2(w['day_predictor']['R2_two']), src); mac('FixWDDayMAE', f3(w['day_predictor']['MAE_two']), src)
h = w['hardness']
mac('FixHardVeryShare', pct(h['always_very_hard_accuracy']), src)
mac('FixHardMeanMAE', f"{h['mean_predictor_MAE']:.0f}", src)

src = 'rev_eval_extra/resolution.json: concentration'
o = lv['C0']['R2']
mac('FixCzeroThree', f3(sum(o.values()) / 3), 'rev_eval_extra/levels.json: splits.recipe.objects.C0.R2 (mean of the three salts)')
mac('FixCzeroCa', f3(o['CaCl2']), 'rev_eval_extra/levels.json: C0'); mac('FixCzeroNa', f3(o['NaHCO3']), 'rev_eval_extra/levels.json: C0'); mac('FixCzeroMg', f3(o['MgSO4']), 'rev_eval_extra/levels.json: C0')
mac('FixCzeroCaMg', f3((o['CaCl2'] + o['MgSO4']) / 2), 'rev_eval_extra/levels.json: C0')
mac('FixSwinCaMg', f3(sec['Swin-T']['mean']['R2_CaMg']), 'rev_eval/secondary.json: Swin-T R2_CaMg')

def vmf(label, metric):
    d = sec[label]['ours_minus_this'][metric]
    return tx(f"{-d['delta']:+.3f} [{-d['ci95'][1]:.3f}, {-d['ci95'][0]:.3f}]")
src = 'rev_eval/secondary.json: variant minus full, recipe split, CaCl2 R2'
for tag, lab in (('Disk', 'Fixed disks'), ('Iter', 'One growth round'), ('Cell', 'Cellpose seeds'), ('Pool', 'Mean pooling')):
    mac(f'FixAbl{tag}Ca', vmf(lab, 'R2_CaCl2'), src)
v = [x for x in der.values() if isinstance(x, dict) and x.get('definition', '').startswith('step metric r_in4') and 'abl_conconly_init' in x.get('definition', '')]
assert len(v) == 1, v
mac('FixAblConcInitMapRin', f2(v[0]['value']), 'numbers/derived.json: ' + v[0]['definition'])

tot = [r['params']['total'] / 1e6 for r in cost['timing'] if r['key'].startswith('base_') and r['key'].endswith('_single')]
assert len(tot) == 11
mac('FixBaseParams', f'{min(tot):.1f}--{max(tot):.1f}', 'rev_eval_extra/cost_rev.json: baselines, parameters (M)')
rc = lv['ours']['recalibration']
for tag, m in (('None', 'none'), ('Linear', 'linear'), ('Iso', 'isotonic')):
    mac(f'FixRecalCa{tag}', f2(rc[m]['CaCl2']['bias_2mM']), 'rev_eval_extra/levels.json: recalibration, CaCl2 bias at 2 mM')

src = 'analysis/crystal_posthoc.json (post hoc)'
mac('FixCrysAfiveN', ph['A05_certain'], src)
g = ph['groups']
for tag, key in (('NoAfive', 'without_A05'), ('Rim', 'rim'), ('Int', 'interior')):
    for size, st in (('All', 'all'), ('Lg', 'large')):
        d = g[key]['detection'][st]
        for who, k in (('Model', 'model'), ('Zfour', 'eds_z4'), ('Zthree', 'eds_z3')):
            mac(f'FixCrys{tag}{size}{who}', pct(d[k]['value']), src)
        mac(f'FixCrys{tag}{size}N', d['model']['n_particles'], src)
for who, k in (('Model', 'model'), ('Zfour', 'eds_z4'), ('Zthree', 'eds_z3')):
    mac(f'FixCrysWin{who}', pct(ph['window_mean']['all'][k]['value']), src)


tr = json.loads((Path(a.rev_extra) / 'tradeoff.json').read_text())['splits']
def neg(split, k, m):
    d = tr[split]['differences'][k]['accuracy'][m]
    return tx(f"{-d['delta']:+.3f} [{-d['ci95'][1]:.3f}, {-d['ci95'][0]:.3f}]")
src = 'rev_eval_extra/tradeoff.json: differences, sign reversed (variant minus reference, runs 0-2)'
mac('FixTradeBypRec', neg('recipe', 0, 'R2_mean3'), src); mac('FixTradeBypRecMg', neg('recipe', 0, 'R2_MgSO4'), src)
mac('FixTradeBypDay', neg('session', 0, 'R2_mean3'), src)
mac('FixTradeCutRec', neg('recipe', 1, 'R2_mean3'), src); mac('FixTradeCutRecMg', neg('recipe', 1, 'R2_MgSO4'), src)
mac('FixTradeCutDay', neg('session', 1, 'R2_mean3'), src); mac('FixTradeCutDayMg', neg('session', 1, 'R2_MgSO4'), src); mac('FixTradeCutDayNa', neg('session', 1, 'R2_NaHCO3'), src)
mac('FixTradeStepRec', neg('recipe', 2, 'R2_mean3'), src); mac('FixTradeStepDay', neg('session', 2, 'R2_mean3'), src)

# a range with equal ends (printed once)
import re
txt = (M / 'numbers_rev.tex').read_text()
v = re.search(r'\\newcommand\{\\DiscEnrichRecOtherCl\}\{([0-9.]+)--([0-9.]+)\}', txt)
assert v and v.group(1) == v.group(2), v
mac('FixEnrichRecOtherCl', v.group(1), 'numbers_rev.tex: DiscEnrichRecOtherCl (both ends of the range are equal)')

head = '% generated by numbers/make_fix_numbers.py -- do not edit\n'
(M / 'numbers_fix.tex').write_text(head + '\n'.join(out) + '\n')
print(len(out), 'macros')
