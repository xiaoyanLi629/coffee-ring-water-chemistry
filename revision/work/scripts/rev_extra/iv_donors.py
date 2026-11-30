#!/usr/bin/env python
"""Donor table of the swap experiments (protocol, 14th amendment, section 1.2). Reads split files, file lists and the
sample metadata only: no model, no prediction, no image.

usage (cwd = revision/work):
  python scripts/rev_extra/iv_donors.py --part test                                  # formal: results/rev_extra/
  python scripts/rev_extra/iv_donors.py --part val --out ../cache/_selftest_extra/iv/donors \
         [--ids_recipe ids.txt] [--ids_session ids.txt]                              # self-test on validation droplets

Writes donors_recipe.csv, donors_session.csv, donors_summary.json and original_swap_pairs.json (pairing of the first
submission's map-swap experiment: scripts/e2e_infer_all.py, test droplets in dataset order, batches of 8,
maps.roll(1, 0) inside each batch). None of the four files is overwritten with different content unless --overwrite 1
(their sha256 are recorded in the protocol before the formal run).

Random numbers: numpy default_rng([20261129, c, k]) with c = 0 (recipe split) or 1 (session split) and fold k; recipients
in sorted sample-id order, each drawing R10 first and then ST4.
  R10 : 10 recipes without replacement from the other recipes of the fold (sorted by name), 1 random droplet each, draw order kept
  R5  : the first 5 of R10 (not listed separately: set == 'R10' and order < 5)
  ST4 : recipe split only; 1 random droplet of each of the other 4 recipes of the recipient's recipe table in the fold
  SR  : all other replicates of the recipient's recipe in the fold (no random draw)
"""
import argparse
import csv
import io
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iv_common import (OUT_EXTRA, SPLIT_FILE, WORK, base_dataset, check_out_dir, fold_ids, json_text, parse_sid,       # noqa: E402
                       read_ids_file, recipe_name, sample_ids_of, sha256_file)
import numpy as np                                                                        # noqa: E402
from eval_common import SALTS, Meta                                                       # noqa: E402

SEED = 20261129
N_R10 = 10
SWAP_BATCH = 8
COLUMNS = ['split', 'part', 'fold', 'recipient', 'set', 'order', 'donor', 'recipient_recipe', 'donor_recipe', 'same_recipe', 'same_table',
           'same_NaHCO3', 'same_day', 'same_detector', 'recipient_day', 'donor_day', 'recipient_detector', 'donor_detector'] + [f'd_{s}_mM' for s in SALTS]


def draw_fold(ids, tag, fold, part):
    """-> (list of (recipient, set, order, donor), notes) for the sorted sample ids of one fold."""
    c = {'recipe': 0, 'session': 1}[tag]
    rng = np.random.default_rng([SEED, c, fold])
    ids = sorted(ids)
    by = {}
    for i in ids:
        by.setdefault(recipe_name(i), []).append(i)
    recipes = sorted(by)
    table = lambda r: r.split('_')[0]
    rows, sr_skipped, st4_short, r10_short = [], 0, 0, 0
    for rec in ids:
        rr = recipe_name(rec)
        others = [r for r in recipes if r != rr]
        n10 = min(N_R10, len(others))
        if n10 < N_R10:
            if part == 'test':
                raise SystemExit(f'ABORT: {tag} fold {fold}: only {len(others)} other recipes, R10 needs {N_R10}')
            r10_short += 1                                      # small validation parts (self-test only)
        for j, p in enumerate(rng.choice(len(others), n10, replace=False)):
            d = by[others[p]]
            rows.append((rec, 'R10', j, d[rng.integers(len(d))]))
        if tag == 'recipe':
            same = [r for r in others if table(r) == table(rr)]
            if len(same) != 4:
                if part == 'test':
                    raise SystemExit(f'ABORT: {tag} fold {fold}: {len(same)} other recipes of table {table(rr)}, ST4 needs exactly 4')
                st4_short += 1                                  # validation folds are not stratified by table (self-test only)
            for j, r in enumerate(same[:4]):
                d = by[r]
                rows.append((rec, 'ST4', j, d[rng.integers(len(d))]))
        reps = [i for i in by[rr] if i != rec]
        if not reps:
            sr_skipped += 1
        for j, d in enumerate(reps):
            rows.append((rec, 'SR', j, d))
    return rows, dict(n_recipients=len(ids), n_recipes=len(recipes), tables=sorted({table(r) for r in recipes}), sr_recipients_skipped=sr_skipped,
                      st4_recipients_with_fewer_than_4=st4_short, r10_recipients_with_fewer_than_10=r10_short)


def full_rows(rows, tag, part, fold, meta):
    out = []
    for rec, s, order, don in rows:
        a, b = meta.rows[rec], meta.rows[don]
        sa, sb = meta.salts([rec])[0], meta.salts([don])[0]
        out.append([tag, part, fold, rec, s, order, don, recipe_name(rec), recipe_name(don), int(recipe_name(rec) == recipe_name(don)),
                    int(parse_sid(rec)[0] == parse_sid(don)[0]), int(abs(sa[0] - sb[0]) < 1e-9), int(a['sem_date'] == b['sem_date']),
                    int(a['sem_signal'] == b['sem_signal']), a['sem_date'], b['sem_date'], a['sem_signal'], b['sem_signal']] +
                   [f'{sb[k] - sa[k]:.6g}' for k in range(3)])
    return out


def original_swap(part, meta):
    """pairs of the first submission's swap experiment, recomputed from the dataset order."""
    per_fold, pairs = [], []
    for fold in range(5):
        order = sample_ids_of(base_dataset(SPLIT_FILE['recipe'], fold, part))
        n = dict(fold=fold, n=len(order), same_recipe=0, same_NaHCO3=0, same_table=0, self_donor=0)
        for b0 in range(0, len(order), SWAP_BATCH):
            batch = order[b0:b0 + SWAP_BATCH]
            for j, rec in enumerate(batch):
                don = batch[j - 1]                                           # roll(1, 0): position j receives position j-1
                same_na = bool(abs(meta.salts([rec])[0][0] - meta.salts([don])[0][0]) < 1e-9)
                n['same_recipe'] += int(recipe_name(rec) == recipe_name(don)); n['same_NaHCO3'] += int(same_na)
                n['same_table'] += int(parse_sid(rec)[0] == parse_sid(don)[0]); n['self_donor'] += int(rec == don)
                pairs.append(dict(fold=fold, recipient=rec, donor=don))
        per_fold.append(n)
    total = {k: sum(f[k] for f in per_fold) for k in ('n', 'same_recipe', 'same_NaHCO3', 'same_table', 'self_donor')}
    return dict(split=SPLIT_FILE['recipe'], part=part, batch_size=SWAP_BATCH, rule='within each batch of the dataset order, droplet j receives the maps of droplet j-1 (maps.roll(1, 0))',
                total=total, per_fold=per_fold, pairs=pairs)


def write_once(path, text, overwrite):
    if path.is_file() and path.read_text() != text and not overwrite:
        raise SystemExit(f'ABORT: {path} exists with different content (the donor table is frozen once recorded); use --overwrite 1 only before the freeze')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text(text); os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', required=True, choices=['test', 'val'])
    ap.add_argument('--out', default=str(OUT_EXTRA))
    ap.add_argument('--ids_recipe', help='self-test only: file with sample ids (one per line) restricting the recipe-split folds')
    ap.add_argument('--ids_session', help='self-test only: the same for the session split')
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--meta'); ap.add_argument('--overwrite', type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    check_out_dir(out, args.part)
    if args.part == 'test' and (args.ids_recipe or args.ids_session or args.folds != [0, 1, 2, 3, 4]):
        sys.exit('ABORT: the formal donor table covers every droplet of all five folds')
    meta = Meta(args.meta)
    summary = dict(part=args.part, seed=[SEED, 'c = 0 recipe / 1 session', 'fold'], folds=args.folds, script_sha256=sha256_file(__file__),
                   metadata=str(meta.path), metadata_sha256=sha256_file(meta.path), splits={})
    for tag in ('recipe', 'session'):
        flt = read_ids_file(args.ids_recipe if tag == 'recipe' else args.ids_session)
        table, folds = [], []
        for fold in args.folds:
            ids = fold_ids(SPLIT_FILE[tag], fold, args.part, flt)
            rows, notes = draw_fold(ids, tag, fold, args.part)
            table += full_rows(rows, tag, args.part, fold, meta)
            counts = {s: sum(r[1] == s for r in rows) for s in ('R10', 'ST4', 'SR')}
            folds.append(dict(fold=fold, pairs=counts, **notes))
        buf = io.StringIO(); w = csv.writer(buf, lineterminator='\n'); w.writerow(COLUMNS); w.writerows(table)
        path = out / f'donors_{tag}.csv'
        write_once(path, buf.getvalue(), args.overwrite)
        col = {c: i for i, c in enumerate(COLUMNS)}
        frac = lambda s, c: (float(np.mean([r[col[c]] for r in table if r[col['set']] == s])) if any(r[col['set']] == s for r in table) else None)
        summary['splits'][tag] = dict(split=SPLIT_FILE[tag], split_sha256=sha256_file(WORK / SPLIT_FILE[tag]), file=path.name, sha256=sha256_file(path), n_pairs=len(table),
                                      ids_filter=bool(flt), folds=folds,
                                      share={f'{s}_{c}': frac(s, c) for s in ('R10', 'ST4', 'SR') for c in ('same_table', 'same_NaHCO3', 'same_day', 'same_detector')})
        print(f"{tag}: {len(table)} pairs, SR recipients skipped {sum(f['sr_recipients_skipped'] for f in folds)}, sha256 {summary['splits'][tag]['sha256']}")
    sw = original_swap(args.part, meta)
    write_once(out / 'original_swap_pairs.json', json_text(sw), args.overwrite)
    summary['original_swap_pairs_sha256'] = sha256_file(out / 'original_swap_pairs.json')
    write_once(out / 'donors_summary.json', json_text(summary), args.overwrite)
    t = sw['total']
    print(f"original swap pairing ({args.part} droplets): {t['n']} pairs, same recipe {t['same_recipe']}, same NaHCO3 {t['same_NaHCO3']}, same table {t['same_table']}, own maps {t['self_donor']}")
    print(f'wrote {out}/donors_recipe.csv, donors_session.csv, donors_summary.json, original_swap_pairs.json')


if __name__ == '__main__':
    main()
