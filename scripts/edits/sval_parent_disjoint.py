"""Change of the non-Yb force RMSE on the parent-disjoint part of S_val (frames whose OMat24 parent is in none
of S_edit train/val/test; 124 of 246 frames), edit minus parent, meV/A, per run. Same quantity as
`rise_nonYb_parent_disjoint_meV_A` of scripts/edits_initial_analyse.py (reproduced for the frozen E_emb: -107.28).
Parents of the S_val frames come from results/edits/prep/edit_mpa/S_val_aligned.extxyz; the five frames absent from
that file take the parent from their sid. The three earlier seeds of E_emb and E_elem are read from results/edits_initial.
Reverse edits are skipped (their labels are of the other convention). Output: results/edits/sval_parent_disjoint.json.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/sval_parent_disjoint.py
"""
import csv, json, numpy as np, glob, re, os
from ase.io import read
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
par = {r['parent_id'] for r in csv.DictReader(open('data/processed/selections/S_edit_split.csv'))}
sv = {str(a.info['sid']): str(a.info['parent_id']) for a in read('results/edits/prep/edit_mpa/S_val_aligned.extxyz', ':')}
for s, p in list(sv.items())[:5]:
    assert s.startswith(p + '_')


def parent(i):
    return sv.get(i) or re.match(r'(.*?_spg\d+)_', i).group(1)


def rmse(pred, lab, m):
    d = (pred['forces'] - lab['forces'])[m]
    return 1000 * np.sqrt((d ** 2).mean())


def pd_rise(edit_p, ref_p, lab):
    ids = [str(i) for i in lab['ids']]
    fm = np.array([parent(i) not in par for i in ids])
    m = np.repeat(fm, np.diff(lab['offsets'])) & (lab['Z'] != 70)
    e, r = dict(np.load(edit_p)), dict(np.load(ref_p))
    assert np.array_equal(e['ids'], lab['ids']) and np.array_equal(r['ids'], lab['ids'])
    return int(fm.sum()), rmse(e, lab, m) - rmse(r, lab, m), rmse(r, lab, m)


lab12 = dict(np.load('results/edits_initial/sp/labels/S_val.npz'))
print('keys', list(lab12.keys()))
print('check frozen E_emb', pd_rise('results/edits_initial/sp/E_emb/S_val.npz', 'results/edits_initial/sp/E_E0/S_val.npz', lab12), '(edits_initial: -107.28, base 724.07)')
out = {}
for f in sorted(glob.glob('results/edits/*/s*/sp/*/S_val.npz')):
    parts = f.replace(os.sep, '/').split('/')
    v, seed, name = parts[2], parts[3], parts[5]
    if name == 'labels' or seed.endswith('hw2') or v.startswith('R_'):
        continue
    lab = dict(np.load('/'.join(parts[:5]) + '/labels/S_val.npz'))
    if v.startswith('N_'):
        ref = 'results/edits/prep/edit_nequix/parent_sp/sp/nequix_mp_E0/S_val.npz'
    elif v.startswith('E_emb_mpa'):
        ref = 'results/edits/prep/edit_mpa/parent_sp/sp/mace_mpa_E0/S_val.npz'
    else:
        ref = 'results/edits_initial/sp/E_E0/S_val.npz'
    try:
        n, rise, base = pd_rise(f, ref, lab)
    except Exception as ex:
        print('skip', f, ex)
        continue
    out.setdefault(v, []).append((seed, round(rise, 1), n))
for s in ('20261110', '20261111'):
    try:
        d = json.load(open(f'results/edits_initial/seeds/s{s}/analysis.json'))
        for e in ('E_emb', 'E_elem'):
            out.setdefault(e, []).append(('s' + s, round(d['collateral']['S_val'][e]['rise_nonYb_parent_disjoint_meV_A'], 1), 124))
    except Exception as ex:
        print('seed', s, repr(ex))
out.setdefault('E_emb', []).append(('s20261106', -107.3, 124))
out.setdefault('E_elem', []).append(('s20261106', -181.5, 124))
json.dump(out, open('results/edits/sval_parent_disjoint.json', 'w'), indent=1)
for v, l in out.items():
    print(v, l)
