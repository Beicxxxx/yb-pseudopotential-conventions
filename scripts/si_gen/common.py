"""Shared helpers for the SI table generators (paper/si/tab_*.tex).

Run from the repository root: python scripts/si_gen/gen_all.py
Every number written to a table is read from a JSON or CSV file of the repository.
"""
import csv
import json
import os
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
R28 = os.path.join(ROOT, 'results', 'edits')
R12 = os.path.join(ROOT, 'results', 'edits_initial')
SELDIR = os.path.join(ROOT, 'data', 'processed', 'edits', 'selections')
OUT = os.path.join(ROOT, 'paper', 'si')
NUMLOG = []  # (value, location, source) lines for numbers_si.md


def jload(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def csvload(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def write(name, text):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(text)


def note(location, source, value=''):
    NUMLOG.append((value, location, source))


# ---------------------------------------------------------------- formatting
def S(x, nd=3, plus=False):
    """Signed number in LaTeX math, '--' for None."""
    if x is None:
        return '--'
    s = f'{x:.{nd}f}'
    if float(s) == 0:
        return s.lstrip('-')
    if s.startswith('-'):
        return '$-' + s[1:] + '$'
    if plus:
        return '$+' + s + '$'
    return s


def F(x, nd=3):
    return S(x, nd, False)


def P(x, nd=3):
    return S(x, nd, True)


def rng_i(vals, join='--'):
    vals = [int(round(v)) for v in vals]
    lo, hi = min(vals), max(vals)
    return str(lo) if lo == hi else f'{lo}{join}{hi}'


def rng_f(vals, nd=3, plus=False, join=' to '):
    lo, hi = min(vals), max(vals)
    a, b = S(lo, nd, plus), S(hi, nd, plus)
    return a if a == b else f'{a}{join}{b}'


def mmm(vals, nd=3, plus=False):
    """mean [min, max] over runs; just the value for one run."""
    m = st.mean(vals)
    if len(vals) == 1:
        return S(m, nd, plus)
    return f'{S(m, nd, plus)} [{S(min(vals), nd, plus)}, {S(max(vals), nd, plus)}]'


def mean(vals):
    return st.mean(vals)


def tt(name):
    return '\\texttt{' + name.replace('_', '\\_') + '}'


SERIES = {
    'NaLnS2_R-3m': r'NaLnS$_2$ ($R\bar{3}m$)',
    'KLnS2_R-3m': r'KLnS$_2$ ($R\bar{3}m$)',
    'RbLnS2_R-3m': r'RbLnS$_2$ ($R\bar{3}m$)',
    'CuLnS2_Pnma': r'CuLnS$_2$ ($Pnma$)',
    'CsCu3Ln2Se5_Cmcm': r'CsCu$_3$Ln$_2$Se$_5$ ($Cmcm$)',
    'LnN_rocksalt': r'LnN (rock salt)',
    'Ln2S3_corundum': r'Ln$_2$S$_3$ ($R\bar{3}c$)',
    'LnF(AuF4)2_Pbcn': r'LnF(AuF$_4$)$_2$ ($Pbcn$)',
    'LnS_rocksalt': r'LnS (rock salt)',
    'LnSe_rocksalt': r'LnSe (rock salt)',
    'LnTe_rocksalt': r'LnTe (rock salt)',
    'S_exp:Ln2O3_C-type': r'Ln$_2$O$_3$ (C-type)',
    'S_exp:LnPO4_xenotime': r'LnPO$_4$ (xenotime)',
    'S_exp:LnVO4_zircon': r'LnVO$_4$ (zircon)',
}
SERIES_SHORT = {  # the family keys used by the csv files
    'S_exp:Ln2O3_C-type': 'Ln2O3_C-type',
    'S_exp:LnPO4_xenotime': 'LnPO4_xenotime',
    'S_exp:LnVO4_zircon': 'LnVO4_zircon',
}
ORDER_III_STRICT = ['NaLnS2_R-3m', 'KLnS2_R-3m', 'RbLnS2_R-3m', 'CuLnS2_Pnma', 'CsCu3Ln2Se5_Cmcm', 'LnN_rocksalt']
ORDER_III_MIN = ['Ln2S3_corundum', 'LnF(AuF4)2_Pbcn']
ORDER_II = ['LnS_rocksalt', 'LnSe_rocksalt', 'LnTe_rocksalt']
ORDER_OX = ['S_exp:Ln2O3_C-type', 'S_exp:LnPO4_xenotime', 'S_exp:LnVO4_zircon']
ALL14 = ORDER_OX + ORDER_III_STRICT + ORDER_III_MIN + ORDER_II
TIER = {s: ('III strict' if s in ORDER_III_STRICT + ORDER_OX else 'III minimal' if s in ORDER_III_MIN else
            ('II relaxed' if s == 'LnS_rocksalt' else 'II strict')) for s in ALL14}

PAIRS = [  # file, column title, label of the MPtrj-trained model, of the OMat24-trained model
    ('readout_mp_omat.json', 'MACE', 'mace_mp', 'mace_omat'),
    ('readout_mpa_omat.json', 'MACE-MPA', 'mace_mpa', 'mace_omat'),
    ('readout_eqv2_mp_eqv2_omat.json', 'eqV2-S', 'eqv2_mp', 'eqv2_omat'),
    ('readout_nequix_mp_nequix_omat.json', 'Nequix', 'nequix_mp', 'nequix_omat'),
    ('readout_sevennet_l3i5_sevennet_omat.json', 'SevenNet', 'sevennet_l3i5', 'sevennet_omat'),
]


def load_pairs():
    return {p[1]: renew_readout(jload(os.path.join(R28, 'eval', p[0])), (p[2], p[3])) for p in PAIRS}


# ---------------------------------------------------------------- variants
FAMS = ['Ln2O3_C-type', 'LnPO4_xenotime', 'LnVO4_zircon']
KEY_YBCL2 = '1534244'
KEY_YBH2 = '1538847'
KEY_YB4CL6O = '1530721'
ORIG7 = ['1534244', '1534245', '1538573', '1538847', '1539487', '1539725', '9008772']
ORIG7_NAME = {'1534244': r'YbCl$_2$', '1534245': r'YbBr$_2$', '1538573': 'YbS', '1538847': r'YbH$_2$',
              '1539487': 'YbSe', '1539725': 'YbTe', '9008772': 'YbO'}
# Further Yb(II) compounds. Yb(MnAs)2 (COD 1525186) left the set on 2026-12-26: its coordinates fail
# Supplementary Information, 'Replaced experimental structures' and no refinement was found (section 5, step 3).
FURTHER = ['1530721', '4347867', '2311005', '7222677', '8103564', '1525187', '8103017', '1530563']
FURTHER_NAME = {'1530721': r'Yb$_4$Cl$_6$O', '4347867': r'Yb(H$_2$N)$_2$', '2311005': r'YbB$_6$',
                '7222677': r'Yb(MgSb)$_2$', '8103564': r'Yb(ZnP)$_2$',
                '1525187': r'Yb(MnSb)$_2$', '8103017': r'Yb$_5$(AlSb$_3$)$_2$', '1530563': r'Yb(Mo$_3$S$_4$)$_2$'}
IN_EDIT = {'8103564', '1530563'}  # frames of the same composition in S_edit_train

# (group, variant label as in the result files, display)
VARIANT_GROUPS = [
    ('Row edit of \\MMP{} on other data', [
        'E_emb', 'E_emb_boot', 'E_emb_cap20', 'E_emb_cap10', 'E_emb_distill', 'E_emb_n1', 'E_emb_n10', 'E_emb_n100']),
    ('More weights of \\MMP{}', ['E_elem', 'site_int0', 'site_int1', 'site_prod0', 'site_prod1']),
    ('Fine-tuning of \\MMP{}', ['FT_naive', 'FT_naive_lr1e-04', 'FT_readout', 'FT_naive_n1', 'FT_naive_n10',
                               'FT_naive_n100']),
    ('Controls', ['ctrl_Tm_emb', 'ctrl_rand128', 'ctrl_rand128_shared']),
    ('Dose path (no training)', ['dose_t0.25', 'dose_t0.50', 'dose_t0.75', 'dose_t1.00', 'dose_t1.25']),
    ('Reverse edits of \\MOMAT{}', ['R_emb', 'R_elem']),
    ('Other parents', ['E_emb_mpa', 'E_emb_mpa_ext', 'N_emb', 'N_emb_skip', 'N_emb_nbr', 'N_emb_part_skip',
                       'N_emb_part_nbr']),
]


def vdisp(v):
    if v.startswith('dose_t'):
        return '\\texttt{dose\\_t' + v[6:] + '}'
    return tt(v)


def skey(run):
    """Group key of a run record of the readout files: dose runs are one group per t."""
    v = run['variant']
    if v == 'dose_E_emb':
        nm = run.get('tag') or run['name']
        # analysis/compound_readout: mace_dose_t025; confirm_readout: dose_E_emb__s20261106__dose_t0_25
        if 'dose_t0_' in nm or 'dose_t1_' in nm:
            t = nm.split('dose_t')[1].replace('_', '.')
            return 'dose_t' + f'{float(t):.2f}'
        t = nm.split('dose_t')[1]
        return 'dose_t' + f'{int(t)/100:.2f}'
    return v


def skip_run(run):
    return run['seed'].endswith('_hw2')


def seednum(s):
    return s[1:] if s.startswith('s') else s


# ---------------------------------------------------------------- replaced references (2026-12-26)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'refs_v2'))
from new_readouts import (NEW, VANADATE, YBVO4, eref_efficacy, new_efficacy, new_S, renew_efficacy, renew_further,  # noqa: E402,F401
                          renew_readout, renew_transplants)

# old COD ID -> {model tag: relaxed distance from the new structure}, and the new experimental distance
D_NEW, D_EXP_NEW = {}, {}
for (_m, _k), _r in NEW.items():
    D_NEW.setdefault(_k, {})[_m] = _r['d_new']
    D_EXP_NEW[_k] = _r['d_exp_new']


def further_summary(run, keys=None):
    """Counts and errors of one run of confirm_readout.json over the further Yb(II) compounds, from its per-compound
    records (same fields and criteria as its summary_common)."""
    c = [run['compounds'][k] for k in (keys or FURTHER)]
    st_ = [x for x in c if x.get('T') is not None and not x.get('T_unstable')]
    return {'n': len(c),
            'n_in_place_by_tol': {s: sum(abs(x['displacement']) < float(s) for x in c) for s in ('0.01', '0.02', '0.03')},
            'n_transferred_by_T': {s: sum(x['T'] >= float(s) for x in st_) for s in ('0.5', '0.75', '0.9')},
            'n_T_stable': len(st_), 'n_overshoot': sum(x['T'] > 1.5 for x in st_),
            'mae_parent': mean([abs(x['err_parent']) for x in c]), 'mae_edit': mean([abs(x['err_edit']) for x in c])}
