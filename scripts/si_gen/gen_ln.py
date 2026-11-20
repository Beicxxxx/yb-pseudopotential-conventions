"""SI tables of the divalent lanthanides beyond Yb and of the Yb coordination compounds (paper/si/tab_divalent.tex,
paper/si/tab_coord.tex). Both read result files only; no model is run.

Sources: results/edits/divalent_ln_readout.json (scripts/edits/divalent_ln_readout.py) and
results/edits/coord_readout.json (scripts/edits/coord_readout.py).
"""
import re

from common import *

# column order and heads: five models trained on MPtrj labels, four on OMat24 labels
COLS = [('mace_mp', 'MACE'), ('mace_mpa', 'MACE-MPA'), ('eqv2_mp', 'eqV2-S'), ('nequix_mp', 'Nequix'),
        ('sevennet_l3i5', 'SevenNet'), ('mace_omat', 'MACE'), ('eqv2_omat', 'eqV2-S'), ('nequix_omat', 'Nequix'),
        ('sevennet_omat', 'SevenNet')]
POT = {'Sm': r'\texttt{Sm\_3}', 'Tm': r'\texttt{Tm\_3}', 'Eu': r'\texttt{Eu}', 'Yb': r'\Ybtwo{} / \Ybthree{}'}


def formula_tex(f):
    """YbH9C4(NO4)2 -> YbH$_{9}$C$_{4}$(NO$_{4}$)$_{2}$ (digits after a letter or a bracket are subscripts)."""
    return re.sub(r'(?<=[A-Za-z\)])(\d+)', r'$_{\1}$', f)


def tab_divalent():
    D = jload(os.path.join(R28, 'divalent_ln_readout.json'))
    cols = [c for c, _ in COLS]
    assert set(cols) == set(D['models']), (cols, D['models'])
    rows = D['rows']
    t = ['\\begin{tabular}{lll' + 'c' * 9 + '}', '\\toprule',
         ' & & & \\multicolumn{5}{c}{Trained on MPtrj labels} & \\multicolumn{4}{c}{Trained on OMat24 labels} \\\\',
         '\\cmidrule(lr){4-8}\\cmidrule(lr){9-12}',
         'Compound & Potential & $d_{\\mathrm{exp}}$ & ' + ' & '.join(h for _, h in COLS) + ' \\\\', '\\midrule']
    order = ['Sm', 'Tm', 'Eu', 'Yb']
    for ln in order:
        sel = [r for r in rows if r['ln'] == ln and r['valence'] == 'II']
        sel.sort(key=lambda r: ['S', 'Se', 'Te'].index(r['formula'][len(ln):]))
        for r in sel:
            cells = ' & '.join(P(r['error'][c], 3) for c in cols)
            t.append(f"{r['formula']} & {POT[ln]} & {r['d_exp']:.3f} & {cells} \\\\")
        t.append('\\addlinespace')
    tri = [r for r in rows if r['valence'] == 'III']
    if t[-1] == '\\addlinespace':
        t.pop()
    t.append('\\midrule')
    cells = ' & '.join(P(mean([r['error'][c] for r in tri]), 3) for c in cols)
    t.append(f'Trivalent members, mean ({len(tri)}) & -- & & {cells} \\\\')
    cells = ' & '.join(F(mean([abs(r['error'][c]) for r in tri]), 3) for c in cols)
    t.append(f'Trivalent members, mean $|$error$|$ & -- & & {cells} \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table divalent: all cells',
         'results/edits/divalent_ln_readout.json rows[].{formula,ln,valence,d_exp,error.<model>}; trivalent means computed from the rows with valence III',
         f'{len(rows)} rows, {len(tri)} trivalent')
    note('Main Table divalent: all cells',
         'results/edits/divalent_ln_readout.json summary.{Sm,Tm,Eu,Yb}.{n_values,n_negative,min,max,mean_mptrj_trained,mean_omat_trained}, summary.trivalent_members.{n_values,mean}; trivalent negative count and class means computed from rows')
    return '\n'.join(t) + '\n', D


def tab_coord():
    C = jload(os.path.join(R28, 'coord_readout.json'))
    models = ['mace_mp', 'mace_mpa', 'mace_omat']
    t = ['\\begin{tabular}{llccccc}', '\\toprule',
         'COD & Formula & CN & $d_{\\mathrm{exp}}$ & \\multicolumn{3}{c}{$d - d_{\\mathrm{exp}}$} \\\\',
         '\\cmidrule(lr){5-7}', ' & & & & \\MMP & \\MMPA & \\MOMAT \\\\', '\\midrule']
    for r in C['rows']:
        cells = []
        for m in models:
            v = r['d'][m]
            if v is None:
                cells.append('--')
            else:
                dag = '$^{\\dagger}$' if r['source'][m] == 'continued' else ''
                cells.append(P(v - r['d_exp'], 3) + dag)
        t.append(f"{r['key']} & {formula_tex(r['formula'])} & {r['cn_mean']:.1f} & {r['d_exp']:.3f} & "
                 + ' & '.join(cells) + ' \\\\')
    t.append('\\midrule')
    a, b = C['mp_and_omat'], C['all_three']
    t.append(f"Mean, {a['n']} converged in \\MMP{{}} and \\MOMAT & & & & {P(a['mace_mp']['mean_error'], 3)} & -- & "
             f"{P(a['mace_omat']['mean_error'], 3)} \\\\")
    t.append(f"Mean, {b['n']} converged in all three & & & & {P(b['mace_mp']['mean_error'], 3)} & "
             f"{P(b['mace_mpa']['mean_error'], 3)} & {P(b['mace_omat']['mean_error'], 3)} \\\\")
    t += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table coord: all cells',
         'results/edits/coord_readout.json rows[].{key,formula,cn_mean,d_exp,d.<model>,source.<model>}; mean errors: mp_and_omat.{n,mace_mp.mean_error,mace_omat.mean_error}, all_three.{n,mace_mp,mace_mpa,mace_omat}.mean_error',
         f"{len(C['rows'])} compounds")
    note('Coordination text: counts', 'results/edits/coord_readout.json n_converged.<model>, mp_and_omat.{n,mp_minus_omat.{mean,min,max,n_positive},n_omat_closer}, all_three.{n,n_omat_closer}')
    return '\n'.join(t) + '\n', C
