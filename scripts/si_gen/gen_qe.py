"""Tables of the same-structure DFT test of the Yb core treatment (Quantum ESPRESSO, divalent and trivalent 4f-in-core Yb).

Writes (called from gen_all.py): paper/si/tab_qecore_main.tex (tabular of the main-text table tab:qecore),
paper/si/tab_qecore_d.tex, tab_qecore_err.tex, tab_qekconv.tex (Supplementary Information). The tables read
results/edits/qe_core_readout.json (scripts/edits/qe_core_readout.py) and results/edits/qe_core/meta.json only.
"""
from common import *

ORDER = ['YbN', 'NaYbS2', 'YbPO4', 'YbS', 'YbSe', 'YbTe', 'YbO']
TEX = {'YbN': 'YbN', 'NaYbS2': 'NaYbS$_2$', 'YbPO4': 'YbPO$_4$', 'YbS': 'YbS', 'YbSe': 'YbSe', 'YbTe': 'YbTe', 'YbO': 'YbO'}
QE = os.path.join(R28, 'qe_core_readout.json')
LOW = os.path.join(R28, 'qe_core_readout_lowest.json')  # lowest-energy spin solution (scripts/edits/qe_lowest_spin.py)
META = os.path.join(R28, 'qe_core', 'meta.json')
SRC = 'results/edits/qe_core_readout.json with the distances of qe_core_readout_lowest.json'


def _load():
    D, L = jload(QE), jload(LOW)
    for k in D:
        for f in ('d_yb2', 'd_yb3', 'yb2_minus_yb3', 'last_pressure_kbar_yb2', 'last_pressure_kbar_yb3'):
            D[k][f] = L[k][f]
    return D, jload(META)


def _d(x, nd=3):
    return '--' if x is None else f'{x:.{nd}f}'


HEAD = {False: ['Compound & Yb & $d_{\\mathrm{exp}}$ & \\multicolumn{2}{c}{$d$, DFT, 4f in the core} & MP \\Ybtwo{} & '
                '\\multicolumn{2}{c}{Difference} \\\\',
                ' & & & divalent & trivalent & anchor & DFT cores & \\MMP{} $-$ \\MOMAT \\\\']}


def tab_qecore_main(zh=False):
    D, _ = _load()
    t = ['\\begin{tabular}{llccccrr}', '\\toprule', HEAD[zh][0],
         '\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}', HEAD[zh][1], '\\midrule']
    for i, k in enumerate(ORDER):
        r = D[k]
        tri = _d(r['d_yb3']) + ('$^{a}$' if r.get('yb3_from_eos') else '')
        t.append(f"{TEX[k]} & {r['valence']} & {_d(r['d_exp'])} & {_d(r['d_yb2'])} & {tri} & "
                 f"{_d(r.get('d_mp_yb2_anchor'))} & {_d(r['yb2_minus_yb3'])} & {_d(r['mp_minus_omat'])} \\\\")
        if k == 'YbPO4':
            t.append('\\addlinespace')
    t += ['\\bottomrule', '\\end{tabular}']
    note('Main Table qecore: all cells', f'{SRC} <compound>.{{valence,d_exp,d_yb2,d_yb3,d_mp_yb2_anchor,yb2_minus_yb3,mp_minus_omat}}',
         '7 compounds')
    return '\n'.join(t) + '\n'


def tab_qecore_d():
    D, M = _load()
    t = ['\\begin{tabular}{llcccccccccc}', '\\toprule',
         'Compound & COD ID & Atoms & $k$ grid & $d_{\\mathrm{exp}}$ & $d_{\\mathrm{div}}$ & $d_{\\mathrm{tri}}$ & '
         '$d_{\\mathrm{anchor}}$ & $d_{\\MMP}$ & $d_{\\MOMAT}$ & $P_{\\mathrm{div}}$ & $P_{\\mathrm{tri}}$ \\\\', '\\midrule']
    for k in ORDER:
        r = D[k]
        kp = r'$\times$'.join(str(v) for v in M[k]['kpts'])
        tri = _d(r['d_yb3'], 4) + ('$^{a}$' if r.get('yb3_from_eos') else '')
        ptri = 'EOS' if r.get('yb3_from_eos') else f"{r['last_pressure_kbar_yb3']:.2f}".replace('-', '$-$')
        pdiv = f"{r['last_pressure_kbar_yb2']:.2f}".replace('-', '$-$')
        t.append(f"{TEX[k]} & {r['key']} & {r['n_atoms']} & {kp} & {_d(r['d_exp'], 4)} & {_d(r['d_yb2'], 4)} & {tri} & "
                 f"{_d(r.get('d_mp_yb2_anchor'), 4)} & {_d(r['d_mace_mp'], 4)} & {_d(r['d_mace_omat'], 4)} & {pdiv} & {ptri} \\\\")
    t += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table qecore distances: all cells',
         f'{SRC} <compound>.{{key,n_atoms,d_exp,d_yb2,d_yb3,d_mp_yb2_anchor,d_mace_mp,d_mace_omat,last_pressure_kbar_yb2,last_pressure_kbar_yb3}}; '
         'k grid from results/edits/qe_core/meta.json <compound>.kpts', '7 compounds')
    return '\n'.join(t) + '\n'


def tab_qecore_err():
    D, _ = _load()
    cols = [('d_yb2', '$d_{\\mathrm{div}}$'), ('d_yb3', '$d_{\\mathrm{tri}}$'), ('d_mp_yb2_anchor', '$d_{\\mathrm{anchor}}$'),
            ('d_mace_mp', '$d_{\\MMP}$'), ('d_mace_omat', '$d_{\\MOMAT}$')]
    t = ['\\begin{tabular}{llccccccrr}', '\\toprule',
         ' & & \\multicolumn{5}{c}{$d - d_{\\mathrm{exp}}$} & & \\multicolumn{2}{c}{Difference} \\\\',
         '\\cmidrule(lr){3-7}\\cmidrule(lr){9-10}',
         'Compound & Yb & ' + ' & '.join(h for _, h in cols) + ' & & $d_{\\mathrm{div}} - d_{\\mathrm{tri}}$ & '
         '$d_{\\MMP} - d_{\\MOMAT}$ \\\\', '\\midrule']
    for k in ORDER:
        r = D[k]
        cells = []
        for c, _ in cols:
            v = r.get(c)
            cells.append('--' if v is None else P(v - r['d_exp'], 3))
        t.append(f"{TEX[k]} & {r['valence']} & " + ' & '.join(cells) + f" & & {P(r['yb2_minus_yb3'], 3)} & {P(r['mp_minus_omat'], 3)} \\\\")
    t += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table qecore errors: all cells', f'{SRC} <compound>.{{d_exp,d_yb2,d_yb3,d_mp_yb2_anchor,d_mace_mp,d_mace_omat,yb2_minus_yb3,mp_minus_omat}}; '
         'errors computed as d - d_exp', '7 compounds')
    return '\n'.join(t) + '\n'


def tab_qespin():
    """Unpolarised against lowest-energy solution: distances, energy difference and ratio to the model difference."""
    L = jload(LOW)
    t = ['\\begin{tabular}{lccccccc}', '\\toprule',
         ' & Moment & $E_{\\mathrm{sp}} - E_{\\mathrm{unp}}$ & \\multicolumn{2}{c}{$d_{\\mathrm{div}}$} & $d_{\\mathrm{tri}}$ & '
         '\\multicolumn{2}{c}{Core / model difference} \\\\', '\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}',
         'Compound & ($\\mu_{\\mathrm{B}}$) & (meV) & unpolarised & lowest & & unpolarised & lowest \\\\', '\\midrule']
    for k in ORDER:
        r = L[k]
        sp = r['yb2']['lowest'] == 'spin'
        t.append(f"{TEX[k]} & {abs(r['yb2']['spin']['total_moment']):.2f} & "
                 f"{P(r['yb2']['spin_minus_unpolarised_meV_per_cell'], 0) if sp else '--'} & {r['d_yb2_unpolarised']:.4f} & "
                 f"{r['d_yb2']:.4f} & {r['d_yb3']:.4f} & {r['ratio_unpolarised']:.2f} & {r['ratio']:.2f} \\\\")
    t += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table qespin: all cells', 'results/edits/qe_core_readout_lowest.json', '7 compounds')
    return '\n'.join(t) + '\n'


def tab_qekconv():
    D, _ = _load()
    ns = ['4', '8', '12', '16']
    t = ['\\begin{tabular}{llcccc}', '\\toprule', 'Compound & Yb core & ' + ' & '.join(f'${n}^{{3}}$' for n in ns) + ' \\\\', '\\midrule']
    mx = 0.0
    for k in ('YbSe', 'YbO'):
        kc = D[k]['kconv']
        for tag, lab in (('yb2', 'divalent'), ('yb3', 'trivalent')):
            vals = [kc[tag][n] for n in ns]
            mx = max(mx, abs(kc[tag]['16'] - kc[tag]['12']))
            t.append(f"{TEX[k]} & {lab} & " + ' & '.join(f'{v:.4f}' for v in vals) + ' \\\\')
        t.append('\\addlinespace')
    t = t[:-1] + ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table qekconv: all cells', f'{SRC} {{YbSe,YbO}}.kconv.{{yb2,yb3}}.{{4,8,12,16}}', '16 values')
    note('Supp. Table qekconv: largest change from 12 to 16 points per direction', f'{SRC} {{YbSe,YbO}}.kconv.{{yb2,yb3}}.{{16}} - .{{12}}',
         f'{mx:.5f} A')
    return '\n'.join(t) + '\n', mx


CHK = os.path.join(R28, 'qe_checks_readout.json')
SRCC = 'results/edits/qe_checks_readout.json'


def _dd(x):
    if x is None:
        return '--'
    return '0.0000' if abs(x) < 5e-5 else P(x, 4)


def tab_qechecks():
    """Checks of the QE test: spin polarization, 90/720 Ry cutoff, restart from the final geometry."""
    C = jload(CHK)['compounds']
    t = ['\\begin{tabular}{llcccccc}', '\\toprule',
         'Compound & Yb core & $d$ & \\multicolumn{2}{c}{Spin-polarised} & 90/720~Ry & \\multicolumn{2}{c}{Restart} \\\\',
         '\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}',
         ' & & & $\\Delta d$ & $m$ ($\\mu_{\\mathrm{B}}$) & $\\Delta d$ & $\\Delta d$ & $P$ (kbar) \\\\', '\\midrule']
    mx = {'spin': 0.0, 'cut': 0.0, 'rst': 0.0, 'p': 0.0}
    for k in ORDER:
        for tag, lab in (('yb2', 'divalent'), ('yb3', 'trivalent')):
            r = C[k][tag]
            sp, sk = (r.get('spin'), 'spin_minus_production')
            fn = ''
            if sp is None and r.get('spinscf'):
                sp, sk, fn = r['spinscf'], 'spinscf_minus_production', '$^{c}$'
            if sp is not None and sp.get('d') is None:
                ds, fn = '--', '$^{b}$'
            else:
                ds = _dd(r.get(sk))
                if r.get(sk) is not None:
                    mx['spin'] = max(mx['spin'], abs(r[sk]))
            m = '--' if sp is None else f"{abs(sp.get('total_magnetization_bohr_mag_per_cell') or 0.0):.2f}"
            if r.get('eos90') is not None:
                dc = _dd(r['eos90_minus_production']) + '$^{a}$'
                mx['cut'] = max(mx['cut'], abs(r['eos90_minus_production']))
            else:
                dc = _dd(r.get('cut90_minus_production'))
                if r.get('cut90_minus_production') is not None:
                    mx['cut'] = max(mx['cut'], abs(r['cut90_minus_production']))
            dr = _dd(r.get('rst_minus_production'))
            pr = '--' if r.get('rst') is None else f"{r['rst']['last_pressure_kbar']:.2f}".replace('-', '$-$')
            if r.get('rst') is not None:
                mx['rst'] = max(mx['rst'], abs(r['rst_minus_production']))
                mx['p'] = max(mx['p'], abs(r['rst']['last_pressure_kbar']))
            name = TEX[k] if tag == 'yb2' else ''
            t.append(f"{name} & {lab} & {r['production_d']:.4f} & {ds}{fn} & {m} & {dc} & {dr} & {pr} \\\\")
        if k != ORDER[-1]:
            t.append('\\addlinespace')
    t += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table qechecks: all cells', f'{SRCC} compounds.<compound>.<yb2|yb3>.{{production_d,spin,spinscf,'
         'spin_minus_production,spinscf_minus_production,cut90_minus_production,eos90_minus_production,rst,rst_minus_production}}',
         '14 rows')
    for key, lab in (('spin', 'largest |Delta d| spin'), ('cut', 'largest |Delta d| 90/720 Ry'),
                     ('rst', 'largest |Delta d| restart'), ('p', 'largest |P| after restart (kbar)')):
        note(f'Supp. Table qechecks: {lab}', SRCC, f'{mx[key]:.4f}')
    return '\n'.join(t) + '\n', mx


def tab_qeld1():
    """ld1.x transferability (PS minus AE excitation energy) and log-derivative poles of the two Yb potentials."""
    L = jload(CHK)['ld1']
    t = ['\\begin{tabular}{llr}', '\\toprule', 'Yb potential & Test configuration (valence) & PAW $-$ all-electron (mRy) \\\\',
         '\\midrule']
    for tag, lab in (('yb2', 'divalent'), ('yb3', 'trivalent')):
        for i, row in enumerate(L[tag]['transferability']):
            import re
            conf = re.sub(r'(\d[spdf])(\d+)', r'\1$^{\2}$', row['config'].replace('6p0', '').strip())
            t.append(f"{lab if i == 0 else ''} & {conf} & {P(row['ps_minus_ae_mry'], 2)} \\\\")
        t.append('\\addlinespace')
    t = t[:-1] + ['\\bottomrule', '\\end{tabular}']
    poles = {tag: {l: (L[tag]['logder']['channels'][l]['poles_ae_ry'], L[tag]['logder']['channels'][l]['poles_ps_ry'])
                   for l in ('l0', 'l1', 'l2', 'l3')} for tag in ('yb2', 'yb3')}
    note('Supp. Table qeld1: all cells', f'{SRCC} ld1.<yb2|yb3>.transferability[].ps_minus_ae_mry', '8 rows')
    note('Supp. text qeld1: log-derivative poles (AE, PS) in Ry at r = 2.8 bohr', f'{SRCC} ld1.<tag>.logder.channels', str(poles))
    return '\n'.join(t) + '\n', poles
