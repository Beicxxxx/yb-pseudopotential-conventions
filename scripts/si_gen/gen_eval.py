"""Tables of the evaluation breadth: series members, Yb(II) compounds, excess, stiffness, energies, edited models."""
from common import *

LN = ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu']


def tab_members():
    rows = csvload(os.path.join(SELDIR, 'S28_series.csv'))
    fam = {}
    for r in rows:
        fam.setdefault(r['family'], {})[r['ln']] = r
    order = ORDER_III_STRICT + ORDER_III_MIN + ORDER_II
    out = []
    spec = 'l' + 'c' * len(LN)
    out.append('\\begin{tabular}{' + spec + '}')
    out.append('\\toprule')
    out.append('Series & ' + ' & '.join(LN) + ' \\\\')
    out.append('\\midrule')
    n_total = 0
    for s in order:
        d = fam[s]
        cells = []
        for ln in LN:
            r = d.get(ln)
            if r is None:
                cells.append('--')
            else:
                n_total += 1
                c = r['cod_id']
                if ln == 'Yb' and c in ('7221520', '1535239'):
                    c += '$^{\\dagger}$'
                if ln == 'Yb' and c in ('1538573', '1539487', '1539725'):
                    c += '$^{\\ddagger}$'
                cells.append(c)
        out.append(SERIES[s] + ' & ' + ' & '.join(cells) + ' \\\\')
        if s == 'LnN_rocksalt':
            out.append('\\addlinespace')
        if s == 'LnF(AuF4)2_Pbcn':
            out.append('\\addlinespace')
    out.append('\\bottomrule')
    out.append('\\end{tabular}')
    note('Supp. Table members: number of COD entries', 'data/processed/edits/selections/S28_series.csv (rows)', n_total)
    return '\n'.join(out) + '\n', n_total


def tab_members2():
    """The COD IDs in two blocks of seven lanthanides (La to Gd; Tb to Lu)."""
    rows = csvload(os.path.join(SELDIR, 'S28_series.csv'))
    fam = {}
    for r in rows:
        fam.setdefault(r['family'], {})[r['ln']] = r
    order = ORDER_III_STRICT + ORDER_III_MIN + ORDER_II
    texts = []
    n_total = 0
    for lns in (LN[:7], LN[7:]):
        out = ['\\begin{tabular}{l' + 'c' * len(lns) + '}', '\\toprule', 'Series & ' + ' & '.join(lns) + ' \\\\',
               '\\midrule']
        for s in order:
            d = fam[s]
            cells = []
            for ln in lns:
                r = d.get(ln)
                if r is None:
                    cells.append('--')
                else:
                    n_total += 1
                    c = r['cod_id']
                    if ln == 'Yb' and c in ('7221520', '1535239'):
                        c += '$^{\\dagger}$'
                    if ln == 'Yb' and c in ('1538573', '1539487', '1539725'):
                        c += '$^{\\ddagger}$'
                    cells.append(c)
            out.append(SERIES[s] + ' & ' + ' & '.join(cells) + ' \\\\')
            if s in ('LnN_rocksalt', 'LnF(AuF4)2_Pbcn'):
                out.append('\\addlinespace')
        out += ['\\bottomrule', '\\end{tabular}']
        texts.append('\n'.join(out) + '\n')
    assert n_total == 103
    return texts


def tab_skipped():
    rows = csvload(os.path.join(SELDIR, 'S28_series_survey.csv'))
    out = ['\\begin{tabular}{lllll}', '\\toprule',
           'Formula type & Ln & Entry used (COD ID) & Entry skipped (reason) & Outcome of the survey \\\\', '\\midrule']
    n = 0
    for r in rows:
        if not r['skipped']:
            continue
        fam = r['family']
        if fam in SERIES:
            nm = SERIES[fam]
        else:
            nm = fam
        import re
        items = re.findall(r'(\d+):(.*?)(?=\s\d+:|$)', r['skipped'])
        sk = '; '.join(f'{a} ({b})' for a, b in items)
        if fam not in SERIES:
            nm = tt(fam)
        oc = r['tier'].replace('; the other lanthanides were not queried', '')
        out.append(f"{nm} & {r['ln']} & {r['chosen'] or '--'} & {sk} & {oc} \\\\")
        n += 1
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table skipped entries: rows', 'S28_series_survey.csv column skipped (non-empty)', n)
    return '\n'.join(out) + '\n'


def tab_yb2_rejected():
    rows = csvload(os.path.join(SELDIR, 'S28_YbII_rejected.csv'))
    out = ['\\begin{tabular}{lll}', '\\toprule', 'COD ID & Formula & Reason \\\\', '\\midrule']
    for r in rows:
        out.append(f"{r['cod_id']} & {r['formula'].replace(' ', '')} & {r['reason']} \\\\")
    out += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(out) + '\n'


MODELS9 = [  # column title, readout file index, key in rows
    ('MACE MP', 'mace_mp'), ('MACE MPA', 'mace_mpa'), ('MACE OMAT', 'mace_omat'),
    ('eqV2 MP', 'eqv2_mp'), ('eqV2 OMAT', 'eqv2_omat'),
    ('Nequix MP', 'nequix_mp'), ('Nequix OMAT', 'nequix_omat'),
    ('SevenNet l3i5', 'sevennet_l3i5'), ('SevenNet omat', 'sevennet_omat')]


def compound_rows(pairs):
    """{key: {formula, valence, sets, d_exp, d_<model>}} merged over the five readout files."""
    rows = {}
    for title, data in pairs.items():
        for r in data['compounds']['rows']:
            k = r['key']
            e = rows.setdefault(k, {'formula': r['formula'], 'valence': r['valence'], 'sets': r['sets'],
                                    'd_exp': r['d_exp']})
            assert abs(e['d_exp'] - r['d_exp']) < 1e-12
            for kk, v in r.items():
                if kk.startswith('d_') and kk not in ('d_exp', 'd_a_minus_d_b'):
                    e[kk[2:]] = v
    for k, dx in D_EXP_NEW.items():
        if k in rows:
            rows[k]['d_exp'] = dx
            for m in rows[k]:
                if m in D_NEW[k]:
                    rows[k][m] = D_NEW[k][m]
    return rows


FORMULA_TEX = {'NaYbS2': 'NaYbS$_2$', 'KYbS2': 'KYbS$_2$', 'RbYbS2': 'RbYbS$_2$', 'YbCuS2': 'CuYbS$_2$',
               'CsYb2Cu3Se5': 'CsCu$_3$Yb$_2$Se$_5$', 'Yb2S3': 'Yb$_2$S$_3$', 'YbN': 'YbN',
               'YbAu2F9': 'YbAu$_2$F$_9$', 'YbS': 'YbS', 'YbSe': 'YbSe', 'YbTe': 'YbTe'}


def tab_errors(pairs, rows):
    """Signed errors of the nine published models on the 19 COD compounds (8 Yb(III), 3 + 8 Yb(II))."""
    iii = ['4030532', '2020016', '4030789', '7221520', '1535239', '2009444', '9008771', '1510409']
    ii3 = ['1538573', '1539487', '1539725']
    out = ['\\begin{tabular}{llc' + 'r' * len(MODELS9) + '}', '\\toprule']
    out.append('COD ID & Compound & $d_{\\mathrm{exp}}$ & ' + ' & '.join(t for t, _ in MODELS9) + ' \\\\')
    out.append('\\midrule')

    def row(k, name):
        r = rows[k]
        cells = [P(r[m] - r['d_exp']) for _, m in MODELS9]
        return f"{k} & {name} & {r['d_exp']:.3f} & " + ' & '.join(cells) + ' \\\\'

    stats = {}
    out.append('\\multicolumn{%d}{l}{\\textit{Yb(III) members of the series}} \\\\' % (3 + len(MODELS9)))
    for k in iii:
        out.append(row(k, FORMULA_TEX[rows[k]['formula']]))
    out.append('\\addlinespace')
    out.append('\\multicolumn{%d}{l}{\\textit{Yb(II) members of the three rock-salt series}} \\\\' % (3 + len(MODELS9)))
    for k in ii3:
        out.append(row(k, FORMULA_TEX[rows[k]['formula']]))
    out.append('\\addlinespace')
    out.append('\\multicolumn{%d}{l}{\\textit{Eight further Yb(II) compounds}} \\\\' % (3 + len(MODELS9)))
    for k in FURTHER:
        out.append(row(k, FURTHER_NAME[k]))
    out.append('\\midrule')
    for lab, keys in (('MAE, 8 Yb(III) members', iii), ('MAE, 3 Yb(II) members', ii3),
                      ('MAE, 8 further Yb(II)', FURTHER)):
        cells = []
        for _, m in MODELS9:
            v = mean([abs(rows[k][m] - rows[k]['d_exp']) for k in keys])
            stats[(lab, m)] = v
            cells.append(f'{v:.3f}')
        out.append(f'\\multicolumn{{3}}{{l}}{{{lab}}} & ' + ' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    # closer counts
    pairs_mm = [('MACE', 'mace_mp', 'mace_omat'), ('MACE-MPA', 'mace_mpa', 'mace_omat'), ('eqV2-S', 'eqv2_mp', 'eqv2_omat'),
                ('Nequix', 'nequix_mp', 'nequix_omat'), ('SevenNet', 'sevennet_l3i5', 'sevennet_omat')]
    counts = {}
    for t, a, b in pairs_mm:
        for lab, keys, want_omat in (('iii', iii, True), ('ii3', ii3, False), ('further', FURTHER, False)):
            n_omat = sum(abs(rows[k][b] - rows[k]['d_exp']) < abs(rows[k][a] - rows[k]['d_exp']) for k in keys)
            counts[(t, lab)] = (n_omat, len(keys))
    note('Supp. Table errors: all cells', 'results/edits/eval/readout_<pair>.json compounds.rows[].d_<model>, d_exp; signed error = d - d_exp')
    return '\n'.join(out) + '\n', stats, counts, iii, ii3


def tab_vs_exp(counts, stats):
    """MAE per pair and group, and the number of compounds for which the OMat24-trained model is closer."""
    pair_models = [('MACE', 'mace_mp', 'mace_omat'), ('MACE-MPA', 'mace_mpa', 'mace_omat'),
                   ('eqV2-S', 'eqv2_mp', 'eqv2_omat'), ('Nequix', 'nequix_mp', 'nequix_omat'),
                   ('SevenNet', 'sevennet_l3i5', 'sevennet_omat')]
    out = ['\\begin{tabular}{llccccc}', '\\toprule',
           ' & & ' + ' & '.join(t for t, _, _ in pair_models) + ' \\\\', '\\midrule']
    groups = [('iii', 'Yb(III) members of the series (8)'), ('ii3', 'Yb(II) members of the series (3)'),
              ('further', 'Further Yb(II) compounds (8)')]
    gl = {'iii': 'MAE, 8 Yb(III) members', 'ii3': 'MAE, 3 Yb(II) members', 'further': 'MAE, 8 further Yb(II)'}
    for g, title in groups:
        out.append(f'\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\')
        out.append(' & MPtrj-trained model & ' + ' & '.join(f"{stats[(gl[g], a)]:.3f}" for _, a, _ in pair_models) + ' \\\\')
        out.append(' & OMat24-trained model & ' + ' & '.join(f"{stats[(gl[g], b)]:.3f}" for _, _, b in pair_models) + ' \\\\')
        if g == 'iii':
            out.append(' & OMat24-trained model closer & ' + ' & '.join(
                f"{counts[(t, g)][0]}/{counts[(t, g)][1]}" for t, _, _ in pair_models) + ' \\\\')
        else:
            out.append(' & MPtrj-trained model closer & ' + ' & '.join(
                f"{counts[(t, g)][1] - counts[(t, g)][0]}/{counts[(t, g)][1]}" for t, _, _ in pair_models) + ' \\\\')
        if g != 'further':
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(out) + '\n'


def tab_delta(pairs):
    """Delta(Yb) per series and pair, with the rank of Yb and the class means."""
    titles = [p[1] for p in PAIRS]
    out = ['\\begin{tabular}{llc' + 'c' * len(titles) + '}', '\\toprule',
           'Series & Class, tier & Ranked & ' + ' & '.join(titles) + ' \\\\', '\\midrule']
    ranks_ok = True
    allv = []
    for s in ORDER_OX + ORDER_III_STRICT + ORDER_III_MIN + ORDER_II:
        vals = []
        ranked = None
        for t in titles:
            d = pairs[t]['properties']['d']['a_vs_b']['series'][s]
            vals.append(d['Delta_Yb'])
            ranks_ok &= (d['rank_Yb'] == 1)
            if ranked is None:
                ranked = d['ranked_size']
            assert ranked == d['ranked_size']
        allv += vals
        out.append(f"{SERIES[s]} & {TIER[s]} & {ranked} & " + ' & '.join(F(v) for v in vals) + ' \\\\')
        if s in ('S_exp:LnVO4_zircon', 'LnN_rocksalt', 'LnF(AuF4)2_Pbcn'):
            out.append('\\addlinespace')
    out.append('\\midrule')
    for cls, lab in (('III|strict', 'Mean, nine Yb(III) strict series'), ('III|minimal', 'Mean, two Yb(III) minimal series'),
                     ('II|strict', 'Mean, LnSe and LnTe (Yb(II), strict)'), ('II|relaxed', 'LnS (Yb(II), relaxed)')):
        vals = [pairs[t]['properties']['d']['a_vs_b']['by_class'][cls]['mean_Delta_Yb'] for t in titles]
        n = pairs[titles[0]]['properties']['d']['a_vs_b']['by_class'][cls]['n_series']
        out.append(f'{lab} & & {n} & ' + ' & '.join(F(v) for v in vals) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    assert ranks_ok
    note('Supp. Table delta: Yb rank 1 in all 14 series and 5 pairs', 'readout_<pair>.json properties.d.a_vs_b.series.<s>.rank_Yb', '1 (assert)')
    note('Supp. Table delta: minimum and maximum of Delta(Yb)', 'readout_<pair>.json properties.d.a_vs_b.series.<s>.Delta_Yb',
         f'{min(allv):.3f} to {max(allv):.3f}')
    return '\n'.join(out) + '\n'


def eos_counts(pairs):
    """Number of series with >= 3 ranked lanthanides in which Yb has the most negative excess."""
    res = {}
    for t in ('MACE', 'MACE-MPA'):
        for P_ in ('lnB0', 'lnk_on', 'd'):
            ser = pairs[t]['properties'][P_]['a_vs_b']['series']
            n = k = 0
            for s, v in ser.items():
                if v.get('ranked_size') is None or v['ranked_size'] < 3:
                    continue
                n += 1
                # most negative = smaller than every other ranked lanthanide
                dl = {ln: x for ln, x in v['Delta'].items() if x is not None and ln not in ('Yb', 'Ce', 'Eu', 'Gd')}
                yb = v['Delta']['Yb']
                if P_ == 'd':
                    k += all(yb > x for x in dl.values())
                else:
                    k += all(yb < x for x in dl.values())
            res[(t, P_)] = (k, n)
    return res


def tab_eos(pairs):
    cols = ['vol', 'V0', 'B0', 'lnB0', 'k_on', 'lnk_on', 'nu_min']
    nd = {'vol': 2, 'V0': 2, 'B0': 1, 'lnB0': 3, 'k_on': 2, 'lnk_on': 3, 'nu_min': 1}
    out = ['\\begin{tabular}{llcrrrrrrr}', '\\toprule',
           'Pair & Class, tier & $n$ & $V$ (\\%) & $V_0$ (\\%) & $B_0$ & $\\ln B_0$ & $k_{\\mathrm{on}}$ & $\\ln k_{\\mathrm{on}}$ & $\\nu_{\\min}$ \\\\',
           '\\midrule']
    pn = {'MACE': 'MP--OMAT', 'MACE-MPA': 'MPA--OMAT'}
    for t in ('MACE', 'MACE-MPA'):
        for cls, lab in (('III|strict', 'Yb(III), strict'), ('III|minimal', 'Yb(III), minimal'),
                         ('II|strict', 'Yb(II), strict'), ('II|relaxed', 'Yb(II), relaxed')):
            cells = []
            ns = []
            for c in cols:
                bc = pairs[t]['properties'][c]['a_vs_b']['by_class'].get(cls)
                if bc is None:
                    cells.append('--')
                    ns.append(0)
                else:
                    cells.append(P(bc['mean_Delta_Yb'], nd[c]))
                    ns.append(bc['n_series'])
            n = ns[0] if len(set(ns)) == 1 else f'{ns[0]}; {min(ns)}'
            out.append(f'{pn[t] if cls == "III|strict" else ""} & {lab} & {n} & ' + ' & '.join(cells) + ' \\\\')
        if t == 'MACE':
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table eos: class means', 'readout_mp_omat.json, readout_mpa_omat.json properties.<P>.a_vs_b.by_class.<class|tier>.mean_Delta_Yb')
    return '\n'.join(out) + '\n'


def tab_per_series_mace(pairs):
    t = 'MACE'
    out = ['\\begin{tabular}{llcrrrrr}', '\\toprule',
           'Series & Class, tier & Ranked & $V$ (\\%) & $\\ln B_0$ & $\\ln k_{\\mathrm{on}}$ & $\\nu_{\\min}$ & $\\Gamma$ (eV) \\\\',
           '\\midrule']
    en = pairs[t]['energy']['a_vs_b']['series']
    for s in ORDER_OX + ORDER_III_STRICT + ORDER_III_MIN + ORDER_II:
        cells = []
        rk = pairs[t]['properties']['d']['a_vs_b']['series'][s]['ranked_size']
        for P_, nd in (('vol', 2), ('lnB0', 3), ('lnk_on', 3), ('nu_min', 1)):
            d = pairs[t]['properties'][P_]['a_vs_b']['series'][s]
            if d.get('Delta_Yb') is None:
                cells.append('--')
            else:
                rank_txt = ''
                cells.append(P(d['Delta_Yb'], nd))
        gam = {}
        for gk, gv in pairs[t]['energy']['a_vs_b']['groups'].items():
            gam.update(gv.get('Gamma', {}))
        cells.append(P(gam[s], 2) if s in gam else '--')
        out.append(f'{SERIES[s]} & {TIER[s]} & {rk} & ' + ' & '.join(cells) + ' \\\\')
        if s in ('S_exp:LnVO4_zircon', 'LnN_rocksalt', 'LnF(AuF4)2_Pbcn'):
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(out) + '\n'


def tab_energy(pairs):
    out = ['\\begin{tabular}{lcccc}', '\\toprule',
           ' & \\multicolumn{2}{c}{Yb(III), Tm--Lu neighbours (11 series)} & \\multicolumn{2}{c}{Yb(II), Tm--Lu (LnSe, LnTe)} \\\\',
           '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}',
           'Pair & rms $\\Gamma$ & range $\\Gamma$ & rms $\\Gamma$ & range $\\Gamma$ \\\\', '\\midrule']
    for p in PAIRS:
        t = p[1]
        g = pairs[t]['energy']['a_vs_b']['groups']
        a = g['III|Tm-Lu']
        b = g['II|Tm-Lu']
        out.append(f"{t} & {a['rms_Gamma']:.3f} & {a['range_Gamma']:.2f} & {b['rms_Gamma']:.3f} & {b['range_Gamma']:.3f} \\\\")
        assert len(a['series']) == 11
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table energy: rms Gamma, range', 'readout_<pair>.json energy.a_vs_b.groups.<group>.{rms_Gamma,range_Gamma}')
    return '\n'.join(out) + '\n'


def tab_gamma(pairs):
    t = 'MACE'
    g = pairs[t]['energy']['a_vs_b']['groups']['III|Tm-Lu']['Gamma']
    out = ['\\begin{tabular}{lr}', '\\toprule', 'Series & $\\Gamma$ (eV per Yb) \\\\', '\\midrule']
    for s in ORDER_OX + ORDER_III_STRICT + ORDER_III_MIN:
        out.append(f'{SERIES[s]} & {P(g[s], 2)} \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(out) + '\n'


# ------------------------------------------------------------ edited models (E1)
EDITFILES = [('E_emb', 'readout_edits_mp_omat.json', r'\Eemb{} (\MMP)'),
             ('E_elem', 'readout_edits_mp_omat.json', r'\Eelem{} (\MMP)'),
             ('FT_naive', 'readout_edits_mp_omat.json', r'\texttt{FT\_naive} (\MMP)'),
             ('E_emb_mpa', 'readout_edits_mpa_omat.json', r'\texttt{E\_emb\_mpa} (\MMPA)'),
             ('N_emb', 'readout_edits_nequix.json', r'\texttt{N\_emb} (Nequix)')]


def load_edits():
    cache = {}
    out = {}
    for e, f, _ in EDITFILES:
        if f not in cache:
            cache[f] = jload(os.path.join(R28, 'eval', f))
        out[e] = cache[f]
    return out


def tab_edit_series(ed):
    out = ['\\begin{tabular}{llccccc}', '\\toprule',
           'Series & Tier & ' + ' & '.join(l for _, _, l in EDITFILES) + ' \\\\', '\\midrule']
    for s in ORDER_III_STRICT + ORDER_III_MIN + ORDER_II:
        cells = []
        for e, _, _ in EDITFILES:
            r = ed[e]['properties']['d']['edits'][e]['rho']
            cls = [c for c in r if s in r[c]['per_series']][0]
            cells.append(F(r[cls]['per_series'][s], 2))
        out.append(f'{SERIES[s]} & {TIER[s]} & ' + ' & '.join(cells) + ' \\\\')
        if s in ('LnN_rocksalt', 'LnF(AuF4)2_Pbcn'):
            out.append('\\addlinespace')
    out.append('\\midrule')
    for cls, lab in (('III|strict', 'Mean, six Yb(III) strict series'), ('III|minimal', 'Mean, two Yb(III) minimal series'),
                     ('II|relaxed', 'LnS (Yb(II))'), ('II|strict', 'LnSe and LnTe together (Yb(II))')):
        cells = []
        for e, _, _ in EDITFILES:
            r = ed[e]['properties']['d']['edits'][e]['rho'][cls]
            cells.append(F(r['rho'], 2))
        out.append(f'{lab} & & ' + ' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table edit series: all cells', 'results/edits/eval/readout_edits_{mp_omat,mpa_omat,nequix}.json properties.d.edits.<edit>.rho.<class|tier>.{rho,per_series}')
    return '\n'.join(out) + '\n'


def tab_edit_props(ed):
    props = [('d', 'bond length'), ('vol', 'volume'), ('V0', '$V_0$'), ('B0', '$B_0$'), ('lnB0', '$\\ln B_0$'),
             ('k_on', '$k_{\\mathrm{on}}$'), ('lnk_on', '$\\ln k_{\\mathrm{on}}$'), ('nu_min', '$\\nu_{\\min}$')]
    out = ['\\begin{tabular}{lcccccccc}', '\\toprule',
           'Edit and class & ' + ' & '.join(l for _, l in props) + ' \\\\', '\\midrule']
    for e in ('E_emb', 'E_elem', 'FT_naive'):
        if e == 'FT_naive':
            props_e = [('d', ''), ('vol', '')]
        else:
            props_e = props
        for cls, lab in (('III|strict', 'Yb(III), strict'), ('III|minimal', 'Yb(III), minimal'),
                         ('II|relaxed', 'Yb(II), LnS'), ('II|strict', 'Yb(II), LnSe, LnTe')):
            cells = []
            for pr, _ in props:
                if pr in dict(props_e) and pr in ed[e]['properties']:
                    r = ed[e]['properties'][pr]['edits'].get(e, {}).get('rho', {}).get(cls)
                    cells.append(F(r['rho'], 2) if r else '--')
                else:
                    cells.append('--')
            out.append(f'{dict((a, c) for a, _, c in EDITFILES)[e] if cls == "III|strict" else ""} {lab} & ' + ' & '.join(cells) + ' \\\\')
        out.append('\\addlinespace')
    out[-1:] = []
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table edit props: all cells', 'readout_edits_mp_omat.json properties.<P>.edits.<edit>.rho.<class|tier>.rho')
    return '\n'.join(out) + '\n'
