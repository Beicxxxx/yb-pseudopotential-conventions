"""Write all generated SI tables (paper/si/tab_*.tex) and the numbers file.

Usage (repository root): python scripts/si_gen/gen_all.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import gen_eval as GE
import gen_edits as GD
import gen_ln as GL
import gen_qe as GQ


def extra_tables(D):
    out = {}
    # ---- same-seed pair on two GPUs
    rows = []
    for seed, gpu in (('s20261112', 'NVIDIA A16 (Vultr)'), ('s20261112_hw2', 'NVIDIA RTX 4060 laptop')):
        r = [x for x in D.A['runs'] if x['variant'] == 'E_emb' and x['seed'] == seed][0]
        t = jload(os.path.join(R28, 'E_emb', seed, 'train', 'E_emb_summary.json'))
        rows.append((gpu, t['model_sha256'][:8], t['epochs_run'], t['best_epoch'], r['efficacy']['rho'],
                     r['step4']['r_II'], r['step4']['r_III'], r['collateral']['S_edit_test']['rise_nonYb_meV_A']))
    t = ['\\begin{tabular}{lccccccc}', '\\toprule',
         'GPU & SHA-256 of the model (first 8) & Epochs run & Best epoch & $\\rho$ & $r_{\\mathrm{III}}$ & $r_{\\mathrm{II}}$ & '
         '$\\Delta F_{\\mathrm{test}}$ \\\\', '\\midrule']
    for g, h, e, b, rho, r2, r3, dft in rows:
        t.append(f'{g} & \\texttt{{{h}}} & {e} & {b} & {rho:.7f} & {r3:.5f} & {r2:.5f} & {P(dft, 3)} \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    out['seedpair'] = '\n'.join(t) + '\n'
    cr = {r['seed']: r for r in D.CR['runs'] if r['variant'] == 'E_emb' and r['seed'].startswith('s20261112')}
    mx, n = 0.0, 0
    for cls in ('II', 'III', 'S_exp'):
        for k in cr['s20261112']['compounds'][cls]:
            a = cr['s20261112']['compounds'][cls][k].get('displacement')
            b = cr['s20261112_hw2']['compounds'][cls][k].get('displacement')
            if a is None or b is None:
                continue
            mx = max(mx, abs(a - b))
            n += 1
    out['seedpair_maxdisp'] = (mx, n, abs(rows[0][4] - rows[1][4]))
    note('Seed pair: max difference of the displacement, compounds counted',
         'compound_readout.json runs[E_emb, s20261112 and s20261112_hw2].compounds.{S_exp,III,II}.<key>.displacement', f'{mx:.2e} A over {n}')
    note('Seed pair: difference of rho', 'analysis.json runs[E_emb, s20261112 and _hw2].efficacy.rho', f'{abs(rows[0][4] - rows[1][4]):.1e}')

    # ---- force RMSE on non-Yb atoms, frozen runs (the absolute values of the former main-text table)
    models = [('mace_mp', '\\MMP'), ('E_emb', '\\Eemb'), ('E_elem', '\\Eelem'), ('E_emb_F', '\\EembF'), ('E_ref', '\\Eref')]
    t = ['\\begin{tabular}{lrrrrr}', '\\toprule', ' & ' + ' & '.join(m for _, m in models) + ' \\\\', '\\midrule']
    for sset, lab, key, rkey in (('S_edit_test', '\\Sedit{} test (649 frames)', 'F_rmse_nonYb_meV_A', 'rise_nonYb_meV_A'),
                                 ('S_val', '\\Sval{} (246 frames)', 'F_rmse_nonYb_meV_A', 'rise_nonYb_meV_A'),
                                 ('S_val', '\\Sval{} parent-disjoint (124 frames)', 'F_rmse_nonYb_parent_disjoint_meV_A',
                                  'rise_nonYb_parent_disjoint_meV_A')):
        cells = []
        for m, _ in models:
            c = D.A12['collateral'][sset][m]
            if m == 'mace_mp':
                cells.append(f'{c[key]:.1f}')
            else:
                cells.append(f'{c[key]:.1f} ({P(c[rkey], 1)})')
        t.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    out['forcerms'] = '\n'.join(t) + '\n'
    note('Force RMSE table (frozen runs): all cells', 'results/edits_initial/analysis.json collateral.{S_edit_test,S_val}.<model>.{F_rmse_nonYb_meV_A,rise_nonYb_meV_A,F_rmse_nonYb_parent_disjoint_meV_A,rise_nonYb_parent_disjoint_meV_A}')

    # ---- signed errors of the 13 compounds for the frozen edits (former main-text table) and s/S per compound
    ct = D.A12['central_table_signed_d_minus_exp']
    for k in ct:  # replaced reference
        if YBVO4 in k:
            for m in ct[k]:
                tag = m if m in D_NEW[YBVO4] else m.replace('mace_', '') + '__s20261106'
                if tag in D_NEW[YBVO4] and isinstance(ct[k][m], float):  # other keys (DFT) are not printed
                    ct[k][m] = D_NEW[YBVO4][tag] - D_EXP_NEW[YBVO4]
    cols = [('mace_mp', '\\MMP'), ('mace_omat', '\\MOMAT'), ('mace_E_emb', '\\Eemb'), ('mace_E_elem', '\\Eelem'),
            ('mace_E_ref', '\\Eref')]
    tex = {'Yb2O3': 'Yb$_2$O$_3$', 'YbPO4': 'YbPO$_4$', 'YbVO4': 'YbVO$_4$', 'YbO': 'YbO', 'YbS': 'YbS',
           'Yb2S3': 'Yb$_2$S$_3$', 'YbSe': 'YbSe', 'Yb2Se3': 'Yb$_2$Se$_3$', 'YbTe': 'YbTe', 'YbCl2': 'YbCl$_2$',
           'YbBr2': 'YbBr$_2$', 'YbH2': 'YbH$_2$', 'YbF3': 'YbF$_3$'}
    cls = {k: ('III' if k in ('Yb2O3', 'YbPO4', 'YbVO4', 'Yb2S3', 'Yb2Se3', 'YbF3') else 'II') for k in tex}
    t = ['\\begin{tabular}{llccccc}', '\\toprule', 'Compound & Class & ' + ' & '.join(m for _, m in cols) + ' \\\\', '\\midrule']
    keys = list(ct.keys())
    for i, k in enumerate(keys):
        nm = k.split(' ')[0]
        t.append(f"{tex[nm]} & {cls[nm]} & " + ' & '.join(P(ct[k][m]) for m, _ in cols) + ' \\\\')
        if nm in ('YbVO4', 'Yb2Se3'):
            t.append('\\addlinespace')
    t.append('\\midrule')
    for c_, lab in (('II', 'Mean absolute error, Yb(II) ($n = 7$)'), ('III', 'Mean absolute error, Yb(III) ($n = 6$)')):
        ks = [k for k in keys if cls[k.split(' ')[0]] == c_]
        t.append(f'{lab} & & ' + ' & '.join(f"{mean([abs(ct[k][m]) for k in ks]):.3f}" for m, _ in cols) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    out['mae'] = '\n'.join(t) + '\n'
    note('Signed error table (13 compounds, frozen edits): all cells', 'results/edits_initial/analysis.json central_table_signed_d_minus_exp.<compound>.{mace_mp,mace_omat,mace_E_emb,mace_E_elem,mace_E_ref}; class MAE computed from them')
    edits = [('E_emb', '\\Eemb'), ('E_elem', '\\Eelem'), ('E_emb_F', '\\EembF'), ('E_ref', '\\Eref')]
    t = ['\\begin{tabular}{lcccc}', '\\toprule', 'Compound & ' + ' & '.join(m for _, m in edits) + ' \\\\', '\\midrule']
    st4 = D.A12['step4']
    for e, _ in edits:
        st4[e]['S'] = new_S(e, 's20261106', st4[e]['S'])
    t.append('$S$ & ' + ' & '.join(P(st4[e]['S'], 4) for e, _ in edits) + ' \\\\')
    t.append('\\midrule')
    for k in ('YbO [9008772]', 'YbS [1538573]', 'YbSe [1539487]', 'YbTe [1539725]', 'YbCl2 [1534244]', 'YbBr2 [1534245]',
              'YbH2 [1538847]'):
        nm = k.split(' ')[0]
        cells = []
        for e, _ in edits:
            s_ = st4[e]['held_II']['per_compound'][k]
            cells.append(f"{P(s_, 4)} ({P(s_ / st4[e]['S'], 2)})")
        t.append(f'{tex[nm]} & ' + ' & '.join(cells) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    out['sS'] = '\n'.join(t) + '\n'
    note('s and s/S table (seven Yb(II) compounds, frozen edits): all cells', 'results/edits_initial/analysis.json step4.<edit>.S, step4.<edit>.held_II.per_compound.<compound>; s/S computed')

    # ---- bootstrap over parents
    t = ['\\begin{tabular}{lcccccc}', '\\toprule',
         'Bootstrap seed & Distinct parents of 467 & Training frames & $\\rho$ & per family & $\\Delta F_{\\mathrm{test}}$ & '
         '$\\Delta F_{\\mathrm{val}}$ \\\\', '\\midrule']
    for r in D.ana['E_emb_boot']:
        sd = r['seed']
        s = jload(os.path.join(R28, 'E_emb_boot', sd, 'train', 'E_emb_boot_summary.json'))
        x = GD.run_record(r)
        t.append(f"{seednum(sd)} & {s['data']['n_train_parents']} & {s['data']['n_train']} & {F(x['rho'])} & "
                 f"{F(min(x['per_family']), 2)} to {F(max(x['per_family']), 2)} & {P(x['dF_test'], 1)} & {P(x['dF_val'], 1)} \\\\")
    t += ['\\bottomrule', '\\end{tabular}']
    out['boot'] = '\n'.join(t) + '\n'
    note('Bootstrap table: distinct parents and frames', 'results/edits/E_emb_boot/s<seed>/train/E_emb_boot_summary.json data.{n_train_parents,n_train}')

    # ---- Yb-atom force RMSE
    t = ['\\begin{tabular}{lcccc}', '\\toprule',
         'Edit and run & \\multicolumn{2}{c}{\\Sedit{} test (649 frames)} & \\multicolumn{2}{c}{\\Sval{} (246 frames)} \\\\',
         '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', ' & parent & edit & parent & edit \\\\', '\\midrule']
    for v in ('E_emb', 'E_elem', 'FT_naive', 'FT_naive_lr1e-04', 'FT_readout', 'E_emb_mpa'):
        for r in D.ana[v]:
            c = r['collateral']
            t.append(f"{vdisp(v)}, {seednum(r['seed'])} & {c['S_edit_test']['parent_Yb_meV_A']:.1f} & "
                     f"{c['S_edit_test']['F_rmse_Yb_meV_A']:.1f} & {c['S_val']['parent_Yb_meV_A']:.1f} & "
                     f"{c['S_val']['F_rmse_Yb_meV_A']:.1f} \\\\")
        t.append('\\addlinespace')
    t = t[:-1] + ['\\bottomrule', '\\end{tabular}']
    out['ybforce'] = '\n'.join(t) + '\n'
    note('Yb-atom force RMSE table: all cells', 'analysis.json runs[].collateral.{S_edit_test,S_val}.{parent_Yb_meV_A,F_rmse_Yb_meV_A}')

    # ---- cell volume of the chlorides
    variants = [v for _, g in GD.VARIANT_GROUPS for v in g if not v.startswith('ctrl') and v not in ('dose_t1.00',)]
    t = ['\\begin{tabular}{lcc}', '\\toprule', 'Variant & YbCl$_2$ & Yb$_4$Cl$_6$O \\\\', '\\midrule']
    for gi, (gname, g) in enumerate(GD.VARIANT_GROUPS):
        if gname.startswith('Controls'):
            continue
        for v in g:
            if v == 'dose_t1.00':
                continue
            a = D.cr.get(v)
            b = D.cf.get(v)
            va = mean([r['compounds']['II'][KEY_YBCL2]['vol_change_pct'] for r in a]) if a else None
            vb = mean([r['compounds'][KEY_YB4CL6O]['vol_change_pct'] for r in b]) if b else None
            t.append(f"{vdisp(v)}{'$^{\\dagger}$' if v.startswith('R_') else ''} & {P(va, 1) if va is not None else '--'} & "
                     f"{P(vb, 1) if vb is not None else '--'} \\\\")
        t.append('\\addlinespace')
    t = t[:-1] + ['\\bottomrule', '\\end{tabular}']
    out['chloride'] = '\n'.join(t) + '\n'
    note('Chloride volume table: all cells', 'compound_readout.json runs[].compounds.II.1534244.vol_change_pct; confirm_readout.json runs[].compounds.1530721.vol_change_pct (mean over runs)')
    return out


def main():
    pairs = GE.load_pairs()
    rows = GE.compound_rows(pairs)
    ed = GE.load_edits()
    D = GD.Data()
    nf = {}
    t, n = GE.tab_members()
    ta, tb = GE.tab_members2()
    write('tab_members_a.tex', ta)
    write('tab_members_b.tex', tb)
    write('tab_skipped.tex', GE.tab_skipped())
    write('tab_yb2rej.tex', GE.tab_yb2_rejected())
    t, stats, counts, iii, ii3 = GE.tab_errors(pairs, rows)
    write('tab_errors.tex', t)
    write('tab_vsexp.tex', GE.tab_vs_exp(counts, stats))
    write('tab_delta.tex', GE.tab_delta(pairs))
    write('tab_eos.tex', GE.tab_eos(pairs))
    write('tab_perseries.tex', GE.tab_per_series_mace(pairs))
    write('tab_energy.tex', GE.tab_energy(pairs))
    write('tab_editseries.tex', GE.tab_edit_series(ed))
    write('tab_editprops.tex', GE.tab_edit_props(ed))
    eos = GE.eos_counts(pairs)
    # edit tables
    write('tab_runsum.tex', GD.tab_variant_summary(D))
    t, nruns = GD.rows_per_run(D)
    write('tab_runs_rows.tex', t)
    write('tab_yb2_seven.tex', GD.tab_yb2_seven(D))
    write('tab_yb2_nine.tex', GD.tab_yb2_nine(D))
    write('tab_yb2_subsets.tex', GD.tab_yb2_subsets(D))
    t, gaps7 = GD.tab_disp(D, 7)
    write('tab_disp7.tex', t)
    t, gaps9 = GD.tab_disp(D, 9)
    write('tab_disp9.tex', t)
    write('tab_heldout.tex', GD.tab_heldout(D))
    write('tab_dose.tex', GD.tab_dose(D))
    write('tab_dataeff_rows.tex', GD.rows_dataeff(D))
    write('tab_transplant.tex', GD.tab_transplant(D))
    t1, t2, t3, res = GD.nequix_split(D)
    write('tab_nqsplit.tex', t1)
    write('tab_nqadd.tex', t2)
    write('tab_nqdir.tex', t3)
    for i, nm in enumerate(('reverse', 'parents', 'editdata')):
        write(f'tab_fam_{nm}.tex', GD.tab_families(D, i))
    t, naudit = GD.rows_audit(D)
    write('tab_audit_rows.tex', t)
    ex = extra_tables(D)
    write('tab_seedpair.tex', ex['seedpair'])
    write('tab_boot.tex', ex['boot'])
    write('tab_ybforce.tex', ex['ybforce'])
    write('tab_chloride.tex', ex['chloride'])
    write('tab_forcerms.tex', ex['forcerms'])
    write('tab_mae.tex', ex['mae'])
    write('tab_sS.tex', ex['sS'])
    tdv, _ = GL.tab_divalent()
    write('tab_divalent.tex', tdv)
    tco, _ = GL.tab_coord()
    write('tab_coord.tex', tco)
    write('tab_qecore_main.tex', GQ.tab_qecore_main())
    write('tab_qecore_d.tex', GQ.tab_qecore_d())
    write('tab_qecore_err.tex', GQ.tab_qecore_err())
    write('tab_qespin.tex', GQ.tab_qespin())
    tqk, _qk = GQ.tab_qekconv()
    write('tab_qekconv.tex', tqk)
    tqc, _qc = GQ.tab_qechecks()
    write('tab_qechecks.tex', tqc)
    tql, _ql = GQ.tab_qeld1()
    write('tab_qeld1.tex', tql)
    info = dict(eos=eos, n_members=n, nruns=nruns, naudit=naudit, gaps7=gaps7, gaps9=gaps9, stats=stats, counts=counts,
                nq=res, seedpair=ex['seedpair_maxdisp'])
    # numbers file
    lines = ['# Numbers of the Supplementary Information (si/si.tex), new or changed',
             '',
             'Format: value | location | source. Every table cell of the generated files `paper/si/tab_*.tex` is written by',
             '`scripts/si_gen/gen_all.py` from the JSON and CSV files named below; no number is typed by hand there.',
             'Numbers typed in the text of si.tex are listed in the second part with the table or file they come from.',
             '', '## Generated tables (source keys)', '']
    seen = set()
    for v, loc, src in NUMLOG:
        key = (loc, src)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f'- {v} | {loc} | {src}')
    lines += ['', '## Counts recomputed for the text', '']
    for k, v in eos.items():
        lines.append(f'- {v[0]} of {v[1]} | Yb has the most extreme excess ({k[1]}, pair {k[0]}), series with three or more ranked lanthanides '
                     f'(Ce, Eu, Gd not ranked) | readout_{{mp_omat,mpa_omat}}.json properties.{k[1]}.a_vs_b.series.<s>.Delta, ranked_size')
    lines += ['']
    import json as _j
    _j.dump({k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()}) for k, v in info.items()},
            open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_info.json'), 'w'), default=str, indent=1)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'numbers_generated.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('done', n, nruns, naudit)
    print(eos)
    print(res)
    print(ex['seedpair_maxdisp'])


if __name__ == '__main__':
    main()
