"""Tables of the training variants: efficacy per run, force read-outs, Yb(II) per-compound read-outs, data efficiency,
dose path, transplants, Nequix split, convergence audit."""
from common import *
import collections


class Data:
    def __init__(self):
        self.A = jload(os.path.join(R28, 'analysis.json'))
        self.CR = jload(os.path.join(R28, 'compound_readout.json'))
        self.CF = jload(os.path.join(R28, 'confirm_readout.json'))
        self.TR = renew_transplants(jload(os.path.join(R28, 'transplant_readout.json')))
        self.CA = jload(os.path.join(R28, 'convergence_audit.json'))
        self.S12 = jload(os.path.join(R12, 'seeds', 'summary.json'))
        self.A12 = jload(os.path.join(R12, 'analysis.json'))
        self.ana = collections.defaultdict(list)
        self.cr = collections.defaultdict(list)
        self.cf = collections.defaultdict(list)
        for r in self.A['runs']:
            renew_efficacy(r)       # also the same-seed copy, which only the seed-pair table shows
            if not skip_run(r):
                self.ana[skey(r)].append(r)
        for r in self.CR['runs']:
            if not skip_run(r):
                self.cr[skey(r)].append(r)
        for r in self.CF['runs']:
            if not skip_run(r):
                renew_further(r)
                self.cf[skey(r)].append(r)
        # The dose path at t = 1 is the frozen E_emb model of seed 20261106 (same weights); its per-compound
        # read-out of the original seven compounds is the E_emb run of that seed in compound_readout.json.
        self.cr['dose_t1.00'] = [r for r in self.CR['runs'] if r['variant'] == 'E_emb' and r['seed'] == 's20261106']
        assert len(self.cr['dose_t1.00']) == 1
        self.t12 = self._edits_initial_seeds()

    def _edits_initial_seeds(self):
        """E_emb and E_elem runs of the three earlier seeds: rho, per family, r_III, r_II, dF_test, dF_val."""
        out = {'E_emb': [], 'E_elem': []}
        sdirs = {'20261106 (frozen)': None, '20261110': 's20261110', '20261111': 's20261111'}
        for k, sd in sdirs.items():
            ps = self.S12['per_seed'][k]
            ana = self.A12 if sd is None else jload(os.path.join(R12, 'seeds', sd, 'analysis.json'))
            for e in ('E_emb', 'E_elem'):
                d = ps[e]
                seed = 's' + k.split(' ')[0]
                q, pf = new_efficacy(e, seed, d['rho_per_family'])
                f_S = d['S'] / new_S(e, seed, d['S'])
                out[e].append({
                    'seed': k.split(' ')[0], 'rho': q, 'per_family': [pf[f] for f in FAMS],
                    'r_III': d['r_III'] * f_S, 'r_II': d['r_II'] * f_S,
                    'dF_test': ana['collateral']['S_edit_test'][e]['rise_nonYb_meV_A'],
                    'dF_val': ana['collateral']['S_val'][e]['rise_nonYb_meV_A'], 'dF_free': None})
        return out


def run_record(r):
    e = r['efficacy']
    rho = e.get('rho', e.get('injected'))
    s4 = r.get('step4') or {}
    c = r.get('collateral') or {}
    yf = r.get('yb_free')
    return {'seed': seednum(r['seed']), 'rho': rho, 'per_family': [e['per_family'][f] for f in FAMS],
            'r_III': s4.get('r_III'), 'r_II': s4.get('r_II'),
            'dF_test': c.get('S_edit_test', {}).get('rise_nonYb_meV_A'),
            'dF_val': c.get('S_val', {}).get('rise_nonYb_meV_A'),
            'dF_free': yf['rise_meV_A'] if yf else None}


def run_list(D, v):
    """All runs of variant v (initial-edit seeds first for E_emb, E_elem)."""
    out = []
    if v in D.t12:
        out += [dict(x, src12=True) for x in D.t12[v]]
    seen = {x['seed'] for x in out}
    # analysis.json also reads the three initial-edit runs of E_emb and E_elem; keep one record per seed
    out += [run_record(r) for r in D.ana.get(v, []) if seednum(r['seed']) not in seen]
    return out


def dfmt(x, nd=1, plus=True):
    return '--' if x is None else S(x, nd, plus)


# --------------------------------------------------------------- efficacy and force read-outs
def tab_variant_summary(D):
    out = ['\\begin{tabular}{lrccccccc}', '\\toprule',
           'Variant & Runs & $\\rho$ & per family & $r_{\\mathrm{III}}$ & $r_{\\mathrm{II}}$ & $\\Delta F_{\\mathrm{test}}$ & $\\Delta F_{\\mathrm{val}}$ & $\\Delta F_{\\mathrm{free}}$ \\\\',
           '\\midrule']
    allv = ['E_emb', 'E_emb_boot', 'E_emb_cap20', 'E_emb_cap10', 'E_emb_distill', 'E_emb_n1', 'E_emb_n10', 'E_emb_n100',
            None, 'E_elem', 'site_int1', 'site_int0', 'site_prod0', 'site_prod1', None,
            'FT_naive', 'FT_naive_lr1e-04', 'FT_readout', 'FT_naive_n1', 'FT_naive_n10', 'FT_naive_n100', None,
            'ctrl_Tm_emb', 'ctrl_rand128', 'ctrl_rand128_shared', None,
            'R_emb', 'R_elem', None, 'E_emb_mpa', 'E_emb_mpa_ext', 'N_emb', 'N_emb_skip', 'N_emb_nbr', 'N_emb_part_skip',
            'N_emb_part_nbr']
    for v in allv:
        if v is None:
            out.append('\\addlinespace')
            continue
        rl = run_list(D, v)
        rho = [x['rho'] for x in rl]
        pf = [y for x in rl for y in x['per_family']]
        r3 = [x['r_III'] for x in rl if x['r_III'] is not None]
        r2 = [x['r_II'] for x in rl if x['r_II'] is not None]
        ft = [x['dF_test'] for x in rl if x['dF_test'] is not None]
        fv = [x['dF_val'] for x in rl if x['dF_val'] is not None]
        ff = [x['dF_free'] for x in rl if x['dF_free'] is not None]
        masked = v in ('E_emb', 'E_emb_boot', 'E_emb_cap20', 'E_emb_cap10', 'E_emb_distill', 'E_emb_n1', 'E_emb_n10',
                       'E_emb_n100', 'E_elem', 'site_int0', 'site_int1', 'site_prod0', 'site_prod1', 'E_emb_mpa',
                       'E_emb_mpa_ext', 'N_emb', 'N_emb_skip', 'N_emb_nbr', 'N_emb_part_skip', 'N_emb_part_nbr')
        out.append(' & '.join([
            vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else ''), str(len(rl)), mmm(rho, 3),
            f'{F(min(pf), 2)} to {F(max(pf), 2)}',
            mmm(r3, 2) if r3 else '--', mmm(r2, 2) if r2 else '--',
            mmm(ft, 1, True) if ft else 'n/a', mmm(fv, 1, True) if fv else 'n/a',
            mmm(ff, 1, True) if ff else ('unchanged' if masked else 'n/a')]) + ' \\\\')
    # E_ref, one run of the initial edit stage
    rho_ref, per_ref = eref_efficacy()
    pf = [per_ref[f] for f in FAMS]
    out.append('\\addlinespace')
    out.append(' & '.join([r'\Eref{} (replay)', '1', F(rho_ref, 3), f'{F(min(pf), 2)} to {F(max(pf), 2)}', '--', '--',
                           P(D.A12['collateral']['S_edit_test']['E_ref']['rise_nonYb_meV_A'], 1),
                           P(D.A12['collateral']['S_val']['E_ref']['rise_nonYb_meV_A'], 1),
                           P(D.A12['S_probe']['E_ref']['rise_Ybfree_meV_A'], 1)]) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table variants: Eref row', 'results/edits_initial/analysis.json rho.E_ref, collateral.<set>.E_ref.rise_nonYb_meV_A, S_probe.E_ref.rise_Ybfree_meV_A')
    note('Supp. Table variants: all cells', 'results/edits/analysis.json runs[variant].{efficacy.rho|injected, efficacy.per_family, step4.r_III, step4.r_II, collateral.S_edit_test|S_val.rise_nonYb_meV_A, yb_free.rise_meV_A}; E_emb and E_elem also results/edits_initial/seeds/summary.json per_seed and seeds/<seed>/analysis.json')
    return '\n'.join(out) + '\n'


def rows_per_run(D):
    """Rows of the longtable: every run."""
    out = []
    first = True
    order = [('E_emb', None), ('E_emb_boot', None), ('E_emb_cap20', None), ('E_emb_cap10', None), ('E_emb_distill', None),
             ('E_emb_n1', None), ('E_emb_n10', None), ('E_emb_n100', None), ('E_elem', None), ('site_int1', None),
             ('site_int0', None), ('site_prod0', None), ('site_prod1', None), ('FT_naive', None),
             ('FT_naive_lr1e-04', None), ('FT_readout', None), ('FT_naive_n1', None), ('FT_naive_n10', None),
             ('FT_naive_n100', None), ('ctrl_Tm_emb', None), ('ctrl_rand128', None), ('ctrl_rand128_shared', None),
             ('dose_t0.25', None), ('dose_t0.50', None), ('dose_t0.75', None), ('dose_t1.25', None),
             ('R_emb', None), ('R_elem', None), ('E_emb_mpa', None), ('E_emb_mpa_ext', None), ('N_emb', None),
             ('N_emb_skip', None), ('N_emb_nbr', None), ('N_emb_part_skip', None), ('N_emb_part_nbr', None)]
    n = 0
    for v, _ in order:
        if not first:
            out.append('\\addlinespace')
        first = False
        rl = run_list(D, v)
        for x in rl:
            n += 1
            masked = v not in ('FT_naive', 'FT_naive_lr1e-04', 'FT_readout', 'FT_naive_n1', 'FT_naive_n10',
                               'FT_naive_n100', 'ctrl_Tm_emb', 'ctrl_rand128', 'ctrl_rand128_shared', 'R_emb', 'R_elem')
            seed = x['seed'] + ('$^{*}$' if x.get('src12') and x['seed'] != '20261106' else '') + (
                '$^{\\ddagger}$' if x.get('src12') and x['seed'] == '20261106' else '')
            out.append(' & '.join([
                vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else ''), seed, F(x['rho'], 3),
                ' & '.join(F(y, 2) for y in x['per_family']),
                F(x['r_III'], 2) if x['r_III'] is not None else '--', F(x['r_II'], 2) if x['r_II'] is not None else '--',
                dfmt(x['dF_test']), dfmt(x['dF_val']),
                dfmt(x['dF_free']) if x['dF_free'] is not None else ('unch.' if masked else '--')]) + ' \\\\')
    return '\n'.join(out) + '\n', n


# --------------------------------------------------------------- Yb(II) per compound
def _count_tol(summ, key='n_in_place_by_tol'):
    return [summ[key][t] for t in ('0.01', '0.02', '0.03')]


def _tstr(c):
    if c.get('T') is None or c.get('T_unstable'):
        return 'unst.'
    return F(c['T'], 2)


def yb2_stats(runs, keys, getcmp, getsum):
    """Aggregates over runs: counts, MAEs, per-compound displacement."""
    res = {}
    res['n_runs'] = len(runs)
    tols = [[], [], []]
    ts = [[], [], []]
    nT = []
    over = []
    mae_p, mae_e = [], []
    closer = []
    wo_p, wo_e = [], []
    for r in runs:
        sm = getsum(r)
        for i, t in enumerate(('0.01', '0.02', '0.03')):
            tols[i].append(sm['n_in_place_by_tol'][t])
        for i, t in enumerate(('0.5', '0.75', '0.9')):
            ts[i].append(sm['n_transferred_by_T'][t])
        nT.append(sm['n_T_stable'])
        over.append(sm['n_overshoot'])
        mae_p.append(sm['mae_parent'])
        mae_e.append(sm['mae_edit'])
        cm = getcmp(r)
        closer.append(sum(abs(cm[k]['err_edit']) < abs(cm[k]['err_parent']) for k in keys))
        ok = [k for k in keys if k != KEY_YBCL2]
        wo_p.append(mean([abs(cm[k]['err_parent']) for k in ok]))
        wo_e.append(mean([abs(cm[k]['err_edit']) for k in ok]))
    res.update(dict(tols=tols, ts=ts, nT=nT, over=over, mae_p=mae_p, mae_e=mae_e, closer=closer, wo_p=wo_p, wo_e=wo_e))
    return res


def _flat(vals):
    return [v for v in vals]


def tab_yb2_seven(D):
    variants = [v for _, g in VARIANT_GROUPS for v in g]
    out = ['\\begin{tabular}{lcccccccccc}', '\\toprule',
           'Variant & Runs & In place & Transferred & $T$ stable & Over- & MAE, parent $\\to$ edit & Closer & '
           'MAE without YbCl$_2$ & YbCl$_2$ & YbH$_2$ \\\\',
           ' & & 0.01/0.02/0.03 & $T \\ge$ 0.5/0.75/0.9 & & shoot & & & parent $\\to$ edit & disp. ($T$) & disp. ($T$) \\\\',
           '\\midrule']
    for gi, (gname, g) in enumerate(VARIANT_GROUPS):
        for v in g:
            runs = D.cr.get(v, [])
            if not runs:
                out.append(f'{vdisp(v)} & 0 & \\multicolumn{{9}}{{l}}{{not in the per-compound read-out; see the dose path table}} \\\\')
                continue
            st_ = yb2_stats(runs, ORIG7, lambda r: r['compounds']['II'], lambda r: r['summary_common']['II'])
            cells = [vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else ''), str(st_['n_runs']),
                     '/'.join(rng_i(t) for t in st_['tols']), '/'.join(rng_i(t) for t in st_['ts']),
                     rng_i(st_['nT']), rng_i(st_['over']),
                     f"{F(mean(st_['mae_p']))} $\\to$ {F(mean(st_['mae_e']))}", '--' if v.startswith('ctrl') else rng_i(st_['closer']),
                     f"{F(mean(st_['wo_p']))} $\\to$ {F(mean(st_['wo_e']))}"]
            for k in (KEY_YBCL2, KEY_YBH2):
                disp = mean([r['compounds']['II'][k]['displacement'] for r in runs])
                tv = [r['compounds']['II'][k] for r in runs]
                stable = [c['T'] for c in tv if c.get('T') is not None and not c.get('T_unstable')]
                tt_ = F(mean(stable), 2) if stable else 'unst.'
                cells.append(f'{P(disp)} ({tt_})')
            out.append(' & '.join(cells) + ' \\\\')
        if gi < len(VARIANT_GROUPS) - 1:
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table Yb(II) seven: all cells', 'results/edits/compound_readout.json runs[].summary_common.II.{n_in_place_by_tol,n_transferred_by_T,n_T_stable,n_overshoot,mae_parent,mae_edit}, runs[].compounds.II.<key>.{displacement,T,T_unstable,err_parent,err_edit}')
    return '\n'.join(out) + '\n'


def tab_yb2_nine(D):
    variants = [v for _, g in VARIANT_GROUPS for v in g]
    out = ['\\begin{tabular}{lcccccccccc}', '\\toprule',
           'Variant & Runs & In place & Transferred & Over- & MAE, parent $\\to$ edit & Closer & '
           'MAE without Yb$_4$Cl$_6$O & Yb$_4$Cl$_6$O & Yb(H$_2$N)$_2$ & YbB$_6$ \\\\',
           ' & & 0.01/0.02/0.03 & $T \\ge$ 0.5/0.75/0.9 & shoot & & & parent $\\to$ edit & disp. ($T$) & disp. ($T$) & disp. ($T$) \\\\',
           '\\midrule']
    for gi, (gname, g) in enumerate(VARIANT_GROUPS):
        for v in g:
            runs = D.cf.get(v, [])
            if not runs:
                out.append(f'{vdisp(v)} & 0 & \\multicolumn{{9}}{{l}}{{not relaxed}} \\\\')
                continue
            keys = FURTHER
            st_ = yb2_stats(runs, keys, lambda r: r['compounds'], further_summary)
            wo_p, wo_e = [], []
            for r in runs:
                ok = [k for k in keys if k != KEY_YB4CL6O]
                wo_p.append(mean([abs(r['compounds'][k]['err_parent']) for k in ok]))
                wo_e.append(mean([abs(r['compounds'][k]['err_edit']) for k in ok]))
            cells = [vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else ''), str(st_['n_runs']),
                     '/'.join(rng_i(t) for t in st_['tols']), '/'.join(rng_i(t) for t in st_['ts']),
                     rng_i(st_['over']),
                     f"{F(mean(st_['mae_p']))} $\\to$ {F(mean(st_['mae_e']))}", '--' if v.startswith('ctrl') else rng_i(st_['closer']),
                     f"{F(mean(wo_p))} $\\to$ {F(mean(wo_e))}"]
            for k in (KEY_YB4CL6O, '4347867', '2311005'):
                disp = mean([r['compounds'][k]['displacement'] for r in runs])
                stable = [r['compounds'][k]['T'] for r in runs if r['compounds'][k].get('T') is not None
                          and not r['compounds'][k].get('T_unstable')]
                tt_ = F(mean(stable), 2) if stable else 'unst.'
                cells.append(f'{P(disp)} ({tt_})')
            out.append(' & '.join(cells) + ' \\\\')
        if gi < len(VARIANT_GROUPS) - 1:
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table Yb(II) nine: all cells', 'results/edits/confirm_readout.json runs[].compounds.<key>.{displacement,T,T_unstable,err_parent,err_edit} over FURTHER; Yb(MnSb)2 from results/refs_v2/20261226_v1 and 20261226_v2_models compare.json')
    return '\n'.join(out) + '\n'


def tab_yb2_subsets(D):
    subs = [[k for k in FURTHER if k not in IN_EDIT], [k for k in FURTHER if k != KEY_YB4CL6O],
            [k for k in FURTHER if k not in IN_EDIT and k != KEY_YB4CL6O]]
    assert [len(s) for s in subs] == [6, 7, 5]
    out = ['\\begin{tabular}{lcccccccccc}', '\\toprule',
           'Variant & \\multicolumn{3}{c}{Not in the edit data (6)} & \\multicolumn{3}{c}{Without Yb$_4$Cl$_6$O (7)} & '
           '\\multicolumn{3}{c}{Neither (5)} \\\\',
           '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
           ' & in place & $T \\ge 0.75$ & MAE & in place & $T \\ge 0.75$ & MAE & in place & $T \\ge 0.75$ & MAE \\\\',
           '\\midrule']
    # drop the empty last column spec
    out[0] = '\\begin{tabular}{lccccccccc}'
    for gi, (gname, g) in enumerate(VARIANT_GROUPS):
        for v in g:
            runs = D.cf.get(v, [])
            if not runs:
                continue
            cells = [vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else '')]
            for ks in subs:
                sm = [further_summary(r, ks) for r in runs]
                ip = [s['n_in_place_by_tol']['0.02'] for s in sm]
                tr = [s['n_transferred_by_T']['0.75'] for s in sm]
                me = [s['mae_edit'] for s in sm]
                mp = [s['mae_parent'] for s in sm]
                cells += [rng_i(ip), rng_i(tr), f'{F(mean(mp))} $\\to$ {F(mean(me))}']
            out.append(' & '.join(cells) + ' \\\\')
        if gi < len(VARIANT_GROUPS) - 1:
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table Yb(II) subsets: all cells', 'results/edits/confirm_readout.json runs[].compounds, subsets of FURTHER')
    return '\n'.join(out) + '\n'


def tab_disp(D, which):
    keys = ORIG7 if which == 7 else FURTHER
    names = ORIG7_NAME if which == 7 else FURTHER_NAME
    src = D.cr if which == 7 else D.cf
    out = ['\\begin{tabular}{l' + 'r' * len(keys) + '}', '\\toprule',
           'Variant & ' + ' & '.join(names[k] + ('$^{*}$' if k in IN_EDIT else '') for k in keys) + ' \\\\', '\\midrule']
    for gi, (gname, g) in enumerate(VARIANT_GROUPS):
        for v in g:
            runs = src.get(v, [])
            if not runs:
                continue
            cells = []
            for k in keys:
                c = [r['compounds']['II'][k] if which == 7 else r['compounds'][k] for r in runs]
                cells.append(P(mean([x['displacement'] for x in c])))
            out.append(vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else '') + ' & ' + ' & '.join(cells) + ' \\\\')
        if gi < len(VARIANT_GROUPS) - 1:
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    # gaps of the parent M_MP
    r0 = (D.cr if which == 7 else D.cf)['E_emb'][0]
    gaps = [(r0['compounds']['II'][k] if which == 7 else r0['compounds'][k])['gap'] for k in keys]
    return '\n'.join(out) + '\n', gaps


def tab_heldout(D):
    out = ['\\begin{tabular}{lcccc}', '\\toprule',
           'Variant & Runs & $T$ stable & $T \\ge 0.75$ & MAE, parent $\\to$ edit \\\\', '\\midrule']
    for gi, (gname, g) in enumerate(VARIANT_GROUPS):
        for v in g:
            runs = D.cr.get(v, [])
            if not runs or v.startswith('ctrl') or v.startswith('dose'):
                continue
            sm = [r['summary_common']['III'] for r in runs]
            out.append(' & '.join([
                vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else ''), str(len(runs)),
                rng_i([s['n_T_stable'] for s in sm]), rng_i([s['n_transferred_by_T']['0.75'] for s in sm]),
                f"{F(mean([s['mae_parent'] for s in sm]))} $\\to$ {F(mean([s['mae_edit'] for s in sm]))}"]) + ' \\\\')
        if gi < len(VARIANT_GROUPS) - 1 and gi not in (3, 4):
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table held-out: all cells', 'results/edits/compound_readout.json runs[].summary_common.III.{n_T_stable,n_transferred_by_T,mae_parent,mae_edit}')
    return '\n'.join(out) + '\n'


# --------------------------------------------------------------- data efficiency, dose path
def train_summary(label, seed):
    p = os.path.join(R28, label, seed, 'train', f'{label}_summary.json')
    return jload(p)


def rows_dataeff(D):
    out = []
    ca = {r['run']: r for r in D.CA['runs']}
    for fam, lab in (('E_emb', 'E_emb'), ('FT_naive', 'FT_naive')):
        for suffix, npar in (('_n1', 1), ('_n10', 10), ('_n100', 100), ('', 467)):
            v = lab + suffix
            for x in run_list(D, v):
                seed = 's' + x['seed']
                tr = None
                if (v + '/' + seed) in ca:
                    tr = train_summary(v, seed)
                    nfr = tr['data']['n_train']
                    npr = tr['data']['n_train_parents']
                    be = ca[v + '/' + seed]['best_epoch']
                    er = ca[v + '/' + seed]['epochs_run']
                    stop = 'limit' if ca[v + '/' + seed]['stop_reason'] == 'max_epochs' else 'early'
                else:
                    nfr = '--'
                    npr = npar
                    be = '--'
                    er = '--'
                    stop = '--'
                out.append(' & '.join([vdisp(v), str(npr), str(nfr), x['seed'], str(be), str(er), stop, F(x['rho'], 3),
                                       dfmt(x['dF_test']), dfmt(x['dF_val']),
                                       dfmt(x['dF_free']) if x['dF_free'] is not None else 'unch.']) + ' \\\\')
        out.append('\\addlinespace')
    out = out[:-1]
    note('Supp. Table data efficiency: training frames and parents', 'results/edits/<variant>/s<seed>/train/<variant>_summary.json data.{n_train,n_train_parents}; best epoch and epochs run: convergence_audit.json runs[]')
    return '\n'.join(out) + '\n'


def tab_dose(D):
    out = ['\\begin{tabular}{lcccccccc}', '\\toprule',
           '$t$ & $\\rho$ & per family & $\\Delta F_{\\mathrm{test}}$ & $\\Delta F_{\\mathrm{val}}$ & In place (7; 8) & MAE (7; 8) & '
           'YbCl$_2$ & YbH$_2$ \\\\', '\\midrule']
    for t in ('0.25', '0.50', '0.75', '1.00', '1.25'):
        v = 'dose_t' + t
        if t == '1.00':
            # frozen E_emb run of seed 20261106: efficacy and force read-outs from the initial-edit summary, per-compound
            # read-out of the original seven from the E_emb run of that seed in compound_readout.json
            rl = [run_list(D, 'E_emb')[0]]  # frozen seed 20261106
            cr = D.cr[v][0]
            cf = D.cf[v][0]
            ip7 = cr['summary_common']['II']['n_in_place_by_tol']['0.02']
            ip9 = further_summary(cf)['n_in_place_by_tol']['0.02']
            cells = [t, F(rl[0]['rho'], 3), f"{F(min(rl[0]['per_family']), 2)} to {F(max(rl[0]['per_family']), 2)}",
                     dfmt(rl[0]['dF_test']), dfmt(rl[0]['dF_val']), f'{ip7}; {ip9}',
                     f"{F(cr['summary_common']['II']['mae_edit'])}; {F(further_summary(cf)['mae_edit'])}",
                     P(cr['compounds']['II'][KEY_YBCL2]['displacement']), P(cr['compounds']['II'][KEY_YBH2]['displacement'])]
            out.append(' & '.join(cells) + ' \\\\')
            continue
        r = D.ana[v][0]
        x = run_record(r)
        cr = D.cr[v][0]
        cf = D.cf[v][0]
        ip7 = cr['summary_common']['II']['n_in_place_by_tol']['0.02']
        ip9 = further_summary(cf)['n_in_place_by_tol']['0.02']
        cells = [t, F(x['rho'], 3), f"{F(min(x['per_family']), 2)} to {F(max(x['per_family']), 2)}",
                 dfmt(x['dF_test']), dfmt(x['dF_val']), f'{ip7}; {ip9}',
                 f"{F(cr['summary_common']['II']['mae_edit'])}; {F(further_summary(cf)['mae_edit'])}",
                 P(cr['compounds']['II'][KEY_YBCL2]['displacement']), P(cr['compounds']['II'][KEY_YBH2]['displacement'])]
        out.append(' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table dose: t = 1.00 row', 'results/edits_initial/seeds/summary.json per_seed["20261106 (frozen)"].E_emb.{rho,rho_per_family}; compound_readout.json runs[variant=E_emb, seed=s20261106].{summary_common.II.n_in_place_by_tol,summary_common.II.mae_edit,compounds.II.<key>.displacement}; confirm_readout.json runs[tag=dose_E_emb__s20261106__dose_t1_00]')
    note('Supp. Table dose: t row values', 'analysis.json runs[variant=dose_E_emb]; compound_readout.json and confirm_readout.json runs[variant=dose_E_emb]')
    return '\n'.join(out) + '\n'


# --------------------------------------------------------------- transplants and Nequix split
def tab_transplant(D):
    t = D.TR
    names = [('mp_to_mpa_delta', 'update of the \\MMP{} edit added to the row of \\MMPA{}'),
             ('mp_to_mpa_row', 'row of the \\MMP{} edit written into \\MMPA{}'),
             ('mpa_to_mp_delta', 'update of the \\MMPA{} edit added to the row of \\MMP{}'),
             ('mpa_to_mp_row', 'row of the \\MMPA{} edit written into \\MMP{}')]
    out = ['\\begin{tabular}{lccccccc}', '\\toprule',
           'Transplant (recipient) & $\\rho$ & per family & Own set converged & MAE on \\Sexp{} (3) & MAE on Yb(III) (31) & '
           '$T \\ge 0.75$ & MAE on Yb(II) (7), in place; $T \\ge 0.75$ \\\\', '\\midrule']
    ca = t['common']['all_models']
    for k, lab in names:
        m = t['models'][k]
        e = m['efficacy']
        pf = [e['per_family'][f] for f in FAMS]
        s3 = ca['S_exp'][k]
        s31 = ca['III'][k]
        s7 = ca['II'][k]
        out.append(' & '.join([
            lab, P(e['rho'], 3), f'{F(min(pf), 2)} to {F(max(pf), 2)}'.replace('$-$', '$-$'),
            f"{m['n_own_converged']}/{m['n_own_records']}",
            f"{F(s3['mae_parent'])} $\\to$ {F(s3['mae_edit'])}",
            f"{F(s31['mae_parent'])} $\\to$ {F(s31['mae_edit'])}",
            f"{s31['n_transferred_by_T']['0.75']}/{s31['n_T_stable']}",
            f"{F(s7['mae_parent'])} $\\to$ {F(s7['mae_edit'])}, {s7['n_in_place_by_tol']['0.02']}/{s7['n']}; "
            f"{s7['n_transferred_by_T']['0.75']}/{s7['n_T_stable']}"]) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    note('Supp. Table transplant: all cells', 'results/edits/transplant_readout.json models.<m>.{efficacy.rho,efficacy.per_family,n_own_converged,n_own_records}, common.all_models.{S_exp,III,II}.<m>.{mae_parent,mae_edit,n_transferred_by_T,n_T_stable,n_in_place_by_tol}')
    return '\n'.join(out) + '\n'


def nequix_split(D):
    """Rho per seed, additivity residuals, direction counts."""
    seeds = ['s20261106', 's20261110', 's20261111']
    rho = {}
    for v in ('N_emb', 'N_emb_part_skip', 'N_emb_part_nbr', 'N_emb_skip', 'N_emb_nbr'):
        rho[v] = {x['seed']: x['rho'] for x in (run_record(r) for r in D.ana[v])}
    rows = []
    for s in seeds:
        sd = seednum(s)
        full, a, b = rho['N_emb'][sd], rho['N_emb_part_skip'][sd], rho['N_emb_part_nbr'][sd]
        rows.append((sd, full, a, b, a + b, rho['N_emb_skip'][sd], rho['N_emb_nbr'][sd]))
    out = ['\\begin{tabular}{lcccccc}', '\\toprule',
           'Seed & both rows (\\texttt{N\\_emb}) & self-connection row copied & neighbour row copied & sum of the two & '
           'self-connection row trained alone & neighbour row trained alone \\\\', '\\midrule']
    for r in rows:
        out.append(r[0] + ' & ' + ' & '.join(F(x, 3) for x in r[1:]) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    tab1 = '\n'.join(out) + '\n'

    # additivity and direction per compound and seed
    def disp(src, v, key, cls):
        res = {}
        for r in src[v]:
            c = r['compounds'][cls][key] if cls else r['compounds'][key]
            res[seednum(r['seed'])] = c['displacement']
        return res

    groups = []
    cr, cf = D.cr, D.cf
    sets = [('S$_{\\mathrm{exp}}$ Yb members (3 compounds)', cr, 'S_exp', list(D.CR['common_sets']['nequix_mp']['S_exp'])),
            ('Held-out Yb(III) (40 compounds)', cr, 'III', list(D.CR['common_sets']['nequix_mp']['III'])),
            ('Original Yb(II) (7)', cr, 'II', list(D.CR['common_sets']['nequix_mp']['II'])),
            ('Further Yb(II) (8)', cf, None, FURTHER)]
    res = []
    for lab, src, cls, keys in sets:
        resid, absfull, same, n = [], [], 0, 0
        resid_signed = []
        for k in keys:
            f_ = disp(src, 'N_emb', k, cls)
            a_ = disp(src, 'N_emb_part_skip', k, cls)
            b_ = disp(src, 'N_emb_part_nbr', k, cls)
            for sd in f_:
                r_ = f_[sd] - (a_[sd] + b_[sd])
                resid.append(abs(r_))
                resid_signed.append(r_)
                absfull.append(abs(f_[sd]))
                n += 1
                same += (a_[sd] * b_[sd] > 0)
        res.append((lab, n, mean(resid_signed), mean(resid), max(resid), mean(absfull), same))
    out = ['\\begin{tabular}{lccccc}', '\\toprule',
           'Compounds & Pairs of compound and seed & mean residual (\\AA) & mean $|$residual$|$ (\\AA) & max $|$residual$|$ (\\AA) & '
           'mean $|$full$|$ (\\AA) \\\\', '\\midrule']
    for lab, n, ms, ma, mx, mf, same in res:
        out.append(f'{lab} & {n} & {P(ms)} & {F(ma)} & {F(mx)} & {F(mf)} \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    tab2 = '\n'.join(out) + '\n'
    out = ['\\begin{tabular}{lcc}', '\\toprule', 'Compounds & Pairs of compound and seed & Rows move the bond the same way \\\\',
           '\\midrule']
    for lab, n, ms, ma, mx, mf, same in res:
        out.append(f'{lab} & {n} & {same}/{n} \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    tab3 = '\n'.join(out) + '\n'
    note('Supp. Table Nequix split: additivity and direction', 'compound_readout.json runs[variant=N_emb|N_emb_part_skip|N_emb_part_nbr].compounds.{S_exp,III,II}.<key>.displacement; confirm_readout.json runs[...].compounds.<key>.displacement; residual = full - (skip + nbr) per seed and compound')
    return tab1, tab2, tab3, res


# --------------------------------------------------------------- reverse, parents, edit data: one table
def tab_families(D, which):
    """Reverse edits, other parents, edit data: efficacy, held-out Yb(III), Yb(II) errors."""
    groups = [('Reverse edits of \\MOMAT{}', ['R_emb', 'R_elem']),
              ('Other parents', ['E_emb_mpa', 'N_emb', 'N_emb_skip', 'N_emb_nbr', 'N_emb_part_skip', 'N_emb_part_nbr']),
              ('Row edit of \\MMP{} on other data', ['E_emb', 'E_emb_cap20', 'E_emb_cap10', 'E_emb_distill'])]
    groups = [groups[which]]
    out = ['\\begin{tabular}{lcccccc}', '\\toprule',
           'Variant & $\\rho$ & Held-out Yb(III), $T \\ge 0.75$ & MAE Yb(III), parent $\\to$ edit & '
           'MAE Yb(II), 7 & MAE Yb(II), 8 & Closer than parent (7; 8) \\\\', '\\midrule']
    for gi, (gname, g) in enumerate(groups):
        for v in g:
            rl = run_list(D, v)
            rho = [x['rho'] for x in rl]
            cr = D.cr[v]
            cf = D.cf[v]
            sm = [r['summary_common']['III'] for r in cr]
            s7 = [r['summary_common']['II'] for r in cr]
            s9 = [further_summary(r) for r in cf]
            cl7 = [sum(abs(r['compounds']['II'][k]['err_edit']) < abs(r['compounds']['II'][k]['err_parent']) for k in ORIG7) for r in cr]
            cl9 = [sum(abs(r['compounds'][k]['err_edit']) < abs(r['compounds'][k]['err_parent']) for k in FURTHER) for r in cf]
            out.append(' & '.join([
                vdisp(v) + ('$^{\\dagger}$' if v.startswith('R_') else ''), mmm(rho, 3),
                f"{rng_i([s['n_transferred_by_T']['0.75'] for s in sm])}/{rng_i([s['n_T_stable'] for s in sm])}",
                f"{F(mean([s['mae_parent'] for s in sm]))} $\\to$ {F(mean([s['mae_edit'] for s in sm]))}",
                f"{F(mean([s['mae_parent'] for s in s7]))} $\\to$ {F(mean([s['mae_edit'] for s in s7]))}",
                f"{F(mean([s['mae_parent'] for s in s9]))} $\\to$ {F(mean([s['mae_edit'] for s in s9]))}",
                f'{rng_i(cl7)}; {rng_i(cl9)}' if not v.startswith('ctrl') else '--']) + ' \\\\')
        if gi < len(groups) - 1:
            out.append('\\addlinespace')
    out += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(out) + '\n'


# --------------------------------------------------------------- convergence audit
def rows_audit(D):
    out = []
    first = True
    cur = None
    n = 0
    for r in D.CA['runs']:
        # Variant and seed come from the run folder (<variant>/s<seed>), as in the other tables of the edits.
        # The fields `label` and `order_seed` of the audit file differ from it in three rows: the continuation
        # run E_emb_mpa_ext carries the label E_emb_mpa, and the three E_emb_boot runs (bootstrap seeds
        # 20261106, 20261110, 20261111) share the data-order seed 20261106.
        lab, sdir = r['run'].split('/')
        if not (sdir.startswith('s') and sdir[1:].isdigit()):
            raise SystemExit(f'convergence_audit.json: unexpected run folder {r["run"]!r}')
        seed = sdir[1:]
        if cur is not None and lab != cur:
            out.append('\\addlinespace')
        cur = lab
        n += 1
        gain = r.get('gain_last_window_pct')
        out.append(' & '.join([
            vdisp(lab), seed, 'limit' if r['stop_reason'] == 'max_epochs' else 'early stop',
            str(r['epochs_run']), str(r['best_epoch']), f"{r['start_val_loss']:.4f}", f"{r['best_val_loss']:.4f}",
            (f'{gain:.3f}' if gain is not None else '--')]) + ' \\\\')
    note('Supp. Table training audit: all cells', 'results/edits/convergence_audit.json runs[].{run (variant and seed),stop_reason,epochs_run,best_epoch,start_val_loss,best_val_loss,gain_last_window_pct}', n)
    return '\n'.join(out) + '\n', n
