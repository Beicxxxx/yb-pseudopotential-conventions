# Numbers of the Supplementary Information (si/si.tex), new or changed

Format: value | location | source. Every table cell of the generated files `paper/si/tab_*.tex` is written by
`scripts/si_gen/gen_all.py` from the JSON and CSV files named below; no number is typed by hand there.
Numbers typed in the text of si.tex are listed in the second part with the table or file they come from.

## Generated tables (source keys)

- 103 | Supp. Table members: number of COD entries | data/processed/edits/selections/S28_series.csv (rows)
- 5 | Supp. Table skipped entries: rows | S28_series_survey.csv column skipped (non-empty)
-  | Supp. Table errors: all cells | results/edits/eval/readout_<pair>.json compounds.rows[].d_<model>, d_exp; signed error = d - d_exp
- 1 (assert) | Supp. Table delta: Yb rank 1 in all 14 series and 5 pairs | readout_<pair>.json properties.d.a_vs_b.series.<s>.rank_Yb
- 0.033 to 0.172 | Supp. Table delta: minimum and maximum of Delta(Yb) | readout_<pair>.json properties.d.a_vs_b.series.<s>.Delta_Yb
-  | Supp. Table eos: class means | readout_mp_omat.json, readout_mpa_omat.json properties.<P>.a_vs_b.by_class.<class|tier>.mean_Delta_Yb
-  | Supp. Table energy: rms Gamma, range | readout_<pair>.json energy.a_vs_b.groups.<group>.{rms_Gamma,range_Gamma}
-  | Supp. Table edit series: all cells | results/edits/eval/readout_edits_{mp_omat,mpa_omat,nequix}.json properties.d.edits.<edit>.rho.<class|tier>.{rho,per_series}
-  | Supp. Table edit props: all cells | readout_edits_mp_omat.json properties.<P>.edits.<edit>.rho.<class|tier>.rho
-  | Supp. Table variants: Eref row | results/edits_initial/analysis.json rho.E_ref, collateral.<set>.E_ref.rise_nonYb_meV_A, S_probe.E_ref.rise_Ybfree_meV_A
-  | Supp. Table variants: all cells | results/edits/analysis.json runs[variant].{efficacy.rho|injected, efficacy.per_family, step4.r_III, step4.r_II, collateral.S_edit_test|S_val.rise_nonYb_meV_A, yb_free.rise_meV_A}; E_emb and E_elem also results/edits_initial/seeds/summary.json per_seed and seeds/<seed>/analysis.json
-  | Supp. Table Yb(II) seven: all cells | results/edits/compound_readout.json runs[].summary_common.II.{n_in_place_by_tol,n_transferred_by_T,n_T_stable,n_overshoot,mae_parent,mae_edit}, runs[].compounds.II.<key>.{displacement,T,T_unstable,err_parent,err_edit}
-  | Supp. Table Yb(II) nine: all cells | results/edits/confirm_readout.json runs[].compounds.<key>.{displacement,T,T_unstable,err_parent,err_edit} over FURTHER; Yb(MnSb)2 from results/refs_v2/20261226_v1 and 20261226_v2_models compare.json
-  | Supp. Table Yb(II) subsets: all cells | results/edits/confirm_readout.json runs[].compounds, subsets of FURTHER
-  | Supp. Table held-out: all cells | results/edits/compound_readout.json runs[].summary_common.III.{n_T_stable,n_transferred_by_T,mae_parent,mae_edit}
-  | Supp. Table dose: t = 1.00 row | results/edits_initial/seeds/summary.json per_seed["20261106 (frozen)"].E_emb.{rho,rho_per_family}; compound_readout.json runs[variant=E_emb, seed=s20261106].{summary_common.II.n_in_place_by_tol,summary_common.II.mae_edit,compounds.II.<key>.displacement}; confirm_readout.json runs[tag=dose_E_emb__s20261106__dose_t1_00]
-  | Supp. Table dose: t row values | analysis.json runs[variant=dose_E_emb]; compound_readout.json and confirm_readout.json runs[variant=dose_E_emb]
-  | Supp. Table data efficiency: training frames and parents | results/edits/<variant>/s<seed>/train/<variant>_summary.json data.{n_train,n_train_parents}; best epoch and epochs run: convergence_audit.json runs[]
-  | Supp. Table transplant: all cells | results/edits/transplant_readout.json models.<m>.{efficacy.rho,efficacy.per_family,n_own_converged,n_own_records}, common.all_models.{S_exp,III,II}.<m>.{mae_parent,mae_edit,n_transferred_by_T,n_T_stable,n_in_place_by_tol}
-  | Supp. Table Nequix split: additivity and direction | compound_readout.json runs[variant=N_emb|N_emb_part_skip|N_emb_part_nbr].compounds.{S_exp,III,II}.<key>.displacement; confirm_readout.json runs[...].compounds.<key>.displacement; residual = full - (skip + nbr) per seed and compound
- 81 | Supp. Table training audit: all cells | results/edits/convergence_audit.json runs[].{run (variant and seed),stop_reason,epochs_run,best_epoch,start_val_loss,best_val_loss,gain_last_window_pct}
- 1.94e-06 A over 50 | Seed pair: max difference of the displacement, compounds counted | compound_readout.json runs[E_emb, s20261112 and s20261112_hw2].compounds.{S_exp,III,II}.<key>.displacement
- 6.5e-07 | Seed pair: difference of rho | analysis.json runs[E_emb, s20261112 and _hw2].efficacy.rho
-  | Force RMSE table (frozen runs): all cells | results/edits_initial/analysis.json collateral.{S_edit_test,S_val}.<model>.{F_rmse_nonYb_meV_A,rise_nonYb_meV_A,F_rmse_nonYb_parent_disjoint_meV_A,rise_nonYb_parent_disjoint_meV_A}
-  | Signed error table (13 compounds, frozen edits): all cells | results/edits_initial/analysis.json central_table_signed_d_minus_exp.<compound>.{mace_mp,mace_omat,mace_E_emb,mace_E_elem,mace_E_ref}; class MAE computed from them
-  | s and s/S table (seven Yb(II) compounds, frozen edits): all cells | results/edits_initial/analysis.json step4.<edit>.S, step4.<edit>.held_II.per_compound.<compound>; s/S computed
-  | Bootstrap table: distinct parents and frames | results/edits/E_emb_boot/s<seed>/train/E_emb_boot_summary.json data.{n_train_parents,n_train}
-  | Yb-atom force RMSE table: all cells | analysis.json runs[].collateral.{S_edit_test,S_val}.{parent_Yb_meV_A,F_rmse_Yb_meV_A}
-  | Chloride volume table: all cells | compound_readout.json runs[].compounds.II.1534244.vol_change_pct; confirm_readout.json runs[].compounds.1530721.vol_change_pct (mean over runs)
- 36 rows, 25 trivalent | Supp. Table divalent: all cells | results/edits/divalent_ln_readout.json rows[].{formula,ln,valence,d_exp,error.<model>}; trivalent means computed from the rows with valence III
-  | Main Table divalent: all cells | results/edits/divalent_ln_readout.json summary.{Sm,Tm,Eu,Yb}.{n_values,n_negative,min,max,mean_mptrj_trained,mean_omat_trained}, summary.trivalent_members.{n_values,mean}; trivalent negative count and class means computed from rows
- 20 compounds | Supp. Table coord: all cells | results/edits/coord_readout.json rows[].{key,formula,cn_mean,d_exp,d.<model>,source.<model>}; mean errors: mp_and_omat.{n,mace_mp.mean_error,mace_omat.mean_error}, all_three.{n,mace_mp,mace_mpa,mace_omat}.mean_error
-  | Coordination text: counts | results/edits/coord_readout.json n_converged.<model>, mp_and_omat.{n,mp_minus_omat.{mean,min,max,n_positive},n_omat_closer}, all_three.{n,n_omat_closer}
- 7 compounds | Main Table qecore: all cells | results/edits/qe_core_readout.json with the distances of qe_core_readout_lowest.json <compound>.{valence,d_exp,d_yb2,d_yb3,d_mp_yb2_anchor,yb2_minus_yb3,mp_minus_omat}
- 7 compounds | Supp. Table qecore distances: all cells | results/edits/qe_core_readout.json with the distances of qe_core_readout_lowest.json <compound>.{key,n_atoms,d_exp,d_yb2,d_yb3,d_mp_yb2_anchor,d_mace_mp,d_mace_omat,last_pressure_kbar_yb2,last_pressure_kbar_yb3}; k grid from results/edits/qe_core/meta.json <compound>.kpts
- 7 compounds | Supp. Table qecore errors: all cells | results/edits/qe_core_readout.json with the distances of qe_core_readout_lowest.json <compound>.{d_exp,d_yb2,d_yb3,d_mp_yb2_anchor,d_mace_mp,d_mace_omat,yb2_minus_yb3,mp_minus_omat}; errors computed as d - d_exp
- 7 compounds | Supp. Table qespin: all cells | results/edits/qe_core_readout_lowest.json
- 16 values | Supp. Table qekconv: all cells | results/edits/qe_core_readout.json with the distances of qe_core_readout_lowest.json {YbSe,YbO}.kconv.{yb2,yb3}.{4,8,12,16}
- 0.00053 A | Supp. Table qekconv: largest change from 12 to 16 points per direction | results/edits/qe_core_readout.json with the distances of qe_core_readout_lowest.json {YbSe,YbO}.kconv.{yb2,yb3}.{16} - .{12}
- 14 rows | Supp. Table qechecks: all cells | results/edits/qe_checks_readout.json compounds.<compound>.<yb2|yb3>.{production_d,spin,spinscf,spin_minus_production,spinscf_minus_production,cut90_minus_production,eos90_minus_production,rst,rst_minus_production}}
- 0.0103 | Supp. Table qechecks: largest |Delta d| spin | results/edits/qe_checks_readout.json
- 0.0036 | Supp. Table qechecks: largest |Delta d| 90/720 Ry | results/edits/qe_checks_readout.json
- 0.0032 | Supp. Table qechecks: largest |Delta d| restart | results/edits/qe_checks_readout.json
- 0.1400 | Supp. Table qechecks: largest |P| after restart (kbar) | results/edits/qe_checks_readout.json
- 8 rows | Supp. Table qeld1: all cells | results/edits/qe_checks_readout.json ld1.<yb2|yb3>.transferability[].ps_minus_ae_mry
- {'yb2': {'l0': ([-4.06], [-4.06]), 'l1': ([-1.935], [-1.935]), 'l2': ([0.805], [0.805]), 'l3': ([-0.255], [])}, 'yb3': {'l0': ([-4.38], [-4.38]), 'l1': ([-2.2], [-2.2]), 'l2': ([0.6], [0.6]), 'l3': ([-0.74], [])}} | Supp. text qeld1: log-derivative poles (AE, PS) in Ry at r = 2.8 bohr | results/edits/qe_checks_readout.json ld1.<tag>.logder.channels

## Counts recomputed for the text

- 11 of 12 | Yb has the most extreme excess (lnB0, pair MACE), series with three or more ranked lanthanides (Ce, Eu, Gd not ranked) | readout_{mp_omat,mpa_omat}.json properties.lnB0.a_vs_b.series.<s>.Delta, ranked_size
- 10 of 12 | Yb has the most extreme excess (lnk_on, pair MACE), series with three or more ranked lanthanides (Ce, Eu, Gd not ranked) | readout_{mp_omat,mpa_omat}.json properties.lnk_on.a_vs_b.series.<s>.Delta, ranked_size
- 12 of 12 | Yb has the most extreme excess (d, pair MACE), series with three or more ranked lanthanides (Ce, Eu, Gd not ranked) | readout_{mp_omat,mpa_omat}.json properties.d.a_vs_b.series.<s>.Delta, ranked_size
- 12 of 12 | Yb has the most extreme excess (lnB0, pair MACE-MPA), series with three or more ranked lanthanides (Ce, Eu, Gd not ranked) | readout_{mp_omat,mpa_omat}.json properties.lnB0.a_vs_b.series.<s>.Delta, ranked_size
- 10 of 12 | Yb has the most extreme excess (lnk_on, pair MACE-MPA), series with three or more ranked lanthanides (Ce, Eu, Gd not ranked) | readout_{mp_omat,mpa_omat}.json properties.lnk_on.a_vs_b.series.<s>.Delta, ranked_size
- 12 of 12 | Yb has the most extreme excess (d, pair MACE-MPA), series with three or more ranked lanthanides (Ce, Eu, Gd not ranked) | readout_{mp_omat,mpa_omat}.json properties.d.a_vs_b.series.<s>.Delta, ranked_size

