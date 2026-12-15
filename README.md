# DirectSHAM

Pipeline for constructing mock DESI BGS catalogues from the Uchuu simulation
using direct subhalo abundance matching (SHAM), and measuring their
two-point clustering statistics.

## Overview

The pipeline populates Uchuu dark matter subhaloes with observed DESI BGS
galaxies using a modified SHAM procedure that directly inherits photometric
properties from the data. The resulting mock catalogues reproduce the BGS
selection function by construction and can be compared directly with the data
using the same analysis tools.

The method is described in Cole et al. (2026, MNRAS submitted).

## Branches, versions and reproducibility

| Ref | Contents |
|-----|----------|
| tag `cwr-dec2026` (c0d30eb) | Code as used for the paper version submitted to DESI Collaboration Wide Review (Om0 = 0.313, Iron FastSpecFit K-corrections in `kcorr_data`) |
| branch `bgs-faint` | Current development: extension to BGS-FAINT, Loa model-only colours and K-corrections, Om0 = 0.315 |

**Reproducing the CWR results.** A separate worktree at the tag,
`~/DirectSHAM-cwr`, holds frozen copies of the analysis modules
(`catalogue_analysis.py`, `kcorrections.py`, `rootfinders.py`, `cosmology.py`,
`redshift_weights.py`) as they were when the CWR catalogues were made; before
running anything there, `source ~/DirectSHAM-cwr/cwr_env.sh` (after
`cosmodesi_env`) so that neither the `bgs-faint` checkout nor `~/ShaunColeDESI`
is on the import path. The CWR data products under `$DATA_DIR/16thNov/` and
`kcorr_data` are read-only. Provenance (module md5s, environment, LSS code
snapshot) is in `~/cwr_provenance/`.

On `bgs-faint` the analysis modules live in `pipeline/` (imported from
`~/ShaunColeDESI` on 10 Dec 2026); the pipeline no longer depends on
`~/ShaunColeDESI`.

## Structure

```
DirectSHAM/
├── pipeline/                   # Core Python scripts (see below)
├── notebooks/                  # Exploratory and visualisation notebooks
├── logs/                       # Log files (not tracked by git)
└── README.md
```

Data files live under `$DATA_DIR` (defined in `config.py`), currently:
```
/global/cfs/cdirs/desi/users/smcole/DirectSHAM/16thNov/
```
with model-specific files in a subdirectory named by the model parameters,
e.g. `N_neigh_lum50/seed000_sig_lgv0.24_0.42_fc0.00_al0.03_hm_ahm/` for the current
default model. The suffix records the assembly-history proxies: `_hm_ahm` means
`Halfmass_Scale` for both colour and α_v (see *Assembly-history proxies*).

Lightcone model files live in a parallel directory,
`/global/cfs/cdirs/desi/users/smcole/DirectSHAM/16thNov/lightcone_sig_lgv{REF}_{SLOPE}_fc{FC}_al{AL}{suffix}/`,
e.g. `lightcone_sig_lgv0.24_0.42_fc0.00_al0.03_hm_ahm/` for the current default
(built Dec 3 2026; the CWR version is under `6thOct/lightcone_sig_lgv0.18_0.30_fc0.00_al0.00/`).

## Getting started (new users / new simulations)

1. Clone the repository into your home directory:
   ```bash
   git clone https://github.com/ShaunMCole/DirectSHAM.git ~/DirectSHAM
   ```
   The K-correction and colour look-up files used by `MockCode.py` are reached
   through `pipeline/data`, a symlink tracked in the repository that points to
   `/global/cfs/cdirs/desi/users/smcole/DirectSHAM/kcorr_data` (readable by
   group `desi`). These are the CWR (Iron FastSpecFit) files; the Loa
   model-only set is in `kcorr_loa_model/` and is selected by the
   `--kcorr_dir` option of the catalogue scripts (see *Input catalogues and
   K-corrections*). Copy a directory and repoint the symlink only if you need
   your own version.
2. Edit `pipeline/config.py`. Everything machine-, data- or simulation-specific
   lives there. At minimum:
   - `DATA_DIR` / `DATA_DATE` — **must point to a directory you can write to**;
     outputs are organised beneath it automatically.
   - For a different simulation: `LBOX`, `FRAC_BOX`, `UCHUU_HALODIR_TEMPLATE`,
     `SNAPSHOT_INDEX`, `UCHUU_COLUMNS`, the simulation cosmology used in
     `make_checkpoint.py`, `MIN_VPEAK` and `MIN_LOG_MVIR` (resolution limits),
     and the distance-dependent Vpeak trimming polynomial in
     `MockCode.pre_sort_subhalos` (tuned to Uchuu's resolution and volume:
     it discards subhaloes too small to be matched at their distance).
3. Shared inputs (data catalogue, fordata/formock randoms, K-correction files)
   can be read from Shaun's `DATA_DIR` by members of the `desi` group, or
   copied/symlinked into your own `DATA_DIR`.
4. Set up the environment (see *Computing environment*) and run the pipeline
   with `run_pipeline.sh` (see *Typical workflow*).

**Reproducibility:** the Vpeak-scatter deviates are drawn from
`np.random.default_rng((seed_fcolour, obs_seed))`, so rebuilding a model gives
an identical checkpoint, and different observer seeds get independent scatter
realisations. Checkpoints made before 30 Nov 2026 used numba's per-thread RNG
inside a parallel loop and are independent, unrepeatable realisations
(statistically equivalent). Colour matching in `make_mock.py` is deterministic
given the checkpoint.

**Cost:** each model requires a full checkpoint (~35 min on a 400 GB compute
node for Uchuu), a mock (~minutes, login node) and clustering. The checkpoint
step dominates and must be rerun whenever a scatter parameter, the observer
seed or the colour proxy changes; only `N_neigh_lum` and the colour-matching
choices in `make_mock.py` can be varied without it.

**Status (Dec 2026):** default model σ_v = (0.24, 0.42), α_v = 0.03,
σ_col = 0, `Halfmass_Scale` as the assembly-history proxy for both α_v and
colour (adopted Dec 2 2026). Red/blue clustering is very good for
−20.5 ≲ M_r ≲ −18.5; residuals are a too-small red–blue gap at M_r < −21.5 and
too-weak red ξ₂ on 2–6 Mpc/h at the faint end, consistent with no explicit
satellite-quenching term. A second observer seed (obs_seed=123) and the
seven-snapshot lightcone have been built for this model (Dec 3 2026).

## Pipeline scripts

### Configuration

| File | Description |
|------|-------------|
| `config.py` | Central configuration: data paths, default parameters, cosmology, lightcone shell definitions |
| `pipeline_utils.py` | Shared utilities: `setup_logging()`, `make_paths()`, `make_lightcone_paths()`, `write_fits_meta()` |
| `MockCode.py` | Core SHAM engine: shell-by-shell matching, FracZpeak computation, two-parameter colour matching |

### Input catalogues and K-corrections

The look-up tables and K polynomials are read from and written to
`kcorrections.KCORR_DIR` (default `./data`, i.e. the CWR `kcorr_data` via the
symlink); `kcorrections.set_kcorr_dir()` or a script's `--kcorr_dir` option
redirects every read and write. Likewise `redshift_weights.set_wz_dir()` for the
redshift-failure weight tables `wz_{N,S}.fits`.

| Script | Node | Description |
|--------|------|-------------|
| `catalogue_analysis.py`, `kcorrections.py`, `redshift_weights.py`, `rootfinders.py`, `cosmology.py` | — | Analysis modules (selection limits, colour look-up, K-corrections, zmax/zmin/zfmax, redshift-failure weights); `cosmology.py` imports the single definition in `config.py` |
| `make_fsf_training.py` | compute | Builds the training table from the Loa FastSpecFit catalogues: model-only rest-frame 0.1(g−r) and K-corrections from fixed observed bands (g, r, z, W1), avoiding FSF's nearest-band switches at z ≈ 0.30 and 0.40 |
| `make_kcorr.py` | compute | Colour look-up tables and K polynomials (r, optionally g z W1) into a chosen directory, running `kcorrections.construct_colour_table` unchanged; `--source iron` reproduces `kcorr_data` (with `--cosmology_om0 0.313`), `--source loa` builds `kcorr_loa_model`; `--compare_to` checks files against another directory (look-up tables exactly, polynomials by max \|ΔK\|) |
| `augment_bgs.py` | compute | Augmented BGS-BRIGHT catalogue (port of `Augment_BGS_cat.ipynb`): look-up colours, g r z W1 absolute magnitudes, redshift-failure weights, zmax/zmin, zfmax (BGS-FAINT limit), vmax; `--kcorr_dir` required; `--cosmology_om0` for regression tests only |
| `make_faint_catalogue.py` | compute | BGS-FAINT catalogue from the BGS_ANY clustering and full catalogues, with selection checks, rest-frame colours/magnitudes (`--kcorr_dir`) and Tractor shape parameters (`--vacshape`) |
| `compare_catalogues.py` | login/compute | Column-by-column comparison of two FITS catalogues (exact or `--atol`); used for all regression tests |
| `compare_augmented.py` | login | Galaxy-by-galaxy comparison of two augmented catalogues: changes in colour, M_r, zmax, zfmax and the red-sequence peak vs redshift |

### BGS-FAINT

| Script | Node | Description |
|--------|------|-------------|
| `faint_selection.py` | — | BGS-FAINT selection: r limits, colour-dependent fibre-magnitude limit, checks against `catalogue_analysis.selection()` |
| `faint_zmap.py` | — | `FaintBrightZMap`: z_faint ↔ z_bright at fixed M^SHAM (global K-correction at 0.1(g−r)=0.77 plus Q e-correction) |
| `check_bgs_cuts.py`, `inspect_faint.py` | login | Verify the FAINT/BRIGHT cuts against BGS_ANY_full; column and range inspection |
| `compare_faint_bright.py` | login | Diagnostic: evolution control (BRIGHT galaxies with zmax ≥ z_f,hi in a target and a lower shell) and FAINT galaxies against volume-weighted BRIGHT donors, shell to shell (not the slice algorithm); fibre-magnitude diagnostics; `--kcorr_dir` should match the catalogues; `--fsf none` skips the Iron FSF overlay |
| `plot_donor_schematic.py` | login | Explanatory figure: placing the donor shell for a FAINT slice, (a) one colour, (b) two extreme colours, with the real K polynomials |
| `make_fibre_table.py` | login (shifter) | Fibre-flux fraction table (FIBERFLUX/FLUX vs Tractor profile), computed exactly as legacypipe DR9 does: run in `shifter --image=legacysurvey/legacypipe:DR9.6.7` |
| `fibre_flux.py` | — | `FibreFraction` interpolates the table (reproduces catalogue FIBERFLUX_R to ≈ 0.1%); `rescale_radius` (fixed physical size); `add_vac_shapes` |
| `check_fibre_flux.py` | login | Predicted vs catalogue FIBERFLUX_R, by MORPHTYPE |
| `check_checkpoint_trim.py` | login | How deep a checkpoint must be: n_vis(z) for BRIGHT (zmax) and BRIGHT+FAINT (zfmax) by 1/Vmax (optionally BRIGHT from the fordata randoms), the global rank limit n_vis·V_sim, the lowest scattered Vpeak needed and the fraction the default trim curve removes, using an existing checkpoint where it is complete; writes the table for `make_checkpoint.py --trim rank` |
| `clone_photometry.py` | — | Observed g, r, z, W1, fibre magnitude, fibre colour and FAINT selection for galaxies moved to a new redshift (differential K and e-corrections); own-redshift and ABSMAG-route tests |

The FAINT mocks will use the same scheme as BRIGHT: narrow target **slices**
(200 or more), each cloned from a wider volume-limited donor **shell** of
SHAM classes (galaxies with the same e-corrected M_r and 0.1(g−r)) that are FAINT
at the slice redshift. Plans, results and status:
see the wiki page *BGS-FAINT*.

### Mock construction (cut-sky)

| Script | Node | Description |
|--------|------|-------------|
| `make_random.py` | login | Constructs the fordata random catalogue using the Cole (2011) clone method with a ±Δz=0.03 redshift window and Metropolis–Hastings boundary correction |
| `make_checkpoint.py` | compute | Reads Uchuu subhaloes in parallel, computes cosmological and redshift-space redshifts, computes FracZpeak, applies Vpeak-dependent scatter, recomputes FracZpeak on the post-scatter ordering, masks to survey footprint, and writes a checkpoint file (~35 min). Subhaloes the SHAM cannot reach are trimmed by distance: `--trim poly` (default, the CWR Vpeak(dist) curve), `--trim rank` (keep i1 ≤ margin·n_vis(dist)·V_sim from a `check_checkpoint_trim.py` table; the filename gets `--checkpoint_tag`, which `make_mock.py` must also be given) or `--trim none` |
| `make_mock.py` | login | Runs shell-by-shell SHAM to match subhaloes to random catalogue galaxies, optionally with two-parameter colour matching via assembly history |
| `split_ngcsgc.py` | login | Splits mock, data and random catalogues into NGC/SGC by galactic latitude; updates FSKY metadata correctly for each cap |
| `inspect_mocks.py` | login | Diagnostic plots comparing mock and data distributions (sky, redshift, photometric, halo properties, jackknife dN/dz) |
| `check_mpeak_scale.py` | login | Diagnostic: central/satellite statistics of log₁₀(Mpeak_Scale) at fixed Vpeak in a checkpoint; used to calibrate σ_col |

### Lightcone mock construction

Produces an onion-shell lightcone mock by stacking cut-sky mocks from seven
Uchuu snapshots.  The observer is always at the box centre (obs_seed=0);
all snapshots share this position so the geometry is consistent.  Shell
boundaries are applied to the real-space redshift Z (not Zobs).

| Script | Node | Description |
|--------|------|-------------|
| `make_checkpoint_snap.py` | compute | As `make_checkpoint.py` but takes `--snapshot` to select the Uchuu snapshot; writes to the lightcone model directory. Run once per snapshot (~30–60 min each). |
| `make_mock_snap.py` | login | As `make_mock.py` but reads from the lightcone checkpoint and writes a full-redshift-range shell mock per snapshot. |
| `make_lightcone.py` | login | Reads the seven shell mocks, applies real-space redshift cuts, vstacks them, splits into NGC/SGC, and writes the final lightcone catalogues. |
| `run_lightcone.sh` | see stages | Driver: `--stage checkpoint` (compute; skips snapshots already done; snapshot 45 linked to the cut-sky checkpoint; `--snaps "..."` to split across nodes), `--stage mock`, `--stage assemble` (login). Model from `config.py` |

**Lightcone shells** (from `LIGHTCONE_SHELLS` in `config.py`):

| Shell | z range | Snapshot | z_snap |
|-------|---------|----------|--------|
| 0 | 0.000–0.045 | 50 | 0.00 |
| 1 | 0.045–0.140 | 47 | 0.09 |
| 2 | 0.140–0.245 | 45 | 0.19 |
| 3 | 0.245–0.365 | 43 | 0.30 |
| 4 | 0.365–0.460 | 41 | 0.43 |
| 5 | 0.460–0.525 | 40 | 0.49 |
| 6 | 0.525–0.600 | 39 | 0.56 |

Boundaries lie midway between neighbouring snapshot redshifts (since Dec 3
2026; previously 0/0.05/0.10/0.25/0.40/0.45/0.50 with snapshots 50–40).

**Workflow:**
```bash
cd ~/DirectSHAM/pipeline
# 1. Checkpoints (compute node, ~35 min per snapshot; snapshot 45 is linked to
#    the cut-sky checkpoint). Resumable; split across two nodes if wanted:
bash run_lightcone.sh --stage checkpoint --snaps "50 47 45 43"
bash run_lightcone.sh --stage checkpoint --snaps "41 40 39"
#    The subhalo count grows with redshift: snapshot 40 (2.37e9 subhaloes)
#    runs out of memory at --mem=400GB, so request the whole node (--mem=0)
#    for snapshots 40 and 39.
# 2. Shell mocks, N then S for each snapshot (login node)
bash run_lightcone.sh --stage mock
# 3. Assemble lightcone and split NGC/SGC (login node)
bash run_lightcone.sh --stage assemble
```

### Stellar mass and SFR augmentation

| Script | Node | Description |
|--------|------|-------------|
| `add_stellar_masses.py` | login | Matches CIGALE and FSF VACs to a mock or BGS data catalogue via TARGETID; fills unmatched objects with donor-based stellar masses; writes `*_augmented.fits` output. Pass `--cat` to augment any catalogue (e.g. master BGS data file) instead of a mock |
| `vacmatching.py` | — | Library of donor-matching functions used by `add_stellar_masses.py`: `find_bad_rows`, `assign_donors_first_pass` (KD-tree in Zobs/Mr/colour space), `assign_donors_second_pass`, `add_provenance_flags` |
| `propagate_stellar_masses.py` | login | Propagates LOGM, LOGSFR, cigflag, LOGMSTAR, SFR, fsfflag from the master augmented BGS catalogue to a list of other files (mocks, randoms, NGC/SGC subsets) via TARGETID join. Writes in-place atomically |
| `propagate_stellar_masses.sh` | compute | Shell script driving `propagate_stellar_masses.py` for all 8 files in correct order (smallest first); must run on compute node (400GB) |
| `inspect_stellar_masses.py` | login | Diagnostic plots for the stellar-mass augmented catalogues: CIGALE vs FSF M*, Mr vs M*, colour vs sSFR. **Paper: Fig. 13** |
| `plot_mstar_ssfr.py` | login | M* vs sSFR hexbin plots for CIGALE and FSF, with a candidate SF/Q cut overlaid; used to define sSFR-based sample selections |
| `plot_nz_mstar.py` | login | Comoving number density n(z) [h³ Mpc⁻³] for Mr and M* threshold samples; used to choose M* cuts matched to Mr samples. **Paper: Fig. 14** |
| `plot_cigale_chi2.py` | login | CHI2 distribution diagnostic: shows that CIGALE incompleteness is entirely from CHI2>2 (poor WISE photometry for faint dwarfs) |
| `confusion_matrix_sfq.py` | login | Computes and displays the confusion matrix between the SF/Q (CIGALE sSFR) and red/blue (colour) classifications in stellar mass bins |

### Clustering measurement

**Critical rule:** randoms MUST receive identical selection cuts to data and
mock — ALL cuts: redshift, magnitude, colour, stellar mass, SF/passive. Randoms
are clones of real galaxies carrying all the same columns; applying different
cuts gives wrong dN/dz and biased clustering.

| Script | Node | Description |
|--------|------|-------------|
| `measure_clustering.py` | compute | Data clustering: magnitude/redshift cuts to data and randoms, PIP inverse-bitwise weights, njack=60 |
| `measure_mock_clustering.py` | compute | Mock clustering: same cuts to mock and randoms, unit weights, Zobs→Z, njack=0 |
| `measure_mock_clustering_colour.py` | compute | Red/blue colour-split mock clustering; colour cut applied to both mock AND randoms |
| `measure_clustering_mstar.py` | compute | Data and mock xi for Mr/CIGALE/FSF stellar mass threshold samples; `--sfq {sf,passive}` applies log(sSFR)=-11 cut to galaxies AND randoms |
| `measure_wp_cigale_bins.py` | compute | w(r_p) for all 19 KP CIGALE stellar mass × redshift bins; uses LOGM (CIGALE) column, not LOGMSTAR (FSF). `--mode mock --real_space` instead measures the mock real-space ξ(r) (sample selected and positioned on the real-space Z; randoms cut identically) into `<bin>_real/`, for the Table 2 bias |
| `measure_lss_clustering.py` | compute | LSS large-scale sample clustering (Mr_LSS - 5log h < -20.7, 0.1 < z < 0.3; no K- or e-correction). `--cutsky` for cut-sky mock |
| `run_all_clustering.sh` | compute | Luminosity-threshold clustering for all 5 standard Mr samples; data (skipped if already present; `--skip_data`) and mock (`--skip_mock`). Defaults = current default model |
| `run_sfq_clustering.sh` | compute | Drives all 20 SF/passive clustering runs (5 samples × 2 splits × data+mock) |
| `run_cigale_clustering.sh` | compute | Drives all 38 KP CIGALE stellar mass bin × redshift bin clustering runs (19 bins × data+mock) for Table 2 |

### Visualisation (paper figures)

| Script | Paper figure | Description |
|--------|-------------|-------------|
| `S5PanelClustering1.py` | Fig. 8 | ξ₀ and ξ₂ for four constant-σ_v models vs data, five luminosity bins |
| `S5PanelClustering2.py` | Fig. 9 | ξ₀ and ξ₂ for the tuned luminosity-dependent scatter model (default σ_{v,0}=0.24, σ_{v,1}=0.42, α_v=0.03, `Halfmass_Scale`). Options: `--seed2` (second observer seed), `--alpha2`, `--ref/--ref2`, `--slope/--slope2` (compare two models), `--lightcone` |
| `compute_hod.py` | Fig. 10 | Mean halo occupation distribution ⟨N⟩ vs Mhost for each Mr threshold sample |
| `S5PanelColourClustering2.py` | Fig. 11 | Red/blue ξ₀ and ξ₂ for data and mock across five luminosity bins (Mr<-21.5 to -17.5). Model from `config.py` defaults; optional σ_col argument; honours the `DIRECTSHAM_*PROXY` variables |
| `compute_bias.py` | Fig. 12 | Linear bias b vs Mr threshold for full, red and blue samples (data circles, mock squares) |
| `inspect_stellar_masses.py` | Fig. 13 | CIGALE vs FSF stellar mass comparison: 2D histogram, median, 5th–95th percentile |
| `plot_nz_mstar.py` | Fig. 14 | n(z) for Mr and M* threshold samples: CIGALE and FSF curves |
| `compare_clustering_mstar.py` | Fig. 15 | Five-panel ξ₀ and ξ₂ for CIGALE and FSF stellar mass threshold samples; CIGALE red, FSF green |
| `compare_clustering_sfq.py` | Fig. 16 | ξ₀ and ξ₂ for star-forming and quenched subsamples, four stellar mass bins (CIGALE sSFR) |
| `S5PanelClustering2.py` (lightcone) | Fig. 17 | Lightcone mock ξ₀ and ξ₂ vs data, five luminosity bins |
| `plot_lss_clustering.py` | Fig. 18 | LSS sample ξ₀ and ξ₂: data (black/grey), lightcone mock (red), cut-sky mock (blue) |
| `compare_clustering.py` | — | Single-panel ξ₀ and ξ₂ for one or more mocks vs data; takes explicit file paths — general-purpose diagnostic |
| `compare_clustering_colour.py` | — | Flexible CLI-driven red/blue clustering comparison for bright samples (diagnostic; paper uses `S5PanelColourClustering2.py`) |
| `compare_clustering_faint.py` | — | Five-panel ξ₀ and ξ₂ for faint samples (Mr<-19.5 to -17.5) with vpeak-dependent scatter models; uses `DATA_DATE_DIR` and `make_paths()`. Also appears in the filesystem as `compare_clustering_vpeak_scatter.py` (same file) |
| `compare_clustering_colour_faint.py` | — | As `compare_clustering_faint.py` but red/blue colour split; uses `DATA_DATE_DIR` and `make_paths()` |
| `compare_lss_selections.py` | — | Diagnostic: compares the LSS no-kcorr and pipeline absolute-magnitude sample definitions over 0.1<z<0.3; plots n(z), overlap fraction, and colour distributions |
| `check_halo_completeness.py` | — | Diagnostic: checks whether each Uchuu halo file is self-contained with respect to parent-satellite relationships; run once after a new snapshot is downloaded |
| `plot_cigale_bin_clustering.py` | — | s²ξ₀(s): data vs mock for all 19 KP CIGALE bins; 3×2 panel layout |
| `plot_cigale_bin_wp.py` | — | w(r_p): data vs mock for all 19 KP CIGALE bins; 3×2 panel layout |
| `compute_cigale_stats.py` | — | Median halo masses, satellite fractions and bias for all 19 KP CIGALE bins; LaTeX table. Default: bias from ξ₀(s) with the Kaiser factor. `--real_space` (**Table 2**): bias from the mock real-space ξ(r) = b² D² ξ_lin(r), fitted over 10–40 Mpc/h, mock only |
| `compute_cigale_stats_wp.py` | — | Bias from w(r_p) via Abel transform; b² = w(r_p)/w_lin(r_p) fitted over 2–20 Mpc/h; LaTeX table output |

### Orchestration

| Script | Node | Description |
|--------|------|-------------|
| `run_pipeline.sh` | see stages | One model end to end. `--stage checkpoint` (compute), `--stage mock` (make_mock N then S + NGC/SGC split; login OK), `--stage clustering` (mock clustering, 5 Mr samples; compute), or `--stage all`. Options: `--obs_seed --sig_lgv_ref --sig_lgv_slope --f_colour --alpha --colour_proxy`; defaults = current default model |
| `run_all_clustering.sh` | compute | Data + mock luminosity-threshold clustering for all 5 standard Mr samples |
| `run_mstar_clustering.sh` | compute | Drives stellar mass threshold clustering for all 5 CIGALE and FSF samples (data + mock); 400GB |
| `run_sfq_clustering.sh` | compute | Drives all 20 SF/passive clustering runs (5 samples × 2 splits × data+mock); 400GB |
| `run_cigale_clustering.sh` | compute | Drives all 38 KP CIGALE bin clustering runs (19 bins × data+mock); 400GB |
| `run_sig_lgv_scan.sh` | compute | **Historical only** — generates constant-σ_v models for Fig 8; uses old single-parameter API, not compatible with current pipeline |

## Scatter parametrisation

Vpeak scatter is luminosity-dependent:

```
σ_v = σ_{v,0} + σ_{v,1} × (log₁₀ Vpeak − log₁₀ V_piv)
```

Current default: σ_{v,0} = 0.24, σ_{v,1} = 0.42, log₁₀(V_piv) = 2.6 (Nov 27 2026;
previously 0.18, 0.30). The change steepens the relation while holding σ_v ≈ 0.035
at log₁₀ Vpeak ≈ 2.12 (the faintest sample), which brings Mr < −21.5 onto the data
without affecting the faint samples. σ_v is clipped at zero.

Assembly-bias parameters:

- `alpha` (α_v = 0.03; 0.02 before Dec 2 2026): correlates Vpeak scatter with halo assembly history,
  boosting clustering of faint samples. The scatter is drawn as:
  `ε = α_v · (σ_min/max(σ_v, σ_min)) · x_col,proxy + σ_v · η`
  where σ_min = 0.035 (hardwired), x_col,proxy = √3(1 − 2 f_col,proxy), and
  f_col,proxy is the **pre-scatter** FracZpeak computed from `ALPHA_PROXY`
  (default `Halfmass_Scale`, so early-forming haloes get the boost).
- `f_colour` (σ_col, default 0.0): Gaussian noise of width σ_col added to
  log₁₀(colour proxy) before the **post-scatter** FracZpeak is computed; dilutes
  the colour–assembly-history connection. It affects colours only, not the
  Vpeak scatter or luminosity clustering. Kept at 0: with `Halfmass_Scale` the
  mock red–blue difference is already right or slightly too small, and
  σ_col > 0 can only reduce it.

### Assembly-history proxies (FracZpeak)

FracZpeak is the fraction of a subhalo's `N_neigh_vpeak` = 1000 nearest
neighbours in Vpeak rank with a smaller value of the proxy, i.e. a local rank
in [0, 1]: small = early, large = late. In `make_mock.py` galaxies with redder
colours (within `N_neigh_lum` = 50 neighbours in luminosity) are assigned to
subhaloes with smaller FracZpeak. The default proxy is `Halfmass_Scale` (since
Dec 2 2026); the options are:

| Column | Meaning | Behaviour |
|--------|---------|-----------|
| `Mpeak_Scale` | scale factor at which Mpeak was reached | ≈ infall time for satellites; equals the snapshot scale factor for still-growing centrals (≈50–70% of centrals tie). Acts largely as a satellite flag: satellites are mostly assigned the reddest colours. Used for both terms (in error) before Dec 2 2026 |
| `Halfmass_Scale` | scale factor at which the main progenitor first reached 0.5 Mpeak | formation time; continuous for centrals and satellites (conventional age matching). **Default** |
| `Starve_Scale` | derived: min(`Halfmass_Scale`, `Mpeak_Scale`) | formation time for growing centrals; earlier of formation and infall for satellites (cf. Hearin & Watson 2013 z_starve, without the characteristic-mass term). Dir suffix `_st` |

The same proxy is intended for both terms. `DEFAULT_ASSEMBLY_PROXY` in
`config.py` sets both, so changing that one line changes the default model for
every script. It can be overridden with environment variables, read by
`config.py` so that all scripts in a run agree on the model directory:
`DIRECTSHAM_PROXY` (both terms), or `DIRECTSHAM_ALPHA_PROXY` /
`DIRECTSHAM_COLOUR_PROXY` (one term). `run_pipeline.sh --proxy X`,
`--alpha_proxy X` and `--colour_proxy X` set them for you; for other scripts
`export` the variable first.

The model-directory suffix is the colour tag plus the alpha tag, so earlier
models keep their names. To rebuild the pre-Dec-2 model use
`--proxy Mpeak_Scale --alpha 0.02`.

| α_v proxy | colour proxy | suffix |
|-----------|--------------|--------|
| `Mpeak_Scale` | `Mpeak_Scale` | (none) |
| `Mpeak_Scale` | `Halfmass_Scale` | `_hm` |
| `Mpeak_Scale` | `Starve_Scale` | `_st` |
| `Halfmass_Scale` | `Halfmass_Scale` | `_hm_ahm` (default) |

Changing only the colour proxy (or σ_col) leaves the Vpeak scatter, and hence
the luminosity clustering, bit-identical; changing the α_v proxy changes which
subhaloes receive the α_v boost and therefore the luminosity clustering too.
The checkpoint header records both proxies (`ALPPROXY`, `COLPROXY`).

## Standard magnitude-limited samples

| Sample | Mr cut | zmin | zmax |
|--------|--------|------|------|
| 1 | −21.5 | 0.02 | 0.42 |
| 2 | −20.5 | 0.02 | 0.28 |
| 3 | −19.5 | 0.02 | 0.19 |
| 4 | −18.5 | 0.02 | 0.12 |
| 5 | −17.5 | 0.02 | 0.08 |

Colour split: Red if ⁰·¹(g−r) ≥ 0.21 − 0.03 × Mr, Blue otherwise.

LSS large-scale sample: Mr_LSS - 5 log h < -20.7, 0.1 ≤ z ≤ 0.3.
No K-correction or e-correction; DM from DESI tabulated cosmo (equivalent to
Uchuu cosmology, Om0=0.3089). Used for BAO-scale clustering validation.

## Stellar mass samples

Stellar masses from two VACs matched via TARGETID:
- **CIGALE**: `BGS_BRIGHT-loa-LSSv2.1-cigale-v1.0.fits` (v2.0, M. Siudek).
  Column: `LOGM`. Quality cuts: LOGM > 6, CHI2 < 2. ~3% require donor matching.
  Assumes Chabrier IMF, BC03 SPS models, WMAP7 cosmology (h=0.704).
- **FSF** (FastSpecFit): `BGS_ANY-y3gqp-parent-fsf-v1.0.fits`.
  Column: `LOGMSTAR`. FSF values corrected to h=1 units: LOGMSTAR += 2×log₁₀(1/0.6766) ≈ +0.343 dex.
  ~0.8% require donor matching. Assumes Chabrier IMF, FSPS SPS, Planck18 (h=0.6766).

CIGALE–FSF systematic offset: ~+0.35 dex (CIGALE higher).
Use CIGALE for SF/Q separation; FSF has a floor near log(sSFR)=-11 for quiescent
galaxies and cannot cleanly separate the populations.

Adopted stellar mass thresholds (matched to Mr samples above):

| Mr cut | CIGALE log M* | FSF log M* | zmax |
|--------|---------------|------------|------|
| −21.5  | > 11.10       | > 11.45    | 0.42 |
| −20.5  | > 10.60       | > 10.95    | 0.34 |
| −19.5  | > 10.10       | > 10.45    | 0.27 |
| −18.5  | >  9.50       | >  9.85    | 0.21 |
| −17.5  | >  8.90       | >  9.25    | 0.17 |

SF/Q separation: CIGALE log(sSFR/yr⁻¹) = −11 (LOGSFR − LOGM).

Provenance flags (cigflag / fsfflag): 1 = direct TARGETID match,
2 = first-pass KD-tree donor, 3 = second-pass nearest-redshift donor,
−1 = unresolved (NaN values).

## Computing environment

DESI members need NERSC accounts in the `desi` group. Shared input files under
Shaun's `DATA_DIR` need to be readable by group `desi` (check with `ls -l`).

All work runs on NERSC Perlmutter. Login nodes are sufficient for most steps;
compute nodes are required for `make_checkpoint.py`, `make_checkpoint_snap.py`
and all clustering scripts. Request **400 GB** — sufficient for all jobs and
easier to schedule than 512 GB; 128 GB causes OOM failures on large random
files (50M rows).

```bash
# Allocate an interactive compute node (max 4 hr on interactive QOS)
salloc --nodes=1 --qos=interactive --constraint=cpu --account=desi \
       --mem=400GB --time=04:00:00

# Set up the DESI software environment
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
export PYTHONPATH=:$SCRATCH/LSS/py:$HOME/DirectSHAM/pipeline:$PYTHONPATH
```

Useful bash functions (add to `~/.bashrc`):
```bash
# List column names in a FITS file
columns() { python -c "import fitsio; h=fitsio.read_header('$1',ext=1); [print(c['ttype']) for c in h.records() if 'ttype' in c]"; }

# Show metadata key-value pairs in a FITS file
fitsmeta() { python -c "
from astropy.io import fits
with fits.open('$1') as h:
    for ext in [0,1]:
        hdr = h[ext].header
        if len(hdr) <= 4: continue
        print(f'--- HDU {ext} ---')
        for k,v in hdr.items():
            if k not in ('','COMMENT','HISTORY'): print(f'  {k:<20s} {v}')
"; }
```

## Cosmology

All distances in Mpc/h using:
```python
FlatLambdaCDM(H0=100, Om0=0.315, Tcmb0=2.725)
```
defined once, in `config.py` (`cosmology.py` imports it). Om0 = 0.315 (from
`bgs-faint`, Dec 2026) matches the DESI fiducial cosmology (cosmoprimo
`DESI()`, Ω_m = 0.3152 with a 0.06 eV neutrino) to < 2×10⁻⁴ mag in distance
modulus at z < 0.6, and FastSpecFit's distance modulus to < 6×10⁻⁵ mag. The
CWR version used Om0 = 0.313 (a difference of 0.0015 mag in distance modulus
at z = 0.5).
The Uchuu simulation uses Om0=0.3089 (Planck 2015); this is used only in
`make_checkpoint.py` for the real-space to redshift mapping of subhaloes.

## Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sig_lgv_ref` | 0.24 | log₁₀(Vpeak) scatter amplitude σ_{v,0} at pivot |
| `sig_lgv_slope` | 0.42 | Gradient σ_{v,1} of scatter with log₁₀(Vpeak) |
| `lgv_pivot` | 2.6 | log₁₀(V_piv) pivot point |
| `f_colour` | 0.0 | σ_col: scatter in log₁₀(colour proxy) before FracZpeak (colour only) |
| `DEFAULT_ASSEMBLY_PROXY` | `Halfmass_Scale` | Assembly-history proxy for both α_v and colour (`config.py`; override with `DIRECTSHAM_PROXY`, `DIRECTSHAM_ALPHA_PROXY`, `DIRECTSHAM_COLOUR_PROXY`); dir suffix `_hm_ahm` |
| `alpha` | 0.03 | Assembly-history scatter parameter α_v (σ_min=0.035 hardwired) |
| `obs_seed` | 0 | Observer position seed (0 = box centre) |
| `min_Vpeak` | 70 km/s | Minimum subhalo Vpeak |
| `N_neigh_vpeak` | 1000 | Neighbours for FracZpeak estimate |
| `N_neigh_lum` | 50 | Neighbours for colour matching |
| `nzbins` | 200 | Number of redshift shells for SHAM |
| `Δz` | 0.03 | Redshift window for random catalogue cloning |

## Typical workflow

**Always run scripts from `~/DirectSHAM/pipeline/`** — a `data/` symlink there
points to the K-correction files needed by `MockCode.py`. Running from the
parent directory will fail with a `FileNotFoundError`.

All scripts, including the shell drivers, take their defaults from
`config.py`, so the current default model needs no parameter arguments, and
changing a default in `config.py` changes it everywhere.

```bash
cd ~/DirectSHAM/pipeline

# 0. Input catalogues (compute node, once per data release / K-correction version)
python make_fsf_training.py --lss_check                 # Loa FSF training table
python make_kcorr.py --source loa --bands G Z W1        # -> $DATA_DIR/kcorr_loa_model
python augment_bgs.py --kcorr_dir $DATA_DIR/kcorr_loa_model --out <dir>/BGS_BRIGHT_<date>.fits
python make_faint_catalogue.py --vacshape ~/ShaunColeDESI/sdata/vac.fits \
       --kcorr_dir $DATA_DIR/kcorr_loa_model --out <dir>/BGS_FAINT_<date>.fits
#    Regression tests (reproduce the CWR-era products exactly):
#    python make_kcorr.py --source iron --cosmology_om0 0.313 --out_dir $SCRATCH/kt --compare_to data
#    python augment_bgs.py --cosmology_om0 0.313 --kcorr_dir data --out $SCRATCH/rebuild.fits
#    python compare_catalogues.py <old>.fits $SCRATCH/rebuild.fits

# 1. Build the random catalogue (login node, once per data release)
python make_random.py

# 2. Checkpoint (compute node, ~35 min)
salloc --nodes=1 --qos=interactive --constraint=cpu --account=desi --mem=400GB --time=04:00:00
bash run_pipeline.sh --stage checkpoint

# 3. Mock: SHAM for N then S, then NGC/SGC split (login node)
bash run_pipeline.sh --stage mock

# 4. Luminosity clustering, 5 samples (compute node)
bash run_pipeline.sh --stage clustering
#    or, including data clustering:  bash run_all_clustering.sh

# Variants: any of --obs_seed N --sig_lgv_ref R --sig_lgv_slope S
#           --f_colour F --alpha A --proxy P (both terms)
#           --alpha_proxy P --colour_proxy P   (P: Mpeak_Scale, Halfmass_Scale, Starve_Scale)
#           (pass the same options to every stage; for python scripts run
#            directly, export DIRECTSHAM_PROXY etc. instead)

# Red/blue clustering (compute node; same model as config defaults/env)
for S in "-21.5 0.42" "-20.5 0.28" "-19.5 0.19" "-18.5 0.12" "-17.5 0.08"; do
    read MR ZMAX <<< "$S"
    python measure_mock_clustering_colour.py --mr_cut $MR --zmin 0.02 --zmax $ZMAX
done
```

Remaining steps (paths relative to `~/DirectSHAM`):
```bash
cd ~/DirectSHAM

# 6. Add stellar masses to master BGS catalogue (login node, once)
python pipeline/add_stellar_masses.py \
    --cat data/16thNov/BGS_BRIGHT_16thNov.fits \
    --cat_out data/16thNov/BGS_BRIGHT_16thNov_augmented.fits

# 7. Propagate stellar masses to mocks, randoms and data subsets (compute node)
bash pipeline/propagate_stellar_masses.sh

# 8. Measure stellar mass and SF/Q clustering (compute node)
bash pipeline/run_mstar_clustering.sh      # [data|mock], default both
bash pipeline/run_sfq_clustering.sh        # [data|mock], default both

# 9. Measure KP CIGALE bin clustering (compute node)
bash pipeline/run_cigale_clustering.sh

# 10. Measure LSS large-scale clustering (compute node)
python pipeline/measure_lss_clustering.py                      # lightcone mock + data
python pipeline/measure_lss_clustering.py --cutsky --mock_only # cut-sky mock

# 11. Table 2: mock real-space xi(r) for the KP CIGALE bins, then the table
python pipeline/measure_wp_cigale_bins.py --mode mock --real_space   # compute
python pipeline/compute_cigale_stats.py --real_space                 # login
```

Long or unattended compute steps can go to the batch queue instead of an
interactive node (a regular-queue node has its full memory), e.g.
```bash
sbatch -q regular -C cpu -A desi -N 1 -t 04:00:00 -J xi_real -o $SCRATCH/xi_real_%j.log \
  --wrap "source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main; \
export PYTHONPATH=:\$SCRATCH/LSS/py:\$HOME/DirectSHAM/pipeline:\$PYTHONPATH; \
cd \$HOME/DirectSHAM/pipeline && python measure_wp_cigale_bins.py --mode mock --real_space"
```

## Data locations (NERSC)

On `bgs-faint`, `config.DATA_DATE = "LOA_14thDec"`, so new randoms, model
directories, checkpoints and mocks go under `$DATA_DIR/LOA_14thDec/`, with the
same layout as the CWR tree below. The CWR rows refer to `$DATA_DIR/16thNov/`
(`DATA_DATE = "16thNov"`, CWR worktree).

| Product | Location |
|---------|----------|
| BGS DR2 data (CWR) | `$DATA_DIR/16thNov/BGS_BRIGHT_16thNov.fits` |
| BGS augmented (with M*) | `$DATA_DIR/16thNov/BGS_BRIGHT_16thNov_augmented.fits` |
| K-corrections, CWR (Iron FSF) | `$DATA_DIR/kcorr_data/` (= `pipeline/data`; read-only) |
| K-corrections, Loa model-only | `$DATA_DIR/kcorr_loa_model/` (with the training table `fsf_loa_v2.0_main_bright_model.fits`) |
| BGS-BRIGHT + BGS-FAINT, Loa K, Om0=0.315 (current `DATA_DATE`) | `$DATA_DIR/LOA_14thDec/BGS_{BRIGHT,FAINT}_LOA_14thDec.fits` |
| BGS-FAINT, CWR K, Om0=0.313 (superseded) | `$DATA_DIR/FAINT_7thDec/` (`BGS_FAINT_7thDec.fits`, `BGS_BRIGHT_8thDec.fits` with zfmax) |
| Fibre-flux fraction table | `$DATA_DIR/fibre/fibre_fraction_dr9.fits` (`config.FIBRE_TABLE`) |
| Loa FastSpecFit catalogues | `/global/cfs/cdirs/desi/vac/dr2/fastspecfit/loa/v2.0/catalogs/fastspec-loa-main-bright-nside1-hp??.fits` |
| Fordata randoms | `$DATA_DIR/16thNov/rancat_fordata_{N,S,NGC,SGC}.fits` |
| Formock randoms | `$DATA_DIR/16thNov/rancat_formock_{N,S,NGC,SGC}.fits` |
| Mock catalogues (default model) | `$DATA_DIR/16thNov/N_neigh_lum50/seed000_sig_lgv0.24_0.42_fc0.00_al0.03_hm_ahm/mock_{N,S,NGC,SGC}.fits` |
| Checkpoints (default model) | `$DATA_DIR/16thNov/N_neigh_lum50/seed000_sig_lgv0.24_0.42_fc0.00_al0.03_hm_ahm/subhalos_{N,S}_70.0_N_neigh_vpeak1000.fits` |
| Lightcone catalogues | `$DATA_DIR/16thNov/lightcone_sig_lgv{REF}_{SLOPE}_fc{FC}_al{AL}/mock_lightcone_{N,S,NGC,SGC}.fits` (not yet built for the current default) |
| Lightcone checkpoints | `$DATA_DIR/16thNov/lightcone_.../subhalos_{N,S}_snap{39,40,41,43,45,47,50}.fits` |
| Data clustering | `$DATA_DIR/16thNov/clustering/data/` |
| Mock clustering (cut-sky) | `$DATA_DIR/16thNov/N_neigh_lum50/.../clustering/` |
| Mock clustering (lightcone) | `$DATA_DIR/16thNov/lightcone_.../clustering/` |
| LSS clustering output | `...clustering/lss/{data,mock,mock_cutsky}/smu/` |
| CIGALE VAC (v2.0) | `/global/cfs/cdirs/desi/science/gqp/y3gqp/v2.0/st_mass_MS_cigale/BGS_BRIGHT-loa-LSSv2.1-cigale-v1.0.fits` |
| FSF VAC | `/global/cfs/cdirs/desicollab/science/gqp/y3gqp/v1.0/parent/BGS_ANY-y3gqp-parent-fsf-v1.0.fits` |
| Parent catalogues (PIP weights) | `/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v2.1/` |
| Uchuu halo catalogues | `/global/cfs/cdirs/desi/mocks/cai/Uchuu-SHAM/Uchuu-halo-catalogs/halodir_{index:03d}/` |
| Log files | `~/DirectSHAM/logs/` |

## Directory naming conventions

Data and mock colour-split directories use **2dp** z formatting:
`Mr-21.5_z0.02-0.42_red`.

Mock stellar mass threshold directories use **3dp** z formatting:
`Mcig11.1_z0.020-0.420`.

Scripts must use the correct format when constructing paths — a mismatch
causes silent failures (file not found, no data plotted).

## Dependencies

- DESI cosmodesi environment (`cosmodesi_environment.sh main`)
- astropy ≥ 7.2, numpy, scipy, matplotlib, fitsio
- pycorr 0.1.5
- LSS pipeline (`$SCRATCH/LSS/`)

## Authors

Shaun Cole (Durham ICC), with contributions from Elena Fernández-García (IAA Granada)

## References

- Cole S., 2011, MNRAS, 416, 739
- Ishiyama T. et al., 2021, MNRAS, 506, 4210
- Dong-Páez C. A. et al., 2024, MNRAS, 528, 7236
- Prada et al., 2025, A&A, 698, A170
- Fernández-García E. et al., 2026, JCAP, 2026, 002
- Moustakas J. et al., 2023 (FastSpecFit; ascl:2308.005)
- Siudek M. et al., 2024, A&A, 691, A308 (CIGALE for DESI BGS)
- Smith A. et al., 2022, MNRAS, 516, 1062
- Kitzbichler M. G. & White S. D. M., 2007, MNRAS, 376, 2
