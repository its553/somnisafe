# Somnisafe: multimodal cross-lab dream detection with closed-loop abstention

Code, results and paper for *Knowing When Not to Act: Multimodal Dream Detection and Closed-Loop
Abstention Under Site Shift* (IEEE ICMI 2027 submission). All code in this repository is original;
it uses the open-source libraries listed in `requirements.txt` (MNE, specparam, antropy,
scikit-learn, LightGBM, PyTorch) and copies no third-party implementation. The data are not
redistributed here.

## 1. Environment

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CNN only
.venv\Scripts\python.exe -m pytest -q
```

Tested with Python 3.10.0 on Windows 11 (CPU only). `requirements-lock.txt` pins every package
version used for the paper (numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.15.3, mne
1.12.1, lightgbm 4.7.0, torch 2.14.1+cpu, ...). The paper PDFs are built with Tectonic 0.17.

## 2. Data (DREAM database)

The DREAM database (Wong et al., *Nature Communications* 16:7495, 2025) is distributed by its
authors; this repository does not redistribute any recording. Metadata are CC BY 4.0 on Monash
Bridges; each dataset has its own licence and access level. We used every dataset whose package
was openly downloadable (10 datasets, 7 laboratories).

1. Put the DREAM `Data records.csv`, `Datasets.csv` and `datasets_summary.csv` in `data/meta/`.
2. Download each open package from figshare into `data/downloads/<figshare_article>/`
   (`https://api.figshare.com/v2/articles/<id>/files` lists files and MD5s) and check the MD5s.
3. `python scripts/unpack_downloads.py` extracts into `data/raw/<dataset>/` and logs members that
   are corrupt in the source archive (3 EDFs in Dream_YoungAdults).

About 16 GB to download, ~25 GB unpacked. Datasets that require a request to their authors are
not used and cannot be reproduced without that access.

## 3. Pipeline

`bash scripts/run_all.sh` runs everything in order (about 4 h on a 12-core CPU). Stages, with the
paper item each produces:

| Step | Script | Produces | Paper |
|---|---|---|---|
| Features (central/frontal EEG) | `build_cache.py --win 30` | `data/cache/features_w30.parquet`, exclusions log | Sec. III |
| + posterior EEG, EOG, EMG | `build_mm_cache.py` | `data/cache/features_mm_w30.parquet`, `results/mm_channels.csv` | Table II |
| Modality transfer | `mm_detect.py` | `results/mm_transfer.csv`, `mm_perlab_auroc.csv` | Fig. 1, RQ1 |
| LightGBM / CNN | `run_detection.py`, `detect_extra.py --cnn` | `results/detection_*.csv`, `detect_cnn.csv` | RQ1 |
| Feature groups, per lab | `feature_ablation.py` | `results/ablation_groups.csv`, `perlab_main.csv` | RQ1, Suppl. |
| Harmonisation | `harmonise.py` | `results/harmonise.csv` | RQ1 |
| Main gate experiment | `revision.py --features data/cache/features_mm_w30.parquet --model late --stage` | `results/rev_mm_late_all_stage_*` | Table III, Fig. 2a |
| Gate summaries | `rev_analysis.py --tag mm_late_all_stage` | `rev_*_summary.csv`, `_paired.csv`, `_perlab.csv`, `_budget.csv` | Table III |
| Per site, matched curves | `site_analysis.py --tag mm_late_all_stage` | `site_*_guarantees.csv`, `_matched_perlab.csv`, `_budget_rule.csv` | RQ2, Fig. 2b |
| Statistics | `stats_primary.py` | `results/stats_{counts,auroc,gates,primary}.csv` | Sec. V-C, CIs, Suppl. |
| Matched operating points | `matched_operating.py` | `results/matched_{curves,recall,actrate,paired}.csv` | Table IV |
| Feedback streams, lock-out | `stream_analysis.py`, `lockout_check.py` | `results/streams_*`, `lockout_check.csv` | RQ3 |
| Feedback replay | `feedback_replay.py` | `results/replay_feedback.csv` | Table V |
| Cost | `cost_analysis.py` | `results/cost_*` | RQ3 |
| Certification sizes | `certify_budget.py` | `results/certify_budget.csv` | RQ2 |
| Semi-synthetic (paper figure) | `revision.py ... --synth-delta d [--synth-vary]`, `synth_analysis.py [--vary]` | `results/synth_summary*.csv` | Fig. 2c,d |
| Semi-synthetic sweep | `synth_sweep.sh`, `synth_sweep_analysis.py` | `results/synth_sweep_{curves,crossover}.csv` | RQ4, Suppl. |
| Strict labels | `revision.py ... --labels strict` | `results/rev_mm_late_strict_stage_*` | RQ1 |
| Leakage check | `leakage_check.py` | assertion over all 175 split instances | Sec. IV |
| Figures | `make_mm_figures.py` | `paper/figures/mm_fig{1,2}_*.pdf` | Figs. 1-2 |
| Supplement | `make_supplement.py` | `paper/supplement.tex` | Supplement |

Per-awakening decision files (`results/rev_*_decisions.parquet`) are large and git-ignored; every
CSV summary they feed is committed.

## 4. Splits, seeds and hyperparameters

- **Held-out lab** (`scripts/revision.py`): for seed `s` in 0-4 and each lab, the other labs are
  split by subject with `GroupShuffleSplit(test_size=0.25, random_state=s)` into training and
  other-lab calibration; the held-out lab is split by subject with
  `GroupShuffleSplit(test_size=frac, random_state=s)` into local (frac 0.1-0.5, main 0.3) and test
  subjects. Test streams order subjects by `np.random.default_rng(s).permutation`, each subject's
  awakenings in recording order. `scripts/leakage_check.py` re-derives all splits and asserts no
  subject or awakening overlap and no test-lab data in training or calibration.
- **Random / held-out-subject / leave-one-lab-out** detection splits: `src/somnisafe/splits.py`.
- **Detector:** logistic regression `C=1`, `class_weight="balanced"`, median imputation, standard
  scaling (`src/somnisafe/models.py`); late fusion in `scripts/mm_detect.py`. LightGBM: 200 trees,
  8 leaves, learning rate 0.05, `min_child_samples=20`, subsample 0.8, colsample 0.8, balanced.
  CNN: `src/somnisafe/cnn.py` (25 epochs, AdamW 1e-3, weight decay 1e-2).
- **Gates:** `src/somnisafe/selection.py`, `src/somnisafe/conformal.py`. Target eps 0.1 (and 0.05),
  LTT delta 0.1, feedback step eta 0.05 (fixed before test results were seen), lock-out cap at the
  95th percentile of other-lab calibration scores, ACI step 0.005.
- **Bootstrap:** subject-cluster bootstrap stratified by lab, 2,000 replicates (`rev_analysis.py`,
  `stats_primary.py`; 1,000 in `feedback_replay.py`; 300 for AUROC CIs).
- **Semi-synthetic marker:** `synthetic_marker` in `scripts/revision.py` (seed 12345 for the paper
  figure; seeds 1-3 and shift sizes mild/base/strong in the sweep).

## 5. Feedback gate (method)

`feedback_trace` / `feedback_replay` in `src/somnisafe/selection.py`: act if `s_t >= theta_t`; after an
action request the dream report with probability `q`; update
`theta += (eta / q) * (1{no dream} - eps)` on requested reports only. Guarantees and full proofs:
`paper/supplement.pdf`, Section 1. The replay study (`scripts/feedback_replay.py`) is an offline
replay of archived awakenings, not a closed-loop experiment.

## 6. Paper

`paper/main.tex` + `paper/refs.bib` (IEEEtran conference, 6 pages incl. references, US letter);
`paper/supplement.tex` (proofs, extended tables). Build with `tectonic -X compile paper/main.tex`.
`somnisafe_paper_overleaf.zip` holds the files for an Overleaf upload. `paper/REVISION_LOG.md`
lists every change of the last revision with its supporting experiment.

## 7. ICMI 2027 submission checklist (icmiconf.com/author.html)

- [x] IEEE conference template; 5 standard pages, extra pages charged (currently 6 pages)
- [ ] Real author names, affiliations, e-mails in `paper/main.tex` (`TODO(authors)`)
- [x] Make this repository public (the paper links to it)
- [ ] Check the "Use of AI Tools" statement against how the work was done (AI-use disclosure is mandatory)
- [ ] Submit on CMT (https://cmt3.research.microsoft.com/ICMI2027) by 15 Dec 2026; similarity < 15%
- [ ] Camera-ready: IEEE PDF eXpress (conference ID 73128X), IEEE copyright form; register; present

## Older analyses kept for reference

`run_detection.py`, `paper_numbers.py`, `make_figures.py`, `sitecal_sweep.py`, `make_rev_figures.py`
reproduce the earlier EEG-only versions of the analysis (central/frontal features only).
