# Somnisafe: multimodal cross-lab dream detection with closed-loop abstention

Code and paper for *Knowing When Not to Act: Multimodal Dream Detection and Closed-Loop Abstention Under Site Shift*
(target: IEEE ICMI 2027, deadline 15 Dec 2026). Uses the openly downloadable subsets of the
DREAM database (Wong et al., Nature Communications 16:7495, 2025; CC BY 4.0).

## Setup

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
```

## Data

1. `data/meta/` holds the DREAM `Data records.csv`, `Datasets.csv` and `datasets_summary.csv`
   (dataset name, lab, figshare article per dataset).
2. Download each open package from figshare into `data/downloads/<figshare_article>/`
   (`https://api.figshare.com/v2/articles/<id>/files` lists files and MD5s). Check MD5s.
3. `python scripts/unpack_downloads.py` extracts into `data/raw/<dataset>/` and logs members that
   are corrupt in the source archive to `data/corrupt_members.txt` (3 EDFs in Dream_YoungAdults).

About 16 GB to download, ~25 GB unpacked.

## Pipeline

```bash
bash scripts/run_all.sh          # caches (15/30/60 s), all experiments incl. revision + CNN (~3 h on CPU), figures
python scripts/sitecal_sweep.py  # how many new-lab subjects calibration needs
python scripts/paper_numbers.py --tag features_w30   # pooled headline numbers + data table
python scripts/build_cache.py --win 30 --artifact-uv 1000   # artifact-threshold robustness
python scripts/lab_shift.py      # lab identification accuracy, per-feature lab vs dream effects
```

Per-dataset feature standardisation (the "unsupervised site normalisation" result) is a one-off:
z-score each feature within `dataset`, save as `data/cache/features_w30_sitez.parquet`, then run
`run_detection.py` and `paper_numbers.py --tag features_w30_sitez`.

## ICMI 2027 submission checklist (from icmiconf.com/author.html, checked 2026-11-24)

- [x] IEEE conference template (IEEEtran `conference`), 5 pages incl. references
- [x] Index terms, PDF output
- [ ] Author names, affiliations, e-mails in `paper/main.tex` (marked `TODO(authors)`)
- [ ] Edit the "Use of AI Tools" statement so it is accurate (ICMI requires AI-use disclosure)
- [ ] Create the anonymised code link cited in the paper: sign in at https://anonymous.4open.science
      with GitHub, anonymise `its553/somnisafe` with the ID `somnisafe-icmi27`, check the link works
- [ ] Topic: "Brain–Computer Interfaces" / "Cybersecurity and Trustworthy Computing" if CMT asks for a topic area
- [ ] Paper size: IEEEtran defaults to US letter; ICMI's Word template is A4 — ask info@icmiconf.com if unsure
- [ ] Submit PDF on CMT (https://cmt3.research.microsoft.com/ICMI2027) by 15 Dec 2026
- [ ] Similarity report must stay under 15%
- [ ] Camera-ready (30 Mar 2027): pass IEEE PDF eXpress (conference ID 73128X), sign IEEE copyright form in CMT
- [ ] Register by 1 Mar 2027 (a student-rate registration needs the student as first author); presentation is mandatory

| Script | Output |
|---|---|
| `build_cache.py --win W` | `data/cache/features_wW.parquet`, `results/exclusions_wW.csv` |
| `run_detection.py --features ...` | `results/detection_*.csv`, `gate_*.csv`, `preds_*.parquet` |
| `paper_numbers.py --tag ...` | `results/paper_detection_*.csv`, `paper_gate_*.csv`, `table_data.csv` |
| `make_figures.py --tag ...` | `results/figures/<tag>_fig{1,2,3}_*.pdf`, `table_per_lab_*.csv` |
| `sitecal_sweep.py` | `results/sitecal_sweep_*.csv`, `results/figures/*_fig4_sitecal.pdf` |
| `detect_extra.py [--cnn]` | `results/detect_extra.csv` (stage only, EEG, stage + EEG, strict labels), `detect_cnn.csv` |
| `revision.py [--model cnn] [--labels strict] [--stage]` | `results/rev_<tag>_decisions.parquet`, `rev_<tag>_auroc.csv` |
| `rev_analysis.py --tag <tag>` | `rev_<tag>_summary.csv` (bootstrap CIs, ratio R), `_paired.csv`, `_perlab.csv`, `_budget.csv` |
| `make_rev_figures.py` | `rev_fig1_detection.pdf`, `rev_fig2_gates.pdf` (EEG-only revision figures) |
| `build_mm_cache.py` | `data/cache/features_mm_w30.parquet` (+ posterior EEG, EOG, chin EMG), `results/mm_channels.csv` |
| `mm_detect.py` | `results/mm_detect.csv`, `mm_transfer.csv` (AUROC per modality, within-stage, lab ID) |
| `revision.py --features ...mm... --model late --stage` | gates incl. LTT, subject LTT, WCS, LORD++, feedback gate |
| `site_analysis.py --tag mm_late_all_stage` | `site_*_guarantees.csv` (per site), `_matched.csv` (matched act rate), `_budget_rule.csv` |
| `revision.py ... --synth-delta d`, `synth_analysis.py` | semi-synthetic marker experiment, `results/synth_summary.csv` |
| `certify_budget.py` | `results/certify_budget.csv` (labelled awakenings needed for an LTT certificate) |
| `stream_analysis.py` | `results/streams_*_{bylab,overall}.csv` (feedback gate: bound value, lock-out, reports requested) |
| `all_gates_table.py` | `results/all_gates_table.md` (every gate, pooled and per site; supplementary table) |
| `harmonise.py` | `results/harmonise.csv` (per-lab / per-subject z-scoring, DANN: held-out-lab AUROC, within-stage AUROC, lab ID) |
| `lockout_check.py` | `results/lockout_check.csv` (feedback-gate error before lock-out vs always-act error after) |
| `cost_analysis.py` | `results/cost_*_{rates,best}.csv` (wrong cues, missed cues, report awakenings; best gate by cost) |
| `make_mm_figures.py` | `paper/figures/mm_fig1_modalities.pdf`, `mm_fig2_gates.pdf` (figures used in the paper) |

### Multimodal experiment (the paper's main analysis)

`build_mm_cache.py` adds posterior EEG (O/P electrodes), EOG (left-minus-right horizontal
derivation, or one channel; F8-F7 as a proxy for the LODE headband) and chin EMG to the same
1,603 windows; missing modalities stay NaN. The main detector is late fusion (`--model late`):
one logistic model per modality plus stage, log-odds averaged over the modalities present.
New gates (`src/somnisafe/selection.py`): `ltt_threshold` (Learn-then-Test, binomial p-values,
fixed-sequence), `ltt_subject_threshold` (one awakening per subject),
`weighted_conformal_selection` (Jin & Candes WCS with heterogeneous pruning), `lord_pp`
(online FDR) and `feedback_gate` (closed-loop threshold update after each action; deterministic
bound wrong - eps*acts <= (1 + eta - theta0)/eta); `feedback_trace` adds partial feedback
(query a report with probability q, importance-weighted update), a lock-out cap and lock-out
detection; `retune_gate` is the same-feedback baseline and `aci_scp_gate` the full-feedback ACI baseline.

### Revision experiment (EEG only)

`revision.py` evaluates 17 gates on the *same* model and the *same* test subjects per seed and
held-out lab: other-lab calibration (split/Mondrian CP, tuned threshold, conformal selection with
Benjamini–Hochberg), label-free site adaptation (weighted CP and weighted conformal p-values with
density ratios from a source-vs-site classifier; EM and BBSE prior correction), and local labels
(prior-only, prior shift, Platt, threshold, CP, conformal selection, retraining with half the local
subjects). Gate code is in `src/somnisafe/selection.py`; the CNN in `src/somnisafe/cnn.py`
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

## Evaluation schemes

- `random`: random awakenings (leaky reference).
- `subject`: held-out subjects across all labs.
- `lolo`: leave one lab out; calibration on held-out subjects of the training labs.
- `lolo_site`: same model as `lolo`, calibrated on 30% of the held-out lab's subjects.

Every non-random split is asserted in code to be disjoint in subject (and lab, where relevant).
Gate metrics in the paper are pooled over held-out labs (total wrong triggers / total actions).

## Data handling notes

- Labels: experience and experience without recall = 1, no experience = 0; ambiguous/unknown dropped.
- Each EDF ends at the awakening; the last W seconds are used.
- Channels with a non-voltage unit (`n/a`) in the EDF header are treated as microvolts (Oudiette).
- 8 Oudiette files have an invalid header clock time; they are read from a temp copy with it zeroed.
- LODE has only bipolar frontal channels: all-frontal pairs (Fp1-F7, Fp1-F8) are used as the frontal
  region, and channels listed as bad in its `Records.csv` are dropped.

## Paper

`paper/main.tex` + `paper/refs.bib` (IEEEtran). 
Figures are copied to `paper/figures/` by `make_figures.py`, so the `paper/` folder is
self-contained. `paper/main.pdf` is the compiled draft (5 pages incl. references, US letter), built with
Tectonic 0.17 (`tectonic -X compile paper/main.tex`). `somnisafe_paper_overleaf.zip` holds
`main.tex`, `refs.bib` and `figures/` for upload to Overleaf (New Project → Upload Project).
