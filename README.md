# Detector failures and prompt sensitivity in free-fluid assessment on public ultrasound videos

Code, clip labels, outputs and figures for the paper
**"Detector Failures and Prompt Sensitivity in Free-Fluid Assessment on Public Ultrasound Videos"**
(Reza Pirayeshshirazinezhad, Texas A&M University; Central Connecticut State University).

The repository contains:
- `baseline.py`: rule-labeled contour baseline (threshold, contour features, five rules, RBF SVM), with
  `--contours external|ccomp` and `--fold-angle`. E1 reconstructs a random contour split (scaler on all
  contours; frames of one clip on both sides); E2 holds out whole clips.
- `detector.py`, `run_detector.py`: exploratory sector-relative rule, a logistic regression whose imputer,
  scaler and model are fit inside each training split, and a cross-source test.
- `vlm_audit.py`, `vlm_utils.py`: PubMedCLIP two-prompt score and prompt tests of Llama 3.2 Vision.
- `analysis.py`: post hoc analyses from the saved outputs (case-mix subsets, paired AUC differences, paired
  label switches, same-frame outline controls, shifted-outline geometry, PubMedCLIP by source).
- `make_figures.py`: figures in `figures/`.
- `labels.csv`: the 19 clips with label, view group, label evidence (explicit or inferred), target and source
  wording. `data_checksums.sha256`: SHA-256 of the videos used and of the FASH files as downloaded.
- `results/`: outputs used in the paper.

## Data
The videos are not redistributed. Get them from their sources and put them in `videos/`.

**edus2** (Copyright 2011-2012 Paul Kulyk and Paul Olszynski, CC BY-NC-SA 3.0 Unported,
https://creativecommons.org/licenses/by-nc-sa/3.0/): the Google Drive folder linked from
https://www.thesimtech.org/av-stimuli/ultrasounds/ (27 `.mp4` files, already named `edus2_*.mp4`, plus a
COPYRIGHT notice). Used: 14 files (see `labels.csv`). Byte-identical pairs: `FAST_lt_positive_free_fluid` =
`FAST_RUQ_Positive_Small_Free_Fluid` (second kept); `PCE_negative` = `Pericardium_Neg` (both excluded).
Excluded: cardiac and pericardial (`cardiac_A4C_normal`, `cardiac_PSLV_normal`, `PCE`, `PCE_2`, `PCE_negative`,
`Pericardium_Neg`), pleural (`Hemothorax_left`, `Hemothorax_right_positive`), early pregnancy (`IUP`, `IUP_2`)
and gallbladder (`cholecystitis_1`, `cholecystitis_2`). Selection made 13-14 December 2026.

**FASH** (Heller T, Wallrauch C, Goblirsch S, Brunetti E. Crit Ultrasound J 2012;4:21,
doi:10.1186/2036-7902-4-21, CC BY 2.0, https://creativecommons.org/licenses/by/2.0/): clips S3, S5, S6, S7, S8.
The article's additional files are named like `2036-7902-4-21-S5.mpg`; the copies used here were the `.ogv`
versions of the same supplementary videos on Wikimedia Commons. Convert either with
`python tools/convert_videos.py DIR videos --fash` (writes `fash_S5.mp4` etc. and prints SHA-256 of input and
output). Compare with `data_checksums.sha256`; a different source file or encoder will give different hashes.

Labels come from file titles and article legends, without independent reading; `evidence` marks which negatives
are inferred. The retrieval condition uses Cheng et al., Front Med 2021;8:707437 (doi:10.3389/fmed.2021.707437,
CC BY), saved as `downloads/rag/cheng2021.pdf`.

## Run
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_detector.py                                   # results/detector
for m in external ccomp; do
  .venv/bin/python baseline.py --videos videos --labels labels.csv --out results/baseline_$m \
      --contours $m --stride 5 --max-train 40000
done
.venv/bin/python vlm_audit.py                                      # results/vlm (GPU, about 10 GB)
.venv/bin/python analysis.py                                       # results/analysis.json
.venv/bin/python make_figures.py                                   # figures/
```
Tested with Python 3.14, NumPy 2.5, OpenCV 5.1, scikit-learn 1.10, PyTorch 2.11, transformers 5.27 on an
RTX 3080 (10 GB). Checkpoints: `unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit` (4-bit copy of Meta's
weights), `flaviagiammarino/pubmed-clip-vit-base-patch32`, `sentence-transformers/all-MiniLM-L6-v2`.

Note on `results/vlm/`: the saved outputs come from the run reported in the paper (parsed answers; raw text
was not saved). The current `vlm_audit.py` also saves raw completions, retrieval passages and hashes, candidate
geometry, and adds neutral-wording, present/absent and blank-image controls; those controls have not been run
yet. The sector mask is an offline step that uses the whole clip.

## License
Code: MIT (see `LICENSE`). Figures and overlay images contain frames from the clips above and keep the
clips' licenses (CC BY-NC-SA 3.0 for edus2, CC BY 2.0 for FASH).
