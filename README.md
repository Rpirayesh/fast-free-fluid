# Interpretable free-fluid detection in FAST ultrasound video

Code, clip labels, results and figures for the paper
**"Interpretable Free-Fluid Detection in FAST Ultrasound Video: An Open Clip-Level Benchmark, a Training-Free
Detector, and a Counterfactual Grounding Audit of Vision-Language Answers"**
(Reza Pirayeshshirazinezhad, Texas A&M University and Central Connecticut State University).

The repository contains:
- `detector.py`, `run_detector.py`: the training-free, sector-relative detector (sector mask from temporal
  statistics, relative darkness, ring contrast, shape features), a leave-one-clip-out logistic regression and a
  cross-source test.
- `baseline.py`: the rule-labeled contour baseline (threshold, contour features, five rules, RBF SVM), with
  `--contours external|ccomp` and `--fold-angle`.
- `vlm_audit.py`, `vlm_utils.py`: PubMedCLIP zero-shot scores and the grounding audit of Llama 3.2 Vision
  (plain and reversed questions, retrieval, true and flipped detector labels, true and decoy outlines,
  outline present or absent).
- `make_figures.py`: all figures in `figures/`.
- `labels.csv`: the 19 clips, labels, views, groups, sources and licenses.
- `results/`: outputs used in the paper.

## Data
The videos are not redistributed here. Get them from their sources and put them in `videos/` with the file
names in `labels.csv`.

| Source | Clips | License | Where |
|---|---|---|---|
| edus2, Paul Kulyk and Paul Olszynski | 14 | CC BY-NC-SA 3.0 | https://www.thesimtech.org/av-stimuli/ultrasounds/ (Google Drive folder linked there); prefix the file names with `edus2_` |
| FASH, Heller T, Wallrauch C, Goblirsch S, Brunetti E. Crit Ultrasound J 2012;4:21, doi:10.1186/2036-7902-4-21 | 5 (S3, S5, S6, S7, S8) | CC BY 2.0 | additional files of the article (PMC3554543); convert with `python tools/convert_videos.py DIR videos --prefix fash_` |

Labels come from the published clip titles and article legends. Two edus2 files are exact duplicates of
others (`FAST_lt_positive_free_fluid`, `PCE_negative`) and are not used.

The retrieval condition uses the open-access article by Cheng et al., Front Med 2021;8:707437
(doi:10.3389/fmed.2021.707437, CC BY), saved as `downloads/rag/cheng2021.pdf`.

## Run
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_detector.py                                   # results/detector
for m in external ccomp; do
  .venv/bin/python baseline.py --videos videos --labels labels.csv --out results/baseline_$m \
      --contours $m --stride 5 --max-train 40000
done
.venv/bin/python vlm_audit.py                                      # results/vlm (GPU, about 10 GB)
.venv/bin/python make_figures.py                                   # figures/
```
Tested with Python 3.14, OpenCV 5.1, scikit-learn 1.10, PyTorch 2.11 and an RTX 3080 (10 GB).
The Llama model is the 4-bit copy `unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit` of Meta's released weights.

## License
Code: MIT (see `LICENSE`). Figures and overlay images contain frames from the clips above and keep the
clips' licenses (CC BY-NC-SA 3.0 for edus2, CC BY 2.0 for FASH).
