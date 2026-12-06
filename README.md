# Randomization Tests with Classical Models on Phishing Website Data

ECS 171 (Machine Learning), UC Davis, Fall 2026. Team: Kristine Koo, Mark Chao, Armaan Bhargava-Shah.

Inspired by Zhang et al., ["Understanding deep learning requires rethinking generalization"](https://arxiv.org/abs/1611.03530) (ICLR 2017).

## Overview

Zhang et al. (2017) showed that deep neural networks can perfectly fit completely random labels on image data, so model capacity and explicit regularization alone cannot explain why networks generalize. We run the same **randomization test** on a small tabular security dataset with classical models and multilayer perceptrons (MLPs). We corrupt a fraction of the *training* labels, from 0% to 100%, keep validation and test labels clean, and measure how training and test accuracy change.

**Main finding:** models with enough capacity to memorize noise (the unrestricted random forest and a 512x512 MLP) fit the corrupted training labels almost perfectly at every level, and their clean test accuracy falls the fastest as corruption rises. Low-capacity models (logistic regression, a 20-unit MLP, a depth-5 forest) cannot fit the noise and hold up better. At 100% corruption every model is near chance.

## Dataset

[UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites): 11,055 websites, 30 discrete features coded -1/0/1, and a binary label (phishing vs. legitimate). The code downloads it at run time with `ucimlrepo`, so no data files are stored in this repository.

Preprocessing (`src/data.py`):
- Remove exact duplicate rows (5,206 of 11,055), leaving 5,849.
- Stratified 60/20/20 train/validation/test split (seed 42).
- Optional feature selection on the training split only: rank by mutual information, drop features below 0.005, drop features with Spearman correlation above 0.70, keep the top 5 (`sslfinal_state`, `url_of_anchor`, `prefix_suffix`, `having_sub_domain`, `web_traffic`).
- Models one-hot encode the -1/0/1 features (`src/models.py`).

## Models

| Name | Description |
|---|---|
| `lr` | Logistic regression |
| `lr_weak_reg` | Logistic regression with very weak regularization (`C=1e4`) |
| `mlp_small` | MLP, one hidden layer of 20 units |
| `mlp_large` | MLP, two hidden layers of 512 units |
| `rf` | Random forest, 100 trees, no depth limit |
| `rf_depth5` | Random forest, 100 trees, max depth 5 (capacity control) |

## Setup

Requires Python 3.9 or newer.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Repository structure

```
.
├── app/
│   ├── build_demo.py        # trains models and builds the demo page
│   └── template.html        # page template
├── src/
│   ├── data.py              # download, dedupe, split, feature selection
│   ├── corrupt.py           # label corruption
│   ├── models.py            # model definitions
│   └── run_experiment.py    # command-line experiment runner
├── results/
│   ├── model_comparison.html   # the interactive demo page
│   └── demo_cache_*.json       # saved fits used by the demo page
└── requirements.txt
```

## Web demo (model comparison page)

`results/model_comparison.html` is a self-contained page. Open it in any browser; it needs no server. It shows, for all six models:
- train and test accuracy at every corruption level (quick buttons for 0/20/40/60/80/100% and a slider for every 5%);
- the full accuracy curves side by side;
- a predictor: describe a website with the 5 most informative features and see every model's phishing probability. The other 25 features are held at their most common value.

The demo models use all 30 features. To rebuild the page (trains only what is missing; fits are cached in `results/demo_cache_30f.json`):

```
python -m app.build_demo                    # 10 seeds per setting, 1 seed for mlp_large
python -m app.build_demo --features 5       # only the 5 selected features
python -m app.build_demo --retrain          # start over
```

`mlp_large` takes about a minute and a half per fit, so a full rebuild is slow.

## Experiment runner

`src/run_experiment.py` runs the randomization test from the command line. It can run any model defined in `src/models.py` (pass the names with `--models`; the default is only `lr` and `rf`). It writes `results_raw.csv`, `results_summary.csv` and `accuracy_vs_corruption.png`:

```
python -m src.run_experiment                                  # default: lr and rf, 5 seeds
python -m src.run_experiment --models lr mlp_small mlp_large rf rf_depth5 --seeds 10 --out results_run
python -m src.run_experiment --synthetic                      # quick check, no download
```

Only the training labels are corrupted, using `src/corrupt.py`. By default a corrupted label is redrawn uniformly at random, so for binary labels about half of the redrawn labels keep their value (the effective flip rate is about half the stated rate). The runner calls `load_data()` with its defaults, which keeps the 5 selected features; the results reported in the paper come from the demo build above, which uses all 30.

## Reproducing the results

The numbers in the final report are the means in `results/demo_cache_30f.json`, shown on the demo page. Rebuild them with `python -m app.build_demo`.

## Reference

C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals, "Understanding deep learning requires rethinking generalization," in *Proc. 5th Int. Conf. Learn. Represent. (ICLR)*, 2017.
