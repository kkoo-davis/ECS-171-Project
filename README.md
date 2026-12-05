# Randomization Tests with Classical Models on Phishing Website Data

Inspired by Zhang et al., ["Understanding deep learning requires rethinking generalization"](https://arxiv.org/abs/1611.03530) (ICLR 2017).

## Overview

Zhang et al. (2017) showed that deep neural networks can perfectly fit completely random labels on image data, which means model capacity and explicit regularization alone cannot explain why deep networks generalize. This project runs the same kind of **randomization test** on classical models (logistic regression and random forest) using structured, tabular phishing website data. We randomly corrupt a fraction of the training labels and measure how train and test accuracy change as corruption goes from 0% to 100%. The goal is to see whether the paper's conclusions hold for discrete-feature tabular data, and whether generalization depends more on implicit regularization and properties of the data than on model size.

## Dataset
[UCI Phishing Websites Dataset](https://archive.ics.uci.edu/dataset/327/phishing+websites): about 11,000 websites, 30 features with values in {-1, 0, 1}, and a binary label (phishing vs. legitimate).

## Method
- **Task:** binary classification (phishing vs. legitimate)
- **Models:** logistic regression, random forest
- **Corruption:** training labels randomly corrupted at 0%, 20%, 40%, 60%, 80%, and 100%
- **Evaluation:** validation and test labels stay clean; each setting is repeated over multiple random seeds, reporting mean and standard deviation of train and test

## Repository Structure
```
.
├── data/               # raw and processed data
├── src/
│   ├── data.py         # loading, scaling, train/val/test split
│   ├── corrupt.py      # label corruption
│   ├── models.py       # model definitions
│   └── run_experiment.py
├── notebooks/          # EDA and analysis
└── results/            # tables and plots
```

## Model comparison page
`results/model_comparison.html` is a single self-contained page comparing all six models: train vs. test accuracy at each corruption level, the full accuracy curves side by side, and every model's prediction for a website you describe. The buttons jump to the main levels (0%, 20%, …, 100%) and the slider covers every 5% in between. Open it in any browser; it needs no server.

The models use all 30 features, so the random forest and the large MLP can memorize even fully random labels. The predictor lets you set the 5 most informative features and holds the other 25 at their most common value.

To rebuild it (trains whatever is missing; saved fits live in `results/demo_cache_30f.json`):

```
python -m app.build_demo                    # 10 seeds per setting, 1 for mlp_large
python -m app.build_demo --features 5       # only the 5 selected features
python -m app.build_demo --retrain          # start over
```

## Reference

C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals, "Understanding deep learning requires rethinking generalization," in *Proc. 5th Int. Conf. Learn. Represent. (ICLR)*, 2017.

