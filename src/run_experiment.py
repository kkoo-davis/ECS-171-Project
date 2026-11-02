"""Run the randomization test: train each model on increasingly corrupted
training labels and record train/validation/test accuracy.

Usage (from the repository root):

    python -m src.run_experiment
    python -m src.run_experiment --models lr rf --seeds 10
    python -m src.run_experiment --synthetic      # quick check, no dataset needed

Expected interfaces from teammates' modules:

    src/data.py    load_data() -> X_train, X_val, X_test, y_train, y_val, y_test
    src/models.py  get_model(name, random_state=0) -> object with fit / predict

Only the training labels are corrupted. Validation and test labels stay clean,
so test accuracy measures real generalization.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.corrupt import corrupt_labels, fraction_changed

DEFAULT_RATES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
DEFAULT_MODELS = ["lr", "rf"]
RESULTS_DIR = Path("results")


# --------------------------------------------------------------------------
# Model and data loading
# --------------------------------------------------------------------------
def _fallback_get_model(name, random_state=0):
    """Plain scikit-learn defaults, used only until src/models.py is ready."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    if name == "lr":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if name == "lr_weak_reg":  # very little regularization = more capacity
        return LogisticRegression(C=1e4, max_iter=5000, random_state=random_state)
    if name == "rf":  # unrestricted depth: can memorize the training set
        return RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=random_state
        )
    if name == "rf_depth5":  # restricted depth = less capacity
        return RandomForestClassifier(
            n_estimators=100, max_depth=5, n_jobs=-1, random_state=random_state
        )
    raise ValueError(f"Unknown model name: {name!r}")


def _resolve_get_model():
    try:
        from src.models import get_model

        return get_model
    except ImportError:
        print("WARNING: src.models.get_model not found; using built-in defaults.")
        return _fallback_get_model


def _make_synthetic_data(n=11055, d=30, seed=0):
    """Fake data shaped like the phishing dataset (features in {-1, 0, 1})."""
    rng = np.random.default_rng(seed)
    X = rng.choice([-1, 0, 1], size=(n, d))
    w = rng.normal(size=d)
    y = np.where(X @ w + rng.normal(scale=2.0, size=n) > 0, 1, -1)
    i1, i2 = int(0.7 * n), int(0.85 * n)
    return X[:i1], X[i1:i2], X[i2:], y[:i1], y[i1:i2], y[i2:]


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------
def run_experiment(data, model_names, rates, seeds, get_model):
    X_train, X_val, X_test, y_train, y_val, y_test = data
    rows = []

    for model_name in model_names:
        for rate in rates:
            for seed in range(seeds):
                y_corrupt = corrupt_labels(y_train, rate, seed=seed)

                model = get_model(model_name, random_state=seed)
                t0 = time.time()
                model.fit(X_train, y_corrupt)
                fit_seconds = time.time() - t0

                train_pred = model.predict(X_train)
                rows.append(
                    {
                        "model": model_name,
                        "rate": rate,
                        "seed": seed,
                        "frac_changed": fraction_changed(y_train, y_corrupt),
                        # accuracy on the labels the model was trained on
                        "train_acc": float(np.mean(train_pred == y_corrupt)),
                        # accuracy on the original, uncorrupted training labels
                        "train_acc_true": float(np.mean(train_pred == y_train)),
                        "val_acc": float(np.mean(model.predict(X_val) == y_val)),
                        "test_acc": float(np.mean(model.predict(X_test) == y_test)),
                        "fit_seconds": fit_seconds,
                    }
                )
            print(f"done: model={model_name} rate={rate:.0%}")

    return pd.DataFrame(rows)


def summarize(results):
    metrics = ["train_acc", "train_acc_true", "val_acc", "test_acc"]
    summary = results.groupby(["model", "rate"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    return summary.reset_index()


def plot_results(summary, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(summary["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4), sharey=True, squeeze=False
    )

    for ax, model_name in zip(axes[0], models):
        s = summary[summary["model"] == model_name].sort_values("rate")
        x = s["rate"] * 100
        for col, label in [("train_acc", "Train"), ("test_acc", "Test")]:
            ax.errorbar(
                x,
                s[f"{col}_mean"],
                yerr=s[f"{col}_std"].fillna(0),
                marker="o",
                capsize=3,
                label=label,
            )
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance")
        ax.set_title(model_name)
        ax.set_xlabel("Training label corruption (%)")
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.3)

    axes[0][0].set_ylabel("Accuracy")
    axes[0][-1].legend(loc="lower left")
    fig.suptitle("Randomization test on UCI Phishing Websites")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--rates", nargs="+", type=float, default=DEFAULT_RATES)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="use generated data instead of src.data.load_data()",
    )
    args = parser.parse_args()

    if args.synthetic:
        data = _make_synthetic_data()
    else:
        from src.data import load_data

        data = load_data()

    get_model = _resolve_get_model()

    args.out.mkdir(parents=True, exist_ok=True)
    results = run_experiment(data, args.models, args.rates, args.seeds, get_model)
    summary = summarize(results)

    results.to_csv(args.out / "results_raw.csv", index=False)
    summary.to_csv(args.out / "results_summary.csv", index=False)
    plot_results(summary, args.out / "accuracy_vs_corruption.png")

    print(f"\nSaved results to {args.out}/")
    cols = ["model", "rate", "train_acc_mean", "test_acc_mean"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
