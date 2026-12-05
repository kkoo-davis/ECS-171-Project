"""Build a single self-contained page comparing every model under label corruption.

Run from the repository root:

    .venv/bin/python -m app.build_demo                 # all 30 features, train what's missing
    .venv/bin/python -m app.build_demo --features 5    # only the 5 selected features
    .venv/bin/python -m app.build_demo --retrain       # ignore saved results

Every fit is saved to results/demo_cache_<N>f.json as soon as it finishes, so an
interrupted run picks up where it stopped. mlp_large takes minutes per fit, so it
gets fewer seeds by default (--mlp-large-seeds).

The output, results/model_comparison.html, needs no server: open it in a browser.
"""

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.corrupt import corrupt_labels, fraction_changed
from src.data import load_data, select_features
from src.models import get_model

# NumPy 2.0 on macOS Accelerate emits spurious matmul warnings during fitting.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "template.html"
OUTPUT = ROOT / "results" / "model_comparison.html"

RATES = [round(i * 0.05, 2) for i in range(21)]  # every 5%, so the page can show in-between levels
MAIN_RATES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]       # the levels on the quick-pick buttons
N_ALL_FEATURES = 30
N_PREDICTOR_FEATURES = 5  # the predictor exposes this many features; the rest stay at their most common value

MODELS = [
    {"key": "lr", "label": "Logistic regression", "detail": "Default L2 (C = 1)", "family": "Linear", "capacity": "Low"},
    {"key": "lr_weak_reg", "label": "Logistic regression, weak reg.", "detail": "C = 10,000", "family": "Linear", "capacity": "Low"},
    {"key": "mlp_small", "label": "MLP, small", "detail": "1 × 20 hidden units", "family": "Neural net", "capacity": "Medium"},
    {"key": "mlp_large", "label": "MLP, large", "detail": "2 × 512 hidden units", "family": "Neural net", "capacity": "High"},
    {"key": "rf_depth5", "label": "Random forest, depth 5", "detail": "100 trees, max depth 5", "family": "Trees", "capacity": "Medium"},
    {"key": "rf", "label": "Random forest", "detail": "100 trees, unlimited depth", "family": "Trees", "capacity": "High"},
]

# UCI Phishing Websites encoding: 1 = legitimate-looking, 0 = suspicious, -1 = phishy.
FEATURE_INFO = {
    "sslfinal_state": ("SSL certificate", {1: "HTTPS, trusted issuer, cert 1+ yr old", 0: "HTTPS, untrusted issuer", -1: "No HTTPS (or other)"}),
    "url_of_anchor": ("Links to other domains", {1: "Under 31%", 0: "31% to 67%", -1: "Over 67%"}),
    "prefix_suffix": ("Dash in domain name", {1: "No dash", -1: "Has a dash"}),
    "having_sub_domain": ("Subdomains", {1: "None", 0: "One", -1: "Two or more"}),
    "web_traffic": ("Web traffic rank", {1: "Top 100k", 0: "Below top 100k", -1: "Not ranked"}),
    "having_ip_address": ("IP address in URL", {1: "No", -1: "Yes"}),
    "url_length": ("URL length", {1: "Under 54", 0: "54 to 75", -1: "Over 75"}),
    "request_url": ("External objects", {1: "Under 22%", -1: "22% or more"}),
    "links_in_tags": ("Links in meta/script tags", {1: "Under 17%", 0: "17% to 81%", -1: "Over 81%"}),
    "domain_registeration_length": ("Domain registration", {1: "Over a year", -1: "A year or less"}),
    "google_index": ("Google indexed", {1: "Yes", -1: "No"}),
    "age_of_domain": ("Domain age", {1: "6 months or more", -1: "Under 6 months"}),
}


def memorization_ceiling(X, y):
    """Best train accuracy any classifier can reach: rows with identical
    features must get the same prediction, so each group scores its majority."""
    df = X.copy()
    df["_y"] = np.asarray(y)
    counts = df.groupby(list(X.columns))["_y"].agg(["sum", "count"])
    return float(np.maximum(counts["sum"], counts["count"] - counts["sum"]).sum() / len(df))


def main():
    parser = argparse.ArgumentParser(description="Build the model comparison page")
    parser.add_argument("--features", type=int, default=N_ALL_FEATURES,
                        help="30 uses every feature; fewer uses the project's feature selection")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--mlp-large-seeds", type=int, default=1)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=[m["key"] for m in MODELS])
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    use_all = args.features >= N_ALL_FEATURES
    X_train, X_val, X_test, y_train, y_val, y_test = load_data(
        seed=args.data_seed, verbose=True, select=not use_all, n_features=args.features)
    cols = list(X_train.columns)
    CACHE = ROOT / "results" / f"demo_cache_{len(cols)}f.json"

    # The predictor lets you set a few features; every other feature is held at its
    # most common training value. Every combination of the few is precomputed.
    shown = select_features(X_train, y_train, n_features=N_PREDICTOR_FEATURES, seed=args.data_seed)
    values = {c: sorted({int(v) for v in pd.concat([X_train[c], X_val[c], X_test[c]])}, reverse=True) for c in cols}
    held = {c: int(X_train[c].mode()[0]) for c in cols if c not in shown}
    combos = pd.DataFrame(list(itertools.product(*[values[c] for c in shown])), columns=shown)
    for c, v in held.items():
        combos[c] = v
    combos = combos[cols]

    cache = {}
    if CACHE.exists() and not args.retrain:
        cache = json.loads(CACHE.read_text())
        if cache.get("data_seed") != args.data_seed or cache.get("features") != cols:
            print("Saved results were made with different data settings; retraining.")
            cache = {}
    cache.update({"data_seed": args.data_seed, "features": cols})
    fits = cache.setdefault("fits", {})

    def save():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))

    todo = []
    for m in args.models:
        n_seeds = args.mlp_large_seeds if m == "mlp_large" else args.seeds
        for rate in RATES:
            for seed in range(n_seeds):
                if f"{m}|{rate:g}|{seed}" not in fits:
                    todo.append((m, rate, seed))
    print(f"{len(todo)} fits to run ({sum(1 for t in todo if t[0] == 'mlp_large')} of them mlp_large).")

    for i, (m, rate, seed) in enumerate(todo, 1):
        y_corrupt = corrupt_labels(y_train, rate, seed=seed)
        model = get_model(m, random_state=seed)
        t0 = time.time()
        model.fit(X_train, y_corrupt)
        secs = time.time() - t0
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        rec = {
            "model": m, "rate": rate, "seed": seed, "fit_seconds": secs,
            "frac_changed": fraction_changed(y_train, y_corrupt),
            "ceiling": memorization_ceiling(X_train, y_corrupt),
            "train_acc": float(np.mean(train_pred == y_corrupt)),
            "train_acc_true": float(np.mean(train_pred == np.asarray(y_train))),
            "val_acc": float(np.mean(model.predict(X_val) == np.asarray(y_val))),
            "test_acc": float(np.mean(test_pred == np.asarray(y_test))),
        }
        if seed == 0:
            classes = list(model.classes_)
            rec["proba"] = [round(float(p), 4) for p in model.predict_proba(combos)[:, classes.index(1)]]
        fits[f"{m}|{rate:g}|{seed}"] = rec
        save()
        print(f"[{i}/{len(todo)}] {m:12s} rate={rate:.0%} seed={seed}  "
              f"train={rec['train_acc']:.3f} test={rec['test_acc']:.3f}  ({secs:.1f}s)")

    # Aggregate across seeds.
    df = pd.DataFrame([f for f in fits.values() if f["model"] in args.models])
    metrics = ["train_acc", "train_acc_true", "val_acc", "test_acc", "ceiling", "fit_seconds"]
    agg = df.groupby(["model", "rate"])[metrics].agg(["mean", "std"]).fillna(0)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["seeds"] = df.groupby(["model", "rate"]).size()
    agg = agg.reset_index()

    proba = {}
    for f in fits.values():
        if f["seed"] == 0 and "proba" in f and f["model"] in args.models:
            proba.setdefault(f["model"], {})[f"{f['rate']:g}"] = f["proba"]

    data = {
        "models": [m for m in MODELS if m["key"] in args.models],
        "rates": RATES,
        "main_rates": MAIN_RATES,
        "summary": agg.round(5).to_dict(orient="records"),
        "proba": proba,
        "features": [
            {"key": c, "label": FEATURE_INFO.get(c, (c, {}))[0],
             "options": [{"value": v, "label": FEATURE_INFO.get(c, (c, {}))[1].get(v, str(v))} for v in values[c]]}
            for c in shown
        ],
        "dataset": {
            "train": len(X_train), "val": len(X_val), "test": len(X_test),
            "phishing_rate": round(float(pd.concat([y_train, y_val, y_test]).mean()), 3),
            "distinct_train_rows": int(X_train.drop_duplicates().shape[0]),
            "n_features": len(cols),
            "n_held": len(held),
            "data_seed": args.data_seed,
        },
        "built": time.strftime("%Y-%m-%d"),
    }

    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data).replace("</", "<\\/"))
    OUTPUT.write_text(html)
    print(f"\nWrote {OUTPUT.relative_to(ROOT)}. Open it in a browser.")


if __name__ == "__main__":
    main()
