import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from ucimlrepo import fetch_ucirepo

def select_features(X_train, y_train, n_features=5, mi_floor=0.005, corr_max=0.70, seed=42): #pick features using training data only
    
    mi = pd.Series(mutual_info_classif(X_train, y_train, discrete_features=True, random_state=seed), index=X_train.columns).sort_values(ascending=False, kind="stable") #rank by MI

    candidates = mi[mi >= mi_floor].index #list every feature above our floor (completely arbitrary)
    corr = X_train[candidates].corr(method="spearman").abs() #for these kept features, keep it only if it's spearman correlation is less than our cutoff of 0.70 (r = 0.70, r^2 = 0.49, roughly half of the variance is shared)

    kept = []
    for f in candidates:  # highest MI first
        if all(corr.loc[f, k] <= corr_max for k in kept):
            kept.append(f)
    return kept[:n_features] # n_features = 5 was chosen from our EDA, since 5-fold CV was most effective for F1 scores 

def load_data(seed=42, verbose=True, select=True, n_features=5): #more details and info as run goes on, idk i like it

    # Split: stratified 60 / 20 / 20
    phishing_websites = fetch_ucirepo(id=327)
    X = phishing_websites.data.features
    y = phishing_websites.data.targets

    feat_cols = list(X.columns)

    y_bin = (y.squeeze() == -1).astype(int).rename("phishing")  # phishing = 1, legit = 0, rename it as phishing

    n_raw = len(X)
    df = X.assign(phishing=y_bin).drop_duplicates().reset_index(drop=True)  # features + label

    if verbose:
        print(f"Went from {n_raw} rows to {len(df)} after dropping {n_raw - len(df)} exact duplicates")
        print("Phishing rate after cleaning:", round(df['phishing'].mean(), 3))

    X_clean, y_clean = df[feat_cols], df["phishing"]

    X_train, X_tmp, y_train, y_tmp = train_test_split(X_clean, y_clean, test_size=0.40, stratify=y_clean, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    if select:
        cols = select_features(X_train, y_train, n_features=n_features, seed=seed) 
        X_train, X_val, X_test = X_train[cols], X_val[cols], X_test[cols]
        if verbose:
            print(f"Selected {len(cols)} features:", cols)

    if verbose:
        print("train / val / test:", len(X_train), len(X_val), len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
