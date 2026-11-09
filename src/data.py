import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

def load_data(seed=42, verbose=True): #more details and info as run goes on, idk i like it

    # Split: stratified 60 / 20 / 20 
    phishing_websites = fetch_ucirepo(id=327)
    X = phishing_websites.data.features
    y = phishing_websites.data.targets

    feat_cols = list(X.columns)

    y_bin = (y.squeeze() == -1).astype(int).rename("phishing")  # phishing = 1, legit = 0

    n_raw = len(X)
    df = X.assign(phishing=y_bin).drop_duplicates().reset_index(drop=True)  # features + label

    if verbose:
        print(f"Went from {n_raw} rows to {len(df)} after dropping {n_raw - len(df)} exact duplicates")
        print("Phishing rate after cleaning:", round(df['phishing'].mean(), 3))

    X_clean, y_clean = df[feat_cols], df["phishing"]

    X_train, X_tmp, y_train, y_tmp = train_test_split(X_clean, y_clean, test_size=0.40, stratify=y_clean, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    if verbose:
        print("train / val / test:", len(X_train), len(X_val), len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    load_data()
