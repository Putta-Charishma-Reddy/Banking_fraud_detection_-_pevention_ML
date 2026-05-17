# merge_data.py
import pandas as pd
import os


def merge_data(data_folder="data"):
    """
    Loads and merges only the files needed for model training:
      train.csv              — features + Target label
      Lambda_wts.csv         — lambda_wt        (join on Group)
      Qset_tats.csv          — qsets_normalized_tat (join on id, grouped)
      Geo_scores.csv         — geo_score            (join on id, grouped)
      instance_scores.csv    — instance_scores      (join on id, grouped)

    test_share.csv is intentionally excluded — it has no Target column
    and is only needed for the notebook's final export step, not for training.
    """
    if not os.path.exists(data_folder):
        raise FileNotFoundError(f"'{data_folder}' folder not found!")

    required = {
        "train":    "train.csv",
        "lmd":      "Lambda_wts.csv",
        "qset":     "Qset_tats.csv",
        "geo":      "Geo_scores.csv",
        "instance": "instance_scores.csv",
    }

    missing = [v for v in required.values()
               if not os.path.exists(os.path.join(data_folder, v))]
    if missing:
        raise FileNotFoundError(f"Missing files in '{data_folder}': {missing}")

    def load(name):
        return pd.read_csv(os.path.join(data_folder, required[name]))

    train    = load("train")
    lmd      = load("lmd")
    qset     = load("qset").groupby("id").mean()
    geo      = load("geo").groupby("id").mean()
    instance = load("instance").groupby("id").mean()

    # Fill NaNs in lookup tables before joining
    qset["qsets_normalized_tat"] = qset["qsets_normalized_tat"].fillna(
        qset["qsets_normalized_tat"].median()
    )
    geo["geo_score"] = geo["geo_score"].fillna(geo["geo_score"].median())

    # Structured left-joins
    df = train.merge(lmd,      on="Group", how="left")
    df = df.merge(qset,        on="id",    how="left")
    df = df.merge(geo,         on="id",    how="left")
    df = df.merge(instance,    on="id",    how="left")

    # Encode Group after merging (matches notebook)
    df["Group"] = df["Group"].astype("category").cat.codes

    return df


def preprocess_data(df, target_column=None):
    """
    Prepares data for training or prediction.
    - Drops id (not a feature).
    - Fills remaining numeric NaNs with column medians.
    - One-hot encodes any leftover object columns (excluding target).
    - target_column=None is safe to pass for prediction input rows.
    """
    df = df.copy()

    # Drop columns that must never be features
    df = df.drop(columns=["id", "data"], errors="ignore")

    # Fill numeric NaNs
    df = df.fillna(df.median(numeric_only=True))

    # One-hot encode any remaining object columns, never the target
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if target_column and target_column in cat_cols:
        cat_cols.remove(target_column)
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    return df