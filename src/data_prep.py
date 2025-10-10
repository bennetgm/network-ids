import os
import pandas as pd
from typing import Tuple, Dict
from sklearn.preprocessing import LabelEncoder

# NSL-KDD dataset schema (41 features + label + difficulty)
COLUMNS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

# Columns
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
LABEL_COL = "label"
DROP_COLS = ["difficulty"]

# Load train and test files
def load_raw(train_path: str = "../data/KDDTrain+.txt",
             test_path: str = "../data/KDDTest+.txt") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw train/test files into DataFrames."""
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Testing file not found: {test_path}")

    train_df = pd.read_csv(train_path, names=COLUMNS)
    test_df  = pd.read_csv(test_path, names=COLUMNS)
    return train_df, test_df

# Preprocessing helpers
def binarize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map 'normal' to 0, others to 1."""
    df = df.copy()
    df[LABEL_COL] = df[LABEL_COL].apply(lambda x: 0 if str(x).strip().lower() == "normal" else 1)
    return df

def fit_transform_categoricals(train_df: pd.DataFrame,
                               test_df: pd.DataFrame,
                               cat_cols=CATEGORICAL_COLS) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, LabelEncoder]]:
    """Encode categorical cols consistently across train/test."""
    train_df = train_df.copy()
    test_df = test_df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
        le.fit(combined)
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
        encoders[col] = le

    return train_df, test_df, encoders

def drop_unused(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unused cols."""
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])

def prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Preprocess and split into X/y train/test."""
    train_df = binarize_labels(train_df)
    test_df = binarize_labels(test_df)

    train_df, test_df, _ = fit_transform_categoricals(train_df, test_df)

    train_df = drop_unused(train_df)
    test_df = drop_unused(test_df)

    X_train = train_df.drop(columns=[LABEL_COL])
    y_train = train_df[LABEL_COL]
    X_test  = test_df.drop(columns=[LABEL_COL])
    y_test  = test_df[LABEL_COL]

    return X_train, y_train, X_test, y_test

# Quick test run
if __name__ == "__main__":
    tr, te = load_raw()
    print(f"Loaded: train={tr.shape}, test={te.shape}")

    print("\nLabel counts (raw):")
    print(tr[LABEL_COL].value_counts())

    X_tr, y_tr, X_te, y_te = prepare_features(tr, te)
    print("\nPrepared shapes:")
    print("X_train:", X_tr.shape, " y_train:", y_tr.shape)
    print("X_test :", X_te.shape, " y_test :", y_te.shape)

    print("\nPreview (first 5 rows of X_train):")
    print(X_tr.head())