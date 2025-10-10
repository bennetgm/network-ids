import time
import joblib
import numpy as np
from data_prep import load_raw, prepare_features, LABEL_COL

ALERT_THRESHOLD = 0.50  # probability cutoff

def main():
    # load train/test for consistent preprocessing
    train_df, test_df = load_raw()
    X_train, y_train, X_test, y_test = prepare_features(train_df, test_df)

    # load model
    model_path = "../data/network_ids_model.pkl"
    model = joblib.load(model_path)
    print(f"Loaded model: {model_path}")

    has_proba = hasattr(model, "predict_proba")

    print("Simulating live stream from KDDTest+ ... Ctrl+C to stop.\n")
    for i in range(len(X_test)):
        x = X_test.iloc[i:i+1]
        true_label = int(y_test.iloc[i])

        if has_proba:
            proba_attack = float(model.predict_proba(x)[0][1])
            pred = int(proba_attack >= ALERT_THRESHOLD)
        else:
            pred = int(model.predict(x)[0])
            proba_attack = np.nan

        status = "ATTACK" if pred == 1 else "NORMAL"
        truth  = "ATTACK" if true_label == 1 else "NORMAL"
        flag = "OK" if pred == true_label else "OOPS"

        print(f"[{i:05d}] pred={status:<7} p_attack={proba_attack:.3f}  truth={truth:<7} {flag}")


if __name__ == "__main__":
    main()