from sklearn.metrics import classification_report, confusion_matrix
import joblib
from data_prep import load_raw, prepare_features

MODEL_PATH = "../data/network_ids_model.pkl"

def main():
    # load data
    train_df, test_df = load_raw()
    X_train, y_train, X_test, y_test = prepare_features(train_df, test_df)

    # load model
    model = joblib.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")

    # predictions
    y_pred = model.predict(X_test)

    # metrics
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()