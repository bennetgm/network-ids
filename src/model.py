import joblib
from sklearn.ensemble import RandomForestClassifier
from data_prep import load_raw, prepare_features

MODEL_PATH = "../data/network_ids_model.pkl"

def train_and_save():
    train_df, test_df = load_raw(
    train_path="/Users/bennet/Documents/network-ids/data/KDDTrain+.txt",
    test_path="/Users/bennet/Documents/network-ids/data/KDDTest+.txt"
)
    X_train, y_train, X_test, y_test = prepare_features(train_df, test_df)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)

    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_and_save()