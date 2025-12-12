import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

os.makedirs("models", exist_ok=True)

def make_synthetic_dataset(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    X = []
    y_beh = []
    y_fall = []
    for i in range(n):
        mean_feats = rng.normal(loc=0.5, scale=0.12, size=5)
        std_feats = np.abs(rng.normal(loc=0.02, scale=0.015, size=5))
        X.append(np.concatenate([mean_feats, std_feats]))
        aggressive = (mean_feats[0] > 0.57 and std_feats[4] > 0.025) or (rng.rand() < 0.08)
        fall = (mean_feats[2] < 0.42 and mean_feats[3] < 0.5) or (rng.rand() < 0.06)
        y_beh.append(1 if aggressive else 0)
        y_fall.append(1 if fall else 0)
    return np.vstack(X), np.array(y_beh), np.array(y_fall)

def train_and_save():
    print("Generating synthetic dataset...")
    X, yb, yf = make_synthetic_dataset(2500)
    print("Training behavior model...")
    clf_beh = RandomForestClassifier(n_estimators=100, random_state=1)
    clf_beh.fit(X, yb)
    print("Training fall model...")
    clf_fall = RandomForestClassifier(n_estimators=100, random_state=2)
    clf_fall.fit(X, yf)

    joblib.dump(clf_beh, "models/behavior_model.pkl")
    joblib.dump(clf_fall, "models/fall_model.pkl")
    print("Saved models to models/")

if __name__ == "__main__":
    train_and_save()
