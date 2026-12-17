"""Compare several classic ML models on the same fake-news data.

Keep this file in the same folder as fake_news_detector.py, then:
    python3 compare_models.py --fake Fake/Fake.csv --true True/True.csv

Every model gets the same train/test split and the same TF-IDF features,
so differences in the table come from the model type alone.
"""
import argparse
import time
import warnings

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from fake_news_detector import load

warnings.filterwarnings("ignore", category=FutureWarning)


def logistic():
    try:                                   # newer scikit-learn renamed C to alpha (= 1/C)
        return LogisticRegression(alpha=0.2, max_iter=2000)
    except TypeError:
        return LogisticRegression(C=5.0, max_iter=2000)


MODELS = {
    "Baseline (always majority)": lambda: DummyClassifier(strategy="most_frequent"),
    "Naive Bayes":                lambda: MultinomialNB(alpha=0.1),
    "Logistic Regression":        logistic,
    "Linear SVM":                 lambda: LinearSVC(),
    "SGD (linear, online)":       lambda: SGDClassifier(random_state=42),
    "Decision Tree":              lambda: DecisionTreeClassifier(max_depth=20, random_state=42),
    "Random Forest":              lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--fake")
    ap.add_argument("--true")
    ap.add_argument("--out", default="model_comparison.csv")
    args = ap.parse_args()

    df = load(args)
    print(f"{len(df)} articles\n")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )

    print("Building TF-IDF features (shared by all models)...")
    tfidf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                            min_df=2, max_df=0.9, sublinear_tf=True, max_features=200_000)
    Xtr, Xte = tfidf.fit_transform(X_train), tfidf.transform(X_test)
    print(f"{Xtr.shape[0]} training articles x {Xtr.shape[1]} features\n")

    rows = []
    for name, make in MODELS.items():
        print(f"Training {name}...", flush=True)
        model = make()
        t0 = time.perf_counter(); model.fit(Xtr, y_train); fit_s = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = model.predict(Xte); pred_s = time.perf_counter() - t0
        cm = confusion_matrix(y_test, pred, labels=["fake", "real"])
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro"),
            "fake_called_real": cm[0, 1],
            "real_called_fake": cm[1, 0],
            "train_seconds": fit_s,
            "predict_seconds": pred_s,
        })

    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    table.to_csv(args.out, index=False)
    print(f"\nResults on {len(y_test)} held-out articles (best first):\n")
    print(table.to_string(index=False, formatters={
        "accuracy": "{:.4f}".format, "macro_f1": "{:.4f}".format,
        "train_seconds": "{:.1f}".format, "predict_seconds": "{:.2f}".format,
    }))
    print(f"\nSaved table to {args.out}")
