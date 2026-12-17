"""Fake news detector: TF-IDF + logistic regression (scikit-learn only, fully offline).

Train on one labelled CSV:
    python fake_news_detector.py train --data news.csv --text-col text --label-col label

Train on the ISOT / Kaggle "Fake and Real News" pair:
    python fake_news_detector.py train --fake Fake.csv --true True.csv

Classify new text:
    python fake_news_detector.py predict "Some headline or article text"
    python fake_news_detector.py predict --file article.txt
"""
import argparse
import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

MODEL_PATH = "fake_news_model.joblib"

# Real articles in ISOT start with "WASHINGTON (Reuters) - ...". Left in, the model
# just learns "Reuters = real" and scores ~99% without learning anything useful.
DATELINE = re.compile(r"^.{0,80}?\(Reuters\)\s*-\s*")


def clean(text: str) -> str:
    text = DATELINE.sub("", str(text))
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load(args) -> pd.DataFrame:
    if args.fake and args.true:
        fake, true = pd.read_csv(args.fake), pd.read_csv(args.true)
        fake["label"], true["label"] = "fake", "real"
        df = pd.concat([fake, true], ignore_index=True)
        title = df["title"].fillna("") if "title" in df else ""
        df["text"] = title + ". " + df["text"].fillna("")
    elif args.data:
        df = pd.read_csv(args.data)
        df = df.rename(columns={args.text_col: "text", args.label_col: "label"})
    else:
        sys.exit("Give either --data, or both --fake and --true.")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].map(clean)
    df["label"] = df["label"].astype(str)
    df = df[df["text"].str.len() > 20].drop_duplicates("text")
    return df


def logistic() -> LogisticRegression:
    try:                                   # newer scikit-learn renamed C to alpha (= 1/C)
        return LogisticRegression(alpha=0.2, max_iter=2000, class_weight="balanced")
    except TypeError:
        return LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced")


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),   # single words and word pairs
            min_df=2,             # ignore terms seen in only one article
            max_df=0.9,           # ignore terms in almost every article
            sublinear_tf=True,
            max_features=200_000,
        )),
        ("clf", logistic()),
    ])


def train(args):
    df = load(args)
    print(f"{len(df)} articles\n{df['label'].value_counts().to_string()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )
    model = build_model()

    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
    print(f"5-fold CV macro-F1 on training split: {cv.mean():.3f} +/- {cv.std():.3f}\n")

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Held-out test set:")
    print(classification_report(y_test, pred, digits=3))
    labels = list(model.classes_)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y_test, pred, labels=labels),
                       index=labels, columns=labels).to_string(), "\n")

    # Which words push the decision each way (binary case)
    if len(labels) == 2:
        terms = np.array(model["tfidf"].get_feature_names_out())
        coef = model["clf"].coef_[0]
        order = np.argsort(coef)
        print(f"Strongest '{labels[0]}' signals: {', '.join(terms[order[:20]])}")
        print(f"Strongest '{labels[1]}' signals: {', '.join(terms[order[-20:][::-1]])}")

    joblib.dump(model, args.model)
    print(f"\nSaved model to {args.model}")


def predict(args):
    model = joblib.load(args.model)
    text = open(args.file, encoding="utf-8").read() if args.file else " ".join(args.text)
    if not text.strip():
        sys.exit("Give some text, or --file.")
    probs = model.predict_proba([clean(text)])[0]
    for label, p in sorted(zip(model.classes_, probs), key=lambda t: -t[1]):
        print(f"{label:>8}: {p:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", help="single CSV with a text column and a label column")
    t.add_argument("--text-col", default="text")
    t.add_argument("--label-col", default="label")
    t.add_argument("--fake", help="CSV of fake articles (ISOT Fake.csv)")
    t.add_argument("--true", help="CSV of real articles (ISOT True.csv)")
    t.add_argument("--model", default=MODEL_PATH)
    t.set_defaults(func=train)

    p = sub.add_parser("predict")
    p.add_argument("text", nargs="*")
    p.add_argument("--file")
    p.add_argument("--model", default=MODEL_PATH)
    p.set_defaults(func=predict)

    args = ap.parse_args()
    args.func(args)
