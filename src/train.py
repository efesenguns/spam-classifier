"""Train and evaluate a model for each language and save it to the models/ folder.

Usage:
    python src/train.py          # both languages
    python src/train.py tr       # Turkish only
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from language import detect_language
from preprocess import clean_en, clean_tr

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
LANGS = ["en", "tr"]
PREPROCESSORS = {"en": clean_en, "tr": clean_tr}


def data_file(lang: str) -> Path:
    return DATA_DIR / f"sms_spam_{lang}.csv"


def model_file(lang: str) -> Path:
    return MODEL_DIR / f"spam_model_{lang}.joblib"


def build_pipeline(model_name: str = "nb", lang: str = "en") -> Pipeline:
    """Return a pipeline made of TF-IDF and a classifier."""
    vectorizer = TfidfVectorizer(
        preprocessor=PREPROCESSORS[lang],
        ngram_range=(1, 2),   # single words + two-word phrases ("free entry")
        min_df=2,             # drop words that appear in only one message
    )
    if model_name == "nb":
        clf = MultinomialNB(alpha=0.1)
    elif model_name == "lr":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def load_data(lang: str) -> pd.DataFrame:
    path = data_file(lang)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run 'python src/download_data.py' first."
        )
    df = pd.read_csv(path).dropna()
    # If the same message is in both train and test, the score looks too high, so we drop duplicates.
    return df.drop_duplicates(subset="text")


def train_language(lang: str) -> dict:
    df = load_data(lang)
    print(f"\n########## Language: {lang.upper()} — {len(df)} messages ##########")
    print(df["label"].value_counts().to_string(), "\n")

    # stratify: keep the same spam/ham ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    results = {}
    best_name, best_model, best_f1 = None, None, -1.0
    for name in ["nb", "lr"]:
        model = build_pipeline(name, lang)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        f1 = report["spam"]["f1-score"]
        results[name] = {
            "accuracy": report["accuracy"],
            "spam_precision": report["spam"]["precision"],
            "spam_recall": report["spam"]["recall"],
            "spam_f1": f1,
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=["ham", "spam"]).tolist(),
        }
        print(f"=== Model: {name} ===")
        print(classification_report(y_test, y_pred, digits=3))
        print("Confusion matrix [ham, spam]:")
        print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]), "\n")

        # Selection criterion: F1 score of the spam class (accuracy can mislead on unbalanced data)
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, model_file(lang))
    print(f"Best model ({lang}): {best_name} (spam F1 = {best_f1:.3f}) -> {model_file(lang)}")

    # How accurate is the language detector on this dataset?
    detected = df["text"].map(detect_language)
    lang_acc = float((detected == lang).mean())
    print(f"Language detection accuracy ({lang} dataset): {lang_acc:.1%}")

    return {
        "n_messages": len(df),
        "best_model": best_name,
        "models": results,
        "language_detection_accuracy": lang_acc,
    }


def main(langs: list[str]) -> None:
    metrics = {}
    for lang in langs:
        metrics[lang] = train_language(lang)
    # Save the metrics so the results can be checked later.
    MODEL_DIR.mkdir(exist_ok=True)
    out = MODEL_DIR / "metrics.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(metrics)
    out.write_text(json.dumps(old, indent=2))
    print(f"\nMetrics saved: {out}")


if __name__ == "__main__":
    chosen = sys.argv[1:] or LANGS
    for lang in chosen:
        if lang not in LANGS:
            raise SystemExit(f"Invalid language: {lang}. Options: {LANGS}")
    main(chosen)
