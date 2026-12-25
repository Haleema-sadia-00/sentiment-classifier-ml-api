"""Train the sentiment classifier and save model + evaluation report."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "reviews.csv")
    df = df.dropna().drop_duplicates()
    df["review"] = df["review"].str.lower().str.strip()
    return df


def main() -> None:
    df = load_data()
    X, y = df["review"], df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report = {
        "rows_total": int(len(df)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "confusion_matrix_labels": ["Negative", "Positive"],
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=["Negative", "Positive"]
        ).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True
        ),
        "note": "Sample/demo dataset created for learning; metrics are not client results.",
    }

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "sentiment_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ["rows_total", "rows_train", "rows_test", "accuracy", "confusion_matrix"]}, indent=2))


if __name__ == "__main__":
    main()
