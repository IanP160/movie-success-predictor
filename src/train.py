from __future__ import annotations

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .pipeline import load_tmdb, load_stepwise


def revenue_tier(x: float) -> str:
    if x < 50_000_000:
        return "Flop"
    if x < 100_000_000:
        return "Below Average"
    if x < 200_000_000:
        return "Average"
    if x < 500_000_000:
        return "Hit"
    return "Blockbuster"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies", required=True, help="Path to tmdb_5000_movies.csv")
    parser.add_argument("--credits", required=True, help="Path to tmdb_5000_credits.csv")
    parser.add_argument("--out", default="models", help="Output folder for saved artifacts")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = load_tmdb(args.movies, args.credits)
    df = load_stepwise(df)

    features = [
        "budget_adj",
        "runtime",
        "popularity",
        "vote_average",
        "vote_count",
        "cast_score",
        "director_score",
        "writer_score",
        "production_proxy",
        "season",
    ]

    df_model = pd.get_dummies(df[features + ["revenue"]], columns=["season"], drop_first=True)
    df_model["tier"] = df_model["revenue"].apply(revenue_tier)

    X = df_model.drop(columns=["revenue", "tier"]).fillna(0)
    le = LabelEncoder()
    y = le.fit_transform(df_model["tier"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        max_depth=None,
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save artifacts
    joblib.dump(rf, os.path.join(args.out, "rf_model.joblib"))
    joblib.dump(le, os.path.join(args.out, "label_encoder.joblib"))
    print(f"\nSaved model artifacts to: {args.out}/")

    # (Optional) Save confusion matrix to file
    cm = confusion_matrix(y_test, y_pred)
    cm_path = os.path.join(args.out, "confusion_matrix.csv")
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(cm_path)
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
