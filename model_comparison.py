"""Compares classifiers on one table and says which one is best.

python model_comparison.py                              example: penguins.csv, predict "sex"
python model_comparison.py RawData.csv --target churn   your own file
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

MODELS = {
    "Most common class": (DummyClassifier(), {}),  # the score that any useful model must beat
    "Logistic regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1, 10]}),
    "Random forest": (RandomForestClassifier(random_state=42),
                      {"model__n_estimators": [50, 200], "model__min_samples_leaf": [1, 3]}),
    "SVM": (SVC(random_state=42), {"model__C": [0.1, 1, 10], "model__kernel": ["linear", "rbf"]}),
}


def build_pipeline(model) -> Pipeline:
    """Preparation is part of the model, so each cross-validation fold learns it from its own training rows."""
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    texts = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    prepare = ColumnTransformer([("numbers", numbers, make_column_selector(dtype_include="number")),
                                 ("texts", texts, make_column_selector(dtype_exclude="number"))])
    return Pipeline([("prepare", prepare), ("model", model)])


def auc(model, X, y) -> float:
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)
        return roc_auc_score(y, scores[:, 1]) if scores.shape[1] == 2 else roc_auc_score(y, scores, multi_class="ovr")
    scores = model.decision_function(X)
    if scores.ndim == 1:
        return roc_auc_score(y, scores)
    return sum(roc_auc_score(y == k, scores[:, k]) for k in range(scores.shape[1])) / scores.shape[1]


def compare(table: pd.DataFrame, target: str, seed: int = 42):
    """Returns (results table, confusion matrices, class names), best cross-validation score first."""
    if target not in table:
        raise ValueError(f"No column '{target}'. Columns: {', '.join(table.columns)}")
    table = table.dropna(subset=[target]).drop_duplicates()
    if table[target].nunique() < 2 or table[target].value_counts().min() < 10:
        raise ValueError("The target needs at least 2 classes with 10 rows each.")
    labels = LabelEncoder()
    X, y = table.drop(columns=target), labels.fit_transform(table[target])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows, matrices = [], {}
    for name, (model, grid) in MODELS.items():
        search = GridSearchCV(build_pipeline(model), grid, cv=folds, scoring="f1_macro").fit(X_train, y_train)
        predicted = search.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, predicted, average="macro", zero_division=0)
        rows.append({"model": name, "cv_f1": search.best_score_, "accuracy": accuracy_score(y_test, predicted),
                     "precision": precision, "recall": recall, "f1": f1, "auc": auc(search.best_estimator_, X_test, y_test),
                     "best settings": {k.removeprefix("model__"): v for k, v in search.best_params_.items()}})
        matrices[name] = confusion_matrix(y_test, predicted)
    # Chosen by cross-validation: picking by test score would make that score too optimistic.
    results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False, ignore_index=True)
    return results, matrices, list(labels.classes_)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", default=Path(__file__).with_name("penguins.csv"))
    parser.add_argument("--target", default="sex", help="the column to predict")
    args = parser.parse_args()
    try:
        results, matrices, classes = compare(pd.read_csv(args.file), args.target)
    except ValueError as error:
        raise SystemExit(str(error))
    print(results.round(3).to_string(index=False))
    best = results.model[0]
    print(f"\nBest in cross-validation: {best}. Its test results (rows = truth, columns = answer):")
    print(pd.DataFrame(matrices[best], index=classes, columns=classes).to_string())


if __name__ == "__main__":
    main()
