"""Валидация моделей и финальное обучение."""

import numpy as np
import pandas as pd

from sklearn.model_selection import cross_validate
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .preprocessing import add_features
from .models import get_models
from .validation import get_cv


def voting_roc_auc(estimator, X, y):
    """Расчёт ROC-AUC по классам для жёсткого голосования."""
    return roc_auc_score(y, estimator.predict(X))


def evaluate_models(
    train,
    target,
    config,
    n_splits=5,
    seed=42,
    preprocessing_config=None,
):
    """Оценка включённых моделей и ансамблей."""
    X = add_features(train)
    y = np.asarray(target)

    cv = get_cv(n_splits, seed)

    models = get_models(
        config,
        seed,
        preprocessing_config=preprocessing_config,
    )

    if not models:
        raise ValueError("Нет включённых моделей машинного обучения")

    results = []

    for name, model in models.items():
        # Hard Voting не поддерживает predict_proba
        scoring = {
            "accuracy": "accuracy",
            "f1": "f1",
            "roc_auc": voting_roc_auc if name == "Voting" else "roc_auc",
        }

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        results.append({
            "model": name,
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "f1_mean": scores["test_f1"].mean(),
            "roc_auc_mean": scores["test_roc_auc"].mean(),
            "fit_time_mean": scores["fit_time"].mean(),
        })

        print(f"{name}: Accuracy = {scores['test_accuracy'].mean():.4f}")

    accuracies = []
    f1_scores = []
    roc_auc_scores = []

    # Базовое правило оценивается на тех же разбиениях, что и модели
    for _, val_idx in cv.split(X, y):
        predictions = (train.iloc[val_idx]["Sex"] == "female").astype(int)
        y_val = y[val_idx]

        accuracies.append(accuracy_score(y_val, predictions))
        f1_scores.append(f1_score(y_val, predictions))
        roc_auc_scores.append(roc_auc_score(y_val, predictions))

    results.append({
        "model": "Sex Rule Baseline",
        "accuracy_mean": np.mean(accuracies),
        "accuracy_std": np.std(accuracies),
        "f1_mean": np.mean(f1_scores),
        "roc_auc_mean": np.mean(roc_auc_scores),
        "fit_time_mean": 0.0,
    })

    return pd.DataFrame(results).sort_values(
        "accuracy_mean",
        ascending=False,
    )


def fit_best_and_predict(
    train,
    test,
    target,
    model_name,
    config,
    seed=42,
    preprocessing_config=None,
):
    """Обучение выбранной модели и предсказание на тестовой выборке."""
    models = get_models(
        config,
        seed,
        preprocessing_config=preprocessing_config,
    )

    model = models[model_name]

    X_train = add_features(train)
    X_test = add_features(test)

    model.fit(X_train, target)

    return model.predict(X_test)