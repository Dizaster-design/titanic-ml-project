"""Создание моделей машинного обучения и ансамблей."""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from .preprocessing import make_preprocessor


def get_models(config, seed=42, preprocessing_config=None):
    """Создание моделей и ансамблей согласно конфигурации."""
    preprocessing_config = preprocessing_config or {}

    # Название, класс модели и необходимость масштабирования
    model_classes = {
        "logistic_regression": (
            "Logistic Regression", LogisticRegression, True
        ),
        "logistic_regression_l1": (
            "Logistic Regression L1", LogisticRegression, True
        ),
        "logistic_regression_elasticnet": (
            "Logistic Regression ElasticNet", LogisticRegression, True
        ),
        "knn": ("KNN", KNeighborsClassifier, True),
        "decision_tree": ("Decision Tree", DecisionTreeClassifier, False),
        "random_forest": ("Random Forest", RandomForestClassifier, False),
        "xgboost": ("XGBoost", XGBClassifier, False),
        "lightgbm": ("LightGBM", LGBMClassifier, False),
        "catboost": ("CatBoost", CatBoostClassifier, False),
        "mlp": ("MLP (sklearn)", MLPClassifier, True),
    }

    models = {}

    for key, (name, model_class, scale) in model_classes.items():
        settings = config.get(key, {})

        if not settings.get("enabled", False):
            continue

        params = settings.get("params", {}).copy()

        if key != "knn":
            params.setdefault("random_state", seed)

        model = model_class(**params)

        # Предобработка обучается отдельно внутри каждого фолда
        models[name] = Pipeline([
            ("prep", make_preprocessor(
                scale_numeric=scale,
                **preprocessing_config,
            )),
            ("model", model),
        ])

    ensemble_models = [
        ("dt", "Decision Tree"),
        ("rf", "Random Forest"),
        ("cat", "CatBoost"),
        ("xgb", "XGBoost"),
    ]

    estimators = [
        (key, models[name])
        for key, name in ensemble_models
        if name in models
    ]

    ensemble_keys = ["averaging", "voting", "stacking"]

    ensembles_enabled = any(
        config.get(key, {}).get("enabled", False)
        for key in ensemble_keys
    )

    if ensembles_enabled and len(estimators) < 2:
        raise ValueError(
            "Для ансамблей необходимо включить минимум две базовые модели"
        )

    if config.get("averaging", {}).get("enabled", False):
        models["Averaging"] = VotingClassifier(
            estimators=estimators,
            voting="soft",
        )

    if config.get("voting", {}).get("enabled", False):
        models["Voting"] = VotingClassifier(
            estimators=estimators,
            voting="hard",
        )

    if config.get("stacking", {}).get("enabled", False):
        stacking_config = config["stacking"].get("params", {})

        # Метамодель обучается на предсказаниях вне обучающих фолдов
        models["Stacking"] = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                max_iter=1500,
                random_state=seed,
            ),
            cv=StratifiedKFold(
                n_splits=stacking_config.get("cv", 5),
                shuffle=True,
                random_state=seed,
            ),
            stack_method="predict_proba",
        )

    return models