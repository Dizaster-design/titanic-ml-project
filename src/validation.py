"""Стратегии валидации моделей."""

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def get_cv(n_splits=5, seed=42, test_size=0.2):
    """Создание стратифицированного разбиения выборки."""

    # При одном разбиении используется Holdout вместо K-Fold
    if n_splits == 1:
        return StratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed,
        )

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )