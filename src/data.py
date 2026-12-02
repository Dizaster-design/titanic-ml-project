"""Загрузка наборов данных."""

from pathlib import Path

import pandas as pd


def load_data(
    train_path: str,
    test_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузка тренировочной и тестовой выборок."""
    train = pd.read_csv(Path(train_path))
    test = pd.read_csv(Path(test_path))

    return train, test