"""Создание признаков и предобработка данных."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


NUMERIC = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "HasCabin",
    "FarePerPerson",
    "AgeClass",
    "LogFare",
]

CATEGORICAL = [
    "Sex",
    "Embarked",
    "Title",
    "Deck",
    "FamilyType",
]


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Создание дополнительных признаков пассажиров."""
    data = frame.copy()

    data["Title"] = (
        data["Name"]
        .str.extract(r",\s*([^.]*)\.", expand=False)
        .fillna("Unknown")
    )

    data["Title"] = data["Title"].replace({
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
    })

    # Объединяем редкие титулы, чтобы уменьшить число категорий
    data["Title"] = data["Title"].where(
        data["Title"].isin(["Mr", "Mrs", "Miss", "Master"]),
        "Rare",
    )

    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

    data["FamilyType"] = np.select(
        [
            data["FamilySize"] == 1,
            data["FamilySize"].between(2, 4),
        ],
        ["Single", "Small"],
        default="Large",
    )

    data["HasCabin"] = data["Cabin"].notna().astype(int)
    data["Deck"] = data["Cabin"].fillna("Unknown").str[0]

    # Приблизительная стоимость билета на одного члена семьи
    data["FarePerPerson"] = data["Fare"] / data["FamilySize"]
    data["AgeClass"] = data["Age"] * data["Pclass"]

    # Уменьшаем асимметрию распределения стоимости билетов
    data["LogFare"] = np.log1p(data["Fare"])

    return data[NUMERIC + CATEGORICAL]


def make_preprocessor(
    scale_numeric=False,
    numeric_strategy="median",
    encoding="onehot",
    remove_constant=True,
):
    """Создание пайплайна предобработки с заданными параметрами."""
    numeric_steps = [
        ("imputer", SimpleImputer(strategy=numeric_strategy)),
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric = Pipeline(numeric_steps)

    if encoding == "ordinal":
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
    elif encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore")
    else:
        raise ValueError(f"Неизвестный способ кодирования: {encoding}")

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", encoder),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])

    steps = [("prep", preprocessor)]

    if remove_constant:
        steps.append(("variance", VarianceThreshold()))

    return Pipeline(steps)