"""Обучение и оценка нейросети PyTorch."""

import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.sparse import issparse
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .preprocessing import add_features, make_preprocessor
from .validation import get_cv


class MLP(nn.Module):
    """Полносвязная нейросеть для бинарной классификации."""

    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.network(x)


def to_tensor(X):
    """Преобразование данных в тензор PyTorch."""
    if issparse(X):
        X = X.toarray()

    return torch.tensor(X, dtype=torch.float32)


def train_model(X, y, config, seed=42):
    """Обучение полносвязной нейросети."""
    torch.manual_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    X = to_tensor(X)
    y = torch.tensor(
        np.asarray(y),
        dtype=torch.float32,
    ).reshape(-1, 1)

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
    )

    model = MLP(
        input_dim=X.shape[1],
        hidden_dim=config["hidden_dim"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
    )

    model.train()

    for _ in range(config["epochs"]):
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

    return model


def predict_proba(model, X):
    """Предсказание вероятностей выживания."""
    device = next(model.parameters()).device
    X = to_tensor(X).to(device)

    model.eval()

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.sigmoid(logits)

    return probabilities.cpu().numpy().ravel()


def fit_preprocessor_and_model(
    X_train,
    y_train,
    config,
    seed=42,
    preprocessing_config=None,
):
    """Обучение препроцессора и нейросети."""
    preprocessor = make_preprocessor(
        scale_numeric=True,
        **(preprocessing_config or {}),
    )

    X_train = preprocessor.fit_transform(X_train)
    model = train_model(X_train, y_train, config, seed)

    return preprocessor, model


def evaluate_dl(
    train,
    target,
    config,
    n_splits=5,
    seed=42,
    preprocessing_config=None,
):
    """Оценка нейросети с выбранной стратегией валидации."""
    X = add_features(train)
    y = np.asarray(target)

    cv = get_cv(n_splits, seed)

    accuracies = []
    f1_scores = []
    roc_auc_scores = []
    fit_times = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        start = time.perf_counter()

        # Препроцессор обучается только на тренировочной части фолда
        preprocessor, model = fit_preprocessor_and_model(
            X_train,
            y_train,
            config,
            seed,
            preprocessing_config,
        )

        fit_times.append(time.perf_counter() - start)

        X_val = preprocessor.transform(X_val)

        probabilities = predict_proba(model, X_val)
        predictions = (probabilities >= 0.5).astype(int)

        accuracy = accuracy_score(y_val, predictions)

        accuracies.append(accuracy)
        f1_scores.append(f1_score(y_val, predictions))
        roc_auc_scores.append(roc_auc_score(y_val, probabilities))

        print(f"DL, фолд {fold}: Accuracy = {accuracy:.4f}")

    return pd.DataFrame([{
        "model": "PyTorch MLP",
        "accuracy_mean": np.mean(accuracies),
        "accuracy_std": np.std(accuracies),
        "f1_mean": np.mean(f1_scores),
        "roc_auc_mean": np.mean(roc_auc_scores),
        "fit_time_mean": np.mean(fit_times),
    }])


def fit_dl_and_predict(
    train,
    test,
    target,
    config,
    seed=42,
    preprocessing_config=None,
):
    """Обучение нейросети на всей выборке и предсказание классов."""
    X_train = add_features(train)
    X_test = add_features(test)

    preprocessor, model = fit_preprocessor_and_model(
        X_train,
        target,
        config,
        seed,
        preprocessing_config,
    )

    X_test = preprocessor.transform(X_test)

    probabilities = predict_proba(model, X_test)

    return (probabilities >= 0.5).astype(int)