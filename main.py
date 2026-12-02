"""Запуск обучения моделей Titanic."""

from pathlib import Path

import pandas as pd
import yaml

from src.data import load_data
from src.dl import evaluate_dl, fit_dl_and_predict
from src.train import evaluate_models, fit_best_and_predict


def main():
    """Оценка моделей и подготовка предсказаний для Kaggle."""
    with open("config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data_config = config["data"]
    preprocessing_config = config.get("preprocessing", {})
    output_config = config["output"]

    train, test = load_data(
        data_config["train_path"],
        data_config["test_path"],
    )

    target = data_config["target"]
    id_column = data_config["id_column"]
    y = train[target]

    seed = config["validation"]["random_state"]
    n_splits = config["validation"]["n_splits"]

    out_dir = Path(output_config["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    if config["run"]["ml"]:
        ml_results = evaluate_models(
            train,
            y,
            config=config["models"],
            n_splits=n_splits,
            seed=seed,
            preprocessing_config=preprocessing_config,
        )
        results.append(ml_results)

    if config["run"]["dl"]:
        dl_results = evaluate_dl(
            train,
            y,
            config=config["dl"],
            n_splits=n_splits,
            seed=seed,
            preprocessing_config=preprocessing_config,
        )
        results.append(dl_results)

    if not results:
        raise ValueError("Включите ML или DL в config.yaml")

    results = pd.concat(results, ignore_index=True)
    results = results.sort_values("accuracy_mean", ascending=False)
    results.to_csv(out_dir / output_config["results"], index=False)

    print("\nРезультаты валидации:")
    print(results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    ))

    # Базовое правило используется только для сравнения качества
    candidates = results[results["model"] != "Sex Rule Baseline"]

    if candidates.empty:
        raise ValueError("Нет доступных обучаемых моделей")

    best_name = candidates.iloc[0]["model"]

    if best_name == "PyTorch MLP":
        predictions = fit_dl_and_predict(
            train,
            test,
            y,
            config=config["dl"],
            seed=seed,
            preprocessing_config=preprocessing_config,
        )
    else:
        predictions = fit_best_and_predict(
            train,
            test,
            y,
            model_name=best_name,
            config=config["models"],
            seed=seed,
            preprocessing_config=preprocessing_config,
        )

    submission = pd.DataFrame({
        id_column: test[id_column],
        target: predictions.astype(int),
    })

    submission_path = out_dir / output_config["submission"]
    submission.to_csv(submission_path, index=False)

    print(f"\nЛучшая обучаемая модель: {best_name}")
    print(f"Файл сохранён: {submission_path}")


if __name__ == "__main__":
    main()