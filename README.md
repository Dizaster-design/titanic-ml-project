# Titanic

Предсказание выживаемости пассажиров Титаника с использованием методов машинного и глубокого обучения.

**Лучший результат на Kaggle: 0.76555** — Logistic Regression, выбранная по результатам Holdout-валидации.

## Результаты

Оценка моделей проводилась с помощью Stratified 5-Fold Cross-Validation.

<details>
<summary>Таблица результатов моделей</summary>

| Модель | Accuracy | Accuracy Std | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Averaging | **0.8462** | 0.0174 | **0.7916** | **0.8853** |
| Decision Tree | 0.8406 | 0.0178 | 0.7828 | 0.8653 |
| Stacking | 0.8406 | 0.0211 | 0.7829 | 0.8838 |
| Random Forest | 0.8384 | 0.0122 | 0.7796 | 0.8749 |
| Voting | 0.8372 | 0.0176 | 0.7740 | 0.8166 |
| CatBoost | 0.8372 | 0.0161 | 0.7773 | 0.8840 |
| XGBoost | 0.8339 | 0.0182 | 0.7735 | 0.8843 |
| PyTorch MLP | 0.8316 | 0.0261 | 0.7714 | 0.8797 |
| Logistic Regression L1 | 0.8271 | 0.0137 | 0.7723 | 0.8758 |
| Logistic Regression ElasticNet | 0.8271 | 0.0137 | 0.7723 | 0.8757 |
| Logistic Regression | 0.8260 | 0.0125 | 0.7705 | 0.8756 |
| LightGBM | 0.8227 | 0.0146 | 0.7632 | 0.8758 |
| KNN | 0.8114 | 0.0213 | 0.7417 | 0.8585 |
| MLP (sklearn) | 0.8092 | 0.0170 | 0.7269 | 0.8631 |
| Sex Rule Baseline | 0.7868 | 0.0188 | 0.7094 | 0.7667 |

Для Hard Voting и Sex Rule Baseline ROC-AUC рассчитывается по меткам классов.

</details>

### Результаты Kaggle

| Валидация | Лучшая модель | Local Accuracy | Public Score |
|---|---|---:|---:|
| Holdout | Logistic Regression | 0.8380 | **0.76555** |
| Stratified 5-Fold | Averaging | 0.8462 | 0.75119 |

Более высокая локальная метрика не гарантирует лучшего результата на тестовой выборке.

## Запуск и конфигурация

Скачайте данные из [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data) и поместите их в `data/train.csv` и `data/test.csv`.

Установите зависимости и запустите проект:

```bash
pip install -r requirements.txt
python main.py
```

Настройки моделей, гиперпараметров, предобработки и валидации находятся в [config.yaml](config.yaml).

<details>
<summary>Параметры конфигурации</summary>

- `validation.n_splits: 1` — Holdout (80/20).
- `validation.n_splits: 5` — Stratified 5-Fold.
- `validation.random_state` — случайное зерно.
- `run.ml` — запуск классических моделей и ансамблей.
- `run.dl` — запуск нейросети PyTorch.
- `models` — настройки и гиперпараметры моделей.
- `enabled` — включение и отключение отдельных моделей.
- `preprocessing.numeric_strategy` — способ заполнения пропусков.
- `preprocessing.encoding` — OneHot или Ordinal Encoding.
- `preprocessing.remove_constant` — удаление константных признаков.
- `dl` — параметры обучения нейросети.
- `output` — пути сохранения результатов.

</details>

## Признаки и предобработка

**Базовые признаки:** `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `Sex`, `Embarked`.

**Дополнительные признаки:** `Title`, `FamilySize`, `IsAlone`, `HasCabin`, `Deck`, `FarePerPerson`, `AgeClass`, `FamilyType`, `LogFare`.

Предобработка включает заполнение пропусков, масштабирование числовых признаков для соответствующих моделей, кодирование категорий и удаление константных признаков.

Обучаемые преобразования выполняются внутри каждого тренировочного фолда для предотвращения утечки данных.

Ансамбли Averaging, Voting и Stacking объединяют Decision Tree, Random Forest, CatBoost и XGBoost.

## Ноутбуки

- [01_eda.ipynb](01_eda.ipynb) — разведочный анализ данных.
- [02_dl.ipynb](02_dl.ipynb) — эксперименты с архитектурой и параметрами обучения нейросети PyTorch.

## Выходные файлы

Результаты сохраняются в директории `outputs/`:

- `results_holdout.csv` — метрики Holdout.
- `results_5fold.csv` — метрики Stratified 5-Fold.
- `submission_holdout.csv` — предсказания лучшей модели по Holdout.
- `submission_5fold.csv` — предсказания лучшей модели по Stratified 5-Fold.

Имена выходных файлов задаются в `config.yaml`.

Лучшая модель выбирается по Accuracy, переобучается на всей тренировочной выборке и формирует предсказания для Kaggle.