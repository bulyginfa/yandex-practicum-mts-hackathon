# MTS Telecom Hackathon

## Прогнозирование пользовательского поведения в мобильной сети

Разработала модуль прогнозирования пользовательского поведения на основе исторических данных мобильной сети Shanghai Telecom

Решила две основные задачи:

- Прогнозирование длительности пользовательской сессии
- Прогнозирование следующей станции подключения

## 1. Исходные данные

Использовала Shanghai Telecom Dataset за период с июня по ноябрь 2014 года

После предобработки получила:

- 6 950 877 пользовательских сессий
- 9 739 уникальных пользователей
- 3 042 уникальные географические точки подключения
- 217 пространственных зон
- 5 965 674 перехода между известными станциями
- 3 812 256 пространственно-временных наблюдений

## 2. Методология

Выполнила следующие этапы исследования:

- Exploratory Data Analysis
- Очистка и предобработка исходных данных
- Пространственно-временная агрегация
- Формирование календарных признаков
- Расчет лаговых и скользящих статистик
- Формирование исторических пользовательских признаков
- Пространственный анализ перемещений
- Построение статистических baseline
- Обучение моделей машинного обучения
- Независимое тестирование
- Анализ ошибок
- Разработка самостоятельных Python-модулей

## 3. Разбиение данных

Использовала хронологическое разбиение без случайного перемешивания временных периодов

- Train - июнь, июль и август 2014 года
- Validation - сентябрь 2014 года
- Test - октябрь и ноябрь 2014 года

При формировании исторических признаков учитывала только доступную на момент прогнозирования информацию

## 4. Прогнозирование длительности сессии

Разработала регрессионную модель CatBoost v2

Характеристики модели:

- 50 входных признаков
- 6 категориальных признаков
- 533 дерева
- 1 500 000 обучающих наблюдений
- 2 147 268 тестовых наблюдений

Результаты независимого тестирования:

- MAE - 27,84 мин
- RMSE - 48,09 мин
- Bias - минус 13,96 мин
- Снижение MAE относительно лучшего baseline - 18,90%
- Снижение RMSE относительно лучшего baseline - 5,22%

В качестве основных источников информации использовала историю длительности сессий, интервалы между подключениями, календарные характеристики и пользовательские паттерны

## 5. Прогнозирование следующей станции

Разработала гибридную модель CatBoost Candidate Ranking

Модель состоит из двух основных этапов:

1. Генерация возможных станций-кандидатов
2. Ранжирование кандидатов с помощью CatBoost

Для генерации кандидатов использовала:

- Текущую станцию
- Персональную историю переходов пользователя
- Общую историю переходов между станциями
- Наиболее посещаемые станции пользователя
- Недавно посещенные станции

Характеристики модели:

- 50 базовых пользовательских признаков
- 21 дополнительный признак кандидатов
- 71 итоговый признак ранжирования
- 48 деревьев CatBoost
- 1 782 411 тестовых переходов

Результаты независимого тестирования:

- Accuracy - 64,93%
- Top-3 Accuracy - 82,00%
- Candidate Recall - 89,54%
- Accuracy при смене станции - 8,29%
- Top-3 Accuracy при смене станции - 49,36%
- Среднее количество кандидатов - 9,31

## 6. Структура проекта

```text
mts_telecom_hackathon/
├── app/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── models/
│   ├── baseline/
│   ├── duration/
│   └── next_station/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_user_behavior_preprocessing.ipynb
│   ├── 05_statistical_baseline.ipynb
│   ├── 06_session_duration_prediction.ipynb
│   ├── 07_next_station_prediction.ipynb
│   └── 08_model_evaluation.ipynb
├── reports/
│   ├── figures/
│   └── predictions/
├── src/
│   ├── __init__.py
│   ├── inspect_data.py
│   ├── session_prediction.py
│   ├── next_station.py
│   └── user_behavior_predictor.py
├── tests/
│   ├── test_session_prediction.py
│   ├── test_next_station.py
│   └── test_user_behavior_predictor.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 7. Установка зависимостей

Рекомендуемая версия Python - 3.12

Создание виртуального окружения для Windows:

```powershell
python -m venv .venv
```

Активация окружения:

```powershell
.\.venv\Scripts\Activate.ps1
```

Установка зависимостей:

```powershell
python -m pip install -r requirements.txt
```

## 8. Использование обученных моделей

Для получения прогнозов повторное обучение не требуется

### Прогнозирование длительности

```python
from src.session_prediction import SessionDurationPredictor

predictor = SessionDurationPredictor()

result = predictor.predict_one(features)

print(result)
```

### Прогнозирование следующей станции

```python
from src.next_station import NextStationPredictor

predictor = NextStationPredictor()

result = predictor.predict_one(features)

print(result)
```

### Совместное прогнозирование

```python
from src.user_behavior_predictor import UserBehaviorPredictor

predictor = UserBehaviorPredictor()

result = predictor.predict_one(features)

print(result)
```

### Пример на подготовленных данных

```python
import polars as pl

from src.user_behavior_predictor import UserBehaviorPredictor

predictor = UserBehaviorPredictor()

data = (
    pl.scan_parquet(
        "data/processed/next_station_dataset.parquet"
    )
    .filter(pl.col("split") == "test")
    .head(1000)
    .collect()
)

features = data.select(predictor.feature_columns)

predictions = predictor.predict(features)

print(predictions.head())
```

### Пример результата одиночного прогнозирования

```json
{
    "predicted_duration_sec": 40.99,
    "predicted_duration_min": 0.68,
    "current_station": 1239,
    "predicted_station": 1239,
    "top3_stations": [1239, 1121, 1243],
    "predicted_station_change": false
}
```

## 9. Требования к входным данным

Модули принимают 50 предварительно сформированных признаков

Поддерживаемые форматы:

- Python dict
- Pandas DataFrame
- Polars DataFrame

Перечень обязательных признаков хранится в файле:

`data/processed/user_behavior_features.json`

Передавать фактическую длительность сессии или следующую станцию не требуется

Для прогнозирования следующей станции необходимо наличие известной текущей станции

Генерация признаков из сырых потоковых данных должна выполняться отдельно

## 10. Тестирование

Проверка регрессионной модели:

```powershell
python tests/test_session_prediction.py
```

Проверка модели следующей станции:

```powershell
python tests/test_next_station.py
```

Интеграционное тестирование:

```powershell
python tests/test_user_behavior_predictor.py
```

Результаты тестирования модулей:

- Регрессия - 10 из 10 проверок
- Классификация - 18 из 18 проверок
- Совместное прогнозирование - 21 из 21 проверки
- Всего - 49 успешных проверок

Подтвердила воспроизводимость проверенных прогнозов относительно результатов исследовательских ноутбуков

## 11. Производительность

По результатам локального интеграционного тестирования получила:

- Время загрузки обеих моделей - 0,31 сек
- Размер проверочной выборки - 1000 наблюдений
- Время совместного прогнозирования - 0,151 сек
- Скорость - около 6632 наблюдений в секунду

Фактическая производительность зависит от оборудования, объема данных и количества станций-кандидатов

Время формирования исходных пользовательских признаков в данный замер не включено

## 12. Ограничения

- Идентификаторы станций восстановила на основании географических координат
- Исходные данные не содержат технических KPI сети
- Отсутствует разметка сетевых инцидентов
- Точное прогнозирование фактической смены станции остается сложной задачей
- Модель длительности имеет тенденцию занижать продолжительность длинных сессий
- Оценки ранжирования не являются калиброванными вероятностями перехода
- Модели протестировала на исторических данных
- Доступность признаков в реальном времени требует дополнительной проверки

## 13. Возможности интеграции

Разработанные модели могут использоваться для:

- Прогнозирования пользовательского поведения
- Оценки ожидаемой продолжительности подключений
- Формирования списка вероятных следующих станций
- Дополнительной оценки потенциальной нагрузки на станции
- Формирования признаков для мониторинга сети
- Анализа отклонений от привычных пользовательских паттернов

## 14. Автор модуля

Лилия Филатова

НИЯУ МИФИ

Направление - науки о данных и искусственный интеллект
## Repository distribution

The final trained models, statistical baselines, candidate tables,
station mapping and feature configuration are included in this repository.

The duration prediction model is stored using Git LFS.

After cloning the repository, run:

    git lfs install
    git lfs pull
    cd user_behavior

Python version: 3.12.10

Install dependencies:

    python -m pip install -r requirements.txt

Raw datasets, large processed datasets, intermediate model versions
and reference test predictions are distributed separately through
the shared project archive.

Full notebook reproduction and reference-based integration tests
require these additional artifacts.

The prediction modules accept prepared input features.
Raw event preprocessing for real-time inference is not included.
