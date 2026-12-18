# Shanghai Telecom · анализ мобильной сети

Закрытая сборка команды для хакатона МТС и Яндекс Практикума. На данных за июнь–ноябрь 2014 года мы прогнозируем поведение абонентов и нагрузку, сравниваем группы пользователей и показываем инженеру нетипичные переходы и перерывы в активности. [Инструкция Олеси](dashboard/README_dashboard.md) описывает все пять страниц.

## Данные и вклад команды

Источник — [архив Shanghai Telecom из командного плана](https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view?usp=sharing), 12 файлов Excel. SHA-256 архива `2befb86ce82bb5fc4ec17c95c5db3ff5e3cc563b11f06f81ac7c6adbd7d90edb`. В репозитории есть исходные сессии, модели и примеры с идентификаторами. Храните клоны и результаты внутри команды. Условия публичного распространения не подтверждены. До проверки разрешений не публикуйте репозиторий, его историю и выгрузки.

| Участник и инструкция | Что сделано и что получает следующий участник |
|---|---|
| №1 [Лилия Филатова](user_behavior/README.md) | Удалила 2 044 дубликата, проверила длительности и координаты, сохранила для временного анализа 715 984 сессии без координат. Подготовила 6 950 877 сессий, 9 739 пользователей и справочник 3 042 точек. Обучила CatBoost для длительности и ранжирования следующих станций. |
| №2 [Галина Духанина](models/tower_load/README.md) | Объединила пересечения сессий одного абонента на одной станции, построила [историю по получасам](tower_load/README.md) для №5. Передала LightGBM и 23 признака для прогноза нагрузки. |
| №3 [Софья Перфилова](README-clustering.md) | Отобрала однозначные переходы с известными станциями, рассчитала девять признаков. Сохранила 627 пользователей без пригодных переходов в категории «Недостаточно данных». Передала профили, рисунок и локальные назначения. |
| №4 [Олеся Масенкова](dashboard/README_anomalies.md) | Для независимого анализа июня удалила дубликаты, проверила время и координаты последовательных сессий. Сопоставила правило и Isolation Forest. Собрала [пять страниц Streamlit](dashboard/README_dashboard.md). |
| №5 [Фёдор Булыгин](README-outage.md) | Проверил сетевые пропуски и активность соседей, по исходным сессиям уточнил число абонентов и время подключения. Подготовил первые предупреждения, приоритет v1 и историю пересчётов v2 каждые 30 минут. |

## Что сравнивать

Для прогнозов июнь–август отведены под обучение, сентябрь под настройку, октябрь–ноябрь под тест. Для обучения ответ должен быть известен до границы периода. Методы в каждой задаче сравниваются на одних наблюдениях. У кластеризации и анализа переходов свои периоды.

| Задача | Ориентир | Результат готовых моделей |
|---|---|---|
| [Длительность](user_behavior/reports/duration_final_metrics.csv) | Медиана пользователя по времени, MAE 34,33 мин | 533 дерева, MAE 27,8406 мин на 2 147 268 сессиях |
| [Следующая станция](user_behavior/reports/station_final_metrics.csv) | Текущая станция, Top-1 64,46% | 48 деревьев, Top-1 64,93%, Top-3 82,00% на 1 782 411 переходах. При смене станции Top-1 всего 8,29% |
| [Нагрузка](models/tower_load/metrics.json) | Последний получас, MAE 0,100598 | LightGBM, MAE 0,089773 на 8 906 976 получасах. Единица измерения — среднее число одновременно активных пользователей |
| [Кластеры](reports/user_clustering/clustering_final_metrics.json) | Лучшие Silhouette у Ward 0,3089 и GMM 0,3056 | K-Means 0,3197, две группы по 5 240 и 3 872 человека. Профили используют все шесть месяцев, для прогнозов внутри периода непригодны |
| [Нетипичные переходы по расстоянию и паузе](dashboard/reports/anomalies/thresholds.md) | От 10 км за положительную паузу до 30 с | На 75 950 переходах 10–15 июня оба метода отметили 235, только правило 912, только модель 1 102. Июньские срезы неполные. Без разметки оценить точность нельзя. Отдельных проверок редких маршрутов, частых переключений и длительности сессий нет. Переход на 50 км за 60 секунд пропускают оба метода |
| [Возможный простой](dashboard/README_outages.md) | Общая медиана, MAE 80,92 мин | v1 даёт MAE 78,45 мин на 400 сигналах. 81 высокий приоритет, найдены 24 из 40 долгих ожиданий. На 268 событиях с обновлениями v2 снижает RMSE с 114,19 до 94,82 мин относительно обратного отсчёта |

**Повторное обучение.** В ноутбуках 06–08 №1 после упорядочивания строк перед выборкой получилось 439 и 167 деревьев, MAE 27,9547 мин, Top-1 64,72%, Top-3 82,09%. Эти метрики приведены в [сохранённых выводах ноутбука 08](user_behavior/notebooks/08_model_evaluation.ipynb). [Локальный JSON](user_behavior/reports/user_behavior_final_summary.json) в чистом клоне содержит показатели готовых моделей, после выполнения 08 — результаты последнего запуска. Для №2 контрольный повтор дал те же веса и метрики до шести знаков. Версия Python, длительность обучения и последние разряды метрик в JSON могут различаться.

Координаты обозначают точки подключения. Наблюдаемая активность не измеряет загрузку оборудования. Перерыв не подтверждает поломку. Модель оценивает ожидание до следующей сессии. Сентябрьские предупреждения пригодны только для ретроспективы.

## Подготовка двух копий

Ветка `integration/mts-private` локальная. Понадобятся Bash, Git с Git LFS, Python 3.12 с venv, zip и для LightGBM библиотека OpenMP (на macOS — libomp). Команды выполняйте в одном сеансе Bash. Начните из корня предоставленного локального репозитория, где есть эта ветка. Выберите новый каталог для проверки. Переменная WORK ниже создаёт его автоматически.

```bash
set -e
unset PYTHONPATH
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
SOURCE="$PWD"
WORK="$(mktemp -d)"
echo "$WORK"
git lfs version
for copy in demo full; do
  git clone --single-branch --branch integration/mts-private "$SOURCE" "$WORK/$copy"
  (cd "$WORK/$copy" && git lfs install --local && git lfs pull && git lfs fsck && git rev-parse HEAD)
done
cd "$WORK/demo"
python3.12 -m venv "$WORK/v234"
P234="$WORK/v234/bin/python"
"$P234" -m pip install -r requirements-tower-load.txt -r requirements-clustering.txt \
  -r dashboard/requirements-dashboard.txt nbconvert==7.17.2
"$P234" -m pip check
```

Сверьте оба SHA. Для короткого показа достаточно первой копии и среды №2–4 (scikit-learn 1.10.0, LightGBM 4.7.0, Streamlit 1.68.0, Polars 2.2.0). Каждый следующий блок начинает работу из указанного каталога. Не добавляйте каталоги проекта в PYTHONPATH. В корне, в `user_behavior/` и в `dashboard/` есть разные пакеты `src`.

## Короткий показ без обучения

```bash
cd "$WORK/demo"
"$P234" -c 'from src import tower_load, clustering; print(tower_load.__file__, clustering.__file__)'
"$P234" scripts/prepare_integration.py demo
"$P234" -m unittest discover -s tests -p test_integration_data.py -v
"$P234" -m unittest discover -s tests -p test_tower_load.py -v
(cd dashboard && "$P234" -c 'from src import tower_load; print(tower_load.__file__)' &&
  "$P234" -m unittest discover -s tests -p test_dashboard.py -v)
(source "$WORK/v234/bin/activate" && python -m streamlit run dashboard/anomaly_dashboard.py)
```

Откройте локальный адрес Streamlit. Проверьте аномалии, по 100 примеров двух задач поведения и сводку кластеров. Поиск по пользователю появится после локальной передачи назначений. На странице нагрузки загрузите [пример](dashboard/examples/tower_load_demo.parquet). Для станции 1500 за 1 октября ожидаются 48 отдельных прогнозов на полчаса вперёд, в 10:00 около 1,0273 при факте 1. На странице предупреждений просмотрите [станцию 753](dashboard/README_outages.md) 24 октября от 01:00 до закрытия в 06:30. Вернитесь на 06:00, закрытие должно исчезнуть. Остановите сервер через Ctrl+C. [Скриншоты](dashboard/docs/screenshots/) относятся к предыдущей версии.

## Полный расчёт из ZIP

Используйте вторую копию. Расчёт заменит в ней веса, отчёты и часть входов приложения. Для каждого ноутбука запускается отдельное ядро из нужной среды, вывод сохраняется в `executed/`. На 16 ГиБ выполняйте блоки последовательно. Если у №2 перед обучением свободно менее 3 ГиБ, освободите память и повторите modeling.

### Среды и исходные данные

Скачайте архив по ссылке в начале документа. В команде ниже укажите путь к скачанному файлу. У №1 scikit-learn 1.9.1, у №5 scikit-learn 1.10.0. Обе среды используют CatBoost 1.2.10. Для №5 в [зависимостях](requirements-outage.txt) закреплены JupyterLab 4.7.0, ipykernel 7.4.0, nbconvert 7.18.0 и matplotlib 3.11.2.

```bash
cd "$WORK/full"
ZIP="$HOME/Downloads/Shanghai-Telcome-Six-Months-DataSet.zip"
mkdir -p user_behavior/data/raw
cp "$ZIP" user_behavior/data/raw/Shanghai-Telcome-Six-Months-DataSet.zip
"$P234" scripts/prepare_integration.py raw
python3.12 -m venv "$WORK/v1"
python3.12 -m venv "$WORK/v5"
P1="$WORK/v1/bin/python"
P5="$WORK/v5/bin/python"
"$P1" -m pip install -r user_behavior/requirements.txt
"$P5" -m pip install -r requirements-outage.txt
for py in "$P1" "$P234" "$P5"; do
  "$py" -m pip check
  "$py" -m ipykernel install --sys-prefix --name mts
done
(cd user_behavior && "$P1" -c 'from src import next_station; print(next_station.__file__)')
"$P234" -c 'from src import tower_load, clustering; print(tower_load.__file__, clustering.__file__)'
"$P5" -c 'from src import outage_bundle; print(outage_bundle.__file__)'
(cd dashboard && "$P234" -c 'from src import tower_load; print(tower_load.__file__)')
run_books() {
  local py="$1" book
  shift
  mkdir -p executed
  for book in "$@"; do
    "$py" -m nbconvert --execute --to notebook --ExecutePreprocessor.kernel_name=mts \
      --ExecutePreprocessor.timeout=-1 --output-dir="$PWD/executed" "$book"
  done
}
```

Этап raw проверяет SHA-256 архива и восстанавливает недостающие Excel для №5. Уже имеющиеся 12 файлов должны совпасть. В путях импорта проверьте соответствующие рабочие каталоги и отсутствие первой копии.

### №1. Общие данные и поведение

```bash
cd "$WORK/full"
(
  cd user_behavior
  run_books "$P1" notebooks/0[1-4]_*.ipynb
  check_behavior() {
    for suite in session_prediction next_station user_behavior_predictor; do
      "$P1" "tests/test_$suite.py"
    done
  }
  run_books "$P1" notebooks/08_*.ipynb
  check_behavior
  cp executed/08_model_evaluation.ipynb executed/saved_08_model_evaluation.ipynb
  cp reports/user_behavior_final_summary.json executed/saved_summary.json
  run_books "$P1" notebooks/0[5-8]_*.ipynb
  check_behavior
)
"$P234" scripts/prepare_integration.py shared
```

Сначала 08 проверяет готовые веса. После 05–07 повторный 08 пересчитывает метрики из полных прогнозов и выгружает два примера и JSON. Убедитесь, что оба запуска прошли 73 проверки. Этап shared передаёт №2 и №3 общие сессии и справочник, сверяя ID и координаты с Git.

### №2 и №3. Нагрузка и группы

```bash
cd "$WORK/full"
"$P234" -m unittest discover -s tests -p test_tower_load.py -v
run_books "$P234" notebooks/tower_load_{eda,features,modeling}.ipynb
"$P234" -m unittest discover -s tests -p test_tower_load.py -v
"$P234" scripts/prepare_integration.py history
"$P234" src/inspect_clustering_data.py
"$P234" src/build_user_features.py
"$P234" tests/test_clustering.py
"$P234" src/train_clustering.py
"$P234" src/compare_clustering.py
"$P234" src/clustering.py
"$P234" tests/test_clustering.py
```

В `tower_load/` должны попасть справочник №1, фактические train, val и test по 30 минутам (26 720 928 строк) и 23 интервала из `network_event_gaps.parquet`. Этап history сверяет значения по ключам с поставкой. Сжатие и порядок строк Parquet могут различаться. Проверьте 15 тестов нагрузки, 15 тестов кластеризации и 9 739 назначений, включая группу −1.

### №5. Предупреждения

```bash
cd "$WORK/full"
run_books "$P5" notebooks/outage_{eda,detection,features,model,alerts}.ipynb
"$P5" -m src.train_outage
"$P5" -m src.outage_bundle
"$P5" -m unittest discover -s tests -p 'test_outage*.py' -v
```

В первых двух книгах оставьте `USE_SESSIONS = True`. Ожидаются 63 теста без пропусков, 631 сигнал и 3 106 записей за сентябрь–ноябрь. Для независимого показа доступны 400 сигналов октября–ноября.

### №4. Передача, анализ июня и проверка приложения

```bash
cd "$WORK/full"
"$P234" scripts/prepare_integration.py dashboard --retrained --behavior-python "$P1" --outage-python "$P5"
"$P234" -m unittest discover -s tests -p test_integration_data.py -v
(
  cd dashboard
  A1="$(cd ../user_behavior && pwd)"
  JUNE_ZIP="$WORK/june.zip"
  (cd "$A1" && zip "$JUNE_ZIP" 'data/interim/data_6.1~6.15.parquet' 'data/interim/data_6.16~6.30.parquet')
  "$P234" src/transitions.py "$A1/data/interim/data_6.1~6.15.parquet" reports/anomalies/june_transitions.parquet
  "$P234" src/fit_anomalies.py
  "$P234" src/check_june.py "$JUNE_ZIP"
  "$P234" src/check_thresholds.py
  "$P234" -m unittest discover -s tests -p test_dashboard.py -v
)
(source "$WORK/v234/bin/activate" && python -m streamlit run dashboard/anomaly_dashboard.py)
```

[Скрипт передачи](scripts/prepare_integration.py) в отдельном процессе №1 сверяет метрики с полными прогнозами и CSV. В проверку также входят обе выборки по 100 строк, шесть пар файлов №2, показатели, профили, назначения и целостность PNG №3. В среде №5 запускает `python -m src.outage_bundle --dashboard-dir dashboard/reports/outages`, чтобы проверить пересчёт и оба манифеста. Повторите передачу с теми же входами. Ожидается 0 перезаписанных файлов. На страницах проверьте новые метрики №1, доступность поиска по пользователю, прежние 48 прогнозов и сценарий №753. В тестах приложения ожидается 9 успешных проверок.

Без `--retrained` различия между готовыми комплектами останавливают передачу. С этим флагом можно заменить исходные отчёты после пересчёта. У №2 веса, код, зависимости и конфигурация признаков должны остаться прежними. Изменённую копию получателя скрипт не затирает. При ошибке сохраните проблемный файл отдельно и выясните причину расхождения. Для нового цикла обучения начните с чистой копии. Не добавляйте в Git результаты локального расчёта и пользовательские назначения.
