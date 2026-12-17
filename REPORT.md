# Лабораторна 4 — модель як керований компонент (MLflow)

Стенд: Docker 29.8 (Docker Desktop, Windows 11), MLflow **3.1.0** (сервер `ghcr.io/mlflow/mlflow:v3.1.0`
і `mlflow==3.1.0` у спільному `uv.lock`), Python 3.12, XGBoost 3.4.1, Optuna 5.1, Evidently 0.7.23.
Усі виводи нижче — реальні, прогін 26.11.2026 17:33–17:43 на чистому стенді
(`docker compose down -v && bash scripts/acceptance.sh`, повний лог — `acceptance.log`).

## 1. Що зроблено

| Вимога | Реалізація |
|---|---|
| R1.1 | сервіс `mlflow`: образ `ghcr.io/mlflow/mlflow:v3.1.0` + драйвер PostgreSQL (`mlflow/Dockerfile`), backend store — БД `mlflow` у наявному PostgreSQL, `--serve-artifacts --artifacts-destination /mlartifacts`, том `mlartifacts` змонтовано **лише** в `mlflow` |
| R1.2 | `initdb/01-create-mlflow-db.sql` у `/docker-entrypoint-initdb.d`; обмеження (тільки свіжий том) і ручна процедура — у README |
| R1.3 | `mlflow/start.sh` читає `/run/secrets/db_password`, URL-кодує його і складає URI під час старту; у compose і в оточенні пароля немає |
| R1.4, R1.6 | `training_service/` (датасет, `model.py`, `stats.py`, `train.py`); у `forecast-service` лишився тільки `main.py` + `schemas.py`, Dockerfile без даних і без тренування |
| R1.5 | `trainer` у профілі `train`: `docker compose up` його не запускає; запуск — `docker compose run --rm trainer` |
| R1.7 | `MLFLOW_TRACKING_URI=http://mlflow:5000` для trainer, forecast-api (і worker); `MLFLOW_EXPERIMENT_NAME=house-price` для trainer |
| R1.8 | `mlflow==3.1.0` в одному `uv.lock`, групи залежностей `orders`/`ml`/`train`/`monitoring`; Python 3.12 зафіксовано для всіх сервісів (MLflow 3.1 і Evidently не підтримують 3.14) |
| R1.9 | alias не резолвиться → `CRITICAL ... FATAL: cannot resolve models:/...` і вихід процесу |
| R1.10 | порт UI 5000 опубліковано; обґрунтування в README (інструмент оператора, а не клієнтський API) |
| R2.1 | run `ridge-baseline`: той самий датасет, split `test_size=0.2, random_state=42`, ті самі метрики hold-out |
| R2.2–R2.3 | `build_model()` точно за нормативним фрагментом; `log1p/expm1` у `TransformedTargetRegressor` всередині артефакту, у serving жодних перетворень |
| R2.4–R2.5 | Optuna, 20 trials, `TPESampler(seed=42)`, parent run `xgboost-optuna` + 20 nested runs, 5-fold CV на train (`cv_r2`, `cv_r2_std`), межі простору — як у R2.5 |
| R2.6–R2.7 | run `xgboost-final`: fit на train, метрики на hold-out, `mlflow.sklearn.log_model(name="model", signature=infer_signature(...))` |
| R2.8 | `mlflow.data.from_pandas(df, source=..., targets="SalePrice")` + `log_input(context="train")`, digest `5d35487b` |
| R2.9 | `data_stats.json` (`log_dict`), метрики `data_n_rows`, `target_skew_before`, `target_skew_after_log1p`, рисунок `target_distributions.png` (`log_figure`) |
| R2.10 | `reference_data.parquet` (ознаки train-частини) |
| R2.11 | реєстрація версії `house-price`, alias `@prod`; baseline теж реєструється з alias `@baseline` (друга версія для R3.5) |
| R2.12, R3.1 | forecast `lifespan` резолвить `@prod`, вантажить модель і `data_stats.json` run'а цієї версії; `GET /model/data-stats` |
| R3.2 | `/health` → `model_version` з реєстру; `MODEL_VERSION` прибрано з `.env`, додано `MODEL_NAME`, `MODEL_ALIAS` |
| R3.3 | `orders.model_version VARCHAR(32)` (ідемпотентна міграція при старті, `migrations/002_order_model_version.sql`); worker і batch записують версію з відповіді forecast; поле у `GET /orders`, `GET /orders/{id}` |
| R3.6 | регресія Практик 2–3 збережена (T9–T15) |
| R4 (бонус) | ARQ cron-завдання `drift_check` у worker (`DRIFT_EVERY_MINUTES`, за замовчуванням 60), Evidently `DataDriftPreset`, експеримент `monitoring`, поріг `DRIFT_SHARE_THRESHOLD=0.5` |

## 2. Baseline проти фінальної моделі (однакові умови)

Однаковий датасет (1460 рядків, digest `5d35487b`), однаковий split (`random_state=42`, 1168 / 292),
метрики на hold-out:

| Модель | R² | MAE, USD | RMSE, USD | MAPE |
|---|---|---|---|---|
| Ridge (baseline, Практики 1–3) | 0.7994 | 24 276 | 39 221 | 14.41 % |
| XGBoost + log1p, найкращі параметри Optuna | **0.8750** | **19 363** | **30 960** | **11.22 %** |
| Покращення | +0.076 | −20.2 % | −21.1 % | −3.2 п.п. |

Найкращий trial #18: `cv_r2 = 0.8191` (5-fold на train),
`n_estimators=920, max_depth=2, learning_rate=0.031, subsample=0.747, colsample_bytree=0.962, reg_lambda=6.24`.
Асиметрія цілі: 1.883 до перетворення → 0.121 після `log1p`, тому модель навчається в лог-шкалі.

## 3. Уривок логу тренера

```text
$ docker compose run --rm trainer
15:34:26 INFO trainer: data: 1460 rows, train=1168, test=292
15:34:26 INFO trainer: target skew: before=1.883, after log1p=0.121; dataset digest=5d35487b
15:34:36 INFO trainer: baseline Ridge hold-out: {'test_r2': 0.7994, 'test_mae': 24275.6037, 'test_rmse': 39221.0258, 'test_mape': 0.1441}
[I 15:34:40] Trial 0 finished with value: 0.7853376507759094 and parameters: {'n_estimators': 500, 'max_depth': 8, ...}
...
[I 15:35:16] Trial 19 finished with value: 0.8159199953079224 ... Best is trial 18 with value: 0.819070565700531.
15:35:16 INFO trainer: best trial #18 cv_r2=0.8191 params={'n_estimators': 920, 'max_depth': 2, 'learning_rate': 0.030974168810280055, ...}
15:35:23 INFO trainer: final XGBoost hold-out: {'test_r2': 0.875, 'test_mae': 19362.8809, 'test_rmse': 30960.4551, 'test_mape': 0.1122}
15:35:24 INFO trainer: registered house-price version 1, alias @baseline -> v1
15:35:24 INFO trainer: registered house-price version 2, alias @prod -> v2
15:35:24 INFO trainer:   model              R2        MAE       RMSE     MAPE
15:35:24 INFO trainer:   Ridge          0.7994      24276      39221   14.41%
15:35:24 INFO trainer:   XGBoost        0.8750      19363      30960   11.22%
15:35:24 INFO trainer: done in 59.1s: models:/house-price@prod -> version 2
```

## 4. Хронологія rollback-експерименту (R3.4, R3.5)

**Заміна моделі без перезбирання образу (R3.4):** повторний `docker compose run --rm trainer` →
зареєстровано v3 (`@baseline`) і v4 (`@prod`) → `docker compose restart forecast-api` →
`/health` = `"model_version":"4"`, ID образу forecast-api не змінився (`image unchanged: yes`).

```text
v1 ridge-baseline   v2 xgboost-final   v3 ridge-baseline @baseline   v4 xgboost-final @prod
```

**Rollback (R3.5)**: друга, відмінна версія — Ridge baseline v3.

| Час | Дія | `/health` | predict P1 (1800 sqft, qual 7) | predict P2 (2500 sqft, qual 9) |
|---|---|---|---|---|
| 17:41:52 | вихідний стан, `@prod → v4` (XGBoost) | 4 | 206 279.83 | 414 665.28 |
| 17:41:57 | **promote**: `@prod → v3` (Ridge), `restart forecast-api` | — | — | — |
| 17:42:10 | перевірка після рестарту | **3** | **225 874.78** | **324 111.68** |
| 17:42:10 | нове замовлення #13 оцінене версією | — | `225874.78`, `model_version=3` | — |
| 17:42:17 | **rollback**: `@prod → v4`, `restart forecast-api` | — | — | — |
| 17:42:29 | перевірка після рестарту | **4** | **206 279.83** | **414 665.28** |

Версія і значення прогнозів повернулися точно до вихідних. Жоден образ не перезбирався, файли
моделей не переміщувалися: змінювалося лише посилання alias → version у реєстрі.

## 5. Результати тестів T1–T19

| ID | Результат | |
|---|---|---|
| T1 | `mlflow` з образу на базі `ghcr.io/mlflow/mlflow:v3.1.0`; `mlartifacts` змонтовано в `['mlflow']`; `trainer` у профілі `['train']`; `ports` у forecast-api, redis, worker, postgres — `None`; опубліковано лише `mlflow 5000` і `orders-api 8000`; значення пароля в `config` — 0 входжень | ✅ |
| T2 | `docker compose up -d` запустив mlflow, postgres, redis, orders-api, orders-worker; trainer не запущено. forecast-api на свіжій системі завершився (`Exited (3)`): моделі в реєстрі ще немає, це очікуваний fail-fast (порядок запуску — у README) | ✅ |
| T3 | trainer завершився за 59 s; `parent run xgboost-optuna: 20 nested child runs`, експеримент `house-price` | ✅ |
| T4 | артефакти run: `data_stats.json`, `target_distributions.png`, `reference_data.parquet`; модель: flavors `python_function`, `sklearn`, файли `MLmodel, model.pkl, conda.yaml, python_env.yaml, requirements.txt`, сигнатура: входи `GrLivArea … OverallQual: double`, `MSZoning: string`, вихід `float32 (-1,)` | ✅ ¹ |
| T5 | `dataset name=ames_train digest=5d35487b context=train` | ✅ |
| T6 | `{"status":"ok","model_name":"house-price","model_alias":"prod","model_version":"2"}` = реєстр `@prod -> v2` | ✅ |
| T7 | `curl localhost:8001` → exit 7 (connection refused) | ✅ |
| T8 | 200; `n_rows 1460`, skew 1.8829 → 0.1213; `identical to artifact of run 1dd6391c…: True` | ✅ |
| T9 | 202, `status: pending`, `model_version: null` | ✅ |
| T10 | `priced 206279.83`, `orders.model_version = 2` = `/health` | ✅ |
| T11 | `model_version` присутнє в `GET /orders/{id}` і `GET /orders` | ✅ |
| T12 | PATCH → 200, `pending`, `model_version: null` → `priced 306174.03`, `model_version 2` | ✅ |
| T13 | 200, `total 10 priced 10`, у кожному елементі `model_version: '2'` | ✅ |
| T14 | `401 Unauthorized`, `www-authenticate: Bearer` | ✅ |
| T15 | restart без rebuild: той самий образ, `/health` версія 2, нове замовлення `priced … 2` | ✅ |
| T16 | див. розділ 4: v4 → v3 → v4, ціни повертаються | ✅ |
| T17 | `MODEL_ALIAS=nonexistent` → `CRITICAL forecast-api: FATAL: cannot resolve models:/house-price@nonexistent ... Registered model alias nonexistent not found.`, процес завершився з кодом 3 | ✅ |
| T18 | у `/app` образу лише `app/ (__init__.py, main.py, schemas.py)`, `pyproject.toml`, `uv.lock`; csv — 0, train.py — 0, model.pkl — 0; у `.env` немає `MODEL_VERSION`, є `MODEL_NAME=house-price MODEL_ALIAS=prod` | ✅ |
| T19 | run `drift-20261126-1543` в експерименті `monitoring`: `share_of_drifted_features=1.0`, `n_drifted_features=6`, `drift_detected=true`, `model_version=4`; артефакти `drift_report.html` (3.9 MB), `drift_report.json`; у лозі `WARNING drift-monitor: DATA DRIFT DETECTED: share_of_drifted_features=1.00 > threshold=0.50` | ✅ |

¹ **Примітка до T4.** У MLflow 3 модель, залогована через `log_model(name="model")`, зберігається як
окрема сутність *LoggedModel* (`models:/m-8155d0fa…`), пов'язана з run, а не як каталог `model/` в
артефактах run. Посилання `runs:/<run_id>/model` при цьому резолвиться на неї. Тому наявність моделі і
сигнатури перевірено через `mlflow.models.get_model_info("runs:/<id>/model")`. В UI вона видна на
сторінці run у розділі *Logged models*.

**Примітка до T19.** Дрейф виявлено очікувано: «поточні» замовлення — це тестові запити (13 майже
однакових об'єктів), і їхній розподіл різко відрізняється від 1168 реальних будинків референсу.

## 6. Технічні рішення та проблеми

1. **Драйвер PostgreSQL для MLflow.** Офіційний образ не містить драйвера. З `psycopg` (v3) MLflow 3.1
   падає при першому ж створенні run:
   `operator does not exist: integer = character varying ... WHERE experiments.experiment_id = $1::VARCHAR`.
   Тому в образ сервера додано `psycopg2-binary` (драйвер, з яким MLflow тестується), URI — `postgresql://`.
2. **Пароль у URI.** base64-пароль може містити `/`, `+`, `=`, які ламають URI, тож `start.sh` URL-кодує його.
3. **Типи сигнатури.** Числові ознаки приводяться до `float64` при тренуванні: у сигнатурі вони `double`,
   і цілі значення з API приймаються без помилки перевірки схеми.
4. **Порядок запуску.** На порожньому реєстрі forecast-api свідомо не стартує (fail-fast). Порядок:
   `up -d` → `run --rm trainer` → `up -d forecast-api`.

## 7. Скріншоти

Усі скріншоти зроблено зі стенду, що працює (26.11.2026). Термінальні знімки — це вивід
`scripts/acceptance.sh` і ручних команд, без змін.

### 7.1 Стенд і сервіси

**Рис. 1.** `docker compose ps`: усі сервіси `Up`. Назовні опубліковано лише `orders-api :8000` і `mlflow :5000`, а forecast-api, redis і postgres доступні тільки у внутрішній мережі. `/health` forecast-api зсередини мережі показує версію з реєстру (T6), а з хоста порт 8001 недоступний (T7).

![docker compose ps](screenshots/10_docker_ps_health.png)

**Рис. 2.** T1 — `docker compose config`: образ MLflow, том `mlartifacts` лише в `mlflow`, trainer у профілі `train`, у forecast-api немає `ports`, пароля в конфігурації немає.

![T1](screenshots/12_t1_compose_config.png)

### 7.2 Тренування й експерименти MLflow

**Рис. 3.** Лог тренера (T3): статистика даних, baseline Ridge, 20 trial Optuna, фінальна модель, реєстрація v1 `@baseline` і v2 `@prod`, таблиця порівняння.

![trainer](screenshots/13_trainer_log.png)

**Рис. 4.** Експеримент `house-price` у MLflow UI: батьківський run `xgboost-optuna` розгорнуто, під ним вкладені `trial-00 … trial-19` (T3). У стовпці Dataset видно `ames_train (5d35487b)` — набір даних із digest (T5). У списку два комплекти run: перше тренування і повторне з експерименту R3.4.

![experiment](screenshots/01_experiment_runs_optuna.png)

**Рис. 5.** Run `xgboost-final`: метрики hold-out, параметри найкращого trial, датасет, зареєстрована модель `house-price v4`.

![final run](screenshots/02_final_run_overview.png)

**Рис. 6.** Артефакти фінального run (T4): `data_stats.json`, `reference_data.parquet`, `target_distributions.png`. Графік показує розподіл ціни до (skew 1.88) і після `log1p` (skew 0.12).

![artifacts](screenshots/03_final_run_artifacts.png)

**Рис. 7.** Вміст `data_stats.json` — описова статистика, яку forecast-api віддає на `GET /model/data-stats` (T8).

![data stats](screenshots/04_data_stats_json.png)

**Рис. 8.** Порівняння `ridge-baseline` і `xgboost-final` в MLflow (R2.1): однакові `data_n_rows=1460` і асиметрія цілі, тобто дані ті самі. `test_r2` 0.799 → 0.875, `test_mae` 24 276 → 19 363.

![compare](screenshots/05_compare_ridge_vs_xgboost.png)

### 7.3 Реєстр моделей і rollback

**Рис. 9.** Реєстр `house-price`: версії v1–v4 з alias `@prod` → v4 і `@baseline` → v3.

![registry](screenshots/06_registry_versions_aliases.png)

**Рис. 10.** Хронологія заміни моделі без перезбирання образу (R3.4) і rollback (R3.5, T16): `@prod` v4 → v3 → v4, версія в `/health` і ціни змінюються, а потім повертаються.

![rollback](screenshots/14_rollback_timeline.png)

### 7.4 Замовлення (регресія і `model_version`)

**Рис. 11.** Swagger UI Orders API: auth-ендпоінти, `/orders`, `/orders/batch`, кнопка Authorize.

![swagger](screenshots/09_swagger_orders_api.png)

**Рис. 12.** Повний цикл: реєстрація → токен → `POST /orders` → `202 Accepted`, `pending` (T9). Через 3 s статус `priced` і `model_version: "4"` (T10, T11). Без токена → `401` + `WWW-Authenticate: Bearer` (T14).

![orders](screenshots/11_orders_flow.png)

### 7.5 Fail-fast і вміст образу

**Рис. 13.** T17: `MODEL_ALIAS=nonexistent` → `CRITICAL ... FATAL: cannot resolve models:/house-price@nonexistent`, процес завершується. T18: в образі forecast-api немає датасету, коду тренування і `model.pkl`, а в `.env` немає `MODEL_VERSION`.

![failfast](screenshots/15_failfast_image.png)

### 7.6 Бонус: моніторинг дрейфу

**Рис. 14.** Run `drift-…` в експерименті `monitoring`: теги `drift_detected: true`, `model_version: 4`, `reference_run_id` (T19).

![drift run](screenshots/07_monitoring_drift_run.png)

**Рис. 15.** Звіт Evidently `drift_report.html` (артефакт run): дрейф виявлено для 6 з 6 ознак, частка 1.0 при порозі 0.5.

![drift report](screenshots/08_drift_report_html.png)
