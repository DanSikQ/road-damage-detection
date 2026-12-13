# Детекция дефектов дорожного покрытия

Курсовой проект по компьютерному зрению. Система обнаруживает четыре вида повреждений дорожного покрытия на фотографиях. Итоговая модель специализируется на изображениях, снятых с мотоцикла (RDD2022 China_MotorBike). Результат детекции — класс, уверенность модели и координаты ограничивающего прямоугольника. Для демонстрации реализованы HTTP API и веб-интерфейс.

## 1. Быстрый запуск готовой модели

Требуются Docker Desktop (Linux containers) и Docker Compose. Для работы API видеокарта NVIDIA и установленный на компьютере Python не требуются. Команды выполняются из корня проекта в PowerShell.

Проверьте наличие `models/road_damage_final.pt`. Если в комплекте есть только исходные результаты обучения, восстановите файл командой:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Copy-Item 'runs/3fd9261b86454c88a3e3803d8dd7430b/weights/best_map50.pt' 'models/road_damage_final.pt'
```

Соберите и запустите только сервис API:

```powershell
docker compose build api
docker compose up -d api
docker compose ps
curl.exe -i http://localhost:8000/health
```

После инициализации модели `/health` возвращает HTTP 200. Если статус ещё не `healthy`, проверьте `docker compose logs --tail=100 api` и повторите запрос. Обучение при запуске API не выполняется.

| Адрес | Назначение |
|---|---|
| http://localhost:8000/ | Веб-интерфейс |
| http://localhost:8000/docs | Swagger UI |
| http://localhost:8000/health | Проверка готовности модели |
| http://localhost:5001/ | MLflow (при отдельном запуске) |

На главной странице выберите JPEG, PNG или WEBP, задайте порог уверенности (по умолчанию 0,25) и запустите распознавание. Сервис возвращает найденные повреждения и изображение с рамками. Если дефекты не обнаружены, пустой список — корректный результат.

Остановка без удаления данных:

```powershell
docker compose stop
```

## 2. Данные и постановка задачи

Источник: [RDD2022](https://github.com/sekilab/RoadDamageDetector), YOLO-версия [ilyes2027/RDD2022](https://huggingface.co/datasets/ilyes2027/RDD2022). В итоговом эксперименте используются только фотографии China_MotorBike с исходным разбиением репозитория. Точная ревизия и список файлов фиксируются в `dataset_china_manifest.txt` (первая строка — ревизия, далее — относительные пути файлов в репозитории).

| ID | Код RDD | Класс | Описание |
|---:|---|---|---|
| 0 | D00 | longitudinal_crack | Продольная трещина |
| 1 | D10 | transverse_crack | Поперечная трещина |
| 2 | D20 | alligator_crack | Сетка трещин |
| 3 | D40 | pothole | Выбоина |

| Выборка | Изображения | Объекты |
|---|---:|---:|
| Train | 1376 | 3283 |
| Validation | 296 | 709 |
| Test | 305 | 700 |
| Всего | 1977 | 4692 |

Исходное разрешение изображений — 512 × 512. Обучение и инференс используют `imgsz=640`. Разметка YOLO: `class_id x_center y_center width height`, координаты нормализованы относительно размеров изображения.

### Восстановление данных

Если папки данных входят в комплект, повторная загрузка не нужна. Иначе используйте исходные ноутбуки загрузки (`00_download.ipynb`, `00_download_china.ipynb`) либо следующий способ восстановления по манифестам. Для этого вспомогательного шага нужен Python с `huggingface_hub`; само обучение и API запускаются в Docker без Python на хосте.

```powershell
python -m pip install huggingface_hub
```

В корне проекта выполните в ноутбуке или Python-консоли:

```python
from pathlib import Path
from huggingface_hub import hf_hub_download

for manifest, folder in [
    ('dataset_manifest.txt', 'dataset'),
    ('dataset_china_manifest.txt', 'dataset_china'),
]:
    lines = Path(manifest).read_text(encoding='utf-8-sig').splitlines()
    revision = lines[0].strip()
    files = [line.strip() for line in lines[1:] if line.strip()]
    for filename in files:
        if not (Path(folder) / filename).is_file():
            hf_hub_download(
                repo_id='ilyes2027/RDD2022',
                repo_type='dataset',
                revision=revision,
                filename=filename,
                local_dir=folder,
            )
    assert all((Path(folder) / name).is_file() for name in files)
```

При сетевой ошибке повторите запуск: уже существующие файлы пропускаются. Для восстановления исторических экспериментов необходим и международный манифест. Не пересоздавайте манифесты с другой ревизией. Состав и лицензии исходных данных определяются их авторами.

## 3. Обучение модели

Для обучения необходимы NVIDIA GPU, актуальный драйвер и Docker с доступом к GPU. В проекте использовалась RTX 4070 Laptop GPU (8 ГБ), PyTorch 2.6.0 + CUDA 12.6, Ultralytics 8.4.220, MLflow 3.18.0. Обучающий образ задаётся `Dockerfile`, зависимости — `requirements-train.txt`.

```powershell
docker compose config
docker compose build train
docker compose up -d mlflow
```

Убедитесь, что http://localhost:5001 открывается. Запустите обучение:

```powershell
docker compose run --rm train
```

Для быстрой проверки работоспособности можно выполнить отдельный двухэпоховый запуск:

```powershell
docker compose run --rm -e EPOCHS=2 -e RUN_NAME=china_smoke_test train
```

| Параметр итогового запуска | Значение |
|---|---|
| RUN_NAME | yolo11s_china_v1 |
| MODEL_NAME | yolo11s.pt |
| EPOCHS | 100 |
| IMGSZ | 640 |
| BATCH | 16 |
| PATIENCE | 25 |
| SEED | 42 |
| WORKERS | 4 |
| OPTIMIZER | auto (выбран AdamW, lr=0,00125) |
| Cosine LR / AMP | True / True |
| TARGET_MAP50 | 0.85 |

При недостатке видеопамяти можно передать `-e BATCH=8`. Это изменение конфигурации эксперимента, которое следует фиксировать при сравнении результатов. Начальные веса `yolo11s.pt` должны быть в `models/`; при их отсутствии Ultralytics может скачать их из официального источника при доступе к интернету.

`train.py` формирует YAML с путями внутри контейнера, запускает дообучение предобученной сети, регистрирует параметры, метрики по эпохам, манифест и веса в MLflow. Выбор весов `best_map50.pt` производится по максимальному mAP@50 на validation. Порог 0,85 — целевой показатель, а не гарантия и не условие принудительной остановки. Стандартная ранняя остановка Ultralytics действует отдельно. После обучения выбранные веса повторно проверяются на validation. Тестовая выборка при выборе весов не используется.

Новый запуск получает новый Run ID и не заменяет исторический результат. Для развёртывания новой модели копируйте её веса в `models/road_damage_final.pt` только после оценки, обновите `MODEL_RUN_ID` сервиса `api` в Compose и пересоздайте контейнер.

## 4. Итоговые результаты

Финальный запуск: `3fd9261b86454c88a3e3803d8dd7430b` (`yolo11s_china_v1`). Выбрана 96-я эпоха по mAP@50. Исходный артефакт: `runs/3fd9261b86454c88a3e3803d8dd7430b/weights/best_map50.pt`. Используемый в API файл: `models/road_damage_final.pt`.

| Метрика | Validation | Test |
|---|---:|---:|
| Precision | 0,906 | 0,9090 |
| Recall | 0,892 | 0,8930 |
| mAP@50 | 0,9159 | **0,9332** |
| mAP@75 | — | 0,7415 |
| mAP@50–95 | 0,678 | 0,6813 |

Метрики по классам на test:

| Класс | Precision | Recall | AP@50 | AP@50–95 |
|---|---:|---:|---:|---:|
| D00 | 0,8614 | 0,8546 | 0,8878 | 0,6090 |
| D10 | 0,8413 | 0,7988 | 0,8733 | 0,5291 |
| D20 | 0,9437 | 0,9688 | 0,9783 | 0,7059 |
| D40 | 0,9898 | 0,9500 | 0,9935 | 0,8812 |

Результаты основаны на сохранённых CSV тестирования и логе обучения. mAP@50 — средняя AP по классам при IoU=0,5, а не процент правильно классифицированных фотографий. Наиболее сложный класс — поперечные трещины (D10). Precision и Recall получены в рабочей точке оценки Ultralytics; они не обязательно совпадают со значениями при пороге API 0,25.

В ранних экспериментах использовалась международная подвыборка RDD2022 (2100 train, 450 validation, 450 test). Затем область применения была сужена до China_MotorBike. Сравнение метрик на разных выборках не доказывает превосходства одной архитектуры над другой.

Ограничения: модель обучена для определённого ракурса и условий съёмки; качество на других дорогах не установлено. Точных дубликатов по хешам не обнаружено, однако найдены подозрительно похожие кадры между выборками, их независимость по маршрутам/последовательностям окончательно не подтверждена. Поэтому тестовые метрики характеризуют используемое разбиение, а не гарантированное качество на полностью независимых маршрутах. Модель выдаёт прямоугольники, а не сегментацию и не оценку тяжести повреждения.

## 5. HTTP API

### GET /health

```powershell
curl.exe -i http://localhost:8000/health
```

Пример успешного ответа (HTTP 200):

```json
{
  "status": "ok",
  "model_ready": true,
  "model": "road_damage_final.pt",
  "device": "cpu",
  "run_id": "3fd9261b86454c88a3e3803d8dd7430b"
}
```

Модель считается готовой после загрузки весов, проверки классов и успешного пробного инференса. В противном случае сервис возвращает 503.

### POST /predict

Запрос `multipart/form-data`, обязательное поле `file`. Query-параметры: `conf` (0,01–1, по умолчанию 0,25), `render` (по умолчанию false; при true возвращается также JPEG в Base64).

```powershell
$photo = Get-ChildItem dataset_china/data/images/test -Recurse -Filter *.jpg | Select-Object -First 1
curl.exe -X POST 'http://localhost:8000/predict?conf=0.25' -F "file=@$($photo.FullName)"
```

Пример структуры ответа (координаты, confidence и время условные):

```json
{
  "model": "road_damage_final.pt",
  "run_id": "3fd9261b86454c88a3e3803d8dd7430b",
  "image_width": 512,
  "image_height": 512,
  "confidence_threshold": 0.25,
  "bbox_format": "xyxy_pixels",
  "count": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "longitudinal_crack",
      "confidence": 0.91,
      "bbox": [205.3, 10.1, 241.5, 498.7]
    }
  ],
  "processing_ms": 124.5
}
```

`bbox`: `[x_min, y_min, x_max, y_max]` в пикселях декодированного изображения (с учётом EXIF-ориентации). `processing_ms` — измеренное сервисом время обработки после декодирования, включая ожидание блокировки и отрисовку, если она запрошена; не полное время HTTP-запроса.

| HTTP | Причина |
|---|---|
| 200 | Корректный запрос, включая отсутствие дефектов |
| 400 | Пустое, повреждённое или нераспознаваемое изображение |
| 413 | Размер файла больше 10 МиБ или изображения больше 20 Мп |
| 415 | Неподдерживаемый или анимированный формат |
| 422 | Не передан файл или неверные параметры запроса |
| 503 | Модель не готова |
| 500 | Внутренняя ошибка инференса |

Для проверки обработки ошибок:

```powershell
Set-Content invalid_test.txt 'Not an image'
curl.exe -i -X POST 'http://localhost:8000/predict' -F 'file=@invalid_test.txt'
curl.exe -i -X POST 'http://localhost:8000/predict'
curl.exe -i -X POST 'http://localhost:8000/predict?conf=1.5' -F "file=@$($photo.FullName)"
Remove-Item invalid_test.txt
```

Ожидаемые коды соответственно: 400, 422, 422. Фактические ответы можно сохранить в протоколе приёмочного тестирования.

## 6. MLflow и результаты экспериментов

```powershell
docker compose up -d mlflow
```

Откройте http://localhost:5001. Эксперимент `RoadDamageDetection` содержит параметры обучения, метрики по эпохам и артефакты. Ссылка на финальный запуск при наличии исходной базы: http://localhost:5001/#/experiments/1/runs/3fd9261b86454c88a3e3803d8dd7430b.

Для восстановления истории необходимо сохранить всю папку `mlflow_data/`, включая SQLite и каталог артефактов. Итоговые тестовые CSV и графики находятся в `evaluation_results_china/`; их следует регистрировать в том же Run ID с префиксом `test_` для метрик (как предусмотрено в `03_evaluation_china.ipynb`).

## 7. Структура проекта

Основные файлы и каталоги (названия вспомогательных ноутбуков могут отличаться):

```text
CVDZ/
├── dataset/                         # международная подвыборка
├── dataset_china/data/              # итоговый набор: images, labels, data.yaml
├── dataset_manifest.txt
├── dataset_china_manifest.txt
├── eda_results_china/               # статистика, проверки данных
├── evaluation_results_china/        # тестовые метрики и визуализации
├── models/road_damage_final.pt      # готовые веса API
├── runs/                           # результаты и веса обучения
├── mlflow_data/                    # база и артефакты MLflow
├── 00_download_china.ipynb
├── 01_eda_china.ipynb
├── 03_evaluation_china.ipynb
├── train.py
├── api.py
├── index.html
├── Dockerfile
├── .dockerignore
├── Dockerfile.api
├── Dockerfile.api.dockerignore
├── requirements-train.txt
├── requirements-api.txt
├── docker-compose.yml
└── README.md
```

Перед передачей проекта убедитесь, что приложены готовые веса, манифесты (либо сами данные), исходный код, зависимости, ноутбуки, результаты экспериментов и отчёт. Если история MLflow передаётся отдельно, добавьте папку `mlflow_data/` после остановки контейнера. Docker-образы и виртуальные окружения обычно не требуется включать в архив: образы собираются по Dockerfile. Для сборки на новом компьютере нужен доступ к реестрам образов и пакетов.

## 8. Вклад в работу и источники

В проекте используется готовая архитектура YOLO11s с предобученными весами. Выполнены подготовка подвыборок и EDA, серия экспериментов по дообучению, выбор итоговых весов, оценка качества, интеграция MLflow и разработка HTTP-сервиса с веб-интерфейсом. Архитектура самой нейросети не разрабатывалась с нуля.

- RDD2022: https://github.com/sekilab/RoadDamageDetector
- Использованная версия данных: https://huggingface.co/datasets/ilyes2027/RDD2022
- Ultralytics: https://docs.ultralytics.com/
- MLflow: https://mlflow.org/docs/latest/
- FastAPI: https://fastapi.tiangolo.com/
- Docker Compose: https://docs.docker.com/compose/
