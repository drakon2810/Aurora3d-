# Aurora3D

Семантическая 3D-реконструкция помещений для цифрового двойника: из RGB-D кадров
строится меш комнаты, каждая вершина получает класс (стена, пол, стул, стол…),
объекты разделяются на отдельные экземпляры, а результат открывается в браузере.

```
RGB-D кадры + позы камеры
   ├─> Open3D TSDF ───────────────> меш
   └─> Mask2Former (ADE20K) ──────> 2D метки ScanNet20 + уверенность
                                      │
меш + 2D метки ──> проекция 2D→3D с проверкой видимости по глубине
                   и голосованием по кадрам ──> класс каждой вершины
               ──> DBSCAN по классам ──> экземпляры объектов
               ──> сравнение со ScanNet GT (mIoU) ──> Three.js просмотрщик
```

## Структура

```
aurora3d/
  io/frames.py      чтение сцены (формат экспорта ScanNet)
  io/scannet.py     распаковка .sens, чтение GT разметки ScanNet
  io/tum.py         конвертер TUM RGB-D
  io/replica.py     конвертер Replica (NICE-SLAM)
  io/download.py    загрузка архивов, чтение части zip по сети
  synthetic.py      синтетическая тестовая комната
  tsdf.py           TSDF-реконструкция меша
  segmentation.py   Mask2Former → метки ScanNet20
  projection.py     проекция меток на вершины и голосование
  instances.py      разделение на объекты (DBSCAN)
  evaluation.py     mIoU, точность, метрики экземпляров
  export.py         экспорт для просмотрщика
  labels.py         классы ScanNet20, цвета, маппинг ADE20K → ScanNet20
run.py              запуск всего одной командой
scripts/            make_synthetic_scene, prepare_scannet, prepare_dataset, run_segmentation, run_pipeline
configs/default.yaml
viewer/             просмотрщик на Three.js
notebooks/          ноутбук для Google Colab
```

## Запуск

Всё запускается одной командой. Нужен Python 3.10–3.12 (Open3D 0.19 пока не поддерживает 3.13)
и git.

```bash
git clone https://github.com/drakon2810/aurora3d-.git aurora3d
cd aurora3d
python3 run.py        # на Windows: python run.py
```

`run.py` сам создаёт окружение `.venv`, ставит зависимости, выполняет нужные шаги и открывает
просмотрщик в браузере. Шаги, результаты которых уже есть, пропускаются, поэтому повторный
запуск сразу открывает просмотрщик. Если подходящего Python нет, скрипт подскажет, что установить
(macOS: `brew install python@3.12`, Windows: Python 3.12 с python.org).

| Команда | Что делает |
|---|---|
| `python3 run.py` | синтетическая тестовая комната |
| `python3 run.py --tum fr1_room` | реальная съёмка Kinect из TUM RGB-D, скачивается сама |
| `python3 run.py --replica room0` | комната из Replica (версия NICE-SLAM), скачивается сама |
| `python3 run.py --scannet scans/scene0000_00` | сцена ScanNet: распаковка `.sens`, сегментация, реконструкция |
| `python3 run.py --scene data/my_scene` | своя сцена в формате кадров (см. «Формат сцены») |
| `--weighting uniform` | простое большинство голосов вместо взвешенного |
| `--recompute` | пересчитать всё заново (для TUM и Replica заново конвертирует кадры и сегментацию, загрузки берутся из кэша) |
| `--resegment` | заново прогнать Mask2Former |
| `--frame-step 5` | брать каждый n-й кадр (по умолчанию так, чтобы вышло около 400 кадров) |
| `--seg-model large` | большая модель Mask2Former (по умолчанию `large` с видеокартой NVIDIA, иначе `tiny`) |
| `--max-frames 300` | взять из датасета не больше стольких кадров |
| `--mesh path.ply` | взять готовый меш вместо TSDF |
| `--no-viewer` | только посчитать, без браузера |
| `--test` | запустить тесты |

Если у сцены ещё нет 2D-сегментации, `run.py` поставит PyTorch и transformers и запустит
Mask2Former, при первом запуске модель скачивается. Без видеокарты NVIDIA берётся маленькая
модель `swin-tiny` (на Mac работает через MPS), с NVIDIA — `swin-large`, она заметно точнее.
На Mac mini с M-чипом `tiny` размечает кадр 640×480 примерно за 0.5 с, 400 кадров — около 3–4 минут.
Большую модель на Mac можно включить через `--seg-model large`, она точнее, но в несколько раз медленнее;
тогда сегментацию удобнее сделать в Colab (`notebooks/aurora3d_colab.ipynb`) и положить папки
`seg/` и `seg_conf/` в сцену.

В просмотрщике можно вращать сцену, переключать RGB / классы / экземпляры, скрывать
стены и выбирать объекты кликом или из списка. Остановить сервер: Ctrl+C.

### Синтетическая комната

Комната позволяет прогнать весь пайплайн без ScanNet и без GPU: кадры рендерятся из простой
модели комнаты, а сегментация имитируется (ошибки на границах, путаница похожих классов,
случайные пятна, размытые кадры).

### Где взять настоящие кадры

| Датасет | Что это | GT для mIoU | Загрузка |
|---|---|---|---|
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | реальный Kinect, позы с motion capture | нет | `--tum fr1_room`, архив сцены несколько сотен МБ |
| [Replica (NICE-SLAM)](https://github.com/cvg/nice-slam) | фотореалистичный рендер сканов комнат, идеальная глубина | нет | `--replica room0`, скачиваются только нужные кадры из общего архива |
| [ScanNet](http://www.scan-net.org/) | реальные сканы с разметкой | да | после подписания условий, `--scannet ...` |

Позы TUM интерполируются на момент кадра глубины минус 20 мс: на `fr1_room` с этим сдвигом
кадры глубины между собой совпадают заметно лучше (расхождение ~1.4 см вместо ~2.2 см).

Подходящие последовательности TUM: `fr1_room`, `fr1_desk`, `fr1_desk2`, `fr2_desk`,
`fr3_long_office_household`. Сцены Replica: `room0`–`room2`, `office0`–`office4`.
Для Replica скачиваются только кадры с нужным шагом (каждый 5-й), если сервер этого не позволяет,
скачивается весь архив со всеми сценами, это несколько ГБ.

Загрузки лежат в `data/downloads/`, сконвертированные сцены в `data/tum_*` и `data/replica_*`.
Своя папка тоже подойдёт: `--tum путь/к/rgbd_dataset_freiburg1_room`, `--replica путь/к/Replica/room0`.

### ScanNet

1. Получить доступ к ScanNet (подписать условия использования, придёт скрипт `download-scannet.py`).
2. Скачать одну сцену с типами файлов `.sens`, `_vh_clean_2.ply`, `_vh_clean_2.labels.ply`,
   `_vh_clean_2.0.010000.segs.json`, `.aggregation.json`.
3. `python3 run.py --scannet путь/к/scans/scene0000_00`

Чтобы сравнение с GT шло по тем же вершинам, можно взять меш ScanNet вместо TSDF:
`--mesh путь/к/scene0000_00_vh_clean_2.ply`.

### По шагам

`run.py` вызывает скрипты из `scripts/`, их можно запускать и по отдельности (из активированного `.venv`):

```bash
python scripts/make_synthetic_scene.py --out data/synthetic_room
python scripts/prepare_scannet.py --scan scans/scene0000_00 --out data/scene0000_00
python scripts/prepare_dataset.py tum fr1_room
python scripts/prepare_dataset.py replica room0
python scripts/run_segmentation.py --scene data/scene0000_00 --step 5
python scripts/run_pipeline.py --scene data/scene0000_00 --weighting weighted
python -m http.server 8000   # http://localhost:8000/viewer/?data=../output/scene0000_00
```

## Голосование

Каждая вершина проецируется во все кадры с сегментацией. Вершина считается видимой,
если её глубина совпадает с картой глубины кадра (допуск `depth_tol + depth_tol_rel * z`),
иначе она перекрыта. Класс вершины — тот, за который проголосовало больше всего кадров.

- `weighting: uniform` — простое большинство голосов (baseline);
- `weighting: weighted` — голос умножается на уверенность сети, угол обзора
  (косинус между нормалью и лучом камеры), расстояние до камеры и резкость кадра.
  Степени `w_confidence`, `w_angle`, `w_distance`, `w_sharpness` в конфиге задают вклад
  каждого фактора, 0 выключает фактор.

Результат прогона: `mesh.ply`, `semantic.bin`, `instance.bin`, `meta.json` (для просмотрщика),
`labels.npz` (метки, матрица голосов, число наблюдений) и `metrics.json`.

## Формат сцены

```
<scene>/
  color/<id>.jpg                  RGB
  depth/<id>.png                  глубина, uint16, мм
  pose/<id>.txt                   4x4 камера → мир
  intrinsic/intrinsic_depth.txt   параметры камеры глубины
  seg/<id>.png                    метки ScanNet20 (255 = игнор), создаёт run_segmentation
  seg_conf/<id>.png               уверенность 0..255
  gt/gt_points.npz                точки с GT метками для оценки (необязательно)
```

Этот же формат подойдёт для собственных съёмок (iPhone LiDAR или COLMAP), достаточно
сложить кадры, глубину и позы в такие папки.

## Тесты

```bash
python3 run.py --test
```

## Дальше

- собственные фото с iPhone (LiDAR-приложение или COLMAP);
- перемещение и вращение мебели в просмотрщике;
- поиск объектов по текстовому запросу.
