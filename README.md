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
  synthetic.py      синтетическая тестовая комната
  tsdf.py           TSDF-реконструкция меша
  segmentation.py   Mask2Former → метки ScanNet20
  projection.py     проекция меток на вершины и голосование
  instances.py      разделение на объекты (DBSCAN)
  evaluation.py     mIoU, точность, метрики экземпляров
  export.py         экспорт для просмотрщика
  labels.py         классы ScanNet20, цвета, маппинг ADE20K → ScanNet20
scripts/            make_synthetic_scene, prepare_scannet, run_segmentation, run_pipeline
configs/default.yaml
viewer/             просмотрщик на Three.js
notebooks/          ноутбук для Google Colab
```

## Установка

Нужен Python 3.10–3.12 (Open3D 0.19 пока не поддерживает 3.13).

macOS / Linux:

```bash
git clone https://github.com/drakon2810/aurora3d-.git aurora3d
cd aurora3d
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/drakon2810/aurora3d-.git aurora3d
cd aurora3d
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Для Mask2Former дополнительно `pip install -r requirements-seg.txt`. На Mac без NVIDIA
модель работает через MPS или CPU и заметно медленнее, поэтому сегментацию удобнее
запускать в Colab (`notebooks/aurora3d_colab.ipynb`).

## Быстрый старт на синтетической сцене

Синтетическая комната позволяет прогнать весь пайплайн без ScanNet и без GPU:
кадры рендерятся из простой модели комнаты, а сегментация имитируется
(ошибки на границах, путаница похожих классов, случайные пятна, размытые кадры).

```bash
python scripts/make_synthetic_scene.py --out data/synthetic_room
python scripts/run_pipeline.py --scene data/synthetic_room --out output/synthetic_room
python -m http.server 8000
```

Просмотрщик: <http://localhost:8000/viewer/?data=../output/synthetic_room>

В просмотрщике можно вращать сцену, переключать RGB / классы / экземпляры, скрывать
стены и выбирать объекты кликом или из списка.

## ScanNet

1. Получить доступ к ScanNet (подписать условия использования, придёт скрипт `download-scannet.py`).
2. Скачать одну сцену с типами файлов `.sens`, `_vh_clean_2.ply`, `_vh_clean_2.labels.ply`,
   `_vh_clean_2.0.010000.segs.json`, `.aggregation.json`.
3. Распаковать кадры и GT:

```bash
python scripts/prepare_scannet.py --scan scannet/scans/scene0000_00 --out data/scene0000_00
python scripts/run_segmentation.py --scene data/scene0000_00 --step 5
python scripts/run_pipeline.py --scene data/scene0000_00
```

Вместо TSDF можно взять меш ScanNet, тогда сравнение с GT идёт по тем же вершинам:

```bash
python scripts/run_pipeline.py --scene data/scene0000_00 --mesh scannet/scans/scene0000_00/scene0000_00_vh_clean_2.ply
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

```bash
python scripts/run_pipeline.py --scene data/synthetic_room --weighting weighted
```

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
pytest
```

## Дальше

- собственные фото с iPhone (LiDAR-приложение или COLMAP);
- перемещение и вращение мебели в просмотрщике;
- поиск объектов по текстовому запросу.
