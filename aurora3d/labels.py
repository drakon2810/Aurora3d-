import numpy as np

IGNORE = 255

SCANNET20 = [
    "wall", "floor", "cabinet", "bed", "chair",
    "sofa", "table", "door", "window", "bookshelf",
    "picture", "counter", "desk", "curtain", "refrigerator",
    "shower curtain", "toilet", "sink", "bathtub", "otherfurniture",
]
NUM_CLASSES = len(SCANNET20)

# NYU40 ids in *_vh_clean_2.labels.ply, same order as SCANNET20
SCANNET20_NYU40_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]

STUFF_CLASSES = {"wall", "floor"}

SCANNET20_COLORS = np.array([
    (174, 199, 232), (152, 223, 138), (31, 119, 180), (255, 187, 120), (188, 189, 34),
    (140, 86, 75), (255, 152, 150), (214, 39, 40), (197, 176, 213), (148, 103, 189),
    (196, 156, 148), (23, 190, 207), (247, 182, 210), (219, 219, 141), (255, 127, 14),
    (158, 218, 229), (44, 160, 44), (112, 128, 144), (227, 119, 194), (82, 84, 163),
], dtype=np.uint8)
IGNORE_COLOR = np.array([110, 110, 110], dtype=np.uint8)

ADE20K_TO_SCANNET20 = {
    "wall": "wall",
    "floor": "floor",
    "rug": "floor",
    "cabinet": "cabinet",
    "wardrobe": "cabinet",
    "chest of drawers": "cabinet",
    "bed": "bed",
    "chair": "chair",
    "armchair": "chair",
    "swivel chair": "chair",
    "seat": "chair",
    "stool": "chair",
    "sofa": "sofa",
    "table": "table",
    "coffee table": "table",
    "pool table": "table",
    "desk": "desk",
    "door": "door",
    "screen door": "door",
    "windowpane": "window",
    "bookcase": "bookshelf",
    "shelf": "bookshelf",
    "painting": "picture",
    "poster": "picture",
    "bulletin board": "picture",
    "counter": "counter",
    "countertop": "counter",
    "kitchen island": "counter",
    "curtain": "curtain",
    "blind": "curtain",
    "refrigerator": "refrigerator",
    "shower": "shower curtain",
    "toilet": "toilet",
    "sink": "sink",
    "bathtub": "bathtub",
    "ottoman": "otherfurniture",
    "bench": "otherfurniture",
    "buffet": "otherfurniture",
    "case": "otherfurniture",
    "cradle": "otherfurniture",
}


def nyu40_to_scannet20_lut():
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for idx, nyu in enumerate(SCANNET20_NYU40_IDS):
        lut[nyu] = idx
    return lut


def ade20k_to_scannet20_lut(id2label):
    n = max(int(k) for k in id2label) + 1
    lut = np.full(n, IGNORE, dtype=np.uint8)
    for k, name in id2label.items():
        name = str(name).strip().lower()
        for c in [name] + [s.strip() for s in name.split(",")]:
            if c in ADE20K_TO_SCANNET20:
                lut[int(k)] = SCANNET20.index(ADE20K_TO_SCANNET20[c])
                break
    return lut


def colorize(labels):
    out = np.empty(labels.shape + (3,), dtype=np.uint8)
    valid = labels != IGNORE
    out[valid] = SCANNET20_COLORS[labels[valid]]
    out[~valid] = IGNORE_COLOR
    return out
