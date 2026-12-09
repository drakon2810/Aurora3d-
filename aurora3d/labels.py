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

# ADE20K classes in the order of the Mask2Former ADE models (first name of each synonym list)
ADE150 = [
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", "window", "grass",
    "cabinet", "sidewalk", "person", "earth", "door", "table", "mountain", "plant", "curtain",
    "chair", "car", "water", "painting", "sofa", "shelf", "house", "sea", "mirror", "rug", "field",
    "armchair", "seat", "fence", "desk", "rock", "wardrobe", "lamp", "tub", "rail", "cushion",
    "base", "box", "column", "signboard", "chest of drawers", "counter", "sand", "sink",
    "skyscraper", "fireplace", "refrigerator", "grandstand", "path", "stairs", "runway", "case",
    "pool table", "pillow", "screen door", "stairway", "river", "bridge", "bookcase", "blind",
    "coffee table", "toilet", "flower", "book", "hill", "bench", "countertop", "stove", "palm",
    "kitchen island", "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel", "bus",
    "towel", "light", "truck", "tower", "chandelier", "awning", "street lamp", "booth", "tv",
    "plane", "dirt track", "clothes", "pole", "land", "bannister", "escalator", "ottoman", "bottle",
    "buffet", "poster", "stage", "van", "ship", "fountain", "conveyer belt", "canopy", "washer",
    "plaything", "pool", "stool", "barrel", "basket", "falls", "tent", "bag", "minibike", "cradle",
    "oven", "ball", "food", "step", "tank", "trade name", "microwave", "pot", "animal", "bicycle",
    "lake", "dishwasher", "screen", "blanket", "sculpture", "hood", "sconce", "vase",
    "traffic light", "tray", "trash can", "fan", "pier", "crt screen", "plate", "monitor",
    "bulletin board", "shower", "radiator", "glass", "clock", "flag",
]

# the usual ADE20K palette
ADE150_COLORS = np.array([
    (120, 120, 120), (180, 120, 120), (6, 230, 230), (80, 50, 50), (4, 200, 3), (120, 120, 80),
    (140, 140, 140), (204, 5, 255), (230, 230, 230), (4, 250, 7), (224, 5, 255), (235, 255, 7),
    (150, 5, 61), (120, 120, 70), (8, 255, 51), (255, 6, 82), (143, 255, 140), (204, 255, 4),
    (255, 51, 7), (204, 70, 3), (0, 102, 200), (61, 230, 250), (255, 6, 51), (11, 102, 255),
    (255, 7, 71), (255, 9, 224), (9, 7, 230), (220, 220, 220), (255, 9, 92), (112, 9, 255),
    (8, 255, 214), (7, 255, 224), (255, 184, 6), (10, 255, 71), (255, 41, 10), (7, 255, 255),
    (224, 255, 8), (102, 8, 255), (255, 61, 6), (255, 194, 7), (255, 122, 8), (0, 255, 20),
    (255, 8, 41), (255, 5, 153), (6, 51, 255), (235, 12, 255), (160, 150, 20), (0, 163, 255),
    (140, 140, 140), (250, 10, 15), (20, 255, 0), (31, 255, 0), (255, 31, 0), (255, 224, 0),
    (153, 255, 0), (0, 0, 255), (255, 71, 0), (0, 235, 255), (0, 173, 255), (31, 0, 255),
    (11, 200, 200), (255, 82, 0), (0, 255, 245), (0, 61, 255), (0, 255, 112), (0, 255, 133),
    (255, 0, 0), (255, 163, 0), (255, 102, 0), (194, 255, 0), (0, 143, 255), (51, 255, 0),
    (0, 82, 255), (0, 255, 41), (0, 255, 173), (10, 0, 255), (173, 255, 0), (0, 255, 153),
    (255, 92, 0), (255, 0, 255), (255, 0, 245), (255, 0, 102), (255, 173, 0), (255, 0, 20),
    (255, 184, 184), (0, 31, 255), (0, 255, 61), (0, 71, 255), (255, 0, 204), (0, 255, 194),
    (0, 255, 82), (0, 10, 255), (0, 112, 255), (51, 0, 255), (0, 194, 255), (0, 122, 255),
    (0, 255, 163), (255, 153, 0), (0, 255, 10), (255, 112, 0), (143, 255, 0), (82, 0, 255),
    (163, 255, 0), (255, 235, 0), (8, 184, 170), (133, 0, 255), (0, 255, 92), (184, 0, 255),
    (255, 0, 31), (0, 184, 255), (0, 214, 255), (255, 0, 112), (92, 255, 0), (0, 224, 255),
    (112, 224, 255), (70, 184, 160), (163, 0, 255), (153, 0, 255), (71, 255, 0), (255, 0, 163),
    (255, 204, 0), (255, 0, 143), (0, 255, 235), (133, 255, 0), (255, 0, 235), (245, 0, 255),
    (255, 0, 122), (255, 245, 0), (10, 190, 212), (214, 255, 0), (0, 204, 255), (20, 0, 255),
    (255, 255, 0), (0, 153, 255), (0, 41, 255), (0, 255, 204), (41, 0, 255), (41, 255, 0),
    (173, 0, 255), (0, 245, 255), (71, 0, 255), (122, 0, 255), (0, 255, 184), (0, 92, 255),
    (184, 255, 0), (0, 133, 255), (255, 214, 0), (25, 194, 194), (102, 255, 0), (92, 0, 255),
], dtype=np.uint8)

# separate objects in the ADE20K panoptic split, the rest is surfaces like wall, sky or rug
ADE150_THINGS = {
    "bed", "window", "cabinet", "person", "door", "table", "curtain", "chair", "car", "painting",
    "sofa", "shelf", "mirror", "armchair", "seat", "fence", "desk", "wardrobe", "lamp", "tub",
    "rail", "cushion", "box", "column", "signboard", "chest of drawers", "counter", "sink",
    "fireplace", "refrigerator", "stairs", "case", "pool table", "pillow", "screen door",
    "bookcase", "coffee table", "toilet", "flower", "book", "bench", "countertop", "stove", "palm",
    "kitchen island", "computer", "swivel chair", "boat", "arcade machine", "bus", "towel", "light",
    "truck", "chandelier", "awning", "street lamp", "booth", "tv", "plane", "clothes", "pole",
    "bannister", "ottoman", "bottle", "van", "ship", "fountain", "washer", "plaything", "stool",
    "barrel", "basket", "bag", "minibike", "oven", "ball", "food", "step", "trade name",
    "microwave", "pot", "animal", "bicycle", "dishwasher", "screen", "sculpture", "hood", "sconce",
    "vase", "traffic light", "tray", "trash can", "fan", "plate", "monitor", "bulletin board",
    "radiator", "glass", "clock", "flag",
}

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
    "window": "window",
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
    "tub": "bathtub",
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


def short_name(name):
    return str(name).split(",")[0].strip()


def scannet20_lut(classes):
    """Class index -> ScanNet20 index (IGNORE if there is no such class), for evaluation."""
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for i, name in enumerate(classes):
        name = short_name(name)
        if name in SCANNET20:
            lut[i] = SCANNET20.index(name)
        elif name in ADE20K_TO_SCANNET20:
            lut[i] = SCANNET20.index(ADE20K_TO_SCANNET20[name])
    return lut


def object_classes(classes):
    """Which classes are split into separate objects: not wall, floor and similar surfaces."""
    to20 = scannet20_lut(classes)
    out = np.zeros(256, dtype=bool)
    for i, name in enumerate(classes):
        c = to20[i]
        if c != IGNORE:
            out[i] = SCANNET20[c] not in STUFF_CLASSES
        else:
            out[i] = short_name(name) in ADE150_THINGS
    return out


def class_colors(classes):
    if list(classes) == SCANNET20:
        return SCANNET20_COLORS.copy()
    out = np.full((len(classes), 3), 160, dtype=np.uint8)
    for i, name in enumerate(classes):
        if short_name(name) in ADE150:
            out[i] = ADE150_COLORS[ADE150.index(short_name(name))]
    return out


def colorize(labels):
    out = np.empty(labels.shape + (3,), dtype=np.uint8)
    valid = labels != IGNORE
    out[valid] = SCANNET20_COLORS[labels[valid]]
    out[~valid] = IGNORE_COLOR
    return out
