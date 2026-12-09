from pathlib import Path

import numpy as np
from PIL import Image

from aurora3d.labels import ADE150, IGNORE, object_classes, short_name

MODELS = {
    "tiny": "facebook/mask2former-swin-tiny-ade-semantic",
    "large": "facebook/mask2former-swin-large-ade-semantic",
    "panoptic": "facebook/mask2former-swin-large-ade-panoptic",
}


def probs_to_label(probs):
    """(K, H, W) class probabilities -> label map and confidence of the winning class."""
    return probs.argmax(0).astype(np.uint8), probs.max(0)


def write_classes(folder, classes):
    (folder / "classes.txt").write_text("\n".join(classes) + "\n")


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Mask2FormerSegmenter:
    def __init__(self, model_name=None, device=None):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.torch = torch
        self.device = device or pick_device()
        # large is much better but too slow on a plain CPU
        model_name = model_name or ("tiny" if self.device == "cpu" else "large")
        model_name = MODELS.get(model_name, model_name)
        self.model_name = model_name
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(self.device).eval()
        id2label = self.model.config.id2label
        if len(id2label) == len(ADE150):
            self.classes = list(ADE150)
        else:
            self.classes = [short_name(id2label[i]) for i in range(len(id2label))]

    def _queries(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        return out.class_queries_logits.softmax(-1)[0], out.masks_queries_logits.sigmoid(), inputs

    def _resize_masks(self, masks, inputs, size):
        interp = self.torch.nn.functional.interpolate
        masks = interp(masks, size=inputs["pixel_values"].shape[-2:], mode="bilinear", align_corners=False)
        # the processor pads to a multiple of 32, cut the padding before resizing back
        valid = inputs["pixel_mask"][0].bool()
        vh, vw = int(valid.any(1).sum()), int(valid.any(0).sum())
        return interp(masks[..., :vh, :vw], size=size, mode="bilinear", align_corners=False)[0]

    def class_probs(self, image, size):
        cls, masks, inputs = self._queries(image)
        masks = self._resize_masks(masks, inputs, size)
        probs = self.torch.einsum("qk,qhw->khw", cls[:, :-1], masks)  # drop the "no object" column
        probs = probs / probs.sum(0, keepdim=True).clamp(min=1e-6)
        return probs.float().cpu().numpy()

    def __call__(self, image, size):
        return probs_to_label(self.class_probs(image, size))

    def instances(self, image, size, lut, threshold=0.8, overlap=0.8):
        """Object segments of one image (panoptic model): class * 256 + segment number, 0 = none.
        lut maps the model's classes to the scene's classes, IGNORE for the ones
        that are not split into objects.

        Same rules as the panoptic post-processing of Mask2Former: confident
        queries compete for pixels, and a segment is kept if it holds on to
        most of its own mask.
        """
        cls, masks, inputs = self._queries(image)
        scores, labels = cls.max(-1)
        keep = (labels < cls.shape[1] - 1) & (scores > threshold)
        out = np.zeros(size, np.uint16)
        if not keep.any():
            return out
        scores, labels = scores[keep], labels[keep].cpu().numpy()
        masks = self._resize_masks(masks[:, keep], inputs, size)
        owner = (scores[:, None, None] * masks).argmax(0)
        full = masks >= 0.5
        owner, full = owner.cpu().numpy(), full.cpu().numpy()
        k = 0
        for q, label in enumerate(labels):
            c = int(lut[label])
            if c == IGNORE or k == 255:
                continue
            mine = (owner == q) & full[q]
            area = mine.sum()
            if area == 0 or area < overlap * full[q].sum():
                continue
            k += 1
            out[mine] = c * 256 + k
        return out


def segment_scene(scene, segmenter, step=1, overwrite=False, progress=None):
    seg_dir = scene.root / "seg"
    conf_dir = scene.root / "seg_conf"
    seg_dir.mkdir(exist_ok=True)
    conf_dir.mkdir(exist_ok=True)
    if overwrite:
        for f in [*seg_dir.glob("*.png"), *conf_dir.glob("*.png")]:
            f.unlink()
    ids = scene.frame_ids[::step]
    if progress:
        ids = progress(ids)
    for fid in ids:
        if not overwrite and (seg_dir / f"{fid}.png").exists():
            continue
        image = Image.open(scene.color_path(fid)).convert("RGB")
        label, conf = segmenter(image, (scene.height, scene.width))
        Image.fromarray(label).save(seg_dir / f"{fid}.png")
        Image.fromarray((conf * 255).clip(0, 255).astype(np.uint8)).save(conf_dir / f"{fid}.png")
    # written last, so an interrupted run is redone from the start next time
    write_classes(seg_dir, segmenter.classes)


def instance_scene(scene, segmenter, step=1, overwrite=False, progress=None):
    inst_dir = scene.root / "inst"
    inst_dir.mkdir(exist_ok=True)
    if overwrite:
        for f in inst_dir.glob("*.png"):
            f.unlink()
    # masks use the class numbers of seg/, the panoptic model may list its classes differently
    names = [short_name(n) for n in scene.classes]
    objects = object_classes(scene.classes)
    lut = np.full(len(segmenter.classes), IGNORE, np.uint8)
    for i, name in enumerate(segmenter.classes):
        if name in names and objects[names.index(name)]:
            lut[i] = names.index(name)
    ids = scene.frame_ids[::step]
    if progress:
        ids = progress(ids)
    for fid in ids:
        if not overwrite and (inst_dir / f"{fid}.png").exists():
            continue
        image = Image.open(scene.color_path(fid)).convert("RGB")
        Image.fromarray(segmenter.instances(image, (scene.height, scene.width), lut)).save(inst_dir / f"{fid}.png")
    write_classes(inst_dir, scene.classes)
