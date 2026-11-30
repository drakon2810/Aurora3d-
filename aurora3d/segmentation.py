from pathlib import Path

import numpy as np
from PIL import Image

from aurora3d.labels import IGNORE, NUM_CLASSES, SCANNET20, STUFF_CLASSES, ade20k_to_scannet20_lut

MODELS = {
    "tiny": "facebook/mask2former-swin-tiny-ade-semantic",
    "large": "facebook/mask2former-swin-large-ade-semantic",
    "panoptic": "facebook/mask2former-swin-large-ade-panoptic",
}


def ade_probs_to_scannet(probs, lut):
    """(K, H, W) ADE class probabilities -> ScanNet20 label map and confidence.

    Probabilities of all ADE classes that map to the same ScanNet class are
    summed; classes outside ScanNet20 go into an extra "other" bucket, and
    pixels where that bucket wins become IGNORE.
    """
    k, h, w = probs.shape
    target = np.where(lut[:k] == IGNORE, NUM_CLASSES, lut[:k]).astype(np.int64)
    merged = np.zeros((NUM_CLASSES + 1, h * w), dtype=np.float32)
    np.add.at(merged, target, probs.reshape(k, -1))
    label = merged.argmax(0)
    conf = merged.max(0)
    label = np.where(label == NUM_CLASSES, IGNORE, label).astype(np.uint8)
    return label.reshape(h, w), conf.reshape(h, w)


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
        self.lut = ade20k_to_scannet20_lut(self.model.config.id2label)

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
        return ade_probs_to_scannet(self.class_probs(image, size), self.lut)

    def instances(self, image, size, threshold=0.8, overlap=0.8):
        """Object segments of one image (panoptic model): class * 1000 + segment number, 0 = none.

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
            c = int(self.lut[label])
            if c == IGNORE or SCANNET20[c] in STUFF_CLASSES:
                continue
            mine = (owner == q) & full[q]
            area = mine.sum()
            if area == 0 or area < overlap * full[q].sum():
                continue
            k += 1
            out[mine] = c * 1000 + k
        return out


def segment_scene(scene, segmenter, step=1, overwrite=False, progress=None):
    seg_dir = scene.root / "seg"
    conf_dir = scene.root / "seg_conf"
    seg_dir.mkdir(exist_ok=True)
    conf_dir.mkdir(exist_ok=True)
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


def instance_scene(scene, segmenter, step=1, overwrite=False, progress=None):
    inst_dir = scene.root / "inst"
    inst_dir.mkdir(exist_ok=True)
    ids = scene.frame_ids[::step]
    if progress:
        ids = progress(ids)
    for fid in ids:
        if not overwrite and (inst_dir / f"{fid}.png").exists():
            continue
        image = Image.open(scene.color_path(fid)).convert("RGB")
        Image.fromarray(segmenter.instances(image, (scene.height, scene.width))).save(inst_dir / f"{fid}.png")
