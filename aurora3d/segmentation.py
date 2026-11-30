from pathlib import Path

import numpy as np
from PIL import Image

from aurora3d.labels import IGNORE, NUM_CLASSES, ade20k_to_scannet20_lut

MODELS = {
    "tiny": "facebook/mask2former-swin-tiny-ade-semantic",
    "large": "facebook/mask2former-swin-large-ade-semantic",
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
        # the large model is much better but too slow without an NVIDIA GPU
        model_name = model_name or ("large" if self.device == "cuda" else "tiny")
        model_name = MODELS.get(model_name, model_name)
        self.model_name = model_name
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(self.device).eval()
        self.lut = ade20k_to_scannet20_lut(self.model.config.id2label)

    def class_probs(self, image, size):
        torch = self.torch
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        cls = out.class_queries_logits.softmax(-1)[0, :, :-1]  # drop the "no object" column
        masks = out.masks_queries_logits.sigmoid()
        interp = torch.nn.functional.interpolate
        masks = interp(masks, size=inputs["pixel_values"].shape[-2:], mode="bilinear", align_corners=False)
        # the processor pads to a multiple of 32, cut the padding before resizing back
        valid = inputs["pixel_mask"][0].bool()
        vh, vw = int(valid.any(1).sum()), int(valid.any(0).sum())
        masks = interp(masks[..., :vh, :vw], size=size, mode="bilinear", align_corners=False)[0]
        probs = torch.einsum("qk,qhw->khw", cls, masks)
        probs = probs / probs.sum(0, keepdim=True).clamp(min=1e-6)
        return probs.float().cpu().numpy()

    def __call__(self, image, size):
        return ade_probs_to_scannet(self.class_probs(image, size), self.lut)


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
