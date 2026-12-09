"""Sharper depth for iPhone scans with Prompt Depth Anything (Lin et al., CVPR 2025).

The network looks at the colour image and takes the coarse 256x192 LiDAR depth as a
prompt, so the result keeps the metric scale of the LiDAR but has the edges of the
image. It returns depth for every pixel, also where the LiDAR saw nothing, so
those parts are guesses.
https://github.com/DepthAnything/PromptDA, weights under Apache-2.0.
"""

import numpy as np
from PIL import Image

from aurora3d.segmentation import pick_device

MODELS = {
    "small": "depth-anything/prompt-depth-anything-vits-hf",
    "large": "depth-anything/prompt-depth-anything-vitl-hf",
}


class DepthRefiner:
    def __init__(self, model="small", device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or pick_device()
        self.model_name = MODELS.get(model, model)
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_name).to(self.device).eval()

    def __call__(self, color, lidar_mm):
        """color: (H, W, 3) uint8, lidar_mm: (h, w) LiDAR depth in mm -> (H, W) depth in m."""
        inputs = self.processor(images=color, prompt_depth=lidar_mm.astype(np.float32), return_tensors="pt")
        inputs = inputs.to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        depth = self.processor.post_process_depth_estimation(out, target_sizes=[color.shape[:2]])[0]
        return depth["predicted_depth"].float().cpu().numpy()


def refine_scene(scene, refiner, folder="depth_refined", overwrite=False, progress=None):
    """Writes refined depth (uint16 mm, same size as depth/) for every frame of the scene.
    Frames that are already there are kept unless overwrite is set or the model changed."""
    out = scene.root / folder
    out.mkdir(exist_ok=True)
    stamp = out / "model.txt"
    if stamp.exists() and stamp.read_text().strip() != refiner.model_name:
        overwrite = True
    stamp.unlink(missing_ok=True)
    todo = [fid for fid in scene.frame_ids if overwrite or not (out / f"{fid}.png").exists()]
    if progress:
        todo = progress(todo)
    for fid in todo:
        color = np.asarray(Image.open(scene.color_path(fid)).convert("RGB"))
        lidar = np.asarray(Image.open(scene.root / "lidar" / f"{fid}.png"))
        depth = refiner(color, lidar)
        if depth.shape != (scene.height, scene.width):
            depth = np.asarray(Image.fromarray(depth).resize((scene.width, scene.height), Image.BILINEAR))
        mm = np.clip(np.round(depth * 1000.0), 0, 65535).astype(np.uint16)
        Image.fromarray(mm).save(out / f"{fid}.png")
    stamp.write_text(refiner.model_name + "\n")
    return len(todo)
