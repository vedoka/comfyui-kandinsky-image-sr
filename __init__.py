"""Kandinsky Image SR 2.0 for ComfyUI.

The model needs diffusers>=0.41, transformers>=5.20 and huggingface-hub>=1.32, which clash with
ComfyUI's own environment. So it runs in its own venv as a subprocess, after ComfyUI frees its
VRAM. The venv is `venv/` inside this folder (made by install.bat / install.sh), or the Python
named by the KANDINSKY_SR_PYTHON environment variable.
"""
import json
import os
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "runner.py")
_DEFAULT_PY = (
    os.path.join(HERE, "venv", "Scripts", "python.exe")
    if os.name == "nt"
    else os.path.join(HERE, "venv", "bin", "python")
)
PYTHON = os.environ.get("KANDINSKY_SR_PYTHON", _DEFAULT_PY)


class KandinskyImageSR:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "upscale_factor": (["4", "2"],),
                "one_step_t": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 0.4, "step": 0.001,
                    "tooltip": "0 = model default (x2: 0.15, x4: 0.244). Supported: x2 0.07-0.30, x4 0.17-0.38",
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "image/upscaling"

    def upscale(self, image, upscale_factor, one_step_t):
        if not os.path.isfile(PYTHON):
            raise RuntimeError(
                f"Kandinsky SR venv not found: {PYTHON}. Run install.bat (Windows) or "
                "install.sh (Linux) in this node's folder, or set KANDINSKY_SR_PYTHON."
            )

        # Free ComfyUI's models so the 5B model fits in VRAM.
        mm.unload_all_models()
        mm.soft_empty_cache()

        with tempfile.TemporaryDirectory(prefix="kandinsky_sr_") as tmp:
            inputs, outputs = [], []
            for i, img in enumerate(image):  # [B,H,W,C] float 0..1
                arr = (img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                src = os.path.join(tmp, f"in_{i}.png")
                Image.fromarray(arr).save(src)
                inputs.append(src)
                outputs.append(os.path.join(tmp, f"out_{i}.png"))

            job = os.path.join(tmp, "job.json")
            with open(job, "w", encoding="utf-8") as f:
                json.dump({
                    "inputs": inputs,
                    "outputs": outputs,
                    "upscale_factor": int(upscale_factor),
                    "one_step_t": one_step_t if one_step_t > 0 else None,
                }, f)

            proc = subprocess.run([PYTHON, RUNNER, job], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Kandinsky SR failed:\n{proc.stderr[-4000:]}")

            results = [
                torch.from_numpy(np.array(Image.open(p).convert("RGB")).astype(np.float32) / 255.0)
                for p in outputs
            ]
        return (torch.stack(results),)


NODE_CLASS_MAPPINGS = {"KandinskyImageSR": KandinskyImageSR}
NODE_DISPLAY_NAME_MAPPINGS = {"KandinskyImageSR": "Kandinsky Image SR 2.0"}
