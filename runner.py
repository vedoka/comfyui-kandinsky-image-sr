"""Runs in the separate Kandinsky venv, not in ComfyUI's.

Usage: python runner.py <job.json>
job.json: {"inputs": [...png paths], "outputs": [...png paths], "upscale_factor": 2|4, "one_step_t": float|null}
"""
import json
import sys

try:
    # Use the OS certificate store, so downloads work behind antivirus or proxy TLS inspection.
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import torch
from PIL import Image
from kandinsky_image_sr import KandinskyImageSRPipeline


def main(job_path):
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)

    pipe = KandinskyImageSRPipeline.from_pretrained(
        "kandinskylab/Kandinsky-ImageSR-2.0", dtype=torch.bfloat16
    ).to("cuda")

    kwargs = {"upscale_factor": int(job["upscale_factor"])}
    if job.get("one_step_t"):
        kwargs["one_step_t"] = float(job["one_step_t"])

    for src, dst in zip(job["inputs"], job["outputs"]):
        # README example passes a path; keep to that.
        result = pipe(src, **kwargs)
        img = result.images[0]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img.convert("RGB").save(dst)
        print(f"done {dst}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
