# ComfyUI Kandinsky Image SR 2.0

A ComfyUI node for [Kandinsky Image SR 2.0](https://github.com/kandinskylab/kandinsky-image-sr), the x2 and x4
super-resolution model from Kandinsky Lab
([weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)).

## Examples

Bicubic on the left, this node on the right, same crop. Run on an RTX 5080 with the default `one_step_t`.

**x4, 512 px portrait to 2048 px (29 s, load included)**

![Portrait upscaled x4](assets/example_face_x4.jpg)

**x2, 1503 x 2000 photo to 3006 x 4000 (33 s, load included)**

![Motorcycle photo upscaled x2](assets/example_moto_x2.jpg)

**x4, blurred synthetic test card.** Lines come back clean, but the blurred text is rebuilt with wrong letters
("Kandinaky", "teat").

![Synthetic test upscaled x4](assets/example_synthetic_x4.jpg)

## Why a separate venv

The model needs `diffusers>=0.41`, `transformers>=5.20`, `huggingface-hub>=1.32` and `safetensors>=0.8`. Most
ComfyUI installs ship older versions that other nodes depend on, so upgrading them in place can break those
nodes. This node keeps the model in its own `venv/` inside the node folder and calls it as a subprocess. Nothing
in ComfyUI's environment changes.

Before each run the node unloads ComfyUI's models and clears the cache, so the model has the GPU to itself.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/vedoka/comfyui-kandinsky-image-sr
cd comfyui-kandinsky-image-sr
install.bat        # Windows
./install.sh       # Linux
```

Then restart ComfyUI. The first run downloads the weights from Hugging Face.

Options for the install script:

- `PYTHON`: base interpreter, Python 3.10 or newer (default `python` / `python3`).
- `TORCH_INDEX`: the PyTorch wheel index (default `https://download.pytorch.org/whl/cu128`, which RTX 50
  series cards need).

To use a Python you set up yourself, point `KANDINSKY_SR_PYTHON` at it before starting ComfyUI.

## Node

**Kandinsky Image SR 2.0** in `image/upscaling`.

| Input | Meaning |
|-------|---------|
| `image` | One image or a batch |
| `upscale_factor` | `2` or `4` |
| `one_step_t` | `0` keeps the model default (x2: 0.15, x4: 0.244). Supported range: x2 0.07 to 0.30, x4 0.17 to 0.38. Higher adds more detail. |

## Limits

- The model has about 5B parameters and runs in bfloat16. Tested on an RTX 5080 (16 GB).
- Each run loads the model again in a fresh process, which adds load time. On the RTX 5080 a batch of two
  512 px images at x2 took about 30 s, load included. Batch images into one run where you can.
- Text too blurry to read in the source comes back sharp but can be wrong letters. Check signs and captions.
- Only x2 and x4.

## License

This node is MIT. Kandinsky Image SR 2.0 is MIT; its VAE comes from FLUX.1-schnell (Apache 2.0).
