import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "dev"
OUTPUT = ROOT / "outputs" / "baselines"
TELEA_RADIUS = 3
LAMA_SIZE = 512
MODELS = {
    "big_lama": ("big-lama.onnx", 1.0, "https://huggingface.co/gumka/lama-onnx"),
    "lama_manga": ("lama-manga.onnx", 255.0, "https://huggingface.co/mayocream/lama-manga-onnx"),
}


def load_image(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def inpaint_lama(session, image, hole, output_scale):
    height, width = hole.shape
    top, left = (LAMA_SIZE - height) // 2, (LAMA_SIZE - width) // 2
    padding = ((top, LAMA_SIZE - height - top), (left, LAMA_SIZE - width - left))
    # Hide known text before padding so it cannot appear in the reflected border.
    visible = np.where(hole[:, :, None], 0, image)
    padded = np.pad(visible, (*padding, (0, 0)), mode="reflect")
    mask = np.pad(hole, padding)
    output, = session.run(
        None,
        {
            "image": padded.transpose(2, 0, 1)[None].astype(np.float32) / 255,
            "mask": mask[None, None].astype(np.float32),
        },
    )
    fill = output[0, :, top : top + height, left : left + width].transpose(1, 2, 0)
    if not np.isfinite(fill).all():
        raise ValueError("LaMa produced non-finite pixels")
    return np.rint(np.clip(fill * output_scale, 0, 255)).astype(np.uint8)


def masked_metrics(result, clean, hole):
    difference = result[hole].astype(np.float64) - clean[hole]
    mse = float(np.mean(difference**2))
    return {
        "mae": float(np.mean(np.abs(difference))),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
    }


def make_preview(sample_id, clean, mask, results):
    panels = {"Clean": Image.fromarray(clean), "Mask": Image.fromarray(mask)}
    panels.update({name: Image.fromarray(result) for name, result in results.items()})
    width, height = panels["Clean"].size
    preview = Image.new("RGB", (len(panels) * width, height + 24), "white")
    draw = ImageDraw.Draw(preview)
    for index, (label, image) in enumerate(panels.items()):
        x = index * width
        draw.text((x + 6, 5), f"{sample_id}  {label}", fill="black")
        preview.paste(image, (x, 24))
    return preview


def main():
    input_paths = sorted((DEV / "input").glob("*.png"))
    if not input_paths:
        raise SystemExit(f"No dev input PNGs in {DEV / 'input'}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sessions = {}
    model_records = {}
    for name, (filename, scale, source) in MODELS.items():
        path = ROOT / "models" / filename
        if not path.is_file():
            raise SystemExit(f"Missing checkpoint {path}. Source: {source}")
        sessions[name] = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        with path.open("rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
        model_records[name] = {"source": source, "sha256": digest, "output_scale": scale}

    for folder in ("telea", *MODELS, "previews"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

    records = []
    for input_path in input_paths:
        sample_id = input_path.stem
        image = load_image(input_path, "RGB")
        clean = load_image(DEV / "clean" / input_path.name, "RGB")
        mask = load_image(DEV / "mask" / input_path.name, "L")
        hole = mask == 255
        if clean.shape != image.shape or mask.shape != image.shape[:2]:
            raise ValueError(f"{sample_id}: image and mask dimensions differ")
        if not set(np.unique(mask)) == {0, 255} or max(mask.shape) > LAMA_SIZE:
            raise ValueError(f"{sample_id}: expected a nonempty binary mask and image at most 512x512")
        if not np.array_equal(clean[~hole], image[~hole]):
            raise ValueError(f"{sample_id}: input and clean differ outside the mask")

        results = {"input": image, "telea": cv2.inpaint(image, mask, TELEA_RADIUS, cv2.INPAINT_TELEA)}
        for name, session in sessions.items():
            fill = inpaint_lama(session, image, hole, MODELS[name][1])
            results[name] = np.where(hole[:, :, None], fill, image)
        for name, result in results.items():
            if not np.array_equal(result[~hole], image[~hole]):
                raise ValueError(f"{sample_id}: {name} changed pixels outside the mask")
            if name != "input":
                Image.fromarray(result).save(OUTPUT / name / input_path.name)
        make_preview(sample_id, clean, mask, results).save(OUTPUT / "previews" / input_path.name)
        records.append({
            "sample_id": sample_id,
            "mask_pixels": int(hole.sum()),
            "metrics": {name: masked_metrics(result, clean, hole) for name, result in results.items()},
        })
        print(f"Finished {sample_id}", flush=True)

    report = {
        "split": "dev",
        "versions": {"opencv": cv2.__version__, "onnxruntime": ort.__version__},
        "telea_radius_px": TELEA_RADIUS,
        "lama": {"device": "CPU", "canvas_px": LAMA_SIZE, "padding": "centered reflection", "models": model_records},
        "metric_region": "RGB values in [0, 255] at white mask pixels; null PSNR means zero MSE",
        "samples": records,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {OUTPUT}")


if __name__ == "__main__":
    main()
