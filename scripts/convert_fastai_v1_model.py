"""Convert the trusted fastai v1 export and capture a real-image baseline.

This deliberately loads models/export.pkl only inside the short-lived GitHub-hosted
runner. Never use this script with an untrusted pickle.
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from fastai.vision import load_learner, open_image

MODEL_DIR = Path("models")
OUT_DIR = Path("migration-output")
OUT_DIR.mkdir(exist_ok=True)
TEST_IMAGE_URL = "https://ak.picdn.net/shutterstock/videos/32633209/thumb/1.jpg"
TEST_IMAGE = OUT_DIR / "readme-example.jpg"

torch.set_num_threads(1)
learn = load_learner(MODEL_DIR, cpu=True)
learn.model.eval()

# Trace the trained fastai model (including its classifier head).
example = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
with torch.no_grad():
    traced = torch.jit.trace(learn.model.cpu().eval(), example, strict=False)
    traced.save(str(OUT_DIR / "forest_fire_model.ts"))

# Existing README example image: run the original fastai prediction path, then
# persist its fully preprocessed input tensor and probabilities for modern-runtime
# comparison. This checks the same pixels and preprocessing on both runtimes.
request = urllib.request.Request(TEST_IMAGE_URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(request, timeout=30) as response:
    image_bytes = response.read()
if not image_bytes:
    raise RuntimeError("Test image download returned an empty file")
TEST_IMAGE.write_bytes(image_bytes)

img = open_image(str(TEST_IMAGE))
legacy_class, legacy_index, legacy_probs = learn.predict(img)
processed = learn.data.one_item(img)[0].detach().cpu()
if processed.ndim == 3:
    processed = processed.unsqueeze(0)
np.savez(
    OUT_DIR / "image_golden.npz",
    input=processed.numpy().astype("float32"),
    probabilities=legacy_probs.detach().cpu().numpy(),
    predicted_index=np.array(int(legacy_index)),
)
(OUT_DIR / "image_baseline.json").write_text(
    json.dumps({
        "image_url": TEST_IMAGE_URL,
        "predicted_class": str(legacy_class),
        "predicted_index": int(legacy_index),
        "probabilities": [float(x) for x in legacy_probs],
        "classes": list(learn.data.classes),
    }, indent=2) + "\n",
    encoding="utf-8",
)

# Retain deterministic tensor parity as an additional serialization check.
rng = np.random.RandomState(2026)
inputs = rng.standard_normal((4, 3, 224, 224)).astype("float32")
with torch.no_grad():
    logits = learn.model(torch.from_numpy(inputs)).cpu().numpy()
np.savez(OUT_DIR / "legacy_golden.npz", inputs=inputs, logits=logits)

classes = list(learn.data.classes)
(OUT_DIR / "model_metadata.json").write_text(
    json.dumps({
        "classes": classes,
        "architecture": "fastai-v1 cnn_learner with ResNet34 backbone",
        "input_shape": [1, 3, 224, 224],
        "input_dtype": "float32",
        "note": "Image parity test uses fastai v1 one_item preprocessing.",
    }, indent=2) + "\n",
    encoding="utf-8",
)
print("Legacy image prediction:", str(legacy_class), "probabilities:", legacy_probs)
