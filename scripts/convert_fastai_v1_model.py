"""Convert the trusted fastai v1 export to TorchScript on an isolated runner.

This deliberately loads models/export.pkl only inside the short-lived GitHub-hosted
runner. Never use this script with an untrusted pickle.
"""
import json
from pathlib import Path

import numpy as np
import torch
from fastai.vision import load_learner

MODEL_DIR = Path("models")
OUT_DIR = Path("migration-output")
OUT_DIR.mkdir(exist_ok=True)

torch.set_num_threads(1)
learn = load_learner(MODEL_DIR, cpu=True)
learn.model.eval()

# Trace the trained fastai model (including its classifier head). This preserves
# the learned parameters and model graph; preprocessing remains a separate concern.
example = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
with torch.no_grad():
    traced = torch.jit.trace(learn.model.cpu().eval(), example, strict=False)
    traced.save(str(OUT_DIR / "forest_fire_model.ts"))

# Save golden logits for deterministic tensors so the modern runtime can verify
# that the serialized model produces the same raw network outputs.
rng = np.random.RandomState(2026)
inputs = rng.standard_normal((4, 3, 224, 224)).astype("float32")
with torch.no_grad():
    logits = learn.model(torch.from_numpy(inputs)).cpu().numpy()
np.savez(OUT_DIR / "legacy_golden.npz", inputs=inputs, logits=logits)

classes = list(learn.data.classes)
(OUT_DIR / "model_metadata.json").write_text(
    json.dumps(
        {
            "classes": classes,
            "architecture": "fastai-v1 cnn_learner with ResNet34 backbone",
            "input_shape": [1, 3, 224, 224],
            "input_dtype": "float32",
            "note": "Raw model only. Reproduce fastai v1 validation preprocessing before production use.",
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print("Converted model; classes:", classes)
