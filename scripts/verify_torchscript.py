"""Verify TorchScript serialization under the patched PyTorch runtime."""
import json
import numpy as np
import torch

torch.set_num_threads(1)
gold = np.load("migration-output/legacy_golden.npz")
inputs = torch.from_numpy(gold["inputs"])
expected = gold["logits"]

model = torch.jit.load("migration-output/forest_fire_model.ts", map_location="cpu")
model.eval()
with torch.no_grad():
    actual = model(inputs).cpu().numpy()

if actual.shape != expected.shape:
    raise SystemExit(f"Output shape changed: {actual.shape} != {expected.shape}")

max_abs = float(np.max(np.abs(actual - expected)))
if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
    raise SystemExit(f"Logit parity failed; max absolute difference={max_abs}")

metadata = json.load(open("migration-output/model_metadata.json", encoding="utf-8"))
if metadata.get("classes") != ["Fire", "No_Fire"]:
    print("Review class order from model:", metadata.get("classes"))
print(f"TorchScript parity passed; max absolute logit difference={max_abs:.8g}")
