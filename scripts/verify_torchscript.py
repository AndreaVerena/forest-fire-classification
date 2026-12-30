"""Verify TorchScript tensor parity and same-image prediction parity."""
import json
import numpy as np
import torch

torch.set_num_threads(1)
model = torch.jit.load("migration-output/forest_fire_model.ts", map_location="cpu")
model.eval()

# Generic deterministic tensor parity.
gold = np.load("migration-output/legacy_golden.npz")
with torch.no_grad():
    actual = model(torch.from_numpy(gold["inputs"])).cpu().numpy()
expected = gold["logits"]
if actual.shape != expected.shape:
    raise SystemExit(f"Output shape changed: {actual.shape} != {expected.shape}")
max_abs = float(np.max(np.abs(actual - expected)))
if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
    raise SystemExit(f"Logit parity failed; max absolute difference={max_abs}")

# Same real README image and the exact fastai-preprocessed tensor.
image = np.load("migration-output/image_golden.npz")
with torch.no_grad():
    logits = model(torch.from_numpy(image["input"])).cpu()
    probabilities = torch.softmax(logits, dim=1).numpy().reshape(-1)
legacy_probabilities = image["probabilities"].reshape(-1)
classes = json.load(open("migration-output/model_metadata.json", encoding="utf-8"))["classes"]
new_index = int(np.argmax(probabilities))
old_index = int(image["predicted_index"])
if new_index != old_index:
    raise SystemExit(
        f"Image class mismatch: legacy={classes[old_index]} converted={classes[new_index]}"
    )
if not np.allclose(probabilities, legacy_probabilities, rtol=1e-4, atol=1e-5):
    raise SystemExit(
        "Image probability mismatch: "
        f"legacy={legacy_probabilities.tolist()} converted={probabilities.tolist()}"
    )

baseline = json.load(open("migration-output/image_baseline.json", encoding="utf-8"))
print("Same-image prediction parity PASSED")
print("Image:", baseline["image_url"])
print("Class:", classes[old_index])
print("Legacy probabilities:", legacy_probabilities.tolist())
print("TorchScript probabilities:", probabilities.tolist())
print("Max generic logit difference:", max_abs)
