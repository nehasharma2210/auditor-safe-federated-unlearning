import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from models.cnn import get_model
from unlearning.federaser import HistoricalUpdates

import yaml

config_path = PROJECT_ROOT / "config" / "config.yaml"
with config_path.open("r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

device = "cpu"

# Load original trained model
original_path = PROJECT_ROOT / config["model_save_dir"] / "global_model_final.pt"
original_sd = torch.load(original_path, map_location=device, weights_only=True)

# Recreate initial model weights
set_seed(int(config["seed"]))
initial_model = get_model(num_classes=int(config.get("num_classes", 10)))
initial_sd = initial_model.state_dict()

# Load historical updates
history_path = PROJECT_ROOT / config["historical_updates_path"]
history = HistoricalUpdates.load_from_disk(history_path)

client_ids = history.all_client_ids()
print("Clients:", client_ids)
print("Rounds:", history.num_rounds())

# Check initial weights
initial_max_diff = max(
    (initial_sd[k].float() - original_sd[k].float()).abs().max().item()
    for k in initial_sd
    if initial_sd[k].dtype.is_floating_point
)
print(f"Initial model vs final model max difference: {initial_max_diff:.6f}")

# Reconstruct using all clients, alpha=1
current = {
    k: v.float().clone()
    for k, v in initial_sd.items()
}

for round_idx in range(1, history.num_rounds() + 1):
    round_agg = {
        k: torch.zeros_like(v)
        for k, v in current.items()
    }

    total_samples = sum(5000 for _ in client_ids)

    for cid in client_ids:
        weight = 5000 / total_samples
        delta = history.get_updates(cid)[round_idx]

        for key, tensor in delta.items():
            round_agg[key] += tensor.float() * weight

    for key in current:
        current[key] += round_agg[key]

# Compare reconstructed model with original model
squared_diff = 0.0
squared_original = 0.0
max_diff = 0.0

for key in current:
    if original_sd[key].dtype.is_floating_point:
        diff = current[key] - original_sd[key].float()
        squared_diff += torch.sum(diff ** 2).item()
        squared_original += torch.sum(original_sd[key].float() ** 2).item()
        max_diff = max(max_diff, diff.abs().max().item())

relative_error = (squared_diff / squared_original) ** 0.5

print("\n========== RECONSTRUCTION CHECK ==========")
print(f"Relative L2 error: {relative_error:.8f}")
print(f"Maximum absolute difference: {max_diff:.8f}")
print("=========================================")
