import torch
from pathlib import Path

# IMPORTANT:
# Import your model class exactly like in training notebook
from app.inference import InferencePipeline

# Path to huge training checkpoint
checkpoint_path = Path(
    "clip_gpt2_model_checkpoints/clip_gpt2/best_model.pt"
)

# Output lightweight checkpoint
output_path = Path(
    "clip_gpt2_model_checkpoints/clip_gpt2/best_model_inference.pt"
)

print("Loading training checkpoint...")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

print("\nCheckpoint keys:")
print(checkpoint.keys())

# Extract ONLY model weights
model_state_dict = checkpoint["model_state_dict"]

print("\nSaving lightweight inference checkpoint...")

torch.save(
    model_state_dict,
    output_path
)

print(f"\nSaved inference checkpoint to:\n{output_path}")