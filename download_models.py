"""Download RealVisXL V5.0 Lightning (SDXL fp16, ~6.5 GB) for Vulkan GPU rendering."""
from pathlib import Path
from huggingface_hub import hf_hub_download

target_dir = Path(__file__).parent / "models" / "realvisxl_v5_lightning"
target_file = target_dir / "RealVisXL_V5.0_Lightning_fp16.safetensors"

if target_file.exists():
    print(f"RealVisXL V5.0 Lightning already present at {target_file}")
else:
    print("Downloading RealVisXL V5.0 Lightning fp16 (~6.5 GB)...")
    hf_hub_download(
        repo_id="SG161222/RealVisXL_V5.0_Lightning",
        filename="RealVisXL_V5.0_Lightning_fp16.safetensors",
        local_dir=str(target_dir),
    )
    print(f"Done: {target_file}")
