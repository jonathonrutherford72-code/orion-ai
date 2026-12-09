"""Download the local image model (LCM DreamShaper v7) into ./models. Run once via setup.bat."""
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(__file__).parent / "models" / "lcm_dreamshaper_v7"
if (target / "model_index.json").exists() and (target / "unet").exists():
    print(f"Image model already present at {target}")
else:
    print("Downloading image model (~4 GB). This can take a while...")
    snapshot_download(
        "SimianLuo/LCM_Dreamshaper_v7",
        local_dir=str(target),
        ignore_patterns=["safety_checker/*", "*.ckpt", "*.onnx*", "*.msgpack", "*.h5",
                         "*.png", "*.jpg", "*.gif", "LCM_Dreamshaper_v7_4k.safetensors"],
    )
    print(f"Done: {target}")
