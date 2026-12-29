#!/usr/bin/env bash
# Run ONCE inside a temporary cheap RunPod Pod mounted with your Network Volume (/runpod-volume)
set -euo pipefail

VOL="${ZN_VOLUME_DIR:-/runpod-volume}"
mkdir -p "$VOL/avatars" "$VOL/checkpoints/whisper" "$VOL/checkpoints/auxiliary/models/buffalo_l"

echo "=== 1. Installing huggingface-cli ==="
pip install -q huggingface_hub

echo "=== 2. Downloading LatentSync 1.6 base checkpoints (VAE + Whisper + Base UNet) ==="
python3 - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
import os

vol = os.environ.get("ZN_VOLUME_DIR", "/runpod-volume")
ckpt = os.path.join(vol, "checkpoints")

snapshot_download(
    repo_id="stabilityai/sd-vae-ft-mse",
    local_dir=os.path.join(ckpt, "sd-vae-ft-mse"),
    ignore_patterns=["*.bin", "*.ckpt"] if False else None,
)
hf_hub_download(
    repo_id="ByteDance/LatentSync-1.6",
    filename="whisper/tiny.pt",
    local_dir=ckpt,
)
hf_hub_download(
    repo_id="ByteDance/LatentSync-1.6",
    filename="latentsync_unet.pt",
    local_dir=ckpt,
)
print("LatentSync base checkpoints ready!")
PY

echo "=== 3. Downloading InsightFace buffalo_l ONNX (det_10g.onnx + 2d106det.onnx) ==="
BUFFALO_DIR="$VOL/checkpoints/auxiliary/models/buffalo_l"
if [ ! -f "$BUFFALO_DIR/det_10g.onnx" ] || [ ! -f "$BUFFALO_DIR/2d106det.onnx" ]; then
  curl -L -o /tmp/buffalo_l.zip "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
  python3 -c "import zipfile; z=zipfile.ZipFile('/tmp/buffalo_l.zip'); z.extract('det_10g.onnx', '$BUFFALO_DIR'); z.extract('2d106det.onnx', '$BUFFALO_DIR')"
  rm -f /tmp/buffalo_l.zip
fi

echo "=== DONE! Next upload your trained avatar weights & base video into $VOL/avatars/ ==="
echo "  1) wanglin_ls16_512_finetuned.pt (or wanglin_ls16_512_delta.pt)"
echo "  2) avatar1_25fps.mp4"
echo "Then run: python3 /app/precompute_landmarks.py $VOL/avatars/avatar1_25fps.mp4"
