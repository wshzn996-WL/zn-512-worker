FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ZN_VOLUME_DIR=/runpod-volume \
    ZN_LATENTSYNC_DIR=/app/LatentSync \
    HF_HUB_OFFLINE=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libgl1 libglib2.0-0 curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone official LatentSync 1.6 source
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /app/LatentSync

# Install proven Python 3.11 Linux deps via uv (verified zero-conflict resolution for LatentSync 1.6 + IndexTTS-2.5)
RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache \
    runpod==1.7.7 \
    diffusers==0.32.2 \
    transformers==4.52.1 \
    tokenizers==0.21.0 \
    accelerate==1.8.1 \
    "huggingface-hub>=0.30.2" \
    "safetensors>=0.5.2" \
    "omegaconf>=2.3.0" \
    "einops>=0.8.1" \
    DeepCache==0.1.1 \
    onnxruntime-gpu==1.21.0 \
    opencv-python-headless \
    decord==0.6.0 \
    matplotlib \
    scikit-image \
    soundfile \
    "librosa>=0.11.0" \
    "numba>=0.60.0" \
    imageio \
    imageio-ffmpeg \
    ffmpeg-python==0.2.0 \
    scipy \
    kornia==0.7.3 \
    av \
    python-speech-features==0.6 \
    cn2an \
    jieba==0.42.1 \
    json5 \
    munch==4.0.0 \
    "sentencepiece>=0.2.1" \
    descript-audiotools==0.7.2 \
    g2p-en==2.1.0 \
    textstat \
    "wetext>=0.2.0" \
    modelscope \
    fugashi \
    unidic-lite \
    pandas \
    tqdm

RUN python3 -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', quiet=True); nltk.download('cmudict', quiet=True)" || true

# Pre-download lightweight base models (~600MB: sd-vae-ft-mse + whisper/tiny + buffalo_l ONNX)
# Kept BEFORE COPY of worker scripts so future handler.py edits rebuild in ~15 seconds!
RUN python3 - <<'PY'
import os, zipfile, urllib.request
from huggingface_hub import snapshot_download, hf_hub_download

ckpt = "/app/LatentSync/checkpoints"
os.makedirs(os.path.join(ckpt, "whisper"), exist_ok=True)
buffalo = os.path.join(ckpt, "auxiliary", "models", "buffalo_l")
os.makedirs(buffalo, exist_ok=True)

snapshot_download(repo_id="stabilityai/sd-vae-ft-mse", local_dir=os.path.join(ckpt, "sd-vae-ft-mse"))
hf_hub_download(repo_id="ByteDance/LatentSync-1.6", filename="whisper/tiny.pt", local_dir=ckpt)

zip_path = "/tmp/buffalo_l.zip"
urllib.request.urlretrieve("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", zip_path)
with zipfile.ZipFile(zip_path) as zf:
    for member in zf.namelist():
        bn = os.path.basename(member)
        if bn in ("det_10g.onnx", "2d106det.onnx"):
            with zf.open(member) as src, open(os.path.join(buffalo, bn), "wb") as dst:
                dst.write(src.read())
os.remove(zip_path)
assert os.path.isfile(os.path.join(buffalo, "det_10g.onnx")), "det_10g.onnx missing"
assert os.path.isfile(os.path.join(buffalo, "2d106det.onnx")), "2d106det.onnx missing"
print("Baked base checkpoints successfully!")
PY

# Replace insightface detector with our verified pure-ONNX SCRFD + 2D-106 detector
COPY face_detector_onnx.py /app/LatentSync/latentsync/utils/face_detector.py
COPY precompute_landmarks.py /app/precompute_landmarks.py
COPY handler.py /app/handler.py

# Patch image_processor.py (cached landmark lookup) & lipsync_pipeline.py (fast crisp 1080P crf=22 +faststart output)
RUN python3 - <<'PY'
import re
p = "/app/LatentSync/latentsync/utils/image_processor.py"
s = open(p, "r", encoding="utf-8").read()
if "get_landmarks3" not in s:
    s = re.sub(
        r"([ \t]+)bbox, landmark_2d_106 = self\.face_detector\(image\)\n(.*?landmarks3 = np\.round\(\[pt_left_eye, pt_right_eye, pt_nose\]\))",
        lambda m: (
            f'{m.group(1)}landmarks3 = self.face_detector.get_landmarks3(image) if hasattr(self.face_detector, "get_landmarks3") else None\n'
            f'{m.group(1)}if landmarks3 is None:\n'
            + "\n".join("    " + line for line in m.group(0).splitlines())
        ),
        s,
        count=1,
        flags=re.S,
    )
    open(p, "w", encoding="utf-8").write(s)

lp = "/app/LatentSync/latentsync/pipelines/lipsync_pipeline.py"
ls = open(lp, "r", encoding="utf-8").read()
if "-crf 18" in ls:
    ls = ls.replace(
        "-c:v libx264 -crf 18 -c:a aac -q:v 0 -q:a 0",
        "-c:v libx264 -crf 22 -preset veryfast -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart",
    )
    open(lp, "w", encoding="utf-8").write(ls)
    print("Patched lipsync_pipeline.py to crisp faststart crf=22!")
PY

# Build-time import verification for BOTH LatentSync 1.6 AND IndexTTS-2.5
RUN python3 - <<'PY'
import sys
sys.path.insert(0, "/app/LatentSync")
import runpod, onnxruntime, cv2, av, decord, kornia, soundfile, librosa, skimage
import torchaudio, cn2an, jieba, json5, munch, safetensors, sentencepiece, wetext, modelscope
from wetext import Normalizer
from diffusers import AutoencoderKL, DDIMScheduler
from DeepCache import DeepCacheSDHelper
from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from latentsync.whisper.audio2feature import Audio2Feature
print("ALL_LATENTSYNC_AND_INDEXTTS_IMPORTS_VERIFIED_OK")
PY

CMD ["python3", "-u", "/app/handler.py"]
