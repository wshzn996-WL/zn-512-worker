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

# Install unified Python deps for BOTH LatentSync 1.6 (512px) AND IndexTTS-2.5 (voice cloning)
RUN pip install --upgrade pip && \
    pip install \
    "numpy==1.26.4" \
    runpod==1.7.7 \
    diffusers==0.32.2 \
    transformers==4.52.1 \
    tokenizers==0.21.0 \
    accelerate==1.8.1 \
    huggingface-hub==0.30.2 \
    safetensors==0.5.2 \
    omegaconf==2.3.0 \
    einops==0.8.1 \
    DeepCache==0.1.1 \
    onnxruntime-gpu==1.21.0 \
    opencv-python-headless==4.10.0.84 \
    decord==0.6.0 \
    matplotlib==3.9.2 \
    scikit-image==0.24.0 \
    soundfile==0.12.1 \
    librosa==0.10.2.post1 \
    imageio==2.36.0 \
    imageio-ffmpeg==0.5.1 \
    ffmpeg-python==0.2.0 \
    scipy==1.14.1 \
    kornia==0.8.0 \
    lpips==0.1.4 \
    av==13.1.0 \
    python-speech-features==0.6 \
    cn2an==0.5.22 \
    jieba==0.42.1 \
    json5==0.10.0 \
    munch==4.0.0 \
    sentencepiece>=0.2.1 \
    descript-audiotools==0.7.2 \
    g2p-en==2.1.0 \
    textstat>=0.7.10 \
    wetext>=0.0.9 \
    modelscope==1.27.0 \
    fugashi>=1.2.0 \
    unidic-lite>=1.0.0 \
    pandas==2.2.3 \
    tqdm && \
    python3 -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', quiet=True); nltk.download('cmudict', quiet=True)" || true

# Replace insightface detector with our verified pure-ONNX SCRFD + 2D-106 detector
COPY face_detector_onnx.py /app/LatentSync/latentsync/utils/face_detector.py
COPY precompute_landmarks.py /app/precompute_landmarks.py
COPY handler.py /app/handler.py

# Patch image_processor.py cleanly to use verified full-length landmark cache when available
RUN python3 - <<'PY'
p = "/app/LatentSync/latentsync/utils/image_processor.py"
s = open(p, "r", encoding="utf-8").read()
if "get_landmarks3" not in s:
    import re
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
PY

# Pre-download lightweight base models (~600MB: sd-vae-ft-mse + whisper/tiny + buffalo_l ONNX)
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
