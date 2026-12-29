FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ZN_VOLUME_DIR=/runpod-volume \
    ZN_LATENTSYNC_DIR=/app/LatentSync

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libgl1 libglib2.0-0 curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone official LatentSync 1.6 source
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /app/LatentSync

# Install Python deps (pure ONNXRuntime GPU + RunPod SDK, zero insightface build needed)
RUN pip install --upgrade pip && \
    pip install \
    runpod==1.7.7 \
    diffusers==0.32.2 \
    transformers==4.48.0 \
    accelerate==0.26.1 \
    huggingface-hub==0.25.2 \
    omegaconf==2.3.0 \
    einops==0.7.0 \
    DeepCache==0.1.1 \
    onnxruntime-gpu==1.20.1 \
    opencv-python-headless==4.10.0.84 \
    soundfile==0.12.1 \
    librosa==0.10.2.post1 \
    imageio==2.36.0 \
    imageio-ffmpeg==0.5.1 \
    scipy==1.14.1 \
    kornia==0.7.3 \
    av==13.1.0 \
    python-speech-features==0.6 \
    tqdm

# Replace insightface detector with our verified pure-ONNX SCRFD + 2D-106 detector
COPY face_detector_onnx.py /app/LatentSync/latentsync/utils/face_detector.py
COPY precompute_landmarks.py /app/precompute_landmarks.py
COPY handler.py /app/handler.py

# Patch image_processor.py cleanly to use verified full-length landmark cache when available
RUN python3 - <<'PY'
p = "/app/LatentSync/latentsync/utils/image_processor.py"
s = open(p, "r", encoding="utf-8").read()
target = """        bbox, landmark_2d_106 = self.face_detector(image)
        if bbox is None:
            raise RuntimeError("Face not detected")

        pt_left_eye = np.mean(landmark_2d_106[[43, 48, 49, 51, 50]], axis=0)  # left eyebrow center
        pt_right_eye = np.mean(landmark_2d_106[101:106], axis=0)  # right eyebrow center
        pt_nose = np.mean(landmark_2d_106[[74, 77, 83, 86]], axis=0)  # nose center

        landmarks3 = np.round([pt_left_eye, pt_right_eye, pt_nose])"""
replacement = """        landmarks3 = self.face_detector.get_landmarks3(image) if hasattr(self.face_detector, "get_landmarks3") else None
        if landmarks3 is None:
            bbox, landmark_2d_106 = self.face_detector(image)
            if bbox is None:
                raise RuntimeError("Face not detected")
            pt_left_eye = np.mean(landmark_2d_106[[43, 48, 49, 51, 50]], axis=0)
            pt_right_eye = np.mean(landmark_2d_106[101:106], axis=0)
            pt_nose = np.mean(landmark_2d_106[[74, 77, 83, 86]], axis=0)
            landmarks3 = np.round([pt_left_eye, pt_right_eye, pt_nose])"""
if "get_landmarks3" not in s:
    if target in s:
        s = s.replace(target, replacement, 1)
    else:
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
# so workers boot fast in ANY global RunPod datacenter with or without a Network Volume!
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
    zf.extract("det_10g.onnx", buffalo)
    zf.extract("2d106det.onnx", buffalo)
os.remove(zip_path)
print("Baked base checkpoints successfully!")
PY

CMD ["python3", "-u", "/app/handler.py"]
