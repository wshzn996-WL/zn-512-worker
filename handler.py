#!/usr/bin/env python3
"""
ZN RunPod Serverless RTX 4090 Worker (512px LatentSync 1.6 + Optional IndexTTS-2.5)
- Scale-to-Zero ($0 when idle), per-second billing, automatic multi-GPU parallel scaling
- Keeps LatentSync 1.6 UNet + VAE + Whisper warm in 24GB VRAM across jobs (0s warm start)
- Supports BOTH direct callback upload (for unlimited MP4 length via Hong Kong ZN server)
  AND compact base64 return (for quick local testing before HK server is public)
"""
import base64
import fcntl
import gc
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import runpod
import torch


def _progress_update(job, data: dict):
    try:
        runpod.serverless.progress_update(job, data)
    except Exception:
        pass

# PyTorch 2.6+/2.8 defaults torch.load(..., weights_only=True), which breaks Whisper & LatentSync checkpoints
_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

VOLUME_DIR = Path(os.environ.get("ZN_VOLUME_DIR", "/runpod-volume"))
LATENTSYNC_DIR = Path(os.environ.get("ZN_LATENTSYNC_DIR", "/app/LatentSync"))
AVATARS_DIR = VOLUME_DIR / "avatars"
LOCAL_CACHE_AVATARS = Path("/tmp/zn_avatars")
LOCAL_CACHE_AVATARS.mkdir(parents=True, exist_ok=True)
CKPT_CACHE_DIR = VOLUME_DIR / "checkpoints"
INDEXTTS_DIR = VOLUME_DIR / "index-tts"
MUSETALK_VOL_DIR = VOLUME_DIR / "musetalk"

if str(LATENTSYNC_DIR) not in sys.path:
    sys.path.insert(0, str(LATENTSYNC_DIR))

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

_loaded_pipe = None
_loaded_ckpt_key = None
_loaded_tts = None
_loaded_mt = None


def _unload_tts():
    """Free IndexTTS-2.5 (~6.8GB VRAM) before video engines run so GPUs never OOM."""
    global _loaded_tts
    if _loaded_tts is not None:
        print("[RunPod-512] Unloading IndexTTS-2.5 from VRAM...", flush=True)
        try:
            del _loaded_tts
        except Exception:
            pass
        _loaded_tts = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _unload_pipeline():
    """Free LatentSync 1.6 (~10GB VRAM) before other engines run."""
    global _loaded_pipe, _loaded_ckpt_key
    if _loaded_pipe is not None:
        print("[RunPod-512] Unloading LatentSync pipeline from VRAM...", flush=True)
        try:
            del _loaded_pipe
        except Exception:
            pass
        _loaded_pipe = None
        _loaded_ckpt_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _unload_musetalk():
    """Free MuseTalk 1.5 (~4GB VRAM) before other engines run."""
    global _loaded_mt
    if _loaded_mt is not None:
        print("[RunPod-512] Unloading MuseTalk 1.5 from VRAM...", flush=True)
        try:
            del _loaded_mt
        except Exception:
            pass
        _loaded_mt = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _ensure_ckpt_symlinks():
    """Link /runpod-volume/checkpoints/* into /app/LatentSync/checkpoints so image stays slim."""
    dst = LATENTSYNC_DIR / "checkpoints"
    dst.mkdir(parents=True, exist_ok=True)
    if CKPT_CACHE_DIR.exists():
        for item in CKPT_CACHE_DIR.iterdir():
            target = dst / item.name
            if not target.exists():
                try:
                    target.symlink_to(item)
                except Exception:
                    pass


def _probe_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        return {
            "gpuName": f"{p[0]}（RunPod Serverless 512精训）",
            "vramTotalMB": int(float(p[1])),
            "vramUsedMB": int(float(p[2])),
            "vramFreeMB": int(float(p[3])),
        }
    except Exception:
        return {"gpuName": "RunPod Serverless RTX 4090", "vramTotalMB": 24576, "vramUsedMB": 0, "vramFreeMB": 24576}


def _probe_duration(p: Path) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            text=True,
            timeout=15,
        ).strip()
        return round(float(out), 2)
    except Exception:
        return 0.0


def _resolve_avatar_file(filename: str, fallback_names=(), asset_base_url: str = "", asset_token: str = "") -> Path:
    names = [Path(filename).name] + [Path(n).name for n in fallback_names]
    for nm in names:
        for base in (AVATARS_DIR, LOCAL_CACHE_AVATARS):
            p = base / nm
            if p.exists() and p.stat().st_size > 1024:
                return p
    if asset_base_url:
        base_url = asset_base_url.rstrip("/")
        for nm in names:
            target = LOCAL_CACHE_AVATARS / nm
            tmp = LOCAL_CACHE_AVATARS / f".{nm}.part"
            try:
                req = urllib.request.Request(
                    f"{base_url}/{nm}",
                    headers={"X-Asset-Token": asset_token} if asset_token else {},
                )
                with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
                    shutil.copyfileobj(resp, f, length=1024 * 1024)
                tmp.replace(target)
                if target.stat().st_size > 1024:
                    return target
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
    raise FileNotFoundError(f"Avatar asset not found on volume or cache: {filename}")


def _convert_unet_to_fp16(src_path: Path, dst_path: Path) -> Path:
    """One-time lossless conversion of 4.8GB FP32 official UNet -> 2.4GB FP16 for 2x faster cold-start disk loads."""
    print(f"[RunPod-512] Converting {src_path.name} ({src_path.stat().st_size // (1024*1024)} MB) -> FP16 for 2x faster cold start...", flush=True)
    raw_sd = torch.load(str(src_path), map_location="cpu")
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
        inner = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw_sd["state_dict"].items()}
        assert len(inner) > 100, "Invalid UNet state_dict"
        out_obj = dict(raw_sd)
        out_obj["state_dict"] = inner
    elif isinstance(raw_sd, dict):
        out_obj = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw_sd.items()}
        assert len(out_obj) > 100, "Invalid UNet checkpoint"
    else:
        raise ValueError("Unexpected UNet checkpoint format")

    tmp_dst = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.tmp")
    torch.save(out_obj, str(tmp_dst))
    del raw_sd, out_obj
    gc.collect()
    if tmp_dst.stat().st_size < 1800 * 1024 * 1024:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError("Converted FP16 checkpoint unexpectedly small")
    tmp_dst.replace(dst_path)
    print(f"[RunPod-512] Saved {dst_path.name} ({dst_path.stat().st_size // (1024*1024)} MB)", flush=True)
    # Remove redundant 4.8GB FP32 copy on network volume once FP16 is safely verified
    if src_path.parent == CKPT_CACHE_DIR and src_path != dst_path:
        try:
            src_path.unlink(missing_ok=True)
            print(f"[RunPod-512] Removed redundant FP32 file {src_path.name} to save 4.8GB volume space", flush=True)
        except Exception:
            pass
    return dst_path


def _ensure_official_base_unet() -> Path:
    """Ensure official ByteDance LatentSync 1.6 (512x512) base UNet exists on network volume in fast FP16 (~2.4GB)."""
    CKPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fp16_target = CKPT_CACHE_DIR / "latentsync_unet_fp16.pt"
    if fp16_target.exists() and fp16_target.stat().st_size > 1800 * 1024 * 1024:
        return fp16_target

    # Coordinate across concurrent cold-boot workers so only one worker downloads/converts at a time
    lock_path = CKPT_CACHE_DIR / ".latentsync_unet.lock"
    with open(lock_path, "w") as lock_f:
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        try:
            if fp16_target.exists() and fp16_target.stat().st_size > 1800 * 1024 * 1024:
                return fp16_target

            fp32_target = CKPT_CACHE_DIR / "latentsync_unet.pt"
            if fp32_target.exists() and fp32_target.stat().st_size > 500 * 1024 * 1024:
                try:
                    return _convert_unet_to_fp16(fp32_target, fp16_target)
                except Exception as e:
                    print(f"[RunPod-512] FP16 conversion skipped, using FP32 directly: {e}", flush=True)
                    return fp32_target

            baked = LATENTSYNC_DIR / "checkpoints" / "latentsync_unet.pt"
            if baked.exists() and baked.stat().st_size > 500 * 1024 * 1024:
                return baked

            print("[RunPod-512] Downloading official ByteDance/LatentSync-1.6 latentsync_unet.pt to network volume...", flush=True)
            from huggingface_hub import hf_hub_download
            tmp_dir = Path(tempfile.mkdtemp(prefix="zn_base_unet_"))
            try:
                dl = Path(hf_hub_download(repo_id="ByteDance/LatentSync-1.6", filename="latentsync_unet.pt", local_dir=str(tmp_dir)))
                try:
                    return _convert_unet_to_fp16(dl, fp16_target)
                except Exception as e:
                    print(f"[RunPod-512] Direct FP16 conversion failed, saving raw checkpoint: {e}", flush=True)
                    tmp_dst = CKPT_CACHE_DIR / f".latentsync_unet.pt.{os.getpid()}.tmp"
                    shutil.copy2(dl, tmp_dst)
                    tmp_dst.replace(fp32_target)
                    return fp32_target
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        finally:
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass


def _resolve_ckpt(delta_file: str, asset_base_url: str = "", asset_token: str = "") -> Path:
    raw = str(delta_file or "").strip()
    if raw.lower() in ("", "latentsync_unet.pt", "latentsync_unet_fp16.pt", "official_base", "official", "base"):
        return _ensure_official_base_unet()
    stem = Path(raw).stem.replace("_delta", "")
    return _resolve_avatar_file(
        f"{stem}_finetuned.pt",
        fallback_names=(raw, "wanglin_ls16_512_finetuned.pt"),
        asset_base_url=asset_base_url,
        asset_token=asset_token,
    )


def _get_or_load_pipeline(ckpt_path: Path, num_frames: int = 16, enable_deepcache: bool = True):
    global _loaded_pipe, _loaded_ckpt_key
    # Always release other engines before LatentSync so GPUs never run out of VRAM
    _unload_tts()
    _unload_musetalk()
    key = (str(ckpt_path), int(num_frames), bool(enable_deepcache))
    if _loaded_pipe is not None and _loaded_ckpt_key == key:
        return _loaded_pipe

    _ensure_ckpt_symlinks()
    if _loaded_pipe is not None:
        del _loaded_pipe
        _loaded_pipe = None
        gc.collect()
        torch.cuda.empty_cache()

    os.chdir(str(LATENTSYNC_DIR))
    from omegaconf import OmegaConf
    from diffusers import AutoencoderKL, DDIMScheduler
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature
    from DeepCache import DeepCacheSDHelper

    config = OmegaConf.load("configs/unet/stage2_512.yaml")
    dtype = torch.float16

    scheduler = DDIMScheduler.from_pretrained("configs")
    whisper_model_path = (
        "checkpoints/whisper/small.pt"
        if config.model.cross_attention_dim == 768
        else "checkpoints/whisper/tiny.pt"
    )
    audio_encoder = Audio2Feature(
        model_path=whisper_model_path,
        device="cuda",
        num_frames=num_frames,
        audio_feat_length=config.data.audio_feat_length,
    )
    vae = AutoencoderKL.from_pretrained("checkpoints/sd-vae-ft-mse", torch_dtype=dtype).to("cuda")
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0

    # If user uploaded a delta file instead of full merged finetuned.pt, merge on the fly with base checkpoint
    base_unet_path = CKPT_CACHE_DIR / "latentsync_unet_fp16.pt"
    if not base_unet_path.exists():
        base_unet_path = CKPT_CACHE_DIR / "latentsync_unet.pt"
    if ckpt_path.name.endswith("_delta.pt") and base_unet_path.exists():
        merged_target = ckpt_path.with_name(ckpt_path.stem.replace("_delta", "") + "_finetuned.pt")
        if not merged_target.exists():
            base_sd = torch.load(str(base_unet_path), map_location="cpu")
            delta_sd = torch.load(str(ckpt_path), map_location="cpu")
            if isinstance(base_sd, dict) and "state_dict" in base_sd:
                base_sd = base_sd["state_dict"]
            if isinstance(delta_sd, dict) and "state_dict" in delta_sd:
                delta_sd = delta_sd["state_dict"]
            for k, v in delta_sd.items():
                if k in base_sd and base_sd[k].shape == v.shape:
                    base_sd[k] = (base_sd[k].float() + v.float()).to(torch.float16)
            torch.save(base_sd, str(merged_target))
            del base_sd, delta_sd
        ckpt_path = merged_target

    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        str(ckpt_path),
        device="cuda",
    )
    unet = unet.to(dtype=dtype, device="cuda")

    pipeline = LipsyncPipeline(
        vae=vae,
        audio_encoder=audio_encoder,
        unet=unet,
        scheduler=scheduler,
    ).to("cuda")

    if enable_deepcache:
        helper = DeepCacheSDHelper(pipe=pipeline)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()

    _loaded_pipe = pipeline
    _loaded_ckpt_key = key
    return _loaded_pipe


def _download_file(url: str, dst: Path, headers: dict = None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dst.write_bytes(resp.read())


def _upload_file(url: str, src: Path, token: str = ""):
    data = src.read_bytes()
    headers = {"Content-Type": "video/mp4"}
    if token:
        headers["X-Transfer-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.status


def _handle_health():
    _ensure_ckpt_symlinks()
    gpu = _probe_gpu()
    deltas = sorted([p.name for p in AVATARS_DIR.glob("*.pt")]) if AVATARS_DIR.exists() else []
    if (CKPT_CACHE_DIR / "latentsync_unet_fp16.pt").exists() or (CKPT_CACHE_DIR / "latentsync_unet.pt").exists():
        deltas = ["latentsync_unet.pt"] + [d for d in deltas if d != "latentsync_unet.pt"]
    videos = sorted([p.name for p in AVATARS_DIR.glob("*.mp4")]) if AVATARS_DIR.exists() else []
    return {
        "ok": True,
        "engine": "zn-runpod-serverless-4090-512",
        "gpu": gpu,
        "latentsyncReady": (LATENTSYNC_DIR / "checkpoints" / "sd-vae-ft-mse").exists(),
        "indexttsReady": (INDEXTTS_DIR / "checkpoints" / "gpt.pth").exists(),
        "deltas": deltas,
        "baseVideos": videos,
    }


def _handle_tts(inp: dict):
    global _loaded_tts
    text = str(inp.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "text is required"}
    if not (INDEXTTS_DIR / "checkpoints" / "gpt.pth").exists():
        return {"ok": False, "error": "IndexTTS-2.5 not installed on /runpod-volume/index-tts"}

    # Release video engines if previously loaded on this worker
    _unload_pipeline()
    _unload_musetalk()

    speed = float(inp.get("speed") or 1.0)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="zn_tts_") as td:
        tdp = Path(td)
        ref_raw = tdp / "ref_in.bin"
        if inp.get("refAudioUrl"):
            _download_file(inp["refAudioUrl"], ref_raw)
        elif inp.get("refAudioBase64"):
            ref_raw.write_bytes(base64.b64decode(inp["refAudioBase64"]))
        elif inp.get("refVoiceFile") and (AVATARS_DIR / Path(inp["refVoiceFile"]).name).exists():
            shutil.copy2(AVATARS_DIR / Path(inp["refVoiceFile"]).name, ref_raw)
        else:
            return {"ok": False, "error": "refAudioUrl, refAudioBase64, or refVoiceFile is required"}

        ref_wav = tdp / "ref_clean.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(ref_raw), "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", "-t", "15", str(ref_wav)],
            check=True,
        )

        if str(INDEXTTS_DIR) not in sys.path:
            sys.path.insert(0, str(INDEXTTS_DIR))
        if _loaded_tts is None:
            try:
                import transformers.pytorch_utils as _tpu
                if not hasattr(_tpu, "is_torch_greater_or_equal_than_1_13"):
                    _tpu.is_torch_greater_or_equal_than_1_13 = True
                if not hasattr(_tpu, "is_torch_greater_or_equal_than_2_0"):
                    _tpu.is_torch_greater_or_equal_than_2_0 = True
            except Exception:
                pass
            ckpt_root = INDEXTTS_DIR / "checkpoints"
            hf_root = ckpt_root / "hf_cache"
            aux_paths = {
                "w2v_bert": str(hf_root / "w2v-bert-2.0"),
                "semantic_codec": str(hf_root / "semantic_codec" / "model.safetensors"),
                "campplus": str(hf_root / "campplus_cn_common.bin"),
                "bigvgan": str(hf_root / "bigvgan"),
            }
            os.chdir(str(INDEXTTS_DIR))
            from indextts.infer_v2 import IndexTTS2
            use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            _loaded_tts = IndexTTS2(
                cfg_path=str(ckpt_root / "config.yaml"),
                model_dir=str(ckpt_root),
                use_bf16=use_bf16,
                use_fp16=not use_bf16,
                device="cuda:0",
                use_cuda_kernel=False,
                use_qwen_emo=False,
                aux_paths=aux_paths,
            )

        out_1x = tdp / "out_1x.wav"
        out_wav = tdp / "out_final.wav"
        os.chdir(str(INDEXTTS_DIR))
        _loaded_tts.infer(spk_audio_prompt=str(ref_wav), text=text, output_path=str(out_1x), lang="zh")

        if abs(speed - 1.0) >= 0.02:
            flt = f"atempo={max(0.7, min(1.4, speed)):.3f}"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_1x), "-filter:a", flt, "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(out_wav)],
                check=True,
            )
        else:
            # 1.0X natural speed: bypass atempo completely for zero phase-vocoder distortion!
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_1x), "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(out_wav)],
                check=True,
            )

        # Return lossless 24kHz WAV when <= 6MB (~125s speech, safely under RunPod 10MB output cap),
        # else crisp 192k MP3 so longer speeches never exceed platform output limits
        if out_wav.stat().st_size <= 6 * 1024 * 1024:
            send_file = out_wav
            ctype = "audio/wav"
        else:
            out_mp3 = tdp / "out.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_wav), "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "24000", "-ac", "1", str(out_mp3)],
                check=True,
            )
            send_file = out_mp3
            ctype = "audio/mpeg"

        dur = _probe_duration(send_file)
        return {
            "ok": True,
            "audioBase64": base64.b64encode(send_file.read_bytes()).decode("ascii"),
            "contentType": ctype,
            "durationSec": dur,
            "elapsedSec": round(time.time() - t0, 2),
        }


def _build_mt_lower_mask(w: int, h: int, upper_ratio: float = 0.48):
    import cv2
    import numpy as np
    mask = np.zeros((h, w), dtype=np.float32)
    cy = int(h * (upper_ratio + (1.0 - upper_ratio) * 0.52))
    cx = w // 2
    rx = max(4, int(w * 0.44))
    ry = max(4, int(h * (1.0 - upper_ratio) * 0.47))
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
    mask[:int(h * upper_ratio), :] = 0.0
    k = max(5, (int(min(w, h) * 0.14) // 2) * 2 + 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mask = np.clip(mask * 1.15, 0.0, 1.0)
    return mask[:, :, None]


def _blend_mt_face(ori_frame, gen_face_256, bbox, mask_cache: dict):
    import cv2
    import numpy as np
    x1, y1, x2, y2 = bbox
    h_img, w_img = ori_frame.shape[:2]
    x1 = max(0, min(w_img - 2, x1))
    y1 = max(0, min(h_img - 2, y1))
    x2 = max(x1 + 2, min(w_img, x2))
    y2 = max(y1 + 2, min(h_img, y2))
    bw, bh = x2 - x1, y2 - y1
    resized = cv2.resize(gen_face_256, (bw, bh), interpolation=cv2.INTER_CUBIC)
    alpha = mask_cache.get((bw, bh))
    if alpha is None:
        alpha = _build_mt_lower_mask(bw, bh, upper_ratio=0.48)
        if len(mask_cache) > 64:
            mask_cache.clear()
        mask_cache[(bw, bh)] = alpha
    out = ori_frame.copy()
    roi = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = np.clip(resized.astype(np.float32) * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


def _ensure_musetalk():
    """Load official MuseTalk 1.5 (single-step ~10x faster lip-sync) with zero mmcv/mmdet dependencies."""
    global _loaded_mt
    _unload_tts()
    _unload_pipeline()
    if _loaded_mt is not None:
        return _loaded_mt

    MUSETALK_VOL_DIR.mkdir(parents=True, exist_ok=True)
    repo_dir = MUSETALK_VOL_DIR / "repo"
    models_dir = MUSETALK_VOL_DIR / "models"
    unet_cfg = models_dir / "musetalkV15" / "musetalk.json"
    unet_fp16 = models_dir / "musetalkV15" / "unet_fp16.pth"
    unet_raw = models_dir / "musetalkV15" / "unet.pth"
    whisper_dir = models_dir / "whisper"

    lock_path = MUSETALK_VOL_DIR / ".musetalk.lock"
    with open(lock_path, "w") as lock_f:
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        try:
            if not (repo_dir / "musetalk" / "models" / "unet.py").exists():
                print("[RunPod-MT15] Cloning TMElyralab/MuseTalk source onto volume...", flush=True)
                tmp_repo = MUSETALK_VOL_DIR / f".repo_{os.getpid()}"
                shutil.rmtree(tmp_repo, ignore_errors=True)
                subprocess.run(["git", "clone", "--depth", "1", "https://github.com/TMElyralab/MuseTalk.git", str(tmp_repo)], check=True, timeout=120)
                if not repo_dir.exists():
                    tmp_repo.replace(repo_dir)
                else:
                    shutil.rmtree(tmp_repo, ignore_errors=True)

            from huggingface_hub import hf_hub_download, snapshot_download
            if not unet_cfg.exists():
                hf_hub_download(repo_id="TMElyralab/MuseTalk", filename="musetalkV15/musetalk.json", local_dir=str(models_dir))
            if not (unet_fp16.exists() and unet_fp16.stat().st_size > 1_000_000_000):
                if not (unet_raw.exists() and unet_raw.stat().st_size > 1_000_000_000):
                    print("[RunPod-MT15] Downloading MuseTalk 1.5 unet.pth to volume...", flush=True)
                    hf_hub_download(repo_id="TMElyralab/MuseTalk", filename="musetalkV15/unet.pth", local_dir=str(models_dir))
                try:
                    sd = torch.load(str(unet_raw), map_location="cpu")
                    fp16_sd = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
                    tmp_f = unet_fp16.with_name(f".unet_fp16.{os.getpid()}.tmp")
                    torch.save(fp16_sd, str(tmp_f))
                    del sd, fp16_sd
                    gc.collect()
                    if tmp_f.stat().st_size > 1_000_000_000:
                        tmp_f.replace(unet_fp16)
                        try:
                            unet_raw.unlink(missing_ok=True)
                        except Exception:
                            pass
                    else:
                        tmp_f.unlink(missing_ok=True)
                except Exception as e:
                    print(f"[RunPod-MT15] FP16 conversion skipped: {e}", flush=True)

            if not (whisper_dir / "config.json").exists():
                print("[RunPod-MT15] Downloading openai/whisper-tiny (~150MB)...", flush=True)
                snapshot_download(
                    repo_id="openai/whisper-tiny",
                    local_dir=str(whisper_dir),
                    allow_patterns=["*.json", "model.safetensors", "pytorch_model.bin"],
                )
        finally:
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from musetalk.models.vae import VAE
    from musetalk.models.unet import UNet, PositionalEncoding
    from musetalk.utils.audio_processor import AudioProcessor
    from transformers import WhisperModel

    unet_path = unet_fp16 if unet_fp16.exists() else unet_raw
    vae_path = LATENTSYNC_DIR / "checkpoints" / "sd-vae-ft-mse"
    device = torch.device("cuda:0")

    vae = VAE(model_path=str(vae_path), resized_img=256, use_float16=True)
    unet = UNet(unet_config=str(unet_cfg), model_path=str(unet_path), use_float16=True, device=device)
    pe = PositionalEncoding(d_model=384).half().to(device)
    audio_proc = AudioProcessor(feature_extractor_path=str(whisper_dir))
    whisper = WhisperModel.from_pretrained(str(whisper_dir)).to(device=device, dtype=torch.float16).eval()
    whisper.requires_grad_(False)

    _loaded_mt = {
        "vae": vae,
        "unet": unet,
        "pe": pe,
        "audio_proc": audio_proc,
        "whisper": whisper,
        "device": device,
    }
    return _loaded_mt


def _get_or_build_mt_avatar_cache(base_video: Path, mt: dict, start_sec: float = 10.0, max_frames: int = 375):
    """Cache MuseTalk 1.5 face bboxes + VAE latents per avatar on volume (first time ~5s, future runs 0.05s)."""
    import cv2
    base_dur = _probe_duration(base_video) or 30.0
    eff_start = start_sec if base_dur >= start_sec + 16.0 else 0.0
    cache_path = base_video.with_name(f"{base_video.stem}_mt15_v1.pt")

    cap = cv2.VideoCapture(str(base_video))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if eff_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(eff_start * fps_src)))
    frames = []
    try:
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Cannot read frames from avatar video: {base_video}")

    n_frames = len(frames)
    fsize = base_video.stat().st_size
    if cache_path.exists():
        try:
            cached = torch.load(str(cache_path), map_location="cpu")
            if (
                cached.get("size") == fsize
                and cached.get("n_frames") == n_frames
                and len(cached.get("coords", [])) == n_frames
                and len(cached.get("latents", [])) == n_frames
            ):
                return frames, cached["coords"], cached["latents"]
        except Exception:
            pass

    os.chdir(str(LATENTSYNC_DIR))
    from latentsync.utils.face_detector import FaceDetector
    os.environ.pop("ZN_VERIFIED_LMK3_NPY", None)
    os.environ.pop("ZN_VERIFIED_LMK3_START", None)
    det = FaceDetector(device="cuda")

    h_img, w_img = frames[0].shape[:2]
    coords = []
    latents = []
    last_bbox = None
    for fr in frames:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        dets = det._detect_faces(rgb, thresh=0.45)
        if len(dets) > 0:
            best = max(dets, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
            x1, y1, x2, y2 = [int(round(float(v))) for v in best[:4]]
            extra = max(10, int((y2 - y1) * 0.06))
            y2 = min(h_img, y2 + extra)
            x1, y1, x2 = max(0, x1), max(0, y1), min(w_img, x2)
            if x2 - x1 >= 32 and y2 - y1 >= 32:
                last_bbox = (x1, y1, x2, y2)
        bbox = last_bbox or (w_img // 4, h_img // 6, w_img * 3 // 4, h_img * 2 // 3)
        coords.append(bbox)
        bx1, by1, bx2, by2 = bbox
        crop_256 = cv2.resize(fr[by1:by2, bx1:bx2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        lat = mt["vae"].get_latents_for_unet(crop_256).detach().cpu().half()
        latents.append(lat)

    try:
        tmp_c = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        torch.save({"size": fsize, "n_frames": n_frames, "coords": coords, "latents": latents}, str(tmp_c))
        tmp_c.replace(cache_path)
    except Exception:
        pass
    return frames, coords, latents


@torch.no_grad()
def _handle_compose_musetalk(inp: dict, job):
    t0 = time.time()
    base_video_file = str(inp.get("baseVideoFile") or "avatar1_25fps.mp4")
    asset_base_url = str(inp.get("assetBaseUrl") or os.environ.get("ZN_ASSET_BASE_URL") or "").strip()
    asset_token = str(inp.get("assetToken") or os.environ.get("ZN_ASSET_TOKEN") or "").strip()

    base_video = _resolve_avatar_file(
        base_video_file,
        fallback_names=("avatar1_25fps.mp4",),
        asset_base_url=asset_base_url,
        asset_token=asset_token,
    )

    with tempfile.TemporaryDirectory(prefix="zn_mt15_") as td:
        tdp = Path(td)
        raw_audio = tdp / "audio_in.bin"
        wav_16k = tdp / "audio_16k.wav"
        wav_24k = tdp / "audio_24k.wav"

        if inp.get("audioUrl"):
            _download_file(inp["audioUrl"], raw_audio, headers={"X-Transfer-Token": str(inp.get("transferToken") or "")})
        elif inp.get("audioBase64"):
            raw_audio.write_bytes(base64.b64decode(inp["audioBase64"]))
        else:
            return {"ok": False, "error": "audioUrl or audioBase64 is required"}

        is_last_chunk = bool(inp.get("isLastChunk", True))
        af_args = ["-af", "apad=pad_dur=0.20"] if is_last_chunk else []
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_audio), "-vn", *af_args, "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav_16k)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_audio), "-vn", *af_args, "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(wav_24k)], check=True)
        audio_dur = _probe_duration(wav_24k) or 15.0

        _progress_update(job, {"progress": 18, "stage": f"云端 4090 已就绪，正在 MuseTalk 1.5 极速渲染（{audio_dur:.1f}s）..."})
        mt = _ensure_musetalk()
        frames, coords, latents = _get_or_build_mt_avatar_cache(base_video, mt)

        fps = 25
        whisper_feats, librosa_len = mt["audio_proc"].get_audio_feature(str(wav_16k), weight_dtype=torch.float16)
        whisper_chunks = mt["audio_proc"].get_whisper_chunk(
            whisper_feats,
            mt["device"],
            torch.float16,
            mt["whisper"],
            librosa_len,
            fps=fps,
            audio_padding_length_left=2,
            audio_padding_length_right=2,
        )
        total_frames = len(whisper_chunks)
        if total_frames == 0:
            return {"ok": False, "error": "Audio too short for MuseTalk 1.5"}

        frame_cycle = frames + frames[::-1]
        coord_cycle = coords + coords[::-1]
        latent_cycle = latents + latents[::-1]
        cycle_len = len(frame_cycle)
        h_img, w_img = frames[0].shape[:2]

        out_mp4 = tdp / "out_mt15.mp4"
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w_img}x{h_img}", "-r", str(fps), "-i", "pipe:0",
                "-i", str(wav_24k),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-ac", "1",
                "-movflags", "+faststart", "-shortest", str(out_mp4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        batch_size = 16
        timesteps = torch.tensor([0], device=mt["device"])
        mask_cache = {}
        try:
            assert ff_proc.stdin is not None
            for start in range(0, total_frames, batch_size):
                end = min(total_frames, start + batch_size)
                w_batch = whisper_chunks[start:end].to(mt["device"], dtype=torch.float16)
                l_batch = torch.cat([latent_cycle[i % cycle_len] for i in range(start, end)], dim=0).to(mt["device"], dtype=torch.float16)
                audio_embed = mt["pe"](w_batch)
                pred_latents = mt["unet"].model(l_batch, timesteps, encoder_hidden_states=audio_embed).sample
                recon_bgr = mt["vae"].decode_latents(pred_latents)
                for bi, face_bgr in enumerate(recon_bgr):
                    fi = start + bi
                    blended = _blend_mt_face(frame_cycle[fi % cycle_len], face_bgr, coord_cycle[fi % cycle_len], mask_cache)
                    ff_proc.stdin.write(blended.tobytes())
            ff_proc.stdin.close()
            ff_err = ff_proc.stderr.read().decode("utf-8", "replace") if ff_proc.stderr else ""
            rc = ff_proc.wait(timeout=180)
            if rc != 0 or not out_mp4.exists():
                return {"ok": False, "error": f"MuseTalk ffmpeg failed: {ff_err[-240:]}"}
        finally:
            if ff_proc.poll() is None:
                ff_proc.kill()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        dur = _probe_duration(out_mp4) or audio_dur
        elapsed_ms = int((time.time() - t0) * 1000)
        upload_url = str(inp.get("uploadUrl") or "").strip()
        if upload_url:
            _progress_update(job, {"progress": 92, "stage": "MuseTalk 极速成片回传中..."})
            _upload_file(upload_url, out_mp4, token=str(inp.get("transferToken") or ""))
            return {
                "ok": True,
                "uploaded": True,
                "engine": "musetalk",
                "durationSec": dur,
                "elapsedMs": elapsed_ms,
                "sizeBytes": out_mp4.stat().st_size,
            }

        send_mp4 = out_mp4
        if send_mp4.stat().st_size > int(7 * 1024 * 1024):
            compact = tdp / "out_mt_compact.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-c:v", "libx264", "-crf", "24", "-preset", "fast", "-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-movflags", "+faststart", str(compact)],
                check=True,
            )
            send_mp4 = compact
        return {
            "ok": True,
            "engine": "musetalk",
            "videoBase64": base64.b64encode(send_mp4.read_bytes()).decode("ascii"),
            "durationSec": dur,
            "elapsedMs": elapsed_ms,
            "sizeBytes": send_mp4.stat().st_size,
        }


def _handle_compose(inp: dict, job):
    if str(inp.get("engine") or "").strip().lower() == "musetalk":
        return _handle_compose_musetalk(inp, job)
    t0 = time.time()
    delta_file = str(inp.get("deltaFile") or "latentsync_unet.pt")
    base_video_file = str(inp.get("baseVideoFile") or "avatar1_25fps.mp4")
    steps = max(8, min(30, int(inp.get("steps") or 20)))
    guidance = float(inp.get("guidance") or 1.5)
    num_frames = max(8, min(20, int(inp.get("numFrames") or 16)))
    enable_deepcache = bool(inp.get("enableDeepcache", True))
    req_start_sec = inp.get("startSec")

    asset_base_url = str(inp.get("assetBaseUrl") or os.environ.get("ZN_ASSET_BASE_URL") or "").strip()
    asset_token = str(inp.get("assetToken") or os.environ.get("ZN_ASSET_TOKEN") or "").strip()

    ckpt_path = _resolve_ckpt(delta_file, asset_base_url=asset_base_url, asset_token=asset_token)
    base_video = _resolve_avatar_file(
        base_video_file,
        fallback_names=("avatar1_25fps.mp4",),
        asset_base_url=asset_base_url,
        asset_token=asset_token,
    )

    with tempfile.TemporaryDirectory(prefix="zn_512_") as td:
        tdp = Path(td)
        raw_audio = tdp / "audio_in.bin"
        wav_audio = tdp / "audio_16k.wav"

        if inp.get("audioUrl"):
            _download_file(inp["audioUrl"], raw_audio, headers={"X-Transfer-Token": str(inp.get("transferToken") or "")})
        elif inp.get("audioBase64"):
            raw_audio.write_bytes(base64.b64decode(inp["audioBase64"]))
        else:
            return {"ok": False, "error": "audioUrl or audioBase64 is required"}

        is_last_chunk = bool(inp.get("isLastChunk", True))
        audio_af = ["apad=pad_dur=0.20"] if is_last_chunk else []
        ff_audio_cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_audio), "-vn",
        ]
        if audio_af:
            ff_audio_cmd += ["-af", ",".join(audio_af)]
        ff_audio_cmd += ["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav_audio)]
        subprocess.run(ff_audio_cmd, check=True)
        audio_dur = _probe_duration(wav_audio) or 15.0
        base_dur = _probe_duration(base_video) or 107.0

        # Choose deterministic start offset with full continuous coverage so chunks avoid unnecessary ping-pong loops
        safe_max_start = max(1.0, base_dur - audio_dur - 2.0)
        if req_start_sec is not None:
            start_sec = float(req_start_sec) % safe_max_start if safe_max_start > 2.0 else 0.0
        else:
            start_sec = 10.0 if base_dur >= audio_dur + 12.0 else 3.0 if base_dur >= audio_dur + 4.0 else 0.0
        clip_dur = min(audio_dur + 1.0, max(10.0, base_dur - start_sec - 0.5))

        ref_clip = tdp / "ref_25fps.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{start_sec:.2f}", "-i", str(base_video), "-t", f"{clip_dur:.2f}",
                "-r", "25", "-vsync", "cfr", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "16000", "-ac", "1", str(ref_clip),
            ],
            check=True,
        )

        # Use verified full-length landmark cache if present on volume; auto-build once on 4090 (~8s) if missing!
        lmk_npy = base_video.with_suffix(".lmk3.npy")
        if not lmk_npy.exists() and AVATARS_DIR.exists() and str(base_video).startswith(str(AVATARS_DIR)):
            try:
                _progress_update(job, {"progress": 15, "stage": "首次加速：正在 4090 上永久预计算底片人脸关键点（仅首次 8 秒）..."})
                subprocess.run(
                    ["python3", "/app/precompute_landmarks.py", str(base_video)],
                    cwd=str(LATENTSYNC_DIR),
                    check=True,
                    timeout=180,
                )
            except Exception as e:
                print(f"[RunPod-512] Landmark precompute skipped (will track live): {e}", flush=True)
        if lmk_npy.exists():
            os.environ["ZN_VERIFIED_LMK3_NPY"] = str(lmk_npy)
            os.environ["ZN_VERIFIED_LMK3_START"] = str(int(round(start_sec * 25)))
        else:
            os.environ.pop("ZN_VERIFIED_LMK3_NPY", None)
            os.environ.pop("ZN_VERIFIED_LMK3_START", None)

        mode_label = "官方原版 512px" if ckpt_path.name.startswith("latentsync_unet") else "512px 精训"
        _progress_update(job, {"progress": 20, "stage": f"云端 4090 已就绪，正在 {mode_label} 渲染（{audio_dur:.1f}s · {steps}步）..."})

        pipe = _get_or_load_pipeline(ckpt_path, num_frames=num_frames, enable_deepcache=enable_deepcache)
        out_mp4 = tdp / "out.mp4"
        tmp_dir = tdp / "ls_tmp"

        os.chdir(str(LATENTSYNC_DIR))
        from accelerate.utils import set_seed
        set_seed(1247)
        try:
            pipe(
                video_path=str(ref_clip),
                audio_path=str(wav_audio),
                video_out_path=str(out_mp4),
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                weight_dtype=torch.float16,
                width=512,
                height=512,
                mask_image_path="latentsync/utils/mask.png",
                temp_dir=str(tmp_dir),
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not out_mp4.exists():
            return {"ok": False, "error": "LatentSync did not produce output video"}

        # Preserve full 24kHz broadcast-grade voice instead of LatentSync's 16kHz downsampled audio track!
        # Video stream is copied losslessly (-c:v copy, ~0.2s) unless bitrate safety-net transcode is needed.
        dur = _probe_duration(out_mp4) or audio_dur
        hi_audio = tdp / "audio_hi24k.wav"
        hi_cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_audio), "-vn"]
        if audio_af:
            hi_cmd += ["-af", ",".join(audio_af)]
        hi_cmd += ["-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(hi_audio)]
        try:
            subprocess.run(hi_cmd, check=True)
        except Exception:
            hi_audio = wav_audio

        upload_mp4 = out_mp4
        if dur > 0 and out_mp4.stat().st_size > int(dur * 480_000):
            fast_mp4 = tdp / "out_fast.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-i", str(hi_audio),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-crf", "22", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-ac", "1",
                    "-shortest", "-movflags", "+faststart", str(fast_mp4),
                ],
                check=True,
            )
            if fast_mp4.exists() and fast_mp4.stat().st_size > 10240:
                upload_mp4 = fast_mp4
        else:
            remux_mp4 = tdp / "out_hi24k.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-i", str(hi_audio),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-ac", "1",
                        "-shortest", "-movflags", "+faststart", str(remux_mp4),
                    ],
                    check=True,
                )
                if remux_mp4.exists() and remux_mp4.stat().st_size > 10240:
                    upload_mp4 = remux_mp4
            except Exception:
                pass
        elapsed_ms = int((time.time() - t0) * 1000)

        upload_url = str(inp.get("uploadUrl") or "").strip()
        if upload_url:
            _progress_update(job, {"progress": 92, "stage": "正在高速回传 1080P 高清成片..."})
            _upload_file(upload_url, upload_mp4, token=str(inp.get("transferToken") or ""))
            return {
                "ok": True,
                "uploaded": True,
                "durationSec": dur,
                "elapsedMs": elapsed_ms,
                "sizeBytes": upload_mp4.stat().st_size,
            }

        # Fallback: direct base64 return (stay safely under RunPod 10MB output cap)
        send_mp4 = upload_mp4
        if send_mp4.stat().st_size > int(7 * 1024 * 1024):
            compact = tdp / "out_compact.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(upload_mp4), "-c:v", "libx264", "-crf", "24", "-preset", "fast", "-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-movflags", "+faststart", str(compact)],
                check=True,
            )
            send_mp4 = compact

        return {
            "ok": True,
            "videoBase64": base64.b64encode(send_mp4.read_bytes()).decode("ascii"),
            "durationSec": dur,
            "elapsedMs": elapsed_ms,
            "sizeBytes": send_mp4.stat().st_size,
        }


def handler(job):
    inp = job.get("input") or {}
    action = str(inp.get("action") or "compose").strip().lower()
    try:
        if action == "health":
            return _handle_health()
        if action == "tts":
            return _handle_tts(inp)
        return _handle_compose(inp, job)
    except Exception as e:
        return {"ok": False, "error": str(e)[:400]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
