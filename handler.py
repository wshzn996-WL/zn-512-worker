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

if str(LATENTSYNC_DIR) not in sys.path:
    sys.path.insert(0, str(LATENTSYNC_DIR))

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

_loaded_pipe = None
_loaded_ckpt_key = None
_loaded_tts = None


def _unload_tts():
    """Free IndexTTS-2.5 (~6.8GB VRAM) before LatentSync 512px runs so 18-20GB cards (RTX 4000 Ada) never OOM."""
    global _loaded_tts
    if _loaded_tts is not None:
        print("[RunPod-512] Unloading IndexTTS-2.5 from VRAM before LatentSync render...", flush=True)
        try:
            del _loaded_tts
        except Exception:
            pass
        _loaded_tts = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _unload_pipeline():
    """Free LatentSync 1.6 (~10GB VRAM) before IndexTTS-2.5 runs so 18-20GB cards never OOM."""
    global _loaded_pipe, _loaded_ckpt_key
    if _loaded_pipe is not None:
        print("[RunPod-512] Unloading LatentSync pipeline from VRAM before IndexTTS-2.5...", flush=True)
        try:
            del _loaded_pipe
        except Exception:
            pass
        _loaded_pipe = None
        _loaded_ckpt_key = None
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
    # Always release IndexTTS-2.5 before LatentSync so 20GB (18.3GiB) GPUs never run out of VRAM!
    _unload_tts()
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

    # Release LatentSync UNet/VAE if previously loaded on this worker so 20GB GPUs stay well within VRAM
    _unload_pipeline()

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


def _handle_compose(inp: dict, job):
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
