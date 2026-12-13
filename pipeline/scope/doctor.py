"""Environment checks + stage benchmark.

Each check names the phase that first needs it. A missing tool that a *later* phase needs is a
warning ("skip" if it is simply not installed yet), not a failure, so Phase 0 can pass on a fresh machine.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from scope import REPO_ROOT
from scope.config import Config, load_config
from scope.media import ffmpeg_encoders, find_ffmpeg, find_ffprobe, probe

CURRENT_PHASE = 9


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail | skip
    detail: str
    phase: int  # first phase that needs it


def _status_for(phase: int) -> str:
    return "fail" if phase <= CURRENT_PHASE else "warn"


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except Exception:
        return None


def check_python() -> Check:
    v = sys.version_info
    ok = (v.major, v.minor) == (3, 12)
    return Check("python", "ok" if ok else "fail", f"{platform.python_version()} (need 3.12)", 0)


def check_config() -> tuple[Check, Config | None]:
    try:
        cfg = load_config()
        return Check("config.yaml", "ok", f"profile={cfg.profile}, editorial={cfg.editorial.provider}", 0), cfg
    except Exception as e:  # noqa: BLE001
        return Check("config.yaml", "fail", str(e).splitlines()[0], 0), None


def check_ffmpeg(cfg: Config | None) -> list[Check]:
    out = []
    ff = find_ffmpeg(cfg.media.ffmpeg if cfg else None)
    if ff is None:
        return [Check("ffmpeg", "fail", "not found (config, PATH or imageio-ffmpeg)", 0)]
    ver = (_run([ff.path, "-version"]) or "").splitlines()[:1]
    out.append(Check("ffmpeg", "ok", f"{ff.origin}: {ver[0] if ver else ff.path}", 0))
    enc = ffmpeg_encoders(ff)
    out.append(Check("ffmpeg libx264", "ok" if "libx264" in enc else "warn",
                     "present" if "libx264" in enc else "missing: needed to re-encode working copies", 1))
    if "h264_nvenc" in enc:
        out.append(Check("ffmpeg NVENC", "ok", "h264_nvenc available", 6))
    else:
        out.append(Check("ffmpeg NVENC", "warn",
                         "h264_nvenc missing; install a full build: winget install Gyan.FFmpeg", 6))
    fp = find_ffprobe(cfg.media.ffprobe if cfg else None)
    out.append(Check("ffprobe", "ok" if fp else "warn",
                     fp.path if fp else "not found; PyAV is used for probing (install Gyan.FFmpeg to add it)", 1))
    return out


def check_pyav() -> Check:
    try:
        import av

        return Check("PyAV", "ok", f"{av.__version__}", 0)
    except Exception as e:  # noqa: BLE001
        return Check("PyAV", "fail", str(e), 0)


def check_gpu() -> Check:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return Check("NVIDIA GPU", "warn", "nvidia-smi not found; full profile unavailable", 1)
    out = _run([smi, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"])
    if not out:
        out = _run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return Check("NVIDIA GPU", "ok" if out else "warn", out or "nvidia-smi failed", 1)


def check_torch() -> Check:
    if importlib.util.find_spec("torch") is None:
        return Check("PyTorch CUDA", "skip", "not installed yet (added in Phase 1, cu128+ build)", 1)
    import torch

    if not torch.cuda.is_available():
        return Check("PyTorch CUDA", _status_for(1), f"torch {torch.__version__}: CUDA not available "
                     "(CPU-only wheel? use the pytorch-cu128 index)", 1)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    archs = torch.cuda.get_arch_list()
    if arch not in archs:
        return Check("PyTorch CUDA", _status_for(1),
                     f"torch {torch.__version__} lacks {arch} kernels ({archs}); need a CUDA 12.8+ build", 1)
    try:
        a = torch.randn(1024, 1024, device="cuda")
        (a @ a).sum().item()
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        return Check("PyTorch CUDA", _status_for(1), f"GPU matmul failed: {e}", 1)
    return Check("PyTorch CUDA", "ok",
                 f"torch {torch.__version__}, CUDA {torch.version.cuda}, {arch}, matmul ok", 1)


def check_onnxruntime(cfg: Config | None = None) -> Check:
    """Phase 9: ONNX Runtime (CPU) runs the learned picker in s11, and onnx exports it in `scope train`. The picker
    is optional: report whether a model exists and whether s11 would use it."""
    name = "ONNX Runtime + learned picker"
    if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("onnx") is None:
        return Check(name, _status_for(9), "onnx/onnxruntime not installed (uv sync)", 9)
    import onnxruntime as ort

    from scope.picker import infer

    detector = cfg.candidates.detector if cfg else "heuristic"
    picker, why = infer.load(cfg.resolve(cfg.picker.model_dir)) if cfg else (None, "no config")
    state = "learned picker in use" if picker and detector == "learned" else (
        f"rules rank the candidates (detector={detector}; {why or 'model ready, set candidates.detector: learned'})")
    return Check(name, "ok", f"{ort.__version__} CPU; {state}", 9)


def check_vision() -> Check:
    try:
        import cv2
        import mediapipe as mp
    except Exception as e:  # noqa: BLE001
        return Check("vision (MediaPipe, OpenCV)", _status_for(2), f"import failed: {e}", 2)
    from scope.assets import ASSETS

    missing = [n for n in ("face_landmarker", "hand_landmarker") if not ASSETS[n].path.exists()]
    contrib = hasattr(cv2, "ximgproc")
    detail = f"mediapipe {mp.__version__}, opencv {cv2.__version__}{' contrib' if contrib else ''}"
    if missing:
        return Check("vision (MediaPipe, OpenCV)", "warn", f"{detail}; {missing} download on first run", 2)
    return Check("vision (MediaPipe, OpenCV)", "ok", f"{detail}; landmark models present", 2)


def check_full_profile(cfg: Config | None) -> Check:
    """Phase 7 models: Light-ASD (+ python_speech_features), SFace, MediaPipe Pose. Only needed for --profile full."""
    name = "full-profile models"
    try:
        import python_speech_features  # noqa: F401
        import torchaudio  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return Check(name, _status_for(7), f"import failed: {e}", 7)
    from scope.assets import ASSETS

    missing = [n for n in ("sface", "light_asd", "pose_landmarker") if not ASSETS[n].path.exists()]
    flags = "HDemucs voice separation (non-commercial weights) runs only below the SNR threshold"
    if cfg and cfg.motion.stab_flow == "raft":
        flags += "; RAFT flow selected (non-commercial training data)"
    if missing:
        return Check(name, "warn", f"{missing} download on first full run; {flags}", 7)
    return Check(name, "ok", f"SFace, Light-ASD, Pose present; {flags}", 7)


def check_slowmo(cfg: Config | None) -> Check:
    """Phase 8 tools: rife-ncnn-vulkan and realesrgan-ncnn-vulkan (Vulkan subprocesses), pinned by sha256."""
    name = "slow-motion tools"
    if cfg and not cfg.slowmo.enabled:
        return Check(name, "skip", "slowmo.enabled is false: close-ups slow the real frames", 8)
    from scope.assets import TOOLS

    missing = [t.name for t in TOOLS.values() if not all((t.dir / d).exists() for d in t.members.values())]
    note = "RIFE v4.6 and Real-ESRGAN x4plus weights: treat as non-commercial (MODELS.md)"
    if missing:
        return Check(name, "warn", f"{missing} download into models/bin on the first full run; {note}", 8)
    import tempfile

    import cv2
    import numpy as np

    gid = cfg.slowmo.gpu_id if cfg else 0
    with tempfile.TemporaryDirectory(prefix="scope_doctor_") as tmp:
        a, b, o = (str(Path(tmp) / n) for n in ("a.png", "b.png", "o.png"))
        cv2.imwrite(a, np.zeros((64, 64, 3), np.uint8))
        cv2.imwrite(b, np.full((64, 64, 3), 255, np.uint8))
        out = subprocess.run([str(TOOLS["rife"].exe_path), "-0", a, "-1", b, "-o", o, "-g", str(gid), "-m",
                              str(TOOLS["rife"].dir / "rife-v4.6")], capture_output=True, text=True, timeout=60,
                             errors="replace")
        made = Path(o).exists()
    gpus = [ln.split("]")[0].strip("[ ") for ln in (out.stderr + out.stdout).splitlines() if "queueC=" in ln]
    if not gpus or not made:
        return Check(name, "fail", f"rife-ncnn-vulkan did not run on Vulkan device {gid} (exit {out.returncode})", 8)
    names = {g.split(" ", 1)[0]: g.split(" ", 1)[1] if " " in g else g for g in gpus}
    dev = names.get(str(gid), f"no Vulkan device {gid}")
    return Check(name, "ok", f"RIFE + Real-ESRGAN on Vulkan device {gid}: {dev}; {note}", 8)


def check_hf(cfg: Config | None) -> Check:
    token = os.environ.get("HF_TOKEN")
    repo = cfg.diarization.model if cfg else "pyannote/speaker-diarization-community-1"
    if not token:
        # Not a failure: s05 falls back to one speaker, which is fine for single-speaker clips.
        return Check("Hugging Face access", "warn",
                     f"HF_TOKEN not set in .env: diarization falls back to one speaker ({repo} is gated)", 1)
    url = f"https://huggingface.co/{repo}/resolve/main/config.yaml"
    req = urllib.request.Request(url, method="HEAD", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return Check("Hugging Face access", "ok", f"{repo}: HTTP {r.status}", 1)
    except urllib.error.HTTPError as e:
        hint = "accept the model's conditions on its Hugging Face page" if e.code in (401, 403) else ""
        return Check("Hugging Face access", "warn", f"{repo}: HTTP {e.code} {hint}".strip(), 1)
    except Exception as e:  # noqa: BLE001
        return Check("Hugging Face access", "warn", f"could not reach huggingface.co: {e}", 1)


def check_editorial(cfg: Config | None) -> Check:
    """The configured editorial provider. Never a failure: s12 falls back to the template writer."""
    if cfg is None:
        return Check("editorial provider", "skip", "config not loaded", 3)
    p = cfg.editorial.provider
    if p == "template":
        return Check("editorial provider", "ok", "template (no LLM)", 3)
    if p == "anthropic":
        if os.environ.get("ANTHROPIC_API_KEY"):
            return Check("editorial provider", "ok", f"anthropic {cfg.editorial.anthropic.model}: API key set", 3)
        # `ant auth login` stores a profile the SDK reads, so a missing key is not proof of no credentials.
        return Check("editorial provider", "warn", "anthropic: ANTHROPIC_API_KEY not set; run `ant auth login` or "
                     "set it in .env (falls back to the template without credentials)", 3)
    if p == "ollama":
        from scope.editorial.providers import OllamaProvider, ProviderError

        try:
            prov = OllamaProvider(cfg.editorial.ollama, 10)
        except ProviderError as e:
            return Check("editorial provider", "warn", f"ollama: {e}", 3)
        try:
            with urllib.request.urlopen(f"{prov.url}/api/tags", timeout=5) as r:
                names = [m["name"] for m in json.loads(r.read()).get("models", [])]
        except Exception as e:  # noqa: BLE001
            return Check("editorial provider", "warn", f"ollama not reachable at {prov.url}: {e}", 3)
        if prov.model not in names:
            return Check("editorial provider", "warn", f"ollama at {prov.url} has no {prov.model}: "
                         f"run `ollama pull {prov.model}`", 3)
        return Check("editorial provider", "ok", f"ollama {prov.model} at {prov.url}", 3)
    if p == "openai_compatible" and not os.environ.get("OPENAI_API_KEY"):
        return Check("editorial provider", "warn", f"{p}: OPENAI_API_KEY not set in .env", 3)
    return Check("editorial provider", "ok", p, 3)


def check_node() -> list[Check]:
    node, npm = shutil.which("node"), shutil.which("npm")
    out = []
    ver = _run([node, "--version"]) if node else None
    m = re.match(r"v(\d+)", ver or "")
    ok = bool(m and int(m.group(1)) >= 20)
    out.append(Check("Node.js", "ok" if ok else "fail", ver or "not found (need 20+)", 0))
    out.append(Check("npm", "ok" if npm else "fail", npm or "not found", 0))
    nm = REPO_ROOT / "web" / "node_modules"
    out.append(Check("web dependencies", "ok" if nm.exists() else "fail",
                     "installed" if nm.exists() else "run: npm --prefix web install", 0))
    # the export runs the players' TypeScript directly (render/scripts/info.mjs): Node 24+ strips types without a flag
    strip = bool(m and int(m.group(1)) >= 24)
    out.append(Check("Node.js type stripping", "ok" if strip else _status_for(6),
                     "built in" if strip else "need Node 24+ for render/scripts/info.mjs", 6))
    rn = REPO_ROOT / "render" / "node_modules"
    have = (rn / "@remotion" / "renderer").exists()
    shell = any((rn / ".remotion").glob("chrome-headless-shell*")) if (rn / ".remotion").exists() else False
    out.append(Check("render dependencies (Remotion)", "ok" if have else _status_for(6),
                     ("installed" + ("" if shell else "; Chrome Headless Shell downloads on the first render"))
                     if have else "run: npm --prefix render install", 6))
    return out


def check_disk() -> Check:
    free = shutil.disk_usage(REPO_ROOT).free / 1e9
    return Check("disk space", "ok" if free >= 30 else "warn", f"{free:.0f} GB free (models need ~30 GB)", 1)


def check_fixtures() -> Check:
    reel = REPO_ROOT / "fixtures" / "reel" / "analysis.json"
    synth = REPO_ROOT / "fixtures" / "synthetic" / "geometry_clip.mp4"
    missing = [p.relative_to(REPO_ROOT).as_posix() for p in (reel, synth) if not p.exists()]
    return Check("fixtures", "ok" if not missing else "warn",
                 "present" if not missing else f"missing {missing}: run `uv run scope fixtures`", 0)


def benchmark(cfg: Config | None) -> dict:
    """Time what exists so far on the synthetic clip. Later phases add their stages here."""
    timings: dict[str, float] = {}
    clip = REPO_ROOT / "fixtures" / "synthetic" / "geometry_clip.mp4"
    if clip.exists():
        t0 = time.perf_counter()
        probe(clip, find_ffprobe(cfg.media.ffprobe if cfg else None))
        timings["probe_synthetic_clip_s"] = time.perf_counter() - t0
        import av

        t0 = time.perf_counter()
        with av.open(str(clip)) as c:
            n = sum(1 for _ in c.decode(video=0))
        dt = time.perf_counter() - t0
        timings["decode_synthetic_clip_s"] = dt
        timings["decode_fps"] = n / dt if dt else 0.0
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                a @ a
            torch.cuda.synchronize()
            timings["gpu_fp16_tflops"] = 20 * 2 * 4096**3 / (time.perf_counter() - t0) / 1e12
    return {"timings": timings, "stages": stage_timings(cfg),
            "note": "stages: the last real run of each stage per cached clip (cache/<clip>/<stage>.done.json), "
                    "with the profile it ran in. Use them to set gpu.stage_max_gb and to decide what goes in full."}


def stage_timings(cfg: Config | None) -> list[dict]:
    """Seconds of the last run of every stage of every cached clip (clip name, duration and profile included)."""
    cache = cfg.resolve(cfg.paths.cache) if cfg else REPO_ROOT / "cache"
    out = []
    for d in sorted(p for p in cache.glob("*") if p.is_dir()):
        try:
            job = json.loads((d / "job.json").read_text(encoding="utf-8"))
            ingest = json.loads((d / "ingest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        stages = {}
        for f in sorted(d.glob("s*.done.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            stages[f.name.removesuffix(".done.json")] = {"seconds": rec.get("seconds"), "profile": rec.get("profile"),
                                                         "finished": rec.get("finished")}
        out.append({"clipId": d.name, "clip": Path(job.get("clip", "")).name, "durationS": ingest.get("durationS"),
                    "width": ingest.get("width"), "height": ingest.get("height"), "fps": ingest.get("fps"),
                    "stages": stages})
    return out


def run_doctor(strict: bool = False, bench: bool = True) -> tuple[list[Check], Path | None]:
    checks: list[Check] = [check_python()]
    cfg_check, cfg = check_config()
    checks.append(cfg_check)
    checks += check_ffmpeg(cfg)
    checks += [check_pyav(), check_gpu(), check_torch(), check_onnxruntime(cfg), check_vision(),
               check_full_profile(cfg),
               check_slowmo(cfg), check_hf(cfg),
               check_editorial(cfg)]
    checks += check_node()
    checks += [check_disk(), check_fixtures()]

    report_path = None
    if bench:
        debug = cfg.resolve(cfg.paths.debug) if cfg else REPO_ROOT / "debug"
        debug.mkdir(parents=True, exist_ok=True)
        report_path = debug / "benchmark.json"
        report = {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "phase": CURRENT_PHASE,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "checks": [asdict(c) for c in checks],
            **benchmark(cfg),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return checks, report_path


def exit_code(checks: list[Check], strict: bool) -> int:
    bad = {"fail", "warn"} if strict else {"fail"}
    return 1 if any(c.status in bad for c in checks) else 0
