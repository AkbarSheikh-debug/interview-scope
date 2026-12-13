"""Downloadable model files (not Python packages). Every entry must also be listed in MODELS.md."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from scope import REPO_ROOT

MODELS_DIR = REPO_ROOT / "models"


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    rel_path: str
    licence: str

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.rel_path


MP = "https://storage.googleapis.com/mediapipe-models"
ASSETS = {
    "face_landmarker": Asset(
        "face_landmarker", f"{MP}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "mediapipe/face_landmarker.task", "Apache-2.0",
    ),
    "hand_landmarker": Asset(
        "hand_landmarker", f"{MP}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        "mediapipe/hand_landmarker.task", "Apache-2.0",
    ),
    # ---- full profile (Phase 7) ----
    "pose_landmarker": Asset(
        "pose_landmarker", f"{MP}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        "mediapipe/pose_landmarker_full.task", "Apache-2.0",
    ),
    "sface": Asset(
        "sface",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "opencv/face_recognition_sface_2021dec.onnx", "Apache-2.0 (OpenCV Zoo)",
    ),
    "light_asd": Asset(
        "light_asd", "https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/main/weight/pretrain_AVA_CVPR.model",
        "light_asd/pretrain_AVA_CVPR.model", "MIT (Light-ASD)",
    ),
    # MediaPipe's own test portrait (official White House photo: US Government work, public domain).
    # Used only for geometry tests (detection, rotation, jitter); never for cue analysis.
    "test_portrait": Asset(
        "test_portrait", "https://storage.googleapis.com/mediapipe-assets/portrait.jpg",
        "test/portrait.jpg", "Public domain (US Government work), MediaPipe test asset",
    ),
}


def ensure(name: str) -> Path:
    """Path to a model file, downloading it on first use."""
    a = ASSETS[name]
    if a.path.exists() and a.path.stat().st_size > 0:
        return a.path
    a.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.path.with_suffix(a.path.suffix + ".part")
    req = urllib.request.Request(a.url, headers={"User-Agent": "InterviewScope/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(a.path)
    return a.path


@dataclass(frozen=True)
class Tool:
    """A prebuilt GPU tool (Vulkan, runs as a subprocess): a release zip pinned by sha256, of which only the listed
    members are extracted into models/bin/<name>/ (the rest of the archive, demo videos and other models, is never
    unpacked)."""

    name: str
    url: str
    sha256: str
    members: dict[str, str]  # path inside the zip -> path under models/bin/<name>/
    exe: str
    licence: str

    @property
    def dir(self) -> Path:
        return MODELS_DIR / "bin" / self.name

    @property
    def exe_path(self) -> Path:
        return self.dir / self.exe


_RIFE = "rife-ncnn-vulkan-20221029-windows/"
TOOLS = {
    "rife": Tool(
        "rife", "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip",
        "d8e4d772d26cd8006ef0ad0bc82eb191b53c68677d1ae2f42506d74cbbbea606",
        {f"{_RIFE}rife-ncnn-vulkan.exe": "rife-ncnn-vulkan.exe", f"{_RIFE}vcomp140.dll": "vcomp140.dll",
         f"{_RIFE}LICENSE": "LICENSE", f"{_RIFE}rife-v4.6/flownet.bin": "rife-v4.6/flownet.bin",
         f"{_RIFE}rife-v4.6/flownet.param": "rife-v4.6/flownet.param"},
        "rife-ncnn-vulkan.exe", "MIT (rife-ncnn-vulkan); RIFE v4.6 weights: no licence stated",
    ),
    "esrgan": Tool(
        "esrgan",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip",
        "abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d",
        {"realesrgan-ncnn-vulkan.exe": "realesrgan-ncnn-vulkan.exe", "vcomp140.dll": "vcomp140.dll",
         "models/realesrgan-x4plus.bin": "models/realesrgan-x4plus.bin",
         "models/realesrgan-x4plus.param": "models/realesrgan-x4plus.param"},
        "realesrgan-ncnn-vulkan.exe", "BSD-3-Clause (Real-ESRGAN); weights trained on research-only data",
    ),
}


def ensure_tool(name: str) -> Path:
    """Path to a tool's executable, downloading and extracting it on first use."""
    t = TOOLS[name]
    if all((t.dir / dst).exists() for dst in t.members.values()):
        return t.exe_path
    zpath = MODELS_DIR / "downloads" / name / f"{name}.zip"
    if not zpath.exists():
        zpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = zpath.with_suffix(".part")
        req = urllib.request.Request(t.url, headers={"User-Agent": "InterviewScope/0.1"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(zpath)
    got = sha256(zpath)
    if got != t.sha256:
        raise RuntimeError(f"{zpath}: sha256 {got} does not match the pinned {t.sha256}; delete it to download again")
    with zipfile.ZipFile(zpath) as z:
        for src, dst in t.members.items():
            out = t.dir / dst
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(src) as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    return t.exe_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
