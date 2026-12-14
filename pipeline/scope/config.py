"""Typed loader for config.yaml. Unknown keys fail, so typos cannot silently fall back to defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from scope import REPO_ROOT


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsCfg(_Cfg):
    cache: Path
    debug: Path
    out: Path
    models: Path
    annotations: Path


class MediaCfg(_Cfg):
    ffmpeg: str | None = None
    ffprobe: str | None = None
    working_crf: int = Field(ge=0, le=51)
    working_gop: int = Field(ge=1)
    audio_sample_rate: int = Field(gt=0)


class IngestCfg(_Cfg):
    isolate_below_snr_db: float
    isolate_segment_s: float = Field(gt=1)


class TranscriptCfg(_Cfg):
    model: str
    language: str | None = None
    backend: Literal["whisperx", "faster_whisper"]
    compute_type: Literal["float16", "int8_float16", "int8", "float32"]
    batch_size: int = Field(ge=1)
    initial_prompt: str | None = None
    hedges: list[str]
    fillers: list[str]


class DiarizationCfg(_Cfg):
    model: str
    snap_turns_to_words: bool
    snap_tolerance_s: float = Field(ge=0)
    merge_gap_s: float = Field(ge=0)
    drop_overlap: bool
    fallback_gap_s: float = Field(gt=0)


class AudioCfg(_Cfg):
    hop_s: float = Field(gt=0)
    rms_window_s: float = Field(gt=0)
    quiet_dbfs: float = Field(lt=0)
    quiet_min_s: float = Field(gt=0)
    pitch_tracker: Literal["parselmouth", "swiftf0", "pyin"]
    pitch_floor_hz: float | None = None
    pitch_ceiling_hz: float | None = None
    first_pass_range_hz: tuple[float, float]
    auto_floor_quantile: float = Field(gt=0, lt=1)
    auto_floor_factor: float = Field(gt=0)
    auto_ceiling_quantile: float = Field(gt=0, lt=1)
    auto_ceiling_factor: float = Field(gt=0)
    octave_jump_ratio: float = Field(gt=1)
    octave_window_s: float = Field(gt=0)
    octave_step_ratio: float = Field(gt=1)
    octave_check_above: float = Field(gt=1)
    octave_half_strength: float = Field(gt=0, le=1)
    octave_island_max_s: float = Field(gt=0)
    octave_island_context_s: float = Field(gt=0)
    peak_min_frames: int = Field(ge=1)
    min_voiced_frames: int = Field(ge=1)
    speaking_rate_window_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _range(self) -> AudioCfg:
        lo, hi = self.pitch_floor_hz, self.pitch_ceiling_hz
        if (lo is None) != (hi is None):
            raise ValueError("set both pitch_floor_hz and pitch_ceiling_hz, or neither (auto)")
        if lo is not None and hi is not None and not 0 < lo < hi:
            raise ValueError("pitch_floor_hz must be > 0 and below pitch_ceiling_hz")
        return self


class OneEuroCfg(_Cfg):
    min_cutoff: float = Field(gt=0)
    beta: float = Field(ge=0)
    d_cutoff: float = Field(gt=0)


class ShotsCfg(_Cfg):
    detector: Literal["adaptive", "content"]
    adaptive_threshold: float = Field(gt=0)
    content_threshold: float = Field(gt=0)
    min_shot_s: float = Field(ge=0)


class AttributionCfg(_Cfg):
    still_pct: float = Field(ge=0, le=100)
    switch_cost: float = Field(ge=0)
    free_switch_gap_s: float = Field(ge=0)
    full_weight_s: float = Field(ge=0)
    max_word_window_s: float = Field(gt=0)


class IdentityCfg(_Cfg):
    min_cosine: float = Field(ge=-1, le=1)
    sample_every: int = Field(ge=1)
    max_per_track: int = Field(ge=1)
    min_face_px: float = Field(ge=0)


class AsdCfg(_Cfg):
    crop_scale: float = Field(ge=0)
    box_smooth_frames: int = Field(ge=1)
    durations_s: list[float] = Field(min_length=1)
    min_track_s: float = Field(ge=0)
    smooth_s: float = Field(ge=0)
    max_batch_frames: int = Field(ge=25, le=1500)


class FaceCfg(_Cfg):
    max_faces: int = Field(ge=1, le=6)
    one_euro: OneEuroCfg
    min_landmark_conf: float = Field(ge=0, le=1)
    baseline: Literal["median"]
    track_iou: float = Field(gt=0, lt=1)
    max_gap_frames: int = Field(ge=0)
    min_shot_coverage: float = Field(ge=0, le=1)
    min_guest_speech_s: float = Field(ge=0)
    speak_corr_min: float = Field(ge=-1, le=1)
    mouth_activity_window_s: float = Field(gt=0)
    attribution: AttributionCfg
    appearance_min: float = Field(ge=-1, le=1)
    wide_area_ratio: float = Field(gt=0)
    profile_yaw_deg: tuple[float, float]
    identity: IdentityCfg
    asd: AsdCfg


class FarnebackCfg(_Cfg):
    pyr_scale: float = Field(gt=0, lt=1)
    levels: int = Field(ge=1)
    winsize: int = Field(ge=3)
    iterations: int = Field(ge=1)
    poly_n: int = Field(ge=3)
    poly_sigma: float = Field(gt=0)


class MotionCfg(_Cfg):
    mouth_box_iod: tuple[float, float]
    farneback: FarnebackCfg
    stab_flow: Literal["farneback", "dis", "raft"]
    stab_prealign_px: float = Field(ge=0)


class GlassesCfg(_Cfg):
    sigma_iod: float = Field(gt=0)
    max_angle_deg: float = Field(gt=0, le=90)
    bridge_half_width_iod: float = Field(gt=0)
    bridge_v_iod: tuple[float, float]
    bridge_min: float = Field(ge=0)
    rim_band_iod: float = Field(gt=0)
    lens_from_iod: tuple[float, float]
    point_min: float = Field(ge=0)
    min_points_share: float = Field(ge=0, le=1)
    rim_resid_iod: float = Field(gt=0)
    min_share: float = Field(ge=0, le=1)


class CreasesCfg(_Cfg):
    scan_brow_sd: float
    width_iod: float = Field(gt=0)
    brow_margin_iod: float = Field(ge=0)
    ridge_sigma_iod: float = Field(gt=0)
    max_angle_deg: float = Field(gt=0, le=90)
    min_strength: float = Field(ge=0)
    min_length_iod: float = Field(gt=0)
    max_curves: int = Field(ge=1)
    glasses: GlassesCfg


class BodyCfg(_Cfg):
    max_hands: int = Field(ge=1, le=4)
    max_width: int = Field(ge=160)
    search_face_widths: float = Field(gt=0)
    finger_extended_ratio: float = Field(gt=1)
    min_fingers: int = Field(ge=1, le=5)
    pose_max_poses: int = Field(ge=1, le=6)
    pose_smooth_s: float = Field(ge=0)


class DebugCfg(_Cfg):
    video_width: int = Field(ge=160)
    video_crf: int = Field(ge=0, le=51)


class DisplayCfg(_Cfg):
    smooth_window_s: float = Field(ge=0)
    needle_lag_s: float = Field(ge=0)


class CandidatesCfg(_Cfg):
    detector: Literal["heuristic", "learned"] = "heuristic"
    max_items: int = Field(gt=0)
    min_gap_s: float = Field(ge=0)
    brow_raise_sd: float = Field(gt=0)
    brow_min_hold_s: float = Field(ge=0)
    head_roll_deg: float = Field(gt=0)
    repeat_ngram_min: int = Field(ge=1)
    repeat_ngram_max: int = Field(ge=1)
    repeat_min_count: int = Field(ge=2)
    repeat_window_s: float = Field(gt=0)
    pitch_rise_pct: float = Field(gt=0)
    pitch_min_word_s: float = Field(ge=0)
    smile_score: float = Field(ge=0, le=1)
    smile_min_hold_s: float = Field(ge=0)
    pause_min_s: float = Field(gt=0)
    palms_open_score: float = Field(ge=0, le=1)
    palms_min_hold_s: float = Field(ge=0)
    tilt_min_hold_s: float = Field(ge=0)
    qualifiers: list[str]
    topic_window_s: float = Field(gt=0)
    topic_max_overlap: float = Field(ge=0, le=1)
    topic_min_words: int = Field(ge=1)
    stopwords_extra: list[str] = []


class CloseupsCfg(_Cfg):
    count: int = Field(ge=1, le=9)
    crop_padding: float = Field(ge=0)
    zoom_min: float = Field(ge=1)
    zoom_max: float = Field(ge=1)
    hold_s: float = Field(gt=0)
    min_gap_s: float = Field(ge=0)
    resume_ramp_s: float = Field(ge=0)
    overlay_draw_s: float = Field(ge=0)
    crease_offsets_eye_widths: tuple[float, float]
    lead_in_s: float = Field(ge=0)
    slow_rate: dict[str, Literal[0.125, 0.25, 0.5]]
    pair_window_s: float = Field(ge=0)
    chart_window_s: tuple[float, float]
    quote_max_words: int = Field(ge=1)

    @model_validator(mode="after")
    def _zoom(self) -> CloseupsCfg:
        if self.zoom_min > self.zoom_max:
            raise ValueError("closeups.zoom_min must be <= zoom_max")
        return self


class EventsCfg(_Cfg):
    min_cards: int = Field(ge=1)
    max_cards: int = Field(ge=1)
    seconds_per_card: float = Field(gt=0)


class ProviderCfg(_Cfg):
    """An OpenAI-compatible chat-completions server (Ollama, vLLM, any compatible API)."""

    model: str | None = None
    url: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    num_ctx: int | None = Field(default=None, gt=0)  # Ollama only: context window (its default truncates)
    think: bool | None = None  # Ollama only: reasoning models' thinking on/off; None = model default


class AnthropicCfg(_Cfg):
    model: str
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    max_tokens: int = Field(gt=0)
    fallbacks: Literal["default"] | None = "default"  # server-side refusal fallback; null turns it off


class EditorialRulesCfg(_Cfg):
    title_words: tuple[int, int]
    body_max_words: int = Field(gt=0)
    stance_answer_max_words: int = Field(gt=0)
    pull_quote_max_words: int = Field(gt=0)
    anchor_max_words: int = Field(gt=0)
    quote_near_s: float = Field(gt=0)
    meaning_words: list[str]


class EditorialCfg(_Cfg):
    provider: Literal["ollama", "vllm", "anthropic", "openai_compatible", "template"]
    max_retries: int = Field(ge=0, le=3)
    cache: bool
    timeout_s: float = Field(gt=0)
    ollama: ProviderCfg
    vllm: ProviderCfg
    openai_compatible: ProviderCfg
    anthropic: AnthropicCfg
    rules: EditorialRulesCfg


class SlowmoCfg(_Cfg):
    enabled: bool = True
    out_fps: float | None = None
    detail_scale: int = Field(ge=1, le=4)
    detail_pad: float = Field(ge=1)
    detail_fade_frames: int = Field(ge=0)
    detail_feather: float = Field(ge=0, le=0.5)
    jpeg_quality: int = Field(ge=50, le=100)
    esrgan_tile: int = Field(ge=32)
    gpu_id: int = Field(ge=0)


class PickerCfg(_Cfg):
    model_dir: Path
    min_clips: int = Field(ge=2)
    heldout_frac: float = Field(gt=0, lt=1)
    min_eval_pairs: int = Field(ge=1)
    rate_hz: float = Field(gt=0)
    hidden: int = Field(ge=8)
    levels: int = Field(ge=1)
    kernel: int = Field(ge=2)
    dropout: float = Field(ge=0, lt=1)
    epochs: int = Field(ge=1)
    lr: float = Field(gt=0)
    sigma_s: float = Field(gt=0)
    background_weight: float = Field(ge=0)
    negative_weight: float = Field(ge=0)
    span_pad_s: float = Field(ge=0)
    seed: int = 0


class GpuCfg(_Cfg):
    default_max_gb: float = Field(gt=0)
    stage_max_gb: dict[str, float] = {}


class ExportCfg(_Cfg):
    fps: float | None = None
    safe_margin_px: int = Field(ge=0)
    crossfade_s: float = Field(ge=0)
    final_screen_s: float = Field(gt=0)
    slowmo_audio: Literal["mute", "stretch"]
    encoder: Literal["auto", "h264_nvenc", "libx264"]
    quality: int = Field(ge=0, le=51)
    concurrency: int | None = Field(default=None, ge=1)
    jpeg_quality: int = Field(ge=1, le=100)
    keep_frames: bool
    audio_sample_rate: int = Field(gt=0)
    audio_bitrate: str
    audio_fade_s: float = Field(ge=0)
    whoosh_dbfs: float = Field(le=0)
    whoosh_s: float = Field(gt=0)
    sync_tolerance_frames: int = Field(ge=0)
    sync_tolerance_ms: float = Field(ge=0)


class TransparencyCfg(_Cfg):
    """Extras that show how sure each number is. All screens are off by default (the reel shows none)."""
    show_uncertainty: bool = False
    show_base_rates: bool = False
    show_about_screen: bool = False
    about_screen_s: float = Field(gt=0)
    pitch_crosscheck: Literal["auto", "parselmouth", "pyin", "swiftf0"]
    agree_within_pct: float = Field(gt=0)
    noise_window_s: float = Field(gt=0)
    min_samples: int = Field(ge=1)
    bootstrap_samples: int = Field(ge=50)
    bootstrap_block_s: float = Field(gt=0)
    ci: float = Field(gt=0, lt=1)
    high_yaw_deg: float = Field(gt=0, lt=90)


class ValidationPitchCfg(_Cfg):
    trackers: list[Literal["parselmouth", "pyin", "swiftf0"]]
    utterance_s: float = Field(gt=0.5)
    ranges_hz: list[tuple[float, float]]
    snr_db: list[float]
    pink_snr_db: float
    opus_bitrate: str
    creak: float = Field(ge=0, lt=1)
    guard_s: float = Field(ge=0)
    gross_error_pct: float = Field(gt=0)


class ValidationFaceCfg(_Cfg):
    frames: int = Field(ge=1)
    max_yaw_deg: float = Field(gt=0)
    rotations_deg: list[float]
    jpeg_quality: int = Field(ge=1, le=100)
    downscale: list[float]
    blur_sigma: float = Field(gt=0)


class ValidationDataCfg(_Cfg):
    dir: Path
    aflw2000_url: str
    aflw2000_max_images: int = Field(ge=1)
    disfa_dir: Path | None = None
    disfa_frame_step: int = Field(ge=1)


class ValidationCfg(_Cfg):
    pitch: ValidationPitchCfg
    face: ValidationFaceCfg
    datasets: ValidationDataCfg


class Config(_Cfg):
    profile: Literal["fast", "full"]
    paths: PathsCfg
    media: MediaCfg
    ingest: IngestCfg
    transcript: TranscriptCfg
    diarization: DiarizationCfg
    audio: AudioCfg
    shots: ShotsCfg
    face: FaceCfg
    motion: MotionCfg
    creases: CreasesCfg
    body: BodyCfg
    display: DisplayCfg
    debug: DebugCfg
    candidates: CandidatesCfg
    closeups: CloseupsCfg
    slowmo: SlowmoCfg
    picker: PickerCfg
    events: EventsCfg
    editorial: EditorialCfg
    gpu: GpuCfg
    export: ExportCfg
    transparency: TransparencyCfg
    validation: ValidationCfg

    def resolve(self, p: Path) -> Path:
        """Resolve a config path relative to the repo root."""
        return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: Path | None = None, **overrides: object) -> Config:
    """Load config.yaml (default: repo root). Top-level overrides, e.g. profile="full", win."""
    path = path or REPO_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return Config.model_validate(raw)
