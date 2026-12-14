"""The data contract: analysis.json. Single source of truth; `scope types` generates web/src/types/analysis.ts.

Field names are snake_case in Python and camelCase in JSON/TypeScript (alias generator).
Structural checks live here. Editorial checks (quotes verbatim, numbers traceable, banned words,
close-up count) live in the s13 validator, because they need the transcript and config.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel
from pydantic.json_schema import SkipJsonSchema

from scope.channels import BY_NAME, CHANNEL_NAMES

SCHEMA_VERSION = 2


class _M(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


Point = tuple[float, float]
Pronoun = Literal["he", "she", "they"]
CueKind = Literal[
    "brow_raise", "head_tilt", "smile", "pitch_peak", "repetition", "pause", "hedge", "open_hands", "topic_shift"
]
Region = Literal["forehead", "eyes", "mouth", "face", "upper_body"]
EventCategory = Literal[
    "OPENING_WORDS", "TOPIC", "FACIAL_MOVEMENT", "REPETITION",
    "WORD_CHOICE", "QUALIFICATION", "PAUSE", "CLOSING_POSITION",
]
ShotKind = Literal["guest", "wide", "cutaway"]
OverlayKind = Literal["creases", "lensLine", "lipContour", "headAxes", "handsSplit", "none"]
ChartKind = Literal["audioLevel", "lensTilt", "mouthMotion", "auIntensity"]


class Span(_M):
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)

    @model_validator(mode="after")
    def _order(self) -> Span:
        if self.end_s < self.start_s:
            raise ValueError(f"endS {self.end_s} < startS {self.start_s}")
        return self


class Source(_M):
    file: str
    duration_s: float = Field(gt=0)
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    # Optional on-screen source credit, e.g. "Video: VOA Africa (public domain)". Not in the reel,
    # so it is shown only when set with `scope analyze --credit`.
    credit: str | SkipJsonSchema[None] = Field(default=None, min_length=1, max_length=120)


class Guest(_M):
    speaker_id: str
    face_track_id: int
    pitch_baseline_hz: float = Field(gt=0)
    pronoun: Pronoun = "they"


class TracksMeta(_M):
    file: Literal["tracks.f32"] = "tracks.f32"
    num_channels: int = Field(gt=0)
    num_frames: int = Field(gt=0)
    channel_names: list[str]

    @model_validator(mode="after")
    def _names(self) -> TracksMeta:
        if len(self.channel_names) != self.num_channels:
            raise ValueError("channelNames length must equal numChannels")
        unknown = [n for n in self.channel_names if n not in BY_NAME]
        if unknown:
            raise ValueError(f"channels not in channels.py: {unknown}")
        order = [CHANNEL_NAMES.index(n) for n in self.channel_names]
        if order != sorted(order) or len(set(order)) != len(order):
            raise ValueError("channelNames must follow channels.py order without duplicates")
        return self


class Word(_M):
    text: str
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    speaker_id: str
    peak_f0_hz: float | SkipJsonSchema[None] = None
    syllables: int = Field(ge=0)
    is_hedge: bool | SkipJsonSchema[None] = None
    is_disfluency: bool | SkipJsonSchema[None] = None


class Turn(Span):
    speaker_id: str


class Shot(Span):
    kind: ShotKind


class QuietRule(_M):
    """The quiet-interval rule from config.yaml, shown under the timeline ("below −40 dBFS for at least 0.25 s")."""

    below_dbfs: float
    min_s: float = Field(gt=0)


class Audio(_M):
    hop_s: Literal[0.01] = 0.01
    quiet_rule: QuietRule
    f0_hz: list[float | None]
    level_dbfs: list[float]
    syllable_rate: list[float]

    @model_validator(mode="after")
    def _lengths(self) -> Audio:
        n = len(self.level_dbfs)
        if len(self.f0_hz) != n or len(self.syllable_rate) != n:
            raise ValueError("audio.f0Hz, levelDbfs and syllableRate must have the same length")
        return self


class EvidenceStats(_M):
    """How common and how sure one moment is (scope.quality, written by s15). Shown only with the transparency
    switches; never passed to the editorial model, so generated text never cites it."""

    kind_count: int = Field(ge=1)  # moments of this kind the rules found in the whole clip (before selection)
    kind_per_min: float | SkipJsonSchema[None] = Field(default=None, ge=0)  # per minute of guest speech
    plus_minus: float | SkipJsonSchema[None] = Field(default=None, ge=0)  # +- of the headline number, its unit
    range_lo: float | SkipJsonSchema[None] = None  # interval of the headline number (transparency.ci)
    range_hi: float | SkipJsonSchema[None] = None


class EvidenceItem(Span):
    id: str = Field(pattern=r"^ev_\d{2,}$")
    cue_kind: CueKind
    region: Region
    at_s: float = Field(ge=0)
    score: float
    metrics: dict[str, float | str]
    stats: EvidenceStats | SkipJsonSchema[None] = None


class EventCard(_M):
    category: EventCategory
    at_s: float = Field(ge=0)
    title: str = Field(min_length=1)
    body: str = Field(min_length=1)
    evidence_ids: list[str]


class Vector(_M):
    from_: Point = Field(alias="from")
    to: Point
    label: str | SkipJsonSchema[None] = None


class Label(_M):
    text: str
    at: Point


class Overlay(_M):
    kind: OverlayKind
    polylines: list[list[Point]]
    vectors: list[Vector] | SkipJsonSchema[None] = None
    labels: list[Label]


class Metric(_M):
    value: str
    label: str


class Chart(_M):
    kind: ChartKind
    window_s: Point


class WiderView(_M):
    at_s: float = Field(ge=0)
    label: str


class SlowClip(_M):
    """Interpolated lead-in frames for a close-up's SLOWING section (full profile, display only).
    Frame i shows source time t0S + i * stepS; the last frame is at or just before freezeS. `detail` frames are a
    sharper (Real-ESRGAN) layer covering `detailBox` in source pixels, drawn over the full frame."""

    t0_s: float = Field(ge=0)
    step_s: float = Field(gt=0)
    frames: list[str] = Field(min_length=2)
    detail: list[str] | SkipJsonSchema[None] = None
    detail_box: tuple[float, float, float, float] | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _detail(self) -> SlowClip:
        if (self.detail is None) != (self.detail_box is None):
            raise ValueError("detail and detailBox go together")
        if self.detail is not None and len(self.detail) != len(self.frames):
            raise ValueError("one detail frame per frame")
        return self


class CloseUp(_M):
    index: int = Field(ge=1)
    at_s: float = Field(ge=0)
    freeze_s: float = Field(ge=0)
    slow_rate: Literal[0.125, 0.25, 0.5]
    slow_clip: SlowClip | SkipJsonSchema[None] = None
    freeze_image: str | SkipJsonSchema[None] = None
    region: Region
    crop_box: tuple[float, float, float, float]
    overlay: Overlay
    caption: str
    title: str = Field(min_length=1)
    quote: str
    observation: str
    possible_meaning: str
    metric: Metric
    chart: Chart
    wider_view: WiderView | SkipJsonSchema[None] = None
    hold_s: float = Field(gt=0)
    evidence_ids: list[str]

    @model_validator(mode="after")
    def _times(self) -> CloseUp:
        if self.freeze_s < self.at_s:
            raise ValueError("freezeS must not be before atS")
        x, y, w, h = self.crop_box
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            raise ValueError("cropBox must be [x, y, w, h] with positive size")
        sc = self.slow_clip
        if sc is not None and sc.t0_s + (len(sc.frames) - 1) * sc.step_s > self.freeze_s + 1e-3:
            raise ValueError("slowClip runs past freezeS: the freeze frame is always the real source frame")
        return self


class PullQuote(_M):
    text: str = Field(min_length=1)
    at_s: float = Field(ge=0)
    image: str | SkipJsonSchema[None] = None  # PNG still of the speaker when the quote starts (final screen)
    face_box: tuple[float, float, float, float] | SkipJsonSchema[None] = None  # guest face in that still, source px


class FinalResult(_M):
    # Literal type: no config, flag or prompt can make it anything else.
    lie_verdict: Literal["Inconclusive"] = "Inconclusive"
    stance_question: str
    stance_answer: str
    stance_summary: str
    pull_quote: PullQuote


class Timing(_M):
    """Edit-list timings from config.yaml (closeups.*, export.*), so the player computes the same output timeline
    in the web and in Remotion."""

    resume_ramp_s: float = Field(ge=0)
    overlay_draw_s: float = Field(ge=0)
    crossfade_s: float = Field(ge=0)
    final_screen_s: float = Field(gt=0)


class PitchQuality(_M):
    tracker: str
    crosscheck: str  # the second, independent tracker
    agree_within_pct: float = Field(gt=0)
    agree_pct: float | SkipJsonSchema[None] = Field(default=None, ge=0, le=100)  # frames within agree_within_pct
    joint_frames: int = Field(ge=0)  # 10 ms frames both trackers measured
    median_abs_diff_hz: float | SkipJsonSchema[None] = Field(default=None, ge=0)
    baseline_lo_hz: float | SkipJsonSchema[None] = None  # interval of the guest's median pitch
    baseline_hi_hz: float | SkipJsonSchema[None] = None


class FaceQuality(_M):
    tilt_median_unc_deg: float | SkipJsonSchema[None] = Field(default=None, ge=0)
    mouth_median_unc_px_fr: float | SkipJsonSchema[None] = Field(default=None, ge=0)
    high_yaw_pct: float | SkipJsonSchema[None] = Field(default=None, ge=0, le=100)  # face frames turned past ...
    high_yaw_deg: float = Field(gt=0)  # ... this yaw


class BaseRate(_M):
    cue_kind: CueKind
    found: int = Field(ge=0)  # found by the rules in the whole clip
    shown: int = Field(ge=0)  # kept as evidence
    per_min: float | SkipJsonSchema[None] = Field(default=None, ge=0)  # found per minute of guest speech


class Transparency(_M):
    """How sure each number is (config transparency.*, analyze --transparency). The screens are off by default:
    with every show_* false the player draws exactly the reel."""

    show_uncertainty: bool
    show_base_rates: bool
    show_about_screen: bool
    about_screen_s: float = Field(gt=0)
    ci: float = Field(gt=0, lt=1)
    guest_speech_min: float = Field(ge=0)
    pitch: PitchQuality
    face: FaceQuality
    base_rates: list[BaseRate]


class Analysis(_M):
    version: Literal[2] = SCHEMA_VERSION
    source: Source
    question: str = Field(min_length=1)
    guest: Guest
    tracks_meta: TracksMeta
    words: list[Word]
    turns: list[Turn]
    quiet_intervals: list[Span]
    shots: list[Shot]
    audio: Audio
    evidence: list[EvidenceItem]
    events: list[EventCard]
    close_ups: list[CloseUp]
    final: FinalResult
    timing: Timing
    transparency: Transparency | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _consistency(self) -> Analysis:
        dur = self.source.duration_s
        expected_frames = math.floor(dur * self.source.fps + 0.5)
        if abs(self.tracks_meta.num_frames - expected_frames) > 1:
            raise ValueError(f"tracksMeta.numFrames {self.tracks_meta.num_frames} != ~{expected_frames}")

        def check_time(where: str, t: float) -> None:
            if t > dur + 1e-6:
                raise ValueError(f"{where} at {t:.3f}s is past the end ({dur:.3f}s)")

        for w in self.words:
            check_time(f"word {w.text!r}", w.end_s)
        for sp in (*self.turns, *self.quiet_intervals, *self.shots, *self.evidence):
            check_time(type(sp).__name__, sp.end_s)

        ids = [e.id for e in self.evidence]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate evidence ids")
        known = set(ids)
        for owner in (*self.events, *self.close_ups):
            missing = [i for i in owner.evidence_ids if i not in known]
            if missing:
                raise ValueError(f"{type(owner).__name__} cites unknown evidence {missing}")
            check_time(type(owner).__name__, owner.at_s)

        idx = [c.index for c in self.close_ups]
        if idx != list(range(1, len(idx) + 1)):
            raise ValueError("closeUps must be numbered 1..n in order")
        times = [c.at_s for c in self.close_ups]
        if times != sorted(times):
            raise ValueError("closeUps must be in time order")
        return self

    # --- IO -----------------------------------------------------------------------------------
    def to_json(self) -> str:
        return self.model_dump_json(by_alias=True, exclude_none=True, indent=2)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> Analysis:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _clean(node: object, keep_title: bool = False) -> object:
    """Drop per-property titles and null defaults so the TS generator emits plain fields."""
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            # A field with a real default is always serialised, so it is required for readers.
            # Only `= None` fields (dumped with exclude_none) stay optional.
            req = list(node.get("required", []))
            req += [k for k, v in props.items() if v.get("default", None) is not None and k not in req]
            node = {**node, "required": req}
        if "prefixItems" in node:
            # json-schema-to-typescript understands draft-07 tuples, not 2020-12 prefixItems.
            node = {k: v for k, v in node.items() if k != "prefixItems"} | {
                "items": node["prefixItems"], "additionalItems": False,
            }
        out = {}
        for k, v in node.items():
            if k == "title" and not keep_title:
                continue
            if k == "default" and v is None:
                continue
            if k == "$defs":
                out[k] = {name: _clean(d, keep_title=True) for name, d in v.items()}
            elif k == "properties" and isinstance(v, dict):
                # field names are data here: a field called "title" must survive the title stripping
                out[k] = {name: _clean(d) for name, d in v.items()}
            else:
                out[k] = _clean(v)
        return out
    if isinstance(node, list):
        return [_clean(v) for v in node]
    return node


def json_schema() -> dict:
    """JSON Schema of analysis.json, as serialised (camelCase).

    Optional fields use `T | SkipJsonSchema[None] = None`: absent in JSON (dumped with exclude_none),
    `field?: T` in TypeScript.
    """
    raw = Analysis.model_json_schema(by_alias=True, mode="serialization")
    return _clean(raw, keep_title=True)  # type: ignore[return-value]
