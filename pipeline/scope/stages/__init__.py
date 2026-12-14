"""Stage registry, in run order. Later phases append their stages here."""

from __future__ import annotations

import warnings

from scope.job import Stage

# pyannote tries to load torchcodec's FFmpeg DLLs at import and prints a long traceback when they are
# missing. We never decode files through it (audio is passed in memory), so the warning is noise.
warnings.filterwarnings("ignore", message=r"(?s).*torchcodec.*", category=UserWarning)


def all_stages() -> list[Stage]:
    from scope.stages import (
        s01_ingest,
        s02_isolate,
        s03_transcript,
        s04_identity,
        s04_shots,
        s05_asd,
        s05_diarize,
        s06_audio,
        s06b_quality,
        s07_face,
        s07_guest,
        s08_motion,
        s09_creases,
        s10_body,
        s11_candidates,
        s12_editorial,
        s13_validate,
        s14_closeups,
        s14b_slowmo,
        s15_pack,
    )

    # s06 runs after the vision stages: its pitch uses the final guest lock from s07_guest. s06b_quality adds
    # the "+-" of each readout (it never changes a measurement). s04_identity and
    # s05_asd need s07_face's detections. Stages marked full_only are skipped in the fast profile.
    return [s01_ingest.STAGE, s02_isolate.STAGE, s03_transcript.STAGE, s04_shots.STAGE, s05_diarize.STAGE,
            s07_face.STAGE, s04_identity.STAGE, s05_asd.STAGE, s07_guest.STAGE, s08_motion.STAGE,
            s09_creases.STAGE, s10_body.STAGE, s06_audio.STAGE, s06b_quality.STAGE,
            s11_candidates.STAGE, s12_editorial.STAGE, s13_validate.STAGE,
            s14_closeups.STAGE, s14b_slowmo.STAGE, s15_pack.STAGE]


def stage_names() -> list[str]:
    return [s.name for s in all_stages()]


def resolve(names: list[str]) -> list[str]:
    """Accept short names: 's06' -> 's06_audio'."""
    known = stage_names()
    out = []
    for n in names:
        exact = [k for k in known if k == n]
        match = exact or [k for k in known if k.split("_")[0] == n]
        if len(match) != 1:
            raise ValueError(f"unknown stage {n!r}; known: {', '.join(known)}")
        out.append(match[0])
    return out
