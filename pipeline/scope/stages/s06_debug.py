"""s06 debug plots: level + quiet intervals, guest pitch + baseline, speaker turns + words, speaking rate.

One overview PNG plus one PNG per 15 s page, all on the same time axis so misalignment is visible.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scope.job import Job  # noqa: E402

PAGE_S = 15.0
GUEST_C = "#7fae2e"
OTHER_C = "#8a8f98"
QUIET_C = "#d68d6e"


def _figure(job: Job, words: list[dict], dia: dict, a: dict, t0: float, t1: float, title: str, width: float):
    hop = a["hopS"]
    t = np.arange(a["n"]) * hop
    sel = (t >= t0) & (t <= t1)
    level = np.asarray(a["levelDbfs"])
    f0 = np.array([np.nan if v is None else v for v in a["f0Hz"]])
    rate = np.asarray(a["syllableRate"])
    guest = a["guestSpeakerId"]
    q = job.cfg.audio

    fig, ax = plt.subplots(4, 1, figsize=(width, 9), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1.6, 1.3, 0.8]})
    for axis in ax:
        for iv in a["quietIntervals"]:
            if iv["endS"] >= t0 and iv["startS"] <= t1:
                axis.axvspan(iv["startS"], iv["endS"], color=QUIET_C, alpha=0.18, lw=0)
        for o in dia["overlaps"]:
            if o["endS"] >= t0 and o["startS"] <= t1:
                axis.axvspan(o["startS"], o["endS"], color="k", alpha=0.08, lw=0, hatch="//")

    ax[0].plot(t[sel], level[sel], lw=0.8, color="#3b6e8f")
    ax[0].axhline(q.quiet_dbfs, ls="--", lw=0.8, color=QUIET_C)
    ax[0].set_ylabel("level dBFS")
    ax[0].set_ylim(max(-90, float(np.nanmin(level[sel])) - 3) if sel.any() else -90, 0)
    ax[0].text(0.995, 0.04, f"quiet: < {q.quiet_dbfs:g} dBFS for >= {q.quiet_min_s:g} s (shaded)",
               transform=ax[0].transAxes, ha="right", fontsize=8, color=QUIET_C)

    ax[1].plot(t[sel], f0[sel], ".", ms=2.2, color=GUEST_C)
    if a["baselineHz"]:
        ax[1].axhline(a["baselineHz"], lw=1, color="k", alpha=0.6)
        ax[1].text(t0, a["baselineHz"], f" median {a['baselineHz']:.0f} Hz", va="bottom", fontsize=8)
    for lim in (a["pitchFloorHz"], a["pitchCeilingHz"]):
        ax[1].axhline(lim, ls=":", lw=0.7, color="grey")
    for w, p, spk in zip(words, a["wordPeakF0Hz"], dia["wordSpeakers"], strict=True):
        if p is not None and spk == guest and t0 <= w["startS"] <= t1:
            ax[1].plot([w["startS"], w["endS"]], [p, p], lw=1.2, color="#2c5d14")
    ax[1].set_ylabel(f"guest F0 Hz\n({a['rangeMode']} {a['pitchFloorHz']:.0f}-{a['pitchCeilingHz']:.0f})")
    voiced = f0[sel & ~np.isnan(f0)]
    if voiced.size:
        ax[1].set_ylim(max(0, voiced.min() * 0.85), voiced.max() * 1.1)

    speakers = sorted({tr["speakerId"] for tr in dia["turns"]})
    for tr in dia["turns"]:
        y = speakers.index(tr["speakerId"])
        c = GUEST_C if tr["speakerId"] == guest else OTHER_C
        ax[2].barh(y, tr["endS"] - tr["startS"], left=tr["startS"], height=0.5, color=c, alpha=0.85)
    ax[2].set_yticks(range(len(speakers)), [s + (" (guest)" if s == guest else "") for s in speakers],
                     fontsize=8)
    ax[2].set_ylim(-0.6, len(speakers) + 1.6)
    visible = [w for w in words if w["endS"] >= t0 and w["startS"] <= t1]
    dense = len(visible) / max(t1 - t0, 1e-6) > 1.2 * (width / 16)
    for i, w in enumerate(visible):
        y = len(speakers) + (0.3 if i % 2 else 0.9)
        ax[2].plot([w["startS"], w["endS"]], [y - 0.15, y - 0.15], lw=2, color="#444" if w["aligned"] else "red")
        label = w["text"] + ("*" if w["isHedge"] else "") + ("~" if w["isDisfluency"] else "")
        ax[2].text(w["startS"], y, label, fontsize=7 if dense else 8, rotation=45 if dense else 0, va="bottom")
    ax[2].set_ylabel("turns / words")

    ax[3].plot(t[sel], rate[sel], lw=0.9, color="#6b4f9e")
    ax[3].set_ylabel("syll/s")
    ax[3].set_xlabel("time (s), t = 0 at the first video frame")
    ax[3].set_xlim(t0, t1)
    fig.suptitle(title + "    * hedge   ~ filler   red = word time interpolated   hatched = overlap", fontsize=10)
    fig.tight_layout()
    return fig


def plot_audio(job: Job, words: list[dict], dia: dict, a: dict) -> list:
    dur = a["n"] * a["hopS"]
    out = []
    title = (f"{job.clip.name}  |  guest {a['guestSpeakerId']}  |  baseline "
             f"{a['baselineHz'] or 0:.0f} Hz  |  {len(a['quietIntervals'])} quiet intervals")
    fig = _figure(job, words, dia, a, 0, dur, title, width=min(60, max(16, dur * 0.35)))
    p = job.debug_dir / "s06_audio_overview.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    out.append(p)
    for k in range(math.ceil(dur / PAGE_S)):
        t0, t1 = k * PAGE_S, min(dur, (k + 1) * PAGE_S)
        fig = _figure(job, words, dia, a, t0, t1, f"{title}  |  {t0:.0f}-{t1:.0f} s", width=18)
        p = job.debug_dir / f"s06_audio_p{k + 1:02d}.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        out.append(p)
    return out
