"""s07 debug: who is on screen, whose mouth moves, who each word was given to, shot kinds. 30 s pages."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scope.job import Job  # noqa: E402

PAGE_S = 30.0
KIND_C = {"guest": "#7fae2e", "wide": "#3b6e8f", "cutaway": "#d68d6e"}


def plot_guest(job: Job, face: dict, guest: dict, activity: dict[int, np.ndarray], words: list[dict]) -> list:
    fps = job.read_json("ingest.json")["fps"]
    nf = face["numFrames"]
    dur = nf / fps
    t = np.arange(nf) / fps
    gid = face["guestIdentity"]
    speakers = sorted({s for s in guest["wordSpeakers"] if s})
    colours = plt.get_cmap("tab10")
    out = []
    for k in range(math.ceil(dur / PAGE_S)):
        t0, t1 = k * PAGE_S, min(dur, (k + 1) * PAGE_S)
        fig, ax = plt.subplots(3, 1, figsize=(18, 7.5), sharex=True, gridspec_kw={"height_ratios": [0.7, 1.6, 1.3]})
        for s in face["shots"]:
            ax[0].axvspan(s["startS"], s["endS"], color=KIND_C[s["kind"]], alpha=0.5)
            if t0 <= s["startS"] <= t1:
                ax[0].text(s["startS"], 0.5, f" {s['kind']}", va="center", fontsize=8)
        ax[0].set_yticks([])
        ax[0].set_ylabel("shot kind")
        sel = (t >= t0) & (t <= t1)
        for i, act in activity.items():
            lab = f"identity {i}" + (" (guest)" if i == gid else "")
            ax[1].plot(t[sel], act[sel], lw=1.4 if i == gid else 0.9, label=lab, color=colours(i % 10))
        ax[1].set_ylabel("mouth activity\n(lip gap / eye dist., rolling std)")
        ax[1].legend(loc="upper right", fontsize=8)
        for w, spk in zip(words, guest["wordSpeakers"], strict=True):
            if w["endS"] < t0 or w["startS"] > t1 or spk is None:
                continue
            y = speakers.index(spk)
            ax[2].plot([w["startS"], w["endS"]], [y, y], lw=6, solid_capstyle="butt",
                       color="#2c5d14" if spk == guest["guestSpeakerId"] else "#8a8f98")
        for i, wd in enumerate(w for w in words if t0 <= w["startS"] <= t1):
            ax[2].text(wd["startS"], len(speakers) - 0.4 + 0.35 * (i % 2), wd["text"], fontsize=6.5, rotation=40)
        ax[2].set_yticks(range(len(speakers)),
                         [s + (" = guest" if s == guest["guestSpeakerId"] else "") for s in speakers], fontsize=8)
        ax[2].set_ylim(-0.7, len(speakers) + 0.9)
        ax[2].set_ylabel("word speaker")
        ax[2].set_xlim(t0, t1)
        ax[2].set_xlabel("time (s)")
        fig.suptitle(f"{job.clip.name} | guest lock: {guest['method']} | guest identity {gid} "
                     f"({guest['guestSpeakerId']}) | {t0:.0f}-{t1:.0f} s", fontsize=10)
        fig.tight_layout()
        p = job.debug_dir / f"s07_guest_p{k + 1:02d}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        out.append(p)
    return out
