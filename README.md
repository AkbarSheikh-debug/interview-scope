# Interview Scope

**Measure, don't guess.** Interview Scope takes an interview clip and a question, and produces an annotated
replay: live voice pitch, lens tilt and mouth motion, notes on single moments, close-ups that freeze on a cue,
and a final answer to "Did they lie?" that is always **Inconclusive**.

![Interview Scope demo: live readouts, a frozen close-up on raised eyebrows, and the Inconclusive final screen](docs/demo.gif)

<sub>Demo clip: VOA Africa, Antonio Rüdiger interview (public domain, via Wikimedia Commons).</sub>

## Why "Inconclusive"?

Voice and facial cues can't tell you whether someone is lying. Interview Scope shows what can be measured,
says what each cue *might* mean, and never gives a verdict. That rule is built into the code:

- **Always Inconclusive.** The verdict is a literal type in the schema, with no setting to change it.
- **Every number is measured.** Each number on screen comes from the source frames and audio and traces back to
  an evidence id. The text layer (a template by default, or an optional LLM) writes words only, never numbers.
- **Generated text is checked.** A validator rejects loaded words such as "lie", "nervous", "guilty" or
  "reveals" (the full list is in `pipeline/scope/rules.py`).
- **No folk signals.** It does not compute or show gaze aversion, blink rate, self-touching or
  micro-expression labels.

## What you get

- **A web player** (React and TypeScript) that replays the answer with the live readouts, the event cards,
  and the close-ups with freeze frames, crop overlays and the final screen.
- **MP4 exports** in 16:9 (`wide`) and 9:16 (`vertical`), rendered frame by frame with Remotion and
  checked for A/V sync.
- **A review mode** (`?mode=train`) for marking good and bad moments. Those marks can train an optional
  learned moment picker.
- **Optional transparency extras** (`--transparency`), off by default:
  - a ± margin on pitch, tilt and mouth readouts, and a 95% range on brow raises;
  - base rates on each card and close-up (for example "1 of 25 · 9.8/min": one of 25 brow raises in the clip);
  - an "About these numbers" screen after the final result that lists tracker agreement, the baseline's
    confidence interval, tilt scatter, how often the head is turned away, and the limits of the analysis.

## How it works

A Python pipeline runs on the clip. Each stage caches its results in `cache/<clip-hash>/` and can run on its own.

| Stage | What it does |
| --- | --- |
| s01 ingest | Makes a working copy at the source frame rate, plus 16 kHz mono audio aligned to the first frame |
| s03 transcript | WhisperX transcription with word timing |
| s04/s05 shots and speakers | Detects shot cuts; pyannote diarization finds the guest's turns |
| s06 audio | Pitch (Praat, pYIN or SwiftF0), level and quiet intervals, measured against the guest's own baseline |
| s06b quality | Runs a second pitch tracker as a cross-check and measures per-frame uncertainty for pitch, tilt and mouth |
| s07–s10 face and body | MediaPipe face and hand landmarks, head-stabilised mouth motion, forehead creases, lens tilt |
| s11 candidates | Ranks candidate moments with rules (or the optional learned picker) |
| s12/s13 editorial | Writes words for the cards and close-ups, then a code validator checks them against the evidence |
| s14 close-ups | Chooses freeze frames, crops and overlays |
| s15 pack | Writes `out/<clip-id>/analysis.json`, `tracks.f32` and the media the player and exporter read |

There are two profiles:

- **fast** (the default) produces everything above.
- **full** adds voice isolation (HDemucs), face identity and active-speaker detection for clips with cutaways,
  and an interpolated slow-motion lead-in for each close-up (RIFE and Real-ESRGAN, used for display only;
  measurements never use interpolated frames).

## Requirements

- **Python 3.12** with [uv](https://docs.astral.sh/uv/).
- **Node.js 20+** for the player and exporter.
- **An NVIDIA GPU** is recommended. The lockfile uses CUDA 12.8 PyTorch wheels, which also cover RTX 50-series
  cards. Each GPU stage runs inside a VRAM-capped context and unloads its model when it finishes.
- **A Hugging Face token** for pyannote speaker diarization. Accept the terms of
  `pyannote/speaker-diarization-community-1` and `pyannote/segmentation-3.0` first. Without them, the pipeline
  falls back to one speaker and finds the guest by matching face and voice.
- ffmpeg comes bundled through `imageio-ffmpeg`, so you don't need a system install.

Development was on Windows 11; the commands are the same on Linux and macOS.

## Quick start

```bash
git clone https://github.com/AkbarSheikh-debug/interview-scope.git
cd interview-scope

uv sync                                   # Python environment
npm --prefix web install                  # player
npm --prefix render install               # MP4 exporter

cp .env.example .env                      # then set HF_TOKEN in .env
uv run scope doctor                       # checks GPU, models, ffmpeg and tokens
```

Analyse the sample interview:

```bash
uv run scope fixtures --real              # downloads the public-domain VOA clip (SHA-256 checked)
uv run scope analyze fixtures/real/voa_rudiger_part2.webm \
  --question "Where do you see your foundation in Sierra Leone within the next five years?" \
  --credit "Video: VOA Africa (public domain)"
```

Watch it in the player:

```bash
npm --prefix web run dev                  # open http://localhost:5173/?clip=<clip-id>
```

Export the MP4s (both layouts, into `out/<clip-id>/`):

```bash
uv run scope render                       # latest analysed clip; or: scope render <clip-id> --layout wide
```

On the first run, the model weights download into `models/` inside the repo, never into a user-wide cache.

## Commands

| Command | Purpose |
| --- | --- |
| `uv run scope doctor [--strict]` | Checks the environment and reports which optional parts are ready |
| `uv run scope analyze CLIP --question "..." [--profile fast\|full] [--guest SPEAKER_XX] [--pronoun he\|she\|they] [--credit "..."] [--transparency]` | Runs the pipeline on a clip |
| `uv run scope analyze ... --only s06` / `--force s03\|all` | Runs or re-runs single stages |
| `uv run scope render [clip-id] [--layout wide\|vertical] [--frames A-B] [--check]` | Exports MP4s (both layouts by default) and checks A/V sync |
| `uv run scope fixtures [--real]` | Generates the synthetic test clips, or downloads the real ones |
| `uv run scope validate [--only pitch_synthetic,...] [--clip <clip-id>] [--download-datasets]` | Accuracy report in `docs/VALIDATION.md` |
| `uv run scope train [--allow-few]` | Trains the learned moment picker from review-mode marks (needs 30+ reviewed clips) |
| `uv run scope types` | Regenerates the TypeScript types after a schema change |
| `uv run scope test` | Runs the Python test suite |

## How accurate are the measurements?

`uv run scope validate` tests each measurement against a known answer and writes
[docs/VALIDATION.md](docs/VALIDATION.md). From the current report:

- **Pitch** on synthetic speech with a known pitch: median error about 0.3–0.6% for every tracker, through
  noise, Opus compression and phone-band audio. pYIN stops detecting voiced speech at 0 dB white noise.
- **Two pitch trackers on real interviews** agree within 10% on 95–98% of frames.
- **Head tilt** against a known rotation: 0.27° average error.
- **Robustness:** heavy JPEG, downscaling and blur move brow readings by ≤0.13 SD on average and mouth motion
  by 6–19%.

These tests check whether a number is *accurate*, not what it *means*. No test here shows that any cue tells
whether someone is lying.

Fast mode follows the guest by colour. On broadcast edits with a presenter in shot, use `--profile full`,
which tracks the guest by face identity and active speaker.

## Configuration

Every threshold lives in `config.yaml`. Secrets live only in `.env`.

The editorial text comes from a template by default, which works offline and needs no model. You can switch
`editorial.provider` to `ollama`, `vllm`, `anthropic` or any `openai_compatible` server. Whichever provider
writes the text, it still passes the same validator.

## Tests

```bash
uv run scope test                         # fast Python tests
npm --prefix web test                     # player tests (Vitest), including screen snapshots
SCOPE_SLOW=1 uv run pytest pipeline/tests/test_real_e2e.py   # end to end on the real interview
```

## Licences and responsible use

The code is under the [MIT License](LICENSE). Some components have their own terms, listed in
[MODELS.md](MODELS.md):

- **Praat / Parselmouth** (the default pitch tracker) is GPL-3.0. For a build you distribute or sell, set
  `audio.pitch_tracker: pyin`.
- **The full profile** uses models whose licences are non-commercial or unclear: RIFE, Real-ESRGAN, the RAFT
  weights and SwiftF0's training data. Use the **fast** profile for anything commercial.
- **pyannote community-1** is CC-BY-4.0, so credit it where you publish output.
- **AFLW2000-3D** (an optional `scope validate` dataset, downloaded only with `--download-datasets`) is
  non-commercial. DISFA needs a licence request from its authors.
- **Remotion** has its own licence: it is free for individuals and small teams, and larger companies need a
  company licence.

This is a tool for looking closely at what people say and how they say it, **not a lie detector**. Don't present
its output as evidence about anyone's honesty. Only analyse footage you have the rights to use, and consider
the people in it.

Optional hardware comparison: [MemryX face-region QA](docs/MX3-ROI-QA.md).
