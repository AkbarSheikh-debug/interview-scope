"""`scope` command line. Windows has no make, so every task lives here."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv

from scope import REPO_ROOT

load_dotenv(REPO_ROOT / ".env")
# Model weights live in models/ (gitignored), not the user-wide caches.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "hf"))
os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "models" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows without developer mode

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Interview Scope pipeline.")

_MARK = {"ok": "[ ok ]", "warn": "[warn]", "fail": "[FAIL]", "skip": "[skip]"}


@app.command()
def doctor(
    strict: bool = typer.Option(False, help="Treat warnings as failures."),
    bench: bool = typer.Option(True, help="Write debug/benchmark.json."),
) -> None:
    """Check the environment and time what exists so far."""
    from scope.doctor import exit_code, run_doctor

    checks, report = run_doctor(strict=strict, bench=bench)
    width = max(len(c.name) for c in checks)
    for c in checks:
        typer.echo(f"{_MARK[c.status]} {c.name.ljust(width)}  {c.detail}  (phase {c.phase})")
    if report:
        typer.echo(f"\nReport: {report.relative_to(REPO_ROOT).as_posix()}")
    code = exit_code(checks, strict)
    typer.echo("doctor: PASS" if code == 0 else "doctor: FAIL")
    raise typer.Exit(code)


@app.command()
def analyze(
    clip: Path = typer.Argument(..., exists=True, dir_okay=False, help="Interview clip (video with audio)."),
    question: str = typer.Option(None, "--question", "-q", help="The question that was asked."),
    profile: str = typer.Option(None, help="fast | full (default: config.yaml)."),
    pronoun: str = typer.Option("they", help="he | she | they: fills the fixed copy."),
    guest: str = typer.Option(None, help="Force the guest speaker id, e.g. SPEAKER_01."),
    credit: str = typer.Option(None, help='On-screen source credit, e.g. "Video: VOA (public domain)"; '
                               'kept for the clip, "" removes it.'),
    transparency: bool = typer.Option(None, "--transparency/--no-transparency",
                                      help="Show how sure each number is: +- on readouts, base rates, and an "
                                      "'About these numbers' screen (kept for the clip; off = the reel)."),
    only: list[str] = typer.Option(None, help="Stages to run: --only s06 --only s11, or --only s06,s11."),
    force: list[str] = typer.Option(None, help="Stages to rerun even if cached (repeat or comma-separate); 'all'."),
    debug: bool = typer.Option(True, help="Write debug plots to debug/<clip-id>/."),
    editorial: str = typer.Option(None, help="Editorial provider for this run: ollama | vllm | anthropic | "
                                  "openai_compatible | template (default: config.yaml)."),
) -> None:
    """Run the pipeline stages on a clip."""
    from scope.config import load_config
    from scope.job import Job, run_stages
    from scope.stages import all_stages, resolve, stage_names

    if pronoun not in ("he", "she", "they"):
        raise typer.BadParameter("pronoun must be he, she or they")
    cfg = load_config(profile=profile)
    if editorial:
        cfg = cfg.model_copy(update={"editorial": cfg.editorial.model_copy(update={"provider": editorial})})
        cfg = type(cfg).model_validate(cfg.model_dump())
    job = Job(clip=clip, cfg=cfg, question=question, pronoun=pronoun, guest=guest, credit=credit,
              transparency=transparency, debug=debug, log=typer.echo)
    typer.echo(f"clip {clip.name} -> cache/{job.clip_id} (profile {cfg.profile})")
    only_names = [x for o in (only or []) for x in o.split(",") if x]
    force_names = [x for o in (force or []) for x in o.split(",") if x]
    only_list = resolve(only_names) if only_names else None
    force_set = set(stage_names()) if "all" in force_names else set(resolve(force_names)) if force_names else set()
    summary = run_stages(job, all_stages(), only=only_list, force=force_set)
    for name, s in summary.items():
        typer.echo(f"  {name}: {s}")
    typer.echo(f"cache: {job.cache.relative_to(REPO_ROOT).as_posix()}")
    if debug:
        typer.echo(f"debug: {job.debug_dir.relative_to(REPO_ROOT).as_posix()}")


@app.command("mx3-qa")
def mx3_qa(
    job_cache: Path = typer.Argument(..., exists=True, file_okay=False, help="Scope cache for the working copy."),
    evidence: Path = typer.Argument(..., exists=True, dir_okay=False, help="External hardware-only ROI report."),
    output: Path = typer.Option(..., "--output", dir_okay=False, help="New JSON QA report (never overwrites)."),
    min_iou: float = typer.Option(0.35, help="Minimum overlap for comparison."),
) -> None:
    """Compare optional MX3 regions with native dense face geometry; never change analysis."""
    import json

    from scope.mx3_qa import compare_cache

    try:
        result = compare_cache(job_cache, evidence, min_iou)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"MX3 ROI QA failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    matched = sum(row["status"] == "matched_geometry" for row in result["frames"])
    typer.echo(f"MX3 ROI QA: {matched}/{len(result['frames'])} requested frames matched native geometry")
    typer.echo(f"Report: {output}")




@app.command()
def render(
    clip: str = typer.Argument(None, help="Clip id in out/ (default: the most recently packed bundle)."),
    layout: list[str] = typer.Option(None, help="wide | vertical (repeat or comma-separate; default both)."),
    frames: str = typer.Option(None, help="Render only output frames A-B (inclusive), e.g. 2400-2600."),
    check: bool = typer.Option(False, "--check", help="Only re-run the A/V sync check on the existing MP4s."),
) -> None:
    """Export the annotated replay as 16:9 and 9:16 MP4s into out/<clip-id>/ (Remotion + NVENC)."""
    from scope.config import load_config
    from scope.export import COMPOSITIONS
    from scope.export import render as do_render

    names = [x for o in (layout or ["wide,vertical"]) for x in o.split(",") if x]
    bad = [n for n in names if n not in COMPOSITIONS]
    if bad:
        raise typer.BadParameter(f"unknown layout {bad}: use wide or vertical")
    rng = None
    if frames:
        a_, b_ = (int(v) for v in frames.split("-"))
        rng = (a_, b_)
    try:
        reports = do_render(load_config(), clip, names, typer.echo, rng, check_only=check)
    except RuntimeError as e:
        typer.echo(f"render failed: {e}", err=True)
        raise typer.Exit(1) from e
    if not all(r["ok"] for r in reports):
        typer.echo("A/V sync check failed (see cache/<clip-id>/render/*.sync.json)", err=True)
        raise typer.Exit(1)


@app.command()
def train(
    allow_few: bool = typer.Option(False, help="Train below picker.min_clips (smoke tests only; never used by s11)."),
) -> None:
    """Train the learned moment picker on review-mode annotations (Phase 9, optional)."""
    from scope.config import load_config
    from scope.picker.train import train as run_train

    rep = run_train(load_config(), allow_few=allow_few)
    ev = rep["eval"]
    typer.echo(f"picker: {len(rep['trainClips'])} train / {len(rep['heldOutClips'])} held-out clips, "
               f"{rep['params']:,} parameters, {ev['pairs']} held-out pairs, learned {ev['learnedPairAccuracy']} vs "
               f"rules {ev['heuristicPairAccuracy']}: {'used by s11' if rep['beatsHeuristic'] else 'not used'} "
               f"-> {rep['dir']}")


@app.command()
def validate(
    only: list[str] = typer.Option(None, help="Sections: pitch_synthetic, pitch_agreement, tilt_rotation, "
                                   "robustness, aflw2000, disfa (repeat or comma-separate; default all)."),
    clip: list[str] = typer.Option(None, help="Clip ids in cache/ for the real-clip tests (default: every analysed "
                                   "clip)."),
    download_datasets: bool = typer.Option(False, "--download-datasets", help="Fetch AFLW2000-3D (non-commercial "
                                           "research use only) into validation.datasets.dir."),
) -> None:
    """Check how accurate the measurements are: known pitch, known rotations, picture quality, annotated datasets.
    Writes debug/validation/report.json + report.html and docs/VALIDATION.md."""
    from scope.config import load_config
    from scope.validate import SECTIONS, run_validation

    names = [x for o in (only or []) for x in o.split(",") if x]
    bad = [n for n in names if n not in SECTIONS]
    if bad:
        raise typer.BadParameter(f"unknown sections {bad}; known: {', '.join(SECTIONS)}")
    ids = [x for o in (clip or []) for x in o.split(",") if x]
    rep = run_validation(load_config(), names or None, ids or None, download_datasets, log=typer.echo)
    for name, s in rep["sections"].items():
        typer.echo(f"  {name}: {s['status']}{'' if s['status'] == 'ok' else ' - ' + s.get('reason', '')}")
    typer.echo("report: debug/validation/report.html, docs/VALIDATION.md")


@app.command()
def types(check: bool = typer.Option(False, help="Only verify the generated files are up to date.")) -> None:
    """Generate web/src/types from schema.py and channels.py."""
    from scope import typesgen

    if check:
        stale = typesgen.stale()
        if stale:
            typer.echo(f"types: STALE {stale}; run `uv run scope types`")
            raise typer.Exit(1)
        typer.echo("types: up to date")
        return
    for p in typesgen.generate():
        typer.echo(f"wrote {p.relative_to(REPO_ROOT).as_posix()}")


@app.command()
def fixtures(
    synthetic: bool = typer.Option(True, help="Synthetic tones and geometry clip."),
    reel: bool = typer.Option(True, help="Hand-written reel analysis.json + tracks.f32."),
    speech: bool = typer.Option(sys.platform == "win32", help="Two-voice speech clip (Windows text-to-speech)."),
    real: bool = typer.Option(False, help="Download the real interview clips listed in fixtures/REAL_CLIPS.md."),
) -> None:
    """Generate test fixtures."""
    from scope import fixtures as fx

    paths = []
    if synthetic:
        paths += fx.make_synthetic()
    if speech:
        paths += fx.make_speech_clip()
    if real:
        paths += fx.fetch_real_clips()
    if reel:
        paths += fx.make_reel()
    for p in paths:
        typer.echo(f"wrote {p.relative_to(REPO_ROOT).as_posix()}")


@app.command()
def test(
    python: bool = typer.Option(True, help="Run pytest."),
    web: bool = typer.Option(True, help="Run Vitest in web/."),
) -> None:
    """Run the Python and TypeScript test suites."""
    code = 0
    if python:
        code |= subprocess.run([sys.executable, "-m", "pytest"], cwd=REPO_ROOT).returncode
    if web:
        npm = shutil.which("npm")
        if not npm:
            typer.echo("npm not found")
            raise typer.Exit(1)
        code |= subprocess.run([npm, "--prefix", "web", "test"], cwd=REPO_ROOT).returncode
    raise typer.Exit(1 if code else 0)


if __name__ == "__main__":
    app()
