# Reel fixture

Hand-built from the numbers visible in the two screen recordings of the reel, so the player and exporter
can be built before the pipeline runs on real footage. Regenerate with `uv run scope fixtures --no-synthetic`;
tests fail if these files drift from the generator in `pipeline/scope/fixtures.py`.

What is taken from the reel: the question, duration (46.96 s), every readout used as a reference value
(147 Hz / +24% vs 119 Hz at 00:03.92, 221 Hz on "Look", 24.7° at 00:36.33, Mouth 1.3 px/fr, "3×"),
event categories, times and the titles that were legible, close-ups 01, 02, 04 and 05, and the final result.

What is made up, for layout testing only:
- All per-frame curves between those readouts (smooth synthetic signals; seeded, deterministic).
- Close-up 03 ("Rising pitch", 152 Hz on "merge"), which the recordings did not capture.
- Event bodies and titles that were not legible.
- Quiet intervals and face positions.

Words: only phrases that appear in the reel are included; gaps between them contain no words. Nothing is
attributed to the speaker that the reel does not show. Do not publish anything made from this fixture.
