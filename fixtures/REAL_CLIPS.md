# Real test clips

Real interviews used to test the pipeline end to end. They are downloaded by `uv run scope fixtures --real`
into `fixtures/real/` (gitignored) and checked against the SHA-256 below. Only freely licensed clips of public
figures in public interviews are used. Outputs made from them are for testing;
the only one published is the demo GIF in `docs/`.

| File | Source | Licence | Length | Why it is here |
| --- | --- | --- | --- | --- |
| `voa_rudiger_part2.webm` | [Wikimedia Commons: "VOA Interview, Part 2- Chelsea Football Star Antonio Rudiger"](https://commons.wikimedia.org/wiki/File:VOA_Interview,_Part_2-_Chelsea_Football_Star_Antonio_Rudiger.webm), VOA Africa | Public domain (Voice of America, US Government work) | 214 s, 1920×1080, 25 fps, VP9/Opus | English remote interview, split screen: interviewer (glasses) left, guest right, both always visible. Tests re-encoding (VP9), diarization, guest-face locking when two faces are on screen, hand gestures. |

SHA-256 values live in `pipeline/scope/fixtures.py` (`REAL_CLIPS`).

Derived (made locally by the same command, never downloaded):

| File | Made from | Length | Why it is here |
| --- | --- | --- | --- |
| `voa_cutaways.mp4` | `voa_rudiger_part2.webm`, source 0–40 s (`scope.fixtures.make_cutaway_clip`) | 40 s, 1280×720, 25 fps | Full-profile guest lock: tight guest close-ups, interviewer cutaways and wide split-screen shots over continuous audio; the guest keeps talking over the first cutaway. |
