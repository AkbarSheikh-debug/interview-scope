# Real test clips

Real interviews used to test the pipeline end to end. They are downloaded by `uv run scope fixtures --real`
into `fixtures/real/` (gitignored) and checked against the SHA-256 below. Only freely licensed clips of public
figures in public interviews are used. Outputs made from them are for testing;
the only one published is the demo GIF in `docs/`.

| File | Source | Licence | Length | Why it is here |
| --- | --- | --- | --- | --- |
| `voa_rudiger_part2.webm` | [Wikimedia Commons: "VOA Interview, Part 2- Chelsea Football Star Antonio Rudiger"](https://commons.wikimedia.org/wiki/File:VOA_Interview,_Part_2-_Chelsea_Football_Star_Antonio_Rudiger.webm), VOA Africa | Public domain (Voice of America, US Government work) | 214 s, 1920×1080, 25 fps, VP9/Opus | English remote interview, split screen: interviewer (glasses) left, guest right, both always visible. Tests re-encoding (VP9), diarization, guest-face locking when two faces are on screen, hand gestures. |

| `nasa_ott_earthday2023.webm` | [Wikimedia Commons: "NASA Interview Opportunity- Celebrate our Dynamic Planet with a NASA Expert this Earth Day (SVS14327 - Lesley Ott 2023EarthDay Interview)"](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Celebrate_our_Dynamic_Planet_with_a_NASA_Expert_this_Earth_Day_(SVS14327_-_Lesley_Ott_2023EarthDay_Interview).webm), NASA Goddard Scientific Visualization Studio | Public domain (NASA) | 373 s, 1920×1080, 59.94 fps, VP8/Opus | A higher voice, a studio set, one speaker facing the camera, 60 fps (frame-rate handling), and black question cards between answers (no face for seconds at a time). Used by `scope validate`. |
| `voa_gates_moment_of_lift.webm` | [Wikimedia Commons: "The Moment of Lift with Melinda Gates"](https://commons.wikimedia.org/wiki/File:The_Moment_of_Lift_with_Melinda_Gates.webm), VOA Africa (Africa 54) | Public domain (Voice of America, US Government work) | 382 s, 1920×1080, 29.97 fps, VP9/Opus | Broadcast editing: a presenter intro, B-roll, photo montages, a two-shot, then alternating guest and host close-ups with a channel logo burned in. The hardest guest lock of the set. Used by `scope validate`. |

SHA-256 values live in `pipeline/scope/fixtures.py` (`REAL_CLIPS`).

Derived (made locally by the same command, never downloaded):

| File | Made from | Length | Why it is here |
| --- | --- | --- | --- |
| `voa_cutaways.mp4` | `voa_rudiger_part2.webm`, source 0–40 s (`scope.fixtures.make_cutaway_clip`) | 40 s, 1280×720, 25 fps | Full-profile guest lock: tight guest close-ups, interviewer cutaways and wide split-screen shots over continuous audio; the guest keeps talking over the first cutaway. |
