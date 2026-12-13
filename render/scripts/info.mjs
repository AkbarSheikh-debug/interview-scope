// Prints, for a bundle, the edit list and the export geometry as JSON. It runs the same TypeScript the players use
// (Node strips the types), so the Python side builds the export's audio on exactly the video's timeline and its
// A/V sync check knows where the stage video sits in each export frame.
// Usage: node render/scripts/info.mjs out/<clip-id>/analysis.json
import { readFileSync } from "node:fs";
import { buildEditList, totalDuration } from "../../web/src/player/editlist.ts";
import { exportSize, exportStage } from "../../web/src/player/layout.ts";

const a = JSON.parse(readFileSync(process.argv[2], "utf8"));
const segments = buildEditList(a);
const layouts = Object.fromEntries(["wide", "vertical"].map((l) => [l, { ...exportSize(l), stage: exportStage(l) }]));
process.stdout.write(JSON.stringify({ segments, total: totalDuration(segments), layouts }));
