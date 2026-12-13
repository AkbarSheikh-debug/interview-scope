// Review mode (?mode=train): approve, reject, nudge the freeze frame, switch region or tag the cue for each
// close-up. Each choice is POSTed to the dev server, which appends one validated line to
// data/annotations/human_verified.jsonl. The pipeline applies them on the next run.
import { type ReactNode, useState } from "react";
import { T } from "../player/theme";
import type { Analysis, CloseUp } from "../types/analysis";
import { type Annotation, CUE_KINDS, REGIONS } from "./annotation";

export function ReviewBar({ clipId, analysis, onJump }: { clipId: string; analysis: Analysis;
  onJump: (t: number) => void }): ReactNode {
  const [status, setStatus] = useState<Record<number, string>>({});
  const [nudge, setNudge] = useState<Record<number, number>>({});

  async function save(c: CloseUp, patch: Partial<Annotation>): Promise<void> {
    const a: Annotation = {
      version: 1, clipId, closeUpIndex: c.index, evidenceIds: c.evidenceIds, freezeS: c.freezeS,
      decision: "approve", nudgeFrames: nudge[c.index] ?? 0, region: null, cue: null,
      createdAt: new Date().toISOString(), ...patch,
    };
    setStatus((s) => ({ ...s, [c.index]: "saving…" }));
    try {
      const r = await fetch("/api/annotations", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(a) });
      const text = await r.text();
      setStatus((s) => ({ ...s, [c.index]: r.ok ? `saved: ${a.decision}` : `error: ${text}` }));
    } catch (e) {
      setStatus((s) => ({ ...s, [c.index]: `error: ${String(e)}` }));
    }
  }

  const btn = { background: "#22303A", color: T.text, border: "none", borderRadius: 6, padding: "6px 10px",
    cursor: "pointer", fontSize: 13 } as const;
  return (
    <div style={{ marginTop: 12, display: "grid", gap: 8 }}>
      {analysis.closeUps.map((c) => (
        <div key={c.index} style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap",
          background: T.panel, padding: 8, borderRadius: 8 }}>
          <button style={btn} onClick={() => onJump(c.atS)}>{`${String(c.index).padStart(2, "0")} ▶`}</button>
          <span style={{ minWidth: 200 }}>{c.title} <small style={{ color: T.textMuted }}>
            {c.evidenceIds.join(", ")} · freeze {c.freezeS.toFixed(2)} s</small></span>
          <button style={btn} onClick={() => void save(c, { decision: "approve" })}>Approve</button>
          <button style={btn} onClick={() => void save(c, { decision: "reject" })}>Reject</button>
          <span>Nudge</span>
          <button style={btn} onClick={() => setNudge((n) => ({ ...n, [c.index]: (n[c.index] ?? 0) - 5 }))}>−5</button>
          <span style={{ width: 28, textAlign: "center" }}>{nudge[c.index] ?? 0}</span>
          <button style={btn} onClick={() => setNudge((n) => ({ ...n, [c.index]: (n[c.index] ?? 0) + 5 }))}>+5</button>
          <select defaultValue="" onChange={(e) => e.target.value
            && void save(c, { decision: "approve", region: e.target.value as Annotation["region"] })}>
            <option value="">switch region…</option>
            {REGIONS.map((r) => <option key={r} value={r}>{r}</option>)}
          </select>
          <select defaultValue="" onChange={(e) => e.target.value
            && void save(c, { decision: "approve", cue: e.target.value as Annotation["cue"] })}>
            <option value="">tag cue…</option>
            {CUE_KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
          </select>
          <span style={{ color: T.textMuted, fontSize: 13 }}>{status[c.index] ?? ""}</span>
        </div>
      ))}
    </div>
  );
}
