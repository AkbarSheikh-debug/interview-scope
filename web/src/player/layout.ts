// Layout geometry in design pixels, with no imports, so Node can load it directly (render/scripts/info.mjs gives
// the export stage rectangles to the Python A/V sync check).

/** Layout of the 1920×1080 design frame (the player scales it to the host's width). */
export const L = {
  W: 1920,
  H: 1080,
  header: 64,
  timeline: 120,
  pad: 24,
  get videoW(): number {
    return Math.round(this.W * 0.62);
  },
  get videoH(): number {
    return Math.round((this.videoW * 9) / 16);
  },
  /** Stage top: centred in the space between header and timeline. */
  get videoY(): number {
    return this.header + Math.round((this.H - this.header - this.timeline - this.videoH) / 2);
  },
  get colX(): number {
    return this.pad * 2 + this.videoW;
  },
  get colW(): number {
    return this.W - this.colX - this.pad;
  },
} as const;

/** A placed box in design pixels. */
export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** The 16:9 stage (video area). */
export const STAGE: Rect = { x: L.pad, y: L.videoY, w: L.videoW, h: L.videoH };

/** The 9:16 export layout (Vertical.tsx). */
export const V = {
  W: 1080,
  H: 1920,
  safe: 64,
  header: 200,
  stage: { x: 64, y: 216, w: 952, h: 952 } as Rect,
  card: { x: 64, y: 1192, w: 952, h: 300 } as Rect,
  pitch: { x: 64, y: 1516, w: 952, h: 300 } as Rect,
  closeUpCard: { x: 64, y: 1192, w: 952, h: 664 } as Rect,
} as const;

/** Border around the scaled 16:9 design in the wide export: the design's own outermost text sits ~15 px from its
 * edges, so a 52 px border at 0.90× puts it ≥ 64 px from the frame edges (checked by safezone-check.mjs). */
export const WIDE_INSET = 52;

export type ExportLayout = "wide" | "vertical";

export function exportSize(layout: ExportLayout): { width: number; height: number } {
  return layout === "wide" ? { width: L.W, height: L.H } : { width: V.W, height: V.H };
}

/** The 16:9 design's scale and offset inside the wide export frame. */
export function wideFit(): { s: number; x: number; y: number } {
  const s = (L.H - 2 * WIDE_INSET) / L.H;
  return { s, x: (L.W - L.W * s) / 2, y: WIDE_INSET };
}

/** Where the stage video sits in an export frame, in export pixels. */
export function exportStage(layout: ExportLayout): Rect {
  if (layout === "vertical") return V.stage;
  const f = wideFit();
  return { x: f.x + STAGE.x * f.s, y: f.y + STAGE.y * f.s, w: STAGE.w * f.s, h: STAGE.h * f.s };
}
