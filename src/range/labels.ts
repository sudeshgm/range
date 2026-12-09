// Floating rover labels: where each one goes on screen so that they stay readable when rovers share a start.
// Pure geometry; game.ts measures the text and draws the result as DOM pills (live) and on the clip canvas (recording).

export type LabelIn = { id: string; ax: number; ay: number; w: number; h: number };
export type LabelOut = { id: string; x: number; y: number; w: number; h: number; ax: number; ay: number };

const LIFT = 16; // px between the car's anchor point and the bottom of its label

function overlap(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }, gap: number) {
  return a.x < b.x + b.w + gap && b.x < a.x + a.w + gap && a.y < b.y + b.h + gap && b.y < a.y + a.h + gap;
}

/** Labels sit above their anchor. Ones that would cover another move up in steps, keeping a leader line to the anchor. */
export function layoutLabels(items: LabelIn[], width: number, height: number, gap = 3): LabelOut[] {
  const placed: LabelOut[] = [];
  // Nearest to the camera (lowest on screen) claims its spot first; it keeps the shortest leader.
  const order = [...items].sort((a, b) => b.ay - a.ay || a.id.localeCompare(b.id));
  for (const it of order) {
    if (it.ax < -it.w || it.ax > width + it.w || it.ay < -40 || it.ay > height + 40) continue;
    const x = Math.min(Math.max(2, it.ax - it.w / 2), Math.max(2, width - it.w - 2));
    const free = (y: number) => !placed.some((p) => overlap({ x, y, w: it.w, h: it.h }, p, gap));
    let y = it.ay - LIFT - it.h;
    while (y >= 2 && !free(y)) y -= it.h + gap;
    if (y < 2) {
      // No room above (small window, many labels): take the first free slot below the car instead.
      y = it.ay + 10;
      for (let i = 0; i < 60 && !free(y); i++) y += it.h + gap;
    }
    placed.push({ id: it.id, x, y, w: it.w, h: it.h, ax: it.ax, ay: it.ay });
  }
  return placed;
}
