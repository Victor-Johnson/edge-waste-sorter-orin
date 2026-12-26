// Mirrors edge/pipeline/decode.py and the material score in scripts/evaluate_routing_risk.py.
import classes from '../data/classes.json';
import study from '../data/study.json';

export const SIZE = 640;
const PAD = 114;

export interface Geometry { scale: number; left: number; top: number; width: number; height: number }
export interface Found {
  box: [number, number, number, number];
  className: string; score: number; material: string; sure: number; decides: boolean;
}

/** Bilinear resize into a padded square, using OpenCV's pixel-centre convention. */
export function letterbox(rgba: Uint8ClampedArray, width: number, height: number) {
  const scale = Math.min(SIZE / height, SIZE / width);
  const w = Math.round(width * scale), h = Math.round(height * scale);
  const left = Math.floor((SIZE - w) / 2), top = Math.floor((SIZE - h) / 2);
  const area = SIZE * SIZE;
  const tensor = new Float32Array(3 * area).fill(PAD / 255);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(Math.max((y + 0.5) * height / h - 0.5, 0), height - 1);
    const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, height - 1), fy = sy - y0;
    for (let x = 0; x < w; x++) {
      const sx = Math.min(Math.max((x + 0.5) * width / w - 0.5, 0), width - 1);
      const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, width - 1), fx = sx - x0;
      const a = (y0 * width + x0) * 4, b = (y0 * width + x1) * 4;
      const c = (y1 * width + x0) * 4, d = (y1 * width + x1) * 4;
      const out = (y + top) * SIZE + x + left;
      for (let k = 0; k < 3; k++) {
        const upper = rgba[a + k] * (1 - fx) + rgba[b + k] * fx;
        const lower = rgba[c + k] * (1 - fx) + rgba[d + k] * fx;
        tensor[out + k * area] = Math.round(upper * (1 - fy) + lower * fy) / 255;
      }
    }
  }
  return { tensor, geometry: { scale, left, top, width, height } as Geometry };
}

function iou(a: number[], b: number[]) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h;
  return (w * h) / Math.max(union, 1e-9);
}

const logit = (p: number) => { const q = Math.min(Math.max(p, 1e-4), 1 - 1e-4); return Math.log(q / (1 - q)); };

export function judge(scores: number[]) {
  const totals = new Map<string, number>();
  scores.forEach((s, i) => totals.set(classes[i].material, (totals.get(classes[i].material) ?? 0) + s));
  const [material, best] = [...totals].reduce((a, b) => (b[1] > a[1] ? b : a));
  const all = scores.reduce((a, b) => a + b, 0);
  const [bias, top, share] = study.weights;
  const sure = 1 / (1 + Math.exp(-(bias + top * logit(Math.max(...scores)) + share * logit(best / all))));
  return { material, sure, decides: sure >= study.chosen };
}

export function decode(output: Float32Array, g: Geometry): Found[] {
  const count = classes.length, cells = output.length / (count + 4);
  const candidates: { cell: number; score: number }[] = [];
  for (let cell = 0; cell < cells; cell++) {
    let score = 0;
    for (let c = 0; c < count; c++) score = Math.max(score, output[(c + 4) * cells + cell]);
    if (score >= study.floor) candidates.push({ cell, score });
  }
  candidates.sort((a, b) => b.score - a.score);
  const found: Found[] = [];
  for (const { cell, score } of candidates) {
    const [cx, cy, w, h] = [0, 1, 2, 3].map((r) => output[r * cells + cell]);
    const fit = (v: number, pad: number, limit: number) => Math.min(Math.max((v - pad) / g.scale, 0), limit);
    const box: Found['box'] = [fit(cx - w / 2, g.left, g.width), fit(cy - h / 2, g.top, g.height),
      fit(cx + w / 2, g.left, g.width), fit(cy + h / 2, g.top, g.height)];
    if (found.some((f) => iou(f.box, box) > study.nmsIou)) continue;
    const scores = classes.map((_, c) => output[(c + 4) * cells + cell]);
    found.push({ box, score, className: classes[scores.indexOf(score)].name, ...judge(scores) });
  }
  return found;
}
