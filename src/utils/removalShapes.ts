/**
 * Areas marked for removal, anchored to the upright, uncropped photo. They are stored exactly as
 * recipes keep them (base64 run lengths, first run = keep), which takes a few KB, and only unpacked
 * to one byte per pixel while they are being drawn or combined.
 */
export interface RemovalShape {
  width: number;
  height: number;
  rle: string;
}

export interface ShapePixels {
  width: number;
  height: number;
  data: Uint8Array;
  area: number;
  /** x0, y0, x1, y1 (exclusive end). */
  bbox: [number, number, number, number];
}

const LONG_EDGE = 1600;

/** Size of the masks drawn over a photo of these dimensions. */
export function shapeSize(photoW: number, photoH: number): [number, number] {
  const scale = LONG_EDGE / Math.max(1, photoW, photoH);
  return [Math.max(1, Math.round(photoW * scale)), Math.max(1, Math.round(photoH * scale))];
}

const unpacked = new WeakMap<RemovalShape, ShapePixels>();

export function pixelsOf(shape: RemovalShape): ShapePixels {
  const known = unpacked.get(shape);
  if (known) return known;
  const { width, height } = shape;
  const bytes = Uint8Array.from(atob(shape.rle), (c) => c.charCodeAt(0));
  const data = new Uint8Array(width * height);
  const bbox: ShapePixels["bbox"] = [width, height, 0, 0];
  let [pos, value, shift, area, inside] = [0, 0, 0, 0, false];
  for (const byte of bytes) {
    value |= (byte & 0x7f) << shift;
    if (byte & 0x80) {
      shift += 7;
      continue;
    }
    if (inside && value > 0) {
      const end = pos + value;
      data.fill(1, pos, end);
      area += value;
      const [y0, y1] = [Math.floor(pos / width), Math.floor((end - 1) / width)];
      bbox[1] = Math.min(bbox[1], y0);
      bbox[3] = Math.max(bbox[3], y1 + 1);
      bbox[0] = y1 > y0 ? 0 : Math.min(bbox[0], pos % width);
      bbox[2] = y1 > y0 ? width : Math.max(bbox[2], ((end - 1) % width) + 1);
    }
    pos += value;
    inside = !inside;
    value = 0;
    shift = 0;
  }
  const pixels = { width, height, data, area, bbox };
  unpacked.set(shape, pixels);
  return pixels;
}

export function shapeFromPixels(data: Uint8Array, width: number, height: number): RemovalShape {
  const out: number[] = [];
  const push = (run: number) => {
    while (run > 0x7f) {
      out.push((run & 0x7f) | 0x80);
      run >>>= 7;
    }
    out.push(run);
  };
  let current = 0;
  let start = 0;
  for (let i = 0; i < data.length; i++) {
    if (data[i] !== current) {
      push(i - start);
      current = data[i];
      start = i;
    }
  }
  push(data.length - start);
  let text = "";
  for (const byte of out) text += String.fromCharCode(byte);
  return { width, height, rle: btoa(text) };
}

/** Copy of the pixels at another size (rounding can make masks of one photo differ by a pixel). */
function resized(shape: RemovalShape, width: number, height: number): Uint8Array {
  const src = pixelsOf(shape);
  if (src.width === width && src.height === height) return src.data.slice();
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = Math.floor(((y + 0.5) * src.height) / height) * src.width;
    for (let x = 0; x < width; x++) {
      out[y * width + x] = src.data[row + Math.floor(((x + 0.5) * src.width) / width)];
    }
  }
  return out;
}

/** Adds or takes away one area from the current one; null when nothing is left. */
export function combineShapes(
  base: RemovalShape | null,
  other: RemovalShape,
  mode: "add" | "subtract",
  [width, height]: [number, number]
): RemovalShape | null {
  if (!base && mode === "subtract") return null;
  const data = base ? resized(base, width, height) : new Uint8Array(width * height);
  const change = resized(other, width, height);
  const value = mode === "add" ? 1 : 0;
  for (let i = 0; i < data.length; i++) if (change[i]) data[i] = value;
  return nonEmpty(data, width, height);
}

function nonEmpty(data: Uint8Array, width: number, height: number): RemovalShape | null {
  return data.includes(1) ? shapeFromPixels(data, width, height) : null;
}

/** Paints (or erases) a round brush stroke. Points are relative to the photo, radius to its long edge. */
export function paintShape(
  base: RemovalShape | null,
  points: [number, number][],
  radius: number,
  erase: boolean,
  [width, height]: [number, number]
): RemovalShape | null {
  const data = base ? resized(base, width, height) : new Uint8Array(width * height);
  const r = Math.max(1, radius * Math.max(width, height));
  const value = erase ? 0 : 1;
  const px = points.map(([x, y]) => [x * width, y * height]);
  if (px.length === 1) px.push(px[0]);
  for (let i = 1; i < px.length; i++) {
    const [ax, ay] = px[i - 1];
    const [bx, by] = px[i];
    const [dx, dy] = [bx - ax, by - ay];
    const length2 = dx * dx + dy * dy;
    const y1 = Math.min(height - 1, Math.ceil(Math.max(ay, by) + r));
    const x1 = Math.min(width - 1, Math.ceil(Math.max(ax, bx) + r));
    for (let y = Math.max(0, Math.floor(Math.min(ay, by) - r)); y <= y1; y++) {
      for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - r)); x <= x1; x++) {
        const [qx, qy] = [x + 0.5 - ax, y + 0.5 - ay];
        const t = length2 > 0 ? Math.max(0, Math.min(1, (qx * dx + qy * dy) / length2)) : 0;
        const [ex, ey] = [qx - t * dx, qy - t * dy];
        if (ex * ex + ey * ey <= r * r) data[y * width + x] = value;
      }
    }
  }
  return nonEmpty(data, width, height);
}

/** Grows (radius > 0) or shrinks (radius < 0) an area by that many mask pixels. */
export function growShape(shape: RemovalShape, radius: number): RemovalShape | null {
  const { width, height, data, bbox } = pixelsOf(shape);
  const target = radius > 0 ? 1 : 0;
  const reach = Math.max(0, radius);
  const [x0, y0] = [Math.max(0, bbox[0] - reach), Math.max(0, bbox[1] - reach)];
  const [x1, y1] = [Math.min(width, bbox[2] + reach), Math.min(height, bbox[3] + reach)];
  let current = data.slice();
  // Alternating the two neighbourhoods approximates a circle.
  for (let step = 0; step < Math.abs(radius); step++) {
    const next = current.slice();
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = y * width + x;
        if (current[i] === target) continue;
        const [l, rt, u, d] = [x > 0, x < width - 1, y > 0, y < height - 1];
        const hit =
          (l && current[i - 1] === target) ||
          (rt && current[i + 1] === target) ||
          (u && current[i - width] === target) ||
          (d && current[i + width] === target) ||
          (step % 2 === 1 &&
            ((l && u && current[i - width - 1] === target) ||
              (rt && u && current[i - width + 1] === target) ||
              (l && d && current[i + width - 1] === target) ||
              (rt && d && current[i + width + 1] === target)));
        if (hit) next[i] = target;
      }
    }
    current = next;
  }
  return nonEmpty(current, width, height);
}

/** Share of `part` that lies inside `whole` (0..1). */
export function coveredBy(part: RemovalShape, whole: RemovalShape | null): number {
  if (!whole) return 0;
  const p = pixelsOf(part);
  const w = pixelsOf(whole);
  if (p.area === 0) return 0;
  let inside = 0;
  const [x0, y0, x1, y1] = p.bbox;
  for (let y = y0; y < y1; y++) {
    const row = Math.min(w.height - 1, Math.floor(((y + 0.5) * w.height) / p.height)) * w.width;
    for (let x = x0; x < x1; x++) {
      if (!p.data[y * p.width + x]) continue;
      inside += w.data[row + Math.min(w.width - 1, Math.floor(((x + 0.5) * w.width) / p.width))];
    }
  }
  return inside / p.area;
}

/** The area without the connected piece that contains a point of the photo (0..1). */
export function withoutPieceAt(shape: RemovalShape, u: number, v: number): RemovalShape | null {
  const { width, height, data } = pixelsOf(shape);
  const left = data.slice();
  const pending = [Math.floor(v * height) * width + Math.floor(u * width)];
  while (pending.length > 0) {
    const i = pending.pop()!;
    if (!left[i]) continue;
    // Whole horizontal runs at a time, so the list stays short.
    const row = i - (i % width);
    let from = i;
    let to = i;
    while (from > row && left[from - 1]) from--;
    while (to < row + width - 1 && left[to + 1]) to++;
    left.fill(0, from, to + 1);
    for (const next of [-width, width]) {
      for (let j = from; j <= to; j++) {
        if (left[j + next] && (j === from || !left[j + next - 1])) pending.push(j + next);
      }
    }
  }
  return nonEmpty(left, width, height);
}

/** Whether a point of the photo (0..1) falls inside the area. */
export function shapeContains(shape: RemovalShape, u: number, v: number): boolean {
  const { width, height, data } = pixelsOf(shape);
  const x = Math.floor(u * width);
  const y = Math.floor(v * height);
  return x >= 0 && y >= 0 && x < width && y < height && data[y * width + x] === 1;
}
