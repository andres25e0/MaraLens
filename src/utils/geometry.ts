import type { GeometrySettings } from "../types/maralens";

/**
 * Exact TypeScript mirror of Rust's `inscribed_crop_for_straighten` and `ViewportPhotoMapper`
 * so interactive Mask handles, Radial ellipses, Linear pins, Brush strokes, and SAM click/box
 * prompts stay 100% locked to the photograph under any 90° rotation, straighten angle, or crop!
 */
export function inscribedCropForStraighten(
  width: number,
  height: number,
  angleDeg: number
): [number, number, number, number] {
  const theta = Math.abs((angleDeg * Math.PI) / 180);
  if (theta < 1e-5 || width <= 0 || height <= 0) {
    return [0, 0, 1, 1];
  }
  const w = width;
  const h = height;
  const longSide = Math.max(w, h);
  const shortSide = Math.min(w, h);
  const sinA = Math.sin(theta);
  const cosA = Math.cos(theta);
  const sin2A = Math.sin(2 * theta);

  let wr: number;
  let hr: number;
  if (shortSide <= 2 * sinA * cosA * longSide) {
    const x = 0.5 * shortSide;
    if (w >= h) {
      wr = x / sinA;
      hr = x / cosA;
    } else {
      wr = x / cosA;
      hr = x / sinA;
    }
  } else {
    const cos2A = cosA * cosA - sinA * sinA;
    if (Math.abs(cos2A) < 1e-6) {
      const scale = 1 / (cosA + sinA);
      wr = w * scale;
      hr = h * scale;
    } else {
      const wrVal = (w * cosA - h * sinA) / cos2A;
      const hrVal = (h * cosA - w * sinA) / cos2A;
      if (wrVal > 0 && hrVal > 0 && sin2A >= 0) {
        wr = Math.min(wrVal, w);
        hr = Math.min(hrVal, h);
      } else {
        const scale = 1 / (cosA + sinA);
        wr = w * scale;
        hr = h * scale;
      }
    }
  }

  const scale = Math.max(0.05, Math.min(1.0, Math.min(wr / w, hr / h)));
  const nx = (1 - scale) * 0.5;
  const ny = (1 - scale) * 0.5;
  return [nx, ny, scale, scale];
}

export interface PhotoGeometryMapper {
  baseW: number;
  baseH: number;
  outW: number;
  outH: number;
  totalRotationDeg: number;
  isIdentity: boolean;
  viewportToPhoto: (u: number, v: number) => [number, number];
  photoToViewport: (pu: number, pv: number) => [number, number];
}

export function createPhotoGeometryMapper(
  baseW: number,
  baseH: number,
  geom: GeometrySettings
): PhotoGeometryMapper {
  const bw = Math.max(1, baseW);
  const bh = Math.max(1, baseH);
  const steps = ((geom.rotate_90_steps % 4) + 4) % 4;
  const rw = steps % 2 === 1 ? bh : bw;
  const rh = steps % 2 === 1 ? bw : bh;

  const angle = geom.straighten_deg;
  const [inX, inY, inW, inH] = inscribedCropForStraighten(rw, rh, angle);
  const effX = Math.max(0, Math.min(0.99, inX + geom.crop.x * inW));
  const effY = Math.max(0, Math.min(0.99, inY + geom.crop.y * inH));
  const effW = Math.max(0.01, Math.min(1 - effX, geom.crop.w * inW));
  const effH = Math.max(0.01, Math.min(1 - effY, geom.crop.h * inH));

  const cropX0 = Math.round(effX * rw);
  const cropY0 = Math.round(effY * rh);
  const outW = Math.max(1, Math.min(Math.max(1, rw - cropX0), Math.round(effW * rw)));
  const outH = Math.max(1, Math.min(Math.max(1, rh - cropY0), Math.round(effH * rh)));

  const radNeg = (-angle * Math.PI) / 180;
  const radPos = (angle * Math.PI) / 180;
  const cosNeg = Math.cos(radNeg);
  const sinNeg = Math.sin(radNeg);
  const cosPos = Math.cos(radPos);
  const sinPos = Math.sin(radPos);
  const cx = (rw - 1) * 0.5;
  const cy = (rh - 1) * 0.5;

  const isIdentity =
    steps === 0 &&
    Math.abs(angle) < 1e-4 &&
    cropX0 === 0 &&
    cropY0 === 0 &&
    Math.abs(outW - rw) < 0.5 &&
    Math.abs(outH - rh) < 0.5;

  const viewportToPhoto = (u: number, v: number): [number, number] => {
    if (isIdentity) return [u, v];
    const vx = cropX0 + u * Math.max(1, outW - 1);
    const vy = cropY0 + v * Math.max(1, outH - 1);
    const dx = vx - cx;
    const dy = vy - cy;
    const rx = dx * cosNeg - dy * sinNeg + cx;
    const ry = dx * sinNeg + dy * cosNeg + cy;
    let px = rx;
    let py = ry;
    if (steps === 1) {
      px = ry;
      py = bh - 1 - rx;
    } else if (steps === 2) {
      px = bw - 1 - rx;
      py = bh - 1 - ry;
    } else if (steps === 3) {
      px = bw - 1 - ry;
      py = rx;
    }
    return [px / Math.max(1, bw - 1), py / Math.max(1, bh - 1)];
  };

  const photoToViewport = (pu: number, pv: number): [number, number] => {
    if (isIdentity) return [pu, pv];
    const px = pu * Math.max(1, bw - 1);
    const py = pv * Math.max(1, bh - 1);
    let rx = px;
    let ry = py;
    if (steps === 1) {
      rx = bh - 1 - py;
      ry = px;
    } else if (steps === 2) {
      rx = bw - 1 - px;
      ry = bh - 1 - py;
    } else if (steps === 3) {
      rx = py;
      ry = bw - 1 - px;
    }
    const dx = rx - cx;
    const dy = ry - cy;
    const vx = dx * cosPos - dy * sinPos + cx;
    const vy = dx * sinPos + dy * cosPos + cy;
    return [
      (vx - cropX0) / Math.max(1, outW - 1),
      (vy - cropY0) / Math.max(1, outH - 1),
    ];
  };

  return {
    baseW: bw,
    baseH: bh,
    outW,
    outH,
    totalRotationDeg: steps * 90 + angle,
    isIdentity,
    viewportToPhoto,
    photoToViewport,
  };
}
