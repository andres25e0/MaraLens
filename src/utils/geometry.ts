import type { CropRect, GeometrySettings, PhotoRecord } from "../types/maralens";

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

  const cropX0 = Math.min(rw - 1, Math.round(effX * rw));
  const cropY0 = Math.min(rh - 1, Math.round(effY * rh));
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

/** Photo dimensions as displayed: EXIF orientations 5-8 swap the stored width and height. */
export function orientedPhotoDims(photo: PhotoRecord): [number, number] {
  return photo.orientation >= 5 && photo.orientation <= 8
    ? [photo.height, photo.width]
    : [photo.width, photo.height];
}

/**
 * Full-size dimensions of the photo a frame was rendered from. Frames usually come from a 1600px
 * preview; measuring zoom against the original keeps the picture the same size on screen whatever
 * resolution is being shown.
 */
export function nominalBaseDims(
  photo: PhotoRecord,
  frameBaseW: number,
  frameBaseH: number
): [number, number] {
  const frameLong = Math.max(1, frameBaseW, frameBaseH);
  const scale = Math.max(photo.width, photo.height, frameLong) / frameLong;
  return [
    Math.max(1, Math.round(frameBaseW * scale)),
    Math.max(1, Math.round(frameBaseH * scale)),
  ];
}

/** Geometry without its crop: what the viewport shows while the crop frame is being edited. */
export function uncroppedGeometry(geom: GeometrySettings): GeometrySettings {
  return { ...geom, crop: { ...geom.crop, x: 0, y: 0, w: 1, h: 1 } };
}

const round6 = (v: number) => Number(v.toFixed(6));

/** Rotates the photo by quarter turns keeping the same area of the picture inside the crop. */
export function rotateGeometry90(geom: GeometrySettings, quarterTurns: number): GeometrySettings {
  const turns = ((quarterTurns % 4) + 4) % 4;
  let { x, y, w, h, aspect_portrait } = geom.crop;
  for (let i = 0; i < turns; i++) {
    [x, y, w, h] = [1 - y - h, x, h, w];
    aspect_portrait = !aspect_portrait;
  }
  // "Original" already follows the rotated photo, so its orientation flag must not flip.
  const followsPhoto = geom.crop.aspect_mode === "original";
  return {
    ...geom,
    rotate_90_steps: (geom.rotate_90_steps + turns) % 4,
    crop: {
      ...geom.crop,
      x: Math.max(0, round6(x)),
      y: Math.max(0, round6(y)),
      w: round6(w),
      h: round6(h),
      aspect_portrait: followsPhoto ? geom.crop.aspect_portrait : aspect_portrait,
    },
  };
}

export type CropCorner = "nw" | "ne" | "sw" | "se";

const MIN_CROP = 0.05;

/**
 * Moves one corner of the crop by (dx, dy), all in normalized units, with the opposite corner fixed.
 * `ratio` (normalized width / height) locks the proportion.
 */
export function resizeCrop(
  orig: CropRect,
  corner: CropCorner,
  dx: number,
  dy: number,
  ratio: number | null
): CropRect {
  const west = corner.includes("w");
  const north = corner.includes("n");
  const maxW = west ? orig.x + orig.w : 1 - orig.x;
  const maxH = north ? orig.y + orig.h : 1 - orig.y;
  let w = orig.w + (west ? -dx : dx);
  let h = orig.h + (north ? -dy : dy);

  if (ratio === null) {
    w = Math.max(MIN_CROP, Math.min(maxW, w));
    h = Math.max(MIN_CROP, Math.min(maxH, h));
  } else {
    w = Math.max(w, h * ratio, MIN_CROP, MIN_CROP * ratio);
    w = Math.min(w, maxW, maxH * ratio);
    h = w / ratio;
  }

  return {
    ...orig,
    x: round6(west ? orig.x + orig.w - w : orig.x),
    y: round6(north ? orig.y + orig.h - h : orig.y),
    w: round6(w),
    h: round6(h),
  };
}
