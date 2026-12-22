import React, { useLayoutEffect, useRef } from "react";
import type { RemovableObject } from "../types/maralens";
import type { PhotoGeometryMapper } from "../utils/geometry";
import { pixelsOf, type RemovalShape } from "../utils/removalShapes";

type Rgba = [number, number, number, number];

const SELECTED: [Rgba, Rgba] = [[255, 70, 92, 112], [255, 120, 136, 255]];
const FOUND: [Rgba, Rgba] = [[82, 164, 255, 26], [130, 196, 255, 215]];
const HOVERED: [Rgba, Rgba] = [[82, 164, 255, 105], [214, 236, 255, 255]];

const tinted = new WeakMap<RemovalShape, Map<unknown, HTMLCanvasElement>>();

/** The area filled with colour and outlined, cropped to its bounding box. */
function tintedShape(shape: RemovalShape, style: [Rgba, Rgba]): HTMLCanvasElement {
  let versions = tinted.get(shape);
  if (!versions) tinted.set(shape, (versions = new Map()));
  const known = versions.get(style);
  if (known) return known;
  const { width, height, data, bbox } = pixelsOf(shape);
  const [x0, y0, x1, y1] = bbox;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, x1 - x0);
  canvas.height = Math.max(1, y1 - y0);
  const image = new ImageData(canvas.width, canvas.height);
  const words = new Uint32Array(image.data.buffer);
  const pack = ([r, g, b, a]: Rgba) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
  const [fill, edge] = style.map(pack);
  const outside = (x: number, y: number) =>
    x < 0 || y < 0 || x >= width || y >= height || data[y * width + x] === 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      if (!data[y * width + x]) continue;
      const border =
        outside(x - 2, y) || outside(x + 2, y) || outside(x, y - 2) || outside(x, y + 2);
      words[(y - y0) * canvas.width + x - x0] = border ? edge : fill;
    }
  }
  canvas.getContext("2d")?.putImageData(image, 0, 0);
  versions.set(style, canvas);
  return canvas;
}

interface RemovalOverlayProps {
  mapper: PhotoGeometryMapper;
  dispW: number;
  dispH: number;
  selection: RemovalShape | null;
  objects: RemovableObject[];
  /** Whether to outline the detected objects. */
  showObjects: boolean;
  selectedIds: Set<string>;
  hoveredId: string | null;
  working: boolean;
}

/** Draws what is about to be erased over the photo, following its rotation and crop. */
export const RemovalOverlay: React.FC<RemovalOverlayProps> = React.memo(
  ({ mapper, dispW, dispH, selection, objects, showObjects, selectedIds, hoveredId, working }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);

    // Sharper than this is not worth it: the masks themselves are 1600 px long.
    const density = Math.min(window.devicePixelRatio || 1, 2400 / Math.max(1, dispW, dispH));
    const width = Math.max(1, Math.round(dispW * density));
    const height = Math.max(1, Math.round(dispH * density));

    useLayoutEffect(() => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (!canvas || !ctx) return;
      canvas.width = width;
      canvas.height = height;
      const [ox, oy] = mapper.photoToViewport(0, 0);
      const [ux, uy] = mapper.photoToViewport(1, 0);
      const [vx, vy] = mapper.photoToViewport(0, 1);
      const draw = (shape: RemovalShape, style: [Rgba, Rgba]) => {
        const { bbox, area } = pixelsOf(shape);
        if (area === 0) return;
        ctx.setTransform(
          ((ux - ox) * width) / shape.width,
          ((uy - oy) * height) / shape.width,
          ((vx - ox) * width) / shape.height,
          ((vy - oy) * height) / shape.height,
          ox * width,
          oy * height
        );
        ctx.drawImage(tintedShape(shape, style), bbox[0], bbox[1]);
      };
      const free = objects.filter((o) => !selectedIds.has(o.id));
      if (showObjects) for (const o of free) if (o.id !== hoveredId) draw(o.shape, FOUND);
      if (selection) draw(selection, SELECTED);
      const hovered = free.find((o) => o.id === hoveredId);
      if (hovered) draw(hovered.shape, HOVERED);
    }, [mapper, width, height, selection, objects, showObjects, selectedIds, hoveredId]);

    return (
      <canvas
        ref={canvasRef}
        className={working ? "ml-removal-overlay working" : "ml-removal-overlay"}
        aria-hidden="true"
      />
    );
  }
);
RemovalOverlay.displayName = "RemovalOverlay";
