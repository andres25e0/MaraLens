import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  Copy,
  Crop,
  Crosshair,
  Eraser,
  Heart,
  Layers,
  Link2Off,
  Paintbrush,
  PanelBottom,
  PanelLeft,
  PanelRight,
  Pipette,
  RotateCw,
  Star,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  BrushStroke,
  DecodedRenderFrame,
  MaskLayer,
  PhotoRecord,
  Recipe,
} from "../types/maralens";
import { targetAspectRatio } from "../utils/format";
import {
  createPhotoGeometryMapper,
  nominalBaseDims,
  orientedPhotoDims,
  resizeCrop,
  type CropCorner,
} from "../utils/geometry";
import { useEvent } from "../utils/hooks";
import type { RemovalController } from "../utils/useRemoval";
import type { BrushToolConfig } from "./MasksPanel";
import { RemovalOverlay } from "./RemovalOverlay";

type MaskHandle = "rad_center" | "rad_rx" | "rad_ry" | "rad_rotate" | "lin_start" | "lin_end";

function paintFrame(canvas: HTMLCanvasElement, frame: DecodedRenderFrame, showClipping: boolean) {
  const { width, height } = frame.header;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  let pixels = frame.rgba;
  if (showClipping) {
    pixels = new Uint8ClampedArray(frame.rgba);
    // One 32-bit read per pixel (little-endian ABGR) instead of four byte reads.
    const words = new Uint32Array(pixels.buffer);
    for (let i = 0; i < words.length; i++) {
      const px = words[i];
      if (px >>> 24 === 0) continue;
      const r = px & 255;
      const g = (px >>> 8) & 255;
      const b = (px >>> 16) & 255;
      if (r === 255 || g === 255 || b === 255) words[i] = 0xff3030ff;
      else if (r === 0 && g === 0 && b === 0) words[i] = 0xffff8028;
    }
  }
  canvas.getContext("2d")?.putImageData(new ImageData(pixels, width, height), 0, 0);
}

interface ViewportCanvasProps {
  activePhoto: PhotoRecord | null;
  /** Shown while the first render of a photo is on its way. */
  thumbUrl: string | null;
  recipe: Recipe;
  frame: DecodedRenderFrame | null;
  originalFrame: DecodedRenderFrame | null;
  isLoading: boolean;
  beforeAfterMode: "off" | "hold" | "split";
  showClippingOverlay: boolean;
  eyedropperActive: boolean;
  cropModeActive: boolean;
  masksTabActive: boolean;
  activeMask: MaskLayer | null;
  objectPickActive: boolean;
  brushConfig: BrushToolConfig;
  /** Object removal, while its panel is open. */
  removal: RemovalController | null;
  zoomMode: "fit" | "100" | "custom";
  zoomScale: number;
  pan: { x: number; y: number };
  onZoomChange: (
    mode: "fit" | "100" | "custom",
    scale: number,
    pan: { x: number; y: number }
  ) => void;
  onViewScaleChange: (scale: number) => void;
  onSampleEyedropper: (normX: number, normY: number) => void;
  onCommitCrop: (crop: Recipe["geometry"]["crop"]) => void;
  onDetectObjectBox: (seedX: number, seedY: number, boxW: number, boxH: number) => void;
  onUpdateActiveMaskPreview: (nextMask: MaskLayer) => void;
  onCommitActiveMask: (nextMask: MaskLayer, label: string) => void;
  onAppendBrushStroke: (stroke: BrushStroke) => void;
  onToggleCropMode: () => void;
  onToggleMasksTab: () => void;
  onToggleRemovalTab: () => void;
  onToggleEyedropper: () => void;
  onRotate90: () => void;
  onSetStars: (stars: number) => void;
  onToggleFavorite: () => void;
  onOpenRelink: (photo: PhotoRecord) => void;
  onOpenBatchSync: (trigger: HTMLElement | null) => void;
  selectedCount: number;
  panels: { left: boolean; right: boolean; bottom: boolean };
  onTogglePanel: (which: "left" | "right" | "bottom") => void;
}

export const ViewportCanvas: React.FC<ViewportCanvasProps> = React.memo(({
  activePhoto,
  thumbUrl,
  recipe,
  frame,
  originalFrame,
  isLoading,
  beforeAfterMode,
  showClippingOverlay,
  eyedropperActive,
  cropModeActive,
  masksTabActive,
  activeMask,
  objectPickActive,
  brushConfig,
  removal,
  zoomMode,
  zoomScale,
  pan,
  onZoomChange,
  onViewScaleChange,
  onSampleEyedropper,
  onCommitCrop,
  onDetectObjectBox,
  onUpdateActiveMaskPreview,
  onCommitActiveMask,
  onAppendBrushStroke,
  onToggleCropMode,
  onToggleMasksTab,
  onToggleRemovalTab,
  onToggleEyedropper,
  onRotate90,
  onSetStars,
  onToggleFavorite,
  onOpenRelink,
  onOpenBatchSync,
  selectedCount,
  panels,
  onTogglePanel,
}) => {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const originalCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [stageSize, setStageSize] = useState({ w: 800, h: 600 });
  const [spaceDown, setSpaceDown] = useState(false);
  const [panDrag, setPanDrag] = useState<{
    startX: number;
    startY: number;
    origX: number;
    origY: number;
  } | null>(null);
  const [splitRatio, setSplitRatio] = useState(0.5);
  const [draftCrop, setDraftCrop] = useState(recipe.geometry.crop);
  const [cropDrag, setCropDrag] = useState<{
    mode: "move" | CropCorner;
    startX: number;
    startY: number;
    orig: Recipe["geometry"]["crop"];
  } | null>(null);

  // Interactive Masking overlays state
  const [objBoxDrag, setObjBoxDrag] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);
  const [brushStrokePoints, setBrushStrokePoints] = useState<[number, number][] | null>(null);
  const [cursorNorm, setCursorNorm] = useState<{ x: number; y: number } | null>(null);
  const [maskHandleDrag, setMaskHandleDrag] = useState<{
    handle: MaskHandle;
    origMask: MaskLayer;
  } | null>(null);
  /** Latest position of the mask handle being dragged; null until it actually moves. */
  const movedMaskRef = useRef<MaskLayer | null>(null);

  useEffect(() => {
    setDraftCrop(recipe.geometry.crop);
  }, [recipe.geometry.crop]);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setStageSize({
          w: Math.max(100, entry.contentRect.width),
          h: Math.max(100, entry.contentRect.height),
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.code === "Space" &&
        !(
          e.target instanceof HTMLInputElement ||
          e.target instanceof HTMLTextAreaElement ||
          e.target instanceof HTMLSelectElement
        )
      ) {
        setSpaceDown(true);
      }
    };
    const release = () => {
      setSpaceDown(false);
      setPanDrag(null);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") release();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    // Switching to another window swallows the key release.
    window.addEventListener("blur", release);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", release);
    };
  }, []);

  // While another photo loads, `frame` still belongs to the previous one: never edit on top of it.
  const isShown = (f: DecodedRenderFrame | null) =>
    f !== null && activePhoto !== null && !activePhoto.is_missing && f.header.photo_id === activePhoto.id;
  const liveFrame = isShown(frame) ? frame : null;
  const liveOriginal = beforeAfterMode !== "off" && isShown(originalFrame) ? originalFrame : null;

  // Exact photo-space <-> viewport-space mapper matching Rust `ViewportPhotoMapper`, measured in
  // full-resolution pixels so zoom means the same whichever preview size is on screen.
  const frameBaseW = liveFrame?.header.base_width ?? activePhoto?.width ?? 1;
  const frameBaseH = liveFrame?.header.base_height ?? activePhoto?.height ?? 1;
  const shownGeometry = liveFrame?.geometry ?? recipe.geometry;
  const photoMapper = useMemo(() => {
    const [w, h] = activePhoto
      ? nominalBaseDims(activePhoto, frameBaseW, frameBaseH)
      : [frameBaseW, frameBaseH];
    return createPhotoGeometryMapper(w, h, shownGeometry);
  }, [activePhoto, frameBaseW, frameBaseH, shownGeometry]);

  const dpr = window.devicePixelRatio || 1;
  const physical100CssW = photoMapper.outW / dpr;
  const physical100CssH = photoMapper.outH / dpr;

  const pad = 28;
  const fitScale = Math.min(
    Math.max(0.01, (stageSize.w - pad * 2) / physical100CssW),
    Math.max(0.01, (stageSize.h - pad * 2) / physical100CssH)
  );
  const minScale = Math.min(1, fitScale * 0.5);
  const maxScale = Math.max(8, fitScale * 2);

  const effectiveScale =
    zoomMode === "fit" ? fitScale : zoomMode === "100" ? 1.0 : zoomScale;
  const dispW = physical100CssW * effectiveScale;
  const dispH = physical100CssH * effectiveScale;
  const showsNativePixels = liveFrame !== null && liveFrame.header.width >= photoMapper.outW;

  useEffect(() => {
    onViewScaleChange(effectiveScale);
  }, [effectiveScale, onViewScaleChange]);

  const clampPan = (x: number, y: number, scale: number) => {
    const maxX = Math.max(0, (physical100CssW * scale - stageSize.w) / 2 + 80);
    const maxY = Math.max(0, (physical100CssH * scale - stageSize.h) / 2 + 80);
    return {
      x: Math.max(-maxX, Math.min(maxX, x)),
      y: Math.max(-maxY, Math.min(maxY, y)),
    };
  };

  /** Zooms keeping the point (cx, cy), relative to the stage center, under the cursor. */
  const zoomTo = (scale: number, cx = 0, cy = 0) => {
    const wanted = Math.max(minScale, Math.min(maxScale, scale));
    const isNear100 = Math.abs(wanted - 1.0) < 0.03;
    const next = isNear100 ? 1.0 : wanted;
    const ratio = next / effectiveScale;
    onZoomChange(
      isNear100 ? "100" : "custom",
      next,
      clampPan(cx - (cx - pan.x) * ratio, cy - (cy - pan.y) * ratio, next)
    );
  };

  const clientToImageNorm = (clientX: number, clientY: number): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    return [Math.max(0, Math.min(1, nx)), Math.max(0, Math.min(1, ny))];
  };

  const isOverImage = (clientX: number, clientY: number): boolean => {
    const rect = canvasRef.current?.getBoundingClientRect();
    return (
      rect !== undefined &&
      clientX >= rect.left &&
      clientX <= rect.right &&
      clientY >= rect.top &&
      clientY <= rect.bottom
    );
  };

  useLayoutEffect(() => {
    if (canvasRef.current && liveFrame) {
      paintFrame(canvasRef.current, liveFrame, showClippingOverlay);
    }
  }, [liveFrame, showClippingOverlay]);

  useLayoutEffect(() => {
    if (originalCanvasRef.current && liveOriginal) {
      paintFrame(originalCanvasRef.current, liveOriginal, showClippingOverlay);
    }
  }, [liveOriginal, showClippingOverlay]);

  // React registers wheel listeners as passive, which cannot stop the page from scrolling.
  const handleWheel = useEvent((e: WheelEvent) => {
    if (!liveFrame || !stageRef.current) return;
    e.preventDefault();
    if (e.deltaY === 0) return;
    const rect = stageRef.current.getBoundingClientRect();
    zoomTo(
      effectiveScale * (e.deltaY < 0 ? 1.18 : 1 / 1.18),
      e.clientX - rect.left - rect.width / 2,
      e.clientY - rect.top - rect.height / 2
    );
  });
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    el.addEventListener("wheel", handleWheel, { passive: false });
    return () => el.removeEventListener("wheel", handleWheel);
  }, [handleWheel]);

  const canBrushNow =
    masksTabActive &&
    brushConfig.active &&
    !objectPickActive &&
    !eyedropperActive &&
    !spaceDown &&
    activeMask !== null &&
    (activeMask.kind.type === "brush" ||
      activeMask.kind.type === "auto_person" ||
      activeMask.kind.type === "auto_subject" ||
      activeMask.kind.type === "auto_sky" ||
      activeMask.kind.type === "auto_object" ||
      activeMask.kind.type === "auto_layer");

  const canRemove =
    removal !== null && !removal.removing && !eyedropperActive && !spaceDown && beforeAfterMode === "off";
  const removalBrush = canRemove && removal.tool !== "object";
  const showsBrush = canBrushNow || removalBrush;
  const brushRadius = removalBrush ? removal.brushRadius : brushConfig.radius;
  const brushErases = removalBrush ? removal.tool === "eraser" : brushConfig.erase;

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!liveFrame) return;

    // 1. Spacebar + drag OR middle button drag to pan (RF09)
    if ((spaceDown && e.button === 0) || e.button === 1) {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      setPanDrag({
        startX: e.clientX,
        startY: e.clientY,
        origX: pan.x,
        origY: pan.y,
      });
      return;
    }

    if (e.button !== 0 || !isOverImage(e.clientX, e.clientY)) return;
    const pt = clientToImageNorm(e.clientX, e.clientY);
    if (!pt) return;

    if (eyedropperActive) {
      // 2. Eyedropper click sampling (RF20)
      onSampleEyedropper(pt[0], pt[1]);
    } else if ((masksTabActive && objectPickActive) || (canRemove && !removalBrush)) {
      // 3. Automatic Object Detection Click / Drag Box!
      e.currentTarget.setPointerCapture(e.pointerId);
      setObjBoxDrag({ x0: pt[0], y0: pt[1], x1: pt[0], y1: pt[1] });
    } else if (showsBrush) {
      // 4. Freehand Mask Brush / Refine Brush painting!
      e.currentTarget.setPointerCapture(e.pointerId);
      setBrushStrokePoints([pt]);
    }
  };

  /** Starts dragging an on-canvas handle; the stage captures the pointer so it never gets stuck. */
  const captureForHandle = (e: React.PointerEvent): boolean => {
    if (e.button !== 0 || spaceDown || eyedropperActive) return false;
    e.stopPropagation();
    stageRef.current?.setPointerCapture(e.pointerId);
    return true;
  };

  const startMaskDrag = (e: React.PointerEvent, handle: MaskHandle, origMask: MaskLayer) => {
    if (!captureForHandle(e)) return;
    movedMaskRef.current = null;
    setMaskHandleDrag({ handle, origMask });
  };

  const startCropDrag = (e: React.PointerEvent, mode: "move" | CropCorner) => {
    if (!captureForHandle(e)) return;
    setCropDrag({ mode, startX: e.clientX, startY: e.clientY, orig: draftCrop });
  };

  const previewMask = (next: MaskLayer) => {
    movedMaskRef.current = next;
    onUpdateActiveMaskPreview(next);
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const normPt = clientToImageNorm(e.clientX, e.clientY);
    if (normPt && showsBrush) {
      setCursorNorm({ x: normPt[0], y: normPt[1] });
    } else if (cursorNorm) {
      setCursorNorm(null);
    }
    if (removal) {
      const free = canRemove && !removalBrush && !objBoxDrag && !panDrag && isOverImage(e.clientX, e.clientY);
      const over =
        free && normPt ? removal.objectAt(...photoMapper.viewportToPhoto(normPt[0], normPt[1])) : null;
      removal.setHoveredId(over?.id ?? null);
    }

    if (panDrag) {
      onZoomChange(
        zoomMode === "fit" ? "custom" : zoomMode,
        effectiveScale,
        clampPan(
          panDrag.origX + e.clientX - panDrag.startX,
          panDrag.origY + e.clientY - panDrag.startY,
          effectiveScale
        )
      );
      return;
    }

    if (objBoxDrag && normPt) {
      setObjBoxDrag({ ...objBoxDrag, x1: normPt[0], y1: normPt[1] });
      return;
    }

    if (brushStrokePoints && normPt) {
      const last = brushStrokePoints[brushStrokePoints.length - 1];
      const spacing = Math.min(0.008, brushRadius * 0.3);
      if (Math.hypot(normPt[0] - last[0], normPt[1] - last[1]) > spacing) {
        setBrushStrokePoints([...brushStrokePoints, normPt]);
      }
      return;
    }

    if (maskHandleDrag && normPt) {
      const m = maskHandleDrag.origMask;
      const isPS = m.photo_space === true;
      const targetPt = isPS ? photoMapper.viewportToPhoto(normPt[0], normPt[1]) : normPt;

      if (m.kind.type === "radial") {
        const nextKind = { ...m.kind };
        if (maskHandleDrag.handle === "rad_center") {
          nextKind.cx = Number(targetPt[0].toFixed(4));
          nextKind.cy = Number(targetPt[1].toFixed(4));
        } else {
          // Project in true isotropic pixel space (respecting both ellipse & photo rotation!)
          const evalW = isPS ? photoMapper.baseW : dispW;
          const evalH = isPS ? photoMapper.baseH : dispH;
          const dxPx = (targetPt[0] - m.kind.cx) * evalW;
          const dyPx = (targetPt[1] - m.kind.cy) * evalH;
          if (maskHandleDrag.handle === "rad_rotate") {
            // Top handle sits at -90 deg in ellipse local coords -> compute angle relative to -90 deg!
            let deg = (Math.atan2(dyPx, dxPx) * 180) / Math.PI + 90;
            while (deg > 180) deg -= 360;
            while (deg < -180) deg += 360;
            nextKind.rotation_deg = Math.round(deg);
          } else {
            const rad = (-m.kind.rotation_deg * Math.PI) / 180;
            const lx = dxPx * Math.cos(rad) - dyPx * Math.sin(rad);
            const ly = dxPx * Math.sin(rad) + dyPx * Math.cos(rad);
            const radius = (px: number, side: number) =>
              Number(Math.max(0.02, Math.min(2, Math.abs(px) / Math.max(1, side))).toFixed(4));
            if (maskHandleDrag.handle === "rad_rx") {
              nextKind.rx = radius(lx, evalW);
            } else if (maskHandleDrag.handle === "rad_ry") {
              nextKind.ry = radius(ly, evalH);
            }
          }
        }
        previewMask({ ...m, kind: nextKind });
      } else if (m.kind.type === "linear") {
        const nextKind = { ...m.kind };
        if (maskHandleDrag.handle === "lin_start") {
          nextKind.x0 = Number(targetPt[0].toFixed(4));
          nextKind.y0 = Number(targetPt[1].toFixed(4));
        } else if (maskHandleDrag.handle === "lin_end") {
          nextKind.x1 = Number(targetPt[0].toFixed(4));
          nextKind.y1 = Number(targetPt[1].toFixed(4));
        }
        previewMask({ ...m, kind: nextKind });
      }
      return;
    }

    if (cropDrag) {
      const dx = (e.clientX - cropDrag.startX) / Math.max(1, dispW);
      const dy = (e.clientY - cropDrag.startY) / Math.max(1, dispH);
      const o = cropDrag.orig;
      if (cropDrag.mode === "move") {
        setDraftCrop({
          ...o,
          x: Number(Math.max(0, Math.min(1 - o.w, o.x + dx)).toFixed(6)),
          y: Number(Math.max(0, Math.min(1 - o.h, o.y + dy)).toFixed(6)),
        });
      } else {
        const target = targetAspectRatio(
          o.aspect_mode,
          o.aspect_portrait,
          photoMapper.outW,
          photoMapper.outH
        );
        const locked = target === null ? null : target / (photoMapper.outW / photoMapper.outH);
        setDraftCrop(resizeCrop(o, cropDrag.mode, dx, dy, locked));
      }
    }
  };

  const handleStagePointerUp = () => {
    setPanDrag(null);
    if (objBoxDrag) {
      const box = objBoxDrag;
      setObjBoxDrag(null);
      // Map all 4 dragged viewport corners into photo-space so SAM works accurately at ANY rotation/crop!
      const corners: [number, number][] = [
        photoMapper.viewportToPhoto(box.x0, box.y0),
        photoMapper.viewportToPhoto(box.x1, box.y0),
        photoMapper.viewportToPhoto(box.x0, box.y1),
        photoMapper.viewportToPhoto(box.x1, box.y1),
      ];
      const minX = Math.max(0, Math.min(...corners.map((c) => c[0])));
      const maxX = Math.min(1, Math.max(...corners.map((c) => c[0])));
      const minY = Math.max(0, Math.min(...corners.map((c) => c[1])));
      const maxY = Math.min(1, Math.max(...corners.map((c) => c[1])));
      if (removal) {
        const dragged = Math.max(Math.abs(box.x1 - box.x0) * dispW, Math.abs(box.y1 - box.y0) * dispH) > 8;
        if (dragged) void removal.pick((minX + maxX) / 2, (minY + maxY) / 2, maxX - minX, maxY - minY);
        else removal.click(...photoMapper.viewportToPhoto(box.x0, box.y0));
        return;
      }
      // Single click sends small box (< 0.14 => point prompt in SAM); dragged box sends exact photo-space bbox!
      onDetectObjectBox(
        (minX + maxX) * 0.5,
        (minY + maxY) * 0.5,
        Math.max(0.08, maxX - minX),
        Math.max(0.08, maxY - minY)
      );
    }
    if (removal && brushStrokePoints) {
      setBrushStrokePoints(null);
      removal.paint(brushStrokePoints.map(([u, v]) => photoMapper.viewportToPhoto(u, v)));
    } else if (brushStrokePoints && brushStrokePoints.length > 0) {
      const pts: [number, number][] =
        activeMask?.photo_space === true
          ? brushStrokePoints.map(([u, v]) => photoMapper.viewportToPhoto(u, v))
          : brushStrokePoints;
      setBrushStrokePoints(null);
      onAppendBrushStroke({
        points: pts,
        radius: brushConfig.radius,
        feather: brushConfig.feather,
        opacity: brushConfig.opacity,
        erase: brushConfig.erase,
      });
    }
    if (maskHandleDrag) {
      const moved = movedMaskRef.current;
      movedMaskRef.current = null;
      setMaskHandleDrag(null);
      if (moved) onCommitActiveMask(moved, `Mover ${moved.name}`);
    }
    if (cropDrag) {
      setCropDrag(null);
      const c = recipe.geometry.crop;
      const changed =
        draftCrop.x !== c.x || draftCrop.y !== c.y || draftCrop.w !== c.w || draftCrop.h !== c.h;
      if (changed) onCommitCrop(draftCrop);
    }
  };

  /** The system took the pointer away (touch gesture, alt-tab...): leave everything as it was. */
  const handleStagePointerCancel = () => {
    setPanDrag(null);
    setObjBoxDrag(null);
    setBrushStrokePoints(null);
    if (maskHandleDrag && movedMaskRef.current) onUpdateActiveMaskPreview(maskHandleDrag.origMask);
    movedMaskRef.current = null;
    setMaskHandleDrag(null);
    if (cropDrag) setDraftCrop(recipe.geometry.crop);
    setCropDrag(null);
  };

  const cursorStyle = panDrag
    ? "grabbing"
    : spaceDown
      ? "grab"
      : eyedropperActive || objectPickActive || (canRemove && !removalBrush)
        ? removal?.hoveredId
          ? "pointer"
          : "crosshair"
        : showsBrush
          ? "none"
          : "default";

  // The engine measures the brush against the long edge of the whole photo, not of the cropped view.
  const brushDiaPx =
    removalBrush || activeMask?.photo_space === true
      ? brushRadius * 2 * Math.max(photoMapper.baseW, photoMapper.baseH) * (dispW / photoMapper.outW)
      : brushRadius * 2 * Math.max(dispW, dispH);

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      <div
        ref={stageRef}
        className="ml-viewport-stage"
        style={{ cursor: cursorStyle }}
        onPointerDown={handleStagePointerDown}
        onPointerMove={handleStagePointerMove}
        onPointerUp={handleStagePointerUp}
        onPointerCancel={handleStagePointerCancel}
        onPointerLeave={() => {
          setCursorNorm(null);
          removal?.setHoveredId(null);
        }}
        aria-label="Visor de fotografía"
      >
        {/* Contextual banners */}
        {beforeAfterMode === "hold" && (
          <div className="ml-overlay-banner">Original (mantén \ para comparar)</div>
        )}
        {beforeAfterMode === "split" && (
          <div className="ml-overlay-banner">
            <span>Antes (izq.) | Después (der.)</span>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.01}
              value={splitRatio}
              aria-label="Posición de la división Antes y Después"
              style={{ width: 90, pointerEvents: "auto" }}
              onChange={(e) => setSplitRatio(Number(e.target.value))}
            />
          </div>
        )}
        {eyedropperActive && (
          <div className="ml-overlay-banner">
            <Pipette size={13} color="var(--accent)" />
            Haz clic sobre un gris neutro para equilibrar blancos (Esc para salir)
          </div>
        )}
        {masksTabActive && objectPickActive && (
          <div className="ml-overlay-banner">
            <Crosshair size={13} color="var(--accent)" />
            Haz clic o arrastra un recuadro sobre el objeto que deseas aislar (Esc para cancelar)
          </div>
        )}
        {canBrushNow && (
          <div className="ml-overlay-banner">
            <Paintbrush size={13} color={brushConfig.erase ? "var(--danger-red)" : "var(--accent)"} />
            {brushConfig.erase
              ? "Pincel borrador activo — arrastra sobre la foto para restar de la máscara"
              : "Pincel activo — arrastra sobre la foto para añadir a la máscara"}
          </div>
        )}

        {removal && liveFrame && beforeAfterMode === "off" && !eyedropperActive && (
          <div className="ml-overlay-banner" role="status">
            <Eraser size={13} color="var(--accent)" />
            {removal.removing
              ? "Eliminando…"
              : removal.selecting
                ? "Reconociendo el objeto…"
                : removal.selection
                  ? "Intro: eliminar lo marcado · Esc: quitar la selección"
                  : removal.tool === "object"
                    ? "Haz clic en lo que quieras eliminar o enciérralo en un recuadro"
                    : removal.tool === "brush"
                      ? "Pinta sobre lo que quieras eliminar"
                      : "Todavía no hay nada seleccionado que borrar"}
          </div>
        )}

        {!activePhoto && (
          <div style={{ textAlign: "center", color: "var(--text-muted)", maxWidth: 360 }}>
            <div style={{ fontSize: 15, color: "var(--text-primary)", marginBottom: 6 }}>
              Sin fotografía seleccionada
            </div>
            <div>
              Importa una carpeta o selecciona una foto en la Biblioteca o la tira inferior para comenzar el revelado no destructivo.
            </div>
          </div>
        )}

        {activePhoto?.is_missing && (
          <div
            className="ml-alert ml-alert-danger"
            style={{ maxWidth: 420, textAlign: "center", padding: 20 }}
          >
            <Link2Off size={28} style={{ marginBottom: 8 }} />
            <div style={{ fontWeight: 600, marginBottom: 6 }}>
              Original no disponible: {activePhoto.file_name}
            </div>
            <div style={{ fontSize: 12, marginBottom: 12, color: "var(--text-secondary)" }}>
              El archivo fue movido o la unidad extraíble está desconectada. Tus ajustes, estrellas e historial siguen seguros en el catálogo.
            </div>
            <button
              type="button"
              className="ml-btn ml-btn-primary"
              onClick={() => onOpenRelink(activePhoto)}
            >
              Volver a vincular original…
            </button>
          </div>
        )}

        {activePhoto && !activePhoto.is_missing && !liveFrame && thumbUrl && (
          <img
            src={thumbUrl}
            alt=""
            style={{
              width: stageSize.w - pad * 2,
              height: stageSize.h - pad * 2,
              objectFit: "contain",
              filter: "blur(2px)",
            }}
          />
        )}

        {liveFrame && (
          <div
            style={{
              position: "relative",
              flexShrink: 0,
              width: dispW,
              height: dispH,
              transform: `translate(${pan.x}px, ${pan.y}px)`,
              boxShadow: "0 12px 42px rgba(0,0,0,0.65)",
              background:
                "repeating-conic-gradient(#242428 0% 25%, #1b1b1f 0% 50%) 50% / 16px 16px",
            }}
          >
            <canvas
              ref={canvasRef}
              style={{
                width: "100%",
                height: "100%",
                display: "block",
                imageRendering: effectiveScale >= 1 && showsNativePixels ? "pixelated" : "auto",
              }}
            />

            {/* The original sits on top, clipped by the compositor: moving the divider repaints nothing */}
            {liveOriginal && (
              <canvas
                ref={originalCanvasRef}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  pointerEvents: "none",
                  clipPath:
                    beforeAfterMode === "split"
                      ? `inset(0 ${(1 - splitRatio) * 100}% 0 0)`
                      : undefined,
                }}
              />
            )}

            {beforeAfterMode === "split" && (
              <div
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${splitRatio * 100}%`,
                  width: 2,
                  background: "var(--accent)",
                  pointerEvents: "none",
                }}
              />
            )}

            {removal && beforeAfterMode === "off" && (
              <RemovalOverlay
                mapper={photoMapper}
                dispW={dispW}
                dispH={dispH}
                selection={removal.selection}
                objects={removal.objects}
                showObjects={removal.tool === "object" && !removal.removing}
                selectedIds={removal.selectedIds}
                hoveredId={removal.hoveredId}
                working={removal.removing}
              />
            )}

            {/* Live Object Selection Box */}
            {objBoxDrag && (
              <div
                style={{
                  position: "absolute",
                  left: `${Math.min(objBoxDrag.x0, objBoxDrag.x1) * 100}%`,
                  top: `${Math.min(objBoxDrag.y0, objBoxDrag.y1) * 100}%`,
                  width: `${Math.abs(objBoxDrag.x1 - objBoxDrag.x0) * 100}%`,
                  height: `${Math.abs(objBoxDrag.y1 - objBoxDrag.y0) * 100}%`,
                  border: "2px dashed #52a4ff",
                  background: "rgba(82, 164, 255, 0.16)",
                  pointerEvents: "none",
                }}
              />
            )}

            {/* Live Brush Stroke Preview + Brush Ring Cursor */}
            {brushStrokePoints && brushStrokePoints.length > 1 && (
              <svg
                viewBox={`0 0 ${dispW} ${dispH}`}
                preserveAspectRatio="none"
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
              >
                <polyline
                  fill="none"
                  stroke={brushErases ? "rgba(82,164,255,0.75)" : "rgba(235,60,60,0.65)"}
                  strokeWidth={brushDiaPx}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={brushStrokePoints.map(([x, y]) => `${x * dispW},${y * dispH}`).join(" ")}
                />
              </svg>
            )}

            {showsBrush && cursorNorm && (
              <div
                style={{
                  position: "absolute",
                  left: `${cursorNorm.x * 100}%`,
                  top: `${cursorNorm.y * 100}%`,
                  width: Math.max(10, brushDiaPx),
                  height: Math.max(10, brushDiaPx),
                  transform: "translate(-50%, -50%)",
                  borderRadius: "50%",
                  border: `1.5px solid ${brushErases ? "#7cc0ff" : "#ffffff"}`,
                  boxShadow: "0 0 0 1px rgba(0,0,0,0.7)",
                  pointerEvents: "none",
                }}
              />
            )}

            {/* Interactive Radial Gradient Handles (Photo-Space Rotation-Locked + Direct Rotate Pin!) */}
            {masksTabActive && activeMask && activeMask.kind.type === "radial" && !objectPickActive && (() => {
              const k = activeMask.kind;
              const isPS = activeMask.photo_space === true;
              const [vcx, vcy] = isPS ? photoMapper.photoToViewport(k.cx, k.cy) : [k.cx, k.cy];
              const cxCss = vcx * dispW;
              const cyCss = vcy * dispH;
              const pxScaleX = dispW / Math.max(1, photoMapper.outW);
              const pxScaleY = dispH / Math.max(1, photoMapper.outH);
              const rxCss = isPS ? k.rx * photoMapper.baseW * pxScaleX : k.rx * dispW;
              const ryCss = isPS ? k.ry * photoMapper.baseH * pxScaleY : k.ry * dispH;
              const visualDeg = isPS ? k.rotation_deg + photoMapper.totalRotationDeg : k.rotation_deg;
              const vRad = (visualDeg * Math.PI) / 180;
              const cosV = Math.cos(vRad);
              const sinV = Math.sin(vRad);

              // Exact rotated axis handle positions on screen!
              const rxHandleX = cxCss + rxCss * cosV;
              const rxHandleY = cyCss + rxCss * sinV;
              const ryHandleX = cxCss - ryCss * sinV;
              const ryHandleY = cyCss + ryCss * cosV;
              // Top rotation handle 22px outside -ry axis
              const rotDist = ryCss + 22;
              const rotHandleX = cxCss + rotDist * sinV;
              const rotHandleY = cyCss - rotDist * cosV;
              const topEdgeX = cxCss + ryCss * sinV;
              const topEdgeY = cyCss - ryCss * cosV;

              return (
                <div style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
                  <div
                    style={{
                      position: "absolute",
                      left: cxCss - rxCss,
                      top: cyCss - ryCss,
                      width: rxCss * 2,
                      height: ryCss * 2,
                      borderRadius: "50%",
                      border: "1.5px dashed rgba(255,255,255,0.88)",
                      boxShadow: "0 0 0 1px rgba(0,0,0,0.5)",
                      transform: `rotate(${visualDeg}deg)`,
                      transformOrigin: "center center",
                    }}
                  />
                  {/* Rotation stem line */}
                  <svg
                    style={{ position: "absolute", inset: 0, width: "100%", height: "100%", overflow: "visible" }}
                  >
                    <line
                      x1={topEdgeX}
                      y1={topEdgeY}
                      x2={rotHandleX}
                      y2={rotHandleY}
                      stroke="rgba(255,255,255,0.85)"
                      strokeWidth={1.5}
                    />
                  </svg>
                  {/* Direct Rotate Handle */}
                  <div
                    onPointerDown={(e) => {
                      startMaskDrag(e, "rad_rotate", activeMask);
                    }}
                    style={{
                      position: "absolute",
                      left: rotHandleX,
                      top: rotHandleY,
                      width: 13,
                      height: 13,
                      transform: "translate(-50%, -50%)",
                      borderRadius: "50%",
                      background: "#3cc46c",
                      border: "2px solid #fff",
                      cursor: "grab",
                      pointerEvents: "auto",
                    }}
                    title="Arrastra para girar el ángulo de la máscara radial"
                  />
                  {/* Center move pin */}
                  <div
                    onPointerDown={(e) => {
                      startMaskDrag(e, "rad_center", activeMask);
                    }}
                    style={{
                      position: "absolute",
                      left: cxCss,
                      top: cyCss,
                      width: 14,
                      height: 14,
                      transform: "translate(-50%, -50%)",
                      borderRadius: "50%",
                      background: "var(--accent)",
                      border: "2px solid #fff",
                      cursor: "move",
                      pointerEvents: "auto",
                    }}
                    title="Arrastra para mover la máscara radial"
                  />
                  {/* Rotated X-axis radius handle */}
                  <div
                    onPointerDown={(e) => {
                      startMaskDrag(e, "rad_rx", activeMask);
                    }}
                    style={{
                      position: "absolute",
                      left: rxHandleX,
                      top: rxHandleY,
                      width: 11,
                      height: 11,
                      transform: `translate(-50%, -50%) rotate(${visualDeg}deg)`,
                      borderRadius: 2,
                      background: "#fff",
                      border: "2px solid #18181b",
                      cursor: "pointer",
                      pointerEvents: "auto",
                    }}
                    title="Ajustar ancho radial"
                  />
                  {/* Rotated Y-axis radius handle */}
                  <div
                    onPointerDown={(e) => {
                      startMaskDrag(e, "rad_ry", activeMask);
                    }}
                    style={{
                      position: "absolute",
                      left: ryHandleX,
                      top: ryHandleY,
                      width: 11,
                      height: 11,
                      transform: `translate(-50%, -50%) rotate(${visualDeg}deg)`,
                      borderRadius: 2,
                      background: "#fff",
                      border: "2px solid #18181b",
                      cursor: "pointer",
                      pointerEvents: "auto",
                    }}
                    title="Ajustar alto radial"
                  />
                </div>
              );
            })()}

            {/* Interactive Linear Gradient Handles (Photo-Space Rotation-Locked!) */}
            {masksTabActive && activeMask && activeMask.kind.type === "linear" && !objectPickActive && (() => {
              const k = activeMask.kind;
              const isPS = activeMask.photo_space === true;
              const [vx0, vy0] = isPS ? photoMapper.photoToViewport(k.x0, k.y0) : [k.x0, k.y0];
              const [vx1, vy1] = isPS ? photoMapper.photoToViewport(k.x1, k.y1) : [k.x1, k.y1];
              return (
                <div style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
                  >
                    <line
                      x1={vx0 * 100}
                      y1={vy0 * 100}
                      x2={vx1 * 100}
                      y2={vy1 * 100}
                      stroke="#ffffff"
                      strokeWidth={0.5}
                      strokeDasharray="1.5 1.5"
                    />
                  </svg>
                  <div
                    onPointerDown={(e) => {
                      startMaskDrag(e, "lin_start", activeMask);
                    }}
                    style={{
                      position: "absolute",
                      left: `${vx0 * 100}%`,
                      top: `${vy0 * 100}%`,
                      width: 14,
                      height: 14,
                      transform: "translate(-50%, -50%)",
                      borderRadius: "50%",
                      background: "var(--accent)",
                      border: "2px solid #fff",
                      cursor: "move",
                      pointerEvents: "auto",
                    }}
                    title="Inicio (100 % efecto)"
                  />
                  <div
                    onPointerDown={(e) => {
                      startMaskDrag(e, "lin_end", activeMask);
                    }}
                    style={{
                      position: "absolute",
                      left: `${vx1 * 100}%`,
                      top: `${vy1 * 100}%`,
                      width: 12,
                      height: 12,
                      transform: "translate(-50%, -50%)",
                      borderRadius: "50%",
                      background: "#1c1c20",
                      border: "2px solid #fff",
                      cursor: "move",
                      pointerEvents: "auto",
                    }}
                    title="Fin (0 % efecto)"
                  />
                </div>
              );
            })()}

            {/* Interactive Crop & Rule-of-Thirds Overlay (RF25, RF26), over the uncropped photo */}
            {cropModeActive && shownGeometry.crop.w === 1 && shownGeometry.crop.h === 1 && (
              <div style={{ position: "absolute", inset: 0, pointerEvents: "auto" }}>
                <div
                  style={{
                    position: "absolute",
                    left: `${draftCrop.x * 100}%`,
                    top: `${draftCrop.y * 100}%`,
                    width: `${draftCrop.w * 100}%`,
                    height: `${draftCrop.h * 100}%`,
                    border: "2px solid #ffffff",
                    boxShadow: "0 0 0 9999px rgba(0, 0, 0, 0.52)",
                    cursor: "move",
                  }}
                  onPointerDown={(e) => startCropDrag(e, "move")}
                >
                  <div
                    style={{
                      position: "absolute",
                      inset: 0,
                      backgroundImage:
                        "linear-gradient(to right, transparent 33.2%, rgba(255,255,255,0.45) 33.3%, transparent 33.5%, transparent 66.5%, rgba(255,255,255,0.45) 66.6%, transparent 66.8%), linear-gradient(to bottom, transparent 33.2%, rgba(255,255,255,0.45) 33.3%, transparent 33.5%, transparent 66.5%, rgba(255,255,255,0.45) 66.6%, transparent 66.8%)",
                      pointerEvents: "none",
                    }}
                  />
                  {(["nw", "ne", "sw", "se"] as const).map((corner) => (
                    <div
                      key={corner}
                      onPointerDown={(e) => startCropDrag(e, corner)}
                      style={{
                        position: "absolute",
                        width: 12,
                        height: 12,
                        background: "#ffffff",
                        border: "2px solid #18181b",
                        top: corner.includes("n") ? -6 : undefined,
                        bottom: corner.includes("s") ? -6 : undefined,
                        left: corner.includes("w") ? -6 : undefined,
                        right: corner.includes("e") ? -6 : undefined,
                        cursor:
                          corner === "nw" || corner === "se" ? "nwse-resize" : "nesw-resize",
                      }}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {isLoading && activePhoto && !activePhoto.is_missing && (
          <div
            style={{
              position: "absolute",
              bottom: 10,
              right: 12,
              fontSize: 11,
              background: "rgba(18,18,22,0.82)",
              padding: "3px 8px",
              borderRadius: 4,
              color: "var(--text-secondary)",
            }}
          >
            Revelando…
          </div>
        )}
      </div>

      {/* Bottom Viewport Toolbar */}
      <div className="ml-viewport-toolbar" role="toolbar" aria-label="Controles del visor">
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <button
            type="button"
            className={`ml-icon-btn ${panels.left ? "active" : ""}`}
            onClick={() => onTogglePanel("left")}
            aria-pressed={panels.left}
            title="Panel izquierdo (F7)"
          >
            <PanelLeft size={15} />
          </button>
          <button
            type="button"
            className={`ml-icon-btn ${panels.bottom ? "active" : ""}`}
            onClick={() => onTogglePanel("bottom")}
            aria-pressed={panels.bottom}
            title="Tira de miniaturas (F6)"
          >
            <PanelBottom size={15} />
          </button>
          <button
            type="button"
            className={`ml-icon-btn ${panels.right ? "active" : ""}`}
            onClick={() => onTogglePanel("right")}
            aria-pressed={panels.right}
            title="Panel de revelado (F8)"
          >
            <PanelRight size={15} />
          </button>

          <span style={{ width: 1, height: 18, background: "var(--border-subtle)", margin: "0 4px" }} />

          <button
            type="button"
            className={`ml-icon-btn ${masksTabActive ? "active" : ""}`}
            disabled={!activePhoto}
            onClick={onToggleMasksTab}
            title="Máscaras y detección de objetos (M)"
            aria-label="Máscaras"
          >
            <Layers size={15} />
          </button>
          <button
            type="button"
            className={`ml-icon-btn ${removal ? "active" : ""}`}
            disabled={!activePhoto}
            onClick={onToggleRemovalTab}
            title="Eliminar objetos (B)"
            aria-label="Eliminar objetos"
          >
            <Eraser size={15} />
          </button>
          <button
            type="button"
            className={`ml-icon-btn ${cropModeActive ? "active" : ""}`}
            disabled={!activePhoto}
            onClick={onToggleCropMode}
            title="Recorte y encuadre (R)"
            aria-label="Herramienta de recorte"
          >
            <Crop size={15} />
          </button>
          <button
            type="button"
            className={`ml-icon-btn ${eyedropperActive ? "active" : ""}`}
            disabled={!activePhoto}
            onClick={onToggleEyedropper}
            title="Cuentagotas de balance de blancos (W)"
            aria-label="Cuentagotas de balance de blancos"
          >
            <Pipette size={15} />
          </button>
          <button
            type="button"
            className="ml-icon-btn"
            disabled={!activePhoto}
            onClick={onRotate90}
            title="Girar 90° en sentido horario"
            aria-label="Girar 90 grados"
          >
            <RotateCw size={15} />
          </button>

          <button
            type="button"
            className="ml-btn ml-btn-sm"
            disabled={!activePhoto}
            onClick={(e) => onOpenBatchSync(e.currentTarget)}
            title="Copiar grupos de ajustes elegidos a la selección (RF33)"
          >
            <Copy size={12} />
            Sincronizar{selectedCount > 1 ? ` (${selectedCount})` : "…"}
          </button>
        </div>

        {activePhoto && (
          <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flexShrink: 1 }}>
            <button
              type="button"
              className="ml-icon-btn"
              onClick={onToggleFavorite}
              aria-pressed={activePhoto.is_favorite}
              title="Favorita (F)"
            >
              <Heart
                size={15}
                color={activePhoto.is_favorite ? "var(--fav-rose)" : "currentColor"}
                fill={activePhoto.is_favorite ? "var(--fav-rose)" : "none"}
              />
            </button>

            <div className="ml-stars" role="group" aria-label="Calificación por estrellas (0-5)">
              {[1, 2, 3, 4, 5].map((n) => (
                <button
                  key={n}
                  type="button"
                  className={`ml-star-btn ${activePhoto.stars >= n ? "filled" : ""}`}
                  aria-label={`${n} estrellas`}
                  onClick={() => onSetStars(activePhoto.stars === n ? 0 : n)}
                >
                  <Star size={14} fill={activePhoto.stars >= n ? "currentColor" : "none"} />
                </button>
              ))}
            </div>

            <span
              className="tabular"
              style={{
                fontSize: 11,
                color: "var(--text-muted)",
                maxWidth: 220,
                minWidth: 0,
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
              title={`${activePhoto.path} · ${orientedPhotoDims(activePhoto).join("×")}`}
            >
              {activePhoto.file_name} · {orientedPhotoDims(activePhoto).join("×")} · {activePhoto.format}
            </span>
          </div>
        )}

        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <button
            type="button"
            className={`ml-btn ml-btn-sm ${zoomMode === "fit" ? "ml-btn-active" : ""}`}
            disabled={!activePhoto}
            onClick={() => onZoomChange("fit", fitScale, { x: 0, y: 0 })}
          >
            Ajustar
          </button>
          <button
            type="button"
            className={`ml-btn ml-btn-sm ${zoomMode === "100" ? "ml-btn-active" : ""}`}
            disabled={!activePhoto}
            onClick={() => onZoomChange("100", 1.0, { x: 0, y: 0 })}
            title="Escala 100%: 1 píxel de imagen = 1 píxel físico del monitor (RF08)"
          >
            100 %
          </button>
          <button
            type="button"
            className="ml-icon-btn"
            disabled={!activePhoto}
            aria-label="Alejar"
            onClick={() => zoomTo(effectiveScale / 1.25)}
          >
            <ZoomOut size={14} />
          </button>
          <span className="tabular" style={{ fontSize: 11, minWidth: 38, textAlign: "center", color: "var(--text-secondary)" }}>
            {activePhoto ? `${Math.round(effectiveScale * 100)}%` : "—"}
          </span>
          <button
            type="button"
            className="ml-icon-btn"
            disabled={!activePhoto}
            aria-label="Acercar"
            onClick={() => zoomTo(effectiveScale * 1.25)}
          >
            <ZoomIn size={14} />
          </button>
        </div>
      </div>
    </div>
  );
});
