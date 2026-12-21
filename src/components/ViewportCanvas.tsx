import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Copy,
  Crop,
  Crosshair,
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
import { createPhotoGeometryMapper } from "../utils/geometry";
import type { BrushToolConfig } from "./MasksPanel";

interface ViewportCanvasProps {
  activePhoto: PhotoRecord | null;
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
  zoomMode: "fit" | "100" | "custom";
  zoomScale: number;
  pan: { x: number; y: number };
  onZoomChange: (
    mode: "fit" | "100" | "custom",
    scale: number,
    pan: { x: number; y: number }
  ) => void;
  onSampleEyedropper: (normX: number, normY: number) => void;
  onCommitCrop: (crop: Recipe["geometry"]["crop"]) => void;
  onDetectObjectBox: (seedX: number, seedY: number, boxW: number, boxH: number) => void;
  onUpdateActiveMaskPreview: (nextMask: MaskLayer) => void;
  onCommitActiveMask: (nextMask: MaskLayer, label: string) => void;
  onAppendBrushStroke: (stroke: BrushStroke) => void;
  onToggleCropMode: () => void;
  onToggleMasksTab: () => void;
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

export const ViewportCanvas: React.FC<ViewportCanvasProps> = ({
  activePhoto,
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
  zoomMode,
  zoomScale,
  pan,
  onZoomChange,
  onSampleEyedropper,
  onCommitCrop,
  onDetectObjectBox,
  onUpdateActiveMaskPreview,
  onCommitActiveMask,
  onAppendBrushStroke,
  onToggleCropMode,
  onToggleMasksTab,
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
    mode: "move" | "nw" | "ne" | "sw" | "se";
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
    handle: "rad_center" | "rad_rx" | "rad_ry" | "rad_rotate" | "lin_start" | "lin_end";
    origMask: MaskLayer;
  } | null>(null);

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
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        setSpaceDown(false);
        setPanDrag(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, []);

  const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
  const imgW = frame?.header.width ?? 1;
  const imgH = frame?.header.height ?? 1;
  const physical100CssW = imgW / dpr;
  const physical100CssH = imgH / dpr;

  const pad = 28;
  const fitScale = Math.min(
    Math.max(0.05, (stageSize.w - pad * 2) / Math.max(1, physical100CssW)),
    Math.max(0.05, (stageSize.h - pad * 2) / Math.max(1, physical100CssH))
  );

  const effectiveScale =
    zoomMode === "fit" ? fitScale : zoomMode === "100" ? 1.0 : zoomScale;
  const dispW = physical100CssW * effectiveScale;
  const dispH = physical100CssH * effectiveScale;

  // Exact photo-space <-> viewport-space mapper matching Rust `ViewportPhotoMapper`!
  const basePhotoW = frame?.header.base_width ?? activePhoto?.width ?? imgW;
  const basePhotoH = frame?.header.base_height ?? activePhoto?.height ?? imgH;
  const photoMapper = useMemo(
    () => createPhotoGeometryMapper(basePhotoW, basePhotoH, recipe.geometry),
    [basePhotoW, basePhotoH, recipe.geometry]
  );

  const clientToImageNorm = (clientX: number, clientY: number): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    return [Math.max(0, Math.min(1, nx)), Math.max(0, Math.min(1, ny))];
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frame) return;
    const w = frame.header.width;
    const h = frame.header.height;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const activeRgba =
      beforeAfterMode === "hold" &&
      originalFrame &&
      originalFrame.header.width === w &&
      originalFrame.header.height === h
        ? originalFrame.rgba
        : frame.rgba;

    const needsPixelMutation =
      (beforeAfterMode === "split" &&
        originalFrame &&
        originalFrame.header.width === w &&
        originalFrame.header.height === h) ||
      showClippingOverlay;

    // Zero-copy fast path: pass activeRgba directly into ImageData (saves 5.76 MB copy every frame!)
    let pixels: Uint8ClampedArray<ArrayBuffer>;
    if (!needsPixelMutation && activeRgba.buffer instanceof ArrayBuffer) {
      pixels = activeRgba as Uint8ClampedArray<ArrayBuffer>;
    } else {
      pixels = new Uint8ClampedArray(activeRgba);
      if (
        beforeAfterMode === "split" &&
        originalFrame &&
        originalFrame.header.width === w &&
        originalFrame.header.height === h
      ) {
        const splitX = Math.round(w * splitRatio);
        for (let y = 0; y < h; y++) {
          const rowOffset = y * w * 4;
          const copyEnd = rowOffset + splitX * 4;
          pixels.set(originalFrame.rgba.subarray(rowOffset, copyEnd), rowOffset);
        }
      }

      if (showClippingOverlay) {
        for (let i = 0; i < pixels.length; i += 4) {
          const r = pixels[i];
          const g = pixels[i + 1];
          const b = pixels[i + 2];
          if (r === 255 || g === 255 || b === 255) {
            pixels[i] = 255;
            pixels[i + 1] = 48;
            pixels[i + 2] = 48;
          } else if (r === 0 && g === 0 && b === 0) {
            pixels[i] = 40;
            pixels[i + 1] = 128;
            pixels[i + 2] = 255;
          }
        }
      }
    }

    const imgData = new ImageData(pixels, w, h);
    ctx.putImageData(imgData, 0, 0);
  }, [frame, originalFrame, beforeAfterMode, splitRatio, showClippingOverlay]);

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!frame || !stageRef.current) return;
    e.preventDefault();
    const rect = stageRef.current.getBoundingClientRect();
    const cx = e.clientX - rect.left - rect.width / 2;
    const cy = e.clientY - rect.top - rect.height / 2;

    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    const nextScale = Math.max(fitScale * 0.5, Math.min(8.0, effectiveScale * factor));
    const ratio = nextScale / effectiveScale;

    const nextPanX = cx - (cx - pan.x) * ratio;
    const nextPanY = cy - (cy - pan.y) * ratio;

    const maxPanX = Math.max(0, (physical100CssW * nextScale - rect.width) / 2 + 80);
    const maxPanY = Math.max(0, (physical100CssH * nextScale - rect.height) / 2 + 80);
    const clampedX = Math.max(-maxPanX, Math.min(maxPanX, nextPanX));
    const clampedY = Math.max(-maxPanY, Math.min(maxPanY, nextPanY));

    const isNear100 = Math.abs(nextScale - 1.0) < 0.03;
    onZoomChange(isNear100 ? "100" : "custom", isNear100 ? 1.0 : nextScale, {
      x: clampedX,
      y: clampedY,
    });
  };

  const canBrushNow =
    masksTabActive &&
    brushConfig.active &&
    !spaceDown &&
    activeMask !== null &&
    (activeMask.kind.type === "brush" ||
      activeMask.kind.type === "auto_person" ||
      activeMask.kind.type === "auto_subject" ||
      activeMask.kind.type === "auto_sky" ||
      activeMask.kind.type === "auto_object" ||
      activeMask.kind.type === "auto_layer");

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!frame) return;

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

    if (e.button !== 0) return;

    // 2. Eyedropper click sampling (RF20)
    if (eyedropperActive) {
      const pt = clientToImageNorm(e.clientX, e.clientY);
      if (pt) onSampleEyedropper(pt[0], pt[1]);
      return;
    }

    // 3. Automatic Object Detection Click / Drag Box!
    if (masksTabActive && objectPickActive) {
      const pt = clientToImageNorm(e.clientX, e.clientY);
      if (pt) {
        e.currentTarget.setPointerCapture(e.pointerId);
        setObjBoxDrag({ x0: pt[0], y0: pt[1], x1: pt[0], y1: pt[1] });
      }
      return;
    }

    // 4. Freehand Mask Brush / Refine Brush painting!
    if (canBrushNow) {
      const pt = clientToImageNorm(e.clientX, e.clientY);
      if (pt) {
        e.currentTarget.setPointerCapture(e.pointerId);
        setBrushStrokePoints([pt]);
      }
    }
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const normPt = clientToImageNorm(e.clientX, e.clientY);
    if (normPt && canBrushNow) {
      setCursorNorm({ x: normPt[0], y: normPt[1] });
    } else if (cursorNorm) {
      setCursorNorm(null);
    }

    if (panDrag) {
      const dx = e.clientX - panDrag.startX;
      const dy = e.clientY - panDrag.startY;
      onZoomChange(zoomMode === "fit" ? "custom" : zoomMode, effectiveScale, {
        x: panDrag.origX + dx,
        y: panDrag.origY + dy,
      });
      return;
    }

    if (objBoxDrag && normPt) {
      setObjBoxDrag({ ...objBoxDrag, x1: normPt[0], y1: normPt[1] });
      return;
    }

    if (brushStrokePoints && normPt) {
      const last = brushStrokePoints[brushStrokePoints.length - 1];
      if (Math.hypot(normPt[0] - last[0], normPt[1] - last[1]) > 0.008) {
        setBrushStrokePoints([...brushStrokePoints, normPt]);
      }
      return;
    }

    if (maskHandleDrag && normPt) {
      const m = maskHandleDrag.origMask;
      const isPS = m.photo_space === true;
      const targetPt = isPS ? photoMapper.viewportToPhoto(normPt[0], normPt[1]) : normPt;

      if (m.kind.type === "radial") {
        let nextKind = { ...m.kind };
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
            if (maskHandleDrag.handle === "rad_rx") {
              nextKind.rx = Number(Math.max(0.02, Math.abs(lx) / Math.max(1, evalW)).toFixed(4));
            } else if (maskHandleDrag.handle === "rad_ry") {
              nextKind.ry = Number(Math.max(0.02, Math.abs(ly) / Math.max(1, evalH)).toFixed(4));
            }
          }
        }
        onUpdateActiveMaskPreview({ ...m, kind: nextKind });
      } else if (m.kind.type === "linear") {
        let nextKind = { ...m.kind };
        if (maskHandleDrag.handle === "lin_start") {
          nextKind.x0 = Number(targetPt[0].toFixed(4));
          nextKind.y0 = Number(targetPt[1].toFixed(4));
        } else if (maskHandleDrag.handle === "lin_end") {
          nextKind.x1 = Number(targetPt[0].toFixed(4));
          nextKind.y1 = Number(targetPt[1].toFixed(4));
        }
        onUpdateActiveMaskPreview({ ...m, kind: nextKind });
      }
      return;
    }

    if (cropDrag && canvasRef.current) {
      const rect = canvasRef.current.getBoundingClientRect();
      const dx = (e.clientX - cropDrag.startX) / Math.max(1, rect.width);
      const dy = (e.clientY - cropDrag.startY) / Math.max(1, rect.height);
      const o = cropDrag.orig;
      let { x, y, w, h } = o;

      if (cropDrag.mode === "move") {
        x = Math.max(0, Math.min(1 - w, o.x + dx));
        y = Math.max(0, Math.min(1 - h, o.y + dy));
      } else if (cropDrag.mode === "se") {
        w = Math.max(0.08, Math.min(1 - o.x, o.w + dx));
        h = Math.max(0.08, Math.min(1 - o.y, o.h + dy));
      } else if (cropDrag.mode === "nw") {
        const nx = Math.max(0, Math.min(o.x + o.w - 0.08, o.x + dx));
        const ny = Math.max(0, Math.min(o.y + o.h - 0.08, o.y + dy));
        w = o.w + (o.x - nx);
        h = o.h + (o.y - ny);
        x = nx;
        y = ny;
      } else if (cropDrag.mode === "ne") {
        const ny = Math.max(0, Math.min(o.y + o.h - 0.08, o.y + dy));
        w = Math.max(0.08, Math.min(1 - o.x, o.w + dx));
        h = o.h + (o.y - ny);
        y = ny;
      } else if (cropDrag.mode === "sw") {
        const nx = Math.max(0, Math.min(o.x + o.w - 0.08, o.x + dx));
        w = o.w + (o.x - nx);
        h = Math.max(0.08, Math.min(1 - o.y, o.h + dy));
        x = nx;
      }

      setDraftCrop({
        ...o,
        x: Number(x.toFixed(4)),
        y: Number(y.toFixed(4)),
        w: Number(w.toFixed(4)),
        h: Number(h.toFixed(4)),
      });
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (panDrag) {
      setPanDrag(null);
    }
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
      const bw = maxX - minX;
      const bh = maxY - minY;
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      // Single click sends small box (< 0.14 => point prompt in SAM); dragged box sends exact photo-space bbox!
      onDetectObjectBox(cx, cy, Math.max(0.08, bw), Math.max(0.08, bh));
    }
    if (brushStrokePoints && brushStrokePoints.length > 0) {
      const isPS = activeMask?.photo_space === true;
      const pts: [number, number][] = isPS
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
    if (maskHandleDrag && activeMask) {
      setMaskHandleDrag(null);
      onCommitActiveMask(activeMask, `Mover ${activeMask.name}`);
    }
    if (cropDrag) {
      setCropDrag(null);
      onCommitCrop(draftCrop);
    }
  };

  const cursorStyle = panDrag
    ? "grabbing"
    : spaceDown
      ? "grab"
      : eyedropperActive || objectPickActive
        ? "crosshair"
        : canBrushNow
          ? "none"
          : "default";

  const brushDiaPx = brushConfig.radius * 2 * Math.max(dispW, dispH);

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      <div
        ref={stageRef}
        className="ml-viewport-stage"
        style={{ cursor: cursorStyle }}
        onWheel={handleWheel}
        onPointerDown={handleStagePointerDown}
        onPointerMove={handleStagePointerMove}
        onPointerUp={handleStagePointerUp}
        onPointerLeave={() => setCursorNorm(null)}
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
        {canBrushNow && !objectPickActive && (
          <div className="ml-overlay-banner">
            <Paintbrush size={13} color={brushConfig.erase ? "var(--danger-red)" : "var(--accent)"} />
            {brushConfig.erase
              ? "Pincel borrador activo — arrastra sobre la foto para restar de la máscara"
              : "Pincel activo — arrastra sobre la foto para añadir a la máscara"}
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

        {activePhoto && !activePhoto.is_missing && (
          <div
            style={{
              position: "relative",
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
                imageRendering: effectiveScale >= 1 ? "pixelated" : "auto",
              }}
            />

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
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
              >
                <polyline
                  fill="none"
                  stroke={brushConfig.erase ? "rgba(82,164,255,0.75)" : "rgba(235,60,60,0.65)"}
                  strokeWidth={brushConfig.radius * 180}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={brushStrokePoints.map(([x, y]) => `${x * 100},${y * 100}`).join(" ")}
                />
              </svg>
            )}

            {canBrushNow && cursorNorm && (
              <div
                style={{
                  position: "absolute",
                  left: `${cursorNorm.x * 100}%`,
                  top: `${cursorNorm.y * 100}%`,
                  width: Math.max(10, brushDiaPx),
                  height: Math.max(10, brushDiaPx),
                  transform: "translate(-50%, -50%)",
                  borderRadius: "50%",
                  border: `1.5px solid ${brushConfig.erase ? "#7cc0ff" : "#ffffff"}`,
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
                      e.stopPropagation();
                      setMaskHandleDrag({ handle: "rad_rotate", origMask: activeMask });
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
                      e.stopPropagation();
                      setMaskHandleDrag({ handle: "rad_center", origMask: activeMask });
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
                      e.stopPropagation();
                      setMaskHandleDrag({ handle: "rad_rx", origMask: activeMask });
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
                      e.stopPropagation();
                      setMaskHandleDrag({ handle: "rad_ry", origMask: activeMask });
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
                      e.stopPropagation();
                      setMaskHandleDrag({ handle: "lin_start", origMask: activeMask });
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
                      e.stopPropagation();
                      setMaskHandleDrag({ handle: "lin_end", origMask: activeMask });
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

            {/* Interactive Crop & Rule-of-Thirds Overlay (RF25, RF26) */}
            {cropModeActive && (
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
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    setCropDrag({
                      mode: "move",
                      startX: e.clientX,
                      startY: e.clientY,
                      orig: draftCrop,
                    });
                  }}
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
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setCropDrag({
                          mode: corner,
                          startX: e.clientX,
                          startY: e.clientY,
                          orig: draftCrop,
                        });
                      }}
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
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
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
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
              title={activePhoto.path}
            >
              {activePhoto.file_name} · {activePhoto.width}×{activePhoto.height} · {activePhoto.format}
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
            onClick={() =>
              onZoomChange("custom", Math.max(fitScale * 0.5, effectiveScale / 1.25), pan)
            }
          >
            <ZoomOut size={14} />
          </button>
          <span className="tabular" style={{ fontSize: 11, minWidth: 38, textAlign: "center", color: "var(--text-secondary)" }}>
            {Math.round(effectiveScale * 100)}%
          </span>
          <button
            type="button"
            className="ml-icon-btn"
            disabled={!activePhoto}
            aria-label="Acercar"
            onClick={() =>
              onZoomChange("custom", Math.min(8.0, effectiveScale * 1.25), pan)
            }
          >
            <ZoomIn size={14} />
          </button>
        </div>
      </div>
    </div>
  );
};
