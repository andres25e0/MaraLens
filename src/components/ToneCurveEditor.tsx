import React, { useMemo, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import type { CurvePoint, HistogramData, ToneCurves } from "../types/maralens";
import { evaluateCurveSpline } from "../utils/format";
import { useDeferred } from "../utils/hooks";

type CurveChannel = "master" | "red" | "green" | "blue";

interface ToneCurveEditorProps {
  curves: ToneCurves;
  histogram: HistogramData | null;
  disabled?: boolean;
  onPreviewCurves: (next: ToneCurves) => void;
  onCommitCurves: (next: ToneCurves, label: string) => void;
}

const CHANNEL_META: Record<CurveChannel, { label: string; stroke: string }> = {
  master: { label: "RGB", stroke: "#ececf0" },
  red: { label: "Rojo", stroke: "#ff6666" },
  green: { label: "Verde", stroke: "#5ce089" },
  blue: { label: "Azul", stroke: "#68a8ff" },
};

const BOX = 240;
const PAD = 10;
const INNER = BOX - PAD * 2;

export const ToneCurveEditor: React.FC<ToneCurveEditorProps> = ({
  curves,
  histogram,
  disabled = false,
  onPreviewCurves,
  onCommitCurves,
}) => {
  const [channel, setChannel] = useState<CurveChannel>("master");
  const [selected, setSelectedIdx] = useState<number | null>(null);
  const [dragged, setDragIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const movedRef = useRef(false);

  const points = curves[channel];
  // Undo, presets or another photo can leave fewer points than when these were chosen.
  const selectedIdx = selected !== null && selected < points.length ? selected : null;
  const dragIdx = dragged !== null && dragged < points.length ? dragged : null;

  const splinePath = useMemo(() => {
    const samples = evaluateCurveSpline(points, 96);
    return samples
      .map((p, i) => {
        const sx = PAD + p.x * INNER;
        const sy = PAD + (1 - p.y) * INNER;
        return `${i === 0 ? "M" : "L"}${sx.toFixed(1)},${sy.toFixed(1)}`;
      })
      .join(" ");
  }, [points]);

  const histogramPath = useMemo(() => {
    if (!histogram) return "";
    const bins =
      channel === "red"
        ? histogram.red
        : channel === "green"
          ? histogram.green
          : channel === "blue"
            ? histogram.blue
            : histogram.luma;
    let maxV = 1;
    for (let i = 2; i < 254; i++) maxV = Math.max(maxV, bins[i] || 0);
    const cmds = [`M${PAD},${PAD + INNER}`];
    for (let i = 0; i < 256; i += 2) {
      const x = PAD + (i / 255) * INNER;
      const y = PAD + INNER - Math.min(1, (bins[i] || 0) / maxV) * INNER * 0.85;
      cmds.push(`L${x.toFixed(1)},${y.toFixed(1)}`);
    }
    cmds.push(`L${PAD + INNER},${PAD + INNER} Z`);
    return cmds.join(" ");
  }, [histogram, channel]);

  const keyboardCommit = useDeferred(
    () => onCommitCurves(curves, `Curva ${CHANNEL_META[channel].label}`),
    400
  );

  const updateChannel = (nextPts: CurvePoint[], commit: boolean, label?: string) => {
    const next: ToneCurves = {
      ...curves,
      [channel]: nextPts,
    };
    onPreviewCurves(next);
    if (commit) {
      onCommitCurves(next, label ?? `Curva ${CHANNEL_META[channel].label}`);
    }
  };

  const clientToNormalized = (clientX: number, clientY: number): CurvePoint => {
    const svg = svgRef.current;
    if (!svg) return { x: 0.5, y: 0.5 };
    const rect = svg.getBoundingClientRect();
    const scaleX = BOX / rect.width;
    const scaleY = BOX / rect.height;
    const px = (clientX - rect.left) * scaleX;
    const py = (clientY - rect.top) * scaleY;
    const x = Math.max(0, Math.min(1, (px - PAD) / INNER));
    const y = Math.max(0, Math.min(1, 1 - (py - PAD) / INNER));
    return { x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) };
  };

  const handleSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (disabled || e.button !== 0) return;
    const pt = clientToNormalized(e.clientX, e.clientY);

    // Check if clicking an existing point within hit radius
    const hit = points.findIndex(
      (p) => Math.hypot(p.x - pt.x, p.y - pt.y) < 0.055
    );
    movedRef.current = false;
    if (hit !== -1) {
      setSelectedIdx(hit);
      setDragIdx(hit);
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    // Add a new point keeping strict ascending X order (RF22: points never cross horizontally!)
    if (points.length >= 16) return;
    const minSep = 0.025;
    if (points.some((p) => Math.abs(p.x - pt.x) < minSep)) return;

    const next = [...points, pt].sort((a, b) => a.x - b.x);
    const insertedIdx = next.findIndex((p) => p.x === pt.x && p.y === pt.y);
    setSelectedIdx(insertedIdx);
    setDragIdx(insertedIdx);
    e.currentTarget.setPointerCapture(e.pointerId);
    movedRef.current = true;
    updateChannel(next, false);
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragIdx === null || disabled) return;
    const pt = clientToNormalized(e.clientX, e.clientY);
    const next = [...points];
    const isFirst = dragIdx === 0;
    const isLast = dragIdx === points.length - 1;

    // Strictly clamp horizontal range between neighbor points so they NEVER cross (RF22)
    const minX = isFirst ? 0 : points[dragIdx - 1].x + 0.02;
    const maxX = isLast ? 1 : points[dragIdx + 1].x - 0.02;
    const clampedX = isFirst ? 0 : isLast ? 1 : Math.max(minX, Math.min(maxX, pt.x));

    next[dragIdx] = {
      x: Number(clampedX.toFixed(4)),
      y: pt.y,
    };
    movedRef.current = true;
    updateChannel(next, false);
  };

  const handleSvgPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragIdx === null) return;
    setDragIdx(null);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (movedRef.current) updateChannel(points, true);
    movedRef.current = false;
  };

  const removePointAt = (idx: number) => {
    if (disabled || idx <= 0 || idx >= points.length - 1) return;
    const next = points.filter((_, i) => i !== idx);
    setSelectedIdx(null);
    updateChannel(next, true, `Eliminar punto curva ${CHANNEL_META[channel].label}`);
  };

  const handleResetChannel = () => {
    if (disabled) return;
    setSelectedIdx(null);
    updateChannel(
      [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      true,
      `Restablecer curva ${CHANNEL_META[channel].label}`
    );
  };

  return (
    <div className="ml-curve-box">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
        <div role="tablist" aria-label="Canal de curva de tonos" style={{ display: "flex", gap: 4 }}>
          {(["master", "red", "green", "blue"] as CurveChannel[]).map((ch) => (
            <button
              key={ch}
              type="button"
              role="tab"
              aria-selected={channel === ch}
              className={`ml-btn ml-btn-sm ${channel === ch ? "ml-btn-active" : "ml-btn-ghost"}`}
              onClick={() => {
                keyboardCommit.flush();
                setChannel(ch);
                setSelectedIdx(null);
              }}
              style={{
                borderBottomColor: channel === ch ? CHANNEL_META[ch].stroke : undefined,
              }}
            >
              {CHANNEL_META[ch].label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="ml-btn ml-btn-sm ml-btn-ghost"
          onClick={handleResetChannel}
          disabled={disabled}
          title="Restablecer canal actual a diagonal identidad (RF22)"
          aria-label={`Restablecer curva ${CHANNEL_META[channel].label}`}
        >
          <RotateCcw size={12} />
          Restablecer
        </button>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${BOX} ${BOX}`}
        tabIndex={0}
        role="application"
        aria-label={`Editor de curva de tonos ${CHANNEL_META[channel].label}. Haz clic para añadir puntos, arrastra para mover, clic derecho o tecla Supr para eliminar.`}
        style={{
          width: "100%",
          aspectRatio: "1 / 1",
          display: "block",
          background: "#121215",
          borderRadius: 3,
          cursor: disabled ? "default" : "crosshair",
        }}
        onPointerDown={handleSvgPointerDown}
        onPointerMove={handleSvgPointerMove}
        onPointerUp={handleSvgPointerUp}
        onPointerCancel={handleSvgPointerUp}
        onBlur={keyboardCommit.flush}
        onKeyDown={(e) => {
          if (selectedIdx === null || disabled) return;
          if (e.key === "Delete" || e.key === "Backspace") {
            e.preventDefault();
            e.stopPropagation();
            removePointAt(selectedIdx);
          } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            e.stopPropagation();
            const delta = (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 0.05 : 0.01);
            const next = [...points];
            next[selectedIdx] = {
              ...next[selectedIdx],
              y: Number(Math.max(0, Math.min(1, next[selectedIdx].y + delta)).toFixed(4)),
            };
            updateChannel(next, false);
            keyboardCommit.schedule();
          }
        }}
      >
        {/* 4x4 grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const pos = PAD + t * INNER;
          return (
            <g key={t}>
              <line x1={pos} y1={PAD} x2={pos} y2={PAD + INNER} stroke="#2b2b32" strokeWidth={1} />
              <line x1={PAD} y1={pos} x2={PAD + INNER} y2={pos} stroke="#2b2b32" strokeWidth={1} />
            </g>
          );
        })}

        {/* Histogram backdrop */}
        {histogramPath && <path d={histogramPath} fill="rgba(255,255,255,0.08)" />}

        {/* Reference identity diagonal */}
        <line
          x1={PAD}
          y1={PAD + INNER}
          x2={PAD + INNER}
          y2={PAD}
          stroke="#4c4c57"
          strokeWidth={1}
          strokeDasharray="4 4"
        />

        {/* Interpolated spline curve */}
        <path
          d={splinePath}
          fill="none"
          stroke={CHANNEL_META[channel].stroke}
          strokeWidth={2}
        />

        {/* Control points */}
        {points.map((pt, idx) => {
          const cx = PAD + pt.x * INNER;
          const cy = PAD + (1 - pt.y) * INNER;
          const isSelected = selectedIdx === idx;
          return (
            <circle
              key={`${idx}-${pt.x}`}
              cx={cx}
              cy={cy}
              r={isSelected ? 5.5 : 4.5}
              fill={isSelected ? "#52a4ff" : "#1c1c20"}
              stroke={CHANNEL_META[channel].stroke}
              strokeWidth={2}
              onContextMenu={(ev) => {
                ev.preventDefault();
                removePointAt(idx);
              }}
            />
          );
        })}
      </svg>

      <div style={{ fontSize: 11, color: "var(--text-muted)", display: "flex", justifyContent: "space-between" }}>
        <span>Clic: añadir · Clic der./Supr: quitar</span>
        <span className="tabular">
          {selectedIdx !== null && points[selectedIdx]
            ? `In ${Math.round(points[selectedIdx].x * 255)} → Out ${Math.round(points[selectedIdx].y * 255)}`
            : `v${curves.interpolator_version}`}
        </span>
      </div>
    </div>
  );
};
