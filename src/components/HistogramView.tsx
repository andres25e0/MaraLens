import React, { useEffect, useRef } from "react";
import type { HistogramData } from "../types/maralens";

interface HistogramViewProps {
  histogram: HistogramData | null;
  showClippingOverlay: boolean;
  onToggleClippingOverlay: () => void;
}

export const HistogramView: React.FC<HistogramViewProps> = React.memo(({
  histogram,
  showClippingOverlay,
  onToggleClippingOverlay,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle Lightroom tone zone dividers (Blacks | Shadows | Exposure | Highlights | Whites)
    ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const gx = Math.round((w * i) / 5) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }

    if (!histogram || histogram.total_pixels === 0) return;

    // Exclude extreme 0 and 255 spikes from scale normalization so midtone distribution stays legible
    let maxVal = 1;
    for (let i = 2; i < 254; i++) {
      maxVal = Math.max(
        maxVal,
        histogram.red[i] || 0,
        histogram.green[i] || 0,
        histogram.blue[i] || 0
      );
    }
    if (maxVal <= 1) {
      for (let i = 0; i < 256; i++) {
        maxVal = Math.max(
          maxVal,
          histogram.red[i] || 0,
          histogram.green[i] || 0,
          histogram.blue[i] || 0
        );
      }
    }

    const drawChannel = (bins: number[], fill: string, stroke: string) => {
      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let i = 0; i < 256; i++) {
        const x = (i / 255) * w;
        const norm = Math.min(1, (bins[i] || 0) / maxVal);
        const y = h - norm * (h - 6);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(w, h);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    };

    ctx.globalCompositeOperation = "lighter";
    drawChannel(histogram.red, "rgba(235, 72, 72, 0.35)", "rgba(255, 110, 110, 0.75)");
    drawChannel(histogram.green, "rgba(68, 204, 112, 0.35)", "rgba(110, 232, 148, 0.75)");
    drawChannel(histogram.blue, "rgba(68, 138, 255, 0.38)", "rgba(116, 174, 255, 0.8)");
    ctx.globalCompositeOperation = "source-over";
  }, [histogram]);

  const hasShadowClip = (histogram?.shadow_clipped_pixels ?? 0) > 0;
  const hasHighlightClip = (histogram?.highlight_clipped_pixels ?? 0) > 0;

  return (
    <div className="ml-histogram-box" aria-label="Histograma RGB de 256 intervalos">
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          marginBottom: 4,
        }}
      >
        <button
          type="button"
          className={`ml-btn ml-btn-sm ${showClippingOverlay ? "ml-btn-active" : "ml-btn-ghost"}`}
          onClick={onToggleClippingOverlay}
          aria-pressed={showClippingOverlay}
          title="Mostrar u ocultar aviso de recorte en sombras (tecla J)"
          style={{
            padding: "0 6px",
            height: 20,
            color: hasShadowClip ? "#7ab8ff" : "var(--text-muted)",
          }}
        >
          ▲ {hasShadowClip ? "Sombras" : "0"}
        </button>

        <span
          className="tabular"
          style={{ fontSize: 10, color: "var(--text-muted)" }}
          title="Indica si el histograma mide la vista reducida o la resolución completa (RF19)"
        >
          {histogram
            ? histogram.is_reduced_view
              ? `Vista reducida · ${histogram.total_pixels.toLocaleString("es-MX")} px`
              : `100 % · ${histogram.total_pixels.toLocaleString("es-MX")} px`
            : "Sin señal"}
        </span>

        <button
          type="button"
          className={`ml-btn ml-btn-sm ${showClippingOverlay ? "ml-btn-active" : "ml-btn-ghost"}`}
          onClick={onToggleClippingOverlay}
          aria-pressed={showClippingOverlay}
          title="Mostrar u ocultar aviso de recorte en altas luces (tecla J)"
          style={{
            padding: "0 6px",
            height: 20,
            color: hasHighlightClip ? "#ff7a7a" : "var(--text-muted)",
          }}
        >
          {hasHighlightClip ? "Luces" : "255"} ▲
        </button>
      </div>

      <canvas
        ref={canvasRef}
        width={272}
        height={96}
        style={{ width: "100%", height: 96, display: "block", borderRadius: 2 }}
      />
    </div>
  );
});
