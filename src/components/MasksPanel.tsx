import React from "react";
import {
  Circle,
  Cloud,
  Contrast,
  Crosshair,
  Eraser,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Layers,
  Paintbrush,
  Plus,
  RefreshCw,
  RotateCcw,
  ScanFace,
  Sparkles,
  SquareSplitVertical,
  Trash2,
  UserRound,
} from "lucide-react";
import {
  createDefaultMaskAdjustments,
  type AiEngineStatus,
  type DetectedLayer,
  type MaskAdjustments,
  type MaskLayer,
} from "../types/maralens";
import { DevelopSlider } from "./DevelopSlider";

export interface BrushToolConfig {
  active: boolean;
  erase: boolean;
  radius: number; // 0.01..0.25 normalized
  feather: number; // 0..1
  opacity: number; // 0.1..1
}

interface MasksPanelProps {
  masks: MaskLayer[];
  activeMaskId: string | null;
  showOverlay: boolean;
  detecting: boolean;
  detectingStatus: string | null;
  detectedLayers: DetectedLayer[];
  aiStatus: AiEngineStatus | null;
  objectPickActive: boolean;
  brushConfig: BrushToolConfig;
  disabled: boolean;
  onSelectMask: (id: string | null) => void;
  onToggleOverlay: () => void;
  onDetectAllLayers: () => void;
  onAddDetectedLayer: (layer: DetectedLayer) => void;
  onAddAllDetectedLayers: () => void;
  onCreateAutoPerson: () => void;
  onCreateAutoSubject: () => void;
  onCreateAutoSky: () => void;
  onToggleObjectPick: () => void;
  onCreateRadial: () => void;
  onCreateLinear: () => void;
  onCreateBrush: () => void;
  onCreateLuminance: () => void;
  onUpdateMasksPreview: (next: MaskLayer[]) => void;
  onCommitMasks: (next: MaskLayer[], label: string) => void;
  onRedetectMask: (mask: MaskLayer, sensitivity: number, feather: number) => void;
  onChangeBrushConfig: (cfg: BrushToolConfig) => void;
}

export const MasksPanel: React.FC<MasksPanelProps> = React.memo(({
  masks,
  activeMaskId,
  showOverlay,
  detecting,
  detectingStatus,
  detectedLayers,
  aiStatus,
  objectPickActive,
  brushConfig,
  disabled,
  onSelectMask,
  onToggleOverlay,
  onDetectAllLayers,
  onAddDetectedLayer,
  onAddAllDetectedLayers,
  onCreateAutoPerson,
  onCreateAutoSubject,
  onCreateAutoSky,
  onToggleObjectPick,
  onCreateRadial,
  onCreateLinear,
  onCreateBrush,
  onCreateLuminance,
  onUpdateMasksPreview,
  onCommitMasks,
  onRedetectMask,
  onChangeBrushConfig,
}) => {
  const activeMask = masks.find((m) => m.id === activeMaskId) ?? null;

  const patchMask = (
    id: string,
    updater: (m: MaskLayer) => MaskLayer,
    commit: boolean,
    label: string
  ) => {
    const next = masks.map((m) => (m.id === id ? updater(m) : m));
    onUpdateMasksPreview(next);
    if (commit) onCommitMasks(next, label);
  };

  const patchAdj = (
    field: keyof MaskAdjustments,
    val: number,
    commit: boolean,
    label: string
  ) => {
    if (!activeMask) return;
    patchMask(
      activeMask.id,
      (m) => ({
        ...m,
        adjustments: { ...m.adjustments, [field]: val },
      }),
      commit,
      label
    );
  };

  const handleDeleteMask = (id: string) => {
    const idx = masks.findIndex((m) => m.id === id);
    const next = masks.filter((m) => m.id !== id);
    if (id === activeMaskId) onSelectMask(next[Math.min(idx, next.length - 1)]?.id ?? null);
    onCommitMasks(next, "Eliminar máscara");
  };

  const isAutoMask =
    activeMask &&
    (activeMask.kind.type === "auto_person" ||
      activeMask.kind.type === "auto_subject" ||
      activeMask.kind.type === "auto_sky" ||
      activeMask.kind.type === "auto_object" ||
      activeMask.kind.type === "auto_layer");

  const supportsBrush =
    activeMask && (activeMask.kind.type === "brush" || isAutoMask);

  const strokeCount = !activeMask
    ? 0
    : activeMask.kind.type === "brush"
      ? activeMask.kind.strokes.length
      : "refine_strokes" in activeMask.kind
        ? activeMask.kind.refine_strokes.length
        : 0;

  const undoLastStroke = (m: MaskLayer): MaskLayer => {
    if (m.kind.type === "brush") {
      return { ...m, kind: { ...m.kind, strokes: m.kind.strokes.slice(0, -1) } };
    }
    if ("refine_strokes" in m.kind) {
      return { ...m, kind: { ...m.kind, refine_strokes: m.kind.refine_strokes.slice(0, -1) } };
    }
    return m;
  };

  /** Moving one end of the range past the other pushes it along, so min never exceeds max. */
  const withLuma = (m: MaskLayer, end: "min" | "max", v: number): MaskLayer => {
    if (m.kind.type !== "luminance_range") return m;
    const { min_luma, max_luma } = m.kind;
    return {
      ...m,
      kind:
        end === "min"
          ? { ...m.kind, min_luma: v, max_luma: Math.max(v, max_luma) }
          : { ...m.kind, min_luma: Math.min(v, min_luma), max_luma: v },
    };
  };

  return (
    <div style={{ display: "flex", flexDirection: "column" }}>
      {/* Create Mask Toolbar (Lightroom Classic + Local Multi-Model AI Studio!) */}
      <div className="ml-section">
        <div className="ml-section-body" style={{ gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase" }}>
              Detección IA Local
            </span>
            <span
              style={{
                fontSize: 10,
                padding: "1px 6px",
                borderRadius: 99,
                background: aiStatus?.models_ready ? "rgba(60, 196, 108, 0.16)" : "rgba(255,255,255,0.06)",
                color: aiStatus?.models_ready ? "#6ee7a0" : "var(--text-muted)",
                border: `1px solid ${aiStatus?.models_ready ? "rgba(60, 196, 108, 0.35)" : "var(--border-subtle)"}`,
              }}
              title={aiStatus?.execution_provider ?? "Motor IA local offline"}
            >
              {aiStatus?.models_ready ? "ONNX IA 100% Local" : "CV Local"}
            </span>
          </div>

          {/* Flagship Multi-Layer Discovery (DETR-Panoptic + MobileSAM + MODNet!) */}
          <button
            type="button"
            className="ml-btn ml-btn-primary"
            disabled={disabled || detecting}
            onClick={onDetectAllLayers}
            title="Analiza la foto completa con redes neuronales locales (DETR-Panoptic + MobileSAM + MODNet) para detectar personas individuales, cielo, objetos y fondo"
          >
            <Sparkles size={13} />
            {detecting && detectingStatus ? detectingStatus : "Detectar todas las capas (IA)"}
          </button>

          {/* Discovered AI Layers Selector */}
          {detectedLayers.length > 0 && (
            <div
              style={{
                background: "rgba(255,255,255,0.03)",
                border: "1px solid var(--border-strong)",
                borderRadius: 6,
                padding: 8,
                display: "flex",
                flexDirection: "column",
                gap: 5,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                <span style={{ fontSize: 10, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase" }}>
                  <Layers size={10} style={{ marginRight: 4, verticalAlign: "-1px" }} />
                  Capas detectadas ({detectedLayers.length})
                </span>
                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  style={{ height: 20, fontSize: 10 }}
                  onClick={onAddAllDetectedLayers}
                >
                  + Añadir todas
                </button>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 170, overflowY: "auto" }}>
                {detectedLayers.map((layer) => (
                  <div
                    key={layer.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 6,
                      padding: "4px 6px",
                      borderRadius: 4,
                      background: "rgba(20,20,24,0.65)",
                      border: "1px solid var(--border-subtle)",
                    }}
                  >
                    <div style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>
                      <span
                        style={{
                          fontSize: 11.5,
                          fontWeight: 500,
                          color: "var(--text-primary)",
                          whiteSpace: "nowrap",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                        }}
                      >
                        {layer.category === "person" ? "👤 " : layer.category === "sky" ? "☁️ " : layer.category === "background" ? "🏞️ " : "🎯 "}
                        {layer.label}
                      </span>
                      <span className="tabular" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                        {Math.round(layer.confidence * 100)}% conf. · {layer.coverage_pct.toFixed(0)}% área
                      </span>
                    </div>
                    <button
                      type="button"
                      className="ml-btn ml-btn-sm"
                      style={{ height: 22, padding: "0 8px", flexShrink: 0 }}
                      onClick={() => onAddDetectedLayer(layer)}
                    >
                      <Plus size={11} />
                      Máscara
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Direct 1-click AI Person / Subject / Sky */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5 }}>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled || detecting}
              onClick={onCreateAutoPerson}
              title="Detecta personas con precisión de cabello (DETR + MobileSAM + MODNet)"
            >
              <UserRound size={12} />
              Persona
            </button>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled || detecting}
              onClick={onCreateAutoSubject}
              title="Aísla automáticamente el sujeto principal"
            >
              <ScanFace size={12} />
              Sujeto
            </button>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled || detecting}
              onClick={onCreateAutoSky}
              title="Detecta y enmascara automáticamente el cielo"
            >
              <Cloud size={12} />
              Cielo
            </button>
          </div>

          <button
            type="button"
            className={`ml-btn ${objectPickActive ? "ml-btn-active" : ""}`}
            disabled={disabled || detecting}
            onClick={onToggleObjectPick}
            title="Segment Anything (MobileSAM) local: haz clic o arrastra un recuadro sobre cualquier persona u objeto"
          >
            <Crosshair size={13} />
            {objectPickActive
              ? "Clic o recuadro sobre cualquier objeto…"
              : "Seleccionar objeto IA (clic / recuadro)"}
          </button>

          {/* Parametric Lightroom masks */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled}
              onClick={onCreateRadial}
            >
              <Circle size={12} />
              Degradado radial
            </button>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled}
              onClick={onCreateLinear}
            >
              <SquareSplitVertical size={12} />
              Degradado lineal
            </button>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled}
              onClick={onCreateBrush}
            >
              <Paintbrush size={12} />
              Pincel libre
            </button>
            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled}
              onClick={onCreateLuminance}
            >
              <Contrast size={12} />
              Rango luminancia
            </button>
          </div>

          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              fontSize: 12,
              color: "var(--text-secondary)",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={showOverlay}
              onChange={onToggleOverlay}
            />
            Mostrar superposición roja de máscara (O)
          </label>
        </div>
      </div>

      {/* Active Mask List */}
      <div className="ml-section">
        <div className="ml-section-body" style={{ gap: 4 }}>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              fontSize: 11,
              fontWeight: 600,
              color: "var(--text-secondary)",
              textTransform: "uppercase",
            }}
          >
            <span>Capas de máscara</span>
            <span className="tabular">{masks.length}</span>
          </div>

          {masks.length === 0 ? (
            <div style={{ fontSize: 11, color: "var(--text-muted)", padding: "4px 0" }}>
              Crea una máscara automática (Sujeto, Cielo, Objeto) o manual (Radial, Lineal, Pincel) para ajustar zonas específicas sin alterar el resto de la foto.
            </div>
          ) : (
            masks.map((m) => {
              const isSel = m.id === activeMaskId;
              return (
                <div
                  key={m.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 4,
                    padding: "4px 6px",
                    borderRadius: 4,
                    background: isSel ? "rgba(82, 164, 255, 0.18)" : "var(--bg-header)",
                    border: `1px solid ${isSel ? "var(--accent)" : "var(--border-subtle)"}`,
                  }}
                >
                  <button
                    type="button"
                    className="ml-icon-btn"
                    style={{ width: 22, height: 22 }}
                    onClick={() =>
                      patchMask(
                        m.id,
                        (x) => ({ ...x, enabled: !x.enabled }),
                        true,
                        m.enabled ? `Ocultar ${m.name}` : `Mostrar ${m.name}`
                      )
                    }
                    title={m.enabled ? "Desactivar máscara" : "Activar máscara"}
                  >
                    {m.enabled ? <Eye size={12} /> : <EyeOff size={12} />}
                  </button>

                  <button
                    type="button"
                    style={{
                      flex: 1,
                      background: "transparent",
                      border: "none",
                      textAlign: "left",
                      cursor: "pointer",
                      color: m.enabled ? "var(--text-primary)" : "var(--text-muted)",
                      fontSize: 12,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                    onClick={() => onSelectMask(m.id)}
                  >
                    {m.name}
                    {m.inverted ? " (Inv.)" : ""}
                  </button>

                  <button
                    type="button"
                    className={`ml-icon-btn ${m.inverted ? "active" : ""}`}
                    style={{ width: 22, height: 22 }}
                    onClick={() =>
                      patchMask(
                        m.id,
                        (x) => ({ ...x, inverted: !x.inverted }),
                        true,
                        `Invertir ${m.name}`
                      )
                    }
                    title="Invertir máscara (editar el fondo en lugar del sujeto)"
                  >
                    <FlipHorizontal2 size={12} />
                  </button>

                  <button
                    type="button"
                    className="ml-icon-btn"
                    style={{ width: 22, height: 22 }}
                    onClick={() => handleDeleteMask(m.id)}
                    title="Eliminar máscara"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Selected Mask Geometry / Brush / Refinement Controls */}
      {activeMask && (
        <>
          <div className="ml-section">
            <div className="ml-section-body" style={{ gap: 8 }}>
              <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase" }}>
                Propiedades: {activeMask.name}
              </div>

              <DevelopSlider
                disabled={disabled}
                id="sl-mask-opacity"
                label="Cantidad / Opacidad"
                value={Math.round(activeMask.opacity * 100)}
                defaultValue={100}
                min={0}
                max={100}
                step={1}
                unit="%"
                onPreviewChange={(v) =>
                  patchMask(activeMask.id, (m) => ({ ...m, opacity: v / 100 }), false, "")
                }
                onCommitChange={(v) =>
                  patchMask(
                    activeMask.id,
                    (m) => ({ ...m, opacity: v / 100 }),
                    true,
                    `Opacidad máscara ${v}%`
                  )
                }
              />

              {activeMask.kind.type === "radial" && (
                <>
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-rad-feather"
                    label="Desvanecer borde"
                    value={activeMask.kind.feather}
                    defaultValue={50}
                    min={0}
                    max={100}
                    step={1}
                    onPreviewChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) =>
                          m.kind.type === "radial"
                            ? { ...m, kind: { ...m.kind, feather: v } }
                            : m,
                        false,
                        ""
                      )
                    }
                    onCommitChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) =>
                          m.kind.type === "radial"
                            ? { ...m, kind: { ...m.kind, feather: v } }
                            : m,
                        true,
                        `Desvanecer radial ${v}`
                      )
                    }
                  />
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-rad-rot"
                    label="Ángulo"
                    value={activeMask.kind.rotation_deg}
                    min={-180}
                    max={180}
                    step={1}
                    unit="°"
                    onPreviewChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) =>
                          m.kind.type === "radial"
                            ? { ...m, kind: { ...m.kind, rotation_deg: v } }
                            : m,
                        false,
                        ""
                      )
                    }
                    onCommitChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) =>
                          m.kind.type === "radial"
                            ? { ...m, kind: { ...m.kind, rotation_deg: v } }
                            : m,
                        true,
                        `Ángulo radial ${v}°`
                      )
                    }
                  />
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    Arrastra el punto central o los manejadores en la foto para mover y redimensionar la elipse.
                  </div>
                </>
              )}

              {activeMask.kind.type === "linear" && (
                <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  Arrastra los puntos de inicio y fin sobre la fotografía para orientar el degradado lineal.
                </div>
              )}

              {activeMask.kind.type === "luminance_range" && (
                <>
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-lum-min"
                    label="Luminancia mínima"
                    value={Math.round(activeMask.kind.min_luma * 100)}
                    defaultValue={50}
                    min={0}
                    max={100}
                    step={1}
                    unit="%"
                    onPreviewChange={(v) =>
                      patchMask(activeMask.id, (m) => withLuma(m, "min", v / 100), false, "")
                    }
                    onCommitChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) => withLuma(m, "min", v / 100),
                        true,
                        `Rango luminancia mín ${v}%`
                      )
                    }
                  />
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-lum-max"
                    label="Luminancia máxima"
                    value={Math.round(activeMask.kind.max_luma * 100)}
                    defaultValue={100}
                    min={0}
                    max={100}
                    step={1}
                    unit="%"
                    onPreviewChange={(v) =>
                      patchMask(activeMask.id, (m) => withLuma(m, "max", v / 100), false, "")
                    }
                    onCommitChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) => withLuma(m, "max", v / 100),
                        true,
                        `Rango luminancia máx ${v}%`
                      )
                    }
                  />
                </>
              )}

              {(activeMask.kind.type === "auto_person" ||
                activeMask.kind.type === "auto_subject" ||
                activeMask.kind.type === "auto_sky" ||
                activeMask.kind.type === "auto_object") && (
                <>
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-auto-sens"
                    label="Sensibilidad detección"
                    value={activeMask.kind.sensitivity}
                    defaultValue={52}
                    min={0}
                    max={100}
                    step={1}
                    onPreviewChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) =>
                          m.kind.type === "auto_person" ||
                          m.kind.type === "auto_subject" ||
                          m.kind.type === "auto_sky" ||
                          m.kind.type === "auto_object"
                            ? { ...m, kind: { ...m.kind, sensitivity: v } }
                            : m,
                        false,
                        ""
                      )
                    }
                    onCommitChange={(v) => {
                      if (
                        activeMask.kind.type === "auto_person" ||
                        activeMask.kind.type === "auto_subject" ||
                        activeMask.kind.type === "auto_sky" ||
                        activeMask.kind.type === "auto_object"
                      ) {
                        onRedetectMask(activeMask, v, activeMask.kind.feather);
                      }
                    }}
                  />
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-auto-feather"
                    label="Suavizado de bordes"
                    value={activeMask.kind.feather}
                    defaultValue={22}
                    min={0}
                    max={100}
                    step={1}
                    onPreviewChange={(v) =>
                      patchMask(
                        activeMask.id,
                        (m) =>
                          m.kind.type === "auto_person" ||
                          m.kind.type === "auto_subject" ||
                          m.kind.type === "auto_sky" ||
                          m.kind.type === "auto_object"
                            ? { ...m, kind: { ...m.kind, feather: v } }
                            : m,
                        false,
                        ""
                      )
                    }
                    onCommitChange={(v) => {
                      if (
                        activeMask.kind.type === "auto_person" ||
                        activeMask.kind.type === "auto_subject" ||
                        activeMask.kind.type === "auto_sky" ||
                        activeMask.kind.type === "auto_object"
                      ) {
                        onRedetectMask(activeMask, activeMask.kind.sensitivity, v);
                      }
                    }}
                  />
                  <button
                    type="button"
                    className="ml-btn ml-btn-sm"
                    disabled={detecting}
                    onClick={() => {
                      if (
                        activeMask.kind.type === "auto_person" ||
                        activeMask.kind.type === "auto_subject" ||
                        activeMask.kind.type === "auto_sky" ||
                        activeMask.kind.type === "auto_object"
                      ) {
                        onRedetectMask(
                          activeMask,
                          activeMask.kind.sensitivity,
                          activeMask.kind.feather
                        );
                      }
                    }}
                  >
                    <RefreshCw size={12} />
                    Recalcular detección IA
                  </button>
                </>
              )}

              {/* Brush / Manual Refinement Brush controls (F02: manual corrections on auto masks!) */}
              {supportsBrush && (
                <div
                  style={{
                    padding: 8,
                    borderRadius: 4,
                    background: "var(--bg-header)",
                    border: "1px solid var(--border-subtle)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                  }}
                >
                  <div style={{ display: "flex", gap: 4 }}>
                    <button
                      type="button"
                      className={`ml-btn ml-btn-sm ${
                        brushConfig.active && !brushConfig.erase ? "ml-btn-active" : ""
                      }`}
                      style={{ flex: 1 }}
                      onClick={() =>
                        onChangeBrushConfig({
                          ...brushConfig,
                          active: !(brushConfig.active && !brushConfig.erase),
                          erase: false,
                        })
                      }
                    >
                      <Paintbrush size={11} />
                      Añadir pincel
                    </button>
                    <button
                      type="button"
                      className={`ml-btn ml-btn-sm ${
                        brushConfig.active && brushConfig.erase ? "ml-btn-active" : ""
                      }`}
                      style={{ flex: 1 }}
                      onClick={() =>
                        onChangeBrushConfig({
                          ...brushConfig,
                          active: !(brushConfig.active && brushConfig.erase),
                          erase: true,
                        })
                      }
                    >
                      <Eraser size={11} />
                      Restar / Borrar
                    </button>
                  </div>

                  <DevelopSlider
                    disabled={disabled}
                    id="sl-brush-size"
                    label="Tamaño pincel"
                    value={Math.round(brushConfig.radius * 100)}
                    defaultValue={6}
                    min={1}
                    max={25}
                    step={1}
                    unit="%"
                    onPreviewChange={(v) =>
                      onChangeBrushConfig({ ...brushConfig, radius: v / 100 })
                    }
                    onCommitChange={(v) =>
                      onChangeBrushConfig({ ...brushConfig, radius: v / 100 })
                    }
                  />
                  <DevelopSlider
                    disabled={disabled}
                    id="sl-brush-feather"
                    label="Suavidad pincel"
                    value={Math.round(brushConfig.feather * 100)}
                    defaultValue={55}
                    min={0}
                    max={100}
                    step={1}
                    unit="%"
                    onPreviewChange={(v) =>
                      onChangeBrushConfig({ ...brushConfig, feather: v / 100 })
                    }
                    onCommitChange={(v) =>
                      onChangeBrushConfig({ ...brushConfig, feather: v / 100 })
                    }
                  />
                  <button
                    type="button"
                    className="ml-btn ml-btn-sm ml-btn-ghost"
                    disabled={disabled || strokeCount === 0}
                    onClick={() =>
                      patchMask(activeMask.id, undoLastStroke, true, "Deshacer trazo de pincel")
                    }
                  >
                    <RotateCcw size={11} />
                    Deshacer último trazo
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Local Adjustments for Selected Mask */}
          <div className="ml-section">
            <div className="ml-section-body" style={{ gap: 7 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase" }}>
                  Ajustes locales de la máscara
                </span>
                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  onClick={() =>
                    patchMask(
                      activeMask.id,
                      (m) => ({ ...m, adjustments: createDefaultMaskAdjustments() }),
                      true,
                      `Restablecer ajustes de ${activeMask.name}`
                    )
                  }
                >
                  Restablecer
                </button>
              </div>

              <DevelopSlider
                disabled={disabled}
                id="sl-m-exp"
                label="Exposición"
                value={activeMask.adjustments.exposure}
                min={-4}
                max={4}
                step={0.1}
                decimals={1}
                unit="EV"
                onPreviewChange={(v) => patchAdj("exposure", v, false, "")}
                onCommitChange={(v) => patchAdj("exposure", v, true, `Máscara: Exposición ${v.toFixed(1)} EV`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-con"
                label="Contraste"
                value={activeMask.adjustments.contrast}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("contrast", v, false, "")}
                onCommitChange={(v) => patchAdj("contrast", v, true, `Máscara: Contraste ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-hi"
                label="Luces"
                value={activeMask.adjustments.highlights}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("highlights", v, false, "")}
                onCommitChange={(v) => patchAdj("highlights", v, true, `Máscara: Luces ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-sh"
                label="Sombras"
                value={activeMask.adjustments.shadows}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("shadows", v, false, "")}
                onCommitChange={(v) => patchAdj("shadows", v, true, `Máscara: Sombras ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-wh"
                label="Blancos"
                value={activeMask.adjustments.whites}
                min={-100}
                max={100}
                step={1}
                trackVariant="white"
                onPreviewChange={(v) => patchAdj("whites", v, false, "")}
                onCommitChange={(v) => patchAdj("whites", v, true, `Máscara: Blancos ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-bl"
                label="Negros"
                value={activeMask.adjustments.blacks}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("blacks", v, false, "")}
                onCommitChange={(v) => patchAdj("blacks", v, true, `Máscara: Negros ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-temp"
                label="Temperatura"
                value={activeMask.adjustments.temperature}
                min={-100}
                max={100}
                step={1}
                trackVariant="temp"
                onPreviewChange={(v) => patchAdj("temperature", v, false, "")}
                onCommitChange={(v) => patchAdj("temperature", v, true, `Máscara: Temperatura ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-tint"
                label="Matiz"
                value={activeMask.adjustments.tint}
                min={-100}
                max={100}
                step={1}
                trackVariant="tint"
                onPreviewChange={(v) => patchAdj("tint", v, false, "")}
                onCommitChange={(v) => patchAdj("tint", v, true, `Máscara: Matiz ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-sat"
                label="Saturación"
                value={activeMask.adjustments.saturation}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("saturation", v, false, "")}
                onCommitChange={(v) => patchAdj("saturation", v, true, `Máscara: Saturación ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-vib"
                label="Intensidad"
                value={activeMask.adjustments.vibrance}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("vibrance", v, false, "")}
                onCommitChange={(v) => patchAdj("vibrance", v, true, `Máscara: Intensidad ${v}`)}
              />
              <DevelopSlider
                disabled={disabled}
                id="sl-m-clar"
                label="Claridad"
                value={activeMask.adjustments.clarity}
                min={-100}
                max={100}
                step={1}
                onPreviewChange={(v) => patchAdj("clarity", v, false, "")}
                onCommitChange={(v) => patchAdj("clarity", v, true, `Máscara: Claridad ${v}`)}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
});
