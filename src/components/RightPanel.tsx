import React, { useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Crop,
  Eraser,
  Layers,
  Pipette,
  RotateCcw,
  RotateCw,
  Search,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import {
  createDefaultCalibration,
  createDefaultColorGrading,
  createDefaultHsl,
  createDefaultRecipe,
  type AiEngineStatus,
  type CalibrationSettings,
  type CameraColorProfile,
  type ColorGradingWheel,
  type CropAspectMode,
  type DetectedLayer,
  type DevelopToolTab,
  type HistogramData,
  type HslMixerSettings,
  type MaskLayer,
  type PhotoRecord,
  type Recipe,
} from "../types/maralens";
import {
  ASPECT_LABELS,
  CAMERA_ARCHETYPE_LABELS,
  CAMERA_PROFILE_GROUPS,
  CAMERA_PROFILE_LABELS,
  COLOR_SPACE_LABELS,
  targetAspectRatio,
} from "../utils/format";
import { orientedPhotoDims, rotateGeometry90 } from "../utils/geometry";
import { DevelopSlider } from "./DevelopSlider";
import { HistogramView } from "./HistogramView";
import type { RemovalController } from "../utils/useRemoval";
import { RemovalPanel } from "./RemovalPanel";
import { MasksPanel, type BrushToolConfig } from "./MasksPanel";
import { ToneCurveEditor } from "./ToneCurveEditor";

const SwapIcon: React.FC = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M7 16V4m0 0L3 8m4-4l4 4M17 8v12m0 0l4-4m-4 4l-4-4" />
  </svg>
);

const HSL_CHANNELS: Array<{
  key: keyof HslMixerSettings;
  label: string;
  color: string;
  track: "red" | "orange" | "yellow" | "green" | "aqua" | "blue" | "purple" | "magenta";
}> = [
  { key: "red", label: "Rojo", color: "#e84848", track: "red" },
  { key: "orange", label: "Naranja", color: "#eb8c34", track: "orange" },
  { key: "yellow", label: "Amarillo", color: "#e3cc32", track: "yellow" },
  { key: "green", label: "Verde", color: "#3cc46c", track: "green" },
  { key: "aqua", label: "Aguamarina", color: "#36c2c9", track: "aqua" },
  { key: "blue", label: "Azul", color: "#4488f5", track: "blue" },
  { key: "purple", label: "Púrpura", color: "#9b5ef2", track: "purple" },
  { key: "magenta", label: "Magenta", color: "#e04fb5", track: "magenta" },
];

interface RightPanelProps {
  activePhoto: PhotoRecord | null;
  recipe: Recipe;
  histogram: HistogramData | null;
  activeToolTab: DevelopToolTab;
  onSelectToolTab: (tab: DevelopToolTab) => void;
  showClippingOverlay: boolean;
  onToggleClippingOverlay: () => void;
  eyedropperActive: boolean;
  onToggleEyedropper: () => void;
  cropModeActive: boolean;
  onToggleCropMode: () => void;
  onInspect100: () => void;
  onAutoTone: () => void;
  onPreviewRecipe: (next: Recipe) => void;
  onCommitRecipe: (next: Recipe, label: string) => void;

  // Masking props
  activeMaskId: string | null;
  showMaskOverlay: boolean;
  detectingMask: boolean;
  detectingStatus: string | null;
  detectedLayers: DetectedLayer[];
  aiStatus: AiEngineStatus | null;
  objectPickActive: boolean;
  brushConfig: BrushToolConfig;
  onSelectMask: (id: string | null) => void;
  onToggleMaskOverlay: () => void;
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
  onRedetectMask: (mask: MaskLayer, sensitivity: number, feather: number) => void;
  onChangeBrushConfig: (cfg: BrushToolConfig) => void;

  removal: RemovalController;
}

export const RightPanel: React.FC<RightPanelProps> = React.memo(({
  activePhoto,
  recipe,
  histogram,
  activeToolTab,
  onSelectToolTab,
  showClippingOverlay,
  onToggleClippingOverlay,
  eyedropperActive,
  onToggleEyedropper,
  cropModeActive,
  onToggleCropMode,
  onInspect100,
  onAutoTone,
  onPreviewRecipe,
  onCommitRecipe,
  activeMaskId,
  showMaskOverlay,
  detectingMask,
  detectingStatus,
  detectedLayers,
  aiStatus,
  objectPickActive,
  brushConfig,
  onSelectMask,
  onToggleMaskOverlay,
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
  onRedetectMask,
  onChangeBrushConfig,
  removal,
}) => {
  const [openSec, setOpenSec] = useState({
    light: true,
    wb: true,
    presence: false,
    color: true,
    calibration: true,
    hsl: false,
    grading: false,
    curves: false,
    detail: false,
  });

  const [hslTab, setHslTab] = useState<"hue" | "saturation" | "luminance">("saturation");
  const [gradingTab, setGradingTab] = useState<"shadows" | "midtones" | "highlights">("midtones");

  const disabled = !activePhoto || activePhoto.is_missing;
  const toggle = (k: keyof typeof openSec) =>
    setOpenSec((s) => ({ ...s, [k]: !s[k] }));

  const patchLight = (
    field: keyof Recipe["light"],
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = { ...recipe, light: { ...recipe.light, [field]: val } };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchWb = (
    field: "temperature" | "tint",
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = {
      ...recipe,
      white_balance: {
        ...recipe.white_balance,
        mode: activePhoto?.is_raw ? "custom" : "relative",
        [field]: val,
      },
    };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchPresence = (
    field: keyof Recipe["presence"],
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = { ...recipe, presence: { ...recipe.presence, [field]: val } };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchColor = (
    field: keyof Recipe["color"],
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = { ...recipe, color: { ...recipe.color, [field]: val } };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchCalibration = (
    field: keyof CalibrationSettings,
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = {
      ...recipe,
      calibration: { ...recipe.calibration, [field]: val },
    };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchHsl = (
    ch: keyof HslMixerSettings,
    prop: "hue" | "saturation" | "luminance",
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = {
      ...recipe,
      hsl: {
        ...recipe.hsl,
        [ch]: { ...recipe.hsl[ch], [prop]: val },
      },
    };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchWheel = (
    zone: "shadows" | "midtones" | "highlights",
    patch: Partial<ColorGradingWheel>,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = {
      ...recipe,
      color_grading: {
        ...recipe.color_grading,
        [zone]: { ...recipe.color_grading[zone], ...patch },
      },
    };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const patchDetail = (
    field: keyof Recipe["detail"],
    val: number,
    commit: boolean,
    label: string
  ) => {
    const next: Recipe = { ...recipe, detail: { ...recipe.detail, [field]: val } };
    onPreviewRecipe(next);
    if (commit) onCommitRecipe(next, label);
  };

  const applyAspectRatio = (mode: CropAspectMode, portrait: boolean) => {
    if (!activePhoto) return;
    const isSwapped = recipe.geometry.rotate_90_steps % 2 === 1;
    const [photoW, photoH] = orientedPhotoDims(activePhoto);
    const effW = isSwapped ? photoH : photoW;
    const effH = isSwapped ? photoW : photoH;
    const target = targetAspectRatio(mode, portrait, effW, effH);

    let nx = recipe.geometry.crop.x;
    let ny = recipe.geometry.crop.y;
    let nw = recipe.geometry.crop.w;
    let nh = recipe.geometry.crop.h;

    if (target !== null && effW > 0 && effH > 0) {
      const imgRatio = effW / effH;
      if (target >= imgRatio) {
        nw = 1.0;
        nh = imgRatio / target;
      } else {
        nh = 1.0;
        nw = target / imgRatio;
      }
      nx = (1 - nw) / 2;
      ny = (1 - nh) / 2;
    }

    const next: Recipe = {
      ...recipe,
      geometry: {
        ...recipe.geometry,
        crop: {
          x: Number(nx.toFixed(6)),
          y: Number(ny.toFixed(6)),
          w: Number(nw.toFixed(6)),
          h: Number(nh.toFixed(6)),
          aspect_mode: mode,
          aspect_portrait: portrait,
        },
      },
    };
    onPreviewRecipe(next);
    onCommitRecipe(next, `Proporción de recorte ${ASPECT_LABELS[mode]}`);
  };

  const rotateBy = (delta: number) => {
    const next: Recipe = { ...recipe, geometry: rotateGeometry90(recipe.geometry, delta) };
    onPreviewRecipe(next);
    onCommitRecipe(next, delta > 0 ? "Girar 90° horario" : "Girar 90° antihorario");
  };

  const resetGeometryOnly = () => {
    const next: Recipe = {
      ...recipe,
      geometry: {
        rotate_90_steps: 0,
        straighten_deg: 0,
        crop: {
          x: 0,
          y: 0,
          w: 1,
          h: 1,
          aspect_mode: "original",
          aspect_portrait: false,
        },
      },
    };
    onPreviewRecipe(next);
    onCommitRecipe(next, "Restablecer geometría");
  };

  const rawKelvinDisplay = activePhoto?.is_raw
    ? Math.round(5500 * Math.pow(2, recipe.white_balance.temperature / 140))
    : null;

  const activeWheel = recipe.color_grading[gradingTab];

  return (
    <aside className="ml-right-panel" aria-label="Panel derecho: Histograma, Revelado y Máscaras">
      {/* Histograma RGB (RF19) */}
      <div style={{ padding: "8px 10px", borderBottom: "1px solid var(--border-subtle)" }}>
        <HistogramView
          histogram={histogram}
          showClippingOverlay={showClippingOverlay}
          onToggleClippingOverlay={onToggleClippingOverlay}
        />

        {activePhoto?.assumed_srgb_warning && (
          <div
            style={{
              marginTop: 6,
              fontSize: 11,
              color: "#f8ca82",
              background: "rgba(240, 173, 78, 0.12)",
              border: "1px solid rgba(240, 173, 78, 0.35)",
              borderRadius: 3,
              padding: "3px 6px",
            }}
            role="note"
          >
            Sin perfil ICC incrustado: asumiendo sRGB (RF14).
          </div>
        )}
      </div>

      {/* Lightroom Classic Tool Strip: Edición | Máscaras | Borrar | Recorte */}
      <div className="ml-dev-toolstrip" role="tablist" aria-label="Herramientas de revelado">
        <button
          type="button"
          role="tab"
          aria-selected={activeToolTab === "edit"}
          className={`ml-dev-toolbtn ${activeToolTab === "edit" ? "active" : ""}`}
          onClick={() => onSelectToolTab("edit")}
        >
          <SlidersHorizontal size={13} />
          Edición
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeToolTab === "masks"}
          className={`ml-dev-toolbtn ${activeToolTab === "masks" ? "active" : ""}`}
          onClick={() => onSelectToolTab("masks")}
          title="Máscaras locales y detección automática de objetos/sujeto (M)"
        >
          <Layers size={13} />
          Máscaras{recipe.masks.length > 0 ? ` (${recipe.masks.length})` : ""}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeToolTab === "remove"}
          className={`ml-dev-toolbtn ${activeToolTab === "remove" ? "active" : ""}`}
          onClick={() => onSelectToolTab("remove")}
          title="Eliminar objetos y personas con IA local (B)"
        >
          <Eraser size={13} />
          Borrar
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeToolTab === "crop"}
          className={`ml-dev-toolbtn ${activeToolTab === "crop" ? "active" : ""}`}
          onClick={() => onSelectToolTab("crop")}
          title="Recorte, rotación y enderezado (R)"
        >
          <Crop size={13} />
          Recorte
        </button>
      </div>

      {/* TAB 2: MASKS STUDIO */}
      {activeToolTab === "masks" && (
        <MasksPanel
          masks={recipe.masks}
          activeMaskId={activeMaskId}
          showOverlay={showMaskOverlay}
          detecting={detectingMask}
          detectingStatus={detectingStatus}
          detectedLayers={detectedLayers}
          aiStatus={aiStatus}
          objectPickActive={objectPickActive}
          brushConfig={brushConfig}
          disabled={disabled}
          onSelectMask={onSelectMask}
          onToggleOverlay={onToggleMaskOverlay}
          onDetectAllLayers={onDetectAllLayers}
          onAddDetectedLayer={onAddDetectedLayer}
          onAddAllDetectedLayers={onAddAllDetectedLayers}
          onCreateAutoPerson={onCreateAutoPerson}
          onCreateAutoSubject={onCreateAutoSubject}
          onCreateAutoSky={onCreateAutoSky}
          onToggleObjectPick={onToggleObjectPick}
          onCreateRadial={onCreateRadial}
          onCreateLinear={onCreateLinear}
          onCreateBrush={onCreateBrush}
          onCreateLuminance={onCreateLuminance}
          onUpdateMasksPreview={(m) => onPreviewRecipe({ ...recipe, masks: m })}
          onCommitMasks={(m, lbl) => onCommitRecipe({ ...recipe, masks: m }, lbl)}
          onRedetectMask={onRedetectMask}
          onChangeBrushConfig={onChangeBrushConfig}
        />
      )}

      {activeToolTab === "remove" && (
        <RemovalPanel
          removal={removal}
          layers={recipe.removals}
          aiStatus={aiStatus}
          disabled={disabled}
        />
      )}

      {/* TAB 3: CROP & GEOMETRY */}
      {activeToolTab === "crop" && (
        <div className="ml-section">
          <div className="ml-section-body" style={{ gap: 10 }}>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className={`ml-btn ml-btn-sm ${cropModeActive ? "ml-btn-active" : ""}`}
                style={{ flex: 1 }}
                disabled={disabled}
                aria-pressed={cropModeActive}
                onClick={onToggleCropMode}
              >
                <Crop size={12} />
                {cropModeActive ? "Ocultar marco" : "Mostrar marco"}
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                disabled={disabled}
                onClick={() =>
                  applyAspectRatio(
                    recipe.geometry.crop.aspect_mode,
                    !recipe.geometry.crop.aspect_portrait
                  )
                }
                title="Cambiar orientación horizontal/vertical del recorte (RF25)"
              >
                <SwapIcon />
                Orientación
              </button>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
              {(["free", "original", "ratio1x1", "ratio4x3", "ratio16x9"] as CropAspectMode[]).map(
                (m) => (
                  <button
                    key={m}
                    type="button"
                    className={`ml-btn ml-btn-sm ${
                      recipe.geometry.crop.aspect_mode === m ? "ml-btn-active" : ""
                    }`}
                    disabled={disabled}
                    onClick={() => applyAspectRatio(m, recipe.geometry.crop.aspect_portrait)}
                  >
                    {ASPECT_LABELS[m]}
                  </button>
                )
              )}
            </div>

            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                style={{ flex: 1 }}
                disabled={disabled}
                onClick={() => rotateBy(-1)}
              >
                <RotateCcw size={12} />
                -90°
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                style={{ flex: 1 }}
                disabled={disabled}
                onClick={() => rotateBy(1)}
              >
                <RotateCw size={12} />
                +90°
              </button>
            </div>

            <DevelopSlider
              id="sl-straighten"
              label="Enderezar"
              value={recipe.geometry.straighten_deg}
              min={-45}
              max={45}
              step={0.5}
              decimals={1}
              unit="°"
              disabled={disabled}
              onPreviewChange={(v) =>
                onPreviewRecipe({
                  ...recipe,
                  geometry: { ...recipe.geometry, straighten_deg: v },
                })
              }
              onCommitChange={(v) =>
                onCommitRecipe(
                  { ...recipe, geometry: { ...recipe.geometry, straighten_deg: v } },
                  `Enderezar ${v.toFixed(1)}°`
                )
              }
            />

            <button
              type="button"
              className="ml-btn ml-btn-sm"
              disabled={disabled}
              onClick={resetGeometryOnly}
              title="Restablece solo recorte, rotación y enderezado manteniendo color y luz (RF28)"
            >
              <RotateCcw size={12} />
              Restablecer geometría (sin alterar color)
            </button>
          </div>
        </div>
      )}

      {/* TAB 1: FULL DEVELOP & COLOR CONTROLS */}
      {activeToolTab === "edit" && (
        <>
          {/* 0. PERFIL DE CÁMARA Y ESCALA DE COLOR (Canon / Sony / Apple / Nikon / Fuji / Android) */}
          <section className="ml-section">
            <div className="ml-section-body" style={{ padding: "8px 10px", gap: 6 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", textTransform: "uppercase" }}>
                  Perfil de cámara
                </span>
                {activePhoto && (
                  <span
                    style={{
                      fontSize: 10,
                      padding: "1px 6px",
                      borderRadius: 99,
                      background:
                        activePhoto.detected_color_space && activePhoto.detected_color_space !== "srgb"
                          ? "rgba(74, 144, 226, 0.18)"
                          : "rgba(255,255,255,0.06)",
                      color:
                        activePhoto.detected_color_space && activePhoto.detected_color_space !== "srgb"
                          ? "#8fc4ff"
                          : "var(--text-muted)",
                      border: "1px solid var(--border-subtle)",
                    }}
                    title={activePhoto.icc_profile_name ?? "Escala de color detectada"}
                  >
                    {COLOR_SPACE_LABELS[activePhoto.detected_color_space ?? "srgb"]}
                  </span>
                )}
              </div>

              <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
                <select
                  aria-label="Perfil de color de cámara o teléfono"
                  className="ml-select"
                  style={{ flex: 1, minWidth: 0, fontSize: 11.5, height: 26 }}
                  disabled={disabled}
                  value={recipe.camera_profile ?? "neutral"}
                  onChange={(e) => {
                    const nextProfile = e.target.value as CameraColorProfile;
                    const next: Recipe = { ...recipe, camera_profile: nextProfile };
                    onPreviewRecipe(next);
                    onCommitRecipe(
                      next,
                      `Perfil: ${CAMERA_PROFILE_LABELS[nextProfile] ?? nextProfile}`
                    );
                  }}
                >
                  {CAMERA_PROFILE_GROUPS.map((grp) => (
                    <optgroup key={grp.group} label={grp.group}>
                      {grp.options.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
                <button
                  type="button"
                  className={`ml-btn ml-btn-sm ${recipe.camera_profile === "auto" ? "ml-btn-active" : ""}`}
                  style={{ height: 26, padding: "0 8px", fontSize: 10.5 }}
                  disabled={disabled}
                  onClick={() => {
                    const target: CameraColorProfile =
                      recipe.camera_profile === "auto" ? "neutral" : "auto";
                    const next: Recipe = { ...recipe, camera_profile: target };
                    onPreviewRecipe(next);
                    onCommitRecipe(
                      next,
                      target === "auto"
                        ? "Perfil automático de cámara"
                        : "Perfil neutro lineal"
                    );
                  }}
                  title="Aplica automáticamente el arquetipo detectado (Apple, Canon, Sony, Nikon, Fujifilm o Android)"
                >
                  Auto
                </button>
              </div>

              {activePhoto && (activePhoto.camera_model || (activePhoto.camera_archetype && activePhoto.camera_archetype !== "generic")) && (
                <div style={{ fontSize: 10.5, color: "var(--text-muted)", display: "flex", justifyContent: "space-between", gap: 6 }}>
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {activePhoto.camera_model ?? CAMERA_ARCHETYPE_LABELS[activePhoto.camera_archetype ?? "generic"]}
                  </span>
                  {activePhoto.icc_profile_name && (
                    <span style={{ flexShrink: 0, opacity: 0.85 }}>
                      {activePhoto.icc_profile_name.length > 26
                        ? `${activePhoto.icc_profile_name.slice(0, 25)}…`
                        : activePhoto.icc_profile_name}
                    </span>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* 1. LUZ + 1-Click AUTO */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("light")}
              aria-expanded={openSec.light}
            >
              <span className="ml-section-header-left">
                {openSec.light ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Luz
              </span>
              <span
                role="button"
                tabIndex={0}
                className="ml-btn ml-btn-sm"
                style={{ height: 20, padding: "0 7px", fontSize: 10 }}
                onClick={(e) => {
                  e.stopPropagation();
                  if (!disabled) onAutoTone();
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    e.stopPropagation();
                    if (!disabled) onAutoTone();
                  }
                }}
                title="Equilibrio automático de luz en 1 clic"
              >
                <Sparkles size={10} color="var(--accent)" />
                Auto
              </span>
            </button>

            {openSec.light && (
              <div className="ml-section-body">
                <DevelopSlider
                  id="sl-exposure"
                  label="Exposición"
                  value={recipe.light.exposure}
                  min={-5}
                  max={5}
                  step={0.1}
                  decimals={1}
                  unit="EV"
                  disabled={disabled}
                  onPreviewChange={(v) => patchLight("exposure", v, false, "")}
                  onCommitChange={(v) =>
                    patchLight("exposure", v, true, `Exposición ${v >= 0 ? "+" : ""}${v.toFixed(1)} EV`)
                  }
                />
                <DevelopSlider
                  id="sl-contrast"
                  label="Contraste"
                  value={recipe.light.contrast}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchLight("contrast", v, false, "")}
                  onCommitChange={(v) => patchLight("contrast", v, true, `Contraste ${v}`)}
                />
                <DevelopSlider
                  id="sl-highlights"
                  label="Luces"
                  value={recipe.light.highlights}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchLight("highlights", v, false, "")}
                  onCommitChange={(v) => patchLight("highlights", v, true, `Luces ${v}`)}
                />
                <DevelopSlider
                  id="sl-shadows"
                  label="Sombras"
                  value={recipe.light.shadows}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchLight("shadows", v, false, "")}
                  onCommitChange={(v) => patchLight("shadows", v, true, `Sombras ${v}`)}
                />
                <DevelopSlider
                  id="sl-whites"
                  label="Blancos"
                  value={recipe.light.whites}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="white"
                  disabled={disabled}
                  onPreviewChange={(v) => patchLight("whites", v, false, "")}
                  onCommitChange={(v) => patchLight("whites", v, true, `Blancos ${v}`)}
                />
                <DevelopSlider
                  id="sl-blacks"
                  label="Negros"
                  value={recipe.light.blacks}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchLight("blacks", v, false, "")}
                  onCommitChange={(v) => patchLight("blacks", v, true, `Negros ${v}`)}
                />
              </div>
            )}
          </section>

          {/* 2. BALANCE DE BLANCOS */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("wb")}
              aria-expanded={openSec.wb}
            >
              <span className="ml-section-header-left">
                {openSec.wb ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Balance de blancos
              </span>
              <span style={{ fontSize: 10, color: "var(--text-muted)" }}>
                {activePhoto?.is_raw ? `${rawKelvinDisplay} K` : "Relativo"}
              </span>
            </button>

            {openSec.wb && (
              <div className="ml-section-body">
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    className={`ml-btn ml-btn-sm ${eyedropperActive ? "ml-btn-active" : ""}`}
                    style={{ flex: 1 }}
                    disabled={disabled}
                    aria-pressed={eyedropperActive}
                    onClick={onToggleEyedropper}
                    title="Seleccionar un parche gris neutro en la imagen (tecla W)"
                  >
                    <Pipette size={12} />
                    Cuentagotas gris
                  </button>
                  <button
                    type="button"
                    className="ml-btn ml-btn-sm"
                    disabled={disabled}
                    onClick={() => {
                      const next: Recipe = {
                        ...recipe,
                        white_balance: {
                          mode: activePhoto?.is_raw ? "camera" : "relative",
                          temperature: 0,
                          tint: 0,
                        },
                      };
                      onPreviewRecipe(next);
                      onCommitRecipe(
                        next,
                        activePhoto?.is_raw ? "Balance de cámara" : "Balance original"
                      );
                    }}
                  >
                    {activePhoto?.is_raw ? "Cámara" : "Neutro"}
                  </button>
                </div>

                <DevelopSlider
                  id="sl-temp"
                  label={activePhoto?.is_raw ? "Temperatura (RAW)" : "Temperatura"}
                  value={recipe.white_balance.temperature}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="temp"
                  disabled={disabled}
                  onPreviewChange={(v) => patchWb("temperature", v, false, "")}
                  onCommitChange={(v) => patchWb("temperature", v, true, `Temperatura ${v}`)}
                />
                <DevelopSlider
                  id="sl-tint"
                  label="Matiz"
                  value={recipe.white_balance.tint}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="tint"
                  disabled={disabled}
                  onPreviewChange={(v) => patchWb("tint", v, false, "")}
                  onCommitChange={(v) => patchWb("tint", v, true, `Matiz ${v}`)}
                />
              </div>
            )}
          </section>

          {/* 3. COLOR (Intensidad y Saturación) */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("color")}
              aria-expanded={openSec.color}
            >
              <span className="ml-section-header-left">
                {openSec.color ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Color
              </span>
            </button>

            {openSec.color && (
              <div className="ml-section-body">
                <DevelopSlider
                  id="sl-vibrance"
                  label="Intensidad"
                  value={recipe.color.vibrance}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchColor("vibrance", v, false, "")}
                  onCommitChange={(v) => patchColor("vibrance", v, true, `Intensidad ${v}`)}
                />
                <DevelopSlider
                  id="sl-saturation"
                  label="Saturación"
                  value={recipe.color.saturation}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchColor("saturation", v, false, "")}
                  onCommitChange={(v) => patchColor("saturation", v, true, `Saturación ${v}`)}
                />
              </div>
            )}
          </section>

          {/* 4. ESCALA DE BLANCOS Y CANALES RGB / CALIBRACIÓN */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("calibration")}
              aria-expanded={openSec.calibration}
            >
              <span className="ml-section-header-left">
                {openSec.calibration ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Escala Blancos y RGB
              </span>
            </button>

            {openSec.calibration && (
              <div className="ml-section-body">
                <DevelopSlider
                  id="sl-cal-white"
                  label="Escala de blancos"
                  value={recipe.calibration.white_scale}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="white"
                  dotColor="#f0f0f5"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("white_scale", v, false, "")}
                  onCommitChange={(v) => patchCalibration("white_scale", v, true, `Escala blancos ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-rgain"
                  label="Escala Rojo (R)"
                  value={recipe.calibration.red_gain}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="red"
                  dotColor="#e84848"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("red_gain", v, false, "")}
                  onCommitChange={(v) => patchCalibration("red_gain", v, true, `Escala Rojo ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-ggain"
                  label="Escala Verde (G)"
                  value={recipe.calibration.green_gain}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="green"
                  dotColor="#3cc46c"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("green_gain", v, false, "")}
                  onCommitChange={(v) => patchCalibration("green_gain", v, true, `Escala Verde ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-bgain"
                  label="Escala Azul (B)"
                  value={recipe.calibration.blue_gain}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="blue"
                  dotColor="#4488f5"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("blue_gain", v, false, "")}
                  onCommitChange={(v) => patchCalibration("blue_gain", v, true, `Escala Azul ${v}`)}
                />

                <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 6, marginTop: 2, fontSize: 11, color: "var(--text-muted)" }}>
                  Calibración de primarios (Lightroom)
                </div>

                <DevelopSlider
                  id="sl-cal-shtint"
                  label="Matiz en sombras"
                  value={recipe.calibration.shadows_tint}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="tint"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("shadows_tint", v, false, "")}
                  onCommitChange={(v) => patchCalibration("shadows_tint", v, true, `Matiz sombras ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-rhue"
                  label="Primario Rojo · Tono"
                  value={recipe.calibration.red_hue}
                  min={-100}
                  max={100}
                  step={1}
                  dotColor="#e84848"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("red_hue", v, false, "")}
                  onCommitChange={(v) => patchCalibration("red_hue", v, true, `Primario Rojo Tono ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-rsat"
                  label="Primario Rojo · Sat."
                  value={recipe.calibration.red_saturation}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="red"
                  dotColor="#e84848"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("red_saturation", v, false, "")}
                  onCommitChange={(v) => patchCalibration("red_saturation", v, true, `Primario Rojo Sat ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-ghue"
                  label="Primario Verde · Tono"
                  value={recipe.calibration.green_hue}
                  min={-100}
                  max={100}
                  step={1}
                  dotColor="#3cc46c"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("green_hue", v, false, "")}
                  onCommitChange={(v) => patchCalibration("green_hue", v, true, `Primario Verde Tono ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-gsat"
                  label="Primario Verde · Sat."
                  value={recipe.calibration.green_saturation}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="green"
                  dotColor="#3cc46c"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("green_saturation", v, false, "")}
                  onCommitChange={(v) => patchCalibration("green_saturation", v, true, `Primario Verde Sat ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-bhue"
                  label="Primario Azul · Tono"
                  value={recipe.calibration.blue_hue}
                  min={-100}
                  max={100}
                  step={1}
                  dotColor="#4488f5"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("blue_hue", v, false, "")}
                  onCommitChange={(v) => patchCalibration("blue_hue", v, true, `Primario Azul Tono ${v}`)}
                />
                <DevelopSlider
                  id="sl-cal-bsat"
                  label="Primario Azul · Sat."
                  value={recipe.calibration.blue_saturation}
                  min={-100}
                  max={100}
                  step={1}
                  trackVariant="blue"
                  dotColor="#4488f5"
                  disabled={disabled}
                  onPreviewChange={(v) => patchCalibration("blue_saturation", v, false, "")}
                  onCommitChange={(v) => patchCalibration("blue_saturation", v, true, `Primario Azul Sat ${v}`)}
                />

                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  disabled={disabled}
                  onClick={() => {
                    const next = { ...recipe, calibration: createDefaultCalibration() };
                    onPreviewRecipe(next);
                    onCommitRecipe(next, "Restablecer Blancos y RGB");
                  }}
                >
                  <RotateCcw size={11} />
                  Restablecer escalas RGB
                </button>
              </div>
            )}
          </section>

          {/* 5. MEZCLADOR DE COLOR / HSL (8 rangos suaves) */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("hsl")}
              aria-expanded={openSec.hsl}
            >
              <span className="ml-section-header-left">
                {openSec.hsl ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Mezclador de color (HSL)
              </span>
            </button>

            {openSec.hsl && (
              <div className="ml-section-body">
                <div style={{ display: "flex", gap: 4 }}>
                  {(
                    [
                      ["hue", "Tono"],
                      ["saturation", "Saturación"],
                      ["luminance", "Luminancia"],
                    ] as const
                  ).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      className={`ml-btn ml-btn-sm ${hslTab === k ? "ml-btn-active" : "ml-btn-ghost"}`}
                      style={{ flex: 1 }}
                      onClick={() => setHslTab(k)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                {HSL_CHANNELS.map((ch) => (
                  <DevelopSlider
                    key={`${ch.key}-${hslTab}`}
                    id={`sl-hsl-${ch.key}-${hslTab}`}
                    label={ch.label}
                    value={recipe.hsl[ch.key][hslTab]}
                    min={-100}
                    max={100}
                    step={1}
                    dotColor={ch.color}
                    trackVariant={ch.track}
                    disabled={disabled}
                    onPreviewChange={(v) => patchHsl(ch.key, hslTab, v, false, "")}
                    onCommitChange={(v) =>
                      patchHsl(ch.key, hslTab, v, true, `HSL ${ch.label} ${hslTab} ${v}`)
                    }
                  />
                ))}

                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  disabled={disabled}
                  onClick={() => {
                    const next = { ...recipe, hsl: createDefaultHsl() };
                    onPreviewRecipe(next);
                    onCommitRecipe(next, "Restablecer mezclador HSL");
                  }}
                >
                  <RotateCcw size={11} />
                  Restablecer HSL
                </button>
              </div>
            )}
          </section>

          {/* 6. GRADACIÓN DE COLOR (Sombras / Medios tonos / Altas luces) */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("grading")}
              aria-expanded={openSec.grading}
            >
              <span className="ml-section-header-left">
                {openSec.grading ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Gradación de color
              </span>
            </button>

            {openSec.grading && (
              <div className="ml-section-body">
                <div style={{ display: "flex", gap: 4 }}>
                  {(
                    [
                      ["shadows", "Sombras"],
                      ["midtones", "Medios"],
                      ["highlights", "Luces"],
                    ] as const
                  ).map(([z, lbl]) => (
                    <button
                      key={z}
                      type="button"
                      className={`ml-btn ml-btn-sm ${gradingTab === z ? "ml-btn-active" : "ml-btn-ghost"}`}
                      style={{ flex: 1 }}
                      onClick={() => setGradingTab(z)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                {/* Color wheel swatch indicator */}
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <div
                    style={{
                      width: 24,
                      height: 24,
                      borderRadius: "50%",
                      border: "2px solid var(--border-strong)",
                      background: `hsl(${activeWheel.hue}, ${activeWheel.saturation}%, 52%)`,
                      flexShrink: 0,
                    }}
                  />
                  <span style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                    Tono {Math.round(activeWheel.hue)}° · Sat. {Math.round(activeWheel.saturation)}%
                  </span>
                </div>

                <DevelopSlider
                  id="sl-cg-hue"
                  label="Tono (rueda)"
                  value={activeWheel.hue}
                  min={0}
                  max={360}
                  step={1}
                  unit="°"
                  disabled={disabled}
                  onPreviewChange={(v) => patchWheel(gradingTab, { hue: v }, false, "")}
                  onCommitChange={(v) =>
                    patchWheel(gradingTab, { hue: v }, true, `Gradación ${gradingTab} tono ${v}°`)
                  }
                />
                <DevelopSlider
                  id="sl-cg-sat"
                  label="Saturación"
                  value={activeWheel.saturation}
                  min={0}
                  max={100}
                  step={1}
                  unit="%"
                  disabled={disabled}
                  onPreviewChange={(v) => patchWheel(gradingTab, { saturation: v }, false, "")}
                  onCommitChange={(v) =>
                    patchWheel(gradingTab, { saturation: v }, true, `Gradación ${gradingTab} sat ${v}%`)
                  }
                />
                <DevelopSlider
                  id="sl-cg-lum"
                  label="Luminancia"
                  value={activeWheel.luminance}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchWheel(gradingTab, { luminance: v }, false, "")}
                  onCommitChange={(v) =>
                    patchWheel(gradingTab, { luminance: v }, true, `Gradación ${gradingTab} lum ${v}`)
                  }
                />
                <DevelopSlider
                  id="sl-cg-bal"
                  label="Equilibrio"
                  value={recipe.color_grading.balance}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) =>
                    onPreviewRecipe({
                      ...recipe,
                      color_grading: { ...recipe.color_grading, balance: v },
                    })
                  }
                  onCommitChange={(v) =>
                    onCommitRecipe(
                      { ...recipe, color_grading: { ...recipe.color_grading, balance: v } },
                      `Gradación equilibrio ${v}`
                    )
                  }
                />

                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  disabled={disabled}
                  onClick={() => {
                    const next = { ...recipe, color_grading: createDefaultColorGrading() };
                    onPreviewRecipe(next);
                    onCommitRecipe(next, "Restablecer gradación de color");
                  }}
                >
                  <RotateCcw size={11} />
                  Restablecer gradación
                </button>
              </div>
            )}
          </section>

          {/* 7. PRESENCIA (Claridad & Borrar neblina) */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("presence")}
              aria-expanded={openSec.presence}
            >
              <span className="ml-section-header-left">
                {openSec.presence ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Presencia
              </span>
            </button>

            {openSec.presence && (
              <div className="ml-section-body">
                <DevelopSlider
                  id="sl-clarity"
                  label="Claridad"
                  value={recipe.presence.clarity}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchPresence("clarity", v, false, "")}
                  onCommitChange={(v) => patchPresence("clarity", v, true, `Claridad ${v}`)}
                />
                <DevelopSlider
                  id="sl-dehaze"
                  label="Borrar neblina"
                  value={recipe.presence.dehaze}
                  min={-100}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchPresence("dehaze", v, false, "")}
                  onCommitChange={(v) => patchPresence("dehaze", v, true, `Borrar neblina ${v}`)}
                />
              </div>
            )}
          </section>

          {/* 8. CURVA DE TONOS */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("curves")}
              aria-expanded={openSec.curves}
            >
              <span className="ml-section-header-left">
                {openSec.curves ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Curva de tonos (RGB)
              </span>
            </button>

            {openSec.curves && (
              <div className="ml-section-body">
                <ToneCurveEditor
                  curves={recipe.curves}
                  histogram={histogram}
                  disabled={disabled}
                  onPreviewCurves={(c) => onPreviewRecipe({ ...recipe, curves: c })}
                  onCommitCurves={(c, lbl) => onCommitRecipe({ ...recipe, curves: c }, lbl)}
                />
              </div>
            )}
          </section>

          {/* 9. DETALLE */}
          <section className="ml-section">
            <button
              type="button"
              className="ml-section-header"
              onClick={() => toggle("detail")}
              aria-expanded={openSec.detail}
            >
              <span className="ml-section-header-left">
                {openSec.detail ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Detalle
              </span>
            </button>

            {openSec.detail && (
              <div className="ml-section-body">
                <button
                  type="button"
                  className="ml-btn ml-btn-sm"
                  disabled={disabled}
                  onClick={onInspect100}
                >
                  <Search size={12} />
                  Evaluar al 100 % (píxel a píxel)
                </button>

                <DevelopSlider
                  id="sl-nr"
                  label="Reducción de ruido"
                  value={recipe.detail.noise_reduction}
                  min={0}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchDetail("noise_reduction", v, false, "")}
                  onCommitChange={(v) =>
                    patchDetail("noise_reduction", v, true, `Reducción de ruido ${v}`)
                  }
                />
                <DevelopSlider
                  id="sl-sharp"
                  label="Enfoque"
                  value={recipe.detail.sharpening}
                  min={0}
                  max={100}
                  step={1}
                  disabled={disabled}
                  onPreviewChange={(v) => patchDetail("sharpening", v, false, "")}
                  onCommitChange={(v) => patchDetail("sharpening", v, true, `Enfoque ${v}`)}
                />
                <DevelopSlider
                  id="sl-sharp-rad"
                  label="Radio de enfoque"
                  value={recipe.detail.sharpening_radius}
                  defaultValue={1.0}
                  min={0.5}
                  max={3.0}
                  step={0.1}
                  decimals={1}
                  unit="px"
                  disabled={disabled}
                  onPreviewChange={(v) => patchDetail("sharpening_radius", v, false, "")}
                  onCommitChange={(v) =>
                    patchDetail("sharpening_radius", v, true, `Radio de enfoque ${v.toFixed(1)} px`)
                  }
                />
              </div>
            )}
          </section>

          {/* Bottom Reset All Bar (Lightroom Classic style) */}
          <div style={{ padding: "10px 12px" }}>
            <button
              type="button"
              className="ml-btn"
              style={{ width: "100%" }}
              disabled={disabled}
              onClick={() => {
                const fresh = createDefaultRecipe(activePhoto?.is_raw ?? false);
                onPreviewRecipe(fresh);
                onCommitRecipe(fresh, "Restablecer todos los ajustes");
              }}
            >
              <RotateCcw size={13} />
              Restablecer todos los ajustes
            </button>
          </div>
        </>
      )}
    </aside>
  );
});
