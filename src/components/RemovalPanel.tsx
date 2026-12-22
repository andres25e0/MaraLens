import React from "react";
import {
  Brush,
  Check,
  Eraser,
  Eye,
  EyeOff,
  Maximize2,
  Minimize2,
  MousePointerClick,
  RefreshCw,
  RotateCcw,
  Undo2,
  WandSparkles,
  X,
} from "lucide-react";
import type { AiEngineStatus, RemovalLayer } from "../types/maralens";
import type { RemovalController, RemovalTool } from "../utils/useRemoval";
import { DevelopSlider } from "./DevelopSlider";

const TOOLS: { id: RemovalTool; label: string; icon: React.ReactNode; hint: string }[] = [
  {
    id: "object",
    label: "Objeto",
    icon: <MousePointerClick size={13} />,
    hint: "Haz clic sobre lo que quieras quitar, o enciérralo en un recuadro. Otro clic lo quita de la selección.",
  },
  {
    id: "brush",
    label: "Pincel",
    icon: <Brush size={13} />,
    hint: "Pinta tú mismo la zona. Úsalo también para incluir la sombra o el reflejo del objeto.",
  },
  {
    id: "eraser",
    label: "Borrador",
    icon: <Eraser size={13} />,
    hint: "Pasa por encima de lo que se haya seleccionado de más.",
  },
];

interface RemovalPanelProps {
  removal: RemovalController;
  layers: RemovalLayer[];
  aiStatus: AiEngineStatus | null;
  disabled: boolean;
}

export const RemovalPanel: React.FC<RemovalPanelProps> = React.memo(
  ({ removal, layers, aiStatus, disabled }) => {
    const { tool, selection, objects, selectedIds, searching, selecting, removing } = removal;
    const idle = !disabled && !removing;
    const current = TOOLS.find((t) => t.id === tool)!;

    return (
      <div style={{ display: "flex", flexDirection: "column" }}>
        <div className="ml-section">
          <div className="ml-section-body">
            <div className="ml-removal-title">
              <span>Eliminar objetos</span>
              <span
                className={`ml-removal-badge ${aiStatus?.has_inpaint ? "ready" : ""}`}
                title="La inteligencia artificial funciona en tu equipo, sin internet"
              >
                {aiStatus?.has_inpaint ? "IA 100 % local" : "Modo básico"}
              </span>
            </div>

            <div className="ml-removal-tools" role="radiogroup" aria-label="Forma de seleccionar">
              {TOOLS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="radio"
                  aria-checked={tool === t.id}
                  className={`ml-btn ml-btn-sm ${tool === t.id ? "ml-btn-active" : ""}`}
                  disabled={!idle}
                  onClick={() => removal.setTool(t.id)}
                >
                  {t.icon}
                  {t.label}
                </button>
              ))}
            </div>
            <div className="ml-removal-hint">{current.hint}</div>

            {tool !== "object" && (
              <DevelopSlider
                id="removal_brush"
                label="Tamaño del pincel"
                value={removal.brushRadius * 1000}
                defaultValue={20}
                min={3}
                max={120}
                step={1}
                disabled={!idle}
                onPreviewChange={(v) => removal.setBrushRadius(v / 1000)}
                onCommitChange={(v) => removal.setBrushRadius(v / 1000)}
              />
            )}

            <label className="ml-removal-option" title="Marca también la sombra que el objeto deja en el suelo">
              <input
                type="checkbox"
                checked={removal.includeShadow}
                disabled={!idle}
                onChange={(e) => removal.setIncludeShadow(e.target.checked)}
              />
              Incluir la sombra del objeto
            </label>

            <div className="ml-removal-adjust">
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                disabled={!idle || !selection}
                onClick={() => removal.resize(4)}
                title="Ampliar el borde de la selección"
              >
                <Maximize2 size={12} />
                Ampliar
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                disabled={!idle || !selection}
                onClick={() => removal.resize(-4)}
                title="Reducir el borde de la selección"
              >
                <Minimize2 size={12} />
                Reducir
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                disabled={!idle || !removal.canUndoStep}
                onClick={() => removal.undoStep()}
                title="Deshacer el último cambio de la selección (Ctrl+Z)"
                aria-label="Deshacer el último cambio de la selección"
              >
                <Undo2 size={12} />
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                disabled={!idle || !selection}
                onClick={removal.clear}
                title="Quitar toda la selección (Esc)"
                aria-label="Quitar toda la selección"
              >
                <X size={12} />
              </button>
            </div>

            <button
              type="button"
              className="ml-btn ml-btn-primary ml-removal-go"
              disabled={!idle || !selection || selecting}
              onClick={() => void removal.remove()}
              title="Eliminar lo seleccionado (Intro)"
            >
              <WandSparkles size={14} />
              {removing ? "Eliminando…" : selecting ? "Seleccionando…" : "Eliminar lo seleccionado"}
            </button>
            {aiStatus !== null && !aiStatus.has_inpaint && (
              <div className="ml-alert ml-alert-warn" role="note">
                Falta el modelo de IA «lama_inpaint.onnx»: se usará un relleno sencillo. Reinstala MaraLens para recuperarlo.
              </div>
            )}
          </div>
        </div>

        <div className="ml-section">
          <div className="ml-section-body" style={{ gap: 5 }}>
            <div className="ml-removal-title">
              <span>Detectados en la foto</span>
              <button
                type="button"
                className="ml-btn ml-btn-sm ml-btn-ghost"
                disabled={!idle || searching}
                onClick={() => void removal.search()}
                title="Volver a buscar objetos"
              >
                <RefreshCw size={11} />
                Buscar
              </button>
            </div>
            {searching && objects.length === 0 ? (
              <div className="ml-removal-hint" role="status">
                Buscando personas y objetos… Mientras tanto ya puedes hacer clic en la foto o pintar.
              </div>
            ) : objects.length === 0 ? (
              <div className="ml-removal-hint">
                {removal.searched
                  ? "No hay más objetos reconocibles. Haz clic en cualquier punto de la foto o usa el pincel."
                  : "Abre una fotografía para buscar objetos."}
              </div>
            ) : (
              <div className="ml-removal-list">
                {objects.map((o) => {
                  const on = selectedIds.has(o.id);
                  return (
                    <button
                      key={o.id}
                      type="button"
                      role="checkbox"
                      aria-checked={on}
                      className={`ml-removal-item ${on ? "on" : ""}`}
                      disabled={!idle}
                      onClick={() => removal.toggleObject(o)}
                      onMouseEnter={() => removal.setHoveredId(o.id)}
                      onMouseLeave={() => removal.setHoveredId(null)}
                    >
                      <span className="ml-removal-check">{on && <Check size={11} />}</span>
                      <span className="ml-removal-name">{o.label}</span>
                      <span className="tabular ml-removal-size">
                        {o.coverage_pct < 1 ? "<1" : o.coverage_pct.toFixed(0)} %
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {layers.length > 0 && (
          <div className="ml-section">
            <div className="ml-section-body" style={{ gap: 5 }}>
              <div className="ml-removal-title">
                <span>Eliminados</span>
                <span className="tabular">{layers.length}</span>
              </div>
              <div className="ml-removal-list">
                {layers.map((l) => (
                  <div key={l.id} className={`ml-removal-item ${l.enabled ? "" : "off"}`}>
                    <button
                      type="button"
                      className="ml-icon-btn"
                      disabled={!idle}
                      onClick={() => removal.toggleLayer(l)}
                      aria-pressed={!l.enabled}
                      title={l.enabled ? "Volver a mostrarlo un momento" : "Eliminarlo otra vez"}
                      aria-label={`${l.enabled ? "Mostrar" : "Eliminar"} ${l.name}`}
                    >
                      {l.enabled ? <EyeOff size={13} /> : <Eye size={13} />}
                    </button>
                    <span className="ml-removal-name">{l.name}</span>
                    <button
                      type="button"
                      className="ml-icon-btn"
                      disabled={!idle}
                      onClick={() => removal.restoreLayer(l)}
                      title="Restaurar: devuelve el objeto a la foto"
                      aria-label={`Restaurar ${l.name}`}
                    >
                      <RotateCcw size={13} />
                    </button>
                  </div>
                ))}
              </div>
              <div className="ml-removal-hint">
                Tu foto original no se toca: puedes recuperar cualquier objeto cuando quieras.
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }
);
RemovalPanel.displayName = "RemovalPanel";
