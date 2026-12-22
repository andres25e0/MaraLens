import React from "react";
import {
  Aperture,
  CheckCircle2,
  Columns2,
  Download,
  FolderPlus,
  Grid2x2,
  Loader2,
  Pause,
  Play,
  Settings,
  SlidersHorizontal,
  AlertTriangle,
} from "lucide-react";
import type { ActiveModule, SaveState, ThumbnailQueueStatus } from "../types/maralens";

interface TopBarProps {
  activeModule: ActiveModule;
  onSelectModule: (m: ActiveModule) => void;
  onOpenImport: (trigger: HTMLElement | null) => void;
  onOpenExport: (trigger: HTMLElement | null) => void;
  onOpenPreferences: (trigger: HTMLElement | null) => void;
  beforeAfterMode: "off" | "hold" | "split";
  onToggleBeforeAfter: () => void;
  saveState: SaveState;
  hasActivePhoto: boolean;
  selectedCount: number;
  thumbQueue: ThumbnailQueueStatus;
  onCancelThumbQueue: () => void;
  onResumeThumbQueue: () => void;
}

export const TopBar: React.FC<TopBarProps> = React.memo(({
  activeModule,
  onSelectModule,
  onOpenImport,
  onOpenExport,
  onOpenPreferences,
  beforeAfterMode,
  onToggleBeforeAfter,
  saveState,
  hasActivePhoto,
  selectedCount,
  thumbQueue,
  onCancelThumbQueue,
  onResumeThumbQueue,
}) => {
  return (
    <header className="ml-topbar" role="banner">
      {/* Left: Brand + Import + Thumbnail Queue Status (RF04) */}
      <div className="ml-topbar-group">
        <div className="ml-brand">
          <div className="ml-brand-mark" aria-hidden="true">
            <Aperture size={15} />
          </div>
          <span className="ml-brand-name">MaraLens</span>
        </div>

        <button
          type="button"
          className="ml-btn ml-btn-primary"
          onClick={(e) => onOpenImport(e.currentTarget)}
          title="Importar fotografías o carpetas (Ctrl+I)"
        >
          <FolderPlus size={14} />
          Importar
        </button>

        {(thumbQueue.running || thumbQueue.pending > 0) && (
          <div className="ml-pill tabular" aria-live="polite">
            {thumbQueue.running ? (
              <>
                <Loader2 size={12} className="spin" />
                <span>
                  Miniaturas {thumbQueue.completed}/{thumbQueue.total}
                </span>
                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  style={{ height: 18, padding: "0 4px" }}
                  onClick={onCancelThumbQueue}
                  title="Cancelar generación de miniaturas (RF04)"
                >
                  <Pause size={11} />
                  Cancelar
                </button>
              </>
            ) : (
              <>
                <span>{thumbQueue.pending} miniaturas pendientes</span>
                <button
                  type="button"
                  className="ml-btn ml-btn-sm ml-btn-ghost"
                  style={{ height: 18, padding: "0 4px", color: "var(--accent)" }}
                  onClick={onResumeThumbQueue}
                  title="Retomar generación de miniaturas pendientes (RF04)"
                >
                  <Play size={11} />
                  Retomar
                </button>
              </>
            )}
          </div>
        )}
      </div>

      {/* Center: Lightroom Classic Module Switcher (Figure 2: Biblioteca / Revelar) */}
      <nav className="ml-module-tabs" aria-label="Módulos del editor">
        <button
          type="button"
          className={`ml-module-tab ${activeModule === "library" ? "active" : ""}`}
          aria-current={activeModule === "library" ? "page" : undefined}
          onClick={() => onSelectModule("library")}
        >
          <Grid2x2 size={14} />
          Biblioteca
        </button>
        <button
          type="button"
          className={`ml-module-tab ${activeModule === "develop" ? "active" : ""}`}
          aria-current={activeModule === "develop" ? "page" : undefined}
          onClick={() => onSelectModule("develop")}
        >
          <SlidersHorizontal size={14} />
          Revelar
        </button>
      </nav>

      {/* Right: Before/After, Export, Save Status, Preferences */}
      <div className="ml-topbar-group">
        <button
          type="button"
          className={`ml-btn ${beforeAfterMode !== "off" ? "ml-btn-active" : ""}`}
          onClick={onToggleBeforeAfter}
          disabled={!hasActivePhoto}
          aria-pressed={beforeAfterMode !== "off"}
          title="Comparar antes y después (mantener tecla \ para vista temporal sin historial)"
        >
          <Columns2 size={14} />
          Antes y después
        </button>

        <button
          type="button"
          className="ml-btn"
          onClick={(e) => onOpenExport(e.currentTarget)}
          disabled={selectedCount === 0 && !hasActivePhoto}
          title="Exportar copias con protección de originales (Ctrl+E)"
        >
          <Download size={14} />
          Exportar{selectedCount > 1 ? ` (${selectedCount})` : ""}
        </button>

        {/* RF31: Explicit auto-save status indicator */}
        <div
          className={`ml-pill ${
            saveState === "saved"
              ? "ml-pill-ok"
              : saveState === "saving"
                ? "ml-pill-warn"
                : "ml-pill-err"
          }`}
          role="status"
          aria-live="polite"
        >
          {saveState === "saved" && <CheckCircle2 size={12} />}
          {saveState === "saving" && <Loader2 size={12} className="spin" />}
          {saveState === "error" && <AlertTriangle size={12} />}
          <span>
            {saveState === "saved"
              ? "Guardado"
              : saveState === "saving"
                ? "Guardando…"
                : "Error al guardar"}
          </span>
        </div>

        <button
          type="button"
          className="ml-icon-btn"
          onClick={(e) => onOpenPreferences(e.currentTarget)}
          aria-label="Preferencias, caché y diagnóstico local"
          title="Preferencias, caché, aceleración y diagnóstico local"
        >
          <Settings size={16} />
        </button>
      </div>
    </header>
  );
});
