import React, { useEffect, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Download,
  Folder,
  Heart,
  History,
  Link2Off,
  Plus,
  Redo2,
  RotateCcw,
  Sliders,
  Sparkles,
  Star,
  Trash2,
  Undo2,
  Upload,
} from "lucide-react";
import type {
  AdjustmentGroup,
  BatchApplyResult,
  FolderSummary,
  PhotoFilter,
  PhotoRecord,
  PresetRecord,
  RevisionSummary,
} from "../types/maralens";
import { useDeferred } from "../utils/hooks";

/** Text filter that queries the catalog when the user pauses, not on every keystroke. */
const FilterInput: React.FC<{
  type: "search" | "text";
  value: string;
  placeholder: string;
  label: string;
  style?: React.CSSProperties;
  onChange: (value: string) => void;
}> = ({ type, value, placeholder, label, style, onChange }) => {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  const { schedule, flush } = useDeferred(() => {
    if (text !== value) onChange(text);
  }, 250);
  return (
    <input
      type={type}
      className="ml-input"
      style={style}
      placeholder={placeholder}
      aria-label={label}
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        schedule();
      }}
      onBlur={flush}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === "Enter") flush();
      }}
    />
  );
};

interface LeftPanelProps {
  activePhoto: PhotoRecord | null;
  activeThumbUrl: string | null;
  zoomMode: "fit" | "100" | "custom";
  zoomPercent: number;
  onSetZoomFit: () => void;
  onSetZoom100: () => void;
  lastRenderInfo: { usedGpu: boolean; elapsedMs: number } | null;

  folders: FolderSummary[];
  totalPhotoCount: number;
  filteredCount: number;
  filter: PhotoFilter;
  onChangeFilter: (next: PhotoFilter) => void;

  presets: PresetRecord[];
  onCreatePreset: (name: string, groups: AdjustmentGroup[]) => void;
  onApplyPreset: (preset: PresetRecord) => void;
  onImportPreset: () => void;
  onExportPreset: (preset: PresetRecord) => void;
  onDeletePreset: (preset: PresetRecord) => void;

  history: RevisionSummary[];
  onUndo: () => void;
  onRedo: () => void;
  onSelectRevision: (revId: string) => void;

  lastBatchOp: BatchApplyResult | null;
  onRevertLastBatch: () => void;
}

export const LeftPanel: React.FC<LeftPanelProps> = React.memo(({
  activePhoto,
  activeThumbUrl,
  zoomMode,
  zoomPercent,
  onSetZoomFit,
  onSetZoom100,
  lastRenderInfo,
  folders,
  totalPhotoCount,
  filteredCount,
  filter,
  onChangeFilter,
  presets,
  onCreatePreset,
  onApplyPreset,
  onImportPreset,
  onExportPreset,
  onDeletePreset,
  history,
  onUndo,
  onRedo,
  onSelectRevision,
  lastBatchOp,
  onRevertLastBatch,
}) => {
  const [openSec, setOpenSec] = useState({
    navigator: true,
    folders: true,
    filters: true,
    presets: true,
    history: true,
  });

  const [showNewPreset, setShowNewPreset] = useState(false);
  const [presetName, setPresetName] = useState("");
  const [presetGroups, setPresetGroups] = useState<AdjustmentGroup[]>([
    "light",
    "white_balance",
    "color",
    "curves",
  ]);

  const toggle = (k: keyof typeof openSec) =>
    setOpenSec((s) => ({ ...s, [k]: !s[k] }));

  const togglePresetGroup = (g: AdjustmentGroup) => {
    setPresetGroups((prev) =>
      prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]
    );
  };

  const activeIdx = history.findIndex((r) => r.is_active);
  const canUndo = activeIdx > 0;
  const canRedo = activeIdx >= 0 && activeIdx < history.length - 1;

  return (
    <aside className="ml-left-panel" aria-label="Panel izquierdo: Biblioteca, Filtros, Ajustes e Historial">
      {/* 1. Navegador (Lightroom Classic top-left navigator) */}
      <section className="ml-section">
        <button
          type="button"
          className="ml-section-header"
          onClick={() => toggle("navigator")}
          aria-expanded={openSec.navigator}
        >
          <span className="ml-section-header-left">
            {openSec.navigator ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Navegador
          </span>
          <span className="tabular" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {zoomMode === "fit" ? "Ajustar" : `${Math.round(zoomPercent)}%`}
          </span>
        </button>

        {openSec.navigator && (
          <div className="ml-section-body" style={{ padding: "8px 10px" }}>
            <div
              style={{
                height: 112,
                background: "#121215",
                border: "1px solid var(--border-subtle)",
                borderRadius: 3,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                overflow: "hidden",
              }}
            >
              {activeThumbUrl ? (
                <img
                  src={activeThumbUrl}
                  alt={activePhoto?.file_name ?? "Vista previa"}
                  style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
                />
              ) : (
                <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  Sin fotografía activa
                </span>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  type="button"
                  className={`ml-btn ml-btn-sm ${zoomMode === "fit" ? "ml-btn-active" : ""}`}
                  onClick={onSetZoomFit}
                  disabled={!activePhoto}
                >
                  Ajustar
                </button>
                <button
                  type="button"
                  className={`ml-btn ml-btn-sm ${zoomMode === "100" ? "ml-btn-active" : ""}`}
                  onClick={onSetZoom100}
                  disabled={!activePhoto}
                >
                  100 %
                </button>
              </div>
              {lastRenderInfo && (
                <span className="tabular" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  {lastRenderInfo.usedGpu ? "GPU" : "CPU"} · {lastRenderInfo.elapsedMs.toFixed(0)} ms
                </span>
              )}
            </div>
          </div>
        )}
      </section>

      {/* 2. Carpetas (Figure 2: Sierra / 24) */}
      <section className="ml-section">
        <button
          type="button"
          className="ml-section-header"
          onClick={() => toggle("folders")}
          aria-expanded={openSec.folders}
        >
          <span className="ml-section-header-left">
            {openSec.folders ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Carpetas
          </span>
          <span className="tabular" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {totalPhotoCount}
          </span>
        </button>

        {openSec.folders && (
          <div className="ml-section-body" style={{ gap: 2, padding: "6px 8px" }}>
            <button
              type="button"
              className={`ml-list-item ${filter.folder === null ? "active" : ""}`}
              onClick={() => onChangeFilter({ ...filter, folder: null })}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Folder size={13} />
                Todas las fotografías
              </span>
              <span className="tabular">{totalPhotoCount}</span>
            </button>

            {folders.map((f) => (
              <button
                key={f.folder_path}
                type="button"
                className={`ml-list-item ${filter.folder === f.folder_path ? "active" : ""}`}
                onClick={() => onChangeFilter({ ...filter, folder: f.folder_path })}
                title={f.folder_path}
              >
                <span
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 6,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  <Folder size={13} style={{ flexShrink: 0 }} />
                  {f.display_name}
                </span>
                <span className="tabular">{f.count}</span>
              </button>
            ))}
          </div>
        )}
      </section>

      {/* 3. Filtros (Figure 2 & RF05: Favoritas, Editadas, Sin vínculo, Estrellas, Fecha, Nombre) */}
      <section className="ml-section">
        <button
          type="button"
          className="ml-section-header"
          onClick={() => toggle("filters")}
          aria-expanded={openSec.filters}
        >
          <span className="ml-section-header-left">
            {openSec.filters ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Filtros
          </span>
          <span className="tabular" style={{ fontSize: 11, color: "var(--accent)" }}>
            {filteredCount} de {totalPhotoCount}
          </span>
        </button>

        {openSec.filters && (
          <div className="ml-section-body" style={{ gap: 6 }}>
            <button
              type="button"
              className={`ml-list-item ${filter.favorites_only ? "active" : ""}`}
              aria-pressed={filter.favorites_only}
              onClick={() =>
                onChangeFilter({ ...filter, favorites_only: !filter.favorites_only })
              }
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Heart size={13} color={filter.favorites_only ? "var(--fav-rose)" : "currentColor"} />
                Favoritas
              </span>
              <span>{filter.favorites_only ? "Activo" : ""}</span>
            </button>

            <button
              type="button"
              className={`ml-list-item ${filter.edited_only ? "active" : ""}`}
              aria-pressed={filter.edited_only}
              onClick={() => onChangeFilter({ ...filter, edited_only: !filter.edited_only })}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Sliders size={13} />
                Editadas
              </span>
              <span>{filter.edited_only ? "Activo" : ""}</span>
            </button>

            <button
              type="button"
              className={`ml-list-item ${filter.missing_only ? "active" : ""}`}
              aria-pressed={filter.missing_only}
              onClick={() => onChangeFilter({ ...filter, missing_only: !filter.missing_only })}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Link2Off size={13} color={filter.missing_only ? "var(--danger-red)" : "currentColor"} />
                Sin vínculo
              </span>
              <span>{filter.missing_only ? "Activo" : ""}</span>
            </button>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "2px 4px",
              }}
            >
              <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>Estrellas ≥</span>
              <div className="ml-stars" role="group" aria-label="Filtro mínimo de estrellas">
                {[1, 2, 3, 4, 5].map((n) => (
                  <button
                    key={n}
                    type="button"
                    className={`ml-star-btn ${filter.min_stars >= n ? "filled" : ""}`}
                    aria-label={`${n} estrellas o más`}
                    onClick={() =>
                      onChangeFilter({
                        ...filter,
                        min_stars: filter.min_stars === n ? 0 : n,
                      })
                    }
                  >
                    <Star size={14} fill={filter.min_stars >= n ? "currentColor" : "none"} />
                  </button>
                ))}
              </div>
            </div>

            <FilterInput
              type="search"
              placeholder="Buscar por nombre…"
              label="Filtrar fotografías por nombre"
              value={filter.search_name ?? ""}
              onChange={(v) => onChangeFilter({ ...filter, search_name: v || null })}
            />

            <div style={{ display: "flex", gap: 6 }}>
              <FilterInput
                type="text"
                style={{ width: "50%" }}
                placeholder="Fecha (AAAA-MM)"
                label="Filtrar por fecha (AAAA-MM)"
                value={filter.date_prefix ?? ""}
                onChange={(v) => onChangeFilter({ ...filter, date_prefix: v.trim() || null })}
              />
              <select
                className="ml-select"
                style={{ width: "50%" }}
                aria-label="Ordenar fotografías"
                value={filter.sort_by}
                onChange={(e) =>
                  onChangeFilter({
                    ...filter,
                    sort_by: e.target.value as PhotoFilter["sort_by"],
                  })
                }
              >
                <option value="imported_desc">Importación</option>
                <option value="date_desc">Fecha captura</option>
                <option value="name_asc">Nombre A-Z</option>
                <option value="stars_desc">Estrellas</option>
              </select>
            </div>

            {(filter.favorites_only ||
              filter.edited_only ||
              filter.missing_only ||
              filter.min_stars > 0 ||
              filter.search_name ||
              filter.date_prefix ||
              filter.folder) && (
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                onClick={() =>
                  onChangeFilter({
                    folder: null,
                    favorites_only: false,
                    edited_only: false,
                    missing_only: false,
                    min_stars: 0,
                    search_name: null,
                    date_prefix: null,
                    sort_by: filter.sort_by,
                  })
                }
              >
                Quitar todos los filtros
              </button>
            )}
          </div>
        )}
      </section>

      {/* 4. Ajustes preestablecidos (Presets JSON v1, RF32) */}
      <section className="ml-section">
        <button
          type="button"
          className="ml-section-header"
          onClick={() => toggle("presets")}
          aria-expanded={openSec.presets}
        >
          <span className="ml-section-header-left">
            {openSec.presets ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Ajustes preestablecidos
          </span>
          <span className="tabular" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {presets.length}
          </span>
        </button>

        {openSec.presets && (
          <div className="ml-section-body" style={{ gap: 6 }}>
            <div style={{ display: "flex", gap: 4 }}>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                style={{ flex: 1 }}
                disabled={!activePhoto}
                onClick={() => setShowNewPreset((v) => !v)}
              >
                <Plus size={12} />
                Nuevo
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                onClick={onImportPreset}
                title="Importar ajuste JSON con validación de versión y campos (RF32)"
              >
                <Upload size={12} />
                Importar JSON
              </button>
            </div>

            {showNewPreset && (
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
                <input
                  type="text"
                  className="ml-input"
                  placeholder="Nombre del ajuste…"
                  aria-label="Nombre del nuevo ajuste preestablecido"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  onKeyDown={(e) => e.stopPropagation()}
                />
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, fontSize: 11 }}>
                  {(
                    [
                      ["color_profile", "Perfil de color"],
                      ["light", "Luz"],
                      ["white_balance", "Bal. blancos"],
                      ["color", "Color"],
                      ["presence", "Presencia"],
                      ["hsl", "HSL"],
                      ["calibration", "Blancos/RGB"],
                      ["color_grading", "Gradación"],
                      ["curves", "Curvas"],
                      ["detail", "Detalle"],
                      ["geometry", "Geometría"],
                      ["masks", "Máscaras"],
                    ] as [AdjustmentGroup, string][]
                  ).map(([g, lbl]) => (
                    <label key={g} style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input
                        type="checkbox"
                        checked={presetGroups.includes(g)}
                        onChange={() => togglePresetGroup(g)}
                      />
                      {lbl}
                    </label>
                  ))}
                </div>
                <div style={{ display: "flex", justifyContent: "flex-end", gap: 4 }}>
                  <button
                    type="button"
                    className="ml-btn ml-btn-sm"
                    onClick={() => setShowNewPreset(false)}
                  >
                    Cancelar
                  </button>
                  <button
                    type="button"
                    className="ml-btn ml-btn-sm ml-btn-primary"
                    disabled={!presetName.trim() || presetGroups.length === 0}
                    onClick={() => {
                      onCreatePreset(presetName.trim(), presetGroups);
                      setPresetName("");
                      setShowNewPreset(false);
                    }}
                  >
                    Guardar
                  </button>
                </div>
              </div>
            )}

            {presets.length === 0 ? (
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                Aún no hay ajustes guardados.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                {presets.map((pr) => (
                  <div
                    key={pr.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 4,
                    }}
                  >
                    <button
                      type="button"
                      className="ml-list-item"
                      style={{ flex: 1, padding: "4px 6px" }}
                      disabled={!activePhoto}
                      onClick={() => onApplyPreset(pr)}
                      title={`Aplicar ajuste «${pr.name}» a la fotografía activa`}
                    >
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                        <Sparkles size={12} color="var(--accent)" />
                        {pr.name}
                      </span>
                    </button>
                    <button
                      type="button"
                      className="ml-icon-btn"
                      style={{ width: 22, height: 22 }}
                      onClick={() => onExportPreset(pr)}
                      aria-label={`Exportar ajuste ${pr.name} en JSON`}
                      title="Exportar ajuste en JSON"
                    >
                      <Download size={12} />
                    </button>
                    <button
                      type="button"
                      className="ml-icon-btn"
                      style={{ width: 22, height: 22 }}
                      onClick={() => onDeletePreset(pr)}
                      aria-label={`Eliminar ajuste ${pr.name}`}
                      title="Eliminar ajuste (no altera fotos ya editadas)"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      {/* 5. Historial (RF30 & RF34 atomic batch revert) */}
      <section className="ml-section">
        <button
          type="button"
          className="ml-section-header"
          onClick={() => toggle("history")}
          aria-expanded={openSec.history}
        >
          <span className="ml-section-header-left">
            {openSec.history ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Historial
          </span>
          <span className="tabular" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {history.length}
          </span>
        </button>

        {openSec.history && (
          <div className="ml-section-body" style={{ gap: 6 }}>
            <div style={{ display: "flex", gap: 4 }}>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                style={{ flex: 1 }}
                disabled={!canUndo}
                onClick={onUndo}
                title="Deshacer (Ctrl+Z)"
              >
                <Undo2 size={12} />
                Deshacer
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-sm"
                style={{ flex: 1 }}
                disabled={!canRedo}
                onClick={onRedo}
                title="Rehacer (Ctrl+Y)"
              >
                <Redo2 size={12} />
                Rehacer
              </button>
            </div>

            {lastBatchOp && (
              <div className="ml-alert ml-alert-warn" style={{ padding: "6px 8px" }}>
                <div style={{ marginBottom: 4 }}>
                  Lote aplicado a {lastBatchOp.affected_photo_ids.length} fotos.
                </div>
                <button
                  type="button"
                  className="ml-btn ml-btn-sm"
                  onClick={onRevertLastBatch}
                >
                  <RotateCcw size={11} />
                  Revertir lote completo
                </button>
              </div>
            )}

            <div
              style={{
                display: "flex",
                flexDirection: "column-reverse",
                gap: 2,
                maxHeight: 190,
                overflowY: "auto",
              }}
            >
              {history.map((rev) => (
                <button
                  key={rev.id}
                  type="button"
                  className={`ml-list-item ${rev.is_active ? "active" : ""}`}
                  style={{ padding: "4px 6px" }}
                  onClick={() => onSelectRevision(rev.id)}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <History size={11} />
                    {rev.label}
                  </span>
                  <span className="tabular" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                    #{rev.number}
                  </span>
                </button>
              ))}
              {history.length === 0 && (
                <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  Selecciona una foto para ver su historial.
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </aside>
  );
});
