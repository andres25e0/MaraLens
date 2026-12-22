import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, FolderOpen, RefreshCw, X } from "lucide-react";
import { backend } from "../api/backend";
import type {
  ExportBatchSummary,
  ExportFormat,
  ExportPresetKind,
  ExportPreviewItem,
  ExportProgressEvent,
  ExportSettings,
  OutputColorProfile,
  PhotoRecord,
} from "../types/maralens";

interface ExportDialogProps {
  photos: PhotoRecord[];
  onClose: () => void;
}

function makePresetSettings(kind: ExportPresetKind, destinationDir: string): ExportSettings {
  if (kind === "archive") {
    return {
      preset_kind: "archive",
      format: "tiff16",
      jpeg_quality: 100,
      max_long_edge: null,
      output_profile: "srgb",
      strip_gps: true,
      preserve_alpha: false,
      jpeg_matte_rgb: [255, 255, 255],
      name_suffix: "",
      destination_dir: destinationDir,
    };
  }
  if (kind === "design") {
    return {
      preset_kind: "design",
      format: "png8",
      jpeg_quality: 100,
      max_long_edge: null,
      output_profile: "srgb",
      strip_gps: true,
      preserve_alpha: true,
      jpeg_matte_rgb: [255, 255, 255],
      name_suffix: "",
      destination_dir: destinationDir,
    };
  }
  // Web default (Table 10: JPEG q85, 2048px long edge, sRGB, no GPS, no upscaling)
  return {
    preset_kind: "web",
    format: "jpeg",
    jpeg_quality: 85,
    max_long_edge: 2048,
    output_profile: "srgb",
    strip_gps: true,
    preserve_alpha: false,
    jpeg_matte_rgb: [255, 255, 255],
    name_suffix: "",
    destination_dir: destinationDir,
  };
}

export const ExportDialog: React.FC<ExportDialogProps> = ({ photos, onClose }) => {
  const [settings, setSettings] = useState<ExportSettings>(() =>
    makePresetSettings("web", "")
  );
  const [preview, setPreview] = useState<ExportPreviewItem[]>([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<ExportProgressEvent | null>(null);
  const [summary, setSummary] = useState<ExportBatchSummary | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  /** Text of the size field while it is being typed; "2" on the way to "2048" is not a size yet. */
  const [edgeText, setEdgeText] = useState<string | null>(null);

  const commitLongEdge = () => {
    if (edgeText === null) return;
    const wanted = Math.round(Number(edgeText));
    const edge = edgeText.trim() && wanted > 0 ? Math.max(64, Math.min(16384, wanted)) : null;
    setEdgeText(null);
    setSettings((s) => ({ ...s, preset_kind: "custom", max_long_edge: edge }));
  };

  const photoIds = photos.map((p) => p.id);
  const hasAnyAlpha = photos.some((p) => p.has_alpha);
  const hasMissingPhotos = photos.some((p) => p.is_missing);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !running) {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, running]);

  useEffect(() => {
    const listening = backend.onExportProgress((ev) => setProgress(ev));
    return () => {
      void listening.then((unlisten) => unlisten());
    };
  }, []);

  useEffect(() => {
    if (!settings.destination_dir || photoIds.length === 0) {
      setPreview([]);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void backend
        .previewExport(photoIds, settings)
        .then((items) => {
          if (!cancelled) setPreview(items);
        })
        .catch(() => {
          if (!cancelled) setPreview([]);
        });
    }, 150);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings, photos]);

  const handleChooseDir = async () => {
    const dir = await backend.pickExportDirectory();
    if (dir) {
      setSettings((s) => ({ ...s, destination_dir: dir }));
    }
  };

  const runBatch = async (idsToExport: string[]) => {
    if (!settings.destination_dir) {
      setErrorMsg("Selecciona una carpeta de destino antes de exportar.");
      return;
    }
    setRunning(true);
    setErrorMsg(null);
    setSummary(null);
    setProgress(null);
    try {
      const res = await backend.startExport(idsToExport, settings);
      setSummary(res);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setRunning(false);
    }
  };

  const matteHex = `#${settings.jpeg_matte_rgb
    .map((c) => c.toString(16).padStart(2, "0"))
    .join("")}`;

  const setMatteHex = (hex: string) => {
    const clean = hex.replace("#", "");
    if (clean.length === 6) {
      const r = parseInt(clean.slice(0, 2), 16);
      const g = parseInt(clean.slice(2, 4), 16);
      const b = parseInt(clean.slice(4, 6), 16);
      setSettings((s) => ({ ...s, jpeg_matte_rgb: [r, g, b] }));
    }
  };

  const failedIds = summary
    ? summary.items.filter((i) => i.status === "failed").map((i) => i.photo_id)
    : [];

  return (
    <div className="ml-modal-backdrop" role="presentation" onClick={() => !running && onClose()}>
      <div
        className="ml-modal"
        style={{ width: "min(760px, 96vw)" }}
        role="dialog"
        aria-modal="true"
        aria-labelledby="export-dialog-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="ml-modal-header">
          <h2 id="export-dialog-title" className="ml-modal-title">
            Exportar copias ({photos.length} fotografía{photos.length === 1 ? "" : "s"})
          </h2>
          <button
            type="button"
            className="ml-icon-btn"
            disabled={running}
            onClick={onClose}
            aria-label="Cerrar diálogo de exportación"
          >
            <X size={16} />
          </button>
        </div>

        <div className="ml-modal-body">
          {/* Table 10 Preset Selector */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
            {(
              [
                ["web", "Web", "JPEG q85 · 2048 px · sRGB · Sin GPS"],
                ["archive", "Archivo", "TIFF 16 bits · Completo · Sin pérdida"],
                ["design", "Diseño", "PNG 8 bits · Recorte · Transparencia"],
              ] as [ExportPresetKind, string, string][]
            ).map(([kind, title, desc]) => (
              <button
                key={kind}
                type="button"
                disabled={running}
                className={`ml-btn ${settings.preset_kind === kind ? "ml-btn-active" : ""}`}
                style={{ height: "auto", padding: "8px 10px", flexDirection: "column", alignItems: "flex-start" }}
                onClick={() => setSettings(makePresetSettings(kind, settings.destination_dir))}
              >
                <span style={{ fontWeight: 600 }}>{title}</span>
                <span style={{ fontSize: 10, color: "var(--text-secondary)", whiteSpace: "normal", textAlign: "left" }}>
                  {desc}
                </span>
              </button>
            ))}
          </div>

          {/* Destination Folder */}
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <label htmlFor="exp-dest" style={{ fontSize: 12, fontWeight: 600 }}>
              Carpeta de destino
            </label>
            <div style={{ display: "flex", gap: 8 }}>
              <input
                id="exp-dest"
                type="text"
                className="ml-input"
                style={{ flex: 1 }}
                readOnly
                placeholder="Selecciona una carpeta de salida…"
                value={settings.destination_dir}
              />
              <button type="button" className="ml-btn" disabled={running} onClick={handleChooseDir}>
                <FolderOpen size={14} />
                Examinar…
              </button>
            </div>
          </div>

          {/* Customizable Format, Quality, Dimensions, Profile, Metadata (RF36) */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
              Formato
              <select
                className="ml-select"
                disabled={running}
                value={settings.format}
                onChange={(e) =>
                  setSettings((s) => ({
                    ...s,
                    preset_kind: "custom",
                    format: e.target.value as ExportFormat,
                  }))
                }
              >
                <option value="jpeg">JPEG (8 bits)</option>
                <option value="tiff16">TIFF RGB (16 bits sin pérdida)</option>
                <option value="png8">PNG (8 bits)</option>
              </select>
            </label>

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
              Perfil de color ICC
              <select
                className="ml-select"
                disabled={running}
                value={settings.output_profile}
                onChange={(e) =>
                  setSettings((s) => ({
                    ...s,
                    preset_kind: "custom",
                    output_profile: e.target.value as OutputColorProfile,
                  }))
                }
              >
                <option value="srgb">sRGB IEC61966-2.1</option>
                <option value="display_p3">Display P3</option>
                <option value="adobe_rgb">Adobe RGB (1998)</option>
              </select>
            </label>

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
              Lado largo máx. (sin ampliar)
              <input
                type="number"
                className="ml-input tabular"
                disabled={running}
                placeholder="Original"
                min={64}
                max={16384}
                value={edgeText ?? settings.max_long_edge ?? ""}
                onChange={(e) => setEdgeText(e.target.value)}
                onBlur={commitLongEdge}
                onKeyDown={(e) => {
                  if (e.key === "Enter") commitLongEdge();
                }}
              />
            </label>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            {settings.format === "jpeg" && (
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                Calidad JPEG: <span className="tabular">{settings.jpeg_quality}</span>
                <input
                  type="range"
                  className="ml-range"
                  min={50}
                  max={100}
                  step={1}
                  disabled={running}
                  value={settings.jpeg_quality}
                  onChange={(e) =>
                    setSettings((s) => ({
                      ...s,
                      preset_kind: "custom",
                      jpeg_quality: Number(e.target.value),
                    }))
                  }
                />
              </label>
            )}

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
              Sufijo opcional de nombre
              <input
                type="text"
                className="ml-input"
                disabled={running}
                placeholder="ej. _web"
                value={settings.name_suffix}
                onChange={(e) => setSettings((s) => ({ ...s, name_suffix: e.target.value }))}
              />
            </label>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 16, fontSize: 12 }}>
            <span style={{ color: "var(--text-secondary)" }}>
              Las copias exportadas nunca incluyen coordenadas GPS ni otros datos EXIF/XMP.
            </span>

            {settings.format === "png8" && (
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  disabled={running}
                  checked={settings.preserve_alpha}
                  onChange={(e) =>
                    setSettings((s) => ({ ...s, preserve_alpha: e.target.checked }))
                  }
                />
                Conservar transparencia si existe
              </label>
            )}
          </div>

          {/* Page 11: Transparency -> JPEG matte picker & explicit opacity warning */}
          {hasAnyAlpha && settings.format === "jpeg" && (
            <div className="ml-alert ml-alert-warn" role="alert">
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
                <div>
                  <strong>Aviso de transparencia:</strong> Al menos una fotografía contiene transparencia. El archivo JPEG resultante será completamente opaco sobre el fondo elegido.
                </div>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                  Fondo:
                  <input
                    type="color"
                    value={matteHex}
                    onChange={(e) => setMatteHex(e.target.value)}
                    aria-label="Color de fondo para composición JPEG"
                  />
                </label>
              </div>
            </div>
          )}

          {hasMissingPhotos && (
            <div className="ml-alert ml-alert-warn" role="alert">
              <AlertTriangle size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
              Hay fotografías sin vínculo (unidad desconectada). Se marcarán con error para que puedas reanudarlas al reconectar la unidad.
            </div>
          )}

          {/* RF35: Filename & Collision Preview */}
          {preview.length > 0 && !summary && (
            <div>
              <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>
                Vista previa de nombres y colisiones (ninguna opción sustituye un original)
              </div>
              <div style={{ maxHeight: 150, overflowY: "auto", border: "1px solid var(--border-subtle)", borderRadius: 4 }}>
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>Original</th>
                      <th>Archivo resultante</th>
                      <th>Estado</th>
                    </tr>
                  </thead>
                  <tbody>
                    {preview.slice(0, 50).map((item) => (
                      <tr key={item.photo_id}>
                        <td>{item.original_name}</td>
                        <td className="tabular">{item.planned_filename}</td>
                        <td>
                          {item.collision_resolved ? (
                            <span style={{ color: "var(--warn-amber)" }}>Colisión resuelta</span>
                          ) : (
                            <span style={{ color: "var(--ok-green)" }}>Único</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Live Progress (RF38) */}
          {running && (
            <div className="ml-alert">
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                <span>Exportando con validación atómica en destino…</span>
                <span className="tabular">
                  {progress ? `${progress.current} / ${progress.total}` : `0 / ${photos.length}`}
                </span>
              </div>
              <div style={{ height: 6, background: "var(--bg-input)", borderRadius: 3, overflow: "hidden" }}>
                <div
                  style={{
                    height: "100%",
                    width: `${progress ? (progress.current / Math.max(1, progress.total)) * 100 : 5}%`,
                    background: "var(--accent)",
                    transition: "width 0.15s ease",
                  }}
                />
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="ml-alert ml-alert-danger" role="alert">
              {errorMsg}
            </div>
          )}

          {/* Final Export Report distinguishing completed, cancelled, failed (RF38) */}
          {summary && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="ml-alert" style={{ display: "flex", gap: 16, alignItems: "center" }}>
                <CheckCircle2 size={18} color="var(--ok-green)" />
                <span>
                  Completadas: <strong style={{ color: "var(--ok-green)" }}>{summary.completed}</strong> · Canceladas:{" "}
                  <strong style={{ color: "var(--warn-amber)" }}>{summary.cancelled}</strong> · Fallidas:{" "}
                  <strong style={{ color: summary.failed > 0 ? "var(--danger-red)" : "inherit" }}>
                    {summary.failed}
                  </strong>
                </span>
              </div>

              <div style={{ maxHeight: 170, overflowY: "auto", border: "1px solid var(--border-subtle)", borderRadius: 4 }}>
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>Estado</th>
                      <th>Ruta de salida / Error</th>
                      <th>Dimensiones</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.items.map((item) => (
                      <tr key={item.photo_id}>
                        <td>
                          {item.status === "completed"
                            ? "Éxito"
                            : item.status === "cancelled"
                              ? "Cancelada"
                              : `Error [${item.error_code ?? ""}]`}
                        </td>
                        <td style={{ wordBreak: "break-all" }}>
                          {item.output_path ?? item.error_message ?? "—"}
                        </td>
                        <td className="tabular">
                          {item.width && item.height ? `${item.width}×${item.height}` : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>

        <div className="ml-modal-footer">
          {running ? (
            <button
              type="button"
              className="ml-btn ml-btn-danger"
              onClick={() => void backend.cancelExport()}
            >
              Cancelar exportación (conservar terminadas)
            </button>
          ) : (
            <>
              {failedIds.length > 0 && (
                <button
                  type="button"
                  className="ml-btn"
                  onClick={() => void runBatch(failedIds)}
                >
                  <RefreshCw size={13} />
                  Reintentar fallidas ({failedIds.length})
                </button>
              )}
              <button type="button" className="ml-btn" onClick={onClose}>
                Cerrar
              </button>
              <button
                type="button"
                className="ml-btn ml-btn-primary"
                disabled={!settings.destination_dir || photos.length === 0}
                onClick={() => void runBatch(photoIds)}
              >
                Iniciar exportación ({photos.length})
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
