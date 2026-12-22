import React, { useEffect, useState } from "react";
import { AlertTriangle, FileImage, FolderOpen, RefreshCw, X } from "lucide-react";
import { backend } from "../api/backend";
import type { ImportReport } from "../types/maralens";

interface ImportDialogProps {
  initialDroppedPaths?: string[] | null;
  onClose: () => void;
  onImported: (report: ImportReport) => void;
}

export const ImportDialog: React.FC<ImportDialogProps> = ({
  initialDroppedPaths,
  onClose,
  onImported,
}) => {
  const [includeSubfolders, setIncludeSubfolders] = useState(true);
  const [pendingPaths, setPendingPaths] = useState<string[] | null>(null);
  const [removableWarning, setRemovableWarning] = useState<string[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<ImportReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    if (initialDroppedPaths && initialDroppedPaths.length > 0) {
      void beginImportCheck(initialDroppedPaths);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialDroppedPaths]);

  const beginImportCheck = async (paths: string[]) => {
    setErrorMsg(null);
    setReport(null);
    try {
      const check = await backend.checkRemovablePaths(paths);
      if (check.has_removable) {
        // Page 4: Warn when importing from removable media with Cancel option to copy first
        setPendingPaths(paths);
        setRemovableWarning(check.removable_paths);
        return;
      }
      await runImport(paths);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const runImport = async (paths: string[]) => {
    setBusy(true);
    setRemovableWarning(null);
    setErrorMsg(null);
    try {
      const rep = await backend.importPaths(paths, includeSubfolders);
      setReport(rep);
      onImported(rep);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handlePickFiles = async () => {
    try {
      const paths = await backend.pickImportFiles();
      if (paths && paths.length > 0) await beginImportCheck(paths);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handlePickFolder = async () => {
    try {
      const paths = await backend.pickImportFolder();
      if (paths && paths.length > 0) await beginImportCheck(paths);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  return (
    <div className="ml-modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="ml-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="import-dialog-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="ml-modal-header">
          <h2 id="import-dialog-title" className="ml-modal-title">
            Importar fotografías al catálogo
          </h2>
          <button type="button" className="ml-icon-btn" onClick={onClose} aria-label="Cerrar diálogo">
            <X size={16} />
          </button>
        </div>

        <div className="ml-modal-body">
          <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 12 }}>
            MaraLens guarda solo referencias a tus archivos existentes sin alterar ni copiar los originales. Compatible con JPEG, PNG, TIFF (8/16 bits), WebP, BMP, GIF, EXR, HDR, QOI, HEIC/AVIF (Windows WIC) y 29 formatos RAW de cámara (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, PEF, RWL, 3FR, SRW y más).
          </p>

          <label style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 12 }}>
            <input
              type="checkbox"
              checked={includeSubfolders}
              onChange={(e) => setIncludeSubfolders(e.target.checked)}
              disabled={busy}
            />
            Incluir subcarpetas al importar una carpeta (RF01)
          </label>

          <div style={{ display: "flex", gap: 10 }}>
            <button
              type="button"
              className="ml-btn ml-btn-primary"
              disabled={busy}
              onClick={handlePickFolder}
            >
              <FolderOpen size={14} />
              Elegir carpeta…
            </button>
            <button
              type="button"
              className="ml-btn"
              disabled={busy}
              onClick={handlePickFiles}
            >
              <FileImage size={14} />
              Elegir archivos…
            </button>
          </div>

          {/* Removable drive warning (Page 4) */}
          {removableWarning && pendingPaths && (
            <div className="ml-alert ml-alert-warn" role="alert">
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600, marginBottom: 6 }}>
                <AlertTriangle size={16} />
                Unidad extraíble detectada
              </div>
              <p style={{ margin: "0 0 8px 0" }}>
                Estás importando referencias desde una tarjeta de memoria o unidad extraíble ({removableWarning[0]}). Si retiras la unidad, MaraLens quedará sin acceso al archivo original hasta reconectarla.
              </p>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className="ml-btn"
                  onClick={() => {
                    setPendingPaths(null);
                    setRemovableWarning(null);
                  }}
                >
                  Cancelar para copiarlas primero
                </button>
                <button
                  type="button"
                  className="ml-btn ml-btn-primary"
                  onClick={() => void runImport(pendingPaths)}
                >
                  Importar referencias de todos modos
                </button>
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="ml-alert ml-alert-danger" role="alert">
              {errorMsg}
            </div>
          )}

          {/* Detailed Import Summary Report (Page 4) */}
          {report && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(4, 1fr)",
                  gap: 8,
                }}
              >
                <div className="ml-alert" style={{ textAlign: "center" }}>
                  <div className="tabular" style={{ fontSize: 18, fontWeight: 600, color: "var(--ok-green)" }}>
                    {report.added_count}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Altas</div>
                </div>
                <div className="ml-alert" style={{ textAlign: "center" }}>
                  <div className="tabular" style={{ fontSize: 18, fontWeight: 600, color: "var(--accent)" }}>
                    {report.duplicate_count}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Duplicados</div>
                </div>
                <div className="ml-alert" style={{ textAlign: "center" }}>
                  <div className="tabular" style={{ fontSize: 18, fontWeight: 600, color: "var(--text-secondary)" }}>
                    {report.skipped_count}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Omisiones</div>
                </div>
                <div className="ml-alert" style={{ textAlign: "center" }}>
                  <div
                    className="tabular"
                    style={{
                      fontSize: 18,
                      fontWeight: 600,
                      color: report.errors.length > 0 ? "var(--danger-red)" : "var(--text-secondary)",
                    }}
                  >
                    {report.errors.length}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Errores</div>
                </div>
              </div>

              {report.errors.length > 0 && (
                <div>
                  <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                    Detalle de archivos con error
                  </div>
                  <table className="ml-table">
                    <thead>
                      <tr>
                        <th>Archivo</th>
                        <th>Motivo</th>
                        <th>Acción sugerida</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.errors.map((err, i) => (
                        <tr key={`${err.path}-${i}`}>
                          <td>{err.file_name}</td>
                          <td>
                            <span style={{ color: "var(--danger-red)", fontWeight: 600 }}>[{err.code}]</span>{" "}
                            {err.reason}
                          </td>
                          <td style={{ color: "var(--text-secondary)" }}>{err.suggested_action}</td>
                          <td>
                            <button
                              type="button"
                              className="ml-btn ml-btn-sm"
                              onClick={() => void runImport([err.path])}
                              title="Volver a intentar la lectura de este archivo"
                            >
                              <RefreshCw size={11} />
                              Reintentar
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="ml-modal-footer">
          <button type="button" className="ml-btn ml-btn-primary" onClick={onClose}>
            {report ? "Listo" : "Cerrar"}
          </button>
        </div>
      </div>
    </div>
  );
};
