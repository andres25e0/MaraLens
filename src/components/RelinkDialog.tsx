import React, { useEffect, useState } from "react";
import { AlertTriangle, FolderSearch, Link2, X } from "lucide-react";
import { backend } from "../api/backend";
import type { PhotoRecord } from "../types/maralens";

interface RelinkDialogProps {
  photo: PhotoRecord;
  onClose: () => void;
  onRelinked: (updated: PhotoRecord) => void;
}

export const RelinkDialog: React.FC<RelinkDialogProps> = ({
  photo,
  onClose,
  onRelinked,
}) => {
  const [candidatePath, setCandidatePath] = useState<string | null>(null);
  const [mismatchWarning, setMismatchWarning] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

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

  const handleChooseFile = async () => {
    const picked = await backend.pickRelinkFile().catch((err) => {
      setErrorMsg(String(err));
      return null;
    });
    if (!picked) return;
    setCandidatePath(picked);
    setMismatchWarning(null);
    setErrorMsg(null);
    setBusy(true);
    try {
      const updated = await backend.relinkPhoto(photo.id, picked, false);
      onRelinked(updated);
    } catch (err) {
      const msg = String(err);
      if (msg.includes("ML-E015")) {
        // RF06: Warn BEFORE associating a different file!
        setMismatchWarning(
          "La huella de identidad del archivo elegido NO coincide con el original catalogado. Si continúas, se asociará un archivo distinto a los ajustes existentes."
        );
      } else {
        setErrorMsg(msg);
      }
    } finally {
      setBusy(false);
    }
  };

  const handleForceAssociate = async () => {
    if (!candidatePath) return;
    setBusy(true);
    try {
      const updated = await backend.relinkPhoto(photo.id, candidatePath, true);
      onRelinked(updated);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="ml-modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="ml-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="relink-dialog-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="ml-modal-header">
          <h2 id="relink-dialog-title" className="ml-modal-title">
            Volver a vincular original (RF06)
          </h2>
          <button type="button" className="ml-icon-btn" onClick={onClose} aria-label="Cerrar diálogo">
            <X size={16} />
          </button>
        </div>

        <div className="ml-modal-body">
          <div className="ml-alert">
            <div>
              <strong>Archivo faltante:</strong> {photo.file_name}
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)", wordBreak: "break-all", marginTop: 4 }}>
              Última ruta conocida: {photo.path}
            </div>
          </div>

          <p style={{ margin: 0, fontSize: 12, color: "var(--text-secondary)" }}>
            MaraLens comprobará la huella criptográfica del archivo antes de vincularlo para proteger tus ajustes, estrellas e historial.
          </p>

          <div>
            <button
              type="button"
              className="ml-btn ml-btn-primary"
              disabled={busy}
              onClick={handleChooseFile}
            >
              <FolderSearch size={14} />
              Buscar archivo movido…
            </button>
          </div>

          {mismatchWarning && candidatePath && (
            <div className="ml-alert ml-alert-warn" role="alert">
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, marginBottom: 6 }}>
                <AlertTriangle size={16} />
                Aviso: el archivo seleccionado es diferente
              </div>
              <p style={{ margin: "0 0 8px 0" }}>{mismatchWarning}</p>
              <div style={{ fontSize: 11, marginBottom: 10, wordBreak: "break-all" }}>
                Candidato: {candidatePath}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="ml-btn" onClick={handleChooseFile}>
                  Elegir otro archivo
                </button>
                <button
                  type="button"
                  className="ml-btn ml-btn-danger"
                  disabled={busy}
                  onClick={handleForceAssociate}
                >
                  <Link2 size={13} />
                  Asociar igualmente
                </button>
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="ml-alert ml-alert-danger" role="alert">
              {errorMsg}
            </div>
          )}
        </div>

        <div className="ml-modal-footer">
          <button type="button" className="ml-btn" onClick={onClose}>
            Cancelar
          </button>
        </div>
      </div>
    </div>
  );
};
