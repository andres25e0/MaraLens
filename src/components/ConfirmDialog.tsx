import React, { useEffect } from "react";
import { AlertTriangle, X } from "lucide-react";

interface ConfirmDialogProps {
  title: string;
  message: string;
  confirmLabel: string;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export const ConfirmDialog: React.FC<ConfirmDialogProps> = ({
  title,
  message,
  confirmLabel,
  danger = false,
  onConfirm,
  onCancel,
}) => {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);

  return (
    <div className="ml-modal-backdrop" role="presentation" onClick={onCancel}>
      <div
        className="ml-modal"
        style={{ width: "min(460px, 94vw)" }}
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-dialog-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="ml-modal-header">
          <h2 id="confirm-dialog-title" className="ml-modal-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <AlertTriangle size={16} color={danger ? "var(--danger-red)" : "var(--warn-amber)"} />
            {title}
          </h2>
          <button type="button" className="ml-icon-btn" onClick={onCancel} aria-label="Cerrar">
            <X size={16} />
          </button>
        </div>
        <div className="ml-modal-body">
          <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 13 }}>{message}</p>
        </div>
        <div className="ml-modal-footer">
          <button type="button" className="ml-btn" onClick={onCancel}>
            Cancelar
          </button>
          <button
            type="button"
            className={`ml-btn ${danger ? "ml-btn-danger" : "ml-btn-primary"}`}
            onClick={onConfirm}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
};
