import React, { useEffect, useState } from "react";
import { Copy, X } from "lucide-react";
import type { AdjustmentGroup, PhotoRecord } from "../types/maralens";
import { GROUP_LABELS } from "../utils/format";

interface BatchSyncDialogProps {
  sourcePhoto: PhotoRecord;
  targetPhotos: PhotoRecord[];
  onClose: () => void;
  onConfirmSync: (groups: AdjustmentGroup[]) => void;
}

const ALL_GROUPS: AdjustmentGroup[] = [
  "color_profile",
  "light",
  "white_balance",
  "color",
  "presence",
  "hsl",
  "calibration",
  "color_grading",
  "curves",
  "detail",
  "geometry",
  "masks",
];

export const BatchSyncDialog: React.FC<BatchSyncDialogProps> = ({
  sourcePhoto,
  targetPhotos,
  onClose,
  onConfirmSync,
}) => {
  const [selectedGroups, setSelectedGroups] = useState<AdjustmentGroup[]>(["light"]);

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

  const toggleGroup = (g: AdjustmentGroup) => {
    setSelectedGroups((prev) =>
      prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]
    );
  };

  const preservedGroups = ALL_GROUPS.filter((g) => !selectedGroups.includes(g));

  return (
    <div className="ml-modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="ml-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="sync-dialog-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="ml-modal-header">
          <h2 id="sync-dialog-title" className="ml-modal-title">
            Sincronizar grupos de ajustes ({targetPhotos.length} fotografías)
          </h2>
          <button type="button" className="ml-icon-btn" onClick={onClose} aria-label="Cerrar diálogo">
            <X size={16} />
          </button>
        </div>

        <div className="ml-modal-body">
          <p style={{ margin: 0, fontSize: 12, color: "var(--text-secondary)" }}>
            Origen: <strong style={{ color: "var(--text-primary)" }}>{sourcePhoto.file_name}</strong>. Elige únicamente los grupos que deseas copiar. La operación es atómica y podrás revertir todo el lote en un solo paso (RF33, RF34).
          </p>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {ALL_GROUPS.map((g) => (
              <label
                key={g}
                className="ml-alert"
                style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", padding: "8px 10px" }}
              >
                <input
                  type="checkbox"
                  checked={selectedGroups.includes(g)}
                  onChange={() => toggleGroup(g)}
                />
                <span>{GROUP_LABELS[g]}</span>
              </label>
            ))}
          </div>

          {/* Scope preview (RF33) */}
          <div className="ml-alert" style={{ background: "var(--bg-header)" }}>
            <div style={{ fontWeight: 600, marginBottom: 4 }}>Vista previa del alcance</div>
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              • Se actualizarán <strong>{targetPhotos.length}</strong> fotografías seleccionadas.
              <br />• Se conservarán intactas sus estrellas, favoritas y los grupos no marcados (
              {preservedGroups.length > 0
                ? preservedGroups.map((g) => GROUP_LABELS[g].split(" (")[0]).join(", ")
                : "ninguno"}
              ).
            </div>
          </div>
        </div>

        <div className="ml-modal-footer">
          <button type="button" className="ml-btn" onClick={onClose}>
            Cancelar
          </button>
          <button
            type="button"
            className="ml-btn ml-btn-primary"
            disabled={selectedGroups.length === 0 || targetPhotos.length === 0}
            onClick={() => onConfirmSync(selectedGroups)}
          >
            <Copy size={13} />
            Aplicar a {targetPhotos.length} fotos
          </button>
        </div>
      </div>
    </div>
  );
};
