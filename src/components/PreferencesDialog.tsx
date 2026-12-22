import React, { useEffect, useState } from "react";
import {
  Cpu,
  Download,
  HardDrive,
  Monitor,
  RefreshCw,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import { backend } from "../api/backend";
import type { CacheStats, EngineStatusInfo } from "../types/maralens";
import { formatBytes } from "../utils/format";

interface PreferencesDialogProps {
  useMonitorIcc: boolean;
  onToggleMonitorIcc: (v: boolean) => void;
  onEngineUpdated: (status: EngineStatusInfo) => void;
  onCachePurged: () => void;
  onClose: () => void;
}

export const PreferencesDialog: React.FC<PreferencesDialogProps> = ({
  useMonitorIcc,
  onToggleMonitorIcc,
  onEngineUpdated,
  onCachePurged,
  onClose,
}) => {
  const [status, setStatus] = useState<EngineStatusInfo | null>(null);
  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null);
  const [diagPreview, setDiagPreview] = useState<string>("");
  const [notice, setNotice] = useState<string | null>(null);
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

  const loadInfo = async () => {
    const [st, cs, dg] = await Promise.all([
      backend.getEngineStatus(),
      backend.getCacheStats(),
      backend.getSanitizedDiagnostics(),
    ]);
    setStatus(st);
    setCacheStats(cs);
    setDiagPreview(dg);
  };

  const reportError = (err: unknown) => setNotice(`No se pudo completar la acción: ${String(err)}`);

  useEffect(() => {
    loadInfo().catch(reportError);
  }, []);

  const handleToggleGpu = async () => {
    if (!status) return;
    setBusy(true);
    try {
      const updated = await backend.setGpuEnabled(!status.gpu_enabled);
      setStatus(updated);
      onEngineUpdated(updated);
      setNotice(
        updated.gpu_enabled
          ? `Aceleración GPU activa (${updated.backend_name}).`
          : "Modo CPU de referencia activo (RNF06). Tus cambios se mantienen intactos."
      );
    } catch (err) {
      reportError(err);
    } finally {
      setBusy(false);
    }
  };

  const handleRefreshMonitor = async () => {
    try {
      const mon = await backend.refreshMonitorProfile();
      if (status) {
        const updated = { ...status, monitor: mon };
        setStatus(updated);
        onEngineUpdated(updated);
        setNotice(`Perfil de monitor actualizado: ${mon.profile_name}`);
      }
    } catch (err) {
      reportError(err);
    }
  };

  const handlePurgeCache = async () => {
    setBusy(true);
    try {
      const cs = await backend.purgeCache();
      setCacheStats(cs);
      onCachePurged();
      setNotice(
        "Caché de vistas eliminada de forma segura. Favoritas, recetas, historial y archivos originales permanecen intactos (RNF02)."
      );
    } catch (err) {
      reportError(err);
    } finally {
      setBusy(false);
    }
  };

  const handleExportDiag = async () => {
    try {
      const dest = await backend.pickDiagnosticsSaveFile();
      if (!dest) return;
      await backend.exportDiagnosticsFile(dest);
      setNotice("Informe de diagnóstico local exportado sin rutas personales, fotos ni GPS (RNF12).");
    } catch (err) {
      reportError(err);
    }
  };

  return (
    <div className="ml-modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="ml-modal"
        style={{ width: "min(700px, 96vw)" }}
        role="dialog"
        aria-modal="true"
        aria-labelledby="pref-dialog-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="ml-modal-header">
          <h2 id="pref-dialog-title" className="ml-modal-title">
            Preferencias, caché y diagnóstico local — MaraLens
          </h2>
          <button type="button" className="ml-icon-btn" onClick={onClose} aria-label="Cerrar preferencias">
            <X size={16} />
          </button>
        </div>

        <div className="ml-modal-body">
          {notice && (
            <div className="ml-alert" style={{ borderColor: "var(--ok-green)", color: "#a5f0c8" }} role="status">
              {notice}
            </div>
          )}

          {/* Render Engine & CPU fallback (RNF06) */}
          <div className="ml-alert" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                <Cpu size={14} color="var(--accent)" />
                Motor de renderizado (RNF06)
              </div>
              <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
                Backend activo: <strong>{status?.backend_name ?? "Cargando…"}</strong>
              </div>
              {status?.ai && (
                <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 3 }}>
                  IA de capas 100 % local:{" "}
                  <strong style={{ color: status.ai.models_ready ? "#6ee7a0" : "var(--text-secondary)" }}>
                    {status.ai.models_ready
                      ? `DETR-Panoptic · MobileSAM · MODNet (${status.ai.execution_provider})`
                      : "Respaldo CV local"}
                  </strong>
                </div>
              )}
            </div>
            <button type="button" className="ml-btn" disabled={busy || !status} onClick={handleToggleGpu}>
              {status?.gpu_enabled ? "Cambiar a solo CPU" : "Activar GPU (wgpu)"}
            </button>
          </div>

          {/* Monitor ICC Profile (RF15) */}
          <div className="ml-alert" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                <Monitor size={14} color="var(--accent)" />
                Gestión de color de pantalla (RF15)
              </div>
              <button type="button" className="ml-btn ml-btn-sm" onClick={handleRefreshMonitor}>
                <RefreshCw size={12} />
                Detectar monitor
              </button>
            </div>
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              Perfil detectado: <strong>{status?.monitor.profile_name ?? "sRGB"}</strong>
              <br />
              <span>{status?.monitor.single_stage_note}</span>
            </div>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input
                type="checkbox"
                checked={useMonitorIcc}
                onChange={(e) => onToggleMonitorIcc(e.target.checked)}
              />
              Aplicar perfil ICC del monitor en el visor (etapa final única)
            </label>
          </div>

          {/* Safe Cache Inspection & Purge (RNF02) */}
          <div className="ml-alert" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                <HardDrive size={14} color="var(--accent)" />
                Caché eliminable de miniaturas y vistas (RNF02)
              </div>
              <div className="tabular" style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
                {cacheStats
                  ? `${cacheStats.file_count} archivos · ${formatBytes(cacheStats.total_bytes)}`
                  : "Calculando…"}
              </div>
            </div>
            <button type="button" className="ml-btn ml-btn-danger" disabled={busy} onClick={handlePurgeCache}>
              <Trash2 size={13} />
              Purgar caché segura
            </button>
          </div>

          {/* Privacy & Sanitized Local Diagnostics (RNF09, RNF12) */}
          <div className="ml-alert" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                <ShieldCheck size={14} color="var(--ok-green)" />
                Privacidad y diagnóstico local sin contenido personal (RNF09, RNF12)
              </div>
              <button type="button" className="ml-btn ml-btn-sm ml-btn-primary" onClick={handleExportDiag}>
                <Download size={12} />
                Exportar JSON
              </button>
            </div>
            <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              Telemetría desactivada por defecto. Funciona 100 % sin conexión, cuenta, suscripción ni marca de agua.
            </div>
            <pre
              style={{
                margin: 0,
                padding: 8,
                background: "var(--bg-input)",
                borderRadius: 4,
                fontSize: 11,
                maxHeight: 140,
                overflow: "auto",
                color: "var(--text-secondary)",
                userSelect: "text",
              }}
            >
              {diagPreview}
            </pre>
          </div>

          {/* Keyboard Shortcuts Reference (RNF07) */}
          <div className="ml-alert" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
            <strong style={{ color: "var(--text-primary)" }}>Atajos de teclado esenciales:</strong>{" "}
            <code>Ctrl+I</code> Importar · <code>Ctrl+E</code> Exportar · <code>Ctrl+Z</code>/<code>Ctrl+Y</code>{" "}
            Deshacer/Rehacer · <code>← / →</code> Cambiar foto · <code>0–5</code> Estrellas · <code>F</code>{" "}
            Favorita · <code>Z</code> Ajustar / 100 % · <code>Espacio+Arrastrar</code> Desplazar ·{" "}
            <code>\</code> Mantener para Original · <code>W</code> Cuentagotas · <code>R</code> Recorte ·{" "}
            <code>M</code> Máscaras · <code>B</code> Eliminar objetos · <code>J</code> Avisos de recorte · <code>F6/F7/F8</code> Ocultar paneles · <code>Esc</code> Cerrar
            diálogo.
          </div>
        </div>

        <div className="ml-modal-footer">
          <button type="button" className="ml-btn ml-btn-primary" onClick={onClose}>
            Cerrar
          </button>
        </div>
      </div>
    </div>
  );
};
