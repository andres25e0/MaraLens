import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Upload } from "lucide-react";
import { backend, isTauriEnvironment } from "./api/backend";
import { BatchSyncDialog } from "./components/BatchSyncDialog";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { ExportDialog } from "./components/ExportDialog";
import { Filmstrip } from "./components/Filmstrip";
import { ImportDialog } from "./components/ImportDialog";
import { LeftPanel } from "./components/LeftPanel";
import { LibraryGrid } from "./components/LibraryGrid";
import type { BrushToolConfig } from "./components/MasksPanel";
import { PreferencesDialog } from "./components/PreferencesDialog";
import { RelinkDialog } from "./components/RelinkDialog";
import { RightPanel } from "./components/RightPanel";
import { TopBar } from "./components/TopBar";
import { ViewportCanvas } from "./components/ViewportCanvas";
import {
  createDefaultFilter,
  createDefaultMaskAdjustments,
  createDefaultRecipe,
  type ActiveModule,
  type AdjustmentGroup,
  type AiEngineStatus,
  type BatchApplyResult,
  type BrushStroke,
  type DecodedRenderFrame,
  type DetectedLayer,
  type DevelopToolTab,
  type FolderSummary,
  type ImportReport,
  type MaskLayer,
  type PhotoFilter,
  type PhotoRecord,
  type PresetRecord,
  type Recipe,
  type RevisionRecord,
  type SaveState,
  type ThumbnailQueueStatus,
} from "./types/maralens";

interface ToastItem {
  id: number;
  message: string;
  tone: "info" | "warn" | "error";
}

interface QueuedRenderJob {
  photoId: string;
  recipe: Recipe;
  reduced: boolean;
  alsoOriginal: boolean;
  overlayMaskId: string | null;
}

export const App: React.FC = () => {
  const [activeModule, setActiveModule] = useState<ActiveModule>("develop");
  const [activeToolTab, setActiveToolTab] = useState<DevelopToolTab>("edit");
  const [photos, setPhotos] = useState<PhotoRecord[]>([]);
  const [totalPhotoCount, setTotalPhotoCount] = useState(0);
  const [folders, setFolders] = useState<FolderSummary[]>([]);
  const [filter, setFilter] = useState<PhotoFilter>(createDefaultFilter);

  const [activePhotoId, setActivePhotoId] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  const [recipe, setRecipe] = useState<Recipe>(() => createDefaultRecipe(false));
  const [history, setHistory] = useState<RevisionRecord[]>([]);
  const [presets, setPresets] = useState<PresetRecord[]>([]);
  const [saveState, setSaveState] = useState<SaveState>("saved");

  // Binary rendered frames & thumbnails
  const [frame, setFrame] = useState<DecodedRenderFrame | null>(null);
  const [originalFrame, setOriginalFrame] = useState<DecodedRenderFrame | null>(null);
  const [isRendering, setIsRendering] = useState(false);
  const [thumbUrls, setThumbUrls] = useState<Record<string, string>>({});
  const [thumbQueue, setThumbQueue] = useState<ThumbnailQueueStatus>({
    running: false,
    cancelled: false,
    total: 0,
    completed: 0,
    pending: 0,
  });

  // Viewport & tools state
  const [zoomMode, setZoomMode] = useState<"fit" | "100" | "custom">("fit");
  const [zoomScale, setZoomScale] = useState<number>(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [beforeAfterMode, setBeforeAfterMode] = useState<"off" | "hold" | "split">("off");
  const [showClippingOverlay, setShowClippingOverlay] = useState(false);
  const [eyedropperActive, setEyedropperActive] = useState(false);
  const [cropModeActive, setCropModeActive] = useState(false);
  const [useMonitorIcc, setUseMonitorIcc] = useState(true);
  const [panels, setPanels] = useState({ left: true, right: true, bottom: true });

  // Mask Studio & Local AI Layer Discovery state
  const [activeMaskId, setActiveMaskId] = useState<string | null>(null);
  const [showMaskOverlay, setShowMaskOverlay] = useState(true);
  const [detectingMask, setDetectingMask] = useState(false);
  const [detectingStatus, setDetectingStatus] = useState<string | null>(null);
  const [detectedLayers, setDetectedLayers] = useState<DetectedLayer[]>([]);
  const [aiStatus, setAiStatus] = useState<AiEngineStatus | null>(null);
  const [objectPickActive, setObjectPickActive] = useState(false);
  const [brushConfig, setBrushConfig] = useState<BrushToolConfig>({
    active: false,
    erase: false,
    radius: 0.06,
    feather: 0.55,
    opacity: 1.0,
  });

  // Batch revert & modals
  const [lastBatchOp, setLastBatchOp] = useState<BatchApplyResult | null>(null);
  const [showImport, setShowImport] = useState(false);
  const [droppedPaths, setDroppedPaths] = useState<string[] | null>(null);
  const [showExport, setShowExport] = useState(false);
  const [showBatchSync, setShowBatchSync] = useState(false);
  const [showPreferences, setShowPreferences] = useState(false);
  const [relinkTarget, setRelinkTarget] = useState<PhotoRecord | null>(null);
  const [confirmRemoveIds, setConfirmRemoveIds] = useState<string[] | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // Focus restoration, throttled thumbnail loader, & single-flight render coalescing refs!
  const lastFocusTriggerRef = useRef<HTMLElement | null>(null);
  const renderSeqRef = useRef<number>(0);
  const renderInFlightRef = useRef<boolean>(false);
  const queuedRenderRef = useRef<QueuedRenderJob | null>(null);
  const pendingThumbsRef = useRef<Set<string>>(new Set());
  const thumbFetchQueueRef = useRef<string[]>([]);
  const activeThumbFetchesRef = useRef<number>(0);
  const thumbUrlsRef = useRef<Record<string, string>>({});
  thumbUrlsRef.current = thumbUrls;
  const activePhotoIdRef = useRef<string | null>(null);
  activePhotoIdRef.current = activePhotoId;

  const pushToast = useCallback((message: string, tone: ToastItem["tone"] = "info") => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, message, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  const restoreFocus = useCallback(() => {
    const el = lastFocusTriggerRef.current;
    lastFocusTriggerRef.current = null;
    if (el && typeof el.focus === "function") {
      window.setTimeout(() => el.focus(), 0);
    }
  }, []);

  const activePhoto = useMemo(
    () => photos.find((p) => p.id === activePhotoId) ?? null,
    [photos, activePhotoId]
  );

  const activeMask = useMemo(
    () => recipe.masks.find((m) => m.id === activeMaskId) ?? null,
    [recipe.masks, activeMaskId]
  );

  const currentOverlayMaskId =
    activeToolTab === "masks" && showMaskOverlay ? activeMaskId : null;

  // Bounded concurrency thumbnail loader (max 3 simultaneous IPC calls — eliminates UI/RAM storm!)
  const pumpThumbQueue = useCallback(() => {
    const MAX_CONCURRENT_THUMBS = 3;
    while (activeThumbFetchesRef.current < MAX_CONCURRENT_THUMBS && thumbFetchQueueRef.current.length > 0) {
      const photoId = thumbFetchQueueRef.current.shift()!;
      if (pendingThumbsRef.current.has(photoId)) continue;
      pendingThumbsRef.current.add(photoId);
      activeThumbFetchesRef.current += 1;
      void backend
        .getThumbnailBlobUrl(photoId)
        .then((url) => {
          setThumbUrls((prev) => {
            const old = prev[photoId];
            if (old) URL.revokeObjectURL(old);
            return { ...prev, [photoId]: url };
          });
        })
        .catch(() => {
          // Missing original or pending generation
        })
        .finally(() => {
          pendingThumbsRef.current.delete(photoId);
          activeThumbFetchesRef.current -= 1;
          pumpThumbQueue();
        });
    }
  }, []);

  const loadThumbnail = useCallback(
    (photoId: string, force = false) => {
      if (!isTauriEnvironment()) return;
      if (!force && (thumbUrlsRef.current[photoId] || pendingThumbsRef.current.has(photoId))) return;
      if (!thumbFetchQueueRef.current.includes(photoId)) {
        thumbFetchQueueRef.current.push(photoId);
      }
      pumpThumbQueue();
    },
    [pumpThumbQueue]
  );

  const refreshCatalog = useCallback(
    async (nextFilter: PhotoFilter = filter) => {
      if (!isTauriEnvironment()) return;
      try {
        const [list, total, flds, prs, qst] = await Promise.all([
          backend.listPhotos(nextFilter),
          backend.getTotalPhotoCount(),
          backend.listFolders(),
          backend.listPresets(),
          backend.getThumbnailQueueStatus(),
        ]);
        setPhotos(list);
        setTotalPhotoCount(total);
        setFolders(flds);
        setPresets(prs);
        setThumbQueue(qst);

        if (list.length > 0) {
          setActivePhotoId((prev) =>
            prev && list.some((p) => p.id === prev) ? prev : list[0].id
          );
          setSelectedIds((prev) => {
            const valid = prev.filter((id) => list.some((p) => p.id === id));
            return valid.length > 0 ? valid : [list[0].id];
          });
        } else {
          setActivePhotoId(null);
          setSelectedIds([]);
          setFrame(null);
        }

        for (const p of list.slice(0, 60)) {
          if (!p.is_missing && !thumbUrlsRef.current[p.id]) {
            loadThumbnail(p.id);
          }
        }
      } catch (err) {
        pushToast(`Error al leer el catálogo: ${String(err)}`, "error");
      }
    },
    [filter, loadThumbnail, pushToast]
  );

  useEffect(() => {
    if (!isTauriEnvironment()) return;
    void refreshCatalog(filter);
    void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});

    const unlisteners: Array<() => void> = [];
    void backend.onThumbnailReady((photoId) => {
      loadThumbnail(photoId, true);
    }).then((u) => unlisteners.push(u));

    void backend.onThumbnailQueueStatus((status) => {
      setThumbQueue(status);
    }).then((u) => unlisteners.push(u));

    void backend.onFileDrop((paths) => {
      setIsDragOver(false);
      setDroppedPaths(paths);
      setShowImport(true);
    }).then((u) => unlisteners.push(u));

    return () => {
      for (const u of unlisteners) u();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    void refreshCatalog(filter);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filter]);

  useEffect(() => {
    if (!isTauriEnvironment()) return;
    let lastScreenX = window.screenX;
    let lastDpr = window.devicePixelRatio;
    const timer = window.setInterval(() => {
      if (Math.abs(window.screenX - lastScreenX) > 200 || window.devicePixelRatio !== lastDpr) {
        lastScreenX = window.screenX;
        lastDpr = window.devicePixelRatio;
        void backend.refreshMonitorProfile().catch(() => {});
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, []);

  // Single-Flight Render Coalescing Engine: keeps AT MOST 1 render in flight and immediately
  // coalesces rapid slider drags into the latest recipe -> ultra-smooth 60 FPS interaction!
  const zoomModeRef = useRef(zoomMode);
  zoomModeRef.current = zoomMode;
  const zoomScaleRef = useRef(zoomScale);
  zoomScaleRef.current = zoomScale;
  const useMonitorIccRef = useRef(useMonitorIcc);
  useMonitorIccRef.current = useMonitorIcc;

  const pumpRenderQueue = useCallback(async () => {
    if (!isTauriEnvironment() || renderInFlightRef.current) return;
    const job = queuedRenderRef.current;
    if (!job) return;
    queuedRenderRef.current = null;
    renderInFlightRef.current = true;
    const seq = ++renderSeqRef.current;
    setIsRendering(true);

    const isFullDetail =
      !job.reduced && (zoomModeRef.current === "100" || zoomScaleRef.current >= 0.85);
    // 960px during active drag (~2-4 ms on RTX 2050!) -> crisp 1600px on release (or full 1:1 at 100%)
    const maxLongEdge = job.reduced ? 960 : isFullDetail ? null : 1600;

    try {
      const rendered = await backend.renderPhotoBinary({
        photoId: job.photoId,
        recipe: job.recipe,
        requestSeq: seq,
        maxLongEdge,
        isReducedView: maxLongEdge !== null,
        showOriginal: false,
        useMonitorIcc: useMonitorIccRef.current,
        overlayMaskId: job.overlayMaskId,
      });

      if (seq === renderSeqRef.current && activePhotoIdRef.current === rendered.header.photo_id) {
        setFrame(rendered);
      }

      if (job.alsoOriginal) {
        const orig = await backend.renderPhotoBinary({
          photoId: job.photoId,
          recipe: job.recipe,
          requestSeq: seq,
          maxLongEdge,
          isReducedView: maxLongEdge !== null,
          showOriginal: true,
          useMonitorIcc: useMonitorIccRef.current,
          overlayMaskId: null,
        });
        if (seq === renderSeqRef.current && activePhotoIdRef.current === orig.header.photo_id) {
          setOriginalFrame(orig);
        }
      }
    } catch (err) {
      if (seq === renderSeqRef.current) {
        pushToast(`Error al revelar fotografía: ${String(err)}`, "error");
      }
    } finally {
      renderInFlightRef.current = false;
      if (queuedRenderRef.current) {
        void pumpRenderQueue();
      } else {
        setIsRendering(false);
      }
    }
  }, [pushToast]);

  const requestRender = useCallback(
    (
      photoId: string,
      targetRecipe: Recipe,
      opts: { reduced: boolean; alsoOriginal?: boolean; overlayMaskId?: string | null }
    ) => {
      const overlay =
        opts.overlayMaskId !== undefined ? opts.overlayMaskId : currentOverlayMaskId;
      queuedRenderRef.current = {
        photoId,
        recipe: targetRecipe,
        reduced: opts.reduced,
        alsoOriginal: Boolean(opts.alsoOriginal),
        overlayMaskId: overlay,
      };
      void pumpRenderQueue();
    },
    [currentOverlayMaskId, pumpRenderQueue]
  );

  // Load recipe + history + single fast render when active photo changes (lazy original!)
  useEffect(() => {
    if (!activePhoto || activePhoto.is_missing || !isTauriEnvironment()) {
      setFrame(null);
      setOriginalFrame(null);
      setHistory([]);
      setActiveMaskId(null);
      return;
    }
    let cancelled = false;
    setZoomMode("fit");
    setPan({ x: 0, y: 0 });
    setBeforeAfterMode("off");
    setOriginalFrame(null);
    setEyedropperActive(false);
    setObjectPickActive(false);
    setDetectedLayers([]);

    void (async () => {
      try {
        const [rec, hist] = await Promise.all([
          backend.getPhotoRecipe(activePhoto.id),
          backend.getPhotoHistory(activePhoto.id),
        ]);
        if (cancelled) return;
        setRecipe(rec);
        setHistory(hist);
        setActiveMaskId(rec.masks[0]?.id ?? null);
        requestRender(activePhoto.id, rec, {
          reduced: false,
          alsoOriginal: false,
          overlayMaskId: null,
        });

        // Pre-warm lightweight 1600px previews of immediate filmstrip neighbors in background!
        const idx = photos.findIndex((p) => p.id === activePhoto.id);
        if (idx >= 0) {
          const neighbors = [photos[idx + 1], photos[idx - 1], photos[idx + 2]]
            .filter((p): p is PhotoRecord => Boolean(p && !p.is_missing))
            .map((p) => p.id);
          if (neighbors.length > 0) {
            void backend.preloadPhotoPreviews(neighbors).catch(() => {});
          }
        }
      } catch (err) {
        if (!cancelled) pushToast(String(err), "error");
      }
    })();

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activePhoto?.id, activePhoto?.is_missing]);

  // Re-render when switching zoom mode, Monitor ICC, or Mask Overlay visibility
  useEffect(() => {
    if (!activePhoto || activePhoto.is_missing) return;
    requestRender(activePhoto.id, recipe, {
      reduced: false,
      alsoOriginal: beforeAfterMode !== "off",
      overlayMaskId: currentOverlayMaskId,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoomMode, useMonitorIcc, currentOverlayMaskId]);

  const handleSelectToolTab = (tab: DevelopToolTab) => {
    setActiveToolTab(tab);
    setCropModeActive(tab === "crop");
    if (tab !== "masks") {
      setObjectPickActive(false);
      setBrushConfig((c) => ({ ...c, active: false }));
    }
  };

  // Ultra-fast coalesced preview while dragging slider (zero SQLite churn!)
  const handlePreviewRecipe = useCallback(
    (next: Recipe) => {
      setRecipe(next);
      if (activePhoto && !activePhoto.is_missing) {
        requestRender(activePhoto.id, next, { reduced: true });
      }
    },
    [activePhoto, requestRender]
  );

  // Confirmed edit on slider release / button click (1 atomic SQLite step + crisp render!)
  const handleCommitRecipe = useCallback(
    async (next: Recipe, label: string) => {
      if (!activePhoto) return;
      setRecipe(next);
      requestRender(activePhoto.id, next, {
        reduced: false,
        alsoOriginal: beforeAfterMode !== "off",
      });
      setSaveState("saving");
      try {
        await backend.commitRecipe(activePhoto.id, next, label);
        const hist = await backend.getPhotoHistory(activePhoto.id);
        setHistory(hist);
        setSaveState("saved");
        if (!activePhoto.is_edited) {
          setPhotos((prev) =>
            prev.map((p) => (p.id === activePhoto.id ? { ...p, is_edited: true } : p))
          );
        }
      } catch (err) {
        setSaveState("error");
        pushToast(`Error al guardar cambios: ${String(err)}`, "error");
      }
    },
    [activePhoto, beforeAfterMode, pushToast, requestRender]
  );

  // ---- Auto Tone & Automatic Mask Detection (100% Local!) ----

  const handleAutoTone = async () => {
    if (!activePhoto) return;
    try {
      const light = await backend.computeAutoTone(activePhoto.id, recipe.geometry);
      const next: Recipe = { ...recipe, light };
      await handleCommitRecipe(next, "Ajuste automático de luz");
      pushToast("Equilibrio automático de luz aplicado.");
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const makeMaskId = () => `mask_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;

  const handleDetectAllLayers = async () => {
    if (!activePhoto) return;
    setDetectingMask(true);
    setDetectingStatus("Analizando capas (DETR + SAM + MODNet)…");
    try {
      const layers = await backend.detectAllAiLayers(activePhoto.id, 18);
      setDetectedLayers(layers);
      void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});
      if (layers.length === 0) {
        pushToast("No se detectaron capas diferenciadas; prueba «Seleccionar objeto IA» con clic o recuadro.", "warn");
      } else {
        pushToast(`IA local detectó ${layers.length} capas (${layers.map((l) => l.label).slice(0, 4).join(", ")}…). Haz clic en «+ Máscara» en cualquiera.`);
      }
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingMask(false);
      setDetectingStatus(null);
    }
  };

  const handleAddDetectedLayer = async (layer: DetectedLayer) => {
    if (!activePhoto) return;
    const newMask: MaskLayer = {
      id: makeMaskId(),
      name: layer.label,
      enabled: true,
      inverted: false,
      opacity: 1.0,
      photo_space: true,
      kind: {
        type: "auto_layer",
        category: layer.category,
        confidence: layer.confidence,
        refine_strokes: [],
        mask_width: layer.width,
        mask_height: layer.height,
        mask_alpha: layer.alpha,
      },
      adjustments: createDefaultMaskAdjustments(),
    };
    const next: Recipe = { ...recipe, masks: [...recipe.masks, newMask] };
    setActiveMaskId(newMask.id);
    setShowMaskOverlay(true);
    setObjectPickActive(false);
    await handleCommitRecipe(next, `Capa IA: ${layer.label}`);
  };

  const handleAddAllDetectedLayers = async () => {
    if (!activePhoto || detectedLayers.length === 0) return;
    const added: MaskLayer[] = detectedLayers.slice(0, 8).map((layer) => ({
      id: makeMaskId(),
      name: layer.label,
      enabled: true,
      inverted: false,
      opacity: 1.0,
      photo_space: true,
      kind: {
        type: "auto_layer",
        category: layer.category,
        confidence: layer.confidence,
        refine_strokes: [],
        mask_width: layer.width,
        mask_height: layer.height,
        mask_alpha: layer.alpha,
      },
      adjustments: createDefaultMaskAdjustments(),
    }));
    const next: Recipe = { ...recipe, masks: [...recipe.masks, ...added] };
    setActiveMaskId(added[0]?.id ?? null);
    setShowMaskOverlay(true);
    setObjectPickActive(false);
    await handleCommitRecipe(next, `Añadir ${added.length} capas IA`);
    pushToast(`Se añadieron ${added.length} capas detectadas listas para editar por separado.`);
  };

  const handleCreateAutoPerson = async () => {
    if (!activePhoto) return;
    setDetectingMask(true);
    setDetectingStatus("Detectando persona (IA)…");
    try {
      const det = await backend.detectMaskPerson(activePhoto.id, 52, 20);
      void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});
      const activePx = det.alpha.reduce((acc, v) => acc + (v > 100 ? 1 : 0), 0);
      if (det.alpha.length === 0 || activePx / det.alpha.length < 0.002) {
        pushToast(
          "No se detectó ninguna persona en esta fotografía. Prueba con «Sujeto» o «Seleccionar objeto IA».",
          "info"
        );
        return;
      }
      const newMask: MaskLayer = {
        id: makeMaskId(),
        name: `Persona ${recipe.masks.length + 1}`,
        enabled: true,
        inverted: false,
        opacity: 1.0,
        photo_space: true,
        kind: {
          type: "auto_person",
          sensitivity: 52,
          feather: 20,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        },
        adjustments: createDefaultMaskAdjustments(),
      };
      const next: Recipe = { ...recipe, masks: [...recipe.masks, newMask] };
      setActiveMaskId(newMask.id);
      setShowMaskOverlay(true);
      setObjectPickActive(false);
      await handleCommitRecipe(next, "Máscara IA: Persona");
      pushToast("Persona detectada con recorte fino de cabello. La máscara gira automáticamente con la foto.");
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingMask(false);
      setDetectingStatus(null);
    }
  };

  const handleCreateAutoSubject = async () => {
    if (!activePhoto) return;
    setDetectingMask(true);
    setDetectingStatus("Detectando sujeto (IA)…");
    try {
      const det = await backend.detectMaskSubject(activePhoto.id, 54, 22);
      void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});
      const newMask: MaskLayer = {
        id: makeMaskId(),
        name: `Sujeto ${recipe.masks.length + 1}`,
        enabled: true,
        inverted: false,
        opacity: 1.0,
        photo_space: true,
        kind: {
          type: "auto_subject",
          sensitivity: 54,
          feather: 22,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        },
        adjustments: createDefaultMaskAdjustments(),
      };
      const next: Recipe = { ...recipe, masks: [...recipe.masks, newMask] };
      setActiveMaskId(newMask.id);
      setShowMaskOverlay(true);
      setObjectPickActive(false);
      await handleCommitRecipe(next, "Máscara automática: Sujeto");
      pushToast("Sujeto detectado automáticamente. Invierte la máscara para editar el fondo.");
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingMask(false);
      setDetectingStatus(null);
    }
  };

  const handleCreateAutoSky = async () => {
    if (!activePhoto) return;
    setDetectingMask(true);
    setDetectingStatus("Detectando cielo (IA)…");
    try {
      const det = await backend.detectMaskSky(activePhoto.id, 52, 24);
      const newMask: MaskLayer = {
        id: makeMaskId(),
        name: `Cielo ${recipe.masks.length + 1}`,
        enabled: true,
        inverted: false,
        opacity: 1.0,
        photo_space: true,
        kind: {
          type: "auto_sky",
          sensitivity: 52,
          feather: 24,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        },
        adjustments: createDefaultMaskAdjustments(),
      };
      const next: Recipe = { ...recipe, masks: [...recipe.masks, newMask] };
      setActiveMaskId(newMask.id);
      setShowMaskOverlay(true);
      setObjectPickActive(false);
      await handleCommitRecipe(next, "Máscara automática: Cielo");
      pushToast("Cielo detectado automáticamente.");
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingMask(false);
      setDetectingStatus(null);
    }
  };

  const handleDetectObjectBox = async (
    seedX: number,
    seedY: number,
    boxW: number,
    boxH: number
  ) => {
    if (!activePhoto) return;
    setDetectingMask(true);
    setDetectingStatus("Segmentando objeto (MobileSAM)…");
    setObjectPickActive(false);
    try {
      const det = await backend.detectMaskObject(
        activePhoto.id,
        seedX,
        seedY,
        boxW,
        boxH,
        52,
        18
      );
      void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});
      const newMask: MaskLayer = {
        id: makeMaskId(),
        name: `Objeto IA ${recipe.masks.length + 1}`,
        enabled: true,
        inverted: false,
        opacity: 1.0,
        photo_space: true,
        kind: {
          type: "auto_object",
          seed_x: Number(seedX.toFixed(4)),
          seed_y: Number(seedY.toFixed(4)),
          box_w: Number(boxW.toFixed(4)),
          box_h: Number(boxH.toFixed(4)),
          sensitivity: 52,
          feather: 18,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        },
        adjustments: createDefaultMaskAdjustments(),
      };
      const next: Recipe = { ...recipe, masks: [...recipe.masks, newMask] };
      setActiveMaskId(newMask.id);
      setShowMaskOverlay(true);
      await handleCommitRecipe(next, "Máscara IA (SAM): Objeto");
      pushToast("Objeto segmentado con MobileSAM. Puedes afinar detalles con «Añadir/Restar pincel».");
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingMask(false);
      setDetectingStatus(null);
    }
  };

  const handleRedetectMask = async (
    mask: MaskLayer,
    sensitivity: number,
    feather: number
  ) => {
    if (!activePhoto) return;
    setDetectingMask(true);
    setDetectingStatus("Recalculando máscara IA…");
    try {
      let det;
      if (mask.kind.type === "auto_person") {
        det = await backend.detectMaskPerson(activePhoto.id, sensitivity, feather);
      } else if (mask.kind.type === "auto_subject") {
        det = await backend.detectMaskSubject(activePhoto.id, sensitivity, feather);
      } else if (mask.kind.type === "auto_sky") {
        det = await backend.detectMaskSky(activePhoto.id, sensitivity, feather);
      } else if (mask.kind.type === "auto_object") {
        det = await backend.detectMaskObject(
          activePhoto.id,
          mask.kind.seed_x,
          mask.kind.seed_y,
          mask.kind.box_w,
          mask.kind.box_h,
          sensitivity,
          feather
        );
      } else {
        return;
      }

      const updated: MaskLayer = {
        ...mask,
        photo_space: true,
        kind: {
          ...mask.kind,
          sensitivity,
          feather,
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        },
      };
      const next: Recipe = {
        ...recipe,
        masks: recipe.masks.map((m) => (m.id === mask.id ? updated : m)),
      };
      await handleCommitRecipe(next, `Refinar detección (${mask.name})`);
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingMask(false);
      setDetectingStatus(null);
    }
  };

  const handleCreateParametricMask = async (
    kindType: "radial" | "linear" | "brush" | "luminance"
  ) => {
    if (!activePhoto) return;
    const id = makeMaskId();
    const num = recipe.masks.length + 1;
    let newMask: MaskLayer;
    if (kindType === "radial") {
      newMask = {
        id,
        name: `Degradado radial ${num}`,
        enabled: true,
        inverted: false,
        opacity: 1,
        photo_space: true,
        kind: { type: "radial", cx: 0.5, cy: 0.5, rx: 0.28, ry: 0.28, rotation_deg: 0, feather: 50 },
        adjustments: createDefaultMaskAdjustments(),
      };
    } else if (kindType === "linear") {
      newMask = {
        id,
        name: `Degradado lineal ${num}`,
        enabled: true,
        inverted: false,
        opacity: 1,
        photo_space: true,
        kind: { type: "linear", x0: 0.5, y0: 0.12, x1: 0.5, y1: 0.62 },
        adjustments: createDefaultMaskAdjustments(),
      };
    } else if (kindType === "brush") {
      newMask = {
        id,
        name: `Pincel ${num}`,
        enabled: true,
        inverted: false,
        opacity: 1,
        photo_space: true,
        kind: { type: "brush", strokes: [] },
        adjustments: createDefaultMaskAdjustments(),
      };
      setBrushConfig((c) => ({ ...c, active: true, erase: false }));
    } else {
      newMask = {
        id,
        name: `Luminancia ${num}`,
        enabled: true,
        inverted: false,
        opacity: 1,
        photo_space: true,
        kind: { type: "luminance_range", min_luma: 0.55, max_luma: 1.0, feather: 0.12 },
        adjustments: createDefaultMaskAdjustments(),
      };
    }
    const next: Recipe = { ...recipe, masks: [...recipe.masks, newMask] };
    setActiveMaskId(id);
    setShowMaskOverlay(true);
    setObjectPickActive(false);
    await handleCommitRecipe(next, `Crear ${newMask.name}`);
  };

  const handleAppendBrushStroke = (stroke: BrushStroke) => {
    if (!activeMask) return;
    let updated: MaskLayer = activeMask;
    if (activeMask.kind.type === "brush") {
      updated = {
        ...activeMask,
        kind: { ...activeMask.kind, strokes: [...activeMask.kind.strokes, stroke] },
      };
    } else if (
      activeMask.kind.type === "auto_person" ||
      activeMask.kind.type === "auto_subject" ||
      activeMask.kind.type === "auto_sky" ||
      activeMask.kind.type === "auto_object" ||
      activeMask.kind.type === "auto_layer"
    ) {
      updated = {
        ...activeMask,
        kind: {
          ...activeMask.kind,
          refine_strokes: [...activeMask.kind.refine_strokes, stroke],
        },
      };
    } else {
      return;
    }
    const next: Recipe = {
      ...recipe,
      masks: recipe.masks.map((m) => (m.id === activeMask.id ? updated : m)),
    };
    void handleCommitRecipe(
      next,
      stroke.erase ? `Borrar en ${activeMask.name}` : `Pintar en ${activeMask.name}`
    );
  };

  const handleUndo = useCallback(async () => {
    if (!activePhoto) return;
    setSaveState("saving");
    try {
      const rev = await backend.undoPhoto(activePhoto.id);
      if (rev) {
        setRecipe(rev.recipe);
        setHistory(await backend.getPhotoHistory(activePhoto.id));
        requestRender(activePhoto.id, rev.recipe, { reduced: false });
      }
      setSaveState("saved");
    } catch (err) {
      setSaveState("error");
      pushToast(String(err), "error");
    }
  }, [activePhoto, pushToast, requestRender]);

  const handleRedo = useCallback(async () => {
    if (!activePhoto) return;
    setSaveState("saving");
    try {
      const rev = await backend.redoPhoto(activePhoto.id);
      if (rev) {
        setRecipe(rev.recipe);
        setHistory(await backend.getPhotoHistory(activePhoto.id));
        requestRender(activePhoto.id, rev.recipe, { reduced: false });
      }
      setSaveState("saved");
    } catch (err) {
      setSaveState("error");
      pushToast(String(err), "error");
    }
  }, [activePhoto, pushToast, requestRender]);

  const handleSelectRevision = useCallback(
    async (revId: string) => {
      if (!activePhoto) return;
      setSaveState("saving");
      try {
        const rev = await backend.selectRevision(activePhoto.id, revId);
        setRecipe(rev.recipe);
        setHistory(await backend.getPhotoHistory(activePhoto.id));
        setSaveState("saved");
        requestRender(activePhoto.id, rev.recipe, { reduced: false });
      } catch (err) {
        setSaveState("error");
        pushToast(String(err), "error");
      }
    },
    [activePhoto, pushToast, requestRender]
  );

  const handleSelectPhoto = useCallback(
    (photo: PhotoRecord, multi: boolean, range: boolean) => {
      setActivePhotoId(photo.id);
      if (range && activePhotoId) {
        const idxA = photos.findIndex((p) => p.id === activePhotoId);
        const idxB = photos.findIndex((p) => p.id === photo.id);
        if (idxA !== -1 && idxB !== -1) {
          const [start, end] = idxA < idxB ? [idxA, idxB] : [idxB, idxA];
          setSelectedIds(photos.slice(start, end + 1).map((p) => p.id));
          return;
        }
      }
      if (multi) {
        setSelectedIds((prev) =>
          prev.includes(photo.id)
            ? prev.length > 1
              ? prev.filter((id) => id !== photo.id)
              : prev
            : [...prev, photo.id]
        );
      } else {
        setSelectedIds([photo.id]);
      }
    },
    [activePhotoId, photos]
  );

  const handleSetStars = useCallback(
    async (photoId: string, stars: number) => {
      try {
        await backend.setPhotoStars(photoId, stars);
        setPhotos((prev) => prev.map((p) => (p.id === photoId ? { ...p, stars } : p)));
      } catch (err) {
        pushToast(String(err), "error");
      }
    },
    [pushToast]
  );

  const handleToggleFavorite = useCallback(
    async (photoId: string, favorite: boolean) => {
      try {
        await backend.setPhotoFavorite(photoId, favorite);
        setPhotos((prev) =>
          prev.map((p) => (p.id === photoId ? { ...p, is_favorite: favorite } : p))
        );
      } catch (err) {
        pushToast(String(err), "error");
      }
    },
    [pushToast]
  );

  const handleSampleEyedropper = useCallback(
    async (normX: number, normY: number) => {
      if (!activePhoto) return;
      try {
        const [temp, tint] = await backend.sampleWbEyedropper(
          activePhoto.id,
          recipe,
          normX,
          normY
        );
        const next: Recipe = {
          ...recipe,
          white_balance: {
            mode: activePhoto.is_raw ? "custom" : "relative",
            temperature: Number(temp.toFixed(1)),
            tint: Number(tint.toFixed(1)),
          },
        };
        setEyedropperActive(false);
        await handleCommitRecipe(next, "Balance con cuentagotas gris");
      } catch (err) {
        pushToast(String(err), "warn");
      }
    },
    [activePhoto, handleCommitRecipe, pushToast, recipe]
  );

  const handleCreatePreset = async (name: string, groups: AdjustmentGroup[]) => {
    const partial: PresetRecord["groups"] = {};
    for (const g of groups) {
      if (g === "light") partial.light = recipe.light;
      if (g === "white_balance") partial.white_balance = recipe.white_balance;
      if (g === "color") partial.color = recipe.color;
      if (g === "presence") partial.presence = recipe.presence;
      if (g === "hsl") partial.hsl = recipe.hsl;
      if (g === "calibration") partial.calibration = recipe.calibration;
      if (g === "color_grading") partial.color_grading = recipe.color_grading;
      if (g === "curves") partial.curves = recipe.curves;
      if (g === "detail") partial.detail = recipe.detail;
      if (g === "geometry") partial.geometry = recipe.geometry;
      if (g === "masks") partial.masks = recipe.masks;
    }
    try {
      await backend.savePreset({
        schema_version: 1,
        engine_version: 1,
        name,
        groups: partial,
      });
      setPresets(await backend.listPresets());
      pushToast(`Ajuste «${name}» guardado.`);
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const handleApplyPreset = async (preset: PresetRecord) => {
    if (!activePhoto) return;
    const next: Recipe = {
      ...recipe,
      light: preset.groups.light ?? recipe.light,
      white_balance: preset.groups.white_balance ?? recipe.white_balance,
      color: preset.groups.color ?? recipe.color,
      presence: preset.groups.presence ?? recipe.presence,
      hsl: preset.groups.hsl ?? recipe.hsl,
      calibration: preset.groups.calibration ?? recipe.calibration,
      color_grading: preset.groups.color_grading ?? recipe.color_grading,
      curves: preset.groups.curves ?? recipe.curves,
      detail: preset.groups.detail ?? recipe.detail,
      geometry: preset.groups.geometry ?? recipe.geometry,
      masks: preset.groups.masks ?? recipe.masks,
    };
    await handleCommitRecipe(next, `Ajuste: ${preset.name}`);
  };

  const handleImportPreset = async () => {
    const path = await backend.pickPresetImportFile();
    if (!path) return;
    try {
      const saved = await backend.readPresetFileAndImport(path);
      setPresets(await backend.listPresets());
      pushToast(`Ajuste «${saved.name}» importado.`);
    } catch (err) {
      pushToast(`Ajuste rechazado sin alterar la sesión: ${String(err)}`, "error");
    }
  };

  const handleExportPreset = async (preset: PresetRecord) => {
    const dest = await backend.pickPresetSaveFile(preset.name);
    if (!dest) return;
    try {
      await backend.writePresetToFile(preset.id, dest);
      pushToast(`Ajuste «${preset.name}» exportado en JSON.`);
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const handleDeletePreset = async (preset: PresetRecord) => {
    try {
      await backend.deletePreset(preset.id);
      setPresets(await backend.listPresets());
      pushToast(`Ajuste «${preset.name}» eliminado.`);
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const handleConfirmBatchSync = async (groups: AdjustmentGroup[]) => {
    if (!activePhoto) return;
    const targets = selectedIds.length > 0 ? selectedIds : [activePhoto.id];
    setShowBatchSync(false);
    restoreFocus();
    setSaveState("saving");
    try {
      const res = await backend.applyGroupsBatch(
        recipe,
        groups,
        targets,
        `Sincronización (${groups.length} grupos)`
      );
      setLastBatchOp(res);
      setSaveState("saved");
      await refreshCatalog(filter);
      pushToast(`Ajustes aplicados atómicamente a ${res.affected_photo_ids.length} fotos.`);
    } catch (err) {
      setSaveState("error");
      pushToast(String(err), "error");
    }
  };

  const handleRevertLastBatch = async () => {
    if (!lastBatchOp) return;
    setSaveState("saving");
    try {
      const ids = await backend.revertBatchOperation(lastBatchOp.batch_op_id);
      setLastBatchOp(null);
      setSaveState("saved");
      await refreshCatalog(filter);
      if (activePhoto) {
        const rec = await backend.getPhotoRecipe(activePhoto.id);
        setRecipe(rec);
        setHistory(await backend.getPhotoHistory(activePhoto.id));
        requestRender(activePhoto.id, rec, { reduced: false });
      }
      pushToast(`Lote revertido en un paso (${ids.length} fotos restauradas).`);
    } catch (err) {
      setSaveState("error");
      pushToast(String(err), "error");
    }
  };

  // Global Keyboard Navigation & Shortcuts
  useEffect(() => {
    const anyModalOpen =
      showImport ||
      showExport ||
      showBatchSync ||
      showPreferences ||
      relinkTarget !== null ||
      confirmRemoveIds !== null;

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inEditable =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement;

      if (e.ctrlKey && e.key.toLowerCase() === "i" && !anyModalOpen) {
        e.preventDefault();
        lastFocusTriggerRef.current = document.activeElement as HTMLElement | null;
        setShowImport(true);
        return;
      }
      if (e.ctrlKey && e.key.toLowerCase() === "e" && !anyModalOpen && photos.length > 0) {
        e.preventDefault();
        lastFocusTriggerRef.current = document.activeElement as HTMLElement | null;
        setShowExport(true);
        return;
      }
      if (e.ctrlKey && e.key.toLowerCase() === "z" && !inEditable && !anyModalOpen) {
        e.preventDefault();
        if (e.shiftKey) void handleRedo();
        else void handleUndo();
        return;
      }
      if (e.ctrlKey && e.key.toLowerCase() === "y" && !inEditable && !anyModalOpen) {
        e.preventDefault();
        void handleRedo();
        return;
      }

      if (anyModalOpen || inEditable) return;

      if (e.key === "\\" && activePhoto) {
        e.preventDefault();
        if (beforeAfterMode !== "hold") {
          setBeforeAfterMode("hold");
          if (!originalFrame) {
            requestRender(activePhoto.id, recipe, { reduced: false, alsoOriginal: true });
          }
        }
        return;
      }

      if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && photos.length > 0) {
        e.preventDefault();
        const curIdx = photos.findIndex((p) => p.id === activePhotoId);
        const delta = e.key === "ArrowRight" ? 1 : -1;
        const nextIdx =
          curIdx === -1 ? 0 : (curIdx + delta + photos.length) % photos.length;
        const nextPhoto = photos[nextIdx];
        setActivePhotoId(nextPhoto.id);
        setSelectedIds([nextPhoto.id]);
        return;
      }

      if (activePhoto && ["0", "1", "2", "3", "4", "5"].includes(e.key)) {
        e.preventDefault();
        void handleSetStars(activePhoto.id, Number(e.key));
        return;
      }
      if (activePhoto && (e.key.toLowerCase() === "f" || e.key.toLowerCase() === "p")) {
        e.preventDefault();
        void handleToggleFavorite(activePhoto.id, !activePhoto.is_favorite);
        return;
      }
      if (e.key.toLowerCase() === "z" && activePhoto) {
        e.preventDefault();
        setZoomMode((m) => (m === "100" ? "fit" : "100"));
        setZoomScale(1.0);
        setPan({ x: 0, y: 0 });
        return;
      }

      if (e.key === "F6") {
        e.preventDefault();
        setPanels((p) => ({ ...p, bottom: !p.bottom }));
      } else if (e.key === "F7") {
        e.preventDefault();
        setPanels((p) => ({ ...p, left: !p.left }));
      } else if (e.key === "F8") {
        e.preventDefault();
        setPanels((p) => ({ ...p, right: !p.right }));
      } else if (e.key.toLowerCase() === "g") {
        setActiveModule("library");
      } else if (e.key.toLowerCase() === "d") {
        setActiveModule("develop");
      } else if (e.key.toLowerCase() === "m" && activePhoto) {
        setActiveModule("develop");
        setActiveToolTab((t) => (t === "masks" ? "edit" : "masks"));
      } else if (e.key.toLowerCase() === "o" && activeToolTab === "masks") {
        setShowMaskOverlay((v) => !v);
      } else if (e.key.toLowerCase() === "w" && activePhoto) {
        setEyedropperActive((v) => !v);
      } else if (e.key.toLowerCase() === "r" && activePhoto) {
        const nextCrop = !cropModeActive;
        setCropModeActive(nextCrop);
        setActiveToolTab(nextCrop ? "crop" : "edit");
      } else if (e.key.toLowerCase() === "j") {
        setShowClippingOverlay((v) => !v);
      } else if (e.key === "Escape") {
        setEyedropperActive(false);
        setCropModeActive(false);
        setObjectPickActive(false);
        setBrushConfig((c) => ({ ...c, active: false }));
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "\\" && beforeAfterMode === "hold") {
        setBeforeAfterMode("off");
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [
    activePhoto,
    activePhotoId,
    activeToolTab,
    beforeAfterMode,
    confirmRemoveIds,
    cropModeActive,
    handleRedo,
    handleSetStars,
    handleToggleFavorite,
    handleUndo,
    originalFrame,
    photos,
    recipe,
    relinkTarget,
    requestRender,
    showBatchSync,
    showExport,
    showImport,
    showPreferences,
  ]);

  const exportTargetPhotos = useMemo(() => {
    const sel = photos.filter((p) => selectedIds.includes(p.id));
    if (sel.length > 0) return sel;
    return activePhoto ? [activePhoto] : [];
  }, [photos, selectedIds, activePhoto]);

  const handleImported = async (rep: ImportReport) => {
    await refreshCatalog(filter);
    if (rep.added_ids.length > 0) {
      setActivePhotoId(rep.added_ids[0]);
      setSelectedIds([rep.added_ids[0]]);
    }
  };

  return (
    <div
      className="ml-shell"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragOver(false);
      }}
    >
      <TopBar
        activeModule={activeModule}
        onSelectModule={setActiveModule}
        onOpenImport={(el) => {
          lastFocusTriggerRef.current = el;
          setDroppedPaths(null);
          setShowImport(true);
        }}
        onOpenExport={(el) => {
          lastFocusTriggerRef.current = el;
          setShowExport(true);
        }}
        onOpenPreferences={(el) => {
          lastFocusTriggerRef.current = el;
          setShowPreferences(true);
        }}
        beforeAfterMode={beforeAfterMode}
        onToggleBeforeAfter={() => {
          if (!activePhoto) return;
          const next = beforeAfterMode === "off" ? "split" : "off";
          setBeforeAfterMode(next);
          if (next === "split" && !originalFrame) {
            requestRender(activePhoto.id, recipe, { reduced: false, alsoOriginal: true });
          }
        }}
        saveState={saveState}
        hasActivePhoto={activePhoto !== null}
        selectedCount={exportTargetPhotos.length}
        thumbQueue={thumbQueue}
        onCancelThumbQueue={() => void backend.cancelThumbnailQueue().then(setThumbQueue)}
        onResumeThumbQueue={() => void backend.resumeThumbnailQueue().then(setThumbQueue)}
      />

      <main className="ml-workspace">
        {panels.left && (
          <LeftPanel
            activePhoto={activePhoto}
            activeThumbUrl={activePhoto ? thumbUrls[activePhoto.id] ?? null : null}
            zoomMode={zoomMode}
            zoomPercent={zoomMode === "100" ? 100 : zoomScale * 100}
            onSetZoomFit={() => {
              setZoomMode("fit");
              setPan({ x: 0, y: 0 });
            }}
            onSetZoom100={() => {
              setZoomMode("100");
              setZoomScale(1.0);
              setPan({ x: 0, y: 0 });
            }}
            lastRenderInfo={
              frame
                ? { usedGpu: frame.header.used_gpu, elapsedMs: frame.header.elapsed_ms }
                : null
            }
            folders={folders}
            totalPhotoCount={totalPhotoCount}
            filteredCount={photos.length}
            filter={filter}
            onChangeFilter={setFilter}
            presets={presets}
            onCreatePreset={handleCreatePreset}
            onApplyPreset={handleApplyPreset}
            onImportPreset={handleImportPreset}
            onExportPreset={handleExportPreset}
            onDeletePreset={handleDeletePreset}
            history={history}
            onUndo={handleUndo}
            onRedo={handleRedo}
            onSelectRevision={handleSelectRevision}
            lastBatchOp={lastBatchOp}
            onRevertLastBatch={handleRevertLastBatch}
          />
        )}

        <div className="ml-center">
          {activeModule === "library" ? (
            <LibraryGrid
              photos={photos}
              totalPhotoCount={totalPhotoCount}
              selectedIds={selectedIds}
              activePhotoId={activePhotoId}
              thumbUrls={thumbUrls}
              onSelectPhoto={handleSelectPhoto}
              onOpenInDevelop={(photo) => {
                setActivePhotoId(photo.id);
                setActiveModule("develop");
              }}
              onSelectAll={() => setSelectedIds(photos.map((p) => p.id))}
              onSetStars={handleSetStars}
              onToggleFavorite={handleToggleFavorite}
              onOpenRelink={(photo) => setRelinkTarget(photo)}
              onRequestRemove={(ids, trigger) => {
                lastFocusTriggerRef.current = trigger;
                setConfirmRemoveIds(ids);
              }}
              onOpenBatchSync={(trigger) => {
                lastFocusTriggerRef.current = trigger;
                setShowBatchSync(true);
              }}
              onOpenExport={(trigger) => {
                lastFocusTriggerRef.current = trigger;
                setShowExport(true);
              }}
              onOpenImport={(trigger) => {
                lastFocusTriggerRef.current = trigger;
                setDroppedPaths(null);
                setShowImport(true);
              }}
            />
          ) : (
            <ViewportCanvas
              activePhoto={activePhoto}
              recipe={recipe}
              frame={frame}
              originalFrame={originalFrame}
              isLoading={isRendering}
              beforeAfterMode={beforeAfterMode}
              showClippingOverlay={showClippingOverlay}
              eyedropperActive={eyedropperActive}
              cropModeActive={cropModeActive}
              masksTabActive={activeToolTab === "masks"}
              activeMask={activeMask}
              objectPickActive={objectPickActive}
              brushConfig={brushConfig}
              zoomMode={zoomMode}
              zoomScale={zoomScale}
              pan={pan}
              onZoomChange={(mode, scale, nextPan) => {
                setZoomMode(mode);
                setZoomScale(scale);
                setPan(nextPan);
              }}
              onSampleEyedropper={handleSampleEyedropper}
              onCommitCrop={(crop) => {
                const next: Recipe = {
                  ...recipe,
                  geometry: { ...recipe.geometry, crop },
                };
                void handleCommitRecipe(next, "Recorte");
              }}
              onDetectObjectBox={handleDetectObjectBox}
              onUpdateActiveMaskPreview={(nextMask) => {
                handlePreviewRecipe({
                  ...recipe,
                  masks: recipe.masks.map((m) => (m.id === nextMask.id ? nextMask : m)),
                });
              }}
              onCommitActiveMask={(nextMask, lbl) => {
                void handleCommitRecipe(
                  {
                    ...recipe,
                    masks: recipe.masks.map((m) => (m.id === nextMask.id ? nextMask : m)),
                  },
                  lbl
                );
              }}
              onAppendBrushStroke={handleAppendBrushStroke}
              onToggleCropMode={() => {
                const next = !cropModeActive;
                setCropModeActive(next);
                setActiveToolTab(next ? "crop" : "edit");
              }}
              onToggleMasksTab={() => handleSelectToolTab(activeToolTab === "masks" ? "edit" : "masks")}
              onToggleEyedropper={() => setEyedropperActive((v) => !v)}
              onRotate90={() => {
                const next: Recipe = {
                  ...recipe,
                  geometry: {
                    ...recipe.geometry,
                    rotate_90_steps: (recipe.geometry.rotate_90_steps + 1) % 4,
                  },
                };
                void handleCommitRecipe(next, "Girar 90° horario");
              }}
              onSetStars={(s) => activePhoto && void handleSetStars(activePhoto.id, s)}
              onToggleFavorite={() =>
                activePhoto && void handleToggleFavorite(activePhoto.id, !activePhoto.is_favorite)
              }
              onOpenRelink={(p) => setRelinkTarget(p)}
              onOpenBatchSync={(trigger) => {
                lastFocusTriggerRef.current = trigger;
                setShowBatchSync(true);
              }}
              selectedCount={selectedIds.length}
              panels={panels}
              onTogglePanel={(which) => setPanels((p) => ({ ...p, [which]: !p[which] }))}
            />
          )}
        </div>

        {panels.right && (
          <RightPanel
            activePhoto={activePhoto}
            recipe={recipe}
            histogram={frame?.header.histogram ?? null}
            activeToolTab={activeToolTab}
            onSelectToolTab={handleSelectToolTab}
            showClippingOverlay={showClippingOverlay}
            onToggleClippingOverlay={() => setShowClippingOverlay((v) => !v)}
            eyedropperActive={eyedropperActive}
            onToggleEyedropper={() => setEyedropperActive((v) => !v)}
            cropModeActive={cropModeActive}
            onToggleCropMode={() => setCropModeActive((v) => !v)}
            onInspect100={() => {
              setActiveModule("develop");
              setZoomMode("100");
              setZoomScale(1.0);
              setPan({ x: 0, y: 0 });
            }}
            onAutoTone={handleAutoTone}
            onPreviewRecipe={handlePreviewRecipe}
            onCommitRecipe={handleCommitRecipe}
            activeMaskId={activeMaskId}
            showMaskOverlay={showMaskOverlay}
            detectingMask={detectingMask}
            detectingStatus={detectingStatus}
            detectedLayers={detectedLayers}
            aiStatus={aiStatus}
            objectPickActive={objectPickActive}
            brushConfig={brushConfig}
            onSelectMask={setActiveMaskId}
            onToggleMaskOverlay={() => setShowMaskOverlay((v) => !v)}
            onDetectAllLayers={handleDetectAllLayers}
            onAddDetectedLayer={handleAddDetectedLayer}
            onAddAllDetectedLayers={handleAddAllDetectedLayers}
            onCreateAutoPerson={handleCreateAutoPerson}
            onCreateAutoSubject={handleCreateAutoSubject}
            onCreateAutoSky={handleCreateAutoSky}
            onToggleObjectPick={() => {
              setObjectPickActive((v) => !v);
              setBrushConfig((c) => ({ ...c, active: false }));
            }}
            onCreateRadial={() => void handleCreateParametricMask("radial")}
            onCreateLinear={() => void handleCreateParametricMask("linear")}
            onCreateBrush={() => void handleCreateParametricMask("brush")}
            onCreateLuminance={() => void handleCreateParametricMask("luminance")}
            onRedetectMask={handleRedetectMask}
            onChangeBrushConfig={(cfg) => {
              setBrushConfig(cfg);
              if (cfg.active) setObjectPickActive(false);
            }}
          />
        )}
      </main>

      {panels.bottom && (
        <Filmstrip
          photos={photos}
          totalPhotoCount={totalPhotoCount}
          activePhotoId={activePhotoId}
          selectedIds={selectedIds}
          thumbUrls={thumbUrls}
          filter={filter}
          onChangeFilter={setFilter}
          onSelectPhoto={handleSelectPhoto}
        />
      )}

      {isDragOver && (
        <div className="ml-drop-overlay">
          <div style={{ textAlign: "center" }}>
            <Upload size={44} color="var(--accent)" />
            <div style={{ fontSize: 18, fontWeight: 600, marginTop: 8 }}>
              Suelta archivos o carpetas para importar en MaraLens
            </div>
          </div>
        </div>
      )}

      {showImport && (
        <ImportDialog
          initialDroppedPaths={droppedPaths}
          onClose={() => {
            setShowImport(false);
            setDroppedPaths(null);
            restoreFocus();
          }}
          onImported={handleImported}
        />
      )}

      {showExport && (
        <ExportDialog
          photos={exportTargetPhotos}
          onClose={() => {
            setShowExport(false);
            restoreFocus();
          }}
        />
      )}

      {showBatchSync && activePhoto && (
        <BatchSyncDialog
          sourcePhoto={activePhoto}
          targetPhotos={exportTargetPhotos}
          onClose={() => {
            setShowBatchSync(false);
            restoreFocus();
          }}
          onConfirmSync={handleConfirmBatchSync}
        />
      )}

      {relinkTarget && (
        <RelinkDialog
          photo={relinkTarget}
          onClose={() => {
            setRelinkTarget(null);
            restoreFocus();
          }}
          onRelinked={async (updated) => {
            setRelinkTarget(null);
            restoreFocus();
            await refreshCatalog(filter);
            void loadThumbnail(updated.id);
            pushToast(`Original «${updated.file_name}» vinculado conservando ajustes y estrellas.`);
          }}
        />
      )}

      {showPreferences && (
        <PreferencesDialog
          useMonitorIcc={useMonitorIcc}
          onToggleMonitorIcc={setUseMonitorIcc}
          onEngineUpdated={() => {
            if (activePhoto && !activePhoto.is_missing) {
              requestRender(activePhoto.id, recipe, { reduced: false });
            }
          }}
          onCachePurged={() => {
            setThumbUrls({});
            void refreshCatalog(filter);
          }}
          onClose={() => {
            setShowPreferences(false);
            restoreFocus();
          }}
        />
      )}

      {confirmRemoveIds && (
        <ConfirmDialog
          title="Quitar del catálogo de MaraLens"
          message={`¿Quitar ${confirmRemoveIds.length} fotografía${confirmRemoveIds.length === 1 ? "" : "s"} del catálogo? Desaparecerán de la biblioteca, pero los archivos originales en disco permanecerán intactos byte a byte (RF07).`}
          confirmLabel="Quitar del catálogo"
          danger
          onCancel={() => {
            setConfirmRemoveIds(null);
            restoreFocus();
          }}
          onConfirm={async () => {
            const ids = confirmRemoveIds;
            setConfirmRemoveIds(null);
            restoreFocus();
            try {
              await backend.removePhotos(ids);
              await refreshCatalog(filter);
              pushToast(`${ids.length} elemento(s) quitados del catálogo. Originales intactos.`);
            } catch (err) {
              pushToast(String(err), "error");
            }
          }}
        />
      )}

      <div className="ml-toast-container" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`ml-toast ${t.tone}`}>
            {t.message}
          </div>
        ))}
      </div>
    </div>
  );
};

export default App;
