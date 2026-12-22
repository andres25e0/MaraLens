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
  MAX_MASKS,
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
  type DetectedMaskResponse,
  type DevelopToolTab,
  type FolderSummary,
  type ImportReport,
  type MaskKind,
  type MaskLayer,
  type PhotoFilter,
  type PhotoRecord,
  type PresetRecord,
  type Recipe,
  type RevisionRecord,
  type RevisionSummary,
  type SaveState,
  type ThumbnailQueueStatus,
} from "./types/maralens";
import {
  createPhotoGeometryMapper,
  orientedPhotoDims,
  rotateGeometry90,
  uncroppedGeometry,
} from "./utils/geometry";
import { useEvent } from "./utils/hooks";
import { useRemoval } from "./utils/useRemoval";

interface ToastItem {
  id: number;
  message: string;
  tone: "info" | "warn" | "error";
}

/** The recipe on screen and the photo it belongs to, so an edit can never land on another photo. */
interface EditSession {
  photoId: string | null;
  recipe: Recipe;
  /** True while a control is being dragged: rendered small and fast, and not saved yet. */
  interactive: boolean;
}

interface RenderJob {
  photoId: string;
  recipe: Recipe;
  reduced: boolean;
  maxLongEdge: number | null;
  useMonitorIcc: boolean;
  overlayMaskId: string | null;
  compare: boolean;
}

const PREVIEW_LONG_EDGE = 1600;
const DRAG_LONG_EDGE = 960;
const MAX_CONCURRENT_THUMBS = 3;

const makeMaskId = () =>
  `mask_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;

const makeMask = (name: string, kind: MaskKind): MaskLayer => ({
  id: makeMaskId(),
  name,
  enabled: true,
  inverted: false,
  opacity: 1.0,
  photo_space: true,
  kind,
  adjustments: createDefaultMaskAdjustments(),
});

const makeLayerMask = (layer: DetectedLayer): MaskLayer =>
  makeMask(layer.label, {
    type: "auto_layer",
    category: layer.category,
    confidence: layer.confidence,
    refine_strokes: [],
    mask_width: layer.width,
    mask_height: layer.height,
    mask_alpha: layer.alpha,
  });

export const App: React.FC = () => {
  const [activeModule, setActiveModule] = useState<ActiveModule>("develop");
  const [activeToolTab, setActiveToolTab] = useState<DevelopToolTab>("edit");
  const [photos, setPhotos] = useState<PhotoRecord[]>([]);
  const [totalPhotoCount, setTotalPhotoCount] = useState(0);
  const [folders, setFolders] = useState<FolderSummary[]>([]);
  const [filter, setFilter] = useState<PhotoFilter>(createDefaultFilter);

  const [activePhotoId, setActivePhotoId] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  const [session, setSession] = useState<EditSession>(() => ({
    photoId: null,
    recipe: createDefaultRecipe(false),
    interactive: false,
  }));
  const recipe = session.recipe;
  const [history, setHistory] = useState<RevisionSummary[]>([]);
  const [presets, setPresets] = useState<PresetRecord[]>([]);
  const [saveState, setSaveState] = useState<SaveState>("saved");

  // Binary rendered frames & thumbnails
  const [frame, setFrame] = useState<DecodedRenderFrame | null>(null);
  const [originalFrame, setOriginalFrame] = useState<DecodedRenderFrame | null>(null);
  const [isRendering, setIsRendering] = useState(false);
  const [renderTick, setRenderTick] = useState(0);
  const [reloadTick, setReloadTick] = useState(0);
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
  /** 1.0 = one pixel of the original photo per physical pixel of the monitor. */
  const [zoomScale, setZoomScale] = useState<number>(1.0);
  const [viewScale, setViewScale] = useState<number>(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [beforeAfterMode, setBeforeAfterMode] = useState<"off" | "hold" | "split">("off");
  const [showClippingOverlay, setShowClippingOverlay] = useState(false);
  const [eyedropperActive, setEyedropperActive] = useState(false);
  const [cropFrameVisible, setCropFrameVisible] = useState(true);
  const cropModeActive = activeToolTab === "crop" && cropFrameVisible;
  const [useMonitorIcc, setUseMonitorIcc] = useState(true);
  const [panels, setPanels] = useState({ left: true, right: true, bottom: true });

  // Mask Studio & Local AI Layer Discovery state
  const [activeMaskId, setActiveMaskId] = useState<string | null>(null);
  const [showMaskOverlay, setShowMaskOverlay] = useState(true);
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

  const lastFocusTriggerRef = useRef<HTMLElement | null>(null);
  const activePhotoIdRef = useRef<string | null>(null);
  activePhotoIdRef.current = activePhotoId;
  const filterRef = useRef(filter);
  filterRef.current = filter;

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
  const activeAvailable = activePhoto !== null && !activePhoto.is_missing;

  const activeMask = useMemo(
    () => recipe.masks.find((m) => m.id === activeMaskId) ?? null,
    [recipe.masks, activeMaskId]
  );

  // Undo, presets and other photos can take the selected mask away.
  useEffect(() => {
    if (!activeMask) setActiveMaskId(recipe.masks[0]?.id ?? null);
  }, [activeMask, recipe.masks]);

  // ---- Edit session ----

  const sessionRef = useRef(session);
  const applySession = useCallback((next: EditSession) => {
    sessionRef.current = next;
    setSession(next);
  }, []);

  /** Photo being edited, or null while another one is still loading. */
  const editablePhotoId = useCallback((): string | null => {
    const { photoId } = sessionRef.current;
    return photoId !== null && photoId === activePhotoIdRef.current ? photoId : null;
  }, []);

  // ---- Thumbnails (bounded concurrency, only for photos that reach the screen) ----

  const thumbsRef = useRef({
    urls: {} as Record<string, string>,
    requested: new Set<string>(),
    queue: [] as string[],
    inFlight: new Set<string>(),
    /** Changed again while loading: the result on its way is already old. */
    outdated: new Set<string>(),
    publishing: false,
    refreshTimers: new Map<string, number>(),
  });

  const publishThumbs = useCallback(() => {
    const t = thumbsRef.current;
    if (t.publishing) return;
    t.publishing = true;
    // Many thumbnails arrive together: render them once per frame, not one by one.
    window.requestAnimationFrame(() => {
      t.publishing = false;
      setThumbUrls({ ...t.urls });
    });
  }, []);

  const pumpThumbQueue = useCallback(() => {
    const t = thumbsRef.current;
    while (t.inFlight.size < MAX_CONCURRENT_THUMBS && t.queue.length > 0) {
      const photoId = t.queue.pop()!;
      t.inFlight.add(photoId);
      void backend
        .getThumbnailBlobUrl(photoId)
        .then((url) => {
          const old = t.urls[photoId];
          t.urls[photoId] = url;
          publishThumbs();
          // The old image stays on screen until the new one is painted.
          if (old) window.setTimeout(() => URL.revokeObjectURL(old), 2000);
        })
        .catch(() => {
          // Missing original or unreadable file: the card already says so.
        })
        .finally(() => {
          t.inFlight.delete(photoId);
          if (t.outdated.delete(photoId)) t.queue.push(photoId);
          pumpThumbQueue();
        });
    }
  }, [publishThumbs]);

  const requestThumbs = useCallback(
    (photoIds: string[], force = false) => {
      if (!isTauriEnvironment()) return;
      const t = thumbsRef.current;
      // The queue is served from its end: newest request first, each one in reading order.
      for (const id of [...photoIds].reverse()) {
        t.requested.add(id);
        if (!force && t.urls[id]) continue;
        if (t.inFlight.has(id)) {
          if (force) t.outdated.add(id);
          continue;
        }
        const queuedAt = t.queue.indexOf(id);
        if (queuedAt !== -1) t.queue.splice(queuedAt, 1);
        t.queue.push(id);
      }
      pumpThumbQueue();
    },
    [pumpThumbQueue]
  );

  const handleThumbsVisible = useCallback((ids: string[]) => requestThumbs(ids), [requestThumbs]);

  /** Refreshes the thumbnail of an edited photo once the user pauses. */
  const scheduleThumbRefresh = useCallback(
    (photoId: string) => {
      const { refreshTimers } = thumbsRef.current;
      window.clearTimeout(refreshTimers.get(photoId));
      refreshTimers.set(
        photoId,
        window.setTimeout(() => {
          refreshTimers.delete(photoId);
          requestThumbs([photoId], true);
        }, 700)
      );
    },
    [requestThumbs]
  );

  const refreshLoadedThumbs = useCallback(
    (photoIds: string[]) =>
      requestThumbs(photoIds.filter((id) => thumbsRef.current.requested.has(id)), true),
    [requestThumbs]
  );

  // The last notice can be missed while the window starts: ask again if the queue goes quiet.
  useEffect(() => {
    if (!thumbQueue.running) return;
    const timer = window.setTimeout(
      () => void backend.getThumbnailQueueStatus().then(setThumbQueue).catch(() => {}),
      1500
    );
    return () => window.clearTimeout(timer);
  }, [thumbQueue]);

  // ---- Catalog ----

  const catalogSeqRef = useRef(0);
  /** Returns the new list, or null if a newer refresh replaced this one. */
  const refreshCatalog = useCallback(async (): Promise<PhotoRecord[] | null> => {
    if (!isTauriEnvironment()) return null;
    const seq = ++catalogSeqRef.current;
    try {
      const [list, total, flds, prs, qst] = await Promise.all([
        backend.listPhotos(filterRef.current),
        backend.getTotalPhotoCount(),
        backend.listFolders(),
        backend.listPresets(),
        backend.getThumbnailQueueStatus(),
      ]);
      if (seq !== catalogSeqRef.current) return null;
      const ids = new Set(list.map((p) => p.id));
      setPhotos(list);
      setTotalPhotoCount(total);
      setFolders(flds);
      setPresets(prs);
      setThumbQueue(qst);
      setActivePhotoId((prev) => (prev && ids.has(prev) ? prev : list[0]?.id ?? null));
      setSelectedIds((prev) => {
        const valid = prev.filter((id) => ids.has(id));
        return valid.length > 0 ? valid : list.slice(0, 1).map((p) => p.id);
      });
      return list;
    } catch (err) {
      pushToast(`Error al leer el catálogo: ${String(err)}`, "error");
      return null;
    }
  }, [pushToast]);

  useEffect(() => {
    void refreshCatalog();
  }, [filter, refreshCatalog]);

  useEffect(() => {
    if (!isTauriEnvironment()) return;
    void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});

    const listeners = [
      backend.onThumbnailReady((photoId) => {
        if (thumbsRef.current.requested.has(photoId)) requestThumbs([photoId], true);
      }),
      backend.onThumbnailQueueStatus(setThumbQueue),
      backend.onFileDrop((paths) => {
        setIsDragOver(false);
        setDroppedPaths(paths);
        setShowImport(true);
      }),
    ];
    return () => {
      for (const listener of listeners) void listener.then((unlisten) => unlisten());
    };
  }, [requestThumbs]);

  useEffect(() => {
    if (!isTauriEnvironment()) return;
    let last = [window.screenX, window.screenY, window.devicePixelRatio];
    const timer = window.setInterval(() => {
      const now = [window.screenX, window.screenY, window.devicePixelRatio];
      const moved = Math.abs(now[0] - last[0]) > 200 || Math.abs(now[1] - last[1]) > 200;
      if (!moved && now[2] === last[2]) return;
      last = now;
      void backend
        .refreshMonitorProfile()
        .then(() => setRenderTick((t) => t + 1))
        .catch(() => {});
    }, 1500);
    return () => window.clearInterval(timer);
  }, []);

  // ---- Rendering: at most one render in flight, always followed by the latest state ----

  const renderInFlightRef = useRef(false);
  const queuedRenderRef = useRef<RenderJob | null>(null);
  const renderSeqRef = useRef(0);
  const originalSourceRef = useRef<{ key: string; maxLongEdge: number | null } | null>(null);

  const runRenderJob = useCallback(
    async (job: RenderJob) => {
      const isCurrent = () => activePhotoIdRef.current === job.photoId;
      if (!isCurrent()) return;
      const params = {
        photoId: job.photoId,
        recipe: job.recipe,
        requestSeq: ++renderSeqRef.current,
        maxLongEdge: job.maxLongEdge,
        isReducedView: job.reduced,
        useMonitorIcc: job.useMonitorIcc,
      };
      try {
        const rendered = await backend.renderPhotoBinary({
          ...params,
          showOriginal: false,
          overlayMaskId: job.overlayMaskId,
        });
        if (isCurrent()) setFrame(rendered);

        if (!job.compare || !isCurrent()) return;
        // The original only depends on the framing: no need to redo it when moving a slider.
        const key = JSON.stringify([job.photoId, job.recipe.geometry, job.useMonitorIcc]);
        const done = originalSourceRef.current;
        if (done?.key === key && (job.reduced || done.maxLongEdge === job.maxLongEdge)) return;
        const original = await backend.renderPhotoBinary({
          ...params,
          showOriginal: true,
          overlayMaskId: null,
        });
        if (isCurrent()) {
          originalSourceRef.current = { key, maxLongEdge: job.maxLongEdge };
          setOriginalFrame(original);
        }
      } catch (err) {
        if (isCurrent()) pushToast(`Error al revelar fotografía: ${String(err)}`, "error");
      }
    },
    [pushToast]
  );

  const pumpRenderQueue = useCallback(async () => {
    if (renderInFlightRef.current) return;
    renderInFlightRef.current = true;
    // Most renders take a few milliseconds: announce only the ones the user can notice.
    const notice = window.setTimeout(() => setIsRendering(true), 200);
    while (queuedRenderRef.current) {
      const job = queuedRenderRef.current;
      queuedRenderRef.current = null;
      await runRenderJob(job);
    }
    window.clearTimeout(notice);
    setIsRendering(false);
    renderInFlightRef.current = false;
  }, [runRenderJob]);

  const overlayMaskId =
    activeToolTab === "masks" && showMaskOverlay ? activeMask?.id ?? null : null;

  // Full resolution is only decoded when the zoom shows more detail than the preview has.
  const wantsFullRes = useMemo(() => {
    if (!activePhoto || zoomMode === "fit") return false;
    const geometry = cropModeActive ? uncroppedGeometry(recipe.geometry) : recipe.geometry;
    const [w, h] = orientedPhotoDims(activePhoto);
    const view = createPhotoGeometryMapper(w, h, geometry);
    const longEdge = Math.max(view.outW, view.outH);
    const scale = zoomMode === "100" ? 1 : zoomScale;
    return longEdge > PREVIEW_LONG_EDGE && longEdge * scale > PREVIEW_LONG_EDGE;
  }, [activePhoto, cropModeActive, recipe.geometry, zoomMode, zoomScale]);

  const comparing = beforeAfterMode !== "off";

  useEffect(() => {
    if (session.photoId === null || !isTauriEnvironment()) return;
    const { recipe: edited, interactive } = session;
    queuedRenderRef.current = {
      photoId: session.photoId,
      // While framing, the whole photo is visible and the crop is only drawn on top.
      recipe: cropModeActive
        ? { ...edited, geometry: uncroppedGeometry(edited.geometry) }
        : edited,
      reduced: interactive,
      maxLongEdge: interactive
        ? wantsFullRes
          ? PREVIEW_LONG_EDGE
          : DRAG_LONG_EDGE
        : wantsFullRes
          ? null
          : PREVIEW_LONG_EDGE,
      useMonitorIcc,
      overlayMaskId,
      compare: comparing,
    };
    void pumpRenderQueue();
  }, [
    session,
    cropModeActive,
    wantsFullRes,
    useMonitorIcc,
    overlayMaskId,
    comparing,
    renderTick,
    pumpRenderQueue,
  ]);

  // ---- Saving ----

  const savesRef = useRef({ pending: 0, failed: false });
  const trackSave = useCallback(
    async (save: () => Promise<void>, errorPrefix = "") => {
      const saves = savesRef.current;
      saves.pending += 1;
      setSaveState("saving");
      try {
        await save();
      } catch (err) {
        saves.failed = true;
        pushToast(`${errorPrefix}${String(err)}`, "error");
      } finally {
        saves.pending -= 1;
        if (saves.pending === 0) {
          setSaveState(saves.failed ? "error" : "saved");
          saves.failed = false;
        }
      }
    },
    [pushToast]
  );

  const historySeqRef = useRef(0);
  /** Brings history, badges and thumbnail up to date after the active revision changed. */
  const syncRevision = useCallback(
    async (photoId: string) => {
      scheduleThumbRefresh(photoId);
      const seq = ++historySeqRef.current;
      const [hist, record] = await Promise.all([
        backend.getPhotoHistory(photoId),
        backend.getPhoto(photoId),
      ]);
      setPhotos((prev) => prev.map((p) => (p.id === photoId ? record : p)));
      if (seq === historySeqRef.current && sessionRef.current.photoId === photoId) {
        setHistory(hist);
      }
    },
    [scheduleThumbRefresh]
  );

  /** Fast preview while a control moves; nothing is written to the catalog. */
  const handlePreviewRecipe = useCallback(
    (next: Recipe) => {
      const photoId = editablePhotoId();
      if (photoId) applySession({ photoId, recipe: next, interactive: true });
    },
    [applySession, editablePhotoId]
  );

  /** Confirmed edit: one history step plus a crisp render. */
  const handleCommitRecipe = useCallback(
    async (next: Recipe, label: string) => {
      const photoId = editablePhotoId();
      if (!photoId) return;
      applySession({ photoId, recipe: next, interactive: false });
      await trackSave(async () => {
        await backend.commitRecipe(photoId, next, label);
        await syncRevision(photoId);
      }, "Error al guardar cambios: ");
    },
    [applySession, editablePhotoId, syncRevision, trackSave]
  );

  /** Applies a change computed in the background, unless the user moved on to another photo. */
  const commitFor = async (
    photoId: string,
    label: string,
    update: (current: Recipe) => Recipe
  ): Promise<boolean> => {
    if (editablePhotoId() !== photoId) {
      pushToast("Cambiaste de fotografía: el resultado se ha descartado.", "warn");
      return false;
    }
    await handleCommitRecipe(update(sessionRef.current.recipe), label);
    return true;
  };

  const reloadActiveRecipe = async () => {
    const photoId = editablePhotoId();
    if (photoId) await reloadIfOpen(photoId);
  };

  const reloadIfOpen = async (photoId: string) => {
    if (editablePhotoId() !== photoId) return;
    const current = await backend.getPhotoRecipe(photoId);
    if (editablePhotoId() !== photoId) return;
    applySession({ photoId, recipe: current, interactive: false });
    await syncRevision(photoId);
  };

  /** Saves an edit the user asked for in its own photo, even if another one is open by now. */
  const commitToPhoto = async (
    photoId: string,
    label: string,
    update: (current: Recipe) => Recipe
  ): Promise<boolean> => {
    if (editablePhotoId() === photoId) return commitFor(photoId, label, update);
    let saved = false;
    await trackSave(async () => {
      await backend.commitRecipe(photoId, update(await backend.getPhotoRecipe(photoId)), label);
      saved = true;
      scheduleThumbRefresh(photoId);
      const record = await backend.getPhoto(photoId);
      setPhotos((prev) => prev.map((p) => (p.id === photoId ? record : p)));
      // The user may have come back to it in the meantime.
      await reloadIfOpen(photoId);
    }, "Error al guardar cambios: ");
    return saved;
  };

  // Load recipe + history when the active photo changes
  const photosRef = useRef(photos);
  photosRef.current = photos;
  useEffect(() => {
    // Until the new recipe arrives nothing can be edited, saved or rendered.
    applySession({ ...sessionRef.current, photoId: null, interactive: false });
    originalSourceRef.current = null;
    setOriginalFrame(null);
    setHistory([]);
    setDetectedLayers([]);
    setZoomMode("fit");
    setPan({ x: 0, y: 0 });
    setBeforeAfterMode("off");
    setEyedropperActive(false);
    setObjectPickActive(false);
    if (!activePhotoId || !activeAvailable || !isTauriEnvironment()) {
      setFrame(null);
      return;
    }

    let cancelled = false;
    void (async () => {
      try {
        const [rec, hist] = await Promise.all([
          backend.getPhotoRecipe(activePhotoId),
          backend.getPhotoHistory(activePhotoId),
        ]);
        if (cancelled) return;
        applySession({ photoId: activePhotoId, recipe: rec, interactive: false });
        setHistory(hist);
        setActiveMaskId(rec.masks[0]?.id ?? null);

        // Pre-warm lightweight 1600px previews of immediate filmstrip neighbors in background!
        const list = photosRef.current;
        const idx = list.findIndex((p) => p.id === activePhotoId);
        const neighbors = [list[idx + 1], list[idx - 1], list[idx + 2]]
          .filter((p) => p && !p.is_missing)
          .map((p) => p.id);
        if (idx >= 0 && neighbors.length > 0) {
          void backend.preloadPhotoPreviews(neighbors).catch(() => {});
        }
      } catch (err) {
        if (!cancelled) pushToast(String(err), "error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activePhotoId, activeAvailable, reloadTick, applySession, pushToast]);

  const showFit = () => {
    setZoomMode("fit");
    setPan({ x: 0, y: 0 });
  };

  const show100 = () => {
    setZoomMode("100");
    setZoomScale(1.0);
    setPan({ x: 0, y: 0 });
  };

  const handleSelectToolTab = (tab: DevelopToolTab) => {
    setActiveToolTab(tab);
    if (tab === "crop") {
      setCropFrameVisible(true);
      showFit();
    }
    if (tab !== "masks") {
      setObjectPickActive(false);
      setBrushConfig((c) => ({ ...c, active: false }));
    }
  };

  const toggleToolTab = (tab: Exclude<DevelopToolTab, "edit">) =>
    handleSelectToolTab(activeToolTab === tab ? "edit" : tab);

  const removalActive = activeModule === "develop" && activeToolTab === "remove";
  const removal = useRemoval({
    photo: session.photoId !== null && session.photoId === activePhotoId ? activePhoto : null,
    removals: recipe.removals,
    active: removalActive,
    currentRecipe: () => sessionRef.current.recipe,
    commitFor: commitToPhoto,
    notify: pushToast,
  });

  // ---- Auto Tone & Automatic Mask Detection (100% Local!) ----

  const handleAutoTone = async () => {
    const photoId = editablePhotoId();
    if (!photoId) return;
    try {
      const light = await backend.computeAutoTone(photoId, sessionRef.current.recipe.geometry);
      const applied = await commitFor(photoId, "Ajuste automático de luz", (r) => ({ ...r, light }));
      if (applied) pushToast("Equilibrio automático de luz aplicado.");
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const addMasks = async (
    photoId: string,
    label: string,
    build: (existing: number) => MaskLayer[]
  ): Promise<number> => {
    const existing = sessionRef.current.recipe.masks.length;
    const added = build(existing).slice(0, Math.max(0, MAX_MASKS - existing));
    if (added.length === 0) {
      pushToast(`Esta fotografía ya tiene el máximo de ${MAX_MASKS} máscaras.`, "warn");
      return 0;
    }
    if (editablePhotoId() === photoId) {
      setActiveMaskId(added[0].id);
      setShowMaskOverlay(true);
      setObjectPickActive(false);
    }
    const applied = await commitFor(photoId, label, (r) => ({
      ...r,
      masks: [...r.masks, ...added],
    }));
    return applied ? added.length : 0;
  };

  /** Runs one local AI task at a time, with its progress message. */
  const runDetection = async (status: string, task: (photoId: string) => Promise<void>) => {
    const photoId = editablePhotoId();
    if (!photoId) return;
    setDetectingStatus(status);
    try {
      await task(photoId);
      void backend.getAiEngineStatus().then(setAiStatus).catch(() => {});
    } catch (err) {
      pushToast(String(err), "error");
    } finally {
      setDetectingStatus(null);
    }
  };

  const handleDetectAllLayers = () =>
    runDetection("Analizando capas (DETR + SAM + MODNet)…", async (photoId) => {
      const layers = await backend.detectAllAiLayers(photoId, 18);
      if (editablePhotoId() !== photoId) return;
      setDetectedLayers(layers);
      if (layers.length === 0) {
        pushToast("No se detectaron capas diferenciadas; prueba «Seleccionar objeto IA» con clic o recuadro.", "warn");
      } else {
        const names = layers.map((l) => l.label);
        pushToast(`IA local detectó ${layers.length} capas (${names.slice(0, 4).join(", ")}${names.length > 4 ? "…" : ""}). Haz clic en «+ Máscara» en cualquiera.`);
      }
    });

  const handleAddDetectedLayer = async (layer: DetectedLayer) => {
    const photoId = editablePhotoId();
    if (photoId) await addMasks(photoId, `Capa IA: ${layer.label}`, () => [makeLayerMask(layer)]);
  };

  const handleAddAllDetectedLayers = async () => {
    const photoId = editablePhotoId();
    if (!photoId || detectedLayers.length === 0) return;
    const count = await addMasks(photoId, "Añadir capas IA", () => detectedLayers.map(makeLayerMask));
    if (count > 0) pushToast(`Se añadieron ${count} capas detectadas listas para editar por separado.`);
  };

  const handleCreateAutoPerson = () =>
    runDetection("Detectando persona (IA)…", async (photoId) => {
      const det = await backend.detectMaskPerson(photoId, 52, 20);
      if (det.coverage_pct < 0.2) {
        pushToast(
          "No se detectó ninguna persona en esta fotografía. Prueba con «Sujeto» o «Seleccionar objeto IA».",
          "info"
        );
        return;
      }
      const count = await addMasks(photoId, "Máscara IA: Persona", (n) => [
        makeMask(`Persona ${n + 1}`, {
          type: "auto_person",
          sensitivity: 52,
          feather: 20,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        }),
      ]);
      if (count > 0) {
        pushToast("Persona detectada con recorte fino de cabello. La máscara gira automáticamente con la foto.");
      }
    });

  const handleCreateAutoSubject = () =>
    runDetection("Detectando sujeto (IA)…", async (photoId) => {
      const det = await backend.detectMaskSubject(photoId, 54, 22);
      const count = await addMasks(photoId, "Máscara automática: Sujeto", (n) => [
        makeMask(`Sujeto ${n + 1}`, {
          type: "auto_subject",
          sensitivity: 54,
          feather: 22,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        }),
      ]);
      if (count > 0) {
        pushToast("Sujeto detectado automáticamente. Invierte la máscara para editar el fondo.");
      }
    });

  const handleCreateAutoSky = () =>
    runDetection("Detectando cielo (IA)…", async (photoId) => {
      const det = await backend.detectMaskSky(photoId, 52, 24);
      const count = await addMasks(photoId, "Máscara automática: Cielo", (n) => [
        makeMask(`Cielo ${n + 1}`, {
          type: "auto_sky",
          sensitivity: 52,
          feather: 24,
          refine_strokes: [],
          mask_width: det.width,
          mask_height: det.height,
          mask_alpha: det.alpha,
        }),
      ]);
      if (count > 0) pushToast("Cielo detectado automáticamente.");
    });

  const handleDetectObjectBox = (seedX: number, seedY: number, boxW: number, boxH: number) =>
    runDetection("Segmentando objeto (MobileSAM)…", async (photoId) => {
      setObjectPickActive(false);
      const det = await backend.detectMaskObject(photoId, seedX, seedY, boxW, boxH, 52, 18);
      const count = await addMasks(photoId, "Máscara IA (SAM): Objeto", (n) => [
        makeMask(`Objeto IA ${n + 1}`, {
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
        }),
      ]);
      if (count > 0) {
        pushToast("Objeto segmentado con MobileSAM. Puedes afinar detalles con «Añadir/Restar pincel».");
      }
    });

  const redetectSeqRef = useRef(0);
  const handleRedetectMask = (mask: MaskLayer, sensitivity: number, feather: number) => {
    const seq = ++redetectSeqRef.current;
    return runDetection("Recalculando máscara IA…", async (photoId) => {
      const { kind } = mask;
      let det: DetectedMaskResponse;
      if (kind.type === "auto_person") {
        det = await backend.detectMaskPerson(photoId, sensitivity, feather);
      } else if (kind.type === "auto_subject") {
        det = await backend.detectMaskSubject(photoId, sensitivity, feather);
      } else if (kind.type === "auto_sky") {
        det = await backend.detectMaskSky(photoId, sensitivity, feather);
      } else if (kind.type === "auto_object") {
        det = await backend.detectMaskObject(
          photoId,
          kind.seed_x,
          kind.seed_y,
          kind.box_w,
          kind.box_h,
          sensitivity,
          feather
        );
      } else {
        return;
      }
      // The slider moved again meanwhile: a newer detection is on its way.
      if (seq !== redetectSeqRef.current) return;
      await commitFor(photoId, `Refinar detección (${mask.name})`, (r) => ({
        ...r,
        // Start from the mask as it is now, keeping strokes painted during the detection.
        masks: r.masks.map((m) =>
          m.id === mask.id && m.kind.type === kind.type && "sensitivity" in m.kind
            ? {
                ...m,
                photo_space: true,
                kind: {
                  ...m.kind,
                  sensitivity,
                  feather,
                  mask_width: det.width,
                  mask_height: det.height,
                  mask_alpha: det.alpha,
                },
              }
            : m
        ),
      }));
    });
  };

  const handleCreateParametricMask = async (
    kindType: "radial" | "linear" | "brush" | "luminance"
  ) => {
    const photoId = editablePhotoId();
    if (!photoId) return;
    const [name, kind]: [string, MaskKind] =
      kindType === "radial"
        ? [
            "Degradado radial",
            { type: "radial", cx: 0.5, cy: 0.5, rx: 0.28, ry: 0.28, rotation_deg: 0, feather: 50 },
          ]
        : kindType === "linear"
          ? ["Degradado lineal", { type: "linear", x0: 0.5, y0: 0.12, x1: 0.5, y1: 0.62 }]
          : kindType === "brush"
            ? ["Pincel", { type: "brush", strokes: [] }]
            : [
                "Luminancia",
                { type: "luminance_range", min_luma: 0.55, max_luma: 1.0, feather: 0.12 },
              ];
    if (kindType === "brush") setBrushConfig((c) => ({ ...c, active: true, erase: false }));
    await addMasks(photoId, `Crear ${name}`, (n) => [makeMask(`${name} ${n + 1}`, kind)]);
  };

  /** Recipe with one mask replaced by its new version. */
  const withMask = (next: MaskLayer): Recipe => {
    const current = sessionRef.current.recipe;
    return { ...current, masks: current.masks.map((m) => (m.id === next.id ? next : m)) };
  };

  const handleAppendBrushStroke = (stroke: BrushStroke) => {
    if (!activeMask) return;
    const { kind } = activeMask;
    let updated: MaskLayer;
    if (kind.type === "brush") {
      updated = { ...activeMask, kind: { ...kind, strokes: [...kind.strokes, stroke] } };
    } else if ("refine_strokes" in kind) {
      updated = {
        ...activeMask,
        kind: { ...kind, refine_strokes: [...kind.refine_strokes, stroke] },
      };
    } else {
      return;
    }
    void handleCommitRecipe(
      withMask(updated),
      stroke.erase ? `Borrar en ${activeMask.name}` : `Pintar en ${activeMask.name}`
    );
  };

  // ---- History ----

  const moveInHistory = async (move: (photoId: string) => Promise<RevisionRecord | null>) => {
    const photoId = editablePhotoId();
    if (!photoId) return;
    await trackSave(async () => {
      const rev = await move(photoId);
      if (!rev) return;
      if (editablePhotoId() === photoId) {
        applySession({ photoId, recipe: rev.recipe, interactive: false });
      }
      await syncRevision(photoId);
    });
  };

  const handleUndo = () => moveInHistory(backend.undoPhoto);
  const handleRedo = () => moveInHistory(backend.redoPhoto);
  const handleSelectRevision = (revId: string) =>
    moveInHistory((photoId) => backend.selectRevision(photoId, revId));

  // ---- Selection, stars & favorites ----

  /** Where a Shift+click range starts: the last photo chosen without Shift. */
  const rangeAnchorRef = useRef<string | null>(null);

  const handleSelectPhoto = (photo: PhotoRecord, multi: boolean, range: boolean) => {
    if (range) {
      const anchor = photos.findIndex((p) => p.id === (rangeAnchorRef.current ?? activePhotoId));
      const target = photos.findIndex((p) => p.id === photo.id);
      if (anchor !== -1 && target !== -1) {
        const [start, end] = anchor < target ? [anchor, target] : [target, anchor];
        setSelectedIds(photos.slice(start, end + 1).map((p) => p.id));
        setActivePhotoId(photo.id);
        return;
      }
    }
    rangeAnchorRef.current = photo.id;
    if (multi && selectedIds.includes(photo.id) && selectedIds.length > 1) {
      const rest = selectedIds.filter((id) => id !== photo.id);
      setSelectedIds(rest);
      if (photo.id === activePhotoId) setActivePhotoId(rest[rest.length - 1]);
      return;
    }
    setSelectedIds(
      multi ? [...selectedIds.filter((id) => id !== photo.id), photo.id] : [photo.id]
    );
    setActivePhotoId(photo.id);
  };

  const handleSetStars = async (photoId: string, stars: number) => {
    try {
      await backend.setPhotoStars(photoId, stars);
      setPhotos((prev) => prev.map((p) => (p.id === photoId ? { ...p, stars } : p)));
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const handleToggleFavorite = async (photoId: string, favorite: boolean) => {
    try {
      await backend.setPhotoFavorite(photoId, favorite);
      setPhotos((prev) =>
        prev.map((p) => (p.id === photoId ? { ...p, is_favorite: favorite } : p))
      );
    } catch (err) {
      pushToast(String(err), "error");
    }
  };

  const handleSampleEyedropper = async (normX: number, normY: number) => {
    const photoId = editablePhotoId();
    if (!photoId || !activePhoto || !frame) return;
    try {
      const [temp, tint] = await backend.sampleWbEyedropper(
        photoId,
        // The click refers to the framing on screen, which in crop mode is the whole photo.
        { ...sessionRef.current.recipe, geometry: frame.geometry },
        normX,
        normY
      );
      setEyedropperActive(false);
      await commitFor(photoId, "Balance con cuentagotas gris", (r) => ({
        ...r,
        white_balance: {
          mode: activePhoto.is_raw ? "custom" : "relative",
          temperature: Number(temp.toFixed(1)),
          tint: Number(tint.toFixed(1)),
        },
      }));
    } catch (err) {
      pushToast(String(err), "warn");
    }
  };

  // ---- Presets & batch ----

  const handleCreatePreset = async (name: string, groups: AdjustmentGroup[]) => {
    const has = (g: AdjustmentGroup) => groups.includes(g);
    const partial: PresetRecord["groups"] = {
      ...(has("color_profile") && { camera_profile: recipe.camera_profile }),
      ...(has("light") && { light: recipe.light }),
      ...(has("white_balance") && { white_balance: recipe.white_balance }),
      ...(has("color") && { color: recipe.color }),
      ...(has("presence") && { presence: recipe.presence }),
      ...(has("hsl") && { hsl: recipe.hsl }),
      ...(has("calibration") && { calibration: recipe.calibration }),
      ...(has("color_grading") && { color_grading: recipe.color_grading }),
      ...(has("curves") && { curves: recipe.curves }),
      ...(has("detail") && { detail: recipe.detail }),
      ...(has("geometry") && { geometry: recipe.geometry }),
      ...(has("masks") && { masks: recipe.masks }),
    };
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
    const current = sessionRef.current.recipe;
    const g = preset.groups;
    const next: Recipe = {
      ...current,
      camera_profile: g.camera_profile ?? current.camera_profile,
      light: g.light ?? current.light,
      white_balance: g.white_balance ?? current.white_balance,
      color: g.color ?? current.color,
      presence: g.presence ?? current.presence,
      hsl: g.hsl ?? current.hsl,
      calibration: g.calibration ?? current.calibration,
      color_grading: g.color_grading ?? current.color_grading,
      curves: g.curves ?? current.curves,
      detail: g.detail ?? current.detail,
      geometry: g.geometry ?? current.geometry,
      masks: g.masks ?? current.masks,
    };
    await handleCommitRecipe(next, `Ajuste: ${preset.name}`);
  };

  const handleImportPreset = async () => {
    try {
      const path = await backend.pickPresetImportFile();
      if (!path) return;
      const saved = await backend.readPresetFileAndImport(path);
      setPresets(await backend.listPresets());
      pushToast(`Ajuste «${saved.name}» importado.`);
    } catch (err) {
      pushToast(`Ajuste rechazado sin alterar la sesión: ${String(err)}`, "error");
    }
  };

  const handleExportPreset = async (preset: PresetRecord) => {
    try {
      const dest = await backend.pickPresetSaveFile(preset.name);
      if (!dest) return;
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

  const batchTargets = useMemo(() => {
    const selected = new Set(selectedIds);
    return photos.filter((p) => selected.has(p.id) && p.id !== activePhotoId);
  }, [photos, selectedIds, activePhotoId]);

  const handleOpenBatchSync = (trigger: HTMLElement | null) => {
    if (batchTargets.length === 0) {
      pushToast("Selecciona también las fotos de destino (Ctrl+clic o Mayús+clic en la tira).", "warn");
      return;
    }
    lastFocusTriggerRef.current = trigger;
    setShowBatchSync(true);
  };

  const handleConfirmBatchSync = async (groups: AdjustmentGroup[]) => {
    if (!editablePhotoId()) return;
    setShowBatchSync(false);
    restoreFocus();
    await trackSave(async () => {
      const res = await backend.applyGroupsBatch(
        sessionRef.current.recipe,
        groups,
        batchTargets.map((p) => p.id),
        `Sincronización (${groups.length} grupos)`
      );
      setLastBatchOp(res);
      refreshLoadedThumbs(res.affected_photo_ids);
      await refreshCatalog();
      pushToast(`Ajustes aplicados atómicamente a ${res.affected_photo_ids.length} fotos.`);
    });
  };

  const handleRevertLastBatch = async () => {
    if (!lastBatchOp) return;
    await trackSave(async () => {
      const res = await backend.revertBatchOperation(lastBatchOp.batch_op_id);
      setLastBatchOp(null);
      refreshLoadedThumbs(res.reverted_photo_ids);
      await Promise.all([refreshCatalog(), reloadActiveRecipe()]);
      const kept = res.skipped_photo_ids.length;
      pushToast(
        `Lote revertido en un paso (${res.reverted_photo_ids.length} fotos restauradas).` +
          (kept > 0 ? ` ${kept} conservan los cambios que hiciste después.` : "")
      );
    });
  };

  // ---- Before / after comparison ----

  const holdKeyRef = useRef<string | null>(null);
  const releaseHold = useCallback(() => {
    if (holdKeyRef.current === null) return;
    holdKeyRef.current = null;
    setBeforeAfterMode((m) => (m === "hold" ? "off" : m));
  }, []);

  // ---- Global Keyboard Navigation & Shortcuts ----

  const openImport = (trigger: HTMLElement | null) => {
    lastFocusTriggerRef.current = trigger;
    setDroppedPaths(null);
    setShowImport(true);
  };

  const openExport = (trigger: HTMLElement | null) => {
    lastFocusTriggerRef.current = trigger;
    setShowExport(true);
  };

  const handleKeyDown = useEvent((e: KeyboardEvent) => {
    const anyModalOpen =
      showImport ||
      showExport ||
      showBatchSync ||
      showPreferences ||
      relinkTarget !== null ||
      confirmRemoveIds !== null;
    if (anyModalOpen) return;

    const target = e.target;
    const isRange = target instanceof HTMLInputElement && target.type === "range";
    const isToggle =
      target instanceof HTMLInputElement && ["checkbox", "radio"].includes(target.type);
    const typing =
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      (target instanceof HTMLInputElement && !isRange && !isToggle);
    const key = e.key.toLowerCase();

    // Before the modifier check: Spanish keyboards type "\" with AltGr, which reports Ctrl+Alt.
    if (e.key === "\\" && !typing) {
      e.preventDefault();
      if (!e.repeat && activeAvailable) {
        holdKeyRef.current = e.code;
        setBeforeAfterMode("hold");
      }
      return;
    }

    if (e.ctrlKey && !e.altKey) {
      if (key === "i") {
        e.preventDefault();
        openImport(document.activeElement as HTMLElement | null);
      } else if (key === "e" && photos.length > 0) {
        e.preventDefault();
        openExport(document.activeElement as HTMLElement | null);
      } else if ((key === "z" || key === "y") && !typing) {
        e.preventDefault();
        if (key === "y" || e.shiftKey) void handleRedo();
        else if (!(removalActive && removal.undoStep())) void handleUndo();
      }
      return;
    }
    if (typing || e.ctrlKey || e.altKey || e.metaKey) return;

    if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && photos.length > 0 && !isRange) {
      e.preventDefault();
      const curIdx = photos.findIndex((p) => p.id === activePhotoId);
      const delta = e.key === "ArrowRight" ? 1 : -1;
      const next = photos[curIdx === -1 ? 0 : (curIdx + delta + photos.length) % photos.length];
      rangeAnchorRef.current = next.id;
      setActivePhotoId(next.id);
      setSelectedIds([next.id]);
      return;
    }
    if (e.repeat) return;

    if (e.key === "Escape") {
      setEyedropperActive(false);
      setObjectPickActive(false);
      setBrushConfig((c) => ({ ...c, active: false }));
      if (removalActive && removal.selection) removal.clear();
      else if (activeToolTab === "crop" || removalActive) handleSelectToolTab("edit");
      return;
    }
    if (e.key === "Enter" && removalActive && !(target instanceof HTMLButtonElement)) {
      e.preventDefault();
      void removal.remove();
      return;
    }

    const panelKeys: Record<string, "left" | "right" | "bottom"> = {
      F6: "bottom",
      F7: "left",
      F8: "right",
    };
    const panel = panelKeys[e.key];
    if (panel) {
      e.preventDefault();
      setPanels((p) => ({ ...p, [panel]: !p[panel] }));
      return;
    }

    if (key === "g") setActiveModule("library");
    else if (key === "d") setActiveModule("develop");
    else if (key === "j") setShowClippingOverlay((v) => !v);
    else if (key === "o" && activeToolTab === "masks") setShowMaskOverlay((v) => !v);
    else if (!activePhoto) return;
    else if (/^[0-5]$/.test(e.key)) void handleSetStars(activePhoto.id, Number(e.key));
    else if (key === "f" || key === "p") {
      void handleToggleFavorite(activePhoto.id, !activePhoto.is_favorite);
    } else if (key === "z") {
      if (zoomMode === "100") showFit();
      else show100();
    } else if (key === "m" || key === "r" || key === "b") {
      setActiveModule("develop");
      toggleToolTab(key === "m" ? "masks" : key === "r" ? "crop" : "remove");
    } else if (key === "w") {
      setActiveModule("develop");
      setEyedropperActive((v) => !v);
    }
  });

  useEffect(() => {
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === holdKeyRef.current) releaseHold();
    };
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", onKeyUp);
    // Switching to another window swallows the key release.
    window.addEventListener("blur", releaseHold);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", releaseHold);
    };
  }, [handleKeyDown, releaseHold]);

  const exportTargetPhotos = useMemo(() => {
    const selected = new Set(selectedIds);
    const sel = photos.filter((p) => selected.has(p.id));
    if (sel.length > 0) return sel;
    return activePhoto ? [activePhoto] : [];
  }, [photos, selectedIds, activePhoto]);

  const handleImported = async (rep: ImportReport) => {
    const first = rep.added_ids[0];
    const list = await refreshCatalog();
    if (!first) return;
    if (list && !list.some((p) => p.id === first)) {
      // The current filters hide what was just imported.
      const all = createDefaultFilter();
      filterRef.current = all;
      setFilter(all);
      await refreshCatalog();
    }
    setActivePhotoId(first);
    setSelectedIds([first]);
  };

  // Identities that never change, so typing or dragging does not re-render every panel.
  const onSelectPhoto = useEvent(handleSelectPhoto);
  const onSetStars = useEvent(handleSetStars);
  const onToggleFavorite = useEvent(handleToggleFavorite);
  const onOpenImport = useEvent(openImport);
  const onOpenExport = useEvent(openExport);
  const onOpenBatchSync = useEvent(handleOpenBatchSync);
  const onOpenRelink = useCallback((photo: PhotoRecord) => setRelinkTarget(photo), []);
  const onOpenPreferences = useCallback((el: HTMLElement | null) => {
    lastFocusTriggerRef.current = el;
    setShowPreferences(true);
  }, []);
  const onToggleBeforeAfter = useCallback(
    () => setBeforeAfterMode((m) => (m === "off" ? "split" : "off")),
    []
  );
  const onCancelThumbQueue = useCallback(
    () => void backend.cancelThumbnailQueue().then(setThumbQueue).catch(() => {}),
    []
  );
  const onResumeThumbQueue = useCallback(
    () => void backend.resumeThumbnailQueue().then(setThumbQueue).catch(() => {}),
    []
  );
  const onShowFit = useEvent(showFit);
  const onShow100 = useEvent(show100);
  const onCreatePreset = useEvent(handleCreatePreset);
  const onApplyPreset = useEvent(handleApplyPreset);
  const onImportPreset = useEvent(handleImportPreset);
  const onExportPreset = useEvent(handleExportPreset);
  const onDeletePreset = useEvent(handleDeletePreset);
  const onUndo = useEvent(handleUndo);
  const onRedo = useEvent(handleRedo);
  const onSelectRevision = useEvent(handleSelectRevision);
  const onRevertLastBatch = useEvent(handleRevertLastBatch);
  const onOpenInDevelop = useCallback((photo: PhotoRecord) => {
    setActivePhotoId(photo.id);
    setActiveModule("develop");
  }, []);
  const onSelectAll = useEvent(() => setSelectedIds(photos.map((p) => p.id)));
  const onRequestRemove = useCallback((ids: string[], trigger: HTMLElement | null) => {
    lastFocusTriggerRef.current = trigger;
    setConfirmRemoveIds(ids);
  }, []);
  const onZoomChange = useCallback(
    (mode: "fit" | "100" | "custom", scale: number, nextPan: { x: number; y: number }) => {
      setZoomMode(mode);
      setZoomScale(scale);
      setPan(nextPan);
    },
    []
  );
  const onSampleEyedropper = useEvent(handleSampleEyedropper);
  const onCommitCrop = useEvent((crop: Recipe["geometry"]["crop"]) => {
    const current = sessionRef.current.recipe;
    void handleCommitRecipe({ ...current, geometry: { ...current.geometry, crop } }, "Recorte");
  });
  const onDetectObjectBox = useEvent(handleDetectObjectBox);
  const onUpdateActiveMaskPreview = useEvent((m: MaskLayer) => handlePreviewRecipe(withMask(m)));
  const onCommitActiveMask = useEvent((m: MaskLayer, label: string) => {
    void handleCommitRecipe(withMask(m), label);
  });
  const onAppendBrushStroke = useEvent(handleAppendBrushStroke);
  const onToggleCropTab = useEvent(() => toggleToolTab("crop"));
  const onToggleMasksTab = useEvent(() => toggleToolTab("masks"));
  const onToggleRemovalTab = useEvent(() => toggleToolTab("remove"));
  const onToggleEyedropper = useCallback(() => setEyedropperActive((v) => !v), []);
  const onRotate90 = useEvent(() => {
    const current = sessionRef.current.recipe;
    void handleCommitRecipe(
      { ...current, geometry: rotateGeometry90(current.geometry, 1) },
      "Girar 90° horario"
    );
  });
  const onSetActiveStars = useEvent((stars: number) => {
    if (activePhoto) void handleSetStars(activePhoto.id, stars);
  });
  const onToggleActiveFavorite = useEvent(() => {
    if (activePhoto) void handleToggleFavorite(activePhoto.id, !activePhoto.is_favorite);
  });
  const onTogglePanel = useCallback(
    (which: "left" | "right" | "bottom") => setPanels((p) => ({ ...p, [which]: !p[which] })),
    []
  );
  const onSelectToolTab = useEvent(handleSelectToolTab);
  const onToggleClippingOverlay = useCallback(() => setShowClippingOverlay((v) => !v), []);
  const onToggleCropFrame = useCallback(() => setCropFrameVisible((v) => !v), []);
  const onInspect100 = useEvent(() => {
    setActiveModule("develop");
    show100();
  });
  const onAutoTone = useEvent(handleAutoTone);
  const onToggleMaskOverlay = useCallback(() => setShowMaskOverlay((v) => !v), []);
  const onDetectAllLayers = useEvent(handleDetectAllLayers);
  const onAddDetectedLayer = useEvent(handleAddDetectedLayer);
  const onAddAllDetectedLayers = useEvent(handleAddAllDetectedLayers);
  const onCreateAutoPerson = useEvent(handleCreateAutoPerson);
  const onCreateAutoSubject = useEvent(handleCreateAutoSubject);
  const onCreateAutoSky = useEvent(handleCreateAutoSky);
  const onToggleObjectPick = useCallback(() => {
    setObjectPickActive((v) => !v);
    setBrushConfig((c) => ({ ...c, active: false }));
  }, []);
  const onCreateRadial = useEvent(() => handleCreateParametricMask("radial"));
  const onCreateLinear = useEvent(() => handleCreateParametricMask("linear"));
  const onCreateBrush = useEvent(() => handleCreateParametricMask("brush"));
  const onCreateLuminance = useEvent(() => handleCreateParametricMask("luminance"));
  const onRedetectMask = useEvent(handleRedetectMask);
  const onChangeBrushConfig = useCallback((cfg: BrushToolConfig) => {
    setBrushConfig(cfg);
    if (cfg.active) setObjectPickActive(false);
  }, []);

  const lastRenderInfo = useMemo(
    () =>
      frame ? { usedGpu: frame.header.used_gpu, elapsedMs: frame.header.elapsed_ms } : null,
    [frame]
  );
  const activeThumbUrl = activePhotoId ? thumbUrls[activePhotoId] ?? null : null;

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
        onOpenImport={onOpenImport}
        onOpenExport={onOpenExport}
        onOpenPreferences={onOpenPreferences}
        beforeAfterMode={beforeAfterMode}
        onToggleBeforeAfter={onToggleBeforeAfter}
        saveState={saveState}
        hasActivePhoto={activePhoto !== null}
        selectedCount={exportTargetPhotos.length}
        thumbQueue={thumbQueue}
        onCancelThumbQueue={onCancelThumbQueue}
        onResumeThumbQueue={onResumeThumbQueue}
      />

      <main className="ml-workspace">
        {panels.left && (
          <LeftPanel
            activePhoto={activePhoto}
            activeThumbUrl={activeThumbUrl}
            zoomMode={zoomMode}
            zoomPercent={viewScale * 100}
            onSetZoomFit={onShowFit}
            onSetZoom100={onShow100}
            lastRenderInfo={lastRenderInfo}
            folders={folders}
            totalPhotoCount={totalPhotoCount}
            filteredCount={photos.length}
            filter={filter}
            onChangeFilter={setFilter}
            presets={presets}
            onCreatePreset={onCreatePreset}
            onApplyPreset={onApplyPreset}
            onImportPreset={onImportPreset}
            onExportPreset={onExportPreset}
            onDeletePreset={onDeletePreset}
            history={history}
            onUndo={onUndo}
            onRedo={onRedo}
            onSelectRevision={onSelectRevision}
            lastBatchOp={lastBatchOp}
            onRevertLastBatch={onRevertLastBatch}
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
              onSelectPhoto={onSelectPhoto}
              onOpenInDevelop={onOpenInDevelop}
              onSelectAll={onSelectAll}
              onSetStars={onSetStars}
              onToggleFavorite={onToggleFavorite}
              onOpenRelink={onOpenRelink}
              onRequestRemove={onRequestRemove}
              onOpenBatchSync={onOpenBatchSync}
              onOpenExport={onOpenExport}
              onOpenImport={onOpenImport}
              onThumbsVisible={handleThumbsVisible}
            />
          ) : (
            <ViewportCanvas
              activePhoto={activePhoto}
              thumbUrl={activeThumbUrl}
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
              removal={removalActive ? removal : null}
              zoomMode={zoomMode}
              zoomScale={zoomScale}
              pan={pan}
              onZoomChange={onZoomChange}
              onViewScaleChange={setViewScale}
              onSampleEyedropper={onSampleEyedropper}
              onCommitCrop={onCommitCrop}
              onDetectObjectBox={onDetectObjectBox}
              onUpdateActiveMaskPreview={onUpdateActiveMaskPreview}
              onCommitActiveMask={onCommitActiveMask}
              onAppendBrushStroke={onAppendBrushStroke}
              onToggleCropMode={onToggleCropTab}
              onToggleMasksTab={onToggleMasksTab}
              onToggleRemovalTab={onToggleRemovalTab}
              onToggleEyedropper={onToggleEyedropper}
              onRotate90={onRotate90}
              onSetStars={onSetActiveStars}
              onToggleFavorite={onToggleActiveFavorite}
              onOpenRelink={onOpenRelink}
              onOpenBatchSync={onOpenBatchSync}
              selectedCount={selectedIds.length}
              panels={panels}
              onTogglePanel={onTogglePanel}
            />
          )}
        </div>

        {panels.right && (
          <RightPanel
            activePhoto={activePhoto}
            recipe={recipe}
            histogram={frame?.header.histogram ?? null}
            activeToolTab={activeToolTab}
            onSelectToolTab={onSelectToolTab}
            showClippingOverlay={showClippingOverlay}
            onToggleClippingOverlay={onToggleClippingOverlay}
            eyedropperActive={eyedropperActive}
            onToggleEyedropper={onToggleEyedropper}
            cropModeActive={cropModeActive}
            onToggleCropMode={onToggleCropFrame}
            onInspect100={onInspect100}
            onAutoTone={onAutoTone}
            onPreviewRecipe={handlePreviewRecipe}
            onCommitRecipe={handleCommitRecipe}
            activeMaskId={activeMaskId}
            showMaskOverlay={showMaskOverlay}
            detectingMask={detectingStatus !== null}
            detectingStatus={detectingStatus}
            detectedLayers={detectedLayers}
            aiStatus={aiStatus}
            objectPickActive={objectPickActive}
            brushConfig={brushConfig}
            onSelectMask={setActiveMaskId}
            onToggleMaskOverlay={onToggleMaskOverlay}
            onDetectAllLayers={onDetectAllLayers}
            onAddDetectedLayer={onAddDetectedLayer}
            onAddAllDetectedLayers={onAddAllDetectedLayers}
            onCreateAutoPerson={onCreateAutoPerson}
            onCreateAutoSubject={onCreateAutoSubject}
            onCreateAutoSky={onCreateAutoSky}
            onToggleObjectPick={onToggleObjectPick}
            onCreateRadial={onCreateRadial}
            onCreateLinear={onCreateLinear}
            onCreateBrush={onCreateBrush}
            onCreateLuminance={onCreateLuminance}
            onRedetectMask={onRedetectMask}
            onChangeBrushConfig={onChangeBrushConfig}
            removal={removal}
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
          onSelectPhoto={onSelectPhoto}
          onThumbsVisible={handleThumbsVisible}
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
          targetPhotos={batchTargets}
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
            await refreshCatalog();
            requestThumbs([updated.id], true);
            if (updated.id === activePhotoIdRef.current) setReloadTick((t) => t + 1);
            pushToast(`Original «${updated.file_name}» vinculado conservando ajustes y estrellas.`);
          }}
        />
      )}

      {showPreferences && (
        <PreferencesDialog
          useMonitorIcc={useMonitorIcc}
          onToggleMonitorIcc={setUseMonitorIcc}
          onEngineUpdated={() => setRenderTick((t) => t + 1)}
          onCachePurged={() => {
            // Thumbnails on screen live in memory; the ones on disk are rebuilt when needed.
            void refreshCatalog();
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
              await refreshCatalog();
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
