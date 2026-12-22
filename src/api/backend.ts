import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import {
  hydrateRecipe,
  type AdjustmentGroup,
  type AiEngineStatus,
  type BatchApplyResult,
  type BatchRevertResult,
  type CacheStats,
  type DecodedRenderFrame,
  type DetectedLayer,
  type DetectedMaskResponse,
  type EngineStatusInfo,
  type ExportBatchSummary,
  type ExportPreviewItem,
  type ExportProgressEvent,
  type ExportSettings,
  type FolderSummary,
  type GeometrySettings,
  type ImportReport,
  type LightSettings,
  type MonitorProfileInfo,
  type PhotoFilter,
  type PhotoRecord,
  type PresetDocument,
  type PresetRecord,
  type Recipe,
  type RemovableCheckResult,
  type RemovableObject,
  type RenderFrameHeader,
  type RevisionRecord,
  type RevisionSummary,
  type SamPointPrompt,
  type ThumbnailQueueStatus,
} from "../types/maralens";
import type { RemovalShape } from "../utils/removalShapes";

export const ALL_PHOTO_EXTENSIONS = [
  "jpg", "jpeg", "jpe", "jfif", "png", "tif", "tiff", "webp", "bmp", "gif", "ico", "tga",
  "ppm", "pgm", "pbm", "pnm", "hdr", "exr", "qoi",
  "heic", "heif", "hif", "avif", "jxl",
  "dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "ori",
  "rw2", "rwl", "pef", "3fr", "fff", "iiq", "srw", "erf", "kdc", "dcr", "dcs", "mef",
  "mos", "mrw", "x3f", "ari", "raw",
];

export function isTauriEnvironment(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

// Commands run concurrently in Rust. Changes to the edit history go through this queue so they reach
// the catalog in the order the user made them, and reads that depend on them wait for their turn.
let pendingEdits: Promise<unknown> = Promise.resolve();

function serializeEdit<T>(run: () => Promise<T>): Promise<T> {
  const result = pendingEdits.then(run);
  pendingEdits = result.catch(() => {});
  return result;
}

async function afterEdits<T>(run: () => Promise<T>): Promise<T> {
  await pendingEdits;
  return run();
}

function hydrateRevision(rev: RevisionRecord): RevisionRecord {
  return { ...rev, recipe: hydrateRecipe(rev.recipe) };
}

interface RawShapes {
  width: number;
  height: number;
  mask_rle: string;
  shadow_rle: string;
}

type RawRemovable = RawShapes & Omit<RemovableObject, "shape" | "shadow">;

function shapesOf({ width, height, mask_rle, shadow_rle }: RawShapes) {
  return {
    shape: { width, height, rle: mask_rle },
    shadow: shadow_rle ? { width, height, rle: shadow_rle } : null,
  };
}

function decodeBinaryRenderResponse(buffer: ArrayBuffer): Omit<DecodedRenderFrame, "geometry"> {
  const view = new DataView(buffer);
  const headerLen = view.getUint32(0, true);
  const headerSlice = new Uint8Array(buffer, 4, headerLen);
  const headerJson = new TextDecoder().decode(headerSlice);
  const header = JSON.parse(headerJson) as RenderFrameHeader;
  const rgba = new Uint8ClampedArray(buffer, 4 + headerLen);
  return { header, rgba };
}

export const backend = {
  async pickImportFiles(): Promise<string[] | null> {
    const res = await openDialog({
      multiple: true,
      directory: false,
      title: "Importar fotografías — MaraLens",
      filters: [
        {
          name: "Todas las fotografías (RAW, JPEG, PNG, TIFF, WebP, HEIC, AVIF, EXR…)",
          extensions: ALL_PHOTO_EXTENSIONS,
        },
      ],
    });
    if (!res) return null;
    return Array.isArray(res) ? res : [res];
  },

  async pickImportFolder(): Promise<string[] | null> {
    const res = await openDialog({
      multiple: false,
      directory: true,
      title: "Seleccionar carpeta de fotografías — MaraLens",
    });
    if (!res) return null;
    return Array.isArray(res) ? res : [res];
  },

  async pickExportDirectory(): Promise<string | null> {
    const res = await openDialog({
      multiple: false,
      directory: true,
      title: "Elegir carpeta de destino para exportación — MaraLens",
    });
    if (!res) return null;
    return Array.isArray(res) ? res[0] ?? null : res;
  },

  async pickRelinkFile(): Promise<string | null> {
    const res = await openDialog({
      multiple: false,
      directory: false,
      title: "Localizar fotografía original movida — MaraLens",
      filters: [
        {
          name: "Fotografías compatibles",
          extensions: ALL_PHOTO_EXTENSIONS,
        },
      ],
    });
    if (!res) return null;
    return Array.isArray(res) ? res[0] ?? null : res;
  },

  async pickPresetImportFile(): Promise<string | null> {
    const res = await openDialog({
      multiple: false,
      directory: false,
      title: "Importar ajuste preestablecido JSON — MaraLens",
      filters: [{ name: "Ajuste MaraLens (JSON)", extensions: ["json"] }],
    });
    if (!res) return null;
    return Array.isArray(res) ? res[0] ?? null : res;
  },

  async pickPresetSaveFile(defaultName: string): Promise<string | null> {
    return saveDialog({
      title: "Exportar ajuste preestablecido JSON — MaraLens",
      defaultPath: `${defaultName}.json`,
      filters: [{ name: "Ajuste MaraLens (JSON)", extensions: ["json"] }],
    });
  },

  async pickDiagnosticsSaveFile(): Promise<string | null> {
    return saveDialog({
      title: "Guardar diagnóstico local sin datos personales — MaraLens",
      defaultPath: "maralens-diagnostico.json",
      filters: [{ name: "Informe JSON", extensions: ["json"] }],
    });
  },

  checkRemovablePaths(paths: string[]): Promise<RemovableCheckResult> {
    return invoke("check_removable_paths", { paths });
  },

  importPaths(paths: string[], includeSubfolders: boolean): Promise<ImportReport> {
    return invoke("import_paths", { paths, includeSubfolders });
  },

  getThumbnailQueueStatus(): Promise<ThumbnailQueueStatus> {
    return invoke("get_thumbnail_queue_status");
  },

  cancelThumbnailQueue(): Promise<ThumbnailQueueStatus> {
    return invoke("cancel_thumbnail_queue");
  },

  resumeThumbnailQueue(): Promise<ThumbnailQueueStatus> {
    return invoke("resume_thumbnail_queue");
  },

  listPhotos(filter: PhotoFilter): Promise<PhotoRecord[]> {
    return afterEdits(() => invoke("list_photos", { filter }));
  },

  getPhoto(photoId: string): Promise<PhotoRecord> {
    return afterEdits(() => invoke("get_photo", { photoId }));
  },

  getTotalPhotoCount(): Promise<number> {
    return invoke("get_total_photo_count");
  },

  listFolders(): Promise<FolderSummary[]> {
    return invoke("list_folders");
  },

  setPhotoStars(photoId: string, stars: number): Promise<void> {
    return invoke("set_photo_stars", { photoId, stars });
  },

  setPhotoFavorite(photoId: string, favorite: boolean): Promise<void> {
    return invoke("set_photo_favorite", { photoId, favorite });
  },

  removePhotos(photoIds: string[]): Promise<number> {
    return invoke("remove_photos", { photoIds });
  },

  relinkPhoto(
    photoId: string,
    newPath: string,
    forceMismatch: boolean
  ): Promise<PhotoRecord> {
    return invoke("relink_photo", { photoId, newPath, forceMismatch });
  },

  async getPhotoRecipe(photoId: string): Promise<Recipe> {
    const raw = await afterEdits(() => invoke<Partial<Recipe>>("get_photo_recipe", { photoId }));
    return hydrateRecipe(raw);
  },

  getPhotoHistory(photoId: string): Promise<RevisionSummary[]> {
    return afterEdits(() => invoke("get_photo_history", { photoId }));
  },

  commitRecipe(photoId: string, recipe: Recipe, label: string): Promise<RevisionSummary> {
    return serializeEdit(() => invoke("commit_recipe", { photoId, recipe, label }));
  },

  async undoPhoto(photoId: string): Promise<RevisionRecord | null> {
    const rev = await serializeEdit(() =>
      invoke<RevisionRecord | null>("undo_photo", { photoId })
    );
    return rev && hydrateRevision(rev);
  },

  async redoPhoto(photoId: string): Promise<RevisionRecord | null> {
    const rev = await serializeEdit(() =>
      invoke<RevisionRecord | null>("redo_photo", { photoId })
    );
    return rev && hydrateRevision(rev);
  },

  async selectRevision(photoId: string, revisionId: string): Promise<RevisionRecord> {
    const rev = await serializeEdit(() =>
      invoke<RevisionRecord>("select_revision", { photoId, revisionId })
    );
    return hydrateRevision(rev);
  },

  async renderPhotoBinary(params: {
    photoId: string;
    recipe: Recipe;
    requestSeq: number;
    maxLongEdge: number | null;
    isReducedView: boolean;
    showOriginal: boolean;
    useMonitorIcc: boolean;
    overlayMaskId?: string | null;
  }): Promise<DecodedRenderFrame> {
    const raw = await invoke<ArrayBuffer>("render_photo_binary", {
      photoId: params.photoId,
      recipe: params.recipe,
      requestSeq: params.requestSeq,
      maxLongEdge: params.maxLongEdge,
      isReducedView: params.isReducedView,
      showOriginal: params.showOriginal,
      useMonitorIcc: params.useMonitorIcc,
      overlayMaskId: params.overlayMaskId ?? null,
    });
    return { ...decodeBinaryRenderResponse(raw), geometry: params.recipe.geometry };
  },

  async getThumbnailBlobUrl(photoId: string): Promise<string> {
    const raw = await afterEdits(() =>
      invoke<ArrayBuffer>("get_thumbnail_binary", { photoId })
    );
    const blob = new Blob([raw], { type: "image/jpeg" });
    return URL.createObjectURL(blob);
  },

  sampleWbEyedropper(
    photoId: string,
    recipe: Recipe,
    normX: number,
    normY: number
  ): Promise<[number, number]> {
    return invoke("sample_wb_eyedropper", { photoId, recipe, normX, normY });
  },

  preloadPhotoPreviews(photoIds: string[]): Promise<void> {
    return invoke("preload_photo_previews", { photoIds });
  },

  getAiEngineStatus(): Promise<AiEngineStatus> {
    return invoke("get_ai_engine_status");
  },

  /**
   * What can be erased with one click. Without `detailed` it answers sooner, with silhouettes that are
   * less precise for small objects. A newer search makes this one fail.
   */
  async detectRemovableObjects(photoId: string, detailed: boolean): Promise<RemovableObject[]> {
    const found = await afterEdits(() =>
      invoke<RawRemovable[]>("detect_removable_objects", { photoId, detailed })
    );
    return found.map((o) => ({
      id: o.id,
      label: o.label,
      category: o.category,
      coverage_pct: o.coverage_pct,
      ...shapesOf(o),
    }));
  },

  /** Object under a point, or inside a box around it, in photo space. */
  async selectObjectToRemove(
    photoId: string,
    x: number,
    y: number,
    boxW: number,
    boxH: number
  ): Promise<{ shape: RemovalShape; shadow: RemovalShape | null } | null> {
    const found = await afterEdits(() =>
      invoke<RawShapes & { coverage_pct: number }>("select_object_to_remove", { photoId, x, y, boxW, boxH })
    );
    return found.coverage_pct > 0 ? shapesOf(found) : null;
  },

  /** Computes what the recipe erases, so that showing and saving it is immediate. */
  prepareRemovals(photoId: string, recipe: Recipe): Promise<void> {
    return invoke("prepare_removals", { photoId, recipe });
  },

  /** Loads the removal model ahead of its first use. */
  warmUpRemoval(): Promise<void> {
    return invoke("warm_up_removal");
  },

  detectAllAiLayers(photoId: string, feather: number): Promise<DetectedLayer[]> {
    return invoke("detect_all_ai_layers", { photoId, feather });
  },

  detectMaskPerson(
    photoId: string,
    sensitivity: number,
    feather: number
  ): Promise<DetectedMaskResponse> {
    return invoke("detect_mask_person", { photoId, sensitivity, feather });
  },

  detectMaskSubject(
    photoId: string,
    sensitivity: number,
    feather: number
  ): Promise<DetectedMaskResponse> {
    return invoke("detect_mask_subject", { photoId, sensitivity, feather });
  },

  detectMaskSky(
    photoId: string,
    sensitivity: number,
    feather: number
  ): Promise<DetectedMaskResponse> {
    return invoke("detect_mask_sky", { photoId, sensitivity, feather });
  },

  detectMaskObject(
    photoId: string,
    seedX: number,
    seedY: number,
    boxW: number,
    boxH: number,
    sensitivity: number,
    feather: number,
    extraPoints?: SamPointPrompt[]
  ): Promise<DetectedMaskResponse> {
    return invoke("detect_mask_object", {
      photoId,
      seedX,
      seedY,
      boxW,
      boxH,
      extraPoints: extraPoints ?? null,
      sensitivity,
      feather,
    });
  },

  computeAutoTone(photoId: string, geometry: GeometrySettings): Promise<LightSettings> {
    return invoke("compute_auto_tone", { photoId, geometry });
  },

  listPresets(): Promise<PresetRecord[]> {
    return invoke("list_presets");
  },

  savePreset(doc: PresetDocument): Promise<PresetRecord> {
    return invoke("save_preset", { doc });
  },

  deletePreset(presetId: string): Promise<void> {
    return invoke("delete_preset", { presetId });
  },

  readPresetFileAndImport(path: string): Promise<PresetRecord> {
    return invoke("read_preset_file_and_import", { path });
  },

  writePresetToFile(presetId: string, destPath: string): Promise<void> {
    return invoke("write_preset_to_file", { presetId, destPath });
  },

  applyGroupsBatch(
    sourceRecipe: Recipe,
    groups: AdjustmentGroup[],
    targetPhotoIds: string[],
    label: string
  ): Promise<BatchApplyResult> {
    return serializeEdit(() =>
      invoke("apply_groups_batch", { sourceRecipe, groups, targetPhotoIds, label })
    );
  },

  revertBatchOperation(batchOpId: string): Promise<BatchRevertResult> {
    return serializeEdit(() => invoke("revert_batch_operation", { batchOpId }));
  },

  previewExport(photoIds: string[], settings: ExportSettings): Promise<ExportPreviewItem[]> {
    return invoke("preview_export", { photoIds, settings });
  },

  startExport(photoIds: string[], settings: ExportSettings): Promise<ExportBatchSummary> {
    return afterEdits(() => invoke("start_export", { photoIds, settings }));
  },

  cancelExport(): Promise<void> {
    return invoke("cancel_export");
  },

  getCacheStats(): Promise<CacheStats> {
    return invoke("get_cache_stats");
  },

  purgeCache(): Promise<CacheStats> {
    return invoke("purge_cache");
  },

  getEngineStatus(): Promise<EngineStatusInfo> {
    return invoke("get_engine_status");
  },

  setGpuEnabled(enabled: boolean): Promise<EngineStatusInfo> {
    return invoke("set_gpu_enabled", { enabled });
  },

  refreshMonitorProfile(monitorName?: string): Promise<MonitorProfileInfo> {
    return invoke("refresh_monitor_profile", { monitorName: monitorName ?? null });
  },

  getSanitizedDiagnostics(): Promise<string> {
    return invoke("get_sanitized_diagnostics");
  },

  exportDiagnosticsFile(destPath: string): Promise<void> {
    return invoke("export_diagnostics_file", { destPath });
  },

  onThumbnailReady(cb: (photoId: string) => void): Promise<UnlistenFn> {
    return listen<string>("thumbnail-ready", (ev) => cb(ev.payload));
  },

  onThumbnailQueueStatus(cb: (status: ThumbnailQueueStatus) => void): Promise<UnlistenFn> {
    return listen<ThumbnailQueueStatus>("thumbnail-queue-status", (ev) => cb(ev.payload));
  },

  onExportProgress(cb: (ev: ExportProgressEvent) => void): Promise<UnlistenFn> {
    return listen<ExportProgressEvent>("export-progress", (ev) => cb(ev.payload));
  },

  onFileDrop(cb: (paths: string[]) => void): Promise<UnlistenFn> {
    return listen<{ paths: string[] }>("tauri://drag-drop", (ev) => {
      if (ev.payload?.paths?.length) cb(ev.payload.paths);
    });
  },
};
