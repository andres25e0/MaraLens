use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use maralens_engine::{
    compute_auto_tone as engine_auto_tone, decode_to_linear, decode_to_linear_preview,
    execute_export_batch, eyedropper_wb_from_linear_rgb, geometry_output_dims, is_removable_drive,
    preview_export_plan, sample_patch_from_rgb, AdjustmentGroup, AiEngineStatus,
    AiSegmentationEngine, AuthorizedScope, BatchApplyResult, BatchRevertResult, CacheStats,
    Catalog, DetectedLayer, DetectedMask, RemovableObject, DiagnosticLog, DiagnosticReport, EngineError,
    ExportBatchSummary, ExportItemOutcome, ExportSettings, ExportTaskInput, FolderSummary,
    GeometrySettings, HistogramData, ImportPlan, ImportReport, LightSettings, LinearImage,
    OutputColorProfile, PhotoFilter, PhotoRecord, PresetDocument, PresetRecord, Recipe,
    RenderEngine, RenderOptions, RevisionRecord, RevisionSummary, SamPointPrompt,
};
use serde::{Deserialize, Serialize};
use tauri::{ipc::Response, AppHandle, Emitter, State, WebviewWindow};

use crate::cache::{
    compute_vram_cache_key, enqueue_thumbnails, ensure_thumbnail, spawn_thumbnail_worker,
    CachedSource, TwoTierSourceCache, PREVIEW_LONG_EDGE,
};
use crate::removals::{RemovalStore, ResolvedRemovals};
use crate::monitor::{query_monitor_profile, LoadedMonitorProfile, MonitorProfileInfo};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThumbnailQueueStatus {
    pub running: bool,
    pub cancelled: bool,
    pub total: usize,
    pub completed: usize,
    pub pending: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatusInfo {
    pub app_version: String,
    pub engine_version: u32,
    pub gpu_enabled: bool,
    pub backend_name: String,
    pub monitor: MonitorProfileInfo,
    pub telemetry_enabled: bool,
    pub ai: AiEngineStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderFrameHeader {
    pub photo_id: String,
    pub request_seq: u64,
    pub width: u32,
    pub height: u32,
    pub base_width: u32,
    pub base_height: u32,
    pub histogram: HistogramData,
    pub used_gpu: bool,
    pub elapsed_ms: f64,
    pub is_reduced_view: bool,
    pub monitor_profile: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedMaskResponse {
    pub width: u16,
    pub height: u16,
    /// Bitmap in base64, exactly as recipes store it.
    pub alpha: String,
    /// Share of the photo clearly inside the mask (0..=100).
    pub coverage_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportProgressEvent {
    pub current: usize,
    pub total: usize,
    pub outcome: ExportItemOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemovableCheckResult {
    pub has_removable: bool,
    pub removable_paths: Vec<String>,
}

/// Cloneable shared handle so async commands can safely run blocking work off the UI thread (RNF06).
#[derive(Clone)]
pub struct AppState {
    pub catalog: Arc<Mutex<Catalog>>,
    pub scope: Arc<AuthorizedScope>,
    pub render_engine: Arc<RenderEngine>,
    pub ai_engine: Arc<AiSegmentationEngine>,
    pub source_cache: Arc<Mutex<TwoTierSourceCache>>,
    pub removals: Arc<RemovalStore>,
    /// Number of the latest search for removable objects.
    object_search: Arc<AtomicUsize>,
    pub diagnostics: Arc<DiagnosticLog>,
    pub monitor_profile: Arc<Mutex<LoadedMonitorProfile>>,
    pub thumb_pending: Arc<Mutex<VecDeque<String>>>,
    pub thumb_inflight: Arc<Mutex<HashSet<String>>>,
    pub thumb_running: Arc<AtomicBool>,
    pub thumb_cancel: Arc<AtomicBool>,
    pub thumb_total: Arc<AtomicUsize>,
    pub thumb_completed: Arc<AtomicUsize>,
    /// One lock per photo being decoded, so concurrent requests share a single decode.
    decode_gates: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    /// Neighbor photos waiting to be pre-warmed; a new request replaces the previous one.
    preload_pending: Arc<Mutex<VecDeque<String>>>,
    preload_running: Arc<AtomicBool>,
    pub export_cancel: Arc<AtomicBool>,
}

pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl AppState {
    pub fn initialize(app_data_dir: PathBuf, models_dir: Option<PathBuf>) -> Result<Self, String> {
        let db_path = app_data_dir.join("catalog.sqlite");
        let cache_dir = app_data_dir.join("cache");
        let catalog = Catalog::open(&db_path, &cache_dir).map_err(|e| e.to_string())?;
        let scope = AuthorizedScope::new();
        let _ = scope.allow_read_dir(&app_data_dir);
        let _ = scope.allow_write_dir(&app_data_dir);

        if let Ok(folders) = catalog.list_folders() {
            for f in folders {
                let _ = scope.allow_read_dir(Path::new(&f.folder_path));
            }
        }

        let monitor_profile = query_monitor_profile(None);

        Ok(Self {
            catalog: Arc::new(Mutex::new(catalog)),
            scope: Arc::new(scope),
            render_engine: Arc::new(RenderEngine::new(true)),
            ai_engine: Arc::new(AiSegmentationEngine::new(models_dir)),
            object_search: Arc::default(),
            source_cache: Arc::new(Mutex::new(TwoTierSourceCache::new(24))),
            removals: Arc::default(),
            diagnostics: Arc::new(DiagnosticLog::new()),
            monitor_profile: Arc::new(Mutex::new(monitor_profile)),
            thumb_pending: Arc::new(Mutex::new(VecDeque::new())),
            thumb_inflight: Arc::new(Mutex::new(HashSet::new())),
            thumb_running: Arc::new(AtomicBool::new(false)),
            thumb_cancel: Arc::new(AtomicBool::new(false)),
            thumb_total: Arc::new(AtomicUsize::new(0)),
            thumb_completed: Arc::new(AtomicUsize::new(0)),
            decode_gates: Arc::new(Mutex::new(HashMap::new())),
            preload_pending: Arc::new(Mutex::new(VecDeque::new())),
            preload_running: Arc::new(AtomicBool::new(false)),
            export_cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(crate) fn record_err(&self, module: &str, err: EngineError) -> String {
        self.diagnostics.record(module, &err);
        format!("[{}] {}", err.code(), err)
    }

    /// Validated path of a photo plus the long edge of the original file.
    fn resolve_photo_source(&self, photo_id: &str) -> Result<(PathBuf, u32), String> {
        let photo = lock_unpoisoned(&self.catalog)
            .get_photo(photo_id)
            .map_err(|e| self.record_err("catalog", e))?;
        if photo.is_missing {
            return Err(self.record_err("decode", EngineError::PhotoMissing));
        }
        let path = self
            .scope
            .validate_read_path(Path::new(&photo.path))
            .map_err(|e| self.record_err("security", e))?;
        Ok((path, photo.width.max(photo.height)))
    }

    /// Runs `load` for one photo at a time per `gate`; whoever waited finds the result in `cached`.
    fn load_once<C, L>(&self, gate: String, cached: C, load: L) -> Result<Arc<Mutex<CachedSource>>, String>
    where
        C: Fn() -> Option<Arc<Mutex<CachedSource>>>,
        L: FnOnce() -> Result<Arc<Mutex<CachedSource>>, String>,
    {
        if let Some(hit) = cached() {
            return Ok(hit);
        }
        let lock = lock_unpoisoned(&self.decode_gates)
            .entry(gate.clone())
            .or_default()
            .clone();
        let _turn = lock_unpoisoned(&lock);
        if let Some(hit) = cached() {
            return Ok(hit);
        }
        let result = load();
        lock_unpoisoned(&self.decode_gates).remove(&gate);
        result
    }

    /// Loads or retrieves the lightweight 1600px EXIF-oriented linear preview (~16 MB RAM, 24-photo LRU!).
    pub(crate) fn load_preview_entry(
        &self,
        photo_id: &str,
    ) -> Result<Arc<Mutex<CachedSource>>, String> {
        self.load_once(
            format!("preview:{photo_id}"),
            || lock_unpoisoned(&self.source_cache).get_preview(photo_id),
            || {
                let (path, original_long_edge) = self.resolve_photo_source(photo_id)?;
                let image = decode_to_linear_preview(&path, PREVIEW_LONG_EDGE)
                    .map_err(|e| self.record_err("decode", e))?;
                Ok(lock_unpoisoned(&self.source_cache).insert_preview(
                    photo_id.to_string(),
                    CachedSource::preview(image, original_long_edge),
                ))
            },
        )
    }

    /// Lazy-loads full native resolution ONLY when zooming 100% or heavily cropping beyond 1600px!
    pub(crate) fn load_full_entry(
        &self,
        photo_id: &str,
    ) -> Result<Arc<Mutex<CachedSource>>, String> {
        self.load_once(
            format!("full:{photo_id}"),
            || lock_unpoisoned(&self.source_cache).get_full(photo_id),
            || {
                let (path, _) = self.resolve_photo_source(photo_id)?;
                let image = decode_to_linear(&path).map_err(|e| self.record_err("decode", e))?;
                Ok(lock_unpoisoned(&self.source_cache)
                    .insert_full(photo_id.to_string(), CachedSource::full_resolution(image)))
            },
        )
    }

    /// Whether the 1600px preview has enough detail for this render.
    fn preview_suffices(
        &self,
        photo_id: &str,
        preview: &CachedSource,
        geometry: &GeometrySettings,
        max_long_edge: Option<u32>,
        is_reduced_view: bool,
    ) -> bool {
        if preview.original_long_edge <= PREVIEW_LONG_EDGE {
            return true; // The preview already holds every pixel of the file.
        }
        let Some(limit) = max_long_edge.filter(|&limit| limit <= PREVIEW_LONG_EDGE) else {
            return false;
        };
        let (base_w, base_h) = preview.dims();
        let (crop_w, crop_h) = geometry_output_dims(base_w, base_h, geometry);
        if crop_w.max(crop_h) as f32 >= limit as f32 * 0.85 {
            return true;
        }
        // Deep crop: worth the full-resolution decode, but never make a slider drag wait for it.
        is_reduced_view && !lock_unpoisoned(&self.source_cache).has_full(photo_id)
    }

    pub(crate) fn render_binary_payload(
        &self,
        photo_id: String,
        recipe: Recipe,
        request_seq: u64,
        max_long_edge: Option<u32>,
        is_reduced_view: bool,
        show_original: bool,
        use_monitor_icc: bool,
        overlay_mask_id: Option<String>,
    ) -> Result<Vec<u8>, String> {
        recipe
            .validate()
            .map_err(|e| self.record_err("recipe", e))?;

        // The original shows the photo as it was taken, with every object in place.
        let removals = if show_original {
            Arc::new(ResolvedRemovals::default())
        } else {
            self.resolve_removals(&photo_id, &recipe.removals)
                .map_err(|e| self.record_err("removal", e))?
        };
        let preview_arc = self.load_preview_entry(&photo_id)?;
        let from_preview = {
            let mut preview = lock_unpoisoned(&preview_arc);
            preview.set_removals(&removals);
            self.preview_suffices(
                &photo_id,
                &preview,
                &recipe.geometry,
                max_long_edge,
                is_reduced_view,
            )
            .then(|| {
                let image = preview.prepared(&recipe.geometry, max_long_edge);
                (preview.source_id, preview.dims(), image)
            })
        };
        let (source_id, base_dims, prepared) = match from_preview {
            Some(found) => found,
            None => {
                let full_arc = self.load_full_entry(&photo_id)?;
                let mut full = lock_unpoisoned(&full_arc);
                full.set_removals(&removals);
                let image = full.prepared(&recipe.geometry, max_long_edge);
                (full.source_id, full.dims(), image)
            }
        };

        let effective_recipe = if show_original {
            let mut orig = Recipe::default();
            orig.geometry = recipe.geometry.clone();
            orig
        } else {
            recipe
        };

        let (target_icc, monitor_profile_name) = {
            let guard = lock_unpoisoned(&self.monitor_profile);
            if use_monitor_icc && guard.info.has_custom_icc {
                (guard.icc_bytes.clone(), guard.info.profile_name.clone())
            } else {
                (None, guard.info.profile_name.clone())
            }
        };

        let options = RenderOptions {
            max_long_edge,
            target_icc,
            output_profile: OutputColorProfile::Srgb,
            is_reduced_view,
            tile_size: Some(512),
            overlay_mask_id: if show_original { None } else { overlay_mask_id },
            base_photo_dims: Some(base_dims),
            camera_archetype: prepared.metadata.camera_archetype,
            detected_color_space: prepared.metadata.detected_color_space,
        };

        let cache_key = compute_vram_cache_key(
            source_id,
            removals.variant,
            &effective_recipe.geometry,
            prepared.width,
            prepared.height,
        );
        let frame = self.render_engine.render_prepared_cached(
            cache_key,
            prepared.width,
            prepared.height,
            &prepared.rgb,
            prepared.alpha.as_deref(),
            &effective_recipe,
            &options,
        );

        let header = RenderFrameHeader {
            photo_id,
            request_seq,
            width: frame.width,
            height: frame.height,
            base_width: base_dims.0,
            base_height: base_dims.1,
            histogram: frame.histogram,
            used_gpu: frame.used_gpu,
            elapsed_ms: frame.elapsed_ms,
            is_reduced_view,
            monitor_profile: monitor_profile_name,
        };
        let header_bytes = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
        let header_len = (header_bytes.len() as u32).to_le_bytes();

        let mut payload = Vec::with_capacity(4 + header_bytes.len() + frame.rgba8.len());
        payload.extend_from_slice(&header_len);
        payload.extend_from_slice(&header_bytes);
        payload.extend_from_slice(&frame.rgba8);
        Ok(payload)
    }

    pub(crate) fn thumbnail_queue_snapshot(&self) -> ThumbnailQueueStatus {
        let pending = lock_unpoisoned(&self.thumb_pending).len();
        ThumbnailQueueStatus {
            running: self.thumb_running.load(Ordering::SeqCst),
            cancelled: self.thumb_cancel.load(Ordering::SeqCst),
            total: self.thumb_total.load(Ordering::SeqCst),
            completed: self.thumb_completed.load(Ordering::SeqCst),
            pending,
        }
    }
}

// ============================================================================
// TAURI COMMANDS (Heavy I/O & Compute run async off the UI thread!)
// ============================================================================

#[tauri::command(async)]
pub fn check_removable_paths(paths: Vec<String>) -> RemovableCheckResult {
    let mut removable_paths = Vec::new();
    for p in paths {
        if is_removable_drive(Path::new(&p)) {
            removable_paths.push(p);
        }
    }
    RemovableCheckResult {
        has_removable: !removable_paths.is_empty(),
        removable_paths,
    }
}

#[tauri::command]
pub async fn import_paths(
    app: AppHandle,
    state: State<'_, AppState>,
    paths: Vec<String>,
    include_subfolders: bool,
) -> Result<ImportReport, String> {
    let st = state.inner().clone();
    let report = tauri::async_runtime::spawn_blocking(move || {
        let path_bufs: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
        for pb in &path_bufs {
            if pb.is_dir() {
                let _ = st.scope.allow_read_dir(pb);
            } else if pb.is_file() {
                let _ = st.scope.allow_read_file(pb);
            }
        }
        // Reading the files can take minutes: only lock the catalog before and after, never during it.
        let known_keys = lock_unpoisoned(&st.catalog)
            .all_original_path_keys()
            .map_err(|e| st.record_err("import", e))?;
        let inspected =
            ImportPlan::discover(&path_bufs, include_subfolders, &known_keys).inspect();
        lock_unpoisoned(&st.catalog)
            .commit_import(inspected)
            .map_err(|e| st.record_err("import", e))
    })
    .await
    .map_err(|e| format!("Error de hilo al importar: {}", e))??;

    if !report.added_ids.is_empty() {
        enqueue_thumbnails(app, state.inner().clone(), &report.added_ids);
    }

    Ok(report)
}

#[tauri::command]
pub fn get_thumbnail_queue_status(state: State<'_, AppState>) -> ThumbnailQueueStatus {
    state.thumbnail_queue_snapshot()
}

#[tauri::command]
pub fn cancel_thumbnail_queue(state: State<'_, AppState>) -> ThumbnailQueueStatus {
    state.thumb_cancel.store(true, Ordering::SeqCst);
    state.thumbnail_queue_snapshot()
}

#[tauri::command]
pub fn resume_thumbnail_queue(app: AppHandle, state: State<'_, AppState>) -> ThumbnailQueueStatus {
    state.thumb_cancel.store(false, Ordering::SeqCst);
    spawn_thumbnail_worker(app, state.inner().clone());
    state.thumbnail_queue_snapshot()
}

#[tauri::command(async)]
pub fn list_photos(state: State<'_, AppState>, filter: PhotoFilter) -> Result<Vec<PhotoRecord>, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.list_photos(&filter)
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command(async)]
pub fn get_photo(state: State<'_, AppState>, photo_id: String) -> Result<PhotoRecord, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.get_photo(&photo_id)
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command(async)]
pub fn get_total_photo_count(state: State<'_, AppState>) -> Result<usize, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.total_photo_count()
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command(async)]
pub fn list_folders(state: State<'_, AppState>) -> Result<Vec<FolderSummary>, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.list_folders()
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command(async)]
pub fn set_photo_stars(state: State<'_, AppState>, photo_id: String, stars: u8) -> Result<(), String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.set_stars(&photo_id, stars)
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command(async)]
pub fn set_photo_favorite(
    state: State<'_, AppState>,
    photo_id: String,
    favorite: bool,
) -> Result<(), String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.set_favorite(&photo_id, favorite)
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command(async)]
pub fn remove_photos(state: State<'_, AppState>, photo_ids: Vec<String>) -> Result<usize, String> {
    for id in &photo_ids {
        lock_unpoisoned(&state.source_cache).evict(id);
    }
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.remove_photos(&photo_ids)
        .map_err(|e| state.record_err("catalog", e))
}

#[tauri::command]
pub async fn relink_photo(
    state: State<'_, AppState>,
    photo_id: String,
    new_path: String,
    force_mismatch: bool,
) -> Result<PhotoRecord, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let pb = PathBuf::from(&new_path);
        let _ = st.scope.allow_read_file(&pb);
        let relinked = lock_unpoisoned(&st.catalog)
            .relink_photo(&photo_id, &pb, force_mismatch)
            .map_err(|e| st.record_err("relink", e))?;
        lock_unpoisoned(&st.source_cache).evict(&photo_id);
        Ok(relinked)
    })
    .await
    .map_err(|e| format!("Error de hilo al vincular: {}", e))?
}

#[tauri::command(async)]
pub fn get_photo_recipe(state: State<'_, AppState>, photo_id: String) -> Result<Recipe, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.get_active_recipe(&photo_id)
        .map(|(_, _, r)| r)
        .map_err(|e| state.record_err("recipe", e))
}

#[tauri::command(async)]
pub fn get_photo_history(
    state: State<'_, AppState>,
    photo_id: String,
) -> Result<Vec<RevisionSummary>, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.list_history(&photo_id)
        .map_err(|e| state.record_err("history", e))
}

#[tauri::command(async)]
pub fn commit_recipe(
    state: State<'_, AppState>,
    photo_id: String,
    recipe: Recipe,
    label: String,
) -> Result<RevisionSummary, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.commit_recipe(&photo_id, &recipe, &label)
        .map(RevisionSummary::from)
        .map_err(|e| state.record_err("recipe", e))
}

#[tauri::command(async)]
pub fn undo_photo(
    state: State<'_, AppState>,
    photo_id: String,
) -> Result<Option<RevisionRecord>, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.undo(&photo_id)
        .map_err(|e| state.record_err("history", e))
}

#[tauri::command(async)]
pub fn redo_photo(
    state: State<'_, AppState>,
    photo_id: String,
) -> Result<Option<RevisionRecord>, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.redo(&photo_id)
        .map_err(|e| state.record_err("history", e))
}

#[tauri::command(async)]
pub fn select_revision(
    state: State<'_, AppState>,
    photo_id: String,
    revision_id: String,
) -> Result<RevisionRecord, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.select_revision(&photo_id, &revision_id)
        .map_err(|e| state.record_err("history", e))
}

/// Silently pre-warms lightweight 1600px previews for neighbor filmstrip photos in background!
#[tauri::command]
pub fn preload_photo_previews(state: State<'_, AppState>, photo_ids: Vec<String>) {
    // Only the latest neighbors matter: skimming the filmstrip must not pile up decodes.
    *lock_unpoisoned(&state.preload_pending) = photo_ids.into_iter().take(3).collect();
    if state.preload_running.swap(true, Ordering::SeqCst) {
        return;
    }
    let st = state.inner().clone();
    std::thread::spawn(move || loop {
        let next = {
            let mut pending = lock_unpoisoned(&st.preload_pending);
            let next = pending.pop_front();
            if next.is_none() {
                // Cleared while holding the queue lock, so a new request cannot slip in unnoticed.
                st.preload_running.store(false, Ordering::SeqCst);
            }
            next
        };
        let Some(id) = next else {
            break;
        };
        if !lock_unpoisoned(&st.source_cache).has_preview(&id) {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                st.load_preview_entry(&id).is_ok()
            }));
        }
    });
}

/// Async Binary IPC render command using persistent RTX 2050 VRAM + 24-photo lightweight pyramid!
#[tauri::command]
pub async fn render_photo_binary(
    state: State<'_, AppState>,
    photo_id: String,
    recipe: Recipe,
    request_seq: u64,
    max_long_edge: Option<u32>,
    is_reduced_view: bool,
    show_original: bool,
    use_monitor_icc: bool,
    overlay_mask_id: Option<String>,
) -> Result<Response, String> {
    let st = state.inner().clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        st.render_binary_payload(
            photo_id,
            recipe,
            request_seq,
            max_long_edge,
            is_reduced_view,
            show_original,
            use_monitor_icc,
            overlay_mask_id,
        )
    })
    .await
    .map_err(|e| format!("Error de hilo al renderizar: {}", e))??;

    Ok(Response::new(payload))
}

/// Async Binary IPC thumbnail loader with deduplication against the background thumbnail queue!
#[tauri::command]
pub async fn get_thumbnail_binary(
    state: State<'_, AppState>,
    photo_id: String,
) -> Result<Response, String> {
    let st = state.inner().clone();
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        let path =
            ensure_thumbnail(&st, &photo_id).map_err(|e| st.record_err("thumbnail", e))?;
        std::fs::read(&path).map_err(|e| st.record_err("cache", EngineError::from_io(e)))
    })
    .await
    .map_err(|e| format!("Error de hilo en miniatura: {}", e))??;

    Ok(Response::new(bytes))
}

/// White balance gray eyedropper sampler (RF20). Uses lightweight preview cache!
#[tauri::command]
pub async fn sample_wb_eyedropper(
    state: State<'_, AppState>,
    photo_id: String,
    recipe: Recipe,
    norm_x: f32,
    norm_y: f32,
) -> Result<(f32, f32), String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let removals = st
            .resolve_removals(&photo_id, &recipe.removals)
            .map_err(|e| st.record_err("wb_eyedropper", e))?;
        let preview_arc = st.load_preview_entry(&photo_id)?;
        let view = {
            let mut preview = lock_unpoisoned(&preview_arc);
            preview.set_removals(&removals);
            preview.prepared(&recipe.geometry, Some(PREVIEW_LONG_EDGE))
        };
        let patch = sample_patch_from_rgb(view.width, view.height, &view.rgb, norm_x, norm_y);
        eyedropper_wb_from_linear_rgb(patch[0], patch[1], patch[2])
            .map_err(|e| st.record_err("wb_eyedropper", e))
    })
    .await
    .map_err(|e| format!("Error de hilo en cuentagotas: {}", e))?
}

// ============================================================================
// LOCAL NEURAL AI SEGMENTATION & LAYER DISCOVERY (100% OFFLINE ONNX + DIRECTML!)
// All AI masks run on the EXIF-oriented base photograph (photo_space = true) so
// rotating 90°, straightening at any angle, or cropping rotates every mask cleanly!
// ============================================================================

/// Base photo plus the key AI results are cached under (changes if the photo is relinked). Objects
/// already erased are not in it, so they are never detected again.
fn load_base_photo_for_ai(
    state: &AppState,
    photo_id: &str,
) -> Result<(String, Arc<LinearImage>), String> {
    let recipe = lock_unpoisoned(&state.catalog)
        .get_active_recipe(photo_id)
        .map_err(|e| state.record_err("ai", e))?
        .2;
    let removals = state
        .resolve_removals(photo_id, &recipe.removals)
        .map_err(|e| state.record_err("ai", e))?;
    let preview_arc = state.load_preview_entry(photo_id)?;
    let mut p = lock_unpoisoned(&preview_arc);
    p.set_removals(&removals);
    Ok((format!("{}#{}#{}", photo_id, p.source_id, p.variant), p.image.clone()))
}

impl From<DetectedMask> for DetectedMaskResponse {
    fn from(det: DetectedMask) -> Self {
        let inside = det.alpha.iter().filter(|&&a| a > 100).count();
        Self {
            width: det.width,
            height: det.height,
            coverage_pct: inside as f32 * 100.0 / det.alpha.len().max(1) as f32,
            alpha: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &det.alpha),
        }
    }
}

#[tauri::command(async)]
pub fn get_ai_engine_status(state: State<'_, AppState>) -> AiEngineStatus {
    state.ai_engine.status()
}

/// Discovers ALL semantic & instance layers in the photo (Persona 1, Persona 2, Cielo, Objetos, Fondo...)!
#[tauri::command]
pub async fn detect_all_ai_layers(
    state: State<'_, AppState>,
    photo_id: String,
    feather: f32,
) -> Result<Vec<DetectedLayer>, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        Ok(st.ai_engine.detect_all_layers(&photo_key, &img, feather))
    })
    .await
    .map_err(|e| format!("Error al detectar capas IA: {}", e))?
}

/// High-accuracy neural Person cutout (detector + SAM 2.1 + MODNet hair matting) in photo-space!
#[tauri::command]
pub async fn detect_mask_person(
    state: State<'_, AppState>,
    photo_id: String,
    sensitivity: f32,
    feather: f32,
) -> Result<DetectedMaskResponse, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        let det = st
            .ai_engine
            .detect_person(&photo_key, &img, sensitivity, feather);
        Ok(det.into())
    })
    .await
    .map_err(|e| format!("Error al detectar persona: {}", e))?
}

#[tauri::command]
pub async fn detect_mask_subject(
    state: State<'_, AppState>,
    photo_id: String,
    sensitivity: f32,
    feather: f32,
) -> Result<DetectedMaskResponse, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        let det = st
            .ai_engine
            .detect_subject(&photo_key, &img, sensitivity, feather);
        Ok(det.into())
    })
    .await
    .map_err(|e| format!("Error al detectar sujeto: {}", e))?
}

#[tauri::command]
pub async fn detect_mask_sky(
    state: State<'_, AppState>,
    photo_id: String,
    sensitivity: f32,
    feather: f32,
) -> Result<DetectedMaskResponse, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        let det = st.ai_engine.detect_sky(&photo_key, &img, sensitivity, feather);
        Ok(det.into())
    })
    .await
    .map_err(|e| format!("Error al detectar cielo: {}", e))?
}

/// SAM 2.1 interactive click / bounding-box object isolation in EXIF-oriented photo space!
#[tauri::command]
pub async fn detect_mask_object(
    state: State<'_, AppState>,
    photo_id: String,
    seed_x: f32,
    seed_y: f32,
    box_w: f32,
    box_h: f32,
    extra_points: Option<Vec<SamPointPrompt>>,
    sensitivity: f32,
    feather: f32,
) -> Result<DetectedMaskResponse, String> {
    let st = state.inner().clone();
    let pts = extra_points.unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        let det = st.ai_engine.detect_object(
            &photo_key,
            &img,
            seed_x,
            seed_y,
            box_w,
            box_h,
            &pts,
            sensitivity,
            feather,
        );
        Ok(det.into())
    })
    .await
    .map_err(|e| format!("Error al detectar objeto: {}", e))?
}

// ============================================================================
// OBJECT REMOVAL
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemovalSelection {
    pub width: u16,
    pub height: u16,
    /// Area to erase, in the format recipes store it (base64).
    pub mask_rle: String,
    /// The shadow it casts, apart; empty when there is none.
    pub shadow_rle: String,
    pub coverage_pct: f32,
}

fn encode_rle(mask: &maralens_engine::removal::BinaryMask) -> String {
    base64::Engine::encode(&base64::engine::general_purpose::STANDARD, mask.to_rle())
}

/// People, animals, vehicles and things that can be erased with one click.
#[tauri::command]
pub async fn detect_removable_objects(
    state: State<'_, AppState>,
    photo_id: String,
    detailed: bool,
) -> Result<Vec<RemovableObject>, String> {
    let st = state.inner().clone();
    // Only the latest search matters: the previous one stops as soon as it can.
    let turn = st.object_search.fetch_add(1, Ordering::SeqCst) + 1;
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        let cancelled = || st.object_search.load(Ordering::SeqCst) != turn;
        st.ai_engine.detect_removable(&photo_key, &img, detailed, &cancelled)
    })
    .await
    .map_err(|e| format!("Error al buscar objetos: {}", e))?
}

/// Object under a click or inside a dragged box, in EXIF-oriented photo space.
#[tauri::command]
pub async fn select_object_to_remove(
    state: State<'_, AppState>,
    photo_id: String,
    x: f32,
    y: f32,
    box_w: f32,
    box_h: f32,
) -> Result<RemovalSelection, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (photo_key, img) = load_base_photo_for_ai(&st, &photo_id)?;
        let mask = st.ai_engine.select_removable(&photo_key, &img, x, y, box_w, box_h);
        Ok(RemovalSelection {
            width: mask.width as u16,
            height: mask.height as u16,
            coverage_pct: mask.coverage_pct(),
            shadow_rle: st
                .ai_engine
                .shadow_of(&photo_key, &img, &mask)
                .map(|shadow| encode_rle(&shadow))
                .unwrap_or_default(),
            mask_rle: encode_rle(&mask),
        })
    })
    .await
    .map_err(|e| format!("Error al seleccionar el objeto: {}", e))?
}

/// Computes what a recipe erases before it is saved, so a failure leaves the photo as it was.
#[tauri::command]
pub async fn prepare_removals(
    state: State<'_, AppState>,
    photo_id: String,
    recipe: Recipe,
) -> Result<(), String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        recipe
            .validate()
            .and_then(|()| st.resolve_removals(&photo_id, &recipe.removals))
            .map(|_| ())
            .map_err(|e| st.record_err("removal", e))
    })
    .await
    .map_err(|e| format!("Error al eliminar el objeto: {}", e))?
}

/// Loads the removal model in the background when its panel is opened.
#[tauri::command]
pub fn warm_up_removal(state: State<'_, AppState>) {
    let engine = state.ai_engine.clone();
    std::thread::spawn(move || engine.warm_up_inpainting());
}

#[tauri::command]
pub async fn compute_auto_tone(
    state: State<'_, AppState>,
    photo_id: String,
    geometry: GeometrySettings,
) -> Result<LightSettings, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let preview_arc = st.load_preview_entry(&photo_id)?;
        let view = lock_unpoisoned(&preview_arc).prepared(&geometry, Some(640));
        Ok(engine_auto_tone(&view))
    })
    .await
    .map_err(|e| format!("Error en ajuste automático: {}", e))?
}

// ---- Presets (RF32) ----

#[tauri::command(async)]
pub fn list_presets(state: State<'_, AppState>) -> Result<Vec<PresetRecord>, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.list_presets()
        .map_err(|e| state.record_err("presets", e))
}

#[tauri::command(async)]
pub fn save_preset(state: State<'_, AppState>, doc: PresetDocument) -> Result<PresetRecord, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.save_preset(&doc)
        .map_err(|e| state.record_err("presets", e))
}

#[tauri::command(async)]
pub fn delete_preset(state: State<'_, AppState>, preset_id: String) -> Result<(), String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.delete_preset(&preset_id)
        .map_err(|e| state.record_err("presets", e))
}

#[tauri::command(async)]
pub fn export_preset_json(state: State<'_, AppState>, preset_id: String) -> Result<String, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.export_preset_json(&preset_id)
        .map_err(|e| state.record_err("presets", e))
}

#[tauri::command(async)]
pub fn import_preset_json(state: State<'_, AppState>, json: String) -> Result<PresetRecord, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.import_preset_json(&json)
        .map_err(|e| state.record_err("presets", e))
}

#[tauri::command(async)]
pub fn read_preset_file_and_import(
    state: State<'_, AppState>,
    path: String,
) -> Result<PresetRecord, String> {
    let pb = PathBuf::from(&path);
    let content = std::fs::read_to_string(&pb)
        .map_err(|e| state.record_err("presets", EngineError::from_io(e)))?;
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.import_preset_json(&content)
        .map_err(|e| state.record_err("presets", e))
}

#[tauri::command(async)]
pub fn write_preset_to_file(
    state: State<'_, AppState>,
    preset_id: String,
    dest_path: String,
) -> Result<(), String> {
    let json = {
        let cat = lock_unpoisoned(&state.catalog);
        cat.export_preset_json(&preset_id)
            .map_err(|e| state.record_err("presets", e))?
    };
    let pb = PathBuf::from(&dest_path);
    std::fs::write(&pb, json)
        .map_err(|e| state.record_err("presets", EngineError::from_io(e)))?;
    Ok(())
}

// ---- Batch Apply & Atomic Revert (RF33, RF34) ----

#[tauri::command(async)]
pub fn apply_groups_batch(
    state: State<'_, AppState>,
    source_recipe: Recipe,
    groups: Vec<AdjustmentGroup>,
    target_photo_ids: Vec<String>,
    label: String,
) -> Result<BatchApplyResult, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.apply_groups_batch(&source_recipe, &groups, &target_photo_ids, &label)
        .map_err(|e| state.record_err("batch", e))
}

#[tauri::command(async)]
pub fn revert_batch_operation(
    state: State<'_, AppState>,
    batch_op_id: String,
) -> Result<BatchRevertResult, String> {
    let mut cat = lock_unpoisoned(&state.catalog);
    cat.revert_batch_operation(&batch_op_id)
        .map_err(|e| state.record_err("batch", e))
}

// ---- Export (RF35-RF38) ----

fn build_export_tasks(state: &AppState, photo_ids: &[String]) -> Result<Vec<ExportTaskInput>, String> {
    let cat = lock_unpoisoned(&state.catalog);
    let mut tasks = Vec::with_capacity(photo_ids.len());
    for id in photo_ids {
        let photo = cat
            .get_photo(id)
            .map_err(|e| state.record_err("export", e))?;
        let (rev_id, _, recipe) = cat
            .get_active_recipe(id)
            .map_err(|e| state.record_err("export", e))?;
        let orig_path = PathBuf::from(&photo.path);
        let stem = orig_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "foto".to_string());
        tasks.push(ExportTaskInput {
            photo_id: photo.id,
            revision_id: rev_id,
            original_path: orig_path,
            original_stem: stem,
            has_alpha: photo.has_alpha,
            recipe_snapshot: recipe,
        });
    }
    Ok(tasks)
}

#[tauri::command(async)]
pub fn preview_export(
    state: State<'_, AppState>,
    photo_ids: Vec<String>,
    settings: ExportSettings,
) -> Result<Vec<maralens_engine::export::ExportPreviewItem>, String> {
    let tasks = build_export_tasks(&state, &photo_ids)?;
    let orig_keys = {
        let cat = lock_unpoisoned(&state.catalog);
        cat.all_original_path_keys()
            .map_err(|e| state.record_err("export", e))?
    };
    Ok(preview_export_plan(&tasks, &settings, &orig_keys))
}

#[tauri::command]
pub async fn start_export(
    app: AppHandle,
    state: State<'_, AppState>,
    photo_ids: Vec<String>,
    settings: ExportSettings,
) -> Result<ExportBatchSummary, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        std::fs::create_dir_all(&settings.destination_dir)
            .map_err(|e| st.record_err("export", EngineError::from_io(e)))?;
        st.scope
            .allow_write_dir(&settings.destination_dir)
            .map_err(|e| st.record_err("security", e))?;

        let tasks = build_export_tasks(&st, &photo_ids)?;
        let orig_keys = {
            let cat = lock_unpoisoned(&st.catalog);
            cat.all_original_path_keys()
                .map_err(|e| st.record_err("export", e))?
        };

        st.export_cancel.store(false, Ordering::SeqCst);

        let summary = execute_export_batch(
            &tasks,
            &settings,
            &st.scope,
            &orig_keys,
            &st.export_cancel,
            &|task, image| {
                st.remove_objects_from(&task.photo_id, &task.recipe_snapshot.removals, image)
            },
            |current, total, outcome| {
                let _ = app.emit(
                    "export-progress",
                    ExportProgressEvent {
                        current,
                        total,
                        outcome: outcome.clone(),
                    },
                );
            },
        );

        {
            let mut cat = lock_unpoisoned(&st.catalog);
            for item in &summary.items {
                let status_str = match item.status {
                    maralens_engine::ExportItemStatus::Completed => "completado",
                    maralens_engine::ExportItemStatus::Cancelled => "cancelado",
                    maralens_engine::ExportItemStatus::Failed => "error",
                };
                let _ = cat.record_export_job(
                    &item.revision_id,
                    &item.photo_id,
                    item.output_path.as_deref().unwrap_or(""),
                    status_str,
                    item.error_message.as_deref(),
                );
            }
        }

        Ok(summary)
    })
    .await
    .map_err(|e| format!("Error de hilo al exportar: {}", e))?
}

#[tauri::command]
pub fn cancel_export(state: State<'_, AppState>) {
    state.export_cancel.store(true, Ordering::SeqCst);
}

// ---- Cache, Engine, Monitor ICC, Diagnostics (RNF02, RNF06, RNF12, RF15) ----

#[tauri::command(async)]
pub fn get_cache_stats(state: State<'_, AppState>) -> Result<CacheStats, String> {
    let cat = lock_unpoisoned(&state.catalog);
    cat.cache_stats()
        .map_err(|e| state.record_err("cache", e))
}

#[tauri::command]
pub async fn purge_cache(state: State<'_, AppState>) -> Result<CacheStats, String> {
    let st = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        lock_unpoisoned(&st.source_cache).clear();
        st.removals.clear();
        lock_unpoisoned(&st.thumb_pending).clear();
        st.thumb_total.store(0, Ordering::SeqCst);
        st.thumb_completed.store(0, Ordering::SeqCst);
        let mut cat = lock_unpoisoned(&st.catalog);
        cat.purge_cache()
            .map_err(|e| st.record_err("cache", e))
    })
    .await
    .map_err(|e| format!("Error de hilo al purgar caché: {}", e))?
}

#[tauri::command(async)]
pub fn get_engine_status(state: State<'_, AppState>) -> EngineStatusInfo {
    engine_status(&state)
}

fn engine_status(state: &AppState) -> EngineStatusInfo {
    let mon = lock_unpoisoned(&state.monitor_profile).info.clone();
    EngineStatusInfo {
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        engine_version: maralens_engine::ENGINE_VERSION,
        gpu_enabled: state.render_engine.is_gpu_enabled(),
        backend_name: state.render_engine.backend_name(),
        monitor: mon,
        telemetry_enabled: false,
        ai: state.ai_engine.status(),
    }
}

#[tauri::command(async)]
pub fn set_gpu_enabled(state: State<'_, AppState>, enabled: bool) -> EngineStatusInfo {
    state.render_engine.set_gpu_enabled(enabled);
    engine_status(&state)
}

#[tauri::command(async)]
pub fn refresh_monitor_profile(
    window: WebviewWindow,
    state: State<'_, AppState>,
    monitor_name: Option<String>,
) -> MonitorProfileInfo {
    // Without an explicit monitor, use the one the window is on (not always the primary display).
    let device = monitor_name
        .or_else(|| window.current_monitor().ok().flatten().and_then(|m| m.name().cloned()));
    let loaded = query_monitor_profile(device.as_deref());
    let info = loaded.info.clone();
    *lock_unpoisoned(&state.monitor_profile) = loaded;
    info
}

#[tauri::command(async)]
pub fn get_sanitized_diagnostics(state: State<'_, AppState>) -> Result<String, String> {
    Ok(sanitized_diagnostics(&state))
}

fn sanitized_diagnostics(state: &AppState) -> String {
    let (photo_count, cache_bytes) = {
        let cat = lock_unpoisoned(&state.catalog);
        let cnt = cat.total_photo_count().unwrap_or(0);
        let bytes = cat.cache_stats().map(|s| s.total_bytes).unwrap_or(0);
        (cnt, bytes)
    };
    let report = DiagnosticReport::build(
        state.render_engine.is_gpu_enabled(),
        &state.render_engine.backend_name(),
        photo_count,
        cache_bytes,
        &state.diagnostics,
    );
    report.to_sanitized_json()
}

#[tauri::command(async)]
pub fn export_diagnostics_file(state: State<'_, AppState>, dest_path: String) -> Result<(), String> {
    std::fs::write(Path::new(&dest_path), sanitized_diagnostics(&state))
        .map_err(|e| state.record_err("diagnostics", EngineError::from_io(e)))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn make_png(path: &Path, w: u32, h: u32) {
        let f = fs::File::create(path).unwrap();
        let mut enc = png::Encoder::new(f, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        let mut buf = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                buf.push(((x * 255) / w.max(1)) as u8);
                buf.push(((y * 255) / h.max(1)) as u8);
                buf.push(140);
            }
        }
        writer.write_image_data(&buf).unwrap();
    }

    #[test]
    fn app_state_boot_import_binary_render_and_thumbnail() {
        let tmp = TempDir::new().unwrap();
        let data_dir = tmp.path().join("app_data");
        let photo_dir = tmp.path().join("photos");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&photo_dir).unwrap();

        let sample = photo_dir.join("test_frame.png");
        make_png(&sample, 320, 240);

        let state = AppState::initialize(data_dir, None).unwrap();
        state.scope.allow_read_dir(&photo_dir).unwrap();

        let report = lock_unpoisoned(&state.catalog)
            .import_paths(&[sample.clone()], false)
            .unwrap();
        assert_eq!(report.added_count, 1);
        let photo_id = report.added_ids[0].clone();

        let thumb_path = ensure_thumbnail(&state, &photo_id).unwrap();
        assert!(thumb_path.exists());

        let mut recipe = Recipe::default();
        recipe.light.exposure = 0.5;
        recipe.light.contrast = 15.0;
        let payload = state
            .render_binary_payload(
                photo_id.clone(),
                recipe,
                42,
                Some(160),
                true,
                false,
                true,
                None,
            )
            .unwrap();

        assert!(payload.len() > 4);
        let header_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let header: RenderFrameHeader =
            serde_json::from_slice(&payload[4..4 + header_len]).unwrap();
        assert_eq!(header.photo_id, photo_id);
        assert_eq!(header.request_seq, 42);
        assert_eq!(header.width, 160);
        assert_eq!(header.height, 120);
        let rgba_len = payload.len() - 4 - header_len;
        assert_eq!(rgba_len, (header.width * header.height * 4) as usize);
        assert_eq!(
            header.histogram.red.iter().sum::<u32>(),
            header.width * header.height
        );
    }

    fn state_with_photo(tmp: &TempDir, w: u32, h: u32) -> (AppState, String, PathBuf) {
        let photo_dir = tmp.path().join("photos");
        fs::create_dir_all(&photo_dir).unwrap();
        let sample = photo_dir.join("frame.png");
        make_png(&sample, w, h);
        let state = AppState::initialize(tmp.path().join("data"), None).unwrap();
        state.scope.allow_read_dir(&photo_dir).unwrap();
        let report = lock_unpoisoned(&state.catalog)
            .import_paths(&[sample.clone()], false)
            .unwrap();
        (state, report.added_ids[0].clone(), sample)
    }

    fn render_header(state: &AppState, id: &str, recipe: &Recipe, edge: Option<u32>, reduced: bool) -> RenderFrameHeader {
        let payload = state
            .render_binary_payload(id.into(), recipe.clone(), 1, edge, reduced, false, false, None)
            .unwrap();
        let len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        serde_json::from_slice(&payload[4..4 + len]).unwrap()
    }

    /// A deep crop must be developed from the original file, not from a blurry 1600px preview; while
    /// dragging, the preview is used so the slider never waits for the full decode.
    #[test]
    fn deep_crops_use_full_resolution_except_while_dragging() {
        let tmp = TempDir::new().unwrap();
        let (state, id, _) = state_with_photo(&tmp, 3200, 2000);
        let mut recipe = Recipe::default();

        let fit = render_header(&state, &id, &recipe, Some(1600), false);
        assert_eq!((fit.width, fit.height), (1600, 1000));
        assert!(!lock_unpoisoned(&state.source_cache).has_full(&id));

        recipe.geometry.crop.w = 0.25;
        recipe.geometry.crop.h = 0.25;
        let dragging = render_header(&state, &id, &recipe, Some(960), true);
        assert_eq!((dragging.width, dragging.height), (400, 250));
        assert!(!lock_unpoisoned(&state.source_cache).has_full(&id));

        let settled = render_header(&state, &id, &recipe, Some(1600), false);
        assert_eq!((settled.width, settled.height), (800, 500));
        assert_eq!((settled.base_width, settled.base_height), (3200, 2000));
    }

    /// Photos that fit in the preview are never decoded a second time, not even at 100%.
    #[test]
    fn small_photos_never_need_the_full_resolution_tier() {
        let tmp = TempDir::new().unwrap();
        let (state, id, _) = state_with_photo(&tmp, 1200, 900);
        let full = render_header(&state, &id, &Recipe::default(), None, false);
        assert_eq!((full.width, full.height), (1200, 900));
        assert!(!lock_unpoisoned(&state.source_cache).has_full(&id));
    }

    /// Thumbnails follow the active revision, and simultaneous requests share one result.
    #[test]
    fn thumbnails_follow_edits_and_are_generated_once() {
        let tmp = TempDir::new().unwrap();
        let (state, id, _) = state_with_photo(&tmp, 640, 480);
        let paths: Vec<PathBuf> = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..6)
                .map(|_| s.spawn(|| ensure_thumbnail(&state, &id).unwrap()))
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        assert!(paths.iter().all(|p| p == &paths[0]));

        let mut recipe = Recipe::default();
        recipe.light.exposure = -2.0;
        lock_unpoisoned(&state.catalog).commit_recipe(&id, &recipe, "Exposición").unwrap();
        let edited = ensure_thumbnail(&state, &id).unwrap();
        assert_ne!(edited, paths[0]);
        assert!(edited.exists());
        assert!(!paths[0].exists(), "the superseded thumbnail must not pile up on disk");
    }

    /// Red square in the middle of a grey photo, and the removal that erases it.
    fn photo_with_stain(tmp: &TempDir) -> (AppState, String, Recipe) {
        let photo_dir = tmp.path().join("photos");
        fs::create_dir_all(&photo_dir).unwrap();
        let path = photo_dir.join("mancha.png");
        let inside = |x: u32, y: u32| (270..330).contains(&x) && (170..230).contains(&y);
        let pixels: Vec<u8> = (0..600 * 400u32)
            .flat_map(|i| if inside(i % 600, i / 600) { [220, 20, 20] } else { [150, 150, 150] })
            .collect();
        let mut enc = png::Encoder::new(fs::File::create(&path).unwrap(), 600, 400);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&pixels).unwrap();

        // Without models the simple fill is used, which gives the same result on every computer.
        let state = AppState::initialize(tmp.path().join("data"), Some(tmp.path().join("sin_modelos"))).unwrap();
        state.scope.allow_read_dir(&photo_dir).unwrap();
        let report = lock_unpoisoned(&state.catalog).import_paths(&[path], false).unwrap();
        let mask = maralens_engine::removal::BinaryMask {
            width: 300,
            height: 200,
            data: (0..300 * 200u32)
                .map(|i| ((132..168).contains(&(i % 300)) && (82..118).contains(&(i / 300))) as u8)
                .collect(),
        };
        let mut recipe = Recipe::default();
        recipe.removals.push(maralens_engine::recipe::RemovalLayer {
            id: "r1".into(),
            name: "Mancha".into(),
            enabled: true,
            mask_width: 300,
            mask_height: 200,
            mask_rle: mask.to_rle(),
        });
        (state, report.added_ids[0].clone(), recipe)
    }

    /// Red minus green at the centre of the rendered photo: high while the stain is there.
    fn redness(state: &AppState, id: &str, recipe: &Recipe) -> i32 {
        let payload = state
            .render_binary_payload(id.into(), recipe.clone(), 1, None, false, false, false, None)
            .unwrap();
        let len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let header: RenderFrameHeader = serde_json::from_slice(&payload[4..4 + len]).unwrap();
        let centre = (header.height / 2 * header.width + header.width / 2) as usize;
        let px = &payload[4 + len + centre * 4..];
        px[0] as i32 - px[1] as i32
    }

    #[test]
    fn erased_objects_disappear_everywhere_and_come_back() {
        let tmp = TempDir::new().unwrap();
        let (state, id, erased) = photo_with_stain(&tmp);
        let untouched = Recipe::default();
        assert!(redness(&state, &id, &untouched) > 100);
        assert!(redness(&state, &id, &erased).abs() < 12);
        // Undoing, hiding and moving sliders in between always show the right version.
        assert!(redness(&state, &id, &untouched) > 100);
        let mut hidden = erased.clone();
        hidden.removals[0].enabled = false;
        assert!(redness(&state, &id, &hidden) > 100);
        let mut brighter = erased.clone();
        brighter.light.exposure = 0.4;
        assert!(redness(&state, &id, &brighter).abs() < 12);

        let before = ensure_thumbnail(&state, &id).unwrap();
        lock_unpoisoned(&state.catalog).commit_recipe(&id, &erased, "Eliminar").unwrap();
        let after = ensure_thumbnail(&state, &id).unwrap();
        assert_ne!(before, after);
        let thumb = maralens_engine::decode_to_linear(&after).unwrap();
        let centre = ((thumb.height / 2 * thumb.width + thumb.width / 2) * 3) as usize;
        assert!((thumb.rgb[centre] - thumb.rgb[centre + 1]).abs() < 0.06);

        // The export starts from the original file and ends up with the same photo.
        let original = lock_unpoisoned(&state.catalog).get_photo(&id).unwrap().path;
        let full = maralens_engine::decode_to_linear(Path::new(&original)).unwrap();
        let exported = state.remove_objects_from(&id, &erased.removals, full).unwrap();
        let centre = ((200 * 600 + 300) * 3) as usize;
        assert!((exported.rgb[centre] - exported.rgb[centre + 1]).abs() < 0.03);
    }

    /// The pixels are kept on disk, and losing them only means computing them again.
    #[test]
    fn erased_objects_survive_a_restart_and_a_lost_cache() {
        let tmp = TempDir::new().unwrap();
        let (state, id, erased) = photo_with_stain(&tmp);
        let saved = || {
            fs::read_dir(tmp.path().join("data").join("cache"))
                .unwrap()
                .filter_map(|f| f.ok())
                .map(|f| f.path())
                .filter(|p| p.extension().is_some_and(|e| e == "bin"))
                .collect::<Vec<_>>()
        };
        assert!(redness(&state, &id, &erased).abs() < 12);
        assert_eq!(saved().len(), 1);
        let computed = state.resolve_removals(&id, &erased.removals).unwrap();
        drop(state);

        let reopen = || {
            let state = AppState::initialize(tmp.path().join("data"), Some(tmp.path().join("sin_modelos"))).unwrap();
            state.scope.allow_read_dir(&tmp.path().join("photos")).unwrap();
            state
        };
        let state = reopen();
        let read = state.resolve_removals(&id, &erased.removals).unwrap();
        assert_eq!(read.variant, computed.variant);
        assert_eq!(
            maralens_engine::removal::patches_to_bytes(&read.items[0].patches),
            maralens_engine::removal::patches_to_bytes(&computed.items[0].patches),
        );
        assert!(redness(&state, &id, &erased).abs() < 12);
        drop(state);

        fs::write(&saved()[0], b"roto").unwrap();
        assert!(redness(&reopen(), &id, &erased).abs() < 12);
    }
}
