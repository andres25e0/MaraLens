//! Two-Tier In-Memory Image Pyramid Cache, VRAM Key Hashing, and Background Thumbnail Worker
//! for MaraLens Desktop (`src-tauri`).
//!
//! - **Tier 1 (24-photo LRU):** 1600px EXIF-oriented linear RGB previews (~16 MB each) enabling
//!   instant filmstrip switching and zero-disk slider edits.
//! - **Tier 2 (1-photo LRU):** Lazy-loaded full native resolution used only when zooming to
//!   100% 1:1 inspection or deep crops.

use std::collections::VecDeque;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::BufWriter;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use maralens_engine::removal::PatchUndo;
use maralens_engine::{
    apply_geometry_and_scale, decode_fast_thumbnail_rgb8, decode_to_linear_preview,
    into_exif_oriented, render_prepared_cpu, EngineError, GeometrySettings, LinearImage,
    OutputColorProfile, Recipe, RenderOptions,
};
use tauri::{AppHandle, Emitter};

use crate::commands::{lock_unpoisoned, AppState};
use crate::removals::ResolvedRemovals;

/// Long edge of the Tier-1 interactive previews.
pub const PREVIEW_LONG_EDGE: u32 = 1600;
/// Long edge of Library / Filmstrip thumbnails.
const THUMB_LONG_EDGE: u32 = 360;

/// Applies geometry + scale, sharing the source buffers when nothing changes.
fn prepare_shared(
    image: &Arc<LinearImage>,
    geometry: &GeometrySettings,
    max_long_edge: Option<u32>,
) -> Arc<LinearImage> {
    match apply_geometry_and_scale(image, geometry, max_long_edge) {
        None => image.clone(),
        Some((width, height, rgb, alpha)) => {
            let mut metadata = image.metadata.clone();
            metadata.width = width;
            metadata.height = height;
            Arc::new(LinearImage { width, height, rgb, alpha, metadata })
        }
    }
}

/// One decoded photo (preview or full resolution) plus its most recent cropped/scaled versions.
pub struct CachedSource {
    /// Unique per decode: keys derived from it can never match a photo relinked to another file.
    pub source_id: u64,
    /// EXIF-oriented pixels (orientation baked to 1), without the objects erased so far.
    pub image: Arc<LinearImage>,
    /// Which removals `image` includes (0 = none).
    pub variant: u64,
    /// Removals in `image` with the pixels they replaced, instead of a second copy of the photo.
    erased: Vec<(String, Vec<PatchUndo>)>,
    /// Long edge of the original file, to know whether full resolution would add any detail.
    pub original_long_edge: u32,
    prepared: VecDeque<(u64, GeometrySettings, Option<u32>, Arc<LinearImage>)>,
    max_prepared: usize,
}

impl CachedSource {
    fn new(image: LinearImage, original_long_edge: u32, max_prepared: usize) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let image = into_exif_oriented(image);
        Self {
            source_id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            original_long_edge: original_long_edge.max(image.width).max(image.height),
            image: Arc::new(image),
            variant: 0,
            erased: Vec::new(),
            prepared: VecDeque::new(),
            max_prepared,
        }
    }

    /// Several slots: dragging alternates between the reduced and the full preview size.
    pub fn preview(image: LinearImage, original_long_edge: u32) -> Self {
        Self::new(image, original_long_edge, 3)
    }

    /// A single slot: each one can take hundreds of MB.
    pub fn full_resolution(image: LinearImage) -> Self {
        Self::new(image, 0, 1)
    }

    pub fn dims(&self) -> (u32, u32) {
        (self.image.width, self.image.height)
    }

    /// Erases exactly these objects from the photo, bringing back any other.
    pub fn set_removals(&mut self, wanted: &ResolvedRemovals) {
        if self.variant == wanted.variant {
            return;
        }
        if self.max_prepared == 1 {
            // Uncropped, it shares the pixels: keeping it would copy hundreds of MB below.
            self.prepared.clear();
        }
        let shared = self
            .erased
            .iter()
            .zip(&wanted.items)
            .take_while(|((key, _), item)| *key == item.key)
            .count();
        let image = Arc::make_mut(&mut self.image);
        for (_, undo) in self.erased.drain(shared..).rev() {
            for patch in undo.into_iter().rev() {
                patch.restore(image);
            }
        }
        for item in &wanted.items[shared..] {
            let undo = item.patches.iter().filter_map(|p| p.apply(image)).collect();
            self.erased.push((item.key.clone(), undo));
        }
        self.variant = wanted.variant;
    }

    /// Returns the cropped, scaled linear image for this geometry, reusing recent results.
    pub fn prepared(
        &mut self,
        geometry: &GeometrySettings,
        max_long_edge: Option<u32>,
    ) -> Arc<LinearImage> {
        if let Some(pos) = self
            .prepared
            .iter()
            .position(|(v, g, edge, _)| *v == self.variant && *edge == max_long_edge && g == geometry)
        {
            if let Some(hit) = self.prepared.remove(pos) {
                let image = hit.3.clone();
                self.prepared.push_front(hit);
                return image;
            }
        }
        // Free the slot before allocating its replacement.
        self.prepared.truncate(self.max_prepared - 1);
        let image = prepare_shared(&self.image, geometry, max_long_edge);
        self.prepared
            .push_front((self.variant, geometry.clone(), max_long_edge, image.clone()));
        image
    }
}

/// Bounded LRU memory cache (Tier-1: 24 lightweight previews, Tier-2: 1 full-res 1:1 photo).
pub struct TwoTierSourceCache {
    max_previews: usize,
    previews: VecDeque<(String, Arc<Mutex<CachedSource>>)>,
    full_res: VecDeque<(String, Arc<Mutex<CachedSource>>)>,
}

impl TwoTierSourceCache {
    pub fn new(max_previews: usize) -> Self {
        Self {
            max_previews: max_previews.max(4),
            previews: VecDeque::new(),
            full_res: VecDeque::new(),
        }
    }

    pub fn get_preview(&mut self, photo_id: &str) -> Option<Arc<Mutex<CachedSource>>> {
        if let Some(pos) = self.previews.iter().position(|(id, _)| id == photo_id) {
            if let Some(item) = self.previews.remove(pos) {
                let entry = item.1.clone();
                self.previews.push_front(item);
                return Some(entry);
            }
        }
        None
    }

    pub fn has_preview(&self, photo_id: &str) -> bool {
        self.previews.iter().any(|(id, _)| id == photo_id)
    }

    /// Preview in RAM, without altering the LRU order.
    pub fn peek_preview(&self, photo_id: &str) -> Option<Arc<Mutex<CachedSource>>> {
        self.previews.iter().find(|(id, _)| id == photo_id).map(|(_, entry)| entry.clone())
    }

    pub fn has_full(&self, photo_id: &str) -> bool {
        self.full_res.iter().any(|(id, _)| id == photo_id)
    }

    pub fn insert_preview(
        &mut self,
        photo_id: String,
        entry: CachedSource,
    ) -> Arc<Mutex<CachedSource>> {
        if let Some(pos) = self.previews.iter().position(|(id, _)| id == &photo_id) {
            self.previews.remove(pos);
        }
        while self.previews.len() >= self.max_previews {
            self.previews.pop_back();
        }
        let arc = Arc::new(Mutex::new(entry));
        self.previews.push_front((photo_id, arc.clone()));
        arc
    }

    pub fn get_full(&mut self, photo_id: &str) -> Option<Arc<Mutex<CachedSource>>> {
        if let Some(pos) = self.full_res.iter().position(|(id, _)| id == photo_id) {
            if let Some(item) = self.full_res.remove(pos) {
                let entry = item.1.clone();
                self.full_res.push_front(item);
                return Some(entry);
            }
        }
        None
    }

    pub fn insert_full(
        &mut self,
        photo_id: String,
        entry: CachedSource,
    ) -> Arc<Mutex<CachedSource>> {
        if let Some(pos) = self.full_res.iter().position(|(id, _)| id == &photo_id) {
            self.full_res.remove(pos);
        }
        // Keep at most 1 full-res (20-50 MP) buffer in RAM to stay lean & snappy on 16 GB systems!
        while self.full_res.len() >= 1 {
            self.full_res.pop_back();
        }
        let arc = Arc::new(Mutex::new(entry));
        self.full_res.push_front((photo_id, arc.clone()));
        arc
    }

    pub fn evict(&mut self, photo_id: &str) {
        if let Some(pos) = self.previews.iter().position(|(id, _)| id == photo_id) {
            self.previews.remove(pos);
        }
        if let Some(pos) = self.full_res.iter().position(|(id, _)| id == photo_id) {
            self.full_res.remove(pos);
        }
    }

    pub fn clear(&mut self) {
        self.previews.clear();
        self.full_res.clear();
    }
}

pub fn compute_vram_cache_key(
    source_id: u64,
    variant: u64,
    geom: &GeometrySettings,
    w: u32,
    h: u32,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source_id.hash(&mut hasher);
    variant.hash(&mut hasher);
    geom.rotate_90_steps.hash(&mut hasher);
    geom.straighten_deg.to_bits().hash(&mut hasher);
    geom.crop.x.to_bits().hash(&mut hasher);
    geom.crop.y.to_bits().hash(&mut hasher);
    geom.crop.w.to_bits().hash(&mut hasher);
    geom.crop.h.to_bits().hash(&mut hasher);
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    let h_val = hasher.finish();
    if h_val == 0 {
        1
    } else {
        h_val
    }
}

/// Marks a photo as "thumbnail being generated" until dropped, even if the decoder panics.
struct InflightClaim<'a> {
    state: &'a AppState,
    photo_id: &'a str,
}

impl<'a> InflightClaim<'a> {
    fn try_new(state: &'a AppState, photo_id: &'a str) -> Option<Self> {
        // The claim is only built when it is ours: dropping one releases the photo and needs this lock.
        let is_new = lock_unpoisoned(&state.thumb_inflight).insert(photo_id.to_string());
        is_new.then(|| Self { state, photo_id })
    }
}

impl Drop for InflightClaim<'_> {
    fn drop(&mut self) {
        lock_unpoisoned(&self.state.thumb_inflight).remove(self.photo_id);
    }
}

/// Returns the thumbnail of the active revision, generating it if needed. When another thread is
/// already working on the same photo, waits for its result instead of decoding the file twice.
pub fn ensure_thumbnail(state: &AppState, photo_id: &str) -> Result<PathBuf, EngineError> {
    let started = Instant::now();
    loop {
        if let Some(_claim) = InflightClaim::try_new(state, photo_id) {
            return generate_and_store_thumbnail(state, photo_id);
        }
        if started.elapsed() > Duration::from_secs(20) {
            return generate_and_store_thumbnail(state, photo_id);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Generates an EXIF-oriented JPEG thumbnail inside the external cache directory (RF04).
/// Returns the cached file when the active revision already has one.
pub fn generate_and_store_thumbnail(state: &AppState, photo_id: &str) -> Result<PathBuf, EngineError> {
    // The user may commit another edit while this one renders; retry so the stored thumbnail always
    // belongs to the active revision.
    for _ in 0..3 {
        let (photo, recipe, cache_dir) = {
            let cat = lock_unpoisoned(&state.catalog);
            let photo = cat.get_photo(photo_id)?;
            if let Some(file) =
                cat.get_cache_file(photo_id, &photo.active_revision_id, "thumb", "srgb")?
            {
                return Ok(file);
            }
            let recipe = if photo.is_edited {
                Some(cat.get_active_recipe(photo_id)?.2)
            } else {
                None
            };
            (photo, recipe, cat.cache_dir().to_path_buf())
        };
        if photo.is_missing {
            return Err(EngineError::PhotoMissing);
        }

        let validated = state.scope.validate_read_path(Path::new(&photo.path))?;
        let (width, height, rgb8) = match &recipe {
            None => decode_fast_thumbnail_rgb8(&validated, THUMB_LONG_EDGE)?,
            Some(recipe) => {
                let removals = state.resolve_removals(photo_id, &recipe.removals)?;
                let preview = lock_unpoisoned(&state.source_cache).peek_preview(photo_id);
                // Never wait here: whoever holds the preview may be busy preparing a render.
                let in_memory = preview.as_ref().and_then(|p| p.try_lock().ok()).map(|mut p| {
                    p.set_removals(&removals);
                    p.image.clone()
                });
                render_edited_thumbnail(in_memory, &validated, recipe, &removals)?
            }
        };

        let revision = &photo.active_revision_id;
        let rel_name = format!("thumb_{}_{}.jpg", photo_id, &revision[..8.min(revision.len())]);
        let out_path = cache_dir.join(&rel_name);
        let mut writer = BufWriter::new(File::create(&out_path).map_err(EngineError::from_io)?);
        jpeg_encoder::Encoder::new(&mut writer, 82)
            .encode(&rgb8, width as u16, height as u16, jpeg_encoder::ColorType::Rgb)
            .map_err(|e| EngineError::Io(e.to_string()))?;
        drop(writer);
        let len = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);

        let mut cat = lock_unpoisoned(&state.catalog);
        let still_active = cat
            .get_photo(photo_id)
            .is_ok_and(|p| &p.active_revision_id == revision);
        if still_active {
            cat.put_cache_entry(photo_id, revision, "thumb", "srgb", &rel_name, len)?;
            return Ok(out_path);
        }
        drop(cat);
        let _ = std::fs::remove_file(&out_path);
    }
    Err(EngineError::Io("La fotografía cambió mientras se generaba su miniatura".into()))
}

fn render_edited_thumbnail(
    in_memory: Option<Arc<LinearImage>>,
    path: &Path,
    recipe: &Recipe,
    removals: &ResolvedRemovals,
) -> Result<(u32, u32, Vec<u8>), EngineError> {
    let base = match in_memory {
        Some(image) => image,
        None => {
            // Decode enough pixels for the crop to still fill the thumbnail.
            let crop_long = recipe.geometry.crop.w.max(recipe.geometry.crop.h).clamp(0.1, 1.0);
            let edge = ((THUMB_LONG_EDGE as f32 / crop_long) as u32).clamp(480, PREVIEW_LONG_EDGE);
            let mut image = into_exif_oriented(decode_to_linear_preview(path, edge)?);
            for patch in removals.items.iter().flat_map(|r| r.patches.iter()) {
                patch.apply(&mut image);
            }
            Arc::new(image)
        }
    };
    let scaled = prepare_shared(&base, &recipe.geometry, Some(THUMB_LONG_EDGE));
    let frame = render_prepared_cpu(
        scaled.width,
        scaled.height,
        &scaled.rgb,
        scaled.alpha.as_deref(),
        recipe,
        &RenderOptions {
            max_long_edge: Some(THUMB_LONG_EDGE),
            target_icc: None,
            output_profile: OutputColorProfile::Srgb,
            is_reduced_view: true,
            tile_size: None,
            overlay_mask_id: None,
            base_photo_dims: Some((base.width, base.height)),
            camera_archetype: base.metadata.camera_archetype,
            detected_color_space: base.metadata.detected_color_space,
        },
    );
    let rgb = frame.rgba8.chunks_exact(4).flat_map(|px| [px[0], px[1], px[2]]).collect();
    Ok((frame.width, frame.height, rgb))
}

/// Queues photos for background thumbnailing and makes sure a worker is running.
pub fn enqueue_thumbnails(app: AppHandle, state: AppState, photo_ids: &[String]) {
    {
        let mut pending = lock_unpoisoned(&state.thumb_pending);
        if pending.is_empty() && !state.thumb_running.load(Ordering::SeqCst) {
            // Previous batch finished: progress starts again from zero.
            state.thumb_total.store(0, Ordering::SeqCst);
            state.thumb_completed.store(0, Ordering::SeqCst);
        }
        pending.extend(photo_ids.iter().cloned());
        state.thumb_total.fetch_add(photo_ids.len(), Ordering::SeqCst);
    }
    state.thumb_cancel.store(false, Ordering::SeqCst);
    spawn_thumbnail_worker(app, state);
}

pub fn spawn_thumbnail_worker(app: AppHandle, state: AppState) {
    if state
        .thumb_running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }

    std::thread::spawn(move || {
        // Use 2..=4 bounded background workers (fast on multi-core CPUs without starving Develop!)
        let workers = std::thread::available_parallelism()
            .map(|n| (n.get() / 4).clamp(2, 4))
            .unwrap_or(2);
        let mut handles = Vec::with_capacity(workers);

        for _ in 0..workers {
            let app_c = app.clone();
            let st_c = state.clone();
            handles.push(std::thread::spawn(move || {
                while !st_c.thumb_cancel.load(Ordering::SeqCst) {
                    let next = lock_unpoisoned(&st_c.thumb_pending).pop_front();
                    let Some(photo_id) = next else {
                        break;
                    };
                    let ready = catch_unwind(AssertUnwindSafe(|| {
                        ensure_thumbnail(&st_c, &photo_id).is_ok()
                    }))
                    .unwrap_or(false);
                    st_c.thumb_completed.fetch_add(1, Ordering::SeqCst);
                    if ready {
                        let _ = app_c.emit("thumbnail-ready", &photo_id);
                    }
                    let _ = app_c.emit("thumbnail-queue-status", st_c.thumbnail_queue_snapshot());
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }

        state.thumb_running.store(false, Ordering::SeqCst);
        // Photos queued while the last workers were finishing would otherwise wait for the next import.
        let has_leftovers = !lock_unpoisoned(&state.thumb_pending).is_empty();
        if has_leftovers && !state.thumb_cancel.load(Ordering::SeqCst) {
            spawn_thumbnail_worker(app, state);
            return;
        }
        let _ = app.emit("thumbnail-queue-status", state.thumbnail_queue_snapshot());
    });
}
