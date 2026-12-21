//! Two-Tier In-Memory Image Pyramid Cache, VRAM Key Hashing, and Background Thumbnail Worker
//! for MaraLens Desktop (`src-tauri`).
//!
//! - **Tier 1 (`CachedPreviewEntry`, 24-photo LRU):** 1600px EXIF-oriented linear RGB previews
//!   (~16 MB each) enabling instant filmstrip switching and zero-disk slider edits.
//! - **Tier 2 (`CachedFullResEntry`, 1-photo LRU):** Lazy-loaded full native resolution used only
//!   when zooming to 100% 1:1 inspection or deep crops.

use std::collections::VecDeque;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use maralens_engine::{
    apply_exif_orientation, apply_geometry, decode_fast_thumbnail_rgb8, decode_to_linear_preview,
    downscale_linear, render_prepared_cpu, EngineError, GeometrySettings, LinearImage,
    OutputColorProfile, RenderOptions,
};
use tauri::{AppHandle, Emitter};

use crate::commands::{lock_unpoisoned, AppState};

/// Tier-1 lightweight preview entry (~16 MB RAM instead of 240 MB!) allowing 24 photos to stay
/// instantaneously hot in RAM with zero disk re-decoding when switching photos in the filmstrip.
pub struct CachedPreviewEntry {
    /// EXIF-oriented interactive base (<= 1600px long edge, exif_orientation baked to 1).
    pub preview_base: Arc<LinearImage>,
    /// Cached geometry+scale output: (geometry, max_long_edge, w, h, rgb, alpha).
    pub geom_cache: Option<(
        GeometrySettings,
        Option<u32>,
        u32,
        u32,
        Arc<Vec<f32>>,
        Option<Arc<Vec<f32>>>,
    )>,
}

impl CachedPreviewEntry {
    pub fn from_preview(preview_base: LinearImage) -> Self {
        Self {
            preview_base: Arc::new(preview_base),
            geom_cache: None,
        }
    }

    pub fn base_dims(&self) -> (u32, u32) {
        (self.preview_base.width, self.preview_base.height)
    }

    /// Returns a pre-cropped, pre-scaled linear buffer from the lightweight 1600px preview base.
    pub fn get_prepared_preview(
        &mut self,
        geometry: &GeometrySettings,
        max_long_edge: u32,
    ) -> (u32, u32, Arc<Vec<f32>>, Option<Arc<Vec<f32>>>) {
        let edge_opt = Some(max_long_edge);
        if let Some((ref g, edge, w, h, ref rgb, ref alpha)) = self.geom_cache {
            if g == geometry && edge == edge_opt {
                return (w, h, rgb.clone(), alpha.clone());
            }
        }
        let (gw, gh, g_rgb, g_alpha) = apply_geometry(&self.preview_base, geometry);
        let (w, h, rgb, alpha) = downscale_linear(gw, gh, &g_rgb, g_alpha.as_deref(), max_long_edge);
        let rgb_arc = Arc::new(rgb);
        let alpha_arc = alpha.map(Arc::new);
        self.geom_cache = Some((
            geometry.clone(),
            edge_opt,
            w,
            h,
            rgb_arc.clone(),
            alpha_arc.clone(),
        ));
        (w, h, rgb_arc, alpha_arc)
    }
}

/// Tier-2 full-resolution linear source (lazy-loaded ONLY for 100% zoom inspection!).
pub struct CachedFullResEntry {
    pub oriented_full: Arc<LinearImage>,
    pub geom_cache: Option<(
        GeometrySettings,
        Option<u32>,
        u32,
        u32,
        Arc<Vec<f32>>,
        Option<Arc<Vec<f32>>>,
    )>,
}

impl CachedFullResEntry {
    pub fn from_decoded(decoded: LinearImage) -> Self {
        let oriented = apply_exif_orientation(&decoded);
        Self {
            oriented_full: Arc::new(oriented),
            geom_cache: None,
        }
    }

    pub fn get_prepared_full(
        &mut self,
        geometry: &GeometrySettings,
        max_long_edge: Option<u32>,
    ) -> (u32, u32, Arc<Vec<f32>>, Option<Arc<Vec<f32>>>) {
        if let Some((ref g, edge, w, h, ref rgb, ref alpha)) = self.geom_cache {
            if g == geometry && edge == max_long_edge {
                return (w, h, rgb.clone(), alpha.clone());
            }
        }
        let (gw, gh, g_rgb, g_alpha) = apply_geometry(&self.oriented_full, geometry);
        let (w, h, rgb, alpha) = match max_long_edge {
            Some(limit) => downscale_linear(gw, gh, &g_rgb, g_alpha.as_deref(), limit),
            None => (gw, gh, g_rgb, g_alpha),
        };
        let rgb_arc = Arc::new(rgb);
        let alpha_arc = alpha.map(Arc::new);
        self.geom_cache = Some((
            geometry.clone(),
            max_long_edge,
            w,
            h,
            rgb_arc.clone(),
            alpha_arc.clone(),
        ));
        (w, h, rgb_arc, alpha_arc)
    }
}

/// Bounded LRU memory cache (Tier-1: 24 lightweight previews, Tier-2: 1 full-res 1:1 photo).
pub struct TwoTierSourceCache {
    max_previews: usize,
    previews: VecDeque<(String, Arc<Mutex<CachedPreviewEntry>>)>,
    full_res: VecDeque<(String, Arc<Mutex<CachedFullResEntry>>)>,
}

impl TwoTierSourceCache {
    pub fn new(max_previews: usize) -> Self {
        Self {
            max_previews: max_previews.max(4),
            previews: VecDeque::new(),
            full_res: VecDeque::new(),
        }
    }

    pub fn get_preview(&mut self, photo_id: &str) -> Option<Arc<Mutex<CachedPreviewEntry>>> {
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

    pub fn insert_preview(
        &mut self,
        photo_id: String,
        entry: CachedPreviewEntry,
    ) -> Arc<Mutex<CachedPreviewEntry>> {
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

    pub fn get_full(&mut self, photo_id: &str) -> Option<Arc<Mutex<CachedFullResEntry>>> {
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
        entry: CachedFullResEntry,
    ) -> Arc<Mutex<CachedFullResEntry>> {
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
    photo_id: &str,
    geom: &GeometrySettings,
    w: u32,
    h: u32,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    photo_id.hash(&mut hasher);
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

/// Generates an EXIF-oriented JPEG thumbnail inside the external cache directory (RF04).
/// Uses ultra-fast 8-bit/RAW-embedded thumbnailing (~15 ms, ~8 MB RAM!) for unedited photos
/// instead of 240 MB 20 MP linear decodes — eliminating the thumbnail storm on folder import!
pub fn generate_and_store_thumbnail(state: &AppState, photo_id: &str) -> Result<PathBuf, EngineError> {
    let (photo_path, rev_id, recipe, cache_dir, existing_cache) = {
        let cat = lock_unpoisoned(&state.catalog);
        let photo = cat.get_photo(photo_id)?;
        let (rev_id, _, recipe) = cat.get_active_recipe(photo_id)?;
        let existing = cat.get_cache_file(photo_id, &rev_id, "thumb", "srgb")?;
        (
            PathBuf::from(photo.path),
            rev_id,
            recipe,
            cat.cache_dir().to_path_buf(),
            existing,
        )
    };

    if let Some(p) = existing_cache {
        if p.exists() {
            return Ok(p);
        }
    }

    if !photo_path.exists() {
        return Err(EngineError::PhotoMissing);
    }

    let validated = state.scope.validate_read_path(&photo_path)?;
    let (tw, th, rgb8) = if !recipe.is_edited() {
        decode_fast_thumbnail_rgb8(&validated, 360)?
    } else {
        let lin = decode_to_linear_preview(&validated, 480)?;
        let base_dims = (lin.width, lin.height);
        let archetype = lin.metadata.camera_archetype;
        let cspace = lin.metadata.detected_color_space;
        let (gw, gh, g_rgb, g_alpha) = apply_geometry(&lin, &recipe.geometry);
        let (w, h, s_rgb, s_alpha) = downscale_linear(gw, gh, &g_rgb, g_alpha.as_deref(), 360);
        let frame = render_prepared_cpu(
            w,
            h,
            &s_rgb,
            s_alpha.as_deref(),
            &recipe,
            &RenderOptions {
                max_long_edge: Some(360),
                target_icc: None,
                output_profile: OutputColorProfile::Srgb,
                is_reduced_view: true,
                tile_size: None,
                overlay_mask_id: None,
                base_photo_dims: Some(base_dims),
                camera_archetype: archetype,
                detected_color_space: cspace,
            },
        );
        let px_count = (frame.width as usize) * (frame.height as usize);
        let mut rgb = Vec::with_capacity(px_count * 3);
        for px in frame.rgba8.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        (frame.width, frame.height, rgb)
    };

    let rel_name = format!("thumb_{}_{}.jpg", photo_id, &rev_id[..8.min(rev_id.len())]);
    let out_path = cache_dir.join(&rel_name);

    let file = File::create(&out_path).map_err(EngineError::from_io)?;
    let mut writer = BufWriter::new(file);
    let encoder = jpeg_encoder::Encoder::new(&mut writer, 82);
    encoder
        .encode(&rgb8, tw as u16, th as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| EngineError::Io(e.to_string()))?;
    drop(writer);

    let len = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    {
        let mut cat = lock_unpoisoned(&state.catalog);
        cat.put_cache_entry(photo_id, &rev_id, "thumb", "srgb", &rel_name, len)?;
    }

    Ok(out_path)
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
            handles.push(std::thread::spawn(move || loop {
                if st_c.thumb_cancel.load(Ordering::Relaxed) {
                    break;
                }
                let next_id = {
                    let mut q = lock_unpoisoned(&st_c.thumb_pending);
                    let mut inflight = lock_unpoisoned(&st_c.thumb_inflight);
                    let mut picked = None;
                    while let Some(id) = q.pop_front() {
                        if inflight.insert(id.clone()) {
                            picked = Some(id);
                            break;
                        }
                    }
                    picked
                };
                let Some(photo_id) = next_id else {
                    break;
                };
                let ok = generate_and_store_thumbnail(&st_c, &photo_id).is_ok();
                lock_unpoisoned(&st_c.thumb_inflight).remove(&photo_id);
                if ok {
                    let _ = app_c.emit("thumbnail-ready", &photo_id);
                }
                {
                    let mut c = lock_unpoisoned(&st_c.thumb_completed);
                    *c += 1;
                }
                let status = st_c.thumbnail_queue_snapshot();
                let _ = app_c.emit("thumbnail-queue-status", &status);
            }));
        }

        for h in handles {
            let _ = h.join();
        }

        state.thumb_running.store(false, Ordering::SeqCst);
        let final_status = state.thumbnail_queue_snapshot();
        let _ = app.emit("thumbnail-queue-status", &final_status);
    });
}
