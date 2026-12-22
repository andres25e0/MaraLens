//! Erased objects: computes each one once, remembers it in memory and on disk, and hands the same
//! pixels to the viewer, the thumbnails and the exports.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use maralens_engine::geometry::into_exif_oriented;
use maralens_engine::recipe::RemovalLayer;
use maralens_engine::removal::{patches_from_bytes, patches_to_bytes, removal_key, RemovalPatch, RemovalPlan};
use maralens_engine::{EngineError, EngineResult, LinearImage};

use crate::cache::PREVIEW_LONG_EDGE;
use crate::commands::{lock_unpoisoned, AppState};

/// Name of these files in the catalog's cache table.
const CACHE_KIND: &str = "borrado";
const MAX_DISK_BYTES: u64 = 512 * 1024 * 1024;
const MAX_IN_MEMORY: usize = 128;
const MAX_RESOLVED: usize = 32;

/// Pixels of one erased object.
#[derive(Clone)]
pub struct AppliedRemoval {
    pub key: String,
    pub patches: Arc<Vec<RemovalPatch>>,
}

/// Everything erased from a photo, in order.
#[derive(Default)]
pub struct ResolvedRemovals {
    /// Identifies the combination; 0 = untouched photo.
    pub variant: u64,
    pub items: Vec<AppliedRemoval>,
}

#[derive(Default)]
pub struct RemovalStore {
    patches: Mutex<VecDeque<AppliedRemoval>>,
    /// Recent combinations, so that moving a slider costs a hash instead of rebuilding every plan.
    resolved: Mutex<VecDeque<(u64, Arc<ResolvedRemovals>)>>,
    /// One computation at a time: the graphics card is shared, and whoever waited finds it done.
    turn: Mutex<()>,
}

impl RemovalStore {
    fn get(&self, key: &str) -> Option<Arc<Vec<RemovalPatch>>> {
        let mut store = lock_unpoisoned(&self.patches);
        let pos = store.iter().position(|a| a.key == key)?;
        let hit = store.remove(pos)?;
        let patches = hit.patches.clone();
        store.push_front(hit);
        Some(patches)
    }

    fn put(&self, key: &str, patches: Arc<Vec<RemovalPatch>>) {
        let mut store = lock_unpoisoned(&self.patches);
        store.retain(|a| a.key != key);
        store.push_front(AppliedRemoval { key: key.to_string(), patches });
        store.truncate(MAX_IN_MEMORY);
    }

    pub fn clear(&self) {
        lock_unpoisoned(&self.patches).clear();
        lock_unpoisoned(&self.resolved).clear();
    }
}

struct PlannedRemoval {
    key: String,
    plan: RemovalPlan,
}

fn hash_of(value: impl Hash) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish().max(1)
}

/// Works out what each removal depends on. Only the earlier ones it can see count, so hiding or
/// deleting one never forces unrelated ones to be computed again.
fn plan_removals(photo_id: &str, native_long_edge: u32, ai: bool, layers: &[&RemovalLayer]) -> EngineResult<Vec<PlannedRemoval>> {
    let mut planned: Vec<PlannedRemoval> = Vec::with_capacity(layers.len());
    for layer in layers {
        let plan = RemovalPlan::new(layer, native_long_edge)?;
        let seen: Vec<&str> = planned
            .iter()
            .filter(|earlier| plan.depends_on(&earlier.plan))
            .map(|earlier| earlier.key.as_str())
            .collect();
        planned.push(PlannedRemoval { key: removal_key(photo_id, ai, layer, &seen), plan });
    }
    Ok(planned)
}

impl AppState {
    /// Replacement pixels for the enabled removals, computing those that are not known yet.
    /// Must not be called while holding the lock of a cached photo.
    pub fn resolve_removals(&self, photo_id: &str, removals: &[RemovalLayer]) -> EngineResult<Arc<ResolvedRemovals>> {
        let layers: Vec<&RemovalLayer> = removals.iter().filter(|r| r.enabled).collect();
        if layers.is_empty() {
            return Ok(Arc::default());
        }
        let ai = self.ai_engine.has_inpainting();
        let request = hash_of((
            photo_id,
            ai,
            layers.iter().map(|l| (l.mask_width, l.mask_height, &l.mask_rle)).collect::<Vec<_>>(),
        ));
        if let Some(hit) = self.recent_resolution(request) {
            return Ok(hit);
        }
        let _turn = lock_unpoisoned(&self.removals.turn);
        if let Some(hit) = self.recent_resolution(request) {
            return Ok(hit);
        }

        let native_long_edge = self.native_long_edge(photo_id)?;
        let mut done = ResolvedRemovals::default();
        for PlannedRemoval { key, plan } in plan_removals(photo_id, native_long_edge, ai, &layers)? {
            let patches = match self.known_patches(photo_id, &key) {
                Some(patches) => patches,
                None => {
                    let image = self.image_for_plan(photo_id, native_long_edge, &plan, &done)?;
                    self.compute_patches(photo_id, &key, &plan, &image)
                }
            };
            done.items.push(AppliedRemoval { key, patches });
            done.variant = hash_of(done.items.iter().map(|i| i.key.as_str()).collect::<Vec<_>>());
        }
        let done = Arc::new(done);
        let mut resolved = lock_unpoisoned(&self.removals.resolved);
        resolved.push_front((request, done.clone()));
        resolved.truncate(MAX_RESOLVED);
        Ok(done)
    }

    /// Erases the objects from a photo decoded at full resolution (exports).
    pub fn remove_objects_from(&self, photo_id: &str, removals: &[RemovalLayer], image: LinearImage) -> EngineResult<LinearImage> {
        let mut image = into_exif_oriented(image);
        let layers: Vec<&RemovalLayer> = removals.iter().filter(|r| r.enabled).collect();
        let ai = self.ai_engine.has_inpainting();
        let native_long_edge = self.native_long_edge(photo_id)?;
        for PlannedRemoval { key, plan } in plan_removals(photo_id, native_long_edge, ai, &layers)? {
            let patches = match self.known_patches(photo_id, &key) {
                Some(patches) => patches,
                None => {
                    let _turn = lock_unpoisoned(&self.removals.turn);
                    self.compute_patches(photo_id, &key, &plan, &image)
                }
            };
            for patch in patches.iter() {
                patch.apply(&mut image);
            }
        }
        Ok(image)
    }

    fn recent_resolution(&self, request: u64) -> Option<Arc<ResolvedRemovals>> {
        let mut resolved = lock_unpoisoned(&self.removals.resolved);
        let pos = resolved.iter().position(|(r, _)| *r == request)?;
        let hit = resolved.remove(pos)?;
        let found = hit.1.clone();
        resolved.push_front(hit);
        Some(found)
    }

    fn native_long_edge(&self, photo_id: &str) -> EngineResult<u32> {
        let photo = lock_unpoisoned(&self.catalog).get_photo(photo_id)?;
        Ok(photo.width.max(photo.height))
    }

    fn known_patches(&self, photo_id: &str, key: &str) -> Option<Arc<Vec<RemovalPatch>>> {
        if let Some(hit) = self.removals.get(key) {
            return Some(hit);
        }
        let file = lock_unpoisoned(&self.catalog).get_cache_file(photo_id, "-", CACHE_KIND, key).ok()??;
        let patches = Arc::new(patches_from_bytes(&std::fs::read(file).ok()?)?);
        self.removals.put(key, patches.clone());
        Some(patches)
    }

    fn compute_patches(&self, photo_id: &str, key: &str, plan: &RemovalPlan, image: &LinearImage) -> Arc<Vec<RemovalPatch>> {
        let patches = Arc::new(plan.compute(image, self.ai_engine.as_ref()));
        self.removals.put(key, patches.clone());
        // Losing this file only means computing it again: a full disk must not stop the edit.
        if let Err(e) = self.store_patches(photo_id, key, &patches) {
            self.record_err("cache", e);
        }
        patches
    }

    fn store_patches(&self, photo_id: &str, key: &str, patches: &[RemovalPatch]) -> EngineResult<()> {
        let bytes = patches_to_bytes(patches);
        let name = format!("{CACHE_KIND}_{key}.bin");
        let dir = lock_unpoisoned(&self.catalog).cache_dir().to_path_buf();
        // Written under another name first, so that a half-written file is never read.
        let partial = dir.join(format!("{name}.tmp"));
        std::fs::write(&partial, &bytes)
            .and_then(|()| std::fs::rename(&partial, dir.join(&name)))
            .map_err(|e| {
                let _ = std::fs::remove_file(&partial);
                EngineError::from_io(e)
            })?;
        let mut catalog = lock_unpoisoned(&self.catalog);
        catalog.put_cache_entry(photo_id, "-", CACHE_KIND, key, &name, bytes.len() as u64)?;
        catalog.prune_cache(CACHE_KIND, MAX_DISK_BYTES)
    }

    /// The photo with the earlier removals applied, at the smallest size that shows the network every
    /// detail it can use: full resolution is only decoded for small objects.
    fn image_for_plan(
        &self,
        photo_id: &str,
        native_long_edge: u32,
        plan: &RemovalPlan,
        earlier: &ResolvedRemovals,
    ) -> EngineResult<Arc<LinearImage>> {
        // The loaders have already recorded the original error.
        let failed = |message: String| EngineError::Io(message);
        let entry = if native_long_edge <= PREVIEW_LONG_EDGE || plan.enough_detail(PREVIEW_LONG_EDGE) {
            self.load_preview_entry(photo_id).map_err(failed)?
        } else {
            self.load_full_entry(photo_id).map_err(failed)?
        };
        let mut photo = lock_unpoisoned(&entry);
        photo.set_removals(earlier);
        Ok(photo.image.clone())
    }
}
