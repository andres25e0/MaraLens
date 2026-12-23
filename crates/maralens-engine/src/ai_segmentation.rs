//! Local Offline Multi-Model Neural Segmentation Engine for MaraLens (F02).
//!
//! Runs 100% locally/offline with ZERO telemetry and ZERO cloud calls using ONNX Runtime (`ort`)
//! with DirectML GPU acceleration on Windows (RTX/RX/Arc) and seamless multi-threaded CPU fallback:
//!
//! 1. **D-FINE-M Objects365 (`dfine_objects365.onnx`, Apache-2.0):** boxes around 365 kinds of things,
//!    on the whole photo and zone by zone.
//! 2. **EoMT-S panoptic (`eomt_panoptic.onnx`, MIT):** sky, vegetation, architecture... and a second
//!    opinion about the most common things. `detection.rs` puts both answers together.
//! 3. **SAM 2.1 tiny (`sam2_encoder.onnx` + `sam2_decoder.onnx`, Apache-2.0):** the exact silhouette of
//!    what a box or a click points at. The photo is encoded once and then asked as often as needed.
//! 4. **MODNet (`modnet_portrait.onnx`, Apache-2.0):**
//!    Dedicated trimap-free human portrait alpha matting network for hair-strand-accurate person cutouts.
//! 5. **LaMa (`lama_inpaint.onnx`, Apache-2.0):**
//!    Paints what is behind an erased object (see `removal.rs`).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::color::linear_to_srgb_clamped;
use crate::decode::LinearImage;
#[cfg(feature = "ai-onnx")]
use crate::detection::{
    combine, main_subjects, meant_by_box, plan_close_ups, read_boxes, read_scene, repeated, views, whole_thing_at, without_repeats, CloseUp, Instance, Kind,
    Rect, SCENE_MASK_SIDE, VIEW_SIDE,
};
use crate::removal::{cast_shadow, selection_from_alpha, BinaryMask, Inpainter, SmoothInpainter, Window};
use crate::segmentation::{
    detect_object_at as cv_detect_object_at, detect_sky as cv_detect_sky,
    detect_subject as cv_detect_subject, DetectedMask,
};

/// Single semantic/instance layer discovered by the local multi-model AI engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedLayer {
    pub id: String,
    pub label: String,
    /// One of: "person", "subject", "sky", "animal", "vehicle", "object", "nature", "architecture", "background"
    pub category: String,
    pub confidence: f32,
    pub coverage_pct: f32,
    pub width: u16,
    pub height: u16,
    #[serde(with = "crate::recipe::mask_bytes")]
    pub alpha: Vec<u8>,
}

/// Something in the photo that can be erased with one click.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemovableObject {
    pub id: String,
    pub label: String,
    pub category: String,
    pub confidence: f32,
    pub coverage_pct: f32,
    pub width: u16,
    pub height: u16,
    /// Area to erase, in the format recipes store.
    #[serde(with = "crate::recipe::mask_bytes")]
    pub mask_rle: Vec<u8>,
    /// The shadow it casts, apart and in the same format; empty when there is none.
    #[serde(with = "crate::recipe::mask_bytes")]
    pub shadow_rle: Vec<u8>,
}

/// Long edge of the masks used to erase objects.
const REMOVAL_MASK_LONG_EDGE: usize = 1600;

/// Summary of the local AI engine readiness (shown in Preferences / Masks Studio).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiEngineStatus {
    pub models_ready: bool,
    pub has_detector: bool,
    pub has_modnet: bool,
    pub has_sam: bool,
    pub has_inpaint: bool,
    pub execution_provider: String,
    pub models_dir: String,
}

/// Interactive prompt point (normalized photo coordinates [0,1]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SamPointPrompt {
    pub x: f32,
    pub y: f32,
    /// true = foreground (+), false = background exclude (-)
    pub positive: bool,
}

#[cfg(feature = "ai-onnx")]
mod onnx_impl {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, MutexGuard, Once};
    use std::time::{Duration, Instant};

    use ort::environment::Environment;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::{Tensor, TensorRef};

    use crate::removal::{bounds_where, selection_in_window, selection_margin, MODEL_SIDE};

    /// What the silhouette network remembers of a photo, or of a close-up of it.
    struct SamEmbedding {
        levels: [Vec<f32>; 3],
    }

    /// Answer to one box or set of clicks: values above 0 are inside.
    struct Outline {
        logits: Vec<f32>,
        confidence: f32,
    }

    /// Width, height and opacity of the portrait cut-out.
    type Portrait = (usize, usize, Vec<f32>);

    pub(super) const DETECTOR_FILE: &str = "dfine_objects365.onnx";
    pub(super) const SCENE_FILE: &str = "eomt_panoptic.onnx";
    pub(super) const SAM_ENCODER_FILE: &str = "sam2_encoder.onnx";
    pub(super) const SAM_DECODER_FILE: &str = "sam2_decoder.onnx";
    const PORTRAIT_FILE: &str = "modnet_portrait.onnx";
    const LAMA_FILE: &str = "lama_inpaint.onnx";
    /// Side of the square the silhouette network looks at, and of its answers.
    const SAM_SIDE: usize = 1024;
    const SAM_MASK_SIDE: usize = 256;
    const SAM_LEVELS: [[usize; 4]; 3] = [[1, 32, 256, 256], [1, 64, 128, 128], [1, 256, 64, 64]];
    /// Boxes answered at once by the graphics card. One by one takes five times longer; many more
    /// at once do not fit in 4 GB.
    const SAM_BATCH: usize = 8;
    /// Close-ups of small things in one search, the most important ones first. The CPU takes almost three
    /// seconds for each one, the graphics card a tenth of a second.
    const MAX_CLOSE_UPS: usize = 8;
    const MAX_CLOSE_UPS_ON_CPU: usize = 2;
    /// Time without use after which a network gives its memory back. Loading it again takes about a second.
    const UNUSED: Duration = Duration::from_secs(180);

    const DETECTOR_SIZES: [(&str, i64); 3] =
        [("batch_size", 1), ("height", VIEW_SIDE as i64), ("width", VIEW_SIDE as i64)];
    const SAM_ENCODER_SIZES: [(&str, i64); 1] = [("batch_size", 1)];
    const SAM_BOX_SIZES: [(&str, i64); 3] =
        [("batch_size", 1), ("num_boxes_per_image", SAM_BATCH as i64), ("num_points_per_image", 0)];

    #[derive(Clone, Copy, PartialEq)]
    enum Device {
        Gpu,
        Cpu,
    }

    /// A network and the graphics memory it takes, measured with its working buffers.
    struct Network {
        file: &'static str,
        /// Dimensions the model leaves open. With sizes known in advance the graph is compiled once,
        /// not for every photo shape.
        sizes: &'static [(&'static str, i64)],
        device: Device,
        megabytes: u64,
        session: Mutex<Option<Session>>,
        /// It is loaded, or about to be, in the graphics card.
        on_gpu: AtomicBool,
        /// Milliseconds since the program first used AI.
        last_use: AtomicU64,
    }

    impl Network {
        fn new(file: &'static str, sizes: &'static [(&'static str, i64)], device: Device, megabytes: u64) -> Self {
            Self {
                file,
                sizes,
                device,
                megabytes,
                session: Mutex::new(None),
                on_gpu: AtomicBool::new(false),
                last_use: AtomicU64::new(0),
            }
        }

        fn unused_for(&self) -> Duration {
            now().saturating_sub(Duration::from_millis(self.last_use.load(Ordering::Relaxed)))
        }

        fn unload(&self, session: &mut Option<Session>) {
            *session = None;
            self.on_gpu.store(false, Ordering::Relaxed);
        }
    }

    struct Networks {
        detector: Network,
        scene: Network,
        portrait: Network,
        sam_enc: Network,
        /// Boxes, always `SAM_BATCH` at a time.
        sam_boxes: Network,
        /// Clicks, as many as there are: one at a time the CPU is as fast as the graphics card.
        sam_clicks: Network,
        lama: Network,
    }

    impl Networks {
        fn new() -> Self {
            use Device::*;
            Self {
                detector: Network::new(DETECTOR_FILE, &DETECTOR_SIZES, Gpu, 320),
                scene: Network::new(SCENE_FILE, &[], Gpu, 260),
                portrait: Network::new(PORTRAIT_FILE, &[], Gpu, 500),
                sam_enc: Network::new(SAM_ENCODER_FILE, &SAM_ENCODER_SIZES, Gpu, 660),
                sam_boxes: Network::new(SAM_DECODER_FILE, &SAM_BOX_SIZES, Gpu, 340),
                sam_clicks: Network::new(SAM_DECODER_FILE, &SAM_ENCODER_SIZES, Cpu, 0),
                lama: Network::new(LAMA_FILE, &[], Gpu, 750),
            }
        }

        fn all(&self) -> [&Network; 7] {
            let n = self;
            [&n.detector, &n.scene, &n.portrait, &n.sam_enc, &n.sam_boxes, &n.sam_clicks, &n.lama]
        }

        /// Unloads the networks that have not been used for a while. The ones working are left alone.
        fn release_unused(&self, after: Duration) {
            for network in self.all() {
                if network.unused_for() >= after {
                    if let Ok(mut session) = network.session.try_lock() {
                        network.unload(&mut session);
                    }
                }
            }
        }

        /// Unloads what has gone longest without use until `wanted` fits. A graphics card that runs out of
        /// memory does not fail: it becomes a hundred times slower.
        fn make_room(&self, wanted: &Network) {
            // Counted from now on, so that several networks can be loaded at the same time.
            wanted.on_gpu.store(wanted.device == Device::Gpu, Ordering::Relaxed);
            loop {
                let ours: u64 =
                    self.all().iter().filter(|n| n.on_gpu.load(Ordering::Relaxed)).map(|n| n.megabytes).sum();
                let Some((budget, used)) = graphics_memory() else { return };
                // What the photo being edited takes, and everything else that is not a network.
                let others = used.saturating_sub(ours - wanted.megabytes.min(ours));
                if ours + others <= budget {
                    return;
                }
                let mut loaded: Vec<_> = self
                    .all()
                    .into_iter()
                    .filter(|n| n.on_gpu.load(Ordering::Relaxed))
                    .filter_map(|n| Some((n, n.session.try_lock().ok()?)))
                    .collect();
                loaded.sort_by_key(|(n, _)| n.unused_for());
                let Some((oldest, mut session)) = loaded.pop() else { return };
                oldest.unload(&mut session);
            }
        }
    }

    fn now() -> Duration {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed()
    }

    /// Megabytes this program can take without slowing down the graphics card, according to Windows, and
    /// how many it has already taken.
    #[cfg(windows)]
    fn graphics_memory() -> Option<(u64, u64)> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain queries on objects that live until the end of the function.
        unsafe {
            let factory: IDXGIFactory6 = CreateDXGIFactory1().ok()?;
            let card: IDXGIAdapter3 =
                factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()?.cast().ok()?;
            let mut memory = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            card.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut memory).ok()?;
            const MB: u64 = 1024 * 1024;
            Some((memory.Budget / MB, memory.CurrentUsage / MB))
        }
    }

    #[cfg(not(windows))]
    fn graphics_memory() -> Option<(u64, u64)> {
        None
    }

    /// The last result for a photo.
    type Cache<T> = Mutex<Option<(String, T)>>;

    fn lock<T>(slot: &Mutex<T>) -> MutexGuard<'_, T> {
        slot.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn cached<T: Clone>(cache: &Cache<T>, photo_key: &str) -> Option<T> {
        lock(cache).as_ref().filter(|(key, _)| key == photo_key).map(|(_, value)| value.clone())
    }

    pub struct OnnxRuntimePool {
        models_dir: PathBuf,
        env: Option<Environment>,
        provider_label: Mutex<String>,
        networks: Arc<Networks>,
        /// Unloads what is not being used, from the moment something is loaded.
        caretaker: Once,
        sam_cache: Cache<Arc<SamEmbedding>>,
        /// Silhouettes of the last quick search for removable objects.
        outline_cache: Cache<Vec<Vec<f32>>>,
        seen_cache: Cache<Arc<Vec<Instance>>>,
        portrait_cache: Cache<Portrait>,
    }

    impl OnnxRuntimePool {
        pub fn new(models_dir: PathBuf) -> Self {
            // ONNX Runtime allows one environment per process: a second one would be left without AI.
            static ENVIRONMENT: OnceLock<Option<Environment>> = OnceLock::new();
            let env = ENVIRONMENT
                .get_or_init(|| {
                    ort::init()
                        .with_name("MaraLensLocalAI")
                        .with_telemetry(false)
                        .build()
                        .ok()
                })
                .clone();
            Self {
                models_dir,
                env,
                provider_label: Mutex::new("CPU / DirectML (bajo demanda)".to_string()),
                networks: Arc::new(Networks::new()),
                caretaker: Once::new(),
                sam_cache: Mutex::new(None),
                outline_cache: Mutex::new(None),
                seen_cache: Mutex::new(None),
                portrait_cache: Mutex::new(None),
            }
        }

        pub fn status(&self) -> AiEngineStatus {
            let has = |file: &str| self.models_dir.join(file).is_file();
            let has_detector = has(DETECTOR_FILE) && has(SCENE_FILE);
            let has_modnet = has(PORTRAIT_FILE);
            let has_sam = has(SAM_ENCODER_FILE) && has(SAM_DECODER_FILE);
            AiEngineStatus {
                models_ready: has_detector || has_modnet || has_sam,
                has_detector,
                has_modnet,
                has_sam,
                has_inpaint: has(LAMA_FILE),
                execution_provider: lock(&self.provider_label).clone(),
                models_dir: self.models_dir.to_string_lossy().to_string(),
            }
        }

        fn build_session(&self, network: &Network, device: Device) -> Result<Session, String> {
            let file_name = network.file;
            let path = self.models_dir.join(file_name);
            if !path.is_file() {
                return Err(format!("Modelo ONNX no encontrado: {}", path.display()));
            }
            let env = self
                .env
                .as_ref()
                .ok_or_else(|| "Entorno ONNX Runtime no disponible".to_string())?;

            let threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 8))
                .unwrap_or(4);

            let builder = || -> ort::Result<ort::session::builder::SessionBuilder> {
                let mut b = Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
                if file_name != PORTRAIT_FILE {
                    // Weights are only stored compressed: unpacked once here, they run at full speed.
                    b = b.with_quant_qdq(false)?;
                }
                for &(name, size) in network.sizes {
                    b = b.with_dimension_override(name, size)?;
                }
                Ok(b)
            };

            // Try DirectML GPU first for FP32 models on Windows (accelerated on RTX 2050 / DirectX 12!)
            #[cfg(windows)]
            if device == Device::Gpu {
                use ort::ep::directml::PerformancePreference;
                use ort::ep::DirectML;
                let dml_attempt = (|| -> ort::Result<Session> {
                    let s = builder()?
                        .with_parallel_execution(false)?
                        .with_memory_pattern(false)?
                        // Never "ep.dml.disable_memory_arena": with several networks it hangs the graphics
                        // card for a minute. `Networks` takes care of the memory instead.
                        .with_execution_providers([DirectML::default()
                            .with_performance_preference(PerformancePreference::HighPerformance)
                            .build()])?
                        .commit_from_file(&path)?;
                    Ok(s)
                })();

                if let Ok(sess) = dml_attempt {
                    *lock(&self.provider_label) = "DirectML GPU (DirectX 12) + CPU".to_string();
                    return Ok(sess);
                }
            }

            network.on_gpu.store(false, Ordering::Relaxed);
            let cpu_sess = (|| -> ort::Result<Session> {
                let s = builder()?
                    .with_intra_threads(threads)?
                    // Without a reserve, memory goes back to the system after each use.
                    .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])?
                    .commit_from_file(&path)?;
                Ok(s)
            })()
            .map_err(|e| format!("Error al cargar {}: {}", file_name, e))?;

            let mut lbl = lock(&self.provider_label);
            if lbl.contains("bajo demanda") {
                *lbl = format!("CPU SIMD ({} hilos)", threads);
            }
            Ok(cpu_sess)
        }

        /// Runs `work` with a model, loading it the first time. If the graphics card fails (out of memory,
        /// driver reset...) the model moves to the CPU, where it finishes the job.
        fn with_session<T>(
            &self,
            network: &Network,
            mut work: impl FnMut(&mut Session) -> Result<T, String>,
        ) -> Result<T, String> {
            let mut guard = self.load(network)?;
            let mut result = guard.as_mut().map_or_else(|| Err("Modelo no disponible".into()), &mut work);
            if result.is_err() && network.device == Device::Gpu {
                let mut session = self.build_session(network, Device::Cpu)?;
                result = work(&mut session);
                *guard = Some(session);
            }
            network.last_use.store(now().as_millis() as u64, Ordering::Relaxed);
            result
        }

        fn load<'a>(&self, network: &'a Network) -> Result<MutexGuard<'a, Option<Session>>, String> {
            let mut guard = lock(&network.session);
            if guard.is_none() {
                self.networks.make_room(network);
                *guard = Some(self.build_session(network, network.device)?);
                network.last_use.store(now().as_millis() as u64, Ordering::Relaxed);
                self.caretaker.call_once(|| {
                    let networks = Arc::downgrade(&self.networks);
                    std::thread::spawn(move || loop {
                        std::thread::sleep(UNUSED / 6);
                        let Some(networks) = networks.upgrade() else { return };
                        networks.release_unused(UNUSED);
                    });
                });
            }
            Ok(guard)
        }

        /// Does `work` while the networks that will be needed next are being loaded.
        fn meanwhile_loading<T>(&self, next: &[&Network], work: impl FnOnce() -> T) -> T {
            std::thread::scope(|scope| {
                for &network in next {
                    // If it fails, whoever needs it will find out.
                    scope.spawn(move || self.load(network).map(drop));
                }
                work()
            })
        }

        pub fn diagnose_models(&self, photo_key: &str, img: &LinearImage) -> String {
            let mut out = String::new();
            let started = std::time::Instant::now();
            let ms = || started.elapsed().as_millis();
            match self.look_at(photo_key, img) {
                Ok(seen) => {
                    let list: Vec<String> =
                        seen.iter().map(|i| format!("{} {:.2} {:.2?}", i.label, i.confidence, i.bbox)).collect();
                    out += &format!("Detección OK (a los {} ms): [{}]\n", ms(), list.join(", "));
                }
                Err(e) => out += &format!("Detección ERROR: {e}\n"),
            }
            match self.run_modnet(photo_key, img) {
                Ok((w, h, _)) => out += &format!("MODNet OK (a los {} ms, {w}x{h})\n", ms()),
                Err(e) => out += &format!("MODNet ERROR: {e}\n"),
            }
            let centre = [SamPointPrompt { x: 0.5, y: 0.5, positive: true }];
            match self.sam_embedding(photo_key, img).and_then(|emb| self.outline_at(&emb, None, &centre)) {
                Ok(o) => out += &format!("SAM OK (a los {} ms, confianza={:.2})\n", ms(), o.confidence),
                Err(e) => out += &format!("SAM ERROR: {e}\n"),
            }
            out
        }

        /// The same as `look_at`, when silhouettes will be needed afterwards.
        fn look_at_things(&self, photo_key: &str, img: &LinearImage) -> Result<Arc<Vec<Instance>>, String> {
            let next = [&self.networks.sam_enc, &self.networks.sam_boxes];
            self.meanwhile_loading(&next, || self.look_at(photo_key, img))
        }

        /// Everything there is in the photo (cached per photo_key!).
        fn look_at(&self, photo_key: &str, img: &LinearImage) -> Result<Arc<Vec<Instance>>, String> {
            if let Some(seen) = cached(&self.seen_cache, photo_key) {
                return Ok(seen);
            }
            let mut found = Vec::new();
            self.meanwhile_loading(&[&self.networks.scene], || {
                for view in views(img.width, img.height) {
                    let (logits, boxes) = self.run_detector(img, &view)?;
                    read_boxes(&logits, &boxes, &view, &mut found);
                }
                Ok::<_, String>(())
            })?;
            let seen = Arc::new(combine(without_repeats(found), self.run_scene(img)?));
            *lock(&self.seen_cache) = Some((photo_key.to_string(), seen.clone()));
            Ok(seen)
        }

        /// Class scores and boxes for one area of the photo.
        fn run_detector(&self, img: &LinearImage, view: &Rect) -> Result<(Vec<f32>, Vec<f32>), String> {
            let pixels = to_planes(&srgb_area_resized(img, view, VIEW_SIDE, VIEW_SIDE), [0.0; 3], [1.0; 3]);
            self.with_session(&self.networks.detector, |session| {
                let input = TensorRef::from_array_view(([1, 3, VIEW_SIDE, VIEW_SIDE], &pixels[..]))
                    .map_err(|e| format!("D-FINE: {e}"))?;
                let outputs =
                    session.run(ort::inputs!["pixel_values" => input]).map_err(|e| format!("D-FINE: {e}"))?;
                Ok((floats(&outputs["logits"])?, floats(&outputs["pred_boxes"])?))
            })
        }

        /// Regions of the whole photo.
        fn run_scene(&self, img: &LinearImage) -> Result<Vec<Instance>, String> {
            let (classes, masks) = self.scene_answer(img)?;
            let (w, h) = scene_size(img);
            let used = |len: usize| (len * SCENE_MASK_SIDE).div_ceil(VIEW_SIDE);
            Ok(read_scene(&classes, &masks, used(w), used(h)))
        }

        /// Class scores and masks of every region.
        fn scene_answer(&self, img: &LinearImage) -> Result<(Vec<f32>, Vec<f32>), String> {
            let (w, h) = scene_size(img);
            let photo = to_planes(&linear_to_srgb_resized(img, w, h), IMAGENET_MEAN, IMAGENET_STD);
            let mut pixels = vec![0.0_f32; 3 * VIEW_SIDE * VIEW_SIDE];
            for (plane, src) in pixels.chunks_exact_mut(VIEW_SIDE * VIEW_SIDE).zip(photo.chunks_exact(w * h)) {
                for (row, src) in plane.chunks_exact_mut(VIEW_SIDE).zip(src.chunks_exact(w)) {
                    row[..w].copy_from_slice(src);
                }
            }
            self.with_session(&self.networks.scene, |session| {
                let input = TensorRef::from_array_view(([1, 3, VIEW_SIDE, VIEW_SIDE], &pixels[..]))
                    .map_err(|e| format!("EoMT: {e}"))?;
                let outputs =
                    session.run(ort::inputs!["pixel_values" => input]).map_err(|e| format!("EoMT: {e}"))?;
                Ok((floats(&outputs["class_logits"])?, floats(&outputs["mask_logits"])?))
            })
        }

        /// Runs MODNet Portrait Hair Matting (cached per photo_key!) producing crisp [0..1] human matte.
        fn run_modnet(&self, photo_key: &str, img: &LinearImage) -> Result<Portrait, String> {
            if let Some(known) = cached(&self.portrait_cache, photo_key) {
                return Ok(known);
            }
            // Aspect-preserving resize: shortest edge ~512, capped at 768 long edge, multiples of 32
            let (in_w, in_h) = fit_dims_divisible(img.width, img.height, 704, 32);
            let srgb = linear_to_srgb_resized(img, in_w, in_h);
            let pixels = to_planes(&srgb, [0.5; 3], [0.5; 3]);
            let portrait = self.with_session(&self.networks.portrait, |session| {
                let input = TensorRef::from_array_view(([1, 3, in_h, in_w], &pixels[..]))
                    .map_err(|e| format!("MODNet: {e}"))?;
                let outputs = session.run(ort::inputs!["input" => input]).map_err(|e| format!("MODNet: {e}"))?;
                let shape = outputs["output"].shape();
                let (h, w) = (shape[2] as usize, shape[3] as usize);
                let alpha = floats(&outputs["output"])?.iter().map(|v| v.clamp(0.0, 1.0)).collect();
                Ok((w, h, alpha))
            })?;
            *lock(&self.portrait_cache) = Some((photo_key.to_string(), portrait.clone()));
            Ok(portrait)
        }

        fn sam_embedding(&self, photo_key: &str, img: &LinearImage) -> Result<Arc<SamEmbedding>, String> {
            if let Some(emb) = cached(&self.sam_cache, photo_key) {
                return Ok(emb);
            }
            let emb = Arc::new(self.encode_for_sam(img, &[0.0, 0.0, 1.0, 1.0])?);
            *lock(&self.sam_cache) = Some((photo_key.to_string(), emb.clone()));
            Ok(emb)
        }

        /// The slow half of the silhouettes, once per photo or close-up.
        fn encode_for_sam(&self, img: &LinearImage, area: &Rect) -> Result<SamEmbedding, String> {
            let pixels = to_planes(&srgb_area_resized(img, area, SAM_SIDE, SAM_SIDE), IMAGENET_MEAN, IMAGENET_STD);
            self.with_session(&self.networks.sam_enc, |session| {
                let input = TensorRef::from_array_view(([1, 3, SAM_SIDE, SAM_SIDE], &pixels[..]))
                    .map_err(|e| format!("SAM: {e}"))?;
                let outputs = session.run(ort::inputs!["pixel_values" => input]).map_err(|e| format!("SAM: {e}"))?;
                let level = |i: usize| floats(&outputs[format!("image_embeddings.{i}").as_str()]);
                Ok(SamEmbedding { levels: [level(0)?, level(1)?, level(2)?] })
            })
        }

        /// Three candidate silhouettes, with their confidences, for each box or for one set of points.
        fn ask_sam(
            session: &mut Session,
            emb: &SamEmbedding,
            boxes: Vec<f32>,
            points: Vec<f32>,
            labels: Vec<i64>,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let fail = |e: ort::Error| format!("SAM: {e}");
            let level = |i: usize| TensorRef::from_array_view((SAM_LEVELS[i], &emb.levels[i][..])).map_err(fail);
            let outputs = session
                .run(ort::inputs![
                    "input_boxes" => Tensor::from_array(([1, boxes.len() / 4, 4], boxes)).map_err(fail)?,
                    "input_points" => Tensor::from_array(([1, 1, labels.len(), 2], points)).map_err(fail)?,
                    "input_labels" => Tensor::from_array(([1, 1, labels.len()], labels)).map_err(fail)?,
                    "image_embeddings.0" => level(0)?,
                    "image_embeddings.1" => level(1)?,
                    "image_embeddings.2" => level(2)?,
                ])
                .map_err(fail)?;
            Ok((floats(&outputs["pred_masks"])?, floats(&outputs["iou_scores"])?))
        }

        /// Silhouettes of the things inside each box.
        fn outlines_in(&self, emb: &SamEmbedding, boxes: &[Rect]) -> Result<Vec<Outline>, String> {
            const PLANE: usize = SAM_MASK_SIDE * SAM_MASK_SIDE;
            let mut out = Vec::with_capacity(boxes.len());
            for group in boxes.chunks(SAM_BATCH) {
                let filled = (0..SAM_BATCH).flat_map(|i| group[i.min(group.len() - 1)]);
                let prompt: Vec<f32> = filled.map(|v| v * SAM_SIDE as f32).collect();
                let (masks, scores) = self.with_session(&self.networks.sam_boxes, |session| {
                    Self::ask_sam(session, emb, prompt.clone(), Vec::new(), Vec::new())
                })?;
                for i in 0..group.len() {
                    let scores = &scores[i * 3..i * 3 + 3];
                    let best = (0..3).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap_or(0);
                    let at = (i * 3 + best) * PLANE;
                    out.push(Outline { logits: masks[at..at + PLANE].to_vec(), confidence: scores[best] });
                }
            }
            Ok(out)
        }

        /// Silhouette of what the clicks point at, inside a box if there is one.
        fn outline_at(
            &self,
            emb: &SamEmbedding,
            boxed: Option<Rect>,
            clicks: &[SamPointPrompt],
        ) -> Result<Outline, String> {
            const PLANE: usize = SAM_MASK_SIDE * SAM_MASK_SIDE;
            let on_canvas = |v: f32| v.clamp(0.0, 1.0) * SAM_SIDE as f32;
            let boxes: Vec<f32> = boxed.iter().flatten().map(|&v| on_canvas(v)).collect();
            let points: Vec<f32> = clicks.iter().flat_map(|p| [on_canvas(p.x), on_canvas(p.y)]).collect();
            let labels: Vec<i64> = clicks.iter().map(|p| p.positive as i64).collect();
            let (masks, scores) = self.with_session(&self.networks.sam_clicks, |session| {
                Self::ask_sam(session, emb, boxes.clone(), points.clone(), labels.clone())
            })?;

            // The candidates are, more or less, a part, the whole object and its surroundings.
            let mut best = (0, f32::NEG_INFINITY);
            for (i, (mask, &confidence)) in masks.chunks_exact(PLANE).zip(&scores).enumerate() {
                let mut score = confidence;
                if boxed.is_none() {
                    let cell = |v: f32| ((v.clamp(0.0, 1.0) * SAM_MASK_SIDE as f32) as usize).min(SAM_MASK_SIDE - 1);
                    let inside = |p: &&SamPointPrompt| mask[cell(p.y) * SAM_MASK_SIDE + cell(p.x)] > 0.0;
                    let wanted = clicks.iter().filter(|p| p.positive);
                    if wanted.clone().filter(inside).count() * 2 < wanted.count() {
                        score -= 0.65; // Never pick a mask that excludes what the user clicked on!
                    }
                    score += match mask.iter().filter(|&&v| v > 0.0).count() as f32 / PLANE as f32 {
                        c if c < 0.005 => -0.34, // A logo or a button
                        c if c < 0.015 => -0.12,
                        c if c < 0.02 => 0.0,
                        c if c <= 0.72 => 0.05,
                        c if c <= 0.88 => 0.0,
                        _ => -0.25, // The background
                    };
                }
                if score > best.1 {
                    best = (i, score);
                }
            }
            let at = best.0 * PLANE;
            Ok(Outline { logits: masks[at..at + PLANE].to_vec(), confidence: scores[best.0] })
        }

        /// A box drawn by hand, fitted to the thing it surrounds if it was recognized.
        fn fit_to_thing(&self, photo_key: &str, img: &LinearImage, drawn: Rect) -> Rect {
            let seen = self.look_at_things(photo_key, img).ok();
            seen.and_then(|seen| meant_by_box(&seen, &drawn).map(|thing| thing.bbox)).unwrap_or(drawn)
        }

        /// Silhouette of what a single click points at. On a person, an animal or a vehicle it is all of it,
        /// not the shirt or the wheel under the click: with the box of what was detected there, it is
        /// right 9 times out of 10 instead of 7.
        fn outline_clicked(
            &self,
            photo_key: &str,
            img: &LinearImage,
            emb: &SamEmbedding,
            x: f32,
            y: f32,
        ) -> Result<Outline, String> {
            let click = [SamPointPrompt { x, y, positive: true }];
            let alone = self.outline_at(emb, None, &click)?;
            let Ok(seen) = self.look_at(photo_key, img) else { return Ok(alone) };
            let Some(owner) = whole_thing_at(&seen, x, y) else { return Ok(alone) };
            let whole = self.outline_at(emb, Some(owner.bbox), &click)?;
            // Unless the click is on something else inside that box: the ground, a ball in front...
            let (mut part, mut shared) = (0usize, 0usize);
            for (&a, &b) in alone.logits.iter().zip(&whole.logits) {
                part += (a > 0.0) as usize;
                shared += (a > 0.0 && b > 0.0) as usize;
            }
            Ok(if shared * 100 >= part.max(1) * 85 { whole } else { alone })
        }

        /// Silhouettes of all the given things at once, polished on the real edges of the photo.
        #[allow(clippy::too_many_arguments)]
        fn silhouettes(
            &self,
            photo_key: &str,
            img: &LinearImage,
            things: &[&Instance],
            portrait: Option<&Portrait>,
            guide_srgb: &[f32],
            out_w: usize,
            out_h: usize,
            feather: f32,
        ) -> Vec<Vec<f32>> {
            let boxes: Vec<Rect> =
                things.iter().flat_map(|t| std::iter::once(t.bbox).chain(t.worn.iter().copied())).collect();
            let outlines = if boxes.is_empty() {
                Vec::new()
            } else {
                self.sam_embedding(photo_key, img)
                    .and_then(|emb| self.outlines_in(&emb, &boxes))
                    .unwrap_or_default()
            };
            let mut first = 0;
            let jobs: Vec<(&Instance, &[Outline])> = things
                .iter()
                .map(|t| {
                    let own = first..first + 1 + t.worn.len();
                    first = own.end;
                    (*t, outlines.get(own).unwrap_or_default())
                })
                .collect();
            jobs.par_iter()
                .map(|(thing, outlines)| {
                    let radius = (((feather / 100.0) * 10.0 + 3.0).round() as usize).clamp(2, 14);
                    let eps = if thing.kind == Kind::Person { 0.0025 } else { 0.004 };
                    let halo = (out_w.max(out_h) / 36).max(6);
                    let window = outline_window(thing, outlines, out_w, out_h, halo + 2 * radius + 2);
                    let (w, h) = (window.width(), window.height());
                    let mut mask = join_outlines(thing, outlines, out_w, out_h, window);
                    if let (Kind::Person, Some((pw, ph, matte))) = (thing.kind, portrait) {
                        blend_portrait(&mut mask, &resize_in_window(matte, *pw, *ph, out_w, out_h, window), w, h, halo);
                    }
                    let guide: Vec<f32> = (window.y0..window.y1)
                        .flat_map(|y| &guide_srgb[(y * out_w + window.x0) * 3..(y * out_w + window.x1) * 3])
                        .copied()
                        .collect();
                    let mut whole = vec![0.0_f32; out_w * out_h];
                    window.paste(&guided_filter_refine(&guide, &mask, w, h, radius, eps), &mut whole, out_w);
                    whole
                })
                .collect()
        }

        /// Full Multi-Model Scene Layer Discovery: discovers every individual person, object,
        /// sky, vegetation, architecture, and background layer in the photo!
        pub fn detect_all_layers(
            &self,
            photo_key: &str,
            img: &LinearImage,
            feather: f32,
        ) -> Result<Vec<DetectedLayer>, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);
            let seen = self.look_at_things(photo_key, img)?;
            let things: Vec<&Instance> = seen.iter().filter(|i| i.is_thing).collect();
            let has_person = things.iter().any(|i| i.kind == Kind::Person);
            let portrait = if has_person || seen.is_empty() {
                self.run_modnet(photo_key, img).ok()
            } else {
                None
            };
            let masks = self.silhouettes(photo_key, img, &things, portrait.as_ref(), &guide_srgb, out_w, out_h, feather);
            let repeats = repeated(&things, &masks);
            let mut masks = masks.into_iter().zip(repeats).map(|(mask, repeat)| if repeat { Vec::new() } else { mask });

            let coverage = |mask: &[f32]| mask.iter().filter(|&&v| v > 0.45).count() as f32 / mask.len().max(1) as f32;
            let merge = |into: &mut Vec<f32>, mask: &[f32]| {
                for (a, &b) in into.iter_mut().zip(mask) {
                    *a = a.max(b);
                }
            };
            let layer = |id: String, label: String, category: &str, confidence: f32, mask: &[f32]| DetectedLayer {
                id,
                label,
                category: category.into(),
                confidence,
                coverage_pct: coverage(mask) * 100.0,
                width: out_w as u16,
                height: out_h as u16,
                alpha: alpha_f32_to_u8(mask),
            };

            let mut layers: Vec<DetectedLayer> = Vec::new();
            let mut person_count = 0usize;
            let mut things_shown = 0usize;
            let mut all_people = vec![0.0_f32; out_w * out_h];
            let mut foreground = vec![0.0_f32; out_w * out_h];
            for inst in seen.iter() {
                let mask = if inst.is_thing {
                    masks.next().unwrap_or_default()
                } else {
                    surface_mask(inst, &guide_srgb, out_w, out_h, feather)
                };
                if coverage(&mask) < 0.0035 {
                    continue;
                }
                if inst.is_thing {
                    merge(&mut foreground, &mask);
                }
                if inst.kind == Kind::Person {
                    person_count += 1;
                    merge(&mut all_people, &mask);
                }
                let category = inst.kind.category();
                let id = format!("ai_layer_{}_{}", category, layers.len() + 1);
                layers.push(layer(id, inst.label.to_string(), category, inst.confidence, &mask));
                things_shown += inst.is_thing as usize;
            }
            // Things come first, and only they are counted.
            let labels = numbered(layers[..things_shown].iter().map(|l| l.label.as_str()));
            for (layer, label) in layers.iter_mut().zip(labels) {
                layer.label = label;
            }

            if person_count >= 2 {
                // Combined convenience layer right at the top!
                let label = format!("Todas las personas ({person_count})");
                layers.insert(0, layer("ai_layer_all_people".into(), label, "person", 0.98, &all_people));
            } else if let (true, Some((mw, mh, alpha))) = (seen.is_empty(), &portrait) {
                // Nothing was recognized: the portrait network may know better, but only if it looks human.
                let matte = resize_alpha_bilinear(alpha, *mw, *mh, out_w, out_h);
                if is_plausible_human_portrait(&matte, &guide_srgb, out_w, out_h) {
                    let strong: Vec<f32> = matte.iter().copied().filter(|&v| v > 0.5).collect();
                    let confidence = strong.iter().sum::<f32>() / strong.len().max(1) as f32;
                    let polished = guided_filter_refine(&guide_srgb, &matte, out_w, out_h, 4, 0.0025);
                    merge(&mut foreground, &polished);
                    let id = "ai_layer_person_portrait".into();
                    layers.insert(0, layer(id, "Persona".into(), "person", confidence.min(0.99), &polished));
                }
            }

            // Add clean Background ("Fondo") layer whenever foreground objects/people were detected!
            if (0.02..0.96).contains(&coverage(&foreground)) {
                let background: Vec<f32> = foreground.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect();
                layers.push(layer("ai_layer_background".into(), "Fondo".into(), "background", 0.95, &background));
            }
            Ok(layers)
        }

        fn detected(mut mask: Vec<f32>, w: usize, h: usize, sensitivity: f32) -> DetectedMask {
            apply_sensitivity_gamma(&mut mask, sensitivity);
            DetectedMask { width: w as u16, height: h as u16, alpha: alpha_f32_to_u8(&mask) }
        }

        /// Everyone in the photo, with the hair cut out by the portrait network.
        pub fn detect_person(
            &self,
            photo_key: &str,
            img: &LinearImage,
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);
            let seen = self.look_at_things(photo_key, img)?;
            let people: Vec<&Instance> = seen.iter().filter(|i| i.kind == Kind::Person).collect();
            let portrait = self.run_modnet(photo_key, img);

            let mut union = vec![0.0_f32; out_w * out_h];
            if !people.is_empty() {
                let portrait = portrait.ok();
                let masks =
                    self.silhouettes(photo_key, img, &people, portrait.as_ref(), &guide_srgb, out_w, out_h, feather);
                for m in masks {
                    for (a, b) in union.iter_mut().zip(m) {
                        *a = a.max(b);
                    }
                }
            } else {
                let (mw, mh, alpha) = portrait?;
                let matte = resize_alpha_bilinear(&alpha, mw, mh, out_w, out_h);
                // With pets or an empty landscape the mask stays empty instead of taking them for a person.
                if seen.is_empty() && is_plausible_human_portrait(&matte, &guide_srgb, out_w, out_h) {
                    let radius = ((feather / 100.0) * 8.0 + 3.0).round() as usize;
                    union = guided_filter_refine(&guide_srgb, &matte, out_w, out_h, radius.clamp(2, 12), 0.0025);
                }
            }
            Ok(Self::detected(union, out_w, out_h, sensitivity))
        }

        /// What the photo is about: people, or the animal, vehicle or object that stands out.
        pub fn detect_subject(
            &self,
            photo_key: &str,
            img: &LinearImage,
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);
            let seen = self.look_at_things(photo_key, img)?;
            let subjects = main_subjects(&seen);
            if !subjects.is_empty() {
                let portrait = if subjects.iter().any(|i| i.kind == Kind::Person) {
                    self.run_modnet(photo_key, img).ok()
                } else {
                    None
                };
                let mut union = vec![0.0_f32; out_w * out_h];
                let masks =
                    self.silhouettes(photo_key, img, &subjects, portrait.as_ref(), &guide_srgb, out_w, out_h, feather);
                for m in masks {
                    for (a, b) in union.iter_mut().zip(m) {
                        *a = a.max(b);
                    }
                }
                return Ok(Self::detected(union, out_w, out_h, sensitivity));
            }

            // Nothing with a name (e.g. close-up macro!): ask for the silhouette of what draws the eye.
            let cv = cv_detect_subject(img, 55.0, 15.0);
            let (cw, ch) = (cv.width as usize, cv.height as usize);
            let salient: Vec<f32> = cv.alpha.iter().map(|&b| b as f32 / 255.0).collect();
            if let Some(bbox) = mask_bounding_box(&salient, cw, ch) {
                let (x, y) = find_mask_interior_anchor(&salient, cw, ch, bbox);
                let click = [SamPointPrompt { x, y, positive: true }];
                let emb = self.sam_embedding(photo_key, img)?;
                let outline = self.outline_at(&emb, Some(bbox), &click)?;
                if outline.confidence > 0.55 {
                    let mask = outline_alpha(&outline.logits, out_w, out_h);
                    let radius = ((feather / 100.0) * 8.0 + 2.0).round() as usize;
                    let mask = guided_filter_refine(&guide_srgb, &mask, out_w, out_h, radius.clamp(2, 12), 0.004);
                    return Ok(Self::detected(mask, out_w, out_h, sensitivity));
                }
            }
            Ok(cv_detect_subject(img, sensitivity, feather))
        }

        /// Neural Sky Mask, with the guided filter following branches and hair.
        pub fn detect_sky(
            &self,
            photo_key: &str,
            img: &LinearImage,
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let seen = self.look_at(photo_key, img)?;
            let Some(sky) = seen.iter().find(|i| i.kind == Kind::Sky) else {
                return Ok(cv_detect_sky(img, sensitivity, feather));
            };
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);
            let mask = surface_mask(sky, &guide_srgb, out_w, out_h, feather);
            Ok(Self::detected(mask, out_w, out_h, sensitivity))
        }

        /// Interactive object segmentation from a click, a dragged box, or several clicks!
        #[allow(clippy::too_many_arguments)]
        pub fn detect_object_sam(
            &self,
            photo_key: &str,
            img: &LinearImage,
            seed_x: f32,
            seed_y: f32,
            box_w: f32,
            box_h: f32,
            extra_points: &[SamPointPrompt],
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);
            let emb = self.sam_embedding(photo_key, img)?;

            // Distinguish between a single click (small box <= 0.14) and a dragged bounding box!
            let boxed = (box_w > 0.145 || box_h > 0.145).then(|| centred_box(seed_x, seed_y, box_w, box_h));
            let outline = match (extra_points, boxed) {
                ([], None) => self.outline_clicked(photo_key, img, &emb, seed_x, seed_y)?,
                // Without the middle of the box, which can be background: between the legs, inside a wheel...
                ([], Some(drawn)) => self.outline_at(&emb, Some(self.fit_to_thing(photo_key, img, drawn)), &[])?,
                (points, _) => self.outline_at(&emb, boxed, points)?,
            };
            let mask = outline_alpha(&outline.logits, out_w, out_h);
            let radius = ((feather / 100.0) * 8.0 + 2.0).round() as usize;
            let mask = guided_filter_refine(&guide_srgb, &mask, out_w, out_h, radius.clamp(2, 12), 0.003);
            Ok(Self::detected(mask, out_w, out_h, sensitivity))
        }

        /// Loads LaMa ahead of its first use, which takes a few seconds.
        pub fn warm_up_inpainting(&self) -> Result<(), String> {
            let loaded = lock(&self.networks.lama.session).is_some();
            if !loaded {
                // The first run compiles the GPU shaders.
                let mut hole = vec![0u8; MODEL_SIDE * MODEL_SIDE];
                hole[MODEL_SIDE * MODEL_SIDE / 2] = 1;
                self.inpaint(&vec![0.5_f32; MODEL_SIDE * MODEL_SIDE * 3], &hole)?;
            }
            Ok(())
        }

        pub fn inpaint(&self, rgb: &[f32], hole: &[u8]) -> Result<Vec<f32>, String> {
            self.with_session(&self.networks.lama, |session| run_lama(session, rgb, hole))
        }

        /// Silhouettes of the objects of a close-up, looking at them with all their detail.
        fn outlines_up_close(&self, img: &LinearImage, plan: &CloseUp, boxes: &[Rect]) -> Option<Vec<ZoomedMask>> {
            let (iw, ih) = (img.width as f32, img.height as f32);
            let rect = ZoomedRect { x: plan.x / iw, y: plan.y / ih, w: plan.side / iw, h: plan.side / ih };
            let emb = self.encode_for_sam(img, &[rect.x, rect.y, rect.x + rect.w, rect.y + rect.h]).ok()?;
            let inside: Vec<Rect> = plan
                .members
                .iter()
                .map(|&i| {
                    let b = boxes[i];
                    let (x, y) = (|v: f32| (v - rect.x) / rect.w, |v: f32| (v - rect.y) / rect.h);
                    [x(b[0]), y(b[1]), x(b[2]), y(b[3])].map(|v| v.clamp(0.0, 1.0))
                })
                .collect();
            let outlines = match &inside[..] {
                // The other session, so that a click does not have to wait for the batch to be compiled.
                [one] => vec![self.outline_at(&emb, Some(*one), &[]).ok()?],
                many => self.outlines_in(&emb, many).ok()?,
            };
            let zoomed = |o: &Outline| ZoomedMask { rect, side: ZOOM_SIDE, alpha: outline_alpha(&o.logits, ZOOM_SIDE, ZOOM_SIDE) };
            Some(outlines.par_iter().map(zoomed).collect())
        }

        /// Object under a click, or inside a box centred there when it has a size, ready to be erased.
        pub fn select_removable(
            &self,
            photo_key: &str,
            img: &LinearImage,
            x: f32,
            y: f32,
            box_w: f32,
            box_h: f32,
        ) -> Result<BinaryMask, String> {
            let (w, h) = fit_dims_max(img.width, img.height, 512);
            let up_close = |bbox: Rect| {
                let plan = plan_close_ups(&[bbox], img.width, img.height, 1).pop()?;
                self.outlines_up_close(img, &plan, &[bbox])?.pop()
            };
            if box_w > 0.0 && box_h > 0.0 {
                let bbox = self.fit_to_thing(photo_key, img, centred_box(x, y, box_w, box_h));
                if let Some(zoomed) = up_close(bbox).filter(|z| z.alpha.iter().any(|&a| a > 0.5)) {
                    return Ok(removal_mask(img, &[0.0], 1, 1, Some(&zoomed), None));
                }
                let emb = self.sam_embedding(photo_key, img)?;
                let outline = self.outline_at(&emb, Some(bbox), &[])?;
                return Ok(removal_mask(img, &outline_alpha(&outline.logits, w, h), w, h, None, None));
            }
            let emb = self.sam_embedding(photo_key, img)?;
            let outline = self.outline_clicked(photo_key, img, &emb, x, y)?;
            let mask = outline_alpha(&outline.logits, w, h);
            let coarse = guided_filter_refine(&linear_to_srgb_resized(img, w, h), &mask, w, h, 2, 0.003);
            let zoomed = mask_bounding_box(&coarse, w, h).and_then(up_close).filter(|z| z.agrees_with(&coarse, w, h));
            Ok(removal_mask(img, &coarse, w, h, zoomed.as_ref(), Some((x, y))))
        }

        /// People, animals, vehicles and things that can be erased with one click.
        /// Everything recognized next to an object, where its shadow could be mistaken for it.
        fn beside(&self, photo_key: &str, img: &LinearImage, object: &BinaryMask) -> Option<BinaryMask> {
            let (w, h) = fit_dims_max(img.width, img.height, 512);
            let [x0, y0, x1, y1] = object.bounds()?.map(|v| v as f32);
            let (x0, x1) = (x0 / object.width as f32, x1 / object.width as f32);
            let (y0, y1) = (y0 / object.height as f32, y1 / object.height as f32);
            let seen = self.look_at_things(photo_key, img).ok()?;
            let near = |b: &Rect| {
                let far = 1.5 * (x1 - x0).max(y1 - y0) * img.width.max(img.height) as f32;
                let (dx, dy) = (far / img.width as f32, far / img.height as f32);
                b[0] < x1 + dx && b[2] > x0 - dx && b[1] < y1 + dy && b[3] > y0
            };
            let things: Vec<&Instance> = seen.iter().filter(|i| i.is_thing && near(&i.bbox)).collect();
            let guide_srgb = linear_to_srgb_resized(img, w, h);
            let masks: Vec<BinaryMask> = self
                .silhouettes(photo_key, img, &things, None, &guide_srgb, w, h, 0.0)
                .par_iter()
                .map(|alpha| removal_mask(img, alpha, w, h, None, None))
                .collect();
            all_together(&masks)
        }

        /// The shadow of an object selected by hand, without taking anything else for it.
        pub fn shadow_of(&self, photo_key: &str, img: &LinearImage, object: &BinaryMask) -> Option<BinaryMask> {
            cast_shadow(img, object, self.beside(photo_key, img, object).as_ref())
        }

        pub fn detect_removable(
            &self,
            photo_key: &str,
            img: &LinearImage,
            detailed: bool,
            cancelled: &dyn Fn() -> bool,
        ) -> Result<Vec<RemovableObject>, String> {
            let stop = || if cancelled() { Err("Búsqueda cancelada".to_string()) } else { Ok(()) };
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let seen = self.look_at_things(photo_key, img)?;
            let things: Vec<&Instance> = seen.iter().filter(|i| i.is_thing).collect();
            if things.is_empty() {
                return Ok(Vec::new());
            }
            stop()?;
            // The quick search leaves its silhouettes ready for the detailed one that follows it.
            let known = lock(&self.outline_cache).take();
            let known = known.filter(|(key, all)| key == photo_key && all.len() == things.len()).map(|(_, all)| all);
            let coarse = known.unwrap_or_else(|| {
                let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);
                self.silhouettes(photo_key, img, &things, None, &guide_srgb, out_w, out_h, 0.0)
            });
            let repeats = repeated(&things, &coarse);
            if !detailed {
                *lock(&self.outline_cache) = Some((photo_key.to_string(), coarse.clone()));
            }
            let (things, coarse): (Vec<&Instance>, Vec<Vec<f32>>) =
                things.into_iter().zip(coarse).zip(repeats).filter(|(_, repeat)| !repeat).map(|(kept, _)| kept).unzip();
            let mut zoomed: Vec<Option<ZoomedMask>> = things.iter().map(|_| None).collect();
            if detailed {
                let boxes: Vec<Rect> = things.iter().map(|t| t.bbox).collect();
                let fast = self.networks.sam_enc.on_gpu.load(Ordering::Relaxed);
                let limit = if fast { MAX_CLOSE_UPS } else { MAX_CLOSE_UPS_ON_CPU };
                for plan in plan_close_ups(&boxes, img.width, img.height, limit) {
                    stop()?;
                    for (&i, z) in plan.members.iter().zip(self.outlines_up_close(img, &plan, &boxes).unwrap_or_default()) {
                        // Only trust the close-up when it is clearly the same object.
                        zoomed[i] = z.agrees_with(&coarse[i], out_w, out_h).then_some(z);
                    }
                }
            }
            stop()?;
            let masks: Vec<BinaryMask> = coarse
                .par_iter()
                .zip(&zoomed)
                .map(|(coarse, zoomed)| removal_mask(img, coarse, out_w, out_h, zoomed.as_ref(), None))
                .collect();
            let taken = all_together(&masks);
            let shadows: Vec<Vec<u8>> = masks
                .par_iter()
                .map(|mask| cast_shadow(img, mask, taken.as_ref()).map(|s| s.to_rle()).unwrap_or_default())
                .collect();
            let sizes: Vec<f32> = masks.par_iter().map(|mask| mask.coverage_pct()).collect();
            let packed: Vec<Vec<u8>> = masks.par_iter().map(|mask| mask.to_rle()).collect();

            let shown: Vec<usize> =
                (0..masks.len()).filter(|&i| (0.01..=85.0).contains(&sizes[i])).collect();
            let labels = numbered(shown.iter().map(|&i| things[i].label));
            let mut objects = Vec::new();
            for (&i, label) in shown.iter().zip(labels) {
                let (thing, mask) = (things[i], &masks[i]);
                objects.push(RemovableObject {
                    id: format!("objeto_{}", objects.len() + 1),
                    label,
                    category: thing.kind.category().to_string(),
                    confidence: thing.confidence,
                    coverage_pct: sizes[i],
                    width: mask.width as u16,
                    height: mask.height as u16,
                    mask_rle: packed[i].clone(),
                    shadow_rle: shadows[i].clone(),
                });
            }
            Ok(objects)
        }
    }

    /// "Gato 1", "Gato 2"... but just "Perro" when there is only one.
    fn numbered<'a>(labels: impl Iterator<Item = &'a str> + Clone) -> Vec<String> {
        let mut seen_so_far = std::collections::HashMap::new();
        labels
            .clone()
            .map(|label| {
                let n = seen_so_far.entry(label).or_insert(0usize);
                *n += 1;
                if labels.clone().filter(|&other| other == label).count() > 1 {
                    format!("{label} {n}")
                } else {
                    label.to_string()
                }
            })
            .collect()
    }

    const ZOOM_SIDE: usize = 512;
    const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

    /// The scene network learned from photos that keep their proportions, with the rest of the square empty.
    fn scene_size(img: &LinearImage) -> (usize, usize) {
        let scale = VIEW_SIDE as f32 / img.width.max(img.height).max(1) as f32;
        let side = |len: u32| ((len as f32 * scale).round() as usize).clamp(16, VIEW_SIDE);
        (side(img.width), side(img.height))
    }

    /// Interleaved pixels as the planes the networks read.
    fn to_planes(srgb: &[f32], mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
        let mut out = vec![0.0_f32; srgb.len()];
        out.par_chunks_mut((srgb.len() / 3).max(1)).enumerate().for_each(|(c, plane)| {
            for (slot, px) in plane.iter_mut().zip(srgb.chunks_exact(3)) {
                *slot = (px[c] - mean[c]) / std[c];
            }
        });
        out
    }

    fn floats(value: &ort::value::DynValue) -> Result<Vec<f32>, String> {
        let (_, data) = value.try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        // A failing graphics driver may return garbage instead of an error.
        if data.iter().any(|v| v.is_nan()) {
            return Err("La red devolvió un resultado inválido".into());
        }
        Ok(data.to_vec())
    }

    fn centred_box(x: f32, y: f32, w: f32, h: f32) -> Rect {
        [x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5].map(|v| v.clamp(0.0, 1.0))
    }

    /// Answer of the silhouette network at another size, from 0 to 1.
    fn outline_alpha(logits: &[f32], w: usize, h: usize) -> Vec<f32> {
        outline_in_window(logits, w, h, Window { x0: 0, y0: 0, x1: w, y1: h })
    }

    fn outline_in_window(logits: &[f32], w: usize, h: usize, window: Window) -> Vec<f32> {
        // Resizing before converting keeps the edge where it was, in between two values.
        let scaled: Vec<f32> = logits.iter().map(|&v| v.clamp(-12.0, 12.0) / 24.0 + 0.5).collect();
        let mut out = resize_in_window(&scaled, SAM_MASK_SIDE, SAM_MASK_SIDE, w, h, window);
        for v in &mut out {
            *v = 1.0 / (1.0 + (-(*v - 0.5) * 24.0 * 1.15).exp());
        }
        out
    }

    fn solid(alpha: &[f32], width: usize, height: usize) -> BinaryMask {
        BinaryMask { width, height, data: alpha.iter().map(|&a| (a > 0.5) as u8).collect() }
    }

    /// Part of the image, `margin` pixels larger than the thing, where its silhouette can be.
    fn outline_window(thing: &Instance, outlines: &[Outline], w: usize, h: usize, margin: usize) -> Window {
        let scaled = |b: [usize; 4], from_w: usize, from_h: usize| {
            [b[0] * w / from_w, b[1] * h / from_h, (b[2] * w).div_ceil(from_w), (b[3] * h).div_ceil(from_h)]
        };
        let on_image = |v: f32, len: usize| (v.clamp(0.0, 1.0) * len as f32) as usize;
        let b = thing.bbox;
        let mut all = [on_image(b[0], w), on_image(b[1], h), on_image(b[2], w), on_image(b[3], h)];
        let outlined = outlines.iter().filter_map(|o| {
            Some(scaled(bounds_where(&o.logits, SAM_MASK_SIDE, |&v| v > -3.0)?, SAM_MASK_SIDE, SAM_MASK_SIDE))
        });
        let seen = thing.mask.iter().filter_map(|m| {
            Some(scaled(bounds_where(&m.data, m.width, |&v| v > 0.05)?, m.width, m.height))
        });
        for b in outlined.chain(seen) {
            all = [all[0].min(b[0]), all[1].min(b[1]), all[2].max(b[2]), all[3].max(b[3])];
        }
        Window::around(all, margin, w, h)
    }

    /// Whole silhouette of a thing, in its window: its own, what it is wearing, and the solid parts only the scene
    /// network saw, such as a foot behind another leg.
    fn join_outlines(thing: &Instance, outlines: &[Outline], out_w: usize, out_h: usize, window: Window) -> Vec<f32> {
        let (w, h) = (window.width(), window.height());
        let scene = thing.mask.as_ref().map(|m| resize_in_window(&m.data, m.width, m.height, out_w, out_h, window));
        let Some((own, worn)) = outlines.split_first().filter(|(own, _)| own.confidence > 0.45) else {
            return scene.unwrap_or_else(|| window.cut(&box_alpha(&thing.bbox, out_w, out_h), out_w));
        };
        let mut mask = outline_in_window(&own.logits, out_w, out_h, window);
        for piece in worn.iter().filter(|p| p.confidence > 0.6) {
            for (a, b) in mask.iter_mut().zip(outline_in_window(&piece.logits, out_w, out_h, window)) {
                *a = a.max(b);
            }
        }
        if let Some(scene) = scene {
            let (sharp, rough) = (solid(&mask, w, h), solid(&scene, w, h));
            let both = sharp.data.iter().zip(&rough.data).filter(|(a, b)| **a & **b != 0).count();
            let either = sharp.data.iter().zip(&rough.data).filter(|(a, b)| **a | **b != 0).count();
            if both * 10 > either * 6 {
                let mut joined = sharp;
                joined.add_solid_parts(&rough, out_w.max(out_h) as f32 / 100.0);
                for ((a, &j), &s) in mask.iter_mut().zip(&joined.data).zip(&scene) {
                    if j != 0 {
                        *a = a.max(s);
                    }
                }
            }
        }
        mask
    }

    fn box_alpha(b: &Rect, w: usize, h: usize) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = (((i % w) as f32 + 0.5) / w as f32, ((i / w) as f32 + 0.5) / h as f32);
                (x >= b[0] && x < b[2] && y >= b[1] && y < b[3]) as u8 as f32
            })
            .collect()
    }

    /// Sky, grass, walls...
    fn surface_mask(inst: &Instance, guide_srgb: &[f32], w: usize, h: usize, feather: f32) -> Vec<f32> {
        let Some(mask) = &inst.mask else { return vec![0.0; w * h] };
        let up = resize_alpha_bilinear(&mask.data, mask.width, mask.height, w, h);
        let radius = ((feather / 100.0) * 10.0 + 4.0).round() as usize;
        guided_filter_refine(guide_srgb, &up, w, h, radius.clamp(2, 16), 0.002)
    }

    /// Adds the hair and other fine edges the portrait network sees around a person, only when it is
    /// clearly looking at that person (guards distant tiny hikers!).
    fn blend_portrait(mask: &mut [f32], matte: &[f32], w: usize, h: usize, halo: usize) {
        let (mut inside, mut agreed) = (0.0_f32, 0.0_f32);
        for (&m, &p) in mask.iter().zip(matte) {
            if m > 0.5 {
                inside += 1.0;
                agreed += p;
            }
        }
        if agreed < inside.max(1.0) * 0.35 {
            return;
        }
        let around = dilate_alpha(mask, w, h, halo);
        for ((slot, &halo), &p) in mask.iter_mut().zip(&around).zip(matte) {
            let base = *slot;
            if halo > 0.05 {
                *slot = if base > 0.85 {
                    base.max(p)
                } else {
                    ((base * 0.45 + p * 0.55) * halo + base * (1.0 - halo)).clamp(0.0, 1.0)
                };
            }
        }
    }

    /// Whether a portrait matte is plausibly an actual human, in a photo where nothing was recognized.
    fn is_plausible_human_portrait(matte: &[f32], guide_srgb: &[f32], w: usize, h: usize) -> bool {
        let n = w * h;
        if n == 0 || matte.len() < n || guide_srgb.len() < n * 3 {
            return false;
        }
        let strong: Vec<f32> = matte.iter().copied().filter(|&v| v > 0.5).collect();
        let mean = strong.iter().sum::<f32>() / strong.len().max(1) as f32;
        if !(0.06..=0.92).contains(&(strong.len() as f32 / n as f32)) || mean < 0.76 {
            return false;
        }
        // Look for skin in the upper part.
        let Some([_, y0, _, y1]) = mask_bounding_box(matte, w, h) else {
            return false;
        };
        let rows = (((y0 + (y1 - y0) * 0.65) * h as f32).ceil() as usize).min(h);
        let (mut upper, mut skin) = (0usize, 0usize);
        for (&m, px) in matte[..rows * w].iter().zip(guide_srgb.chunks_exact(3)) {
            if m <= 0.65 {
                continue;
            }
            upper += 1;
            let (r, g, b) = (px[0] * 255.0, px[1] * 255.0, px[2] * 255.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            let looks_like_skin = luma > 38.0
                && (74.0..=130.0).contains(&cb)
                && (133.0..=178.0).contains(&cr)
                && r > g * 0.96
                && r > b;
            skin += looks_like_skin as usize;
        }
        mean >= 0.86 && skin as f32 >= upper.max(1) as f32 * 0.08
    }

    /// Where a close-up was taken, relative to the photo.
    #[derive(Clone, Copy)]
    struct ZoomedRect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
    }

    struct ZoomedMask {
        rect: ZoomedRect,
        side: usize,
        alpha: Vec<f32>,
    }

    impl ZoomedMask {
        /// Whether it is the same object as this silhouette of the whole photo.
        fn agrees_with(&self, coarse: &[f32], cw: usize, ch: usize) -> bool {
            let (mut both, mut either) = (0usize, 0usize);
            for (i, &a) in self.alpha.iter().enumerate() {
                let u = self.rect.x + ((i % self.side) as f32 + 0.5) / self.side as f32 * self.rect.w;
                let v = self.rect.y + ((i / self.side) as f32 + 0.5) / self.side as f32 * self.rect.h;
                let near = coarse[((v * ch as f32) as usize).min(ch - 1) * cw + ((u * cw as f32) as usize).min(cw - 1)];
                both += (a > 0.5 && near > 0.45) as usize;
                either += (a > 0.5 || near > 0.45) as usize;
            }
            both * 10 > either * 6
        }
    }

    fn all_together(masks: &[BinaryMask]) -> Option<BinaryMask> {
        let (first, others) = masks.split_first()?;
        let mut all = first.clone();
        for mask in others {
            all.data.par_iter_mut().zip(&mask.data).for_each(|(a, &b)| *a |= b);
        }
        Some(all)
    }

    /// Final area to erase, at the resolution recipes store.
    fn removal_mask(
        img: &LinearImage,
        coarse: &[f32],
        cw: usize,
        ch: usize,
        zoomed: Option<&ZoomedMask>,
        seed: Option<(f32, f32)>,
    ) -> BinaryMask {
        let scale = REMOVAL_MASK_LONG_EDGE as f32 / img.width.max(img.height) as f32;
        let w = ((img.width as f32 * scale).round() as usize).max(1);
        let h = ((img.height as f32 * scale).round() as usize).max(1);
        let margin = selection_margin(w, h);
        let mut bounds = bounds_where(coarse, cw, |&a| a > 0.2)
            .map(|b| [b[0] * w / cw, b[1] * h / ch, (b[2] * w).div_ceil(cw), (b[3] * h).div_ceil(ch)]);
        if let Some(z) = zoomed {
            let place = |v: f32, len: usize| (v.clamp(0.0, 1.0) * len as f32) as usize;
            let b = bounds.unwrap_or([w, h, 0, 0]);
            bounds = Some([
                b[0].min(place(z.rect.x, w)),
                b[1].min(place(z.rect.y, h)),
                b[2].max(place(z.rect.x + z.rect.w, w)),
                b[3].max(place(z.rect.y + z.rect.h, h)),
            ]);
        }
        let window = Window::around(bounds.unwrap_or([0; 4]), margin, w, h);
        let whole = alpha_f32_to_u8(&resize_in_window(coarse, cw, ch, w, h, window));
        let alpha = match zoomed {
            None => whole,
            Some(z) => {
                let mut out = vec![0u8; whole.len()];
                out.par_chunks_mut(window.width()).enumerate().for_each(|(y, row)| {
                    let v = (((window.y0 + y) as f32 + 0.5) / h as f32 - z.rect.y) / z.rect.h;
                    if !(0.0..1.0).contains(&v) {
                        return;
                    }
                    for (x, slot) in row.iter_mut().enumerate() {
                        let u = (((window.x0 + x) as f32 + 0.5) / w as f32 - z.rect.x) / z.rect.w;
                        if (0.0..1.0).contains(&u) {
                            let i = (v * z.side as f32) as usize * z.side + (u * z.side as f32) as usize;
                            *slot = (z.alpha[i].clamp(0.0, 1.0) * 255.0) as u8;
                        }
                    }
                });
                // The close-up has the better outline, but it sometimes misses an arm or a wheel.
                let solid = |alpha: &[u8]| BinaryMask {
                    width: window.width(),
                    height: window.height(),
                    data: alpha.iter().map(|&a| (a >= 128) as u8).collect(),
                };
                let mut joined = solid(&out);
                joined.add_solid_parts(&solid(&whole), 4.0);
                for (slot, &j) in out.iter_mut().zip(&joined.data) {
                    if j != 0 {
                        *slot = 255;
                    }
                }
                out
            }
        };
        selection_in_window(&alpha, window, w, h, seed)
    }

    fn run_lama(session: &mut Session, rgb: &[f32], hole: &[u8]) -> Result<Vec<f32>, String> {
        const N: usize = MODEL_SIDE * MODEL_SIDE;
        let mut image = vec![0.0_f32; N * 3];
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            for c in 0..3 {
                image[c * N + i] = px[c];
            }
        }
        let mask: Vec<f32> = hole.iter().map(|&h| (h != 0) as u8 as f32).collect();
        let image = Tensor::from_array(([1usize, 3, MODEL_SIDE, MODEL_SIDE], image)).map_err(|e| e.to_string())?;
        let mask = Tensor::from_array(([1usize, 1, MODEL_SIDE, MODEL_SIDE], mask)).map_err(|e| e.to_string())?;
        let outputs = session
            .run(ort::inputs!["image" => image, "mask" => mask])
            .map_err(|e| format!("LaMa: {e}"))?;
        let (_, planes) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("LaMa: {e}"))?;
        // A failing graphics driver may return garbage instead of an error.
        if planes.len() != N * 3 || planes.iter().any(|v| !v.is_finite()) {
            return Err("LaMa devolvió un resultado inválido".into());
        }
        Ok((0..N).flat_map(|i| [0, 1, 2].map(|c| planes[c * N + i] / 255.0)).collect())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::decode::ImageFormatKind;
        use crate::detection::{DETECTOR_CLASSES, SCENE_CLASSES};

        fn photo(w: u32, h: u32, pixel: impl Fn(f32, f32) -> [f32; 3]) -> LinearImage {
            let metadata: crate::decode::DecodedMetadata = serde_json::from_value(serde_json::json!({
                "format": ImageFormatKind::Png, "width": w, "height": h, "exif_orientation": 1,
                "captured_at": null, "has_alpha": false, "icc_profile_name": null,
                "assumed_srgb_warning": false, "is_raw": false, "camera_model": null,
                "camera_wb_kelvin_hint": null,
            }))
            .unwrap();
            let rgb = (0..w * h).flat_map(|i| pixel((i % w) as f32, (i / w) as f32)).collect();
            LinearImage::from_rgb_f32(w, h, rgb, metadata)
        }

        #[test]
        fn only_repeated_names_are_numbered() {
            assert_eq!(numbered(["Gato", "Perro", "Gato"].into_iter()), ["Gato 1", "Perro", "Gato 2"]);
        }

        /// Wrong settings for the graphics card do not fail, they return other numbers: the same
        /// networks on the CPU say what the right ones are.
        #[test]
        fn the_graphics_card_gives_the_same_results_as_the_cpu() {
            let _turn = one_at_a_time();
            let gpu = OnnxRuntimePool::new(discover_models_dir());
            let cpu = OnnxRuntimePool::new(discover_models_dir());
            for network in cpu.networks.all() {
                *lock(&network.session) = Some(cpu.build_session(network, Device::Cpu).unwrap());
            }

            let same = |name: &str, a: &[f32], b: &[f32]| {
                assert_eq!(a.len(), b.len(), "{name}");
                let largest = b.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
                let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / largest;
                // Normally they differ by a few millionths.
                assert!(worst < 0.002, "{name}: GPU and CPU differ by {worst}");
            };
            let alike = |name: &str, a: &[f32], b: &[f32], edge: f32| {
                let both = a.iter().zip(b).filter(|(a, b)| **a > edge && **b > edge).count();
                let either = a.iter().zip(b).filter(|(a, b)| **a > edge || **b > edge).count();
                assert!(both * 100 >= either * 96, "{name}: GPU and CPU share {both} of {either}");
            };
            // The detector returns its answers in order of confidence, and two may be tied.
            let sorted = |mut v: Vec<f32>| {
                v.sort_by(f32::total_cmp);
                v
            };
            let side = MODEL_SIDE;
            let hole: Vec<u8> = (0..side * side)
                .map(|i| ((200..320).contains(&(i % side)) && (180..330).contains(&(i / side))) as u8)
                .collect();
            let whole = [0.0, 0.0, 1.0, 1.0];
            // Repeated: the first use of a network and the next ones do not get the same memory.
            for round in 0..2 {
                let key = round.to_string();
                let image = photo(640, 480, |x, y| {
                    let wave = ((x * 0.07 + round as f32).sin() * (y * 0.05).cos()) * 0.2 + 0.4;
                    if (x - 190.0).hypot(y - 250.0) < 100.0 { [0.6, wave * 0.2, 0.05] } else { [wave, 0.4, 0.8 - wave] }
                });
                let (a, b) = (gpu.run_detector(&image, &whole).unwrap(), cpu.run_detector(&image, &whole).unwrap());
                same("detector, classes", &sorted(a.0), &sorted(b.0));
                same("detector, boxes", &sorted(a.1), &sorted(b.1));
                // These two work with half the precision in the graphics card: what counts is what they see.
                let (a, b) = (gpu.run_scene(&image).unwrap(), cpu.run_scene(&image).unwrap());
                assert_eq!(a.iter().map(|i| i.label).collect::<Vec<_>>(), b.iter().map(|i| i.label).collect::<Vec<_>>());
                for (a, b) in a.iter().zip(&b) {
                    alike(a.label, &a.mask.as_ref().unwrap().data, &b.mask.as_ref().unwrap().data, 0.5);
                }
                let (a, b) = (gpu.encode_for_sam(&image, &whole).unwrap(), cpu.encode_for_sam(&image, &whole).unwrap());
                let boxes = [[0.14, 0.31, 0.46, 0.73], [0.16, 0.33, 0.44, 0.71]];
                let (a, b) = (gpu.outlines_in(&a, &boxes).unwrap(), cpu.outlines_in(&b, &boxes).unwrap());
                for (a, b) in a.iter().zip(&b) {
                    alike("silhouette", &a.logits, &b.logits, 0.0);
                }
                same("portrait", &gpu.run_modnet(&key, &image).unwrap().2, &cpu.run_modnet(&key, &image).unwrap().2);
                let grain: Vec<f32> = (0..side * side * 3)
                    .map(|i| 0.3 + ((i * 7919 + round) % 1000) as f32 * 0.0003)
                    .collect();
                same("lama_inpaint", &gpu.inpaint(&grain, &hole).unwrap(), &cpu.inpaint(&grain, &hole).unwrap());
            }
            let answer = gpu.run_detector(&photo(64, 64, |_, _| [0.5; 3]), &whole).unwrap();
            assert_eq!(answer.0.len() % DETECTOR_CLASSES.len(), 0);
            assert_eq!(answer.0.len() / DETECTOR_CLASSES.len(), answer.1.len() / 4);
            let answer = gpu.scene_answer(&photo(64, 64, |_, _| [0.5; 3])).unwrap();
            assert_eq!(answer.0.len() / (SCENE_CLASSES.len() + 1), answer.1.len() / (SCENE_MASK_SIDE * SCENE_MASK_SIDE));
        }

        #[test]
        fn memory_is_given_back_and_everything_keeps_working() {
            let _turn = one_at_a_time();
            let mut pool = OnnxRuntimePool::new(discover_models_dir());
            Arc::get_mut(&mut pool.networks).unwrap().lama.megabytes = u64::MAX / 2;
            let image = photo(320, 240, |x, y| if (x - 160.0).hypot(y - 120.0) < 50.0 { [0.7, 0.1, 0.1] } else { [0.1, 0.3, 0.1] });
            let loaded = || pool.networks.all().iter().filter(|n| lock(&n.session).is_some()).count();
            let before = pool.select_removable("a", &image, 0.5, 0.5, 0.0, 0.0).unwrap();
            let used = loaded();
            assert!(used >= 4);
            pool.networks.release_unused(Duration::from_secs(3600));
            assert_eq!(loaded(), used, "what is in use stays");
            let taken = || graphics_memory().map_or(0, |(_, used)| used);
            let full = taken();
            pool.networks.release_unused(Duration::ZERO);
            assert_eq!(loaded(), 0);
            // Not only forgotten: the graphics card, if there is one, really gets it back.
            assert!(full < 500 || taken() < full / 2, "{full} MB before, {} MB after", taken());
            assert_eq!(pool.select_removable("b", &image, 0.5, 0.5, 0.0, 0.0).unwrap().data, before.data);
            // Asking for more than there is does not wait forever.
            let _loading = lock(&pool.networks.lama.session);
            pool.networks.make_room(&pool.networks.lama);
            assert!(graphics_memory().is_none() || lock(&pool.networks.sam_enc.session).is_none() || full < 500);
        }

        /// The ways of asking for a ball that stands out must return that ball, in its place.
        #[test]
        fn silhouettes_are_where_the_object_is() {
            let _turn = one_at_a_time();
            let pool = OnnxRuntimePool::new(discover_models_dir());
            let (cx, cy, r) = (900.0_f32, 300.0_f32, 60.0_f32);
            let image = photo(1200, 700, |x, y| {
                if (x - cx).hypot(y - cy) < r { [0.7, 0.05, 0.03] } else { [0.12, 0.3 + y * 0.0002, 0.1] }
            });
            let (x, y, side) = (cx / 1200.0, cy / 700.0, 2.0 * r);
            for (name, w, h) in [("click", 0.0, 0.0), ("box", side * 1.1 / 1200.0, side * 1.1 / 700.0)] {
                let mask = pool.select_removable("ball", &image, x, y, w, h).unwrap();
                let (mut inside, mut outside, mut size) = (0, 0, 0);
                for (i, &v) in mask.data.iter().enumerate() {
                    let at = |p: usize, len: usize, full: f32| (p as f32 + 0.5) / len as f32 * full;
                    let (px, py) = (at(i % mask.width, mask.width, 1200.0), at(i / mask.width, mask.height, 700.0));
                    let ball = (px - cx).hypot(py - cy) < r;
                    size += ball as usize;
                    inside += (ball && v != 0) as usize;
                    outside += (!ball && v != 0) as usize;
                }
                // All of it, with the thin margin that hides its edge when it is erased.
                assert!(inside * 100 > size * 98 && outside * 100 < size * 20, "{name}: {inside} + {outside} of {size}");
            }
        }
    }
}

/// Public façade managing local AI segmentation models with graceful CV fallback.
pub struct AiSegmentationEngine {
    #[cfg(feature = "ai-onnx")]
    pool: onnx_impl::OnnxRuntimePool,
    #[cfg(not(feature = "ai-onnx"))]
    models_dir: PathBuf,
}

impl AiSegmentationEngine {
    pub fn new(models_dir: Option<PathBuf>) -> Self {
        let dir = models_dir.unwrap_or_else(discover_models_dir);
        #[cfg(feature = "ai-onnx")]
        {
            Self {
                pool: onnx_impl::OnnxRuntimePool::new(dir),
            }
        }
        #[cfg(not(feature = "ai-onnx"))]
        {
            Self { models_dir: dir }
        }
    }

    pub fn status(&self) -> AiEngineStatus {
        #[cfg(feature = "ai-onnx")]
        {
            self.pool.status()
        }
        #[cfg(not(feature = "ai-onnx"))]
        {
            AiEngineStatus {
                models_ready: false,
                has_detector: false,
                has_modnet: false,
                has_sam: false,
                has_inpaint: false,
                execution_provider: "Respaldo CV clásico".into(),
                models_dir: self.models_dir.to_string_lossy().to_string(),
            }
        }
    }

    pub fn diagnose_photo(&self, photo_key: &str, img: &LinearImage) -> String {
        #[cfg(feature = "ai-onnx")]
        {
            self.pool.diagnose_models(photo_key, img)
        }
        #[cfg(not(feature = "ai-onnx"))]
        {
            let _ = (photo_key, img);
            "ai-onnx feature disabled".to_string()
        }
    }

    pub fn detect_all_layers(
        &self,
        photo_key: &str,
        img: &LinearImage,
        feather: f32,
    ) -> Vec<DetectedLayer> {
        #[cfg(feature = "ai-onnx")]
        {
            match self.pool.detect_all_layers(photo_key, img, feather) {
                Ok(layers) if !layers.is_empty() => return layers,
                Ok(_) => {
                    #[cfg(test)]
                    eprintln!("[AI-DIAG] detect_all_layers returned 0 ONNX layers; using CV fallback");
                }
                Err(_e) => {
                    #[cfg(test)]
                    eprintln!("[AI-DIAG] detect_all_layers ONNX error: {}", _e);
                }
            }
        }
        // Fallback: synthesize Subject + Sky + Background via classic CV
        let _ = (photo_key, feather);
        let subj = cv_detect_subject(img, 54.0, feather);
        let sky = cv_detect_sky(img, 52.0, feather);
        let bg_alpha: Vec<u8> = subj.alpha.iter().map(|&v| 255 - v).collect();
        vec![
            DetectedLayer {
                id: "cv_subject".into(),
                label: "Sujeto principal".into(),
                category: "subject".into(),
                confidence: 0.70,
                coverage_pct: coverage_u8(&subj.alpha),
                width: subj.width,
                height: subj.height,
                alpha: subj.alpha,
            },
            DetectedLayer {
                id: "cv_sky".into(),
                label: "Cielo".into(),
                category: "sky".into(),
                confidence: 0.65,
                coverage_pct: coverage_u8(&sky.alpha),
                width: sky.width,
                height: sky.height,
                alpha: sky.alpha,
            },
            DetectedLayer {
                id: "cv_bg".into(),
                label: "Fondo".into(),
                category: "background".into(),
                confidence: 0.70,
                coverage_pct: coverage_u8(&bg_alpha),
                width: subj.width,
                height: subj.height,
                alpha: bg_alpha,
            },
        ]
    }

    pub fn detect_person(
        &self,
        photo_key: &str,
        img: &LinearImage,
        sensitivity: f32,
        feather: f32,
    ) -> DetectedMask {
        #[cfg(feature = "ai-onnx")]
        {
            if let Ok(m) = self.pool.detect_person(photo_key, img, sensitivity, feather) {
                return m;
            }
        }
        let _ = photo_key;
        cv_detect_subject(img, sensitivity, feather)
    }

    pub fn detect_subject(
        &self,
        photo_key: &str,
        img: &LinearImage,
        sensitivity: f32,
        feather: f32,
    ) -> DetectedMask {
        #[cfg(feature = "ai-onnx")]
        {
            if let Ok(m) = self.pool.detect_subject(photo_key, img, sensitivity, feather) {
                return m;
            }
        }
        let _ = photo_key;
        cv_detect_subject(img, sensitivity, feather)
    }

    pub fn detect_sky(
        &self,
        photo_key: &str,
        img: &LinearImage,
        sensitivity: f32,
        feather: f32,
    ) -> DetectedMask {
        #[cfg(feature = "ai-onnx")]
        {
            if let Ok(m) = self.pool.detect_sky(photo_key, img, sensitivity, feather) {
                return m;
            }
        }
        let _ = photo_key;
        cv_detect_sky(img, sensitivity, feather)
    }

    pub fn detect_object(
        &self,
        photo_key: &str,
        img: &LinearImage,
        seed_x: f32,
        seed_y: f32,
        box_w: f32,
        box_h: f32,
        extra_points: &[SamPointPrompt],
        sensitivity: f32,
        feather: f32,
    ) -> DetectedMask {
        #[cfg(feature = "ai-onnx")]
        {
            if let Ok(m) = self.pool.detect_object_sam(
                photo_key,
                img,
                seed_x,
                seed_y,
                box_w,
                box_h,
                extra_points,
                sensitivity,
                feather,
            ) {
                return m;
            }
        }
        let _ = (photo_key, extra_points);
        cv_detect_object_at(img, seed_x, seed_y, box_w, box_h, sensitivity, feather)
    }

    /// Things in the photo that can be erased with one click (empty without the AI models).
    /// Without `detailed`, small objects are not looked at up close: sooner, but less precise.
    pub fn detect_removable(
        &self,
        photo_key: &str,
        img: &LinearImage,
        detailed: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<RemovableObject>, String> {
        #[cfg(feature = "ai-onnx")]
        {
            self.pool.detect_removable(photo_key, img, detailed, cancelled)
        }
        #[cfg(not(feature = "ai-onnx"))]
        {
            let _ = (photo_key, img, detailed, cancelled);
            Ok(Vec::new())
        }
    }

    /// Object under a click (or inside a dragged box) as an area to erase.
    pub fn select_removable(
        &self,
        photo_key: &str,
        img: &LinearImage,
        x: f32,
        y: f32,
        box_w: f32,
        box_h: f32,
    ) -> BinaryMask {
        #[cfg(feature = "ai-onnx")]
        if let Ok(mask) = self.pool.select_removable(photo_key, img, x, y, box_w, box_h) {
            return mask;
        }
        let _ = photo_key;
        let det = cv_detect_object_at(img, x, y, box_w, box_h, 50.0, 0.0);
        selection_from_alpha(&det.alpha, det.width as usize, det.height as usize, Some((x, y)))
    }

    /// The shadow of an object selected with `select_removable`.
    pub fn shadow_of(&self, photo_key: &str, img: &LinearImage, object: &BinaryMask) -> Option<BinaryMask> {
        #[cfg(feature = "ai-onnx")]
        {
            self.pool.shadow_of(photo_key, img, object)
        }
        #[cfg(not(feature = "ai-onnx"))]
        {
            let _ = photo_key;
            cast_shadow(img, object, None)
        }
    }

    /// Whether objects are erased with AI or with the simple fallback.
    pub fn has_inpainting(&self) -> bool {
        self.status().has_inpaint
    }

    /// Loads the removal model in advance so the first object does not have to wait for it.
    pub fn warm_up_inpainting(&self) {
        #[cfg(feature = "ai-onnx")]
        let _ = self.pool.warm_up_inpainting();
    }
}

impl Inpainter for AiSegmentationEngine {
    fn inpaint(&self, rgb: &[f32], hole: &[u8]) -> Option<Vec<f32>> {
        #[cfg(feature = "ai-onnx")]
        if let Ok(fill) = self.pool.inpaint(rgb, hole) {
            return Some(fill);
        }
        SmoothInpainter.inpaint(rgb, hole)
    }
}

/// Tests that load the networks take turns: they share the memory of the graphics card, and one of them
/// measures it.
#[cfg(test)]
pub(crate) fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the AI models are in this folder.
pub fn is_models_dir(dir: &Path) -> bool {
    ["dfine_objects365.onnx", "sam2_encoder.onnx"].iter().any(|file| dir.join(file).is_file())
}

/// Searches standard local installation & development locations for the bundled ONNX models.
pub fn discover_models_dir() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("resources").join("models"));
            candidates.push(dir.join("models"));
            // Running the copy of MaraLens.exe kept in the project folder
            candidates.push(dir.join("src-tauri").join("resources").join("models"));
            // Running from target/release/maralens.exe inside workspace
            if let Some(root) = dir.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("src-tauri").join("resources").join("models"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("src-tauri").join("resources").join("models"));
        candidates.push(cwd.join("resources").join("models"));
        candidates.push(cwd.join("models"));
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../src-tauri/resources/models"));

    for c in &candidates {
        if is_models_dir(c) {
            return c.clone();
        }
    }
    candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from("resources/models"))
}

// ============================================================================
// IMAGE PREPROCESSING, POSTPROCESSING & GUIDED FILTER HELPERS
// ============================================================================

fn coverage_u8(alpha: &[u8]) -> f32 {
    if alpha.is_empty() {
        return 0.0;
    }
    let cnt = alpha.iter().filter(|&&v| v > 115).count();
    (cnt as f32 / alpha.len() as f32) * 100.0
}

fn alpha_f32_to_u8(alpha: &[f32]) -> Vec<u8> {
    alpha
        .par_iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

fn apply_sensitivity_gamma(alpha: &mut [f32], sensitivity: f32) {
    // sensitivity 50 = neutral; higher expands soft edges, lower tightens core mask
    let bias = ((sensitivity - 50.0) / 50.0).clamp(-1.0, 1.0);
    if bias.abs() < 0.03 {
        return;
    }
    let gamma = 2.0_f32.powf(-bias * 0.75);
    for v in alpha.iter_mut() {
        *v = v.clamp(0.0, 1.0).powf(gamma);
    }
}

fn fit_dims_max(w: u32, h: u32, max_long: usize) -> (usize, usize) {
    let w = w.max(1) as f32;
    let h = h.max(1) as f32;
    let long = w.max(h);
    let scale = if long > max_long as f32 {
        max_long as f32 / long
    } else {
        1.0
    };
    let ow = ((w * scale).round() as usize).max(16);
    let oh = ((h * scale).round() as usize).max(16);
    (ow, oh)
}

fn fit_dims_divisible(w: u32, h: u32, max_long: usize, div: usize) -> (usize, usize) {
    let (rw, rh) = fit_dims_max(w, h, max_long);
    let ow = ((rw + div / 2) / div * div).max(div * 4);
    let oh = ((rh + div / 2) / div * div).max(div * 4);
    (ow, oh)
}

/// Area of the photo (x0, y0, x1, y1 from 0 to 1) resized to `(dw, dh)` as perceptual sRGB [0..1], which
/// is what the networks learned from. Every source pixel counts, so fine detail does not turn into noise.
fn srgb_area_resized(img: &LinearImage, area: &[f32; 4], dw: usize, dh: usize) -> Vec<f32> {
    /// For each output position, the first source position and the weights from there on.
    fn weights(from: f32, to: f32, len: usize, out: usize) -> Vec<(usize, Vec<f32>)> {
        let scale = (to - from) * len as f32 / out as f32;
        let reach = scale.max(1.0);
        (0..out)
            .map(|i| {
                let centre = from * len as f32 + (i as f32 + 0.5) * scale - 0.5;
                let first = ((centre - reach).ceil().max(0.0) as usize).min(len - 1);
                let last = ((centre + reach).floor().max(0.0) as usize).clamp(first, len - 1);
                let raw: Vec<f32> =
                    (first..=last).map(|s| (1.0 - (s as f32 - centre).abs() / reach).max(0.0)).collect();
                let total: f32 = raw.iter().sum();
                if total > 1e-6 {
                    (first, raw.into_iter().map(|v| v / total).collect())
                } else {
                    (first, vec![1.0])
                }
            })
            .collect()
    }
    let (sw, sh) = (img.width as usize, img.height as usize);
    let columns = weights(area[0], area[2], sw, dw);
    let rows = weights(area[1], area[3], sh, dh);
    let top = rows.first().map_or(0, |r| r.0);
    let bottom = rows.iter().map(|r| r.0 + r.1.len()).max().unwrap_or(0);

    let mut narrow = vec![0.0_f32; (bottom - top) * dw * 3];
    narrow.par_chunks_mut(dw * 3).enumerate().for_each(|(y, row)| {
        let src = &img.rgb[(top + y) * sw * 3..(top + y + 1) * sw * 3];
        for (slot, (first, weights)) in row.chunks_exact_mut(3).zip(&columns) {
            for (px, &weight) in src[first * 3..].chunks_exact(3).zip(weights) {
                for c in 0..3 {
                    slot[c] += px[c] * weight;
                }
            }
        }
    });
    let mut out = vec![0.0_f32; dw * dh * 3];
    out.par_chunks_mut(dw * 3).zip(&rows).for_each(|(row, (first, weights))| {
        for (src, &weight) in narrow[(first - top) * dw * 3..].chunks_exact(dw * 3).zip(weights) {
            for (slot, &v) in row.iter_mut().zip(src) {
                *slot += v * weight;
            }
        }
        for v in row {
            *v = linear_to_srgb_clamped(*v);
        }
    });
    out
}

/// The whole photo resized to `(dw, dh)` as perceptual sRGB [0..1].
fn linear_to_srgb_resized(img: &LinearImage, dw: usize, dh: usize) -> Vec<f32> {
    srgb_area_resized(img, &[0.0, 0.0, 1.0, 1.0], dw, dh)
}

fn resize_alpha_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    resize_in_window(src, sw, sh, dw, dh, Window { x0: 0, y0: 0, x1: dw, y1: dh })
}

/// Only the part inside `window` of the mask resized to `(dw, dh)`.
fn resize_in_window(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize, window: Window) -> Vec<f32> {
    if sw == dw && sh == dh {
        return window.cut(src, sw);
    }
    // Pixel centres, not corners: otherwise outlines shift towards the middle of the photo.
    let from = |i: usize, src_len: usize, dst_len: usize| {
        let at = ((i as f32 + 0.5) * src_len as f32 / dst_len as f32 - 0.5).clamp(0.0, (src_len - 1) as f32);
        let low = at.floor() as usize;
        (low, (low + 1).min(src_len - 1), at - low as f32)
    };
    let columns: Vec<_> = (window.x0..window.x1).map(|x| from(x, sw, dw)).collect();
    let mut out = vec![0.0_f32; window.width() * window.height()];
    out.par_chunks_mut(window.width().max(1)).enumerate().for_each(|(y, row)| {
        let (y0, y1, fy) = from(window.y0 + y, sh, dh);
        let (upper, lower) = (&src[y0 * sw..(y0 + 1) * sw], &src[y1 * sw..(y1 + 1) * sw]);
        for (slot, &(x0, x1, fx)) in row.iter_mut().zip(&columns) {
            let top = upper[x0] * (1.0 - fx) + upper[x1] * fx;
            let bottom = lower[x0] * (1.0 - fx) + lower[x1] * fx;
            *slot = (top * (1.0 - fy) + bottom * fy).clamp(0.0, 1.0);
        }
    });
    out
}

/// Finds a reliable interior point inside a mask (distance-weighted peak) to click on it.
fn find_mask_interior_anchor(mask: &[f32], w: usize, h: usize, bbox: [f32; 4]) -> (f32, f32) {
    let mut best_x = (bbox[0] + bbox[2]) * 0.5;
    let mut best_y = (bbox[1] + bbox[3]) * 0.5;
    let mut best_score = -1.0_f32;
    let cx = best_x;
    let cy = best_y;
    for y in 0..h {
        let ny = (y as f32 + 0.5) / h.max(1) as f32;
        for x in 0..w {
            let v = mask[y * w + x];
            if v < 0.55 {
                continue;
            }
            let nx = (x as f32 + 0.5) / w.max(1) as f32;
            let d = ((nx - cx).powi(2) + (ny - cy).powi(2)).sqrt();
            let score = v - d * 0.4;
            if score > best_score {
                best_score = score;
                best_x = nx;
                best_y = ny;
            }
        }
    }
    (best_x.clamp(0.01, 0.99), best_y.clamp(0.01, 0.99))
}

fn mask_bounding_box(mask: &[f32], w: usize, h: usize) -> Option<[f32; 4]> {
    let mut x0 = w;
    let mut y0 = h;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] > 0.5 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([
        x0 as f32 / w.max(1) as f32,
        y0 as f32 / h.max(1) as f32,
        (x1 + 1) as f32 / w.max(1) as f32,
        (y1 + 1) as f32 / h.max(1) as f32,
    ])
}

/// Fast separable morphological max-dilation for hair halo fusion.
fn dilate_alpha(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let r = radius.max(1);
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            let mut m = 0.0_f32;
            for sx in lo..=hi {
                m = m.max(src[base + sx]);
            }
            row[x] = m;
        }
    });
    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 0.0_f32;
            for sy in lo..=hi {
                m = m.max(tmp[sy * w + x]);
            }
            row[x] = m;
        }
    });
    out
}

/// O(N) Box Mean filter via separable sliding sums for real-time Guided Filter edge matting.
fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        let mut prefix = vec![0.0_f32; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + src[base + x];
        }
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            row[x] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1) as f32;
        }
    });

    let mut out = vec![0.0_f32; w * h];
    for x in 0..w {
        let mut acc = 0.0_f32;
        let mut prefix = vec![0.0_f32; h + 1];
        for y in 0..h {
            acc += tmp[y * w + x];
            prefix[y + 1] = acc;
        }
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            out[y * w + x] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1) as f32;
        }
    }
    out
}

/// Fast Luminance-Guided Filter (He et al.) aligning soft neural mask edges to actual photo contours!
fn guided_filter_refine(
    guide_srgb: &[f32],
    p: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w * h;
    let mut g = vec![0.0_f32; n];
    for i in 0..n {
        g[i] = 0.299 * guide_srgb[i * 3] + 0.587 * guide_srgb[i * 3 + 1] + 0.114 * guide_srgb[i * 3 + 2];
    }

    let mean_g = box_mean(&g, w, h, radius);
    let mean_p = box_mean(p, w, h, radius);
    let gg: Vec<f32> = g.iter().map(|&v| v * v).collect();
    let gp: Vec<f32> = g.iter().zip(p.iter()).map(|(&a, &b)| a * b).collect();
    let mean_gg = box_mean(&gg, w, h, radius);
    let mean_gp = box_mean(&gp, w, h, radius);

    let mut a = vec![0.0_f32; n];
    let mut b = vec![0.0_f32; n];
    for i in 0..n {
        let var_g = (mean_gg[i] - mean_g[i] * mean_g[i]).max(0.0);
        let cov_gp = mean_gp[i] - mean_g[i] * mean_p[i];
        a[i] = cov_gp / (var_g + eps);
        b[i] = mean_p[i] - a[i] * mean_g[i];
    }
    let mean_a = box_mean(&a, w, h, radius);
    let mean_b = box_mean(&b, w, h, radius);

    let mut out = vec![0.0_f32; n];
    for i in 0..n {
        out[i] = (mean_a[i] * g[i] + mean_b[i]).clamp(0.0, 1.0);
    }
    out
}
