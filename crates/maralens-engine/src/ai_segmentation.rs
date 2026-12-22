//! Local Offline Multi-Model Neural Segmentation Engine for MaraLens (F02).
//!
//! Runs 100% locally/offline with ZERO telemetry and ZERO cloud calls using ONNX Runtime (`ort`)
//! with DirectML GPU acceleration on Windows (RTX/RX/Arc) and seamless multi-threaded CPU fallback:
//!
//! 1. **DETR-ResNet50-Panoptic (`detr_panoptic.onnx`, Apache-2.0):**
//!    Full 250-class COCO Panoptic Transformer discovering individual people (`Persona 1`, `Persona 2`),
//!    objects/animals/vehicles, and scene stuff (`Cielo`, `Árboles`, `Edificio`, `Agua`, `Montaña`, etc.).
//! 2. **MobileSAM (`mobilesam_encoder.onnx` + `mobilesam_decoder.onnx`, MIT/Apache-2.0):**
//!    Real Segment Anything Model (TinyViT 1024px encoder cached per photo + multi-mask IoU decoder)
//!    for interactive click/box object isolation AND refining DETR instance bounding boxes to pixel-sharp silhouettes.
//! 3. **MODNet (`modnet_portrait.onnx`, Apache-2.0):**
//!    Dedicated trimap-free human portrait alpha matting network for hair-strand-accurate person cutouts.

use std::path::PathBuf;
use std::sync::Mutex;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::color::linear_to_srgb_clamped;
use crate::decode::LinearImage;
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

/// Summary of the local AI engine readiness (shown in Preferences / Masks Studio).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiEngineStatus {
    pub models_ready: bool,
    pub has_detr: bool,
    pub has_modnet: bool,
    pub has_sam: bool,
    pub execution_provider: String,
    pub models_dir: String,
}

/// Interactive prompt point for MobileSAM (normalized photo coordinates [0,1]).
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
    use ort::environment::Environment;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::Tensor;

    #[derive(Clone)]
    struct CachedSamEmbedding {
        photo_key: String,
        enc_w: u32,
        enc_h: u32,
        embedding: Vec<f32>, // [1, 256, 64, 64]
    }

    #[derive(Clone)]
    struct DetrInstance {
        class_id: usize,
        label_es: String,
        category: String,
        confidence: f32,
        /// Normalized [x0, y0, x1, y1]
        bbox: [f32; 4],
        /// Soft probability mask [0..1] at mask_w x mask_h
        mask_w: usize,
        mask_h: usize,
        mask: Vec<f32>,
        is_thing: bool,
    }

    #[derive(Clone)]
    struct CachedDetrResult {
        photo_key: String,
        instances: Vec<DetrInstance>,
        /// Highest raw softmax probability seen for COCO class 1 (`person`) across all 100 queries,
        /// used as a soft prior to decide whether MODNet close-up portrait fallback is plausible.
        max_person_conf: f32,
    }

    #[derive(Clone)]
    struct CachedModnetResult {
        photo_key: String,
        w: usize,
        h: usize,
        alpha: Vec<f32>,
    }

    pub struct OnnxRuntimePool {
        models_dir: PathBuf,
        env: Option<Environment>,
        provider_label: Mutex<String>,
        detr: Mutex<Option<Session>>,
        modnet: Mutex<Option<Session>>,
        sam_enc: Mutex<Option<Session>>,
        sam_dec: Mutex<Option<Session>>,
        sam_cache: Mutex<Option<CachedSamEmbedding>>,
        detr_cache: Mutex<Option<CachedDetrResult>>,
        modnet_cache: Mutex<Option<CachedModnetResult>>,
    }

    impl OnnxRuntimePool {
        pub fn new(models_dir: PathBuf) -> Self {
            let env = ort::init()
                .with_name("MaraLensLocalAI")
                .with_telemetry(false)
                .build()
                .ok();
            Self {
                models_dir,
                env,
                provider_label: Mutex::new("CPU / DirectML (bajo demanda)".to_string()),
                detr: Mutex::new(None),
                modnet: Mutex::new(None),
                sam_enc: Mutex::new(None),
                sam_dec: Mutex::new(None),
                sam_cache: Mutex::new(None),
                detr_cache: Mutex::new(None),
                modnet_cache: Mutex::new(None),
            }
        }

        pub fn status(&self) -> AiEngineStatus {
            let has_detr = self.models_dir.join("detr_panoptic.onnx").is_file();
            let has_modnet = self.models_dir.join("modnet_portrait.onnx").is_file();
            let has_sam = self.models_dir.join("mobilesam_encoder.onnx").is_file()
                && self.models_dir.join("mobilesam_decoder.onnx").is_file();
            let provider = self
                .provider_label
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            AiEngineStatus {
                models_ready: has_detr || has_modnet || has_sam,
                has_detr,
                has_modnet,
                has_sam,
                execution_provider: provider,
                models_dir: self.models_dir.to_string_lossy().to_string(),
            }
        }

        fn build_session(&self, file_name: &str, prefer_directml: bool) -> Result<Session, String> {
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

            // Try DirectML GPU first for FP32 models on Windows (accelerated on RTX 2050 / DirectX 12!)
            #[cfg(windows)]
            if prefer_directml {
                use ort::ep::directml::PerformancePreference;
                use ort::ep::DirectML;
                let dml_attempt = (|| -> ort::Result<Session> {
                    let s = Session::builder(env)?
                        .with_optimization_level(GraphOptimizationLevel::Level3)?
                        .with_parallel_execution(false)?
                        .with_memory_pattern(false)?
                        .with_execution_providers([DirectML::default()
                            .with_performance_preference(PerformancePreference::HighPerformance)
                            .build()])?
                        .commit_from_file(&path)?;
                    Ok(s)
                })();

                if let Ok(sess) = dml_attempt {
                    *self.provider_label.lock().unwrap_or_else(|e| e.into_inner()) =
                        "DirectML GPU (DirectX 12) + CPU".to_string();
                    return Ok(sess);
                }
            }

            let _ = prefer_directml;
            let cpu_sess = (|| -> ort::Result<Session> {
                let s = Session::builder(env)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)?
                    .with_intra_threads(threads)?
                    .commit_from_file(&path)?;
                Ok(s)
            })()
            .map_err(|e| format!("Error al cargar {}: {}", file_name, e))?;

            let mut lbl = self.provider_label.lock().unwrap_or_else(|e| e.into_inner());
            if lbl.contains("bajo demanda") {
                *lbl = format!("CPU SIMD ({} hilos)", threads);
            }
            Ok(cpu_sess)
        }

        pub fn diagnose_models(&self, photo_key: &str, img: &LinearImage) -> String {
            let mut out = String::new();
            let t0 = std::time::Instant::now();
            match self.run_detr(photo_key, img) {
                Ok((insts, max_p)) => {
                    let summary: Vec<String> = insts
                        .iter()
                        .map(|i| {
                            format!(
                                "{}(id={},conf={:.2},mask={}x{},box=[{:.2},{:.2},{:.2},{:.2}])",
                                i.label_es, i.class_id, i.confidence, i.mask_w, i.mask_h,
                                i.bbox[0], i.bbox[1], i.bbox[2], i.bbox[3]
                            )
                        })
                        .collect();
                    out.push_str(&format!(
                        "DETR OK ({:.0}ms, {} dets, max_person={:.2}): [{}]\n",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        insts.len(),
                        max_p,
                        summary.join(", ")
                    ));
                }
                Err(e) => {
                    out.push_str(&format!(
                        "DETR ERR ({:.0}ms): {}\n",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        e
                    ));
                }
            }
            let t1 = std::time::Instant::now();
            match self.run_modnet(photo_key, img) {
                Ok((w, h, a)) => {
                    let cov = a.iter().filter(|&&v| v > 0.5).count() as f32 / a.len().max(1) as f32 * 100.0;
                    out.push_str(&format!(
                        "MODNet OK ({:.0}ms, {}x{}, fg={:.1}%)\n",
                        t1.elapsed().as_secs_f64() * 1000.0,
                        w,
                        h,
                        cov
                    ));
                }
                Err(e) => {
                    out.push_str(&format!(
                        "MODNet ERR ({:.0}ms): {}\n",
                        t1.elapsed().as_secs_f64() * 1000.0,
                        e
                    ));
                }
            }
            let t2 = std::time::Instant::now();
            match self.ensure_sam_embedding(photo_key, img) {
                Ok(emb) => {
                    let enc_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    let t3 = std::time::Instant::now();
                    let dec = self.decode_sam_prompt(
                        &emb,
                        None,
                        &[SamPointPrompt { x: 0.5, y: 0.5, positive: true }],
                        256,
                        256,
                    );
                    match dec {
                        Ok((m, iou)) => {
                            let cov = m.iter().filter(|&&v| v > 0.5).count() as f32 / m.len().max(1) as f32 * 100.0;
                            out.push_str(&format!(
                                "MobileSAM OK (enc={:.0}ms, dec={:.0}ms, iou={:.2}, fg={:.1}%)\n",
                                enc_ms,
                                t3.elapsed().as_secs_f64() * 1000.0,
                                iou,
                                cov
                            ));
                        }
                        Err(e) => out.push_str(&format!("MobileSAM DEC ERR: {}\n", e)),
                    }
                }
                Err(e) => out.push_str(&format!("MobileSAM ENC ERR: {}\n", e)),
            }
            out
        }

        /// Runs DETR-ResNet50-Panoptic (cached per photo_key!) returning all semantic & instance detections
        /// plus the highest raw `person` query probability observed.
        fn run_detr(&self, photo_key: &str, img: &LinearImage) -> Result<(Vec<DetrInstance>, f32), String> {
            {
                let guard = self.detr_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref c) = *guard {
                    if c.photo_key == photo_key {
                        return Ok((c.instances.clone(), c.max_person_conf));
                    }
                }
            }

            let mut sess_guard = self.detr.lock().unwrap_or_else(|e| e.into_inner());
            if sess_guard.is_none() {
                // Quantized INT8 DETR runs fastest and most reliably on AVX2 multi-threaded CPU
                *sess_guard = Some(self.build_session("detr_panoptic.onnx", false)?);
            }
            let session = sess_guard.as_mut().unwrap();

            // Resize preserving aspect ratio at DETR's native 800px scale (multiples of 32)
            // for sharper multi-person & small-subject recall!
            let (in_w, in_h) = fit_dims_divisible(img.width, img.height, 800, 32);
            let srgb = linear_to_srgb_resized(img, in_w, in_h);

            // ImageNet normalized NCHW [1, 3, in_h, in_w]
            let mean = [0.485_f32, 0.456, 0.406];
            let std = [0.229_f32, 0.224, 0.225];
            let hw = in_w * in_h;
            let mut nchw = vec![0.0_f32; 3 * hw];
            for i in 0..hw {
                nchw[i] = (srgb[i * 3] - mean[0]) / std[0];
                nchw[hw + i] = (srgb[i * 3 + 1] - mean[1]) / std[1];
                nchw[2 * hw + i] = (srgb[i * 3 + 2] - mean[2]) / std[2];
            }
            // Inspect `pixel_mask` declared shape (Optimum-exported DETR may fix pixel_mask to [B, 64, 64]!)
            let (pm_h, pm_w) = session
                .inputs()
                .iter()
                .find(|inp| inp.name() == "pixel_mask")
                .and_then(|inp| inp.dtype().tensor_shape())
                .map(|sh| {
                    let h = if sh.len() >= 2 && sh[1] > 0 { sh[1] as usize } else { in_h };
                    let w = if sh.len() >= 3 && sh[2] > 0 { sh[2] as usize } else { in_w };
                    (h, w)
                })
                .unwrap_or((in_h, in_w));
            let mask_in = vec![1_i64; pm_h * pm_w];

            let pv_tensor = Tensor::from_array(([1usize, 3, in_h, in_w], nchw))
                .map_err(|e| format!("DETR tensor pixel_values: {}", e))?;
            let pm_tensor = Tensor::from_array(([1usize, pm_h, pm_w], mask_in))
                .map_err(|e| format!("DETR tensor pixel_mask: {}", e))?;

            let outputs = session
                .run(ort::inputs!["pixel_values" => pv_tensor, "pixel_mask" => pm_tensor])
                .map_err(|e| format!("DETR inference error: {}", e))?;

            let (logits_shape, logits) = outputs["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("DETR logits extract: {}", e))?;
            let (_, pred_boxes) = outputs["pred_boxes"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("DETR boxes extract: {}", e))?;
            let (masks_shape, pred_masks) = outputs["pred_masks"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("DETR masks extract: {}", e))?;

            let num_queries = logits_shape[1] as usize;
            let num_classes = logits_shape[2] as usize; // 251 (250 + no-object)
            let mh = masks_shape[2] as usize;
            let mw = masks_shape[3] as usize;
            let mask_area = mh * mw;
            let no_obj_class = num_classes - 1;

            // 1. Filter confident queries
            struct RawQ {
                q_idx: usize,
                class_id: usize,
                prob: f32,
                bbox: [f32; 4],
            }
            let mut active: Vec<RawQ> = Vec::new();
            let mut max_person_conf = 0.0_f32;
            for q in 0..num_queries {
                let row = &logits[q * num_classes..(q + 1) * num_classes];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0_f32;
                for &v in row {
                    sum_e += (v - max_l).exp();
                }
                if num_classes > 1 {
                    let p_person = (row[1] - max_l).exp() / sum_e.max(1e-8);
                    if p_person > max_person_conf {
                        max_person_conf = p_person;
                    }
                }
                let mut best_c = 0usize;
                let mut best_p = 0.0_f32;
                for (c, &v) in row.iter().enumerate() {
                    let p = (v - max_l).exp() / sum_e.max(1e-8);
                    if p > best_p {
                        best_p = p;
                        best_c = c;
                    }
                }
                if best_c == 0 || best_c == no_obj_class {
                    continue;
                }
                let min_conf = if best_c == 1 {
                    0.32
                } else if best_c >= 92 {
                    0.35
                } else {
                    0.42
                };
                if best_p < min_conf {
                    continue;
                }
                let b = &pred_boxes[q * 4..(q + 1) * 4];
                let x0 = (b[0] - b[2] * 0.5).clamp(0.0, 1.0);
                let y0 = (b[1] - b[3] * 0.5).clamp(0.0, 1.0);
                let x1 = (b[0] + b[2] * 0.5).clamp(0.0, 1.0);
                let y1 = (b[1] + b[3] * 0.5).clamp(0.0, 1.0);
                if (x1 - x0) < 0.014 || (y1 - y0) < 0.014 {
                    continue;
                }
                active.push(RawQ {
                    q_idx: q,
                    class_id: best_c,
                    prob: best_p,
                    bbox: [x0, y0, x1, y1],
                });
            }

            // 2. Standard Panoptic per-pixel winner-take-all + soft probability map
            let mut winner_q = vec![usize::MAX; mask_area];
            let mut winner_score = vec![0.0_f32; mask_area];
            let mut query_probs: Vec<Vec<f32>> = Vec::with_capacity(active.len());

            for (ai, rq) in active.iter().enumerate() {
                let m_slice = &pred_masks[rq.q_idx * mask_area..(rq.q_idx + 1) * mask_area];
                let mut probs = vec![0.0_f32; mask_area];
                for p in 0..mask_area {
                    let sig = 1.0 / (1.0 + (-m_slice[p]).exp());
                    probs[p] = sig;
                    let score = sig * rq.prob;
                    if score > winner_score[p] && sig >= 0.28 {
                        winner_score[p] = score;
                        winner_q[p] = ai;
                    }
                }
                query_probs.push(probs);
            }

            // 3. Build clean DetrInstance entries (merging duplicate stuff queries of the same class!)
            let mut instances: Vec<DetrInstance> = Vec::new();
            for (ai, rq) in active.iter().enumerate() {
                let is_thing = rq.class_id < 92;
                let mut mask = vec![0.0_f32; mask_area];
                let mut area_count = 0usize;
                for p in 0..mask_area {
                    let v = if winner_q[p] == ai {
                        query_probs[ai][p]
                    } else if !is_thing && query_probs[ai][p] > 0.62 {
                        query_probs[ai][p] * 0.65
                    } else {
                        0.0
                    };
                    mask[p] = v;
                    if v > 0.42 {
                        area_count += 1;
                    }
                }
                let coverage = area_count as f32 / mask_area.max(1) as f32;
                let bbox_area = (rq.bbox[2] - rq.bbox[0]).max(0.0) * (rq.bbox[3] - rq.bbox[1]).max(0.0);
                let min_cov = if rq.class_id == 1 {
                    0.003
                } else if is_thing {
                    0.006
                } else {
                    0.015
                };
                // For high-confidence "things" (Person/Animal/Vehicle/Object), keep even if INT8
                // pred_masks under-segmented — Grounded-SAM will segment the exact bbox cleanly!
                let keep_by_box = is_thing && rq.prob >= 0.50 && bbox_area >= 0.0035;
                if coverage < min_cov && !keep_by_box {
                    continue;
                }

                let (label_es, category) = coco_panoptic_label_es(rq.class_id);

                // Merge multiple "stuff" queries of the same semantic class (e.g. sky patches, trees)
                if !is_thing {
                    if let Some(existing) = instances
                        .iter_mut()
                        .find(|inst| !inst.is_thing && inst.category == category && inst.label_es == label_es)
                    {
                        for p in 0..mask_area {
                            existing.mask[p] = existing.mask[p].max(mask[p]);
                        }
                        existing.confidence = existing.confidence.max(rq.prob);
                        existing.bbox[0] = existing.bbox[0].min(rq.bbox[0]);
                        existing.bbox[1] = existing.bbox[1].min(rq.bbox[1]);
                        existing.bbox[2] = existing.bbox[2].max(rq.bbox[2]);
                        existing.bbox[3] = existing.bbox[3].max(rq.bbox[3]);
                        continue;
                    }
                }

                instances.push(DetrInstance {
                    class_id: rq.class_id,
                    label_es: label_es.to_string(),
                    category: category.to_string(),
                    confidence: rq.prob,
                    bbox: rq.bbox,
                    mask_w: mw,
                    mask_h: mh,
                    mask,
                    is_thing,
                });
            }

            // Sort by priority (person first, then things, then sky, then other stuff by confidence)
            instances.sort_by(|a, b| {
                let pa = if a.class_id == 1 {
                    0
                } else if a.is_thing {
                    1
                } else if a.category == "sky" {
                    2
                } else {
                    3
                };
                let pb = if b.class_id == 1 {
                    0
                } else if b.is_thing {
                    1
                } else if b.category == "sky" {
                    2
                } else {
                    3
                };
                pa.cmp(&pb).then_with(|| {
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            });

            *self.detr_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(CachedDetrResult {
                photo_key: photo_key.to_string(),
                instances: instances.clone(),
                max_person_conf,
            });
            Ok((instances, max_person_conf))
        }

        /// Runs MODNet Portrait Hair Matting (cached per photo_key!) producing crisp [0..1] human matte.
        fn run_modnet(&self, photo_key: &str, img: &LinearImage) -> Result<(usize, usize, Vec<f32>), String> {
            {
                let guard = self.modnet_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref c) = *guard {
                    if c.photo_key == photo_key {
                        return Ok((c.w, c.h, c.alpha.clone()));
                    }
                }
            }

            let mut sess_guard = self.modnet.lock().unwrap_or_else(|e| e.into_inner());
            if sess_guard.is_none() {
                *sess_guard = Some(self.build_session("modnet_portrait.onnx", true)?);
            }
            let session = sess_guard.as_mut().unwrap();

            // Aspect-preserving resize: shortest edge ~512, capped at 768 long edge, multiples of 32
            let (in_w, in_h) = fit_dims_divisible(img.width, img.height, 704, 32);
            let srgb = linear_to_srgb_resized(img, in_w, in_h);
            let hw = in_w * in_h;
            let mut nchw = vec![0.0_f32; 3 * hw];
            for i in 0..hw {
                nchw[i] = (srgb[i * 3] - 0.5) * 2.0;
                nchw[hw + i] = (srgb[i * 3 + 1] - 0.5) * 2.0;
                nchw[2 * hw + i] = (srgb[i * 3 + 2] - 0.5) * 2.0;
            }

            let inp = Tensor::from_array(([1usize, 3, in_h, in_w], nchw))
                .map_err(|e| format!("MODNet tensor: {}", e))?;
            let outputs = session
                .run(ort::inputs!["input" => inp])
                .map_err(|e| format!("MODNet inference: {}", e))?;
            let (out_shape, out_data) = outputs["output"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("MODNet output extract: {}", e))?;
            let oh = out_shape[2] as usize;
            let ow = out_shape[3] as usize;
            let alpha: Vec<f32> = out_data.iter().map(|&v| v.clamp(0.0, 1.0)).collect();

            *self.modnet_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(CachedModnetResult {
                photo_key: photo_key.to_string(),
                w: ow,
                h: oh,
                alpha: alpha.clone(),
            });
            Ok((ow, oh, alpha))
        }

        /// Runs MobileSAM TinyViT Encoder ONCE per photo and caches `[1, 256, 64, 64]` embeddings!
        fn ensure_sam_embedding(
            &self,
            photo_key: &str,
            img: &LinearImage,
        ) -> Result<CachedSamEmbedding, String> {
            {
                let guard = self.sam_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref c) = *guard {
                    if c.photo_key == photo_key {
                        return Ok(c.clone());
                    }
                }
            }

            let mut sess_guard = self.sam_enc.lock().unwrap_or_else(|e| e.into_inner());
            if sess_guard.is_none() {
                *sess_guard = Some(self.build_session("mobilesam_encoder.onnx", true)?);
            }
            let session = sess_guard.as_mut().unwrap();

            // Scale long side to <= 1024 for exact MobileSAM encoder fidelity
            let (ew, eh) = fit_dims_max(img.width, img.height, 1024);
            let srgb01 = linear_to_srgb_resized(img, ew, eh);
            // Acly/MobileSAM encoder expects HWC [eh, ew, 3] in [0..255]
            let hwc255: Vec<f32> = srgb01.par_iter().map(|&v| (v * 255.0).clamp(0.0, 255.0)).collect();

            let inp = Tensor::from_array(([eh, ew, 3usize], hwc255))
                .map_err(|e| format!("SAM encoder input: {}", e))?;
            let outputs = session
                .run(ort::inputs!["input_image" => inp])
                .map_err(|e| format!("SAM encoder inference: {}", e))?;
            let (_, emb_slice) = outputs["image_embeddings"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("SAM embeddings extract: {}", e))?;

            let cached = CachedSamEmbedding {
                photo_key: photo_key.to_string(),
                enc_w: ew as u32,
                enc_h: eh as u32,
                embedding: emb_slice.to_vec(),
            };
            *self.sam_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(cached.clone());
            Ok(cached)
        }

        /// Runs MobileSAM Multi-Mask Decoder (~15-35 ms!) on cached embeddings for points and/or box!
        fn decode_sam_prompt(
            &self,
            emb: &CachedSamEmbedding,
            bbox_norm: Option<[f32; 4]>,
            points: &[SamPointPrompt],
            out_w: usize,
            out_h: usize,
        ) -> Result<(Vec<f32>, f32), String> {
            let mut sess_guard = self.sam_dec.lock().unwrap_or_else(|e| e.into_inner());
            if sess_guard.is_none() {
                // Decoder is tiny (~15 ms on CPU, avoids dynamic shape realloc on DirectML!)
                *sess_guard = Some(self.build_session("mobilesam_decoder.onnx", false)?);
            }
            let session = sess_guard.as_mut().unwrap();

            let ew = emb.enc_w as f32;
            let eh = emb.enc_h as f32;
            let sam_scale = 1024.0 / ew.max(eh).max(1.0);

            let mut coords: Vec<f32> = Vec::new();
            let mut labels: Vec<f32> = Vec::new();

            if let Some([x0, y0, x1, y1]) = bbox_norm {
                coords.push((x0.clamp(0.0, 1.0) * ew) * sam_scale);
                coords.push((y0.clamp(0.0, 1.0) * eh) * sam_scale);
                labels.push(2.0); // Top-left box corner

                coords.push((x1.clamp(0.0, 1.0) * ew) * sam_scale);
                coords.push((y1.clamp(0.0, 1.0) * eh) * sam_scale);
                labels.push(3.0); // Bottom-right box corner
            }

            for pt in points {
                coords.push((pt.x.clamp(0.0, 1.0) * ew) * sam_scale);
                coords.push((pt.y.clamp(0.0, 1.0) * eh) * sam_scale);
                labels.push(if pt.positive { 1.0 } else { 0.0 });
            }

            // Standard SAM convention: when no box prompt is given, append padding point (-1)
            if bbox_norm.is_none() {
                coords.push(0.0);
                coords.push(0.0);
                labels.push(-1.0);
            }

            let num_pts = labels.len();
            let t_emb = Tensor::from_array(([1usize, 256, 64, 64], emb.embedding.clone()))
                .map_err(|e| format!("SAM dec emb: {}", e))?;
            let t_coords = Tensor::from_array(([1usize, num_pts, 2], coords))
                .map_err(|e| format!("SAM dec coords: {}", e))?;
            let t_labels = Tensor::from_array(([1usize, num_pts], labels))
                .map_err(|e| format!("SAM dec labels: {}", e))?;
            let t_mask_in = Tensor::from_array(([1usize, 1, 256, 256], vec![0.0_f32; 256 * 256]))
                .map_err(|e| format!("SAM dec mask_in: {}", e))?;
            let t_has_mask = Tensor::from_array(([1usize], vec![0.0_f32]))
                .map_err(|e| format!("SAM dec has_mask: {}", e))?;
            let t_orig_size = Tensor::from_array(([2usize], vec![out_h as f32, out_w as f32]))
                .map_err(|e| format!("SAM dec orig_im_size: {}", e))?;

            let outputs = session
                .run(ort::inputs![
                    "image_embeddings" => t_emb,
                    "point_coords" => t_coords,
                    "point_labels" => t_labels,
                    "mask_input" => t_mask_in,
                    "has_mask_input" => t_has_mask,
                    "orig_im_size" => t_orig_size
                ])
                .map_err(|e| format!("SAM decoder inference: {}", e))?;

            let (m_shape, m_data) = outputs["masks"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("SAM masks extract: {}", e))?;
            let (_, iou_data) = outputs["iou_predictions"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("SAM iou extract: {}", e))?;

            let num_masks = m_shape[1] as usize;
            let mh = m_shape[2] as usize;
            let mw = m_shape[3] as usize;
            let plane = mh * mw;

            // Coherent multi-mask selection:
            // - For single clicks (no box), SAM outputs [0: single, 1: tiny sub-part, 2: whole object, 3: region].
            //   Weight predicted IoU by object-scale coherence so clicking a shirt/jacket selects the whole
            //   person or object instead of a 0.1% logo/button patch!
            // - For box prompts (DETR->SAM or user-drawn boxes), weight predicted IoU by bbox containment.
            let start_idx = if bbox_norm.is_none() && points.len() <= 2 && num_masks >= 4 {
                1
            } else {
                0
            };
            let mut best_m = start_idx.min(num_masks.saturating_sub(1));
            let mut best_score = f32::NEG_INFINITY;
            let mut best_iou = 0.0_f32;
            let plane_f = plane.max(1) as f32;

            for mi in start_idx..num_masks.min(iou_data.len()) {
                let iou = iou_data[mi];
                let slice = &m_data[mi * plane..(mi + 1) * plane];
                // Measure how solidly this candidate covers all positive user/DETR prompt points!
                let mut pos_hits = 0usize;
                let mut pos_total = 0usize;
                for pt in points {
                    if pt.positive {
                        pos_total += 1;
                        let px = ((pt.x.clamp(0.0, 1.0) * (mw.saturating_sub(1)) as f32).round() as usize)
                            .min(mw.saturating_sub(1));
                        let py = ((pt.y.clamp(0.0, 1.0) * (mh.saturating_sub(1)) as f32).round() as usize)
                            .min(mh.saturating_sub(1));
                        if slice[py * mw + px] > 0.35 {
                            pos_hits += 1;
                        }
                    }
                }
                let pos_hit_ratio = if pos_total > 0 {
                    pos_hits as f32 / pos_total as f32
                } else {
                    1.0
                };

                let score = if let Some([bx0, by0, bx1, by1]) = bbox_norm {
                    let ix0 = ((bx0 * mw as f32).floor() as usize).min(mw);
                    let ix1 = ((bx1 * mw as f32).ceil() as usize).min(mw);
                    let iy0 = ((by0 * mh as f32).floor() as usize).min(mh);
                    let iy1 = ((by1 * mh as f32).ceil() as usize).min(mh);
                    let mut total_fg = 0usize;
                    let mut inside_fg = 0usize;
                    for y in 0..mh {
                        let in_y = y >= iy0 && y < iy1;
                        let row = y * mw;
                        for x in 0..mw {
                            if slice[row + x] > 0.0 {
                                total_fg += 1;
                                if in_y && x >= ix0 && x < ix1 {
                                    inside_fg += 1;
                                }
                            }
                        }
                    }
                    let bbox_area = ((ix1.saturating_sub(ix0)) * (iy1.saturating_sub(iy0))).max(1) as f32;
                    let inside_ratio = inside_fg as f32 / total_fg.max(1) as f32;
                    let fill_ratio = inside_fg as f32 / bbox_area;
                    let mut s = iou * (0.55 + 0.25 * inside_ratio + 0.20 * pos_hit_ratio);
                    if inside_ratio < 0.70 {
                        s -= 0.25;
                    }
                    if fill_ratio < 0.12 {
                        s -= 0.35; // Reject partial helmet/logo masks inside a full-person bbox
                    }
                    if pos_hit_ratio < 0.5 {
                        s -= 0.35;
                    }
                    s
                } else {
                    let fg_cnt = slice.iter().filter(|&&v| v > 0.0).count();
                    let cov = fg_cnt as f32 / plane_f;
                    let mut s = iou;
                    if pos_hit_ratio < 0.5 {
                        s -= 0.65; // Never pick a mask that excludes the pixel the user clicked on!
                    }
                    if cov < 0.005 {
                        s -= 0.34; // Reject microscopic 0.1% logo/button sub-patches
                    } else if cov < 0.015 {
                        s -= 0.12;
                    } else if cov > 0.88 {
                        s -= 0.25; // Reject full-frame background spill
                    } else if (0.02..=0.72).contains(&cov) {
                        s += 0.05; // Prefer coherent object scale
                    }
                    s
                };
                if score > best_score {
                    best_score = score;
                    best_m = mi;
                    best_iou = iou;
                }
            }

            let logits_plane = &m_data[best_m * plane..(best_m + 1) * plane];
            let prob_plane: Vec<f32> = logits_plane
                .par_iter()
                .map(|&v| 1.0 / (1.0 + (-v * 1.15).exp()))
                .collect();

            if mw == out_w && mh == out_h {
                Ok((prob_plane, best_iou.clamp(0.0, 1.0)))
            } else {
                Ok((resize_alpha_bilinear(&prob_plane, mw, mh, out_w, out_h), best_iou.clamp(0.0, 1.0)))
            }
        }

        /// Refines a single DETR instance using Grounded-SAM (exact DETR bbox -> MobileSAM)
        /// + (for Person) MODNet hair matting + Luminance-Guided Filter!
        /// Uses pure box prompting for MobileSAM so quantized INT8 `pred_masks` artifacts can NEVER
        /// corrupt a person, animal, vehicle, or object cutout!
        fn refine_instance_with_sam_and_modnet(
            &self,
            inst: &DetrInstance,
            sam_emb: Option<&CachedSamEmbedding>,
            modnet: Option<&(usize, usize, Vec<f32>)>,
            guide_srgb: &[f32],
            out_w: usize,
            out_h: usize,
            feather: f32,
        ) -> Vec<f32> {
            let detr_up = resize_alpha_bilinear(&inst.mask, inst.mask_w, inst.mask_h, out_w, out_h);

            // Step 1: Grounded-SAM — prompt MobileSAM with DETR's high-accuracy bounding box!
            // Pure box prompts (`labels=[2, 3]`) are SAM's highest-mIoU mode and are 100% immune
            // to INT8 quantization noise in DETR's low-res mask head.
            let mut refined = if inst.is_thing {
                if let Some(emb) = sam_emb {
                    let pad = 0.008;
                    let padded_box = [
                        (inst.bbox[0] - pad).clamp(0.0, 1.0),
                        (inst.bbox[1] - pad).clamp(0.0, 1.0),
                        (inst.bbox[2] + pad).clamp(0.0, 1.0),
                        (inst.bbox[3] + pad).clamp(0.0, 1.0),
                    ];
                    if let Ok((sam_mask, iou)) =
                        self.decode_sam_prompt(emb, Some(padded_box), &[], out_w, out_h)
                    {
                        if iou > 0.45 {
                            sam_mask
                        } else {
                            detr_up
                        }
                    } else {
                        detr_up
                    }
                } else {
                    detr_up
                }
            } else {
                detr_up
            };

            // Step 2: For PERSON layers, fuse MODNet fine hair/shoulder alpha matte inside the person's
            // dilated envelope ONLY when MODNet clearly detects this person (guards distant tiny hikers!).
            if inst.class_id == 1 {
                if let Some((mw, mh, ref m_alpha)) = modnet {
                    let mod_up = resize_alpha_bilinear(m_alpha, *mw, *mh, out_w, out_h);
                    let mut ref_sum = 0.0_f32;
                    let mut mod_in_ref = 0.0_f32;
                    for i in 0..(out_w * out_h) {
                        if refined[i] > 0.5 {
                            ref_sum += 1.0;
                            mod_in_ref += mod_up[i];
                        }
                    }
                    let modnet_agreement = mod_in_ref / ref_sum.max(1.0);
                    if modnet_agreement >= 0.35 {
                        let dilated = dilate_alpha(&refined, out_w, out_h, (out_w.max(out_h) / 36).max(6));
                        for i in 0..(out_w * out_h) {
                            let base = refined[i];
                            let halo = dilated[i];
                            if halo > 0.05 {
                                let hm = mod_up[i];
                                if base > 0.85 && hm > 0.65 {
                                    refined[i] = base.max(hm);
                                } else {
                                    refined[i] = ((base * 0.45 + hm * 0.55) * halo + base * (1.0 - halo))
                                        .clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                }
            }

            // Step 3: High-resolution Color-Guided Filter matting on the real photo RGB!
            let gf_r = ((feather / 100.0) * 10.0 + 3.0).round() as usize;
            let eps = if inst.class_id == 1 { 0.0025 } else { 0.004 };
            guided_filter_refine(guide_srgb, &refined, out_w, out_h, gf_r.clamp(2, 14), eps)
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

            let (instances, max_person_conf) = self.run_detr(photo_key, img)?;
            let has_person = instances.iter().any(|i| i.class_id == 1);
            let has_things = instances.iter().any(|i| i.is_thing);

            let sam_emb = if has_things {
                self.ensure_sam_embedding(photo_key, img).ok()
            } else {
                None
            };
            let modnet = if has_person || max_person_conf >= 0.14 || instances.is_empty() {
                self.run_modnet(photo_key, img).ok()
            } else {
                None
            };

            let mut layers: Vec<DetectedLayer> = Vec::new();
            let mut person_count = 0usize;
            let mut label_counts: std::collections::HashMap<String, usize> =
                std::collections::HashMap::new();
            let mut all_people_union = vec![0.0_f32; out_w * out_h];
            let mut foreground_union = vec![0.0_f32; out_w * out_h];

            for inst in &instances {
                let refined = self.refine_instance_with_sam_and_modnet(
                    inst,
                    sam_emb.as_ref(),
                    modnet.as_ref(),
                    &guide_srgb,
                    out_w,
                    out_h,
                    feather,
                );
                let cov_px = refined.iter().filter(|&&v| v > 0.45).count();
                let cov_pct = (cov_px as f32 / (out_w * out_h).max(1) as f32) * 100.0;
                if cov_pct < 0.35 {
                    continue;
                }

                if inst.class_id == 1 {
                    person_count += 1;
                    for i in 0..refined.len() {
                        all_people_union[i] = all_people_union[i].max(refined[i]);
                    }
                }
                if inst.is_thing {
                    for i in 0..refined.len() {
                        foreground_union[i] = foreground_union[i].max(refined[i]);
                    }
                }

                let cnt = label_counts.entry(inst.label_es.clone()).or_insert(0);
                *cnt += 1;
                let display_label = if inst.is_thing && (*cnt > 1 || inst.class_id == 1) {
                    format!("{} {}", inst.label_es, *cnt)
                } else {
                    inst.label_es.clone()
                };

                layers.push(DetectedLayer {
                    id: format!("ai_layer_{}_{}", inst.category, layers.len() + 1),
                    label: display_label,
                    category: inst.category.clone(),
                    confidence: inst.confidence,
                    coverage_pct: cov_pct,
                    width: out_w as u16,
                    height: out_h as u16,
                    alpha: alpha_f32_to_u8(&refined),
                });
            }

            // If DETR missed an extreme close-up portrait, check MODNet ONLY with human-portrait guard
            // (prevents false-positive "Persona" layers on pets or empty beaches!).
            if person_count == 0 {
                if let Some((mw, mh, ref m_alpha)) = modnet {
                    let mod_up = resize_alpha_bilinear(m_alpha, mw, mh, out_w, out_h);
                    if is_plausible_human_portrait(
                        &mod_up,
                        &guide_srgb,
                        out_w,
                        out_h,
                        &instances,
                        max_person_conf,
                    ) {
                        let fg_px = mod_up.iter().filter(|&&v| v > 0.5).count();
                        let cov_pct = (fg_px as f32 / (out_w * out_h).max(1) as f32) * 100.0;
                        let strong_mean: f32 =
                            mod_up.iter().filter(|&&v| v > 0.5).sum::<f32>() / fg_px.max(1) as f32;
                        let polished =
                            guided_filter_refine(&guide_srgb, &mod_up, out_w, out_h, 4, 0.0025);
                        for i in 0..polished.len() {
                            foreground_union[i] = foreground_union[i].max(polished[i]);
                        }
                        layers.insert(
                            0,
                            DetectedLayer {
                                id: "ai_layer_person_portrait".into(),
                                label: "Persona 1".into(),
                                category: "person".into(),
                                confidence: strong_mean.clamp(0.0, 0.99),
                                coverage_pct: cov_pct,
                                width: out_w as u16,
                                height: out_h as u16,
                                alpha: alpha_f32_to_u8(&polished),
                            },
                        );
                    }
                }
            } else if person_count >= 2 {
                // Insert combined "Todas las personas" convenience layer right at the top!
                let cov_pct = (all_people_union.iter().filter(|&&v| v > 0.45).count() as f32
                    / (out_w * out_h).max(1) as f32)
                    * 100.0;
                layers.insert(
                    0,
                    DetectedLayer {
                        id: "ai_layer_all_people".into(),
                        label: format!("Todas las personas ({})", person_count),
                        category: "person".into(),
                        confidence: 0.98,
                        coverage_pct: cov_pct,
                        width: out_w as u16,
                        height: out_h as u16,
                        alpha: alpha_f32_to_u8(&all_people_union),
                    },
                );
            }

            // Add clean Background ("Fondo") layer whenever foreground objects/people were detected!
            let fg_cov = foreground_union.iter().filter(|&&v| v > 0.45).count() as f32
                / (out_w * out_h).max(1) as f32;
            if fg_cov > 0.02 && fg_cov < 0.96 {
                let bg: Vec<f32> = foreground_union.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect();
                layers.push(DetectedLayer {
                    id: "ai_layer_background".into(),
                    label: "Fondo".into(),
                    category: "background".into(),
                    confidence: 0.95,
                    coverage_pct: (1.0 - fg_cov) * 100.0,
                    width: out_w as u16,
                    height: out_h as u16,
                    alpha: alpha_f32_to_u8(&bg),
                });
            }

            Ok(layers)
        }

        /// Dedicated high-accuracy Person Mask (DETR person detection + Multi-Point MobileSAM + MODNet hair matting!).
        pub fn detect_person(
            &self,
            photo_key: &str,
            img: &LinearImage,
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);

            let (instances, max_person_conf) = self.run_detr(photo_key, img).unwrap_or_default();
            let people: Vec<&DetrInstance> = instances.iter().filter(|i| i.class_id == 1).collect();

            let mut union = vec![0.0_f32; out_w * out_h];
            if !people.is_empty() {
                let sam_emb = self.ensure_sam_embedding(photo_key, img).ok();
                let modnet = self.run_modnet(photo_key, img).ok();
                for p in &people {
                    let m = self.refine_instance_with_sam_and_modnet(
                        p,
                        sam_emb.as_ref(),
                        modnet.as_ref(),
                        &guide_srgb,
                        out_w,
                        out_h,
                        feather,
                    );
                    for i in 0..union.len() {
                        union[i] = union[i].max(m[i]);
                    }
                }
            } else if let Ok((mw, mh, ref m_alpha)) = self.run_modnet(photo_key, img) {
                let mod_up = resize_alpha_bilinear(m_alpha, mw, mh, out_w, out_h);
                if is_plausible_human_portrait(
                    &mod_up,
                    &guide_srgb,
                    out_w,
                    out_h,
                    &instances,
                    max_person_conf,
                ) {
                    let gf_r = ((feather / 100.0) * 8.0 + 3.0).round() as usize;
                    union = guided_filter_refine(
                        &guide_srgb,
                        &mod_up,
                        out_w,
                        out_h,
                        gf_r.clamp(2, 12),
                        0.0025,
                    );
                } else {
                    // Confirmed non-human scene (e.g. pets or empty landscape) — return empty mask cleanly
                    // rather than falsely masking an animal or beach as a person!
                    return Ok(DetectedMask {
                        width: out_w as u16,
                        height: out_h as u16,
                        alpha: vec![0u8; out_w * out_h],
                    });
                }
            } else {
                return Err("No se encontraron modelos IA de persona".into());
            }

            apply_sensitivity_gamma(&mut union, sensitivity);
            Ok(DetectedMask {
                width: out_w as u16,
                height: out_h as u16,
                alpha: alpha_f32_to_u8(&union),
            })
        }

        /// High-accuracy Subject Mask (People + Prominent Foreground Objects via DETR + MobileSAM + MODNet!).
        pub fn detect_subject(
            &self,
            photo_key: &str,
            img: &LinearImage,
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);

            let (instances, _max_person_conf) = self.run_detr(photo_key, img)?;
            let things: Vec<&DetrInstance> = instances.iter().filter(|i| i.is_thing).collect();

            if !things.is_empty() {
                let sam_emb = self.ensure_sam_embedding(photo_key, img).ok();
                let has_person = things.iter().any(|i| i.class_id == 1);
                let modnet = if has_person {
                    self.run_modnet(photo_key, img).ok()
                } else {
                    None
                };

                let mut union = vec![0.0_f32; out_w * out_h];
                // Keep people if present, otherwise all prominent foreground things (animals, vehicles, objects)
                let selected: Vec<&DetrInstance> = if has_person {
                    things.iter().copied().filter(|i| i.class_id == 1 || i.confidence > 0.72).collect()
                } else {
                    things.into_iter().take(4).collect()
                };

                for inst in selected {
                    let m = self.refine_instance_with_sam_and_modnet(
                        inst,
                        sam_emb.as_ref(),
                        modnet.as_ref(),
                        &guide_srgb,
                        out_w,
                        out_h,
                        feather,
                    );
                    for i in 0..union.len() {
                        union[i] = union[i].max(m[i]);
                    }
                }
                apply_sensitivity_gamma(&mut union, sensitivity);
                return Ok(DetectedMask {
                    width: out_w as u16,
                    height: out_h as u16,
                    alpha: alpha_f32_to_u8(&union),
                });
            }

            // If DETR saw no COCO "thing" (e.g. close-up macro flower!), prompt MobileSAM on the salient center object!
            if let Ok(emb) = self.ensure_sam_embedding(photo_key, img) {
                let cv = cv_detect_subject(img, 55.0, 15.0);
                let cv_f: Vec<f32> = cv.alpha.iter().map(|&b| b as f32 / 255.0).collect();
                if let Some(bbox) = mask_bounding_box(&cv_f, cv.width as usize, cv.height as usize) {
                    let anchor = find_mask_interior_anchor(&cv_f, cv.width as usize, cv.height as usize, bbox);
                    let pts = [SamPointPrompt {
                        x: anchor.0,
                        y: anchor.1,
                        positive: true,
                    }];
                    if let Ok((mut sam_mask, iou)) =
                        self.decode_sam_prompt(&emb, Some(bbox), &pts, out_w, out_h)
                    {
                        if iou > 0.55 {
                            let gf_r = ((feather / 100.0) * 8.0 + 2.0).round() as usize;
                            sam_mask = guided_filter_refine(&guide_srgb, &sam_mask, out_w, out_h, gf_r.clamp(2, 12), 0.004);
                            apply_sensitivity_gamma(&mut sam_mask, sensitivity);
                            return Ok(DetectedMask {
                                width: out_w as u16,
                                height: out_h as u16,
                                alpha: alpha_f32_to_u8(&sam_mask),
                            });
                        }
                    }
                }
            }

            Ok(cv_detect_subject(img, sensitivity, feather))
        }

        /// High-accuracy Neural Sky Mask (DETR-Panoptic `sky` class + Guided Filter tree/hair matting!).
        pub fn detect_sky(
            &self,
            photo_key: &str,
            img: &LinearImage,
            sensitivity: f32,
            feather: f32,
        ) -> Result<DetectedMask, String> {
            let (out_w, out_h) = fit_dims_max(img.width, img.height, 512);
            let guide_srgb = linear_to_srgb_resized(img, out_w, out_h);

            let (instances, _) = self.run_detr(photo_key, img)?;
            let sky_insts: Vec<&DetrInstance> = instances
                .iter()
                .filter(|i| {
                    i.category == "sky"
                        || i.class_id == 187
                        || i.class_id == 157
                        || i.class_id == 106
                })
                .collect();

            if !sky_insts.is_empty() {
                let mut union = vec![0.0_f32; out_w * out_h];
                for sk in sky_insts {
                    let up = resize_alpha_bilinear(&sk.mask, sk.mask_w, sk.mask_h, out_w, out_h);
                    for i in 0..union.len() {
                        union[i] = union[i].max(up[i]);
                    }
                }
                let gf_r = ((feather / 100.0) * 10.0 + 4.0).round() as usize;
                let mut polished =
                    guided_filter_refine(&guide_srgb, &union, out_w, out_h, gf_r.clamp(2, 16), 0.002);
                apply_sensitivity_gamma(&mut polished, sensitivity);
                return Ok(DetectedMask {
                    width: out_w as u16,
                    height: out_h as u16,
                    alpha: alpha_f32_to_u8(&polished),
                });
            }

            Ok(cv_detect_sky(img, sensitivity, feather))
        }

        /// Real MobileSAM Interactive Object Segmentation from a click, dragged bounding box, or multi-point prompt!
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
            let emb = self.ensure_sam_embedding(photo_key, img)?;

            // Distinguish between a single click (small box <= 0.14) and a dragged bounding box!
            let is_box = box_w > 0.145 || box_h > 0.145;
            let bbox = if is_box {
                Some([
                    (seed_x - box_w * 0.5).clamp(0.0, 1.0),
                    (seed_y - box_h * 0.5).clamp(0.0, 1.0),
                    (seed_x + box_w * 0.5).clamp(0.0, 1.0),
                    (seed_y + box_h * 0.5).clamp(0.0, 1.0),
                ])
            } else {
                None
            };

            let mut pts = Vec::new();
            if extra_points.is_empty() {
                pts.push(SamPointPrompt {
                    x: seed_x,
                    y: seed_y,
                    positive: true,
                });
            } else {
                pts.extend_from_slice(extra_points);
            }

            let (mut mask, _iou) = self.decode_sam_prompt(&emb, bbox, &pts, out_w, out_h)?;
            let gf_r = ((feather / 100.0) * 8.0 + 2.0).round() as usize;
            mask = guided_filter_refine(&guide_srgb, &mask, out_w, out_h, gf_r.clamp(2, 12), 0.003);
            apply_sensitivity_gamma(&mut mask, sensitivity);

            Ok(DetectedMask {
                width: out_w as u16,
                height: out_h as u16,
                alpha: alpha_f32_to_u8(&mask),
            })
        }

        /// Verifies whether a MODNet-only foreground matte (when DETR found 0 people) is plausibly
        /// an actual human portrait rather than a pet (cat/dog) or an empty beach/landscape.
        fn is_plausible_human_portrait_inner(
            mod_alpha: &[f32],
            guide_srgb: &[f32],
            w: usize,
            h: usize,
            detr_instances: &[DetrInstance],
            max_person_conf: f32,
        ) -> bool {
            let n = w * h;
            if n == 0 || mod_alpha.len() < n || guide_srgb.len() < n * 3 {
                return false;
            }
            let fg_px = mod_alpha.iter().filter(|&&v| v > 0.5).count();
            let cov_pct = (fg_px as f32 / n as f32) * 100.0;
            if !(6.0..=92.0).contains(&cov_pct) {
                return false;
            }
            let strong_mean =
                mod_alpha.iter().filter(|&&v| v > 0.5).sum::<f32>() / fg_px.max(1) as f32;
            if strong_mean < 0.76 {
                return false;
            }

            // 1. If DETR detected an animal or vehicle that overlaps >35% of MODNet's foreground, reject!
            for inst in detr_instances {
                if matches!(inst.category.as_str(), "animal" | "vehicle") {
                    let up = resize_alpha_bilinear(&inst.mask, inst.mask_w, inst.mask_h, w, h);
                    let mut inter = 0usize;
                    for i in 0..n {
                        if mod_alpha[i] > 0.5 && up[i] > 0.4 {
                            inter += 1;
                        }
                    }
                    if (inter as f32 / fg_px.max(1) as f32) > 0.35 {
                        return false;
                    }
                }
            }

            // 2. If DETR had a non-trivial weak person signal (e.g. extreme close-up portrait face)
            if max_person_conf >= 0.14 && strong_mean >= 0.78 {
                return true;
            }

            // 3. If DETR ALREADY confidently classified non-human objects/scene and gave near-zero
            //    person probability (< 0.14) across all 100 transformer queries, trust DETR —
            //    prevents MODNet from mistaking beige sand/blankets or pets for human portraits!
            if !detr_instances.is_empty() {
                return false;
            }

            // 4. Only when DETR detected NOTHING at all (e.g. macro studio portrait), verify strong
            //    portrait matte + upper-body skin evidence!
            let Some([_bx0, by0, _bx1, by1]) = mask_bounding_box(mod_alpha, w, h) else {
                return false;
            };
            let upper_y_limit = ((by0 + (by1 - by0) * 0.65) * h as f32).ceil() as usize;
            let mut upper_fg = 0usize;
            let mut skin_fg = 0usize;
            for y in 0..upper_y_limit.min(h) {
                for x in 0..w {
                    let idx = y * w + x;
                    if mod_alpha[idx] > 0.65 {
                        upper_fg += 1;
                        let r = guide_srgb[idx * 3] * 255.0;
                        let g = guide_srgb[idx * 3 + 1] * 255.0;
                        let b = guide_srgb[idx * 3 + 2] * 255.0;
                        let y_lum = 0.299 * r + 0.587 * g + 0.114 * b;
                        let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
                        let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
                        if y_lum > 38.0
                            && (74.0..=130.0).contains(&cb)
                            && (133.0..=178.0).contains(&cr)
                            && r > g * 0.96
                            && r > b
                        {
                            skin_fg += 1;
                        }
                    }
                }
            }
            let skin_ratio = skin_fg as f32 / upper_fg.max(1) as f32;
            strong_mean >= 0.86 && skin_ratio >= 0.08
        }
    }

    fn is_plausible_human_portrait(
        mod_alpha: &[f32],
        guide_srgb: &[f32],
        w: usize,
        h: usize,
        detr_instances: &[DetrInstance],
        max_person_conf: f32,
    ) -> bool {
        OnnxRuntimePool::is_plausible_human_portrait_inner(
            mod_alpha,
            guide_srgb,
            w,
            h,
            detr_instances,
            max_person_conf,
        )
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
                has_detr: false,
                has_modnet: false,
                has_sam: false,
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
        if c.join("detr_panoptic.onnx").is_file() || c.join("mobilesam_encoder.onnx").is_file() {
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

/// Resizes linear RGB image to `(dw, dh)` and encodes to perceptual sRGB [0..1] (needed by ONNX CNNs/ViTs!).
fn linear_to_srgb_resized(img: &LinearImage, dw: usize, dh: usize) -> Vec<f32> {
    let sw = img.width as usize;
    let sh = img.height as usize;
    let mut out = vec![0.0_f32; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;

    out.par_chunks_mut(dw * 3).enumerate().for_each(|(y, row)| {
        let sy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;

            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let lr = img.rgb[i00] * w00 + img.rgb[i10] * w10 + img.rgb[i01] * w01 + img.rgb[i11] * w11;
            let lg = img.rgb[i00 + 1] * w00
                + img.rgb[i10 + 1] * w10
                + img.rgb[i01 + 1] * w01
                + img.rgb[i11 + 1] * w11;
            let lb = img.rgb[i00 + 2] * w00
                + img.rgb[i10 + 2] * w10
                + img.rgb[i01 + 2] * w01
                + img.rgb[i11 + 2] * w11;

            row[x * 3] = linear_to_srgb_clamped(lr);
            row[x * 3 + 1] = linear_to_srgb_clamped(lg);
            row[x * 3 + 2] = linear_to_srgb_clamped(lb);
        }
    });
    out
}

fn resize_alpha_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0.0_f32; dw * dh];
    let sx_scale = (sw.saturating_sub(1)) as f32 / (dw.saturating_sub(1).max(1)) as f32;
    let sy_scale = (sh.saturating_sub(1)) as f32 / (dh.saturating_sub(1).max(1)) as f32;
    out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        let sy = (y as f32 * sy_scale).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = (x as f32 * sx_scale).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let v = src[y0 * sw + x0] * (1.0 - fx) * (1.0 - fy)
                + src[y0 * sw + x1] * fx * (1.0 - fy)
                + src[y1 * sw + x0] * (1.0 - fx) * fy
                + src[y1 * sw + x1] * fx * fy;
            row[x] = v.clamp(0.0, 1.0);
        }
    });
    out
}

/// Finds a reliable interior point inside a mask (distance-weighted peak) to anchor MobileSAM!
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

/// Complete official COCO-Panoptic (1..=200) class ID -> localized Spanish label & semantic category.
/// Verified directly against `cocodataset/panopticapi/panoptic_coco_categories.json`.
fn coco_panoptic_label_es(class_id: usize) -> (&'static str, &'static str) {
    match class_id {
        // ---- Things (1..=90) ----
        1 => ("Persona", "person"),
        2 => ("Bicicleta", "vehicle"),
        3 => ("Auto", "vehicle"),
        4 => ("Motocicleta", "vehicle"),
        5 => ("Avión", "vehicle"),
        6 => ("Autobús", "vehicle"),
        7 => ("Tren", "vehicle"),
        8 => ("Camión", "vehicle"),
        9 => ("Barco", "vehicle"),
        10 => ("Semáforo", "object"),
        11 => ("Hidrante", "object"),
        13 => ("Señal de alto", "object"),
        14 => ("Parquímetro", "object"),
        15 => ("Banca", "object"),
        16 => ("Ave", "animal"),
        17 => ("Gato", "animal"),
        18 => ("Perro", "animal"),
        19 => ("Caballo", "animal"),
        20 => ("Oveja", "animal"),
        21 => ("Vaca", "animal"),
        22 => ("Elefante", "animal"),
        23 => ("Oso", "animal"),
        24 => ("Cebra", "animal"),
        25 => ("Jirafa", "animal"),
        27 => ("Mochila", "object"),
        28 => ("Paraguas", "object"),
        31 => ("Bolso", "object"),
        32 => ("Corbata", "object"),
        33 => ("Maleta", "object"),
        34 => ("Frisbee", "object"),
        35 => ("Esquís", "object"),
        36 => ("Snowboard", "object"),
        37 => ("Pelota", "object"),
        38 => ("Cometa", "object"),
        39 => ("Bate", "object"),
        40 => ("Guante", "object"),
        41 => ("Patineta", "object"),
        42 => ("Tabla de surf", "object"),
        43 => ("Raqueta", "object"),
        44 => ("Botella", "object"),
        46 => ("Copa", "object"),
        47 => ("Taza", "object"),
        48 => ("Tenedor", "object"),
        49 => ("Cuchillo", "object"),
        50 => ("Cuchara", "object"),
        51 => ("Tazón", "object"),
        52..=61 => ("Comida", "object"),
        62 => ("Silla", "object"),
        63 => ("Sofá", "object"),
        64 => ("Planta", "nature"),
        65 => ("Cama", "object"),
        67 => ("Mesa", "object"),
        70 => ("Inodoro", "object"),
        72 => ("Pantalla / TV", "object"),
        73 => ("Laptop", "object"),
        74 => ("Ratón", "object"),
        75 => ("Control remoto", "object"),
        76 => ("Teclado", "object"),
        77 => ("Teléfono", "object"),
        78 => ("Microondas", "object"),
        79 => ("Horno", "object"),
        80 => ("Tostador", "object"),
        81 => ("Lavabo", "object"),
        82 => ("Refrigerador", "object"),
        84 => ("Libro", "object"),
        85 => ("Reloj", "object"),
        86 => ("Florero", "object"),
        87 => ("Tijeras", "object"),
        88 => ("Peluche", "object"),
        89 => ("Secadora", "object"),
        90 => ("Cepillo", "object"),
        // ---- Official COCO-Panoptic Stuff (92..=181) ----
        92 => ("Cartel / Pancarta", "object"),
        93 => ("Manta", "object"),
        95 => ("Puente", "architecture"),
        100 => ("Cartón", "object"),
        106 | 157 => ("Cielo", "sky"), // Legacy stuff sky alias
        107 => ("Mostrador", "object"),
        109 => ("Cortina", "object"),
        112 => ("Puerta", "architecture"),
        118 => ("Piso de madera", "architecture"),
        119 => ("Flores", "nature"),
        122 => ("Fruta", "object"),
        125 => ("Grava", "nature"),
        128 => ("Casa", "architecture"),
        130 => ("Luz / Lámpara", "object"),
        133 => ("Espejo", "object"),
        138 => ("Red", "object"),
        141 => ("Almohada", "object"),
        144 => ("Plataforma", "architecture"),
        145 => ("Campo / Cancha", "nature"),
        147 => ("Vía férrea", "architecture"),
        148 => ("Río", "nature"),
        149 => ("Calle / Carretera", "architecture"),
        151 => ("Techo", "architecture"),
        154 => ("Arena", "nature"),
        155 => ("Mar / Océano", "nature"),
        156 => ("Estante", "object"),
        159 => ("Nieve", "nature"),
        161 => ("Escaleras", "architecture"),
        166 => ("Tienda de campaña", "architecture"),
        168 => ("Toalla", "object"),
        171 => ("Pared de ladrillo", "architecture"),
        175 => ("Pared de piedra", "architecture"),
        176 => ("Pared de azulejo", "architecture"),
        177 => ("Pared de madera", "architecture"),
        178 => ("Agua", "nature"),
        180 => ("Persiana / Ventana", "architecture"),
        181 => ("Ventana", "architecture"),
        // ---- Official COCO-Panoptic Merged Stuff (184..=200) ----
        184 => ("Árboles", "nature"),
        185 => ("Valla / Reja", "architecture"),
        186 => ("Techo interior", "architecture"),
        187 => ("Cielo", "sky"),
        188 => ("Gabinete / Mueble", "object"),
        189 => ("Mesa", "object"),
        190 => ("Piso", "architecture"),
        191 => ("Acera / Pavimento", "architecture"),
        192 => ("Montaña", "nature"),
        193 => ("Pasto / Césped", "nature"),
        194 => ("Tierra / Suelo", "nature"),
        195 => ("Papel", "object"),
        196 => ("Comida", "object"),
        197 => ("Edificio", "architecture"),
        198 => ("Roca / Piedra", "nature"),
        199 => ("Pared", "architecture"),
        200 => ("Alfombra", "object"),
        _ => {
            if class_id < 92 {
                ("Objeto", "object")
            } else {
                ("Entorno", "background")
            }
        }
    }
}
