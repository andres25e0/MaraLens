//! Non-Destructive Local Mask Alpha Evaluation, LRU Alpha Cache, Photo-Space Geometry Locking,
//! Brush Stroke Rasterizer, and Local Tonal/Color Blending (F02).

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::color::wb_multipliers;
use crate::geometry::ViewportPhotoMapper;
use crate::pipeline::{
    apply_pivot_contrast, fast_linear_to_srgb_f32, gaussian_band, linear_to_srgb_f32_lut,
    smoothstep,
};
use crate::recipe::{BrushStroke, GeometrySettings, MaskAdjustments, MaskKind, MaskLayer};

static MASK_ALPHA_CACHE: OnceLock<Mutex<VecDeque<(u64, Arc<Vec<f32>>)>>> = OnceLock::new();

fn mask_alpha_cache_key(
    layer: &MaskLayer,
    geom: &GeometrySettings,
    base_dims: Option<(u32, u32)>,
    w: usize,
    h: usize,
) -> Option<u64> {
    // LuminanceRange & ColorRange depend on processed RGB pixels, so don't cache across tonal drags
    if matches!(
        layer.kind,
        MaskKind::LuminanceRange { .. } | MaskKind::ColorRange { .. }
    ) {
        return None;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    layer.id.hash(&mut hasher);
    layer.inverted.hash(&mut hasher);
    layer.opacity.to_bits().hash(&mut hasher);
    layer.photo_space.hash(&mut hasher);
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    if layer.photo_space {
        base_dims.hash(&mut hasher);
        geom.rotate_90_steps.hash(&mut hasher);
        geom.straighten_deg.to_bits().hash(&mut hasher);
        geom.crop.x.to_bits().hash(&mut hasher);
        geom.crop.y.to_bits().hash(&mut hasher);
        geom.crop.w.to_bits().hash(&mut hasher);
        geom.crop.h.to_bits().hash(&mut hasher);
    }
    match &layer.kind {
        MaskKind::Radial {
            cx,
            cy,
            rx,
            ry,
            rotation_deg,
            feather,
        } => {
            1u8.hash(&mut hasher);
            cx.to_bits().hash(&mut hasher);
            cy.to_bits().hash(&mut hasher);
            rx.to_bits().hash(&mut hasher);
            ry.to_bits().hash(&mut hasher);
            rotation_deg.to_bits().hash(&mut hasher);
            feather.to_bits().hash(&mut hasher);
        }
        MaskKind::Linear { x0, y0, x1, y1 } => {
            2u8.hash(&mut hasher);
            x0.to_bits().hash(&mut hasher);
            y0.to_bits().hash(&mut hasher);
            x1.to_bits().hash(&mut hasher);
            y1.to_bits().hash(&mut hasher);
        }
        MaskKind::Brush { strokes } => {
            3u8.hash(&mut hasher);
            hash_strokes(strokes, &mut hasher);
        }
        MaskKind::AutoPerson {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoSubject {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoSky {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoObject {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoLayer {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        } => {
            4u8.hash(&mut hasher);
            mask_width.hash(&mut hasher);
            mask_height.hash(&mut hasher);
            // Hash every byte: sampling a few would serve a stale mask after re-detecting a similar subject.
            mask_alpha.hash(&mut hasher);
            hash_strokes(refine_strokes, &mut hasher);
        }
        MaskKind::LuminanceRange { .. } | MaskKind::ColorRange { .. } => return None,
    }
    Some(hasher.finish())
}

fn hash_strokes(strokes: &[BrushStroke], hasher: &mut std::collections::hash_map::DefaultHasher) {
    strokes.len().hash(hasher);
    for s in strokes {
        s.radius.to_bits().hash(hasher);
        s.feather.to_bits().hash(hasher);
        s.opacity.to_bits().hash(hasher);
        s.erase.hash(hasher);
        s.points.len().hash(hasher);
        for p in &s.points {
            p[0].to_bits().hash(hasher);
            p[1].to_bits().hash(hasher);
        }
    }
}

/// Evaluates the alpha field [0.0..=1.0] for a MaskLayer over a `(w × h)` image (with optional
/// photo-space geometry lock + LRU cache so dragging mask adjustment sliders is instantaneous!).
pub fn evaluate_mask_alpha_for_viewport(
    layer: &MaskLayer,
    w: usize,
    h: usize,
    rgb: &[f32],
    geom: &GeometrySettings,
    base_dims: Option<(u32, u32)>,
) -> Arc<Vec<f32>> {
    if let Some(key) = mask_alpha_cache_key(layer, geom, base_dims, w, h) {
        let cache = MASK_ALPHA_CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(12)));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            if let Some(entry) = guard.remove(pos) {
                let hit = entry.1.clone();
                guard.push_front(entry);
                return hit;
            }
        }
        drop(guard);

        let computed = Arc::new(evaluate_mask_alpha_uncached(layer, w, h, rgb, geom, base_dims));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 10 {
            guard.pop_back();
        }
        guard.push_front((key, computed.clone()));
        return computed;
    }

    Arc::new(evaluate_mask_alpha_uncached(layer, w, h, rgb, geom, base_dims))
}

/// Public convenience wrapper evaluating mask alpha without geometry transform (for direct tests).
pub fn evaluate_mask_alpha(layer: &MaskLayer, w: usize, h: usize, rgb: &[f32]) -> Vec<f32> {
    evaluate_mask_alpha_uncached(layer, w, h, rgb, &GeometrySettings::default(), None)
}

fn evaluate_mask_alpha_uncached(
    layer: &MaskLayer,
    w: usize,
    h: usize,
    rgb: &[f32],
    geom: &GeometrySettings,
    base_dims: Option<(u32, u32)>,
) -> Vec<f32> {
    let n = w * h;
    let mut alpha = vec![0.0_f32; n];
    if n == 0 {
        return alpha;
    }
    let inv_w = 1.0 / (w.saturating_sub(1).max(1) as f32);
    let inv_h = 1.0 / (h.saturating_sub(1).max(1) as f32);

    // Build photo-space mapper when layer is anchored to the base photograph!
    let (bw, bh) = base_dims.unwrap_or((w as u32, h as u32));
    let mapper = if layer.photo_space {
        ViewportPhotoMapper::new(bw, bh, geom)
    } else {
        ViewportPhotoMapper::new(w as u32, h as u32, &GeometrySettings::default())
    };
    let eval_w = if layer.photo_space { bw.max(1) as f32 } else { w as f32 };
    let eval_h = if layer.photo_space { bh.max(1) as f32 } else { h as f32 };

    match &layer.kind {
        MaskKind::Radial {
            cx,
            cy,
            rx,
            ry,
            rotation_deg,
            feather,
        } => {
            // Isotropic pixel-space rotation matching CSS `rotate(rotation_deg)` with zero shearing!
            let rad = (-rotation_deg).to_radians();
            let cos_a = rad.cos();
            let sin_a = rad.sin();
            let inv_rx_px = 1.0 / (rx * eval_w).max(1.0);
            let inv_ry_px = 1.0 / (ry * eval_h).max(1.0);
            let f_norm = (feather / 100.0).clamp(0.01, 1.0);
            let inner = (1.0 - f_norm).clamp(0.0, 0.99);

            alpha.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let v = y as f32 * inv_h;
                for x in 0..w {
                    let u = x as f32 * inv_w;
                    let (pu, pv) = mapper.viewport_to_photo(u, v);
                    let dx_px = (pu - *cx) * eval_w;
                    let dy_px = (pv - *cy) * eval_h;
                    let lx = (dx_px * cos_a - dy_px * sin_a) * inv_rx_px;
                    let ly = (dx_px * sin_a + dy_px * cos_a) * inv_ry_px;
                    let d = (lx * lx + ly * ly).sqrt();
                    row[x] = if d <= inner {
                        1.0
                    } else if d >= 1.0 {
                        0.0
                    } else {
                        1.0 - smoothstep(inner, 1.0, d)
                    };
                }
            });
        }
        MaskKind::Linear { x0, y0, x1, y1 } => {
            // Aspect-correct perpendicular linear gradient in photo pixel space
            let vx = (x1 - x0) * eval_w;
            let vy = (y1 - y0) * eval_h;
            let len2 = (vx * vx + vy * vy).max(1e-4);
            alpha.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let v = y as f32 * inv_h;
                for x in 0..w {
                    let u = x as f32 * inv_w;
                    let (pu, pv) = mapper.viewport_to_photo(u, v);
                    let dx = (pu - *x0) * eval_w;
                    let dy = (pv - *y0) * eval_h;
                    let t = (dx * vx + dy * vy) / len2;
                    row[x] = 1.0 - smoothstep(0.0, 1.0, t);
                }
            });
        }
        MaskKind::Brush { strokes } => {
            if layer.photo_space && !mapper.is_identity {
                let long = (w.max(h)).clamp(64, 1024);
                let scale = long as f32 / eval_w.max(eval_h);
                let pw = ((eval_w * scale).round() as usize).max(16);
                let ph = ((eval_h * scale).round() as usize).max(16);
                let mut photo_alpha = vec![0.0_f32; pw * ph];
                rasterize_brush_strokes(&mut photo_alpha, pw, ph, strokes);
                sample_photo_alpha_field(&mut alpha, w, h, &photo_alpha, pw, ph, &mapper);
            } else {
                rasterize_brush_strokes(&mut alpha, w, h, strokes);
            }
        }
        MaskKind::AutoPerson {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoSubject {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoSky {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoObject {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        }
        | MaskKind::AutoLayer {
            refine_strokes,
            mask_width,
            mask_height,
            mask_alpha,
            ..
        } => {
            let mw = *mask_width as usize;
            let mh = *mask_height as usize;
            if mw > 0 && mh > 0 && mask_alpha.len() == mw * mh {
                if !refine_strokes.is_empty() && layer.photo_space && !mapper.is_identity {
                    let mut combined: Vec<f32> = mask_alpha.iter().map(|&b| b as f32 / 255.0).collect();
                    rasterize_brush_strokes(&mut combined, mw, mh, refine_strokes);
                    sample_photo_alpha_field(&mut alpha, w, h, &combined, mw, mh, &mapper);
                } else {
                    alpha.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                        let v = y as f32 * inv_h;
                        for x in 0..w {
                            let u = x as f32 * inv_w;
                            let (pu, pv) = mapper.viewport_to_photo(u, v);
                            if !(0.0..=1.0).contains(&pu) || !(0.0..=1.0).contains(&pv) {
                                row[x] = 0.0;
                                continue;
                            }
                            let sx = pu * (mw.saturating_sub(1) as f32);
                            let sy = pv * (mh.saturating_sub(1) as f32);
                            let x0 = (sx.floor() as usize).min(mw - 1);
                            let y0 = (sy.floor() as usize).min(mh - 1);
                            let x1 = (x0 + 1).min(mw - 1);
                            let y1 = (y0 + 1).min(mh - 1);
                            let fx = sx - x0 as f32;
                            let fy = sy - y0 as f32;

                            let a00 = mask_alpha[y0 * mw + x0] as f32;
                            let a10 = mask_alpha[y0 * mw + x1] as f32;
                            let a01 = mask_alpha[y1 * mw + x0] as f32;
                            let a11 = mask_alpha[y1 * mw + x1] as f32;
                            let val = a00 * (1.0 - fx) * (1.0 - fy)
                                + a10 * fx * (1.0 - fy)
                                + a01 * (1.0 - fx) * fy
                                + a11 * fx * fy;
                            row[x] = (val / 255.0).clamp(0.0, 1.0);
                        }
                    });
                    if !refine_strokes.is_empty() {
                        rasterize_brush_strokes(&mut alpha, w, h, refine_strokes);
                    }
                }
            } else if !refine_strokes.is_empty() {
                rasterize_brush_strokes(&mut alpha, w, h, refine_strokes);
            }
        }
        MaskKind::LuminanceRange {
            min_luma,
            max_luma,
            feather,
        } => {
            let f = feather.max(0.01);
            let lut = linear_to_srgb_f32_lut();
            alpha.par_iter_mut().enumerate().for_each(|(i, slot)| {
                let luma = (0.2126 * rgb[i * 3] + 0.7152 * rgb[i * 3 + 1] + 0.0722 * rgb[i * 3 + 2])
                    .max(0.0);
                let s = fast_linear_to_srgb_f32(luma, lut).clamp(0.0, 1.0);
                let lo = smoothstep(*min_luma - f, *min_luma, s);
                let hi = 1.0 - smoothstep(*max_luma, *max_luma + f, s);
                *slot = (lo * hi).clamp(0.0, 1.0);
            });
        }
        MaskKind::ColorRange {
            target_r,
            target_g,
            target_b,
            tolerance,
            feather,
        } => {
            let tol = tolerance.max(0.02);
            let f = (feather * 0.4).max(0.02);
            let lut = linear_to_srgb_f32_lut();
            alpha.par_iter_mut().enumerate().for_each(|(i, slot)| {
                let sr = fast_linear_to_srgb_f32(rgb[i * 3], lut).clamp(0.0, 1.0);
                let sg = fast_linear_to_srgb_f32(rgb[i * 3 + 1], lut).clamp(0.0, 1.0);
                let sb = fast_linear_to_srgb_f32(rgb[i * 3 + 2], lut).clamp(0.0, 1.0);
                let dist = ((sr - target_r).powi(2)
                    + (sg - target_g).powi(2)
                    + (sb - target_b).powi(2))
                .sqrt();
                *slot = 1.0 - smoothstep(tol, tol + f, dist);
            });
        }
    }

    if layer.inverted {
        for v in &mut alpha {
            *v = 1.0 - *v;
        }
    }
    if (layer.opacity - 1.0).abs() > 1e-4 {
        let op = layer.opacity.clamp(0.0, 1.0);
        for v in &mut alpha {
            *v *= op;
        }
    }
    alpha
}

fn sample_photo_alpha_field(
    out: &mut [f32],
    w: usize,
    h: usize,
    src: &[f32],
    sw: usize,
    sh: usize,
    mapper: &ViewportPhotoMapper,
) {
    let inv_w = 1.0 / (w.saturating_sub(1).max(1) as f32);
    let inv_h = 1.0 / (h.saturating_sub(1).max(1) as f32);
    let max_x = (sw.saturating_sub(1)) as f32;
    let max_y = (sh.saturating_sub(1)) as f32;
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let v = y as f32 * inv_h;
        for x in 0..w {
            let u = x as f32 * inv_w;
            let (pu, pv) = mapper.viewport_to_photo(u, v);
            if !(0.0..=1.0).contains(&pu) || !(0.0..=1.0).contains(&pv) {
                row[x] = 0.0;
                continue;
            }
            let sx = pu * max_x;
            let sy = pv * max_y;
            let x0 = (sx.floor() as usize).min(sw - 1);
            let y0 = (sy.floor() as usize).min(sh - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let a00 = src[y0 * sw + x0];
            let a10 = src[y0 * sw + x1];
            let a01 = src[y1 * sw + x0];
            let a11 = src[y1 * sw + x1];
            row[x] = (a00 * (1.0 - fx) * (1.0 - fy)
                + a10 * fx * (1.0 - fy)
                + a01 * (1.0 - fx) * fy
                + a11 * fx * fy)
                .clamp(0.0, 1.0);
        }
    });
}

fn rasterize_brush_strokes(alpha: &mut [f32], w: usize, h: usize, strokes: &[BrushStroke]) {
    let long = w.max(h) as f32;
    let wf = w as f32;
    let hf = h as f32;
    for stroke in strokes {
        if stroke.points.is_empty() {
            continue;
        }
        let rad_px = (stroke.radius * long).max(2.0);
        let rad2 = rad_px * rad_px;
        let inner = (1.0 - stroke.feather.clamp(0.0, 0.99)).clamp(0.0, 0.99);
        let op = stroke.opacity.clamp(0.01, 1.0);

        let mut stamp = |cx: f32, cy: f32| {
            // Strokes can run past the photo edge; skip stamps that do not touch it at all.
            if !(cx + rad_px >= 0.0 && cy + rad_px >= 0.0 && cx - rad_px < wf && cy - rad_px < hf) {
                return;
            }
            let x0 = ((cx - rad_px).floor() as isize).max(0) as usize;
            let x1 = ((cx + rad_px).ceil() as isize).min(w as isize - 1) as usize;
            let y0 = ((cy - rad_px).floor() as isize).max(0) as usize;
            let y1 = ((cy + rad_px).ceil() as isize).min(h as isize - 1) as usize;
            for y in y0..=y1 {
                let dy = y as f32 - cy;
                let row = y * w;
                for x in x0..=x1 {
                    let dx = x as f32 - cx;
                    let d2 = dx * dx + dy * dy;
                    if d2 >= rad2 {
                        continue;
                    }
                    let d_norm = d2.sqrt() / rad_px;
                    let falloff = if d_norm <= inner {
                        1.0
                    } else {
                        1.0 - smoothstep(inner, 1.0, d_norm)
                    };
                    let val = falloff * op;
                    let slot = &mut alpha[row + x];
                    if stroke.erase {
                        *slot = (*slot * (1.0 - val)).clamp(0.0, 1.0);
                    } else {
                        *slot = slot.max(val);
                    }
                }
            }
        };

        if stroke.points.len() == 1 {
            stamp(stroke.points[0][0] * wf, stroke.points[0][1] * hf);
        } else {
            for seg in stroke.points.windows(2) {
                let ax = seg[0][0] * wf;
                let ay = seg[0][1] * hf;
                let bx = seg[1][0] * wf;
                let by = seg[1][1] * hf;
                let dist = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
                let steps = (dist / (rad_px * 0.35).max(1.0)).ceil().max(1.0) as usize;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    stamp(ax + (bx - ax) * t, ay + (by - ay) * t);
                }
            }
        }
    }
}

pub(crate) struct MaskLocalParams {
    wb_exp: [f32; 3],
    has_contrast: bool,
    contrast_gamma: f32,
    has_tones: bool,
    shadows: f32,
    highlights: f32,
    whites: f32,
    blacks: f32,
    has_sat_vib: bool,
    saturation: f32,
    vibrance: f32,
    lin2srgb: &'static [f32; 4097],
}

impl MaskLocalParams {
    pub(crate) fn new(adj: &MaskAdjustments) -> Self {
        let wb = wb_multipliers(adj.temperature, adj.tint);
        let exp = 2.0_f32.powf(adj.exposure);
        Self {
            wb_exp: [wb[0] * exp, wb[1] * exp, wb[2] * exp],
            has_contrast: adj.contrast.abs() > 1e-5,
            contrast_gamma: 2.0_f32.powf(adj.contrast / 100.0),
            has_tones: adj.shadows.abs() > 1e-5
                || adj.highlights.abs() > 1e-5
                || adj.whites.abs() > 1e-5
                || adj.blacks.abs() > 1e-5,
            shadows: adj.shadows,
            highlights: adj.highlights,
            whites: adj.whites,
            blacks: adj.blacks,
            has_sat_vib: adj.saturation.abs() > 1e-5 || adj.vibrance.abs() > 1e-5,
            saturation: adj.saturation,
            vibrance: adj.vibrance,
            lin2srgb: linear_to_srgb_f32_lut(),
        }
    }
}

#[inline(always)]
pub(crate) fn apply_mask_local_pixel(r: f32, g: f32, b: f32, p: &MaskLocalParams) -> [f32; 3] {
    let mut nr = r * p.wb_exp[0];
    let mut ng = g * p.wb_exp[1];
    let mut nb = b * p.wb_exp[2];

    if p.has_contrast {
        nr = apply_pivot_contrast(nr, 0.18, p.contrast_gamma);
        ng = apply_pivot_contrast(ng, 0.18, p.contrast_gamma);
        nb = apply_pivot_contrast(nb, 0.18, p.contrast_gamma);
    }

    if p.has_tones {
        let luma = (0.2126 * nr + 0.7152 * ng + 0.0722 * nb).max(0.0);
        let t = fast_linear_to_srgb_f32(luma, p.lin2srgb).clamp(0.0, 1.5);
        let w_sh = gaussian_band(t, 0.22, 0.20) * (1.0 - smoothstep(0.45, 0.75, t));
        let w_hi = gaussian_band(t, 0.78, 0.20) * smoothstep(0.30, 0.60, t);
        let tb = 1.0 - smoothstep(0.0, 0.22, t);
        let w_bl = tb * tb.sqrt();
        let tw = smoothstep(0.75, 1.0, t);
        let w_wh = tw * tw.sqrt();
        let ev = (p.shadows * 0.016) * w_sh
            + (p.highlights * 0.014) * w_hi
            + (p.whites * 0.011) * w_wh
            + (p.blacks * 0.012) * w_bl;
        let gain = 2.0_f32.powf(ev);
        let lift = if p.blacks.abs() > 1e-5 {
            (p.blacks * 0.00015) * w_bl
        } else {
            0.0
        };
        nr = nr * gain + lift;
        ng = ng * gain + lift;
        nb = nb * gain + lift;
    }

    if p.has_sat_vib {
        let luma = 0.2126 * nr + 0.7152 * ng + 0.0722 * nb;
        if p.vibrance.abs() > 1e-5 {
            let max_c = nr.max(ng).max(nb);
            let min_c = nr.min(ng).min(nb);
            let cs = if max_c > 1e-5 {
                ((max_c - min_c) / max_c).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let vf = if p.vibrance >= 0.0 {
                1.0 + (p.vibrance * 0.01) * (1.0 - cs).powf(1.6)
            } else {
                1.0 + (p.vibrance * 0.01) * (0.5 + 0.5 * cs)
            };
            nr = luma + (nr - luma) * vf;
            ng = luma + (ng - luma) * vf;
            nb = luma + (nb - luma) * vf;
        }
        if p.saturation.abs() > 1e-5 {
            let sf = (1.0 + p.saturation * 0.01).max(0.0);
            nr = luma + (nr - luma) * sf;
            ng = luma + (ng - luma) * sf;
            nb = luma + (nb - luma) * sf;
        }
    }

    [nr, ng, nb]
}
