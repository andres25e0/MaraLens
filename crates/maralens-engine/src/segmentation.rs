//! 100% local, offline automatic subject, sky, and object segmentation + Auto Tone analysis.
//! Combines CIE Lab border-background contrast saliency, local sharpness/DOF focus energy,
//! spatial priors, iterative GrabCut-like color refinement, geodesic edge-aware isolation,
//! and O(N) Guided Filter edge-preserving alpha matting (He et al., 2013).

use std::collections::BinaryHeap;
use std::cmp::Ordering;

use crate::color::linear_to_srgb_clamped;
use crate::decode::LinearImage;
use crate::pipeline::downscale_linear;
use crate::recipe::LightSettings;

/// Compact alpha mask produced by automatic detection (values 0..=255).
#[derive(Debug, Clone)]
pub struct DetectedMask {
    pub width: u16,
    pub height: u16,
    pub alpha: Vec<u8>,
}

const SEG_MAX_EDGE: u32 = 224;

#[inline]
fn linear_rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let rc = r.clamp(0.0, 1.5);
    let gc = g.clamp(0.0, 1.5);
    let bc = b.clamp(0.0, 1.5);
    // Linear sRGB -> XYZ D65
    let x = (0.4124564 * rc + 0.3575761 * gc + 0.1804375 * bc) / 0.95047;
    let y = 0.2126729 * rc + 0.7151522 * gc + 0.0721750 * bc;
    let z = (0.0193339 * rc + 0.1191920 * gc + 0.9503041 * bc) / 1.08883;

    let f = |t: f32| -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
fn lab_dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

/// Prepares a fast working grid (<= 224 px long edge) in CIE Lab + sRGB luminance guide.
fn prepare_analysis_grid(source: &LinearImage) -> (usize, usize, Vec<[f32; 3]>, Vec<f32>) {
    let (w, h, rgb, _) = downscale_linear(source.width, source.height, &source.rgb, None, SEG_MAX_EDGE);
    let wu = w as usize;
    let hu = h as usize;
    let n = wu * hu;
    let mut lab = Vec::with_capacity(n);
    let mut guide = Vec::with_capacity(n);
    for i in 0..n {
        let r = rgb[i * 3];
        let g = rgb[i * 3 + 1];
        let b = rgb[i * 3 + 2];
        lab.push(linear_rgb_to_lab(r, g, b));
        let sr = linear_to_srgb_clamped(r);
        let sg = linear_to_srgb_clamped(g);
        let sb = linear_to_srgb_clamped(b);
        guide.push(0.2126 * sr + 0.7152 * sg + 0.0722 * sb);
    }
    (wu, hu, lab, guide)
}

/// Fast O(N) box filter (integral image) used for Guided Filter matting and focus map smoothing.
fn box_filter_mean(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![0.0_f32; w * h];
    let r = radius as isize;
    for y in 0..h {
        let row = y * w;
        let mut prefix = vec![0.0_f64; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + src[row + x] as f64;
        }
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = ((x as isize + r + 1).min(w as isize)) as usize;
            horiz[row + x] = ((prefix[x1] - prefix[x0]) / (x1 - x0) as f64) as f32;
        }
    }

    let mut out = vec![0.0_f32; w * h];
    for x in 0..w {
        let mut prefix = vec![0.0_f64; h + 1];
        for y in 0..h {
            prefix[y + 1] = prefix[y] + horiz[y * w + x] as f64;
        }
        for y in 0..h {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = ((y as isize + r + 1).min(h as isize)) as usize;
            out[y * w + x] = ((prefix[y1] - prefix[y0]) / (y1 - y0) as f64) as f32;
        }
    }
    out
}

/// Edge-preserving Guided Image Filter (He et al. 2013): snaps soft mask boundaries cleanly to image edges!
fn guided_filter(guide: &[f32], mask: &[f32], w: usize, h: usize, radius: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    let mean_i = box_filter_mean(guide, w, h, radius);
    let mean_p = box_filter_mean(mask, w, h, radius);

    let mut ip = vec![0.0_f32; n];
    let mut ii = vec![0.0_f32; n];
    for k in 0..n {
        ip[k] = guide[k] * mask[k];
        ii[k] = guide[k] * guide[k];
    }
    let mean_ip = box_filter_mean(&ip, w, h, radius);
    let mean_ii = box_filter_mean(&ii, w, h, radius);

    let mut a = vec![0.0_f32; n];
    let mut b = vec![0.0_f32; n];
    for k in 0..n {
        let cov_ip = mean_ip[k] - mean_i[k] * mean_p[k];
        let var_i = (mean_ii[k] - mean_i[k] * mean_i[k]).max(0.0);
        let ak = cov_ip / (var_i + eps);
        a[k] = ak;
        b[k] = mean_p[k] - ak * mean_i[k];
    }

    let mean_a = box_filter_mean(&a, w, h, radius);
    let mean_b = box_filter_mean(&b, w, h, radius);
    let mut q = vec![0.0_f32; n];
    for k in 0..n {
        q[k] = (mean_a[k] * guide[k] + mean_b[k]).clamp(0.0, 1.0);
    }
    q
}

/// Simple deterministic k-means in CIE Lab (up to K=4 clusters) for modeling background/foreground color palettes.
fn kmeans_lab(samples: &[[f32; 3]], k: usize) -> Vec<[f32; 3]> {
    if samples.is_empty() {
        return vec![[50.0, 0.0, 0.0]];
    }
    let k = k.min(samples.len()).max(1);
    let mut centers = Vec::with_capacity(k);
    let step = (samples.len() / k).max(1);
    for i in 0..k {
        centers.push(samples[(i * step).min(samples.len() - 1)]);
    }

    for _ in 0..6 {
        let mut sums = vec![[0.0_f64; 3]; k];
        let mut counts = vec![0usize; k];
        for &s in samples {
            let mut best = 0;
            let mut best_d = f32::MAX;
            for (ci, &c) in centers.iter().enumerate() {
                let d = lab_dist2(s, c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            sums[best][0] += s[0] as f64;
            sums[best][1] += s[1] as f64;
            sums[best][2] += s[2] as f64;
            counts[best] += 1;
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                let inv = 1.0 / counts[ci] as f64;
                centers[ci] = [
                    (sums[ci][0] * inv) as f32,
                    (sums[ci][1] * inv) as f32,
                    (sums[ci][2] * inv) as f32,
                ];
            }
        }
    }
    centers
}

fn normalize_map(vals: &mut [f32]) {
    let mut min_v = f32::MAX;
    let mut max_v = f32::MIN;
    for &v in vals.iter() {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let span = (max_v - min_v).max(1e-6);
    for v in vals.iter_mut() {
        *v = ((*v - min_v) / span).clamp(0.0, 1.0);
    }
}

/// Automatic Subject Detection (1-click Lightroom "Seleccionar sujeto", 100% offline!).
/// Fuses border Lab color saliency + focus/sharpness gradient cue + center prior + GrabCut-like
/// iterative foreground/background color model + Guided Filter edge-hugging alpha matte.
pub fn detect_subject(source: &LinearImage, sensitivity: f32, feather: f32) -> DetectedMask {
    let (w, h, lab, guide) = prepare_analysis_grid(source);
    let n = w * h;

    // 1. Sample outer border strip (background prior)
    let bx = (w / 12).max(2);
    let by = (h / 12).max(2);
    let mut border_samples = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if x < bx || x >= w - bx || y < by || y >= h - by {
                border_samples.push(lab[y * w + x]);
            }
        }
    }
    let bg_palette = kmeans_lab(&border_samples, 4);

    // 2. Color saliency: minimum Lab distance to border background palette
    let mut color_sal = vec![0.0_f32; n];
    for i in 0..n {
        let mut min_d = f32::MAX;
        for &c in &bg_palette {
            let d = lab_dist2(lab[i], c);
            if d < min_d {
                min_d = d;
            }
        }
        color_sal[i] = min_d.sqrt();
    }
    normalize_map(&mut color_sal);

    // 3. Focus / Sharpness cue (separates sharp in-focus subjects from bokeh backgrounds!)
    let mut sharp = vec![0.0_f32; n];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let idx = y * w + x;
            let gx = guide[idx + 1] - guide[idx - 1];
            let gy = guide[idx + w] - guide[idx - w];
            sharp[idx] = (gx * gx + gy * gy).sqrt();
        }
    }
    let mut focus_sal = box_filter_mean(&sharp, w, h, (w.min(h) / 28).max(2));
    normalize_map(&mut focus_sal);

    // 4. Gentle spatial center prior + fuse initial saliency
    let mut prob = vec![0.0_f32; n];
    for y in 0..h {
        let ny = (y as f32 / h.max(1) as f32) - 0.5;
        for x in 0..w {
            let nx = (x as f32 / w.max(1) as f32) - 0.5;
            let center = (-((nx * nx + ny * ny) / (2.0 * 0.42 * 0.42))).exp();
            let i = y * w + x;
            prob[i] = (0.58 * color_sal[i] + 0.24 * focus_sal[i] + 0.18 * center).clamp(0.0, 1.0);
        }
    }
    normalize_map(&mut prob);

    // 5. Iterative GrabCut-like foreground/background color likelihood refinement (3 passes)
    let sens_bias = (sensitivity.clamp(0.0, 100.0) - 50.0) / 100.0; // -0.5..+0.5
    let thresh_base = (0.48 - sens_bias * 0.28).clamp(0.18, 0.78);

    for _ in 0..3 {
        let mut fg_samples = Vec::new();
        let mut bg_samples = Vec::new();
        for i in 0..n {
            if prob[i] >= thresh_base + 0.08 {
                fg_samples.push(lab[i]);
            } else if prob[i] <= thresh_base - 0.08 {
                bg_samples.push(lab[i]);
            }
        }
        if fg_samples.len() < 16 || bg_samples.len() < 16 {
            break;
        }
        let fg_pal = kmeans_lab(&fg_samples, 3);
        let bg_pal = kmeans_lab(&bg_samples, 4);

        let mut next_p = vec![0.0_f32; n];
        for i in 0..n {
            let d_fg = fg_pal
                .iter()
                .map(|&c| lab_dist2(lab[i], c))
                .fold(f32::MAX, f32::min)
                .sqrt();
            let d_bg = bg_pal
                .iter()
                .map(|&c| lab_dist2(lab[i], c))
                .fold(f32::MAX, f32::min)
                .sqrt();
            // Likelihood score favoring closer palette
            let ratio = d_bg / (d_fg + d_bg + 1e-4);
            next_p[i] = (0.65 * ratio + 0.35 * prob[i]).clamp(0.0, 1.0);
        }
        prob = guided_filter(&guide, &next_p, w, h, 4, 0.004);
    }

    // 6. Soft thresholding + final Guided Filter edge-hugging matte
    let softness = 0.06 + (feather.clamp(0.0, 100.0) / 100.0) * 0.24;
    let mut soft = vec![0.0_f32; n];
    for i in 0..n {
        let t = ((prob[i] - (thresh_base - softness * 0.5)) / softness.max(0.02)).clamp(0.0, 1.0);
        soft[i] = t * t * (3.0 - 2.0 * t);
    }
    let guide_radius = 2 + ((feather.clamp(0.0, 100.0) / 100.0) * 5.0).round() as usize;
    let refined = guided_filter(&guide, &soft, w, h, guide_radius, 0.0025);

    let alpha = refined
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();

    DetectedMask {
        width: w as u16,
        height: h as u16,
        alpha,
    }
}

#[derive(Copy, Clone)]
struct HeapNode {
    cost: f32,
    idx: usize,
}
impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for HeapNode {}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        other.cost.partial_cmp(&self.cost)
    }
}
impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

/// Automatic Sky Detection (1-click Lightroom "Seleccionar cielo", 100% offline!).
/// Seeds from top border bright/low-texture sky pixels and runs edge-aware geodesic propagation
/// down to the horizon, followed by Guided Filter edge matting.
pub fn detect_sky(source: &LinearImage, sensitivity: f32, feather: f32) -> DetectedMask {
    let (w, h, lab, guide) = prepare_analysis_grid(source);
    let n = w * h;

    // Sample top 8% strip for sky color seeds
    let top_rows = (h / 12).max(2);
    let mut top_samples = Vec::new();
    for y in 0..top_rows {
        for x in 0..w {
            top_samples.push(lab[y * w + x]);
        }
    }
    let sky_pal = kmeans_lab(&top_samples, 3);

    // Geodesic Dijkstra from top row with Lab edge barrier
    let mut dist = vec![f32::MAX; n];
    let mut heap = BinaryHeap::new();
    for x in 0..w {
        dist[x] = 0.0;
        heap.push(HeapNode { cost: 0.0, idx: x });
    }

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(HeapNode { cost, idx }) = heap.pop() {
        if cost > dist[idx] {
            continue;
        }
        let x = (idx % w) as isize;
        let y = (idx / w) as isize;
        for (dx, dy) in dirs {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let nidx = (ny as usize) * w + (nx as usize);
            let edge_d = lab_dist2(lab[idx], lab[nidx]).sqrt();
            let pal_d = sky_pal
                .iter()
                .map(|&c| lab_dist2(lab[nidx], c))
                .fold(f32::MAX, f32::min)
                .sqrt();
            // Slight downward penalty so sky doesn't leak into bright ground objects
            let y_pen = if dy > 0 { 0.45 } else { 0.2 };
            let step_cost = y_pen + edge_d * 0.9 + pal_d * 0.25;
            let cand = cost + step_cost;
            if cand < dist[nidx] {
                dist[nidx] = cand;
                heap.push(HeapNode { cost: cand, idx: nidx });
            }
        }
    }

    let max_reach = 22.0 + (sensitivity.clamp(0.0, 100.0) / 100.0) * 55.0;
    let trans = 6.0 + (feather.clamp(0.0, 100.0) / 100.0) * 20.0;
    let mut raw_mask = vec![0.0_f32; n];
    for y in 0..h {
        let y_fade = 1.0 - smoothstep_f32(0.72, 0.95, y as f32 / h.max(1) as f32);
        for x in 0..w {
            let i = y * w + x;
            let m = 1.0 - smoothstep_f32(max_reach - trans * 0.5, max_reach + trans * 0.5, dist[i]);
            raw_mask[i] = (m * y_fade).clamp(0.0, 1.0);
        }
    }

    let guide_radius = 2 + ((feather.clamp(0.0, 100.0) / 100.0) * 5.0).round() as usize;
    let refined = guided_filter(&guide, &raw_mask, w, h, guide_radius, 0.002);
    let alpha = refined
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();

    DetectedMask {
        width: w as u16,
        height: h as u16,
        alpha,
    }
}

/// Automatic Object Detection around a user click or dragged box (Lightroom "Seleccionar objeto").
/// Combines foreground color sampling inside the seed box, local ring background sampling,
/// geodesic edge-aware propagation from the seed so ONLY the target object is isolated, and Guided Filter matting.
pub fn detect_object_at(
    source: &LinearImage,
    seed_x: f32,
    seed_y: f32,
    box_w: f32,
    box_h: f32,
    sensitivity: f32,
    feather: f32,
) -> DetectedMask {
    let (w, h, lab, guide) = prepare_analysis_grid(source);
    let n = w * h;

    let sx = (seed_x.clamp(0.0, 1.0) * (w - 1) as f32).round() as isize;
    let sy = (seed_y.clamp(0.0, 1.0) * (h - 1) as f32).round() as isize;
    let half_bw = ((box_w.clamp(0.03, 0.9) * w as f32) * 0.5).max(3.0) as isize;
    let half_bh = ((box_h.clamp(0.03, 0.9) * h as f32) * 0.5).max(3.0) as isize;

    let mut fg_samples = Vec::new();
    let mut bg_samples = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let dx = (x as isize - sx).abs();
            let dy = (y as isize - sy).abs();
            if dx <= half_bw / 2 && dy <= half_bh / 2 {
                fg_samples.push(lab[y * w + x]);
            } else if (dx > half_bw && dx <= half_bw * 2 + 6)
                || (dy > half_bh && dy <= half_bh * 2 + 6)
            {
                bg_samples.push(lab[y * w + x]);
            }
        }
    }
    if fg_samples.is_empty() {
        fg_samples.push(lab[(sy.clamp(0, h as isize - 1) as usize) * w + sx.clamp(0, w as isize - 1) as usize]);
    }
    if bg_samples.is_empty() {
        bg_samples.push(lab[0]);
    }

    let fg_pal = kmeans_lab(&fg_samples, 3);
    let bg_pal = kmeans_lab(&bg_samples, 4);

    // Geodesic edge-aware flood starting from clicked/boxed object center
    let mut dist = vec![f32::MAX; n];
    let mut heap = BinaryHeap::new();
    let seed_idx = (sy.clamp(0, h as isize - 1) as usize) * w + (sx.clamp(0, w as isize - 1) as usize);
    dist[seed_idx] = 0.0;
    heap.push(HeapNode {
        cost: 0.0,
        idx: seed_idx,
    });

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(HeapNode { cost, idx }) = heap.pop() {
        if cost > dist[idx] {
            continue;
        }
        let x = (idx % w) as isize;
        let y = (idx / w) as isize;
        for (dx, dy) in dirs {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let nidx = (ny as usize) * w + (nx as usize);
            let edge_d = lab_dist2(lab[idx], lab[nidx]).sqrt();
            let d_fg = fg_pal
                .iter()
                .map(|&c| lab_dist2(lab[nidx], c))
                .fold(f32::MAX, f32::min)
                .sqrt();
            let d_bg = bg_pal
                .iter()
                .map(|&c| lab_dist2(lab[nidx], c))
                .fold(f32::MAX, f32::min)
                .sqrt();
            // High barrier whenever pixel looks more like background than foreground
            let bg_pen = (d_fg - d_bg * 0.85).max(0.0) * 1.1;
            let cand = cost + 0.35 + edge_d * 0.85 + bg_pen;
            if cand < dist[nidx] {
                dist[nidx] = cand;
                heap.push(HeapNode {
                    cost: cand,
                    idx: nidx,
                });
            }
        }
    }

    let max_reach = 26.0 + (sensitivity.clamp(0.0, 100.0) / 100.0) * 68.0;
    let trans = 6.0 + (feather.clamp(0.0, 100.0) / 100.0) * 18.0;
    let mut raw_mask = vec![0.0_f32; n];
    for i in 0..n {
        raw_mask[i] = 1.0 - smoothstep_f32(max_reach - trans * 0.5, max_reach + trans * 0.5, dist[i]);
    }

    let guide_radius = 2 + ((feather.clamp(0.0, 100.0) / 100.0) * 5.0).round() as usize;
    let refined = guided_filter(&guide, &raw_mask, w, h, guide_radius, 0.002);
    let alpha = refined
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();

    DetectedMask {
        width: w as u16,
        height: h as u16,
        alpha,
    }
}

/// Lightroom-style 1-click "Auto" tone analyzer (calculates balanced exposure, contrast, highlights,
/// shadows, whites, blacks from linear luminance percentiles).
pub fn compute_auto_tone(source: &LinearImage) -> LightSettings {
    let (_, _, rgb, _) = downscale_linear(source.width, source.height, &source.rgb, None, 256);
    let mut lumas: Vec<f32> = rgb
        .chunks_exact(3)
        .map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0))
        .collect();
    if lumas.is_empty() {
        return LightSettings::default();
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let n = lumas.len();
    let p02 = lumas[(n as f32 * 0.02) as usize];
    let p25 = lumas[(n as f32 * 0.25) as usize];
    let p50 = lumas[n / 2];
    let p98 = lumas[((n as f32 * 0.98) as usize).min(n - 1)];

    // Aim midtone median smoothly toward ~0.18 linear gray (capped to reasonable correction)
    let raw_ev = if p50 > 0.005 {
        (0.18 / p50).log2().clamp(-1.8, 1.8) * 0.65
    } else {
        0.5
    };
    let exposure = (raw_ev * 10.0).round() / 10.0;

    let eff_p98 = p98 * 2.0_f32.powf(exposure);
    let eff_p02 = p02 * 2.0_f32.powf(exposure);
    let eff_p25 = p25 * 2.0_f32.powf(exposure);

    let highlights = if eff_p98 > 0.95 {
        -(((eff_p98 - 0.95) * 80.0).clamp(5.0, 55.0)).round()
    } else {
        0.0
    };
    let shadows = if eff_p25 < 0.06 {
        (((0.06 - eff_p25) * 600.0).clamp(8.0, 45.0)).round()
    } else {
        0.0
    };
    let whites = if eff_p98 < 0.72 {
        (((0.72 - eff_p98) * 90.0).clamp(5.0, 40.0)).round()
    } else {
        0.0
    };
    let blacks = if eff_p02 > 0.012 {
        -(((eff_p02 - 0.012) * 800.0).clamp(5.0, 35.0)).round()
    } else {
        0.0
    };
    let contrast = ((eff_p98 - eff_p02) < 0.55)
        .then_some(14.0)
        .unwrap_or(6.0);

    LightSettings {
        exposure,
        contrast,
        highlights,
        shadows,
        whites,
        blacks,
    }
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
