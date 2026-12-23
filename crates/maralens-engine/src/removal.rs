//! Local AI object removal.
//!
//! A removal is stored in the recipe as a compact mask in photo space, so it is undoable like any
//! other edit. The pixels that replace the object are computed once per removal:
//!
//! 1. The mask is split into separate holes and a square around each one is scaled to the 512 px
//!    the network works at (small objects are therefore processed at full resolution).
//! 2. LaMa (or a smooth interpolation when the model is missing) paints what should be behind.
//! 3. For photos with more detail than those 512 px, every filled spot is matched with the most
//!    similar spot outside the hole, whose fine texture and grain are copied at native resolution.
//!
//! The resulting [`RemovalPatch`] is resolution independent: previews, thumbnails and exports all
//! apply the same patch to the base photo before any other adjustment.

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::color::{linear_to_srgb_extended, srgb_to_linear};
use crate::decode::LinearImage;
use crate::error::{EngineError, EngineResult};
use crate::recipe::RemovalLayer;

/// Side of the square the inpainting network works at.
pub const MODEL_SIDE: usize = 512;
/// Part of every cache key: bump it whenever the pixels produced for the same mask change.
pub const REMOVAL_ALGORITHM_VERSION: u32 = 1;

/// How far the network's hole extends past the mask, and the ramp that blends both, in model pixels.
const HOLE_MARGIN: usize = 4;
/// Context around the object, relative to its size.
const CONTEXT_FACTOR: f32 = 2.2;

/// Paints the hole of a 512x512 image: interleaved sRGB values in 0..=1, `hole` 1 = to be replaced.
pub trait Inpainter: Sync {
    fn inpaint(&self, rgb: &[f32], hole: &[u8]) -> Option<Vec<f32>>;
}

/// Used when the AI model is unavailable: a smooth fill that the texture step then details.
pub struct SmoothInpainter;

impl Inpainter for SmoothInpainter {
    fn inpaint(&self, rgb: &[f32], hole: &[u8]) -> Option<Vec<f32>> {
        let weights: Vec<f32> = hole.iter().map(|&h| if h == 0 { 1.0 } else { 0.0 }).collect();
        Some(diffuse(rgb, &weights, MODEL_SIDE, MODEL_SIDE))
    }
}

// ============================================================================
// MASKS
// ============================================================================

/// Binary mask in photo space (1 = remove).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryMask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl BinaryMask {
    pub fn is_empty(&self) -> bool {
        self.data.iter().all(|&v| v == 0)
    }

    pub fn coverage_pct(&self) -> f32 {
        let inside = self.data.iter().filter(|&&v| v != 0).count();
        inside as f32 * 100.0 / self.data.len().max(1) as f32
    }

    /// Alternating run lengths (first run = keep) as LEB128: a typical object takes 1-3 KB, which
    /// matters because recipes travel with every preview render and are stored once per edit.
    pub fn to_rle(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut current = 0u8;
        let mut run = 0usize;
        for &v in &self.data {
            let v = (v != 0) as u8;
            if v != current {
                push_varint(&mut out, run);
                current = v;
                run = 0;
            }
            run += 1;
        }
        push_varint(&mut out, run);
        out
    }

    pub fn from_rle(width: usize, height: usize, rle: &[u8]) -> EngineResult<Self> {
        let total = width * height;
        let mut data = vec![0u8; total];
        let mut pos = 0usize;
        for (i, run) in rle_runs(rle, total)?.into_iter().enumerate() {
            if i % 2 == 1 {
                data[pos..pos + run].fill(1);
            }
            pos += run;
        }
        Ok(Self { width, height, data })
    }

    pub fn of_layer(layer: &RemovalLayer) -> EngineResult<Self> {
        Self::from_rle(layer.mask_width as usize, layer.mask_height as usize, &layer.mask_rle)
    }

    /// Grows the mask by a round brush of `radius` pixels.
    pub fn dilate(&mut self, radius: f32) {
        if radius < 0.5 || self.is_empty() {
            return;
        }
        let limit = radius * radius;
        self.data = squared_distance(&self.data, self.width, self.height)
            .into_par_iter()
            .map(|d| (d <= limit) as u8)
            .collect();
    }

    /// Adds the parts of `other` that are missing here and are more than `2 * radius` pixels thick,
    /// which leaves out the thin bands where two outlines of the same object disagree.
    pub fn add_solid_parts(&mut self, other: &BinaryMask, radius: f32) {
        let (w, h) = (self.width, self.height);
        let missing: Vec<u8> = self.data.iter().zip(&other.data).map(|(&a, &b)| (a == 0 && b != 0) as u8).collect();
        let Some(bounds) = bounds_where(&missing, w, |&v| v != 0) else { return };
        let window = Window::around(bounds, 1, w, h);
        let missing = window.cut(&missing, w);
        let outside: Vec<u8> = missing.iter().map(|&v| 1 - v).collect();
        let mut core = BinaryMask {
            data: squared_distance(&outside, window.width(), window.height())
                .into_iter()
                .map(|d| (d > radius * radius) as u8)
                .collect(),
            width: window.width(),
            height: window.height(),
        };
        core.dilate(radius + 1.0);
        for (i, (&c, &m)) in core.data.iter().zip(&missing).enumerate() {
            self.data[(window.y0 + i / core.width) * w + window.x0 + i % core.width] |= c & m;
        }
    }

    /// x0, y0, x1, y1 (exclusive end).
    pub(crate) fn bounds(&self) -> Option<[usize; 4]> {
        bounds_where(&self.data, self.width, |&v| v != 0)
    }

    /// Fills areas completely enclosed by the mask (gaps between arms, wheels, handles...).
    fn fill_enclosed(&mut self, max_area: usize) {
        let (w, h) = (self.width, self.height);
        for region in regions(&self.data, w, h, 0) {
            let touches_edge = region
                .iter()
                .any(|&i| i % w == 0 || i % w == w - 1 || i < w || i >= w * (h - 1));
            if !touches_edge && region.len() <= max_area {
                for i in region {
                    self.data[i] = 1;
                }
            }
        }
    }
}

fn push_varint(out: &mut Vec<u8>, mut value: usize) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn rle_runs(rle: &[u8], total: usize) -> EngineResult<Vec<usize>> {
    let invalid = || EngineError::InvalidRecipe {
        detail: "Zona de eliminación de objetos dañada".into(),
    };
    let mut runs = Vec::new();
    let (mut value, mut shift, mut sum) = (0usize, 0u32, 0usize);
    for &byte in rle {
        if shift > 28 {
            return Err(invalid());
        }
        value |= ((byte & 0x7f) as usize) << shift;
        if byte & 0x80 != 0 {
            shift += 7;
            continue;
        }
        sum += value;
        if sum > total {
            return Err(invalid());
        }
        runs.push(value);
        value = 0;
        shift = 0;
    }
    if shift != 0 || sum != total {
        return Err(invalid());
    }
    Ok(runs)
}

/// Cheap consistency check used by recipe validation (it runs on every render).
pub(crate) fn validate_rle(width: u16, height: u16, rle: &[u8]) -> EngineResult<()> {
    rle_runs(rle, width as usize * height as usize).map(|_| ())
}

/// Part of an image: most objects take up a small one, and working only there saves most of the time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Window {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl Window {
    /// These bounds (x0, y0, x1, y1) and a margin, without leaving the image.
    pub fn around(bounds: [usize; 4], margin: usize, w: usize, h: usize) -> Self {
        Self {
            x0: bounds[0].saturating_sub(margin),
            y0: bounds[1].saturating_sub(margin),
            x1: (bounds[2] + margin).min(w),
            y1: (bounds[3] + margin).min(h),
        }
    }

    pub fn width(&self) -> usize {
        self.x1 - self.x0
    }

    pub fn height(&self) -> usize {
        self.y1 - self.y0
    }

    /// Copies this part of an image `w` values wide.
    pub fn cut<T: Copy>(&self, data: &[T], w: usize) -> Vec<T> {
        (self.y0..self.y1).flat_map(|y| &data[y * w + self.x0..y * w + self.x1]).copied().collect()
    }

    /// Puts a piece back in its place, in an image `w` values wide.
    pub fn paste<T: Copy>(&self, piece: &[T], data: &mut [T], w: usize) {
        for (y, row) in (self.y0..self.y1).zip(piece.chunks_exact(self.width().max(1))) {
            data[y * w + self.x0..y * w + self.x1].copy_from_slice(row);
        }
    }
}

/// x0, y0, x1, y1 (exclusive end) of the values that count.
pub(crate) fn bounds_where<T>(data: &[T], w: usize, counts: impl Fn(&T) -> bool) -> Option<[usize; 4]> {
    let mut out = [usize::MAX, usize::MAX, 0, 0];
    for (y, row) in data.chunks_exact(w.max(1)).enumerate() {
        let Some(first) = row.iter().position(&counts) else { continue };
        let last = row.iter().rposition(&counts).unwrap_or(first);
        out = [out[0].min(first), out[1].min(y), out[2].max(last + 1), y + 1];
    }
    (out[3] > 0).then_some(out)
}

/// Opacity from which a pixel belongs to the object.
const SELECTED: u8 = 110;

/// Turns the soft silhouette of a detector into the area to erase: clean, without enclosed gaps, and
/// slightly larger than the object, whose blurred outline would otherwise survive as a ghost.
/// `seed` (normalized) keeps only the piece the user pointed at plus other sizeable pieces.
pub fn selection_from_alpha(
    alpha: &[u8],
    width: usize,
    height: usize,
    seed: Option<(f32, f32)>,
) -> BinaryMask {
    match bounds_where(alpha, width, |&a| a >= SELECTED) {
        Some(bounds) => {
            let window = Window::around(bounds, selection_margin(width, height), width, height);
            selection_in_window(&window.cut(alpha, width), window, width, height, seed)
        }
        None => BinaryMask { width, height, data: vec![0; width * height] },
    }
}

/// Pixels that `selection_in_window` needs around the object.
pub(crate) fn selection_margin(width: usize, height: usize) -> usize {
    width.max(height) / 90 + 2
}

/// The same when only a part of the silhouette, with its margin, is known: the rest is empty.
pub(crate) fn selection_in_window(
    alpha: &[u8],
    window: Window,
    full_width: usize,
    full_height: usize,
    seed: Option<(f32, f32)>,
) -> BinaryMask {
    let (width, height) = (window.width(), window.height());
    let mut whole = BinaryMask { width: full_width, height: full_height, data: vec![0; full_width * full_height] };
    let mut mask = BinaryMask { width, height, data: alpha.iter().map(|&a| (a >= SELECTED) as u8).collect() };
    let pieces = regions(&mask.data, width, height, 1);
    let largest = pieces.iter().map(Vec::len).max().unwrap_or(0);
    let seed_index = seed.and_then(|(x, y)| {
        let sx = ((x * full_width as f32) as usize).min(full_width.saturating_sub(1));
        let sy = ((y * full_height as f32) as usize).min(full_height.saturating_sub(1));
        let inside = (window.x0..window.x1).contains(&sx) && (window.y0..window.y1).contains(&sy);
        inside.then(|| (sy - window.y0) * width + sx - window.x0)
    });
    for piece in &pieces {
        let has_seed = seed_index.is_some_and(|s| piece.contains(&s));
        if !has_seed && piece.len() * 12 < largest {
            for &i in piece {
                mask.data[i] = 0;
            }
        }
    }
    let area = mask.data.iter().filter(|&&v| v != 0).count();
    if area == 0 {
        return whole;
    }
    mask.fill_enclosed(area / 12);
    let long = full_width.max(full_height) as f32;
    mask.dilate(((area as f32).sqrt() * 0.022).clamp(long * 0.0035, long * 0.011));
    window.paste(&mask.data, &mut whole.data, full_width);
    whole
}

/// Shadow that an object casts on the ground, without the object itself. Left in place it gives the
/// removal away, and the network tends to continue it across the hole. `None` unless it clearly is a
/// shadow: the colour of the ground but darker, touching the lower part of the object and ending
/// nearby. `taken` are the pixels of all the objects, which can never be part of it.
pub fn cast_shadow(img: &LinearImage, object: &BinaryMask, taken: Option<&BinaryMask>) -> Option<BinaryMask> {
    const GRID: f32 = 300.0;
    let (w, h) = (object.width, object.height);
    let [ox0, oy0, ox1, oy1] = object.bounds()?.map(|v| v as f32);
    let (obj_h, size) = (oy1 - oy0, (ox1 - ox0).max(oy1 - oy0));
    let x0 = (ox0 - size * 1.2).max(0.0);
    let x1 = (ox1 + size * 1.2).min(w as f32);
    let (y0, y1) = (oy0, (oy1 + size * 0.8).min(h as f32));
    // Everything is measured on a coarse grid, which also averages out the texture of the ground.
    let step = ((x1 - x0).max(y1 - y0) / GRID).max(1.0);
    let (gw, gh) = (((x1 - x0) / step) as usize, ((y1 - y0) / step) as usize);
    if gw < 8 || gh < 8 {
        return None;
    }
    let (iw, ih) = (img.width as usize, img.height as usize);
    let colour = |gx: usize, gy: usize| {
        let mut sum = [0.0_f32; 3];
        for k in 0..9 {
            let fx = (x0 + (gx as f32 + (k % 3) as f32 / 3.0 + 0.17) * step) / w as f32;
            let fy = (y0 + (gy as f32 + (k / 3) as f32 / 3.0 + 0.17) * step) / h as f32;
            let i = ((fy * ih as f32) as usize).min(ih - 1) * iw + ((fx * iw as f32) as usize).min(iw - 1);
            for c in 0..3 {
                sum[c] += img.rgb[i * 3 + c].max(0.0) / 9.0;
            }
        }
        sum
    };
    let inside = |m: &BinaryMask, gx: usize, gy: usize| {
        let x = ((x0 + (gx as f32 + 0.5) * step) as usize).min(w - 1);
        let y = ((y0 + (gy as f32 + 0.5) * step) as usize).min(h - 1);
        m.width == w && m.height == h && m.data[y * w + x] != 0
    };
    let cells = || (0..gw * gh).map(|i| (i % gw, i / gw));
    let own: Vec<u8> = cells().map(|(x, y)| inside(object, x, y) as u8).collect();
    let ground: Vec<bool> = cells()
        .map(|(x, y)| own[y * gw + x] == 0 && !taken.is_some_and(|m| inside(m, x, y)))
        .collect();
    let colours: Vec<[f32; 3]> = cells().map(|(x, y)| colour(x, y)).collect();
    let distance = squared_distance(&own, gw, gh);
    let reach = |k: f32| (size * k / step).powi(2);
    let lower = |i: usize, k: f32| (i / gw) as f32 * step >= obj_h * k;

    let around: Vec<usize> = (0..gw * gh)
        .filter(|&i| ground[i] && lower(i, 0.5) && distance[i] > reach(0.06) && distance[i] < reach(0.7))
        .collect();
    if around.len() < 60 {
        return None;
    }
    let lit = [0, 1, 2].map(|c| {
        let mut v: Vec<f32> = around.iter().map(|&i| colours[i][c]).collect();
        let mid = v.len() / 2;
        v.select_nth_unstable_by(mid, f32::total_cmp);
        v[mid].max(1e-4)
    });
    // On ground this dark no shadow is visible, only darker things.
    if 0.21 * lit[0] + 0.72 * lit[1] + 0.07 * lit[2] < 0.045 {
        return None;
    }
    let shaded = |i: usize, limit: f32| {
        let ratios = [0, 1, 2].map(|c| colours[i][c] / lit[c]);
        let (lo, hi) = (ratios.iter().copied().fold(f32::MAX, f32::min), ratios.iter().copied().fold(0.0, f32::max));
        let light = 0.21 * ratios[0] + 0.72 * ratios[1] + 0.07 * ratios[2];
        light < limit && hi - lo < 0.3
    };

    let neighbours = |i: usize| {
        let (x, y) = ((i % gw) as isize, (i / gw) as isize);
        (-1..=1isize)
            .flat_map(move |dy| (-1..=1isize).map(move |dx| (x + dx, y + dy)))
            .filter(move |&(x, y)| x >= 0 && y >= 0 && x < gw as isize && y < gh as isize)
            .map(move |(x, y)| y as usize * gw + x as usize)
    };
    let open_edge = |i: usize| {
        let (x, y) = (i % gw, i / gw);
        (x == 0 && x0 > 0.0) || (x == gw - 1 && x1 < w as f32) || (y == gh - 1 && y1 < h as f32) || (y == 0 && y0 > 0.0)
    };
    let mut seen = vec![false; gw * gh];
    let mut shadow = vec![0u8; gw * gh];
    let mut area = 0;
    for start in 0..gw * gh {
        if seen[start] || !ground[start] || distance[start] > 9.0 || !lower(start, 0.6) || !shaded(start, 0.6) {
            continue;
        }
        seen[start] = true;
        let mut piece = vec![start];
        let mut next = 0;
        while next < piece.len() {
            for j in neighbours(piece[next]) {
                if !seen[j] && ground[j] && shaded(j, 0.6) {
                    seen[j] = true;
                    piece.push(j);
                }
            }
            next += 1;
        }
        // One that goes on out of sight belongs to a building or a tree, and one that meets the object
        // well above its base is something dark behind it.
        let contacts = || piece.iter().filter(|&&i| distance[i] <= 9.0);
        let at_base = contacts().filter(|&&i| lower(i, 0.75)).count() * 10 >= contacts().count() * 6;
        if piece.len() >= 6 && at_base && piece.iter().filter(|&&i| open_edge(i)).count() <= 3 {
            area += piece.len();
            piece.into_iter().for_each(|i| shadow[i] = 1);
        }
    }
    // Where the ground is full of other dark spots, this one is probably not a shadow either.
    let far = || around.iter().filter(|&&i| distance[i] > reach(0.25) && shadow[i] == 0);
    if far().filter(|&&i| shaded(i, 0.6)).count() * 5 > far().count() {
        return None;
    }
    if area == 0 || area as f32 > own.iter().filter(|&&v| v != 0).count() as f32 * 0.7 {
        return None;
    }
    // Its soft border, and one more cell to be safe.
    for round in 0..4 {
        let edge: Vec<usize> = (0..gw * gh)
            .filter(|&i| shadow[i] == 0 && ground[i] && (round == 3 || shaded(i, 0.88)))
            .filter(|&i| neighbours(i).any(|j| shadow[j] != 0))
            .collect();
        edge.into_iter().for_each(|i| shadow[i] = 1);
    }

    let mut out = BinaryMask { width: w, height: h, data: vec![0; w * h] };
    let cell = |x: isize, y: isize| {
        let i = y.clamp(0, gh as isize - 1) as usize * gw + x.clamp(0, gw as isize - 1) as usize;
        (shadow[i] | own[i]) as f32
    };
    for y in y0 as usize..(y1 as usize).min(h) {
        let gy = (y as f32 + 0.5 - y0) / step - 0.5;
        for x in x0 as usize..(x1 as usize).min(w) {
            if object.data[y * w + x] != 0 {
                continue;
            }
            let gx = (x as f32 + 0.5 - x0) / step - 0.5;
            let (cx, cy) = (gx.floor() as isize, gy.floor() as isize);
            let near = (gy + 0.5).max(0.0) as usize * gw + (gx + 0.5).max(0.0) as usize;
            let touches = near < shadow.len() && neighbours(near).any(|j| shadow[j] != 0);
            let (fx, fy) = (gx - cx as f32, gy - cy as f32);
            let value = (cell(cx, cy) * (1.0 - fx) + cell(cx + 1, cy) * fx) * (1.0 - fy)
                + (cell(cx, cy + 1) * (1.0 - fx) + cell(cx + 1, cy + 1) * fx) * fy;
            out.data[y * w + x] = (touches && value > 0.45) as u8;
        }
    }
    Some(out)
}

/// 4-connected regions of pixels equal to `value`.
fn regions(data: &[u8], w: usize, h: usize, value: u8) -> Vec<Vec<usize>> {
    let mut seen: Vec<bool> = data.iter().map(|&v| v != value).collect();
    let mut out = Vec::new();
    for start in 0..data.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut region = vec![start];
        let mut next = 0;
        while next < region.len() {
            let i = region[next];
            next += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if !seen[j] {
                    seen[j] = true;
                    region.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        out.push(region);
    }
    out
}

/// Exact squared distance to the nearest non-zero pixel (Felzenszwalb & Huttenlocher).
fn squared_distance(data: &[u8], w: usize, h: usize) -> Vec<f32> {
    const FAR: f32 = 1e12;
    // Columns first, stored transposed so both passes run over contiguous rows.
    let mut columns = vec![0.0_f32; w * h];
    columns.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        let mut last = FAR;
        for y in 0..h {
            last = if data[y * w + x] != 0 { 0.0 } else { last + 1.0 };
            col[y] = last;
        }
        let mut last = FAR;
        for y in (0..h).rev() {
            last = if data[y * w + x] != 0 { 0.0 } else { last + 1.0 };
            col[y] = col[y].min(last);
        }
        for v in col.iter_mut() {
            *v = if *v >= FAR { FAR } else { *v * *v };
        }
    });
    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let f: Vec<f32> = (0..w).map(|x| columns[x * h + y]).collect();
        let mut hull = vec![0usize; w];
        let mut bounds = vec![0.0_f32; w + 1];
        let mut k = 0usize;
        bounds[0] = f32::NEG_INFINITY;
        bounds[1] = f32::INFINITY;
        for q in 1..w {
            loop {
                let p = hull[k];
                let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q - p) as f32);
                if s <= bounds[k] && k > 0 {
                    k -= 1;
                    continue;
                }
                if s <= bounds[k] {
                    hull[0] = q;
                } else {
                    k += 1;
                    hull[k] = q;
                    bounds[k] = s;
                }
                bounds[k + 1] = f32::INFINITY;
                break;
            }
        }
        let mut k = 0usize;
        for (x, slot) in row.iter_mut().enumerate() {
            while bounds[k + 1] < x as f32 {
                k += 1;
            }
            let d = x as f32 - hull[k] as f32;
            *slot = d * d + f[hull[k]];
        }
    });
    out
}

// ============================================================================
// PLANNING: which squares of the photo are sent to the network
// ============================================================================

/// One hole and the square around it, in mask pixels. The square may exceed the photo, in which case
/// the outside is mirrored.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hole {
    bbox: [f32; 4],
    crop_x: f32,
    crop_y: f32,
    crop_side: f32,
}

/// Everything about a removal that depends only on its mask and the size of the photo.
#[derive(Debug, Clone)]
pub struct RemovalPlan {
    mask: BinaryMask,
    holes: Vec<Hole>,
    /// Hole each mask pixel block belongs to (`u16::MAX` = none).
    block_owner: Vec<u16>,
    blocks_w: usize,
}

const BLOCK: usize = 8;

impl RemovalPlan {
    /// `native_long_edge`: long edge of the original file, to never blur small objects needlessly.
    pub fn new(layer: &RemovalLayer, native_long_edge: u32) -> EngineResult<Self> {
        let mask = BinaryMask::of_layer(layer)?;
        let (w, h) = (mask.width, mask.height);
        let (bw, bh) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
        let mut occupied = vec![0usize; bw * bh];
        let mut bounds = vec![[usize::MAX, usize::MAX, 0usize, 0usize]; bw * bh];
        for (i, _) in mask.data.iter().enumerate().filter(|(_, &v)| v != 0) {
            let (x, y) = (i % w, i / w);
            let b = (y / BLOCK) * bw + x / BLOCK;
            occupied[b] += 1;
            let r = &mut bounds[b];
            *r = [r[0].min(x), r[1].min(y), r[2].max(x + 1), r[3].max(y + 1)];
        }

        let scale = native_long_edge.max(1) as f32 / w.max(h) as f32;
        // Scattered spots already have photo between them and need little more around.
        let context = |b: &[f32; 4], area: usize| -> f32 {
            let size = (b[2] - b[0]).max(b[3] - b[1]);
            let scattered = (area as f32) < size * size * 0.1;
            (size * if scattered { 1.3 } else { CONTEXT_FACTOR })
                .max(MODEL_SIDE as f32 / scale)
                .min(w.max(h) as f32)
                .max(size * 1.15)
        };
        let marked: Vec<u8> = occupied.iter().map(|&n| (n > 0) as u8).collect();
        let mut groups: Vec<(Vec<usize>, [f32; 4], usize)> = regions(&marked, bw, bh, 1)
            .into_iter()
            .map(|blocks| {
                let area = blocks.iter().map(|&b| occupied[b]).sum();
                let bbox = blocks.iter().fold([f32::MAX, f32::MAX, 0.0, 0.0], |a: [f32; 4], &b| {
                    let r = bounds[b];
                    [
                        a[0].min(r[0] as f32),
                        a[1].min(r[1] as f32),
                        a[2].max(r[2] as f32),
                        a[3].max(r[3] as f32),
                    ]
                });
                (blocks, bbox, area)
            })
            .collect();

        // Neighbouring holes are solved together: each would otherwise be context for the other. The
        // same goes for those that fit in a single square anyway, like a handful of dust spots.
        let mut i = 0;
        while i < groups.len() {
            let mut merged = false;
            let mut j = i + 1;
            while j < groups.len() {
                let (a, b) = (groups[i].1, groups[j].1);
                let union = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                let (area_a, area_b) = (groups[i].2, groups[j].2);
                let single = context(&a, area_a).max(context(&b, area_b));
                if near(&a, &b) || context(&union, area_a + area_b) <= single * 1.05 {
                    let (blocks, ..) = groups.swap_remove(j);
                    groups[i].0.extend(blocks);
                    groups[i].1 = union;
                    groups[i].2 = area_a + area_b;
                    merged = true;
                } else {
                    j += 1;
                }
            }
            if !merged {
                i += 1;
            }
        }

        let mut block_owner = vec![u16::MAX; bw * bh];
        let mut holes = Vec::with_capacity(groups.len());
        for (n, (blocks, bbox, area)) in groups.iter().enumerate() {
            for &b in blocks {
                block_owner[b] = n as u16;
            }
            let side = context(bbox, *area);
            let place = |lo: f32, hi: f32, len: f32| -> f32 {
                if side >= len {
                    (len - side) * 0.5
                } else {
                    ((lo + hi - side) * 0.5).clamp(0.0, len - side)
                }
            };
            holes.push(Hole {
                bbox: *bbox,
                crop_x: place(bbox[0], bbox[2], w as f32),
                crop_y: place(bbox[1], bbox[3], h as f32),
                crop_side: side,
            });
        }
        Ok(Self { mask, holes, block_owner, blocks_w: bw })
    }

    /// Whether an image with this long edge has enough pixels to feed the network.
    pub fn enough_detail(&self, image_long_edge: u32) -> bool {
        let scale = image_long_edge as f32 / self.mask.width.max(self.mask.height) as f32;
        self.holes.iter().all(|h| h.crop_side * scale >= MODEL_SIDE as f32 * 0.95)
    }

    /// Whether the pixels replaced by `other` are part of what this removal looks at.
    pub fn depends_on(&self, other: &RemovalPlan) -> bool {
        let sx = self.mask.width as f32 / other.mask.width as f32;
        let sy = self.mask.height as f32 / other.mask.height as f32;
        // The hole is slightly larger than the mask.
        let grow = |h: &Hole| h.crop_side * (HOLE_MARGIN as f32 + 1.0) / MODEL_SIDE as f32;
        self.holes.iter().any(|mine| {
            other.holes.iter().any(|h| {
                let g = grow(h);
                (h.bbox[0] - g) * sx < mine.crop_x + mine.crop_side
                    && (h.bbox[2] + g) * sx > mine.crop_x
                    && (h.bbox[1] - g) * sy < mine.crop_y + mine.crop_side
                    && (h.bbox[3] + g) * sy > mine.crop_y
            })
        })
    }

    /// Computes the replacement pixels of every hole.
    pub fn compute(&self, img: &LinearImage, inpainter: &dyn Inpainter) -> Vec<RemovalPatch> {
        (0..self.holes.len())
            .filter_map(|n| self.compute_hole(n, img, inpainter))
            .collect()
    }

    fn compute_hole(&self, n: usize, img: &LinearImage, inpainter: &dyn Inpainter) -> Option<RemovalPatch> {
        const S: usize = MODEL_SIDE;
        let hole = self.holes[n];
        let (mw, mh) = (self.mask.width as f32, self.mask.height as f32);
        let square = Square {
            x: hole.crop_x / mw,
            y: hole.crop_y / mh,
            w: hole.crop_side / mw,
            h: hole.crop_side / mh,
        };

        let (own, all) = self.holes_in_square(n, &hole);
        let distance = squared_distance(&own, S, S);
        let margin = HOLE_MARGIN as f32;
        let own_hole: Vec<u8> = distance.iter().map(|&d| (d <= margin * margin) as u8).collect();
        let other = squared_distance(&all, S, S);
        let mut any_hole: Vec<u8> = other.iter().map(|&d| (d <= margin * margin) as u8).collect();
        if any_hole.iter().all(|&v| v != 0) {
            // The whole photo is selected: keep the rim, there is nothing else to learn from.
            for y in 0..S {
                for x in 0..S {
                    if x < 8 || y < 8 || x >= S - 8 || y >= S - 8 {
                        any_hole[y * S + x] = 0;
                    }
                }
            }
        }

        let gain = exposure_gain(img, &square, &any_hole);
        let crop = square.resample(img, gain);
        let input: Vec<f32> = crop.iter().map(|v| v.clamp(0.0, 1.0)).collect();
        let mut fill = inpainter
            .inpaint(&input, &any_hole)
            .filter(|f| f.len() == S * S * 3 && f.iter().all(|v| v.is_finite()))?;
        match_surroundings(&mut fill, &input, &any_hole);

        let bounds = bounding_box(&own_hole)?;
        let native_side = square.w * img.width as f32;
        let texture = (native_side > S as f32 * 1.1)
            .then(|| match_texture(&fill, &any_hole, &own_hole, &square))
            .flatten();

        let (x0, y0, x1, y1) = bounds;
        let (w, h) = (x1 - x0, y1 - y0);
        let mut patch = RemovalPatch {
            square,
            gain,
            x: x0 as u16,
            y: y0 as u16,
            w: w as u16,
            h: h as u16,
            fill: Vec::with_capacity(w * h * 3),
            alpha: Vec::with_capacity(w * h),
            offsets: Vec::new(),
        };
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * S + x;
                patch.fill.extend((0..3).map(|c| (fill[i * 3 + c].clamp(0.0, 1.0) * 65535.0).round() as u16));
                // 1 up to one pixel past the mask, then down to 0 where the hole ends.
                let t = ((margin - distance[i].sqrt()) / (margin - 1.0)).clamp(0.0, 1.0);
                patch.alpha.push((t * t * (3.0 - 2.0 * t) * 255.0).round() as u8);
                if let Some(ref t) = texture {
                    patch.offsets.push(t[i]);
                }
            }
        }
        Some(patch)
    }

    /// Masks of this hole and of every hole, on the 512x512 grid of its square.
    fn holes_in_square(&self, n: usize, hole: &Hole) -> (Vec<u8>, Vec<u8>) {
        const S: usize = MODEL_SIDE;
        let (w, h) = (self.mask.width, self.mask.height);
        let step = hole.crop_side / S as f32;
        // Every mask pixel under a grid cell counts, so nothing the user marked is ever left out.
        let span = |origin: f32, i: usize, len: usize| -> Vec<usize> {
            let a = (origin + i as f32 * step).floor() as i64;
            let b = ((origin + (i + 1) as f32 * step).ceil() as i64).max(a + 1);
            (a..b).map(|p| mirror(p, len)).collect()
        };
        let columns: Vec<Vec<usize>> = (0..S).map(|i| span(hole.crop_x, i, w)).collect();
        let mut own = vec![0u8; S * S];
        let mut all = vec![0u8; S * S];
        own.par_chunks_mut(S).zip(all.par_chunks_mut(S)).enumerate().for_each(|(j, (own, all))| {
            for &y in &span(hole.crop_y, j, h) {
                for (i, xs) in columns.iter().enumerate() {
                    for &x in xs {
                        if self.mask.data[y * w + x] != 0 {
                            all[i] = 1;
                            if self.block_owner[(y / BLOCK) * self.blocks_w + x / BLOCK] == n as u16 {
                                own[i] = 1;
                            }
                        }
                    }
                }
            }
        });
        (own, all)
    }
}

fn near(a: &[f32; 4], b: &[f32; 4]) -> bool {
    let reach = |r: &[f32; 4]| (r[2] - r[0]).max(r[3] - r[1]) * 0.3;
    let g = reach(a).max(reach(b));
    a[0] - g < b[2] && b[0] - g < a[2] && a[1] - g < b[3] && b[1] - g < a[3]
}

fn bounding_box(mask: &[u8]) -> Option<(usize, usize, usize, usize)> {
    const S: usize = MODEL_SIDE;
    let (mut x0, mut y0, mut x1, mut y1) = (S, S, 0, 0);
    for (i, _) in mask.iter().enumerate().filter(|(_, &v)| v != 0) {
        let (x, y) = (i % S, i / S);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
    }
    (x1 > x0).then_some((x0, y0, x1, y1))
}

/// Reflects coordinates outside the photo back into it.
#[inline]
fn mirror(p: i64, len: usize) -> usize {
    let len = len as i64;
    if (0..len).contains(&p) {
        return p as usize;
    }
    let m = p.rem_euclid(len * 2);
    (if m < len { m } else { 2 * len - 1 - m }) as usize
}

// ============================================================================
// SAMPLING
// ============================================================================

/// Square sent to the network, relative to the photo size.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Square {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

/// Source pixels and weights that make up each output pixel along one axis.
fn axis_weights(origin: f32, step: f32, count: usize, len: usize) -> Vec<Vec<(usize, f32)>> {
    (0..count)
        .map(|i| {
            if step <= 1.0 {
                let c = origin + (i as f32 + 0.5) * step - 0.5;
                let f = c - c.floor();
                let p = c.floor() as i64;
                return vec![(mirror(p, len), 1.0 - f), (mirror(p + 1, len), f)];
            }
            let a = origin + i as f32 * step;
            let b = a + step;
            (a.floor() as i64..b.ceil() as i64)
                .map(|p| {
                    let cover = (b.min(p as f32 + 1.0) - a.max(p as f32)).max(0.0);
                    (mirror(p, len), cover / step)
                })
                .collect()
        })
        .collect()
}

impl Square {
    /// Top-left corner and size of a model pixel, in pixels of an image of this size.
    fn grid(&self, width: u32, height: u32) -> (f32, f32, f32, f32) {
        (
            self.x * width as f32,
            self.y * height as f32,
            self.w * width as f32 / MODEL_SIDE as f32,
            self.h * height as f32 / MODEL_SIDE as f32,
        )
    }

    /// The square at 512x512, as sRGB values (may exceed 1 in RAW highlights).
    fn resample(&self, img: &LinearImage, gain: f32) -> Vec<f32> {
        const S: usize = MODEL_SIDE;
        let (ox, oy, sx, sy) = self.grid(img.width, img.height);
        let columns = axis_weights(ox, sx, S, img.width as usize);
        let rows = axis_weights(oy, sy, S, img.height as usize);
        let stride = img.width as usize * 3;
        let mut out = vec![0.0_f32; S * S * 3];
        out.par_chunks_mut(S * 3).zip(rows.par_iter()).for_each(|(out_row, taps)| {
            for &(y, wy) in taps {
                if wy <= 0.0 {
                    continue;
                }
                let src = &img.rgb[y * stride..(y + 1) * stride];
                for (px, xs) in out_row.chunks_exact_mut(3).zip(&columns) {
                    for &(x, wx) in xs {
                        let w = wx * wy;
                        for c in 0..3 {
                            px[c] += encode(src[x * 3 + c] * gain) * w;
                        }
                    }
                }
            }
        });
        out
    }
}

#[inline]
fn encode(linear: f32) -> f32 {
    linear_to_srgb_extended(linear)
}

/// Exposure the network sees the photo at: RAW files can be far darker or brighter than the
/// finished pictures it was trained with. Ordinary photos stay as they are.
fn exposure_gain(img: &LinearImage, square: &Square, hole: &[u8]) -> f32 {
    const S: usize = MODEL_SIDE;
    let (ox, oy, sx, sy) = square.grid(img.width, img.height);
    let mut peaks: Vec<f32> = Vec::with_capacity(S * S / 9);
    for j in (0..S).step_by(3) {
        for i in (0..S).step_by(3) {
            if hole[j * S + i] != 0 {
                continue;
            }
            let x = mirror((ox + (i as f32 + 0.5) * sx) as i64, img.width as usize);
            let y = mirror((oy + (j as f32 + 0.5) * sy) as i64, img.height as usize);
            let p = (y * img.width as usize + x) * 3;
            peaks.push(img.rgb[p].max(img.rgb[p + 1]).max(img.rgb[p + 2]));
        }
    }
    if peaks.is_empty() {
        return 1.0;
    }
    let at = (peaks.len() - 1) * 995 / 1000;
    let (_, &mut bright, _) = peaks.select_nth_unstable_by(at, |a, b| a.total_cmp(b));
    if bright > 1.0 {
        1.0 / bright
    } else if bright < 0.18 {
        (0.45 / bright.max(1e-4)).min(16.0)
    } else {
        1.0
    }
}

// ============================================================================
// SEAMLESS COLOUR AND TEXTURE
// ============================================================================

/// Smoothly extends the pixels with weight into those without it (push-pull pyramid).
fn diffuse(values: &[f32], weights: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w <= 2 || h <= 2 {
        let total: f32 = weights.iter().sum();
        let mut mean = [0.0_f32; 3];
        for (px, &k) in values.chunks_exact(3).zip(weights) {
            for c in 0..3 {
                mean[c] += px[c] * k;
            }
        }
        let mean = mean.map(|m| if total > 1e-6 { m / total } else { 0.0 });
        return values
            .chunks_exact(3)
            .zip(weights)
            .flat_map(|(px, &k)| [0, 1, 2].map(|c| if k > 0.0 { px[c] } else { mean[c] }))
            .collect();
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut coarse = vec![0.0_f32; cw * ch * 3];
    let mut coarse_w = vec![0.0_f32; cw * ch];
    for y in 0..h {
        for x in 0..w {
            let k = weights[y * w + x];
            if k <= 0.0 {
                continue;
            }
            let q = (y / 2) * cw + x / 2;
            coarse_w[q] += k;
            for c in 0..3 {
                coarse[q * 3 + c] += values[(y * w + x) * 3 + c] * k;
            }
        }
    }
    for (px, k) in coarse.chunks_exact_mut(3).zip(coarse_w.iter_mut()) {
        if *k > 0.0 {
            px.iter_mut().for_each(|v| *v /= *k);
            *k = k.min(1.0);
        }
    }
    let coarse = diffuse(&coarse, &coarse_w, cw, ch);
    let mut out = vec![0.0_f32; w * h * 3];
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let k = weights[y * w + x].min(1.0);
            let up = bilinear(&coarse, cw, ch, x as f32 * 0.5 - 0.25, y as f32 * 0.5 - 0.25);
            for c in 0..3 {
                row[x * 3 + c] = values[(y * w + x) * 3 + c] * k + up[c] * (1.0 - k);
            }
        }
    });
    out
}

#[inline]
fn bilinear(data: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let (a, b, c, d) = (
        (y0 * w + x0) * 3,
        (y0 * w + x1) * 3,
        (y1 * w + x0) * 3,
        (y1 * w + x1) * 3,
    );
    [0, 1, 2].map(|i| {
        (data[a + i] * (1.0 - fx) + data[b + i] * fx) * (1.0 - fy)
            + (data[c + i] * (1.0 - fx) + data[d + i] * fx) * fy
    })
}

/// Networks shift colours slightly. Measures the error right outside the hole, spreads it smoothly
/// inwards and removes it, so the fill meets the photo without a visible step.
fn match_surroundings(fill: &mut [f32], photo: &[f32], hole: &[u8]) {
    const S: usize = MODEL_SIDE;
    let distance = squared_distance(hole, S, S);
    let ring: Vec<f32> = distance
        .iter()
        .map(|&d| if d > 0.0 && d <= 36.0 { 1.0 } else { 0.0 })
        .collect();
    let error: Vec<f32> = photo.iter().zip(fill.iter()).map(|(p, f)| p - f).collect();
    let correction = diffuse(&error, &ring, S, S);
    for i in 0..S * S {
        for c in 0..3 {
            let p = i * 3 + c;
            fill[p] = if hole[i] != 0 { fill[p] + correction[p] } else { photo[p] };
        }
    }
}

/// Finds, for every pixel of the hole, the most similar place outside of it (PatchMatch, with all
/// pixels updated in parallel from the previous round so the result does not depend on threads).
fn match_texture(image: &[f32], any_hole: &[u8], own_hole: &[u8], square: &Square) -> Option<Vec<[i16; 2]>> {
    const S: usize = MODEL_SIDE;
    const REACH: i32 = 4;
    let size = S as i32;

    // Texture can only come from real pixels, clear of any hole and of the mirrored border.
    let clear = squared_distance(any_hole, S, S);
    let inside = |x: usize, y: usize| {
        let u = square.x + (x as f32 + 0.5) / S as f32 * square.w;
        let v = square.y + (y as f32 + 0.5) / S as f32 * square.h;
        (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v)
    };
    let min_clear = ((REACH + 2) * (REACH + 2)) as f32;
    let usable: Vec<bool> = (0..S * S)
        .map(|i| {
            let (x, y) = (i % S, i / S);
            let r = REACH as usize;
            clear[i] > min_clear && x >= r && y >= r && x + r < S && y + r < S && inside(x, y)
        })
        .collect();
    let sources: Vec<u32> = (0..(S * S) as u32).filter(|&i| usable[i as usize]).collect();
    if sources.len() < 256 {
        return None;
    }
    let targets: Vec<u32> = (0..(S * S) as u32).filter(|&i| own_hole[i as usize] != 0).collect();

    let cost = |tx: i32, ty: i32, sx: i32, sy: i32, limit: f32| -> f32 {
        let mut sum = 0.0_f32;
        for dy in (-REACH..=REACH).step_by(2) {
            let y = (ty + dy).clamp(0, size - 1);
            for dx in (-REACH..=REACH).step_by(2) {
                let x = (tx + dx).clamp(0, size - 1);
                let a = ((y * size + x) * 3) as usize;
                let b = (((sy + dy) * size + sx + dx) * 3) as usize;
                for c in 0..3 {
                    let d = image[a + c] - image[b + c];
                    sum += d * d;
                }
            }
            if sum >= limit {
                return f32::INFINITY;
            }
        }
        sum
    };

    // Each entry: source pixel and its cost.
    let mut field = vec![(u32::MAX, f32::INFINITY); S * S];
    let start: Vec<(u32, f32)> = targets
        .par_iter()
        .map(|&t| {
            let (tx, ty) = ((t % size as u32) as i32, (t / size as u32) as i32);
            let mut rng = Lcg::new(t as u64);
            (0..6).fold((u32::MAX, f32::INFINITY), |best, _| {
                let s = sources[rng.below(sources.len())];
                let c = cost(tx, ty, (s % size as u32) as i32, (s / size as u32) as i32, best.1);
                if c < best.1 { (s, c) } else { best }
            })
        })
        .collect();
    for (&t, v) in targets.iter().zip(&start) {
        field[t as usize] = *v;
    }

    for (round, &hop) in [32, 16, 8, 4, 2, 1, 4, 2, 1, 1].iter().enumerate() {
        let next: Vec<(u32, f32)> = targets
            .par_iter()
            .map(|&t| {
                let (tx, ty) = ((t % size as u32) as i32, (t / size as u32) as i32);
                let mut best = field[t as usize];
                let attempt = |sx: i32, sy: i32, best: &mut (u32, f32)| {
                    if sx < 0 || sy < 0 || sx >= size || sy >= size {
                        return;
                    }
                    let s = (sy * size + sx) as u32;
                    if s == best.0 || !usable[s as usize] {
                        return;
                    }
                    let c = cost(tx, ty, sx, sy, best.1);
                    if c < best.1 {
                        *best = (s, c);
                    }
                };
                for (dx, dy) in [(hop, 0), (-hop, 0), (0, hop), (0, -hop)] {
                    let (nx, ny) = (tx + dx, ty + dy);
                    if nx < 0 || ny < 0 || nx >= size || ny >= size {
                        continue;
                    }
                    let s = field[(ny * size + nx) as usize].0;
                    if s != u32::MAX {
                        let (sx, sy) = ((s % size as u32) as i32, (s / size as u32) as i32);
                        attempt(sx - dx, sy - dy, &mut best);
                    }
                }
                if best.0 != u32::MAX {
                    let mut rng = Lcg::new(((round as u64 + 1) << 32) | t as u64);
                    let mut radius = 128i32;
                    while radius >= 2 {
                        let (bx, by) = ((best.0 % size as u32) as i32, (best.0 / size as u32) as i32);
                        let dx = rng.below(radius as usize * 2 + 1) as i32 - radius;
                        let dy = rng.below(radius as usize * 2 + 1) as i32 - radius;
                        attempt(bx + dx, by + dy, &mut best);
                        radius /= 3;
                    }
                }
                best
            })
            .collect();
        for (&t, v) in targets.iter().zip(&next) {
            field[t as usize] = *v;
        }
    }

    let mut offsets = vec![[0i16; 2]; S * S];
    for &t in &targets {
        let s = field[t as usize].0;
        if s != u32::MAX {
            let (sx, sy) = ((s % size as u32) as i32, (s / size as u32) as i32);
            let (tx, ty) = ((t % size as u32) as i32, (t / size as u32) as i32);
            offsets[t as usize] = [(sx - tx) as i16, (sy - ty) as i16];
        }
    }
    Some(offsets)
}

/// Small deterministic generator: the same mask must always give the same pixels.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self(z ^ (z >> 31))
    }

    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n.max(1)
    }
}

// ============================================================================
// PATCHES
// ============================================================================

/// Pixels that replace one hole, valid for any resolution of the same photo.
#[derive(Debug, Clone, PartialEq)]
pub struct RemovalPatch {
    square: Square,
    gain: f32,
    /// Area covered on the 512x512 grid of `square`.
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    fill: Vec<u16>,
    alpha: Vec<u8>,
    /// Where the fine texture of each pixel comes from; empty when the network saw every detail.
    offsets: Vec<[i16; 2]>,
}

/// Original pixels under an applied patch, to take it off again.
#[derive(Debug, Clone)]
pub struct PatchUndo {
    x: usize,
    y: usize,
    w: usize,
    rgb: Vec<f32>,
}

impl PatchUndo {
    pub fn restore(self, img: &mut LinearImage) {
        write_area(img, self.x, self.y, self.w, &self.rgb);
    }
}

fn write_area(img: &mut LinearImage, x: usize, y: usize, w: usize, rgb: &[f32]) {
    let stride = img.width as usize * 3;
    for (row, src) in rgb.chunks_exact(w * 3).enumerate() {
        let at = (y + row) * stride + x * 3;
        img.rgb[at..at + w * 3].copy_from_slice(src);
    }
}

impl RemovalPatch {
    /// Replaces the hole in `img` (EXIF-oriented, uncropped) and returns what was there before.
    pub fn apply(&self, img: &mut LinearImage) -> Option<PatchUndo> {
        const S: usize = MODEL_SIDE;
        let (iw, ih) = (img.width as usize, img.height as usize);
        let (ox, oy, sx, sy) = self.square.grid(img.width, img.height);
        let (px, py, pw, ph) = (self.x as usize, self.y as usize, self.w as usize, self.h as usize);
        let x0 = (ox + px as f32 * sx).floor().max(0.0) as usize;
        let y0 = (oy + py as f32 * sy).floor().max(0.0) as usize;
        let x1 = ((ox + (px + pw) as f32 * sx).ceil().max(0.0) as usize).min(iw);
        let y1 = ((oy + (py + ph) as f32 * sy).ceil().max(0.0) as usize).min(ih);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let w = x1 - x0;

        // Fine texture = the photo minus what is still visible of it at 512 px.
        let textured = !self.offsets.is_empty() && sx > 1.05;
        let coarse = if textured { self.square.resample(img, self.gain) } else { Vec::new() };
        let columns = axis_taps(x0, w, ox, sx, px, pw);
        let rows = axis_taps(y0, y1 - y0, oy, sy, py, ph);

        let before = img.rgb.as_slice();
        let pixel = |x: usize, y: usize| {
            let i = (y * iw + x) * 3;
            [before[i], before[i + 1], before[i + 2]]
        };
        let mut old = vec![0.0_f32; w * (y1 - y0) * 3];
        let mut new = vec![0.0_f32; w * (y1 - y0) * 3];
        new.par_chunks_mut(w * 3)
            .zip(old.par_chunks_mut(w * 3))
            .zip(rows.par_iter())
            .enumerate()
            .for_each(|(j, ((new_row, old_row), v_taps))| {
                let y = y0 + j;
                for i in 0..w {
                    let x = x0 + i;
                    let original = pixel(x, y);
                    old_row[i * 3..i * 3 + 3].copy_from_slice(&original);
                    let mut alpha = 0.0_f32;
                    let mut color = [0.0_f32; 3];
                    for &(v, wv) in v_taps {
                        for &(u, wu) in &columns[i] {
                            let k = wu * wv;
                            let q = v * pw + u;
                            alpha += self.alpha[q] as f32 * k;
                            for c in 0..3 {
                                color[c] += self.fill[q * 3 + c] as f32 * k;
                            }
                            if textured && k > 0.0 {
                                let [dx, dy] = self.offsets[q];
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let qx = x as i64 + (dx as f32 * sx).round() as i64;
                                let qy = y as i64 + (dy as f32 * sy).round() as i64;
                                if qx < 0 || qy < 0 || qx >= iw as i64 || qy >= ih as i64 {
                                    continue;
                                }
                                let detail = pixel(qx as usize, qy as usize);
                                let base = bilinear(
                                    &coarse,
                                    S,
                                    S,
                                    (qx as f32 + 0.5 - ox) / sx - 0.5,
                                    (qy as f32 + 0.5 - oy) / sy - 0.5,
                                );
                                for c in 0..3 {
                                    color[c] += (encode(detail[c] * self.gain) - base[c]) * k * 65535.0;
                                }
                            }
                        }
                    }
                    let alpha = alpha / 255.0;
                    let out = if alpha <= 0.0 {
                        original
                    } else {
                        [0, 1, 2].map(|c| {
                            let painted = (color[c] / 65535.0).max(0.0);
                            let mixed = if alpha >= 0.999 {
                                painted
                            } else {
                                let kept = encode(original[c] * self.gain);
                                kept + (painted - kept) * alpha
                            };
                            srgb_to_linear(mixed) / self.gain
                        })
                    };
                    new_row[i * 3..i * 3 + 3].copy_from_slice(&out);
                }
            });
        write_area(img, x0, y0, w, &new);
        Some(PatchUndo { x: x0, y: y0, w, rgb: old })
    }
}

/// Patch cells and weights behind each image pixel: interpolation when enlarging, average when reducing.
fn axis_taps(start: usize, count: usize, origin: f32, step: f32, cell0: usize, cells: usize) -> Vec<Vec<(usize, f32)>> {
    let last = cells as i64 - 1;
    (start..start + count)
        .map(|p| {
            let a = (p as f32 - origin) / step - cell0 as f32;
            let b = a + 1.0 / step;
            if step >= 1.0 {
                let c = (a + b) * 0.5 - 0.5;
                let f = c - c.floor();
                let i = c.floor() as i64;
                return vec![(i.clamp(0, last) as usize, 1.0 - f), ((i + 1).clamp(0, last) as usize, f)];
            }
            (a.floor() as i64..b.ceil() as i64)
                .map(|i| {
                    let cover = (b.min(i as f32 + 1.0) - a.max(i as f32)).max(0.0);
                    (i.clamp(0, last) as usize, cover * step)
                })
                .collect()
        })
        .collect()
}

/// Identifies the pixels of a removal: the photo, its mask, how they are produced and the earlier
/// removals visible around it.
pub fn removal_key(photo_id: &str, uses_ai: bool, layer: &RemovalLayer, earlier: &[&str]) -> String {
    let mut hash = Sha256::new();
    hash.update(REMOVAL_ALGORITHM_VERSION.to_le_bytes());
    hash.update([uses_ai as u8]);
    hash.update(layer.mask_width.to_le_bytes());
    hash.update(layer.mask_height.to_le_bytes());
    hash.update((layer.mask_rle.len() as u64).to_le_bytes());
    hash.update(&layer.mask_rle);
    for key in earlier {
        hash.update(key.as_bytes());
    }
    hash.update(photo_id.as_bytes());
    hash.finalize().iter().take(16).map(|b| format!("{b:02x}")).collect()
}

// ============================================================================
// DISK FORMAT (disposable cache)
// ============================================================================

const MAGIC: &[u8; 4] = b"MLB1";

pub fn patches_to_bytes(patches: &[RemovalPatch]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(patches.len() as u32).to_le_bytes());
    for p in patches {
        for v in [p.square.x, p.square.y, p.square.w, p.square.h, p.gain] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [p.x, p.y, p.w, p.h, !p.offsets.is_empty() as u16] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        p.fill.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        out.extend_from_slice(&p.alpha);
        p.offsets.iter().flatten().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    }
    out
}

/// `None` when the file is damaged or from another version: the patches are simply computed again.
pub fn patches_from_bytes(mut data: &[u8]) -> Option<Vec<RemovalPatch>> {
    fn take<'a>(data: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        if data.len() < n {
            return None;
        }
        let (head, tail) = data.split_at(n);
        *data = tail;
        Some(head)
    }
    if take(&mut data, 4)? != MAGIC {
        return None;
    }
    let count = u32::from_le_bytes(take(&mut data, 4)?.try_into().ok()?) as usize;
    let mut patches = Vec::new();
    for _ in 0..count {
        let mut f = [0.0_f32; 5];
        for v in &mut f {
            *v = f32::from_le_bytes(take(&mut data, 4)?.try_into().ok()?);
        }
        let mut n = [0u16; 5];
        for v in &mut n {
            *v = u16::from_le_bytes(take(&mut data, 2)?.try_into().ok()?);
        }
        let [x, y, w, h, textured] = n;
        let side = MODEL_SIDE as u16;
        let sane = f.iter().all(|v| v.is_finite()) && f[2] > 0.0 && f[3] > 0.0 && f[4] > 0.0;
        if !sane || w == 0 || h == 0 || x > side - w.min(side) || y > side - h.min(side) || w > side || h > side {
            return None;
        }
        let cells = w as usize * h as usize;
        let u16s = |b: &[u8]| b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
        let fill = u16s(take(&mut data, cells * 6)?);
        let alpha = take(&mut data, cells)?.to_vec();
        let offsets = if textured != 0 {
            take(&mut data, cells * 4)?
                .chunks_exact(4)
                .map(|c| [i16::from_le_bytes([c[0], c[1]]), i16::from_le_bytes([c[2], c[3]])])
                .collect()
        } else {
            Vec::new()
        };
        patches.push(RemovalPatch {
            square: Square { x: f[0], y: f[1], w: f[2], h: f[3] },
            gain: f[4],
            x,
            y,
            w,
            h,
            fill,
            alpha,
            offsets,
        });
    }
    data.is_empty().then_some(patches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{DecodedMetadata, ImageFormatKind};

    fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) -> LinearImage {
        let rgb = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| f(x, y)).collect();
        let metadata = DecodedMetadata {
            format: ImageFormatKind::Png,
            width: w,
            height: h,
            exif_orientation: 1,
            captured_at: None,
            has_alpha: false,
            icc_profile_name: None,
            assumed_srgb_warning: false,
            is_raw: false,
            camera_model: None,
            camera_wb_kelvin_hint: None,
            camera_make: None,
            camera_archetype: Default::default(),
            detected_color_space: Default::default(),
            has_hdr_gain_map: false,
        };
        LinearImage::from_rgb_f32(w, h, rgb, metadata)
    }

    fn layer(w: usize, h: usize, inside: impl Fn(usize, usize) -> bool) -> RemovalLayer {
        let mask = BinaryMask {
            width: w,
            height: h,
            data: (0..w * h).map(|i| inside(i % w, i / w) as u8).collect(),
        };
        RemovalLayer {
            id: "r".into(),
            name: "Objeto".into(),
            enabled: true,
            mask_width: w as u16,
            mask_height: h as u16,
            mask_rle: mask.to_rle(),
        }
    }

    /// Deterministic grain, like the noise of a real photo.
    fn grain(x: u32, y: u32) -> f32 {
        let mut r = Lcg::new(((y as u64) << 32) | x as u64);
        r.below(1000) as f32 / 1000.0 - 0.5
    }

    #[test]
    fn masks_survive_the_round_trip_and_damage_is_rejected() {
        let l = layer(97, 61, |x, y| (x / 7 + y / 5) % 3 == 0);
        let mask = BinaryMask::of_layer(&l).unwrap();
        assert_eq!(mask.to_rle(), l.mask_rle);
        assert!(BinaryMask::from_rle(97, 60, &l.mask_rle).is_err());
        assert!(BinaryMask::from_rle(97, 61, &l.mask_rle[..l.mask_rle.len() - 1]).is_err());
        assert!(validate_rle(97, 61, &[0xff; 9]).is_err());
        assert!(validate_rle(97, 61, &[]).is_err());
    }

    #[test]
    fn only_real_shadows_join_the_object() {
        let boxed = |x0: usize, y0: usize, x1: usize, y1: usize| {
            let l = layer(400, 300, |x, y| (x0..x1).contains(&x) && (y0..y1).contains(&y));
            BinaryMask::of_layer(&l).unwrap()
        };
        let object = boxed(150, 100, 210, 200);
        let in_shadow = |x: u32, y: u32| (200..280).contains(&x) && (185..205).contains(&y);
        let photo = |shade: [f32; 3], dark_everywhere: bool| {
            image(800, 600, move |px, py| {
                let (x, y) = (px / 2, py / 2);
                let light = 0.5 + 0.05 * grain(px, py);
                if (150..210).contains(&x) && (100..200).contains(&y) {
                    [0.7, 0.1, 0.1]
                } else if in_shadow(x, y) || (dark_everywhere && (px / 20 + py / 20) % 2 == 0) {
                    shade.map(|s| s * light)
                } else {
                    [light; 3]
                }
            })
        };

        let found = cast_shadow(&photo([0.2, 0.22, 0.3], false), &object, None).expect("sombra");
        let real = |i: usize| in_shadow((i % 400) as u32, (i / 400) as u32) && object.data[i] == 0;
        let hit = (0..400 * 300).filter(|&i| real(i) && found.data[i] != 0).count();
        let total = (0..400 * 300).filter(|&i| real(i)).count();
        let extra = found.data.iter().filter(|&&v| v != 0).count() - hit;
        assert!(hit as f32 > total as f32 * 0.97, "{hit} de {total}");
        assert!(extra < total / 2, "sobran {extra} de {total}");

        // Something red, a dark floor and another object are not shadows.
        assert!(cast_shadow(&photo([1.0, 0.1, 0.1], false), &object, None).is_none());
        assert!(cast_shadow(&photo([0.2, 0.2, 0.2], true), &object, None).is_none());
        let other = boxed(195, 180, 285, 210);
        assert!(cast_shadow(&photo([0.2, 0.2, 0.2], false), &object, Some(&other)).is_none());
    }

    #[test]
    fn missing_limbs_are_added_but_not_the_halo_of_a_blurry_outline() {
        let of = |f: &dyn Fn(usize, usize) -> bool| BinaryMask::of_layer(&layer(200, 200, f)).unwrap();
        let mut body = of(&|x, y| (60..120).contains(&x) && (40..160).contains(&y));
        let blurry = of(&|x, y| {
            ((57..123).contains(&x) && (37..163).contains(&y)) || ((120..170).contains(&x) && (60..80).contains(&y))
        });
        body.add_solid_parts(&blurry, 4.0);
        assert_eq!(body.data[70 * 200 + 160], 1);
        assert_eq!(body.data[120 * 200 + 58], 0);
        assert_eq!(body.data[161 * 200 + 90], 0);
    }

    #[test]
    fn distances_match_brute_force() {
        let (w, h) = (23, 17);
        let data: Vec<u8> = (0..w * h).map(|i| (i % 37 == 5 || i % 91 == 0) as u8).collect();
        let fast = squared_distance(&data, w, h);
        for i in 0..w * h {
            let best = (0..w * h)
                .filter(|&j| data[j] != 0)
                .map(|j| {
                    let dx = (i % w) as f32 - (j % w) as f32;
                    let dy = (i / w) as f32 - (j / w) as f32;
                    dx * dx + dy * dy
                })
                .fold(f32::MAX, f32::min);
            assert_eq!(fast[i], best, "pixel {i}");
        }
        assert!(squared_distance(&[0; 12], 4, 3).iter().all(|&d| d > 1e6));
    }

    #[test]
    fn separate_objects_get_their_own_square_and_neighbours_share_it() {
        let far = layer(1600, 1000, |x, y| {
            (100..180).contains(&x) && (100..200).contains(&y) || (1300..1400).contains(&x) && (700..820).contains(&y)
        });
        assert_eq!(RemovalPlan::new(&far, 6000).unwrap().holes.len(), 2);
        let close = layer(1600, 1000, |x, y| {
            (100..180).contains(&x) && (100..200).contains(&y) || (200..260).contains(&x) && (100..200).contains(&y)
        });
        assert_eq!(RemovalPlan::new(&close, 6000).unwrap().holes.len(), 1);
        // Dust all over a small photo fits in few squares instead of one run per spot.
        let dust = layer(800, 600, |x, y| x % 80 == 40 && y % 80 == 40);
        assert!(RemovalPlan::new(&dust, 800).unwrap().holes.len() <= 6);
    }

    #[test]
    fn squares_contain_their_hole_even_at_the_edges() {
        for (x0, y0, w, h) in [(0, 0, 60, 60), (1540, 940, 60, 60), (0, 300, 1600, 90), (700, 0, 80, 1000)] {
            let l = layer(1600, 1000, |x, y| (x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y));
            let plan = RemovalPlan::new(&l, 6000).unwrap();
            let hole = plan.holes[0];
            assert!(hole.crop_x <= hole.bbox[0] && hole.crop_x + hole.crop_side >= hole.bbox[2]);
            assert!(hole.crop_y <= hole.bbox[1] && hole.crop_y + hole.crop_side >= hole.bbox[3]);
        }
    }

    /// A bright object over a smooth, grainy gradient disappears without a seam and with the same
    /// grain as its surroundings, at full size and in smaller versions of the same photo.
    #[test]
    fn removes_an_object_and_keeps_the_grain() {
        let (w, h) = (2000u32, 1400u32);
        let background = |x: u32, y: u32| {
            let base = 0.2 + 0.2 * x as f32 / w as f32 + 0.1 * y as f32 / h as f32;
            [base, base * 0.9, base * 0.8].map(|v| v + grain(x, y) * 0.03)
        };
        let object = |x: u32, y: u32| (700..1200).contains(&x) && (450..950).contains(&y);
        let img = image(w, h, |x, y| if object(x, y) { [0.9, 0.05, 0.05] } else { background(x, y) });
        let l = layer(1000, 700, |x, y| (345..605).contains(&x) && (220..480).contains(&y));
        let plan = RemovalPlan::new(&l, w).unwrap();
        let patches = plan.compute(&img, &SmoothInpainter);
        assert_eq!(patches.len(), 1);

        let mut healed = img.clone();
        let undo: Vec<_> = patches.iter().filter_map(|p| p.apply(&mut healed)).collect();
        let stats = |img: &LinearImage, x0: u32, y0: u32, side: u32| {
            let v: Vec<f32> = (y0..y0 + side)
                .flat_map(|y| (x0..x0 + side).map(move |x| ((y * w + x) * 3) as usize))
                .map(|i| img.rgb[i])
                .collect();
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            let var = v.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / v.len() as f32;
            (mean, var.sqrt())
        };
        let (mean, noise) = stats(&healed, 900, 650, 64);
        let expected = 0.2 + 0.2 * 932.0 / w as f32 + 0.1 * 682.0 / h as f32;
        assert!((mean - expected).abs() < 0.03, "mean {mean} vs {expected}");
        let (_, natural) = stats(&healed, 200, 650, 64);
        assert!((0.6..1.5).contains(&(noise / natural)), "grain {noise} vs {natural}");
        // Nothing red is left, and pixels away from the object are untouched.
        assert!((0..h).all(|y| (0..w).all(|x| {
            let i = ((y * w + x) * 3) as usize;
            healed.rgb[i] - healed.rgb[i + 1] < 0.2
        })));
        assert_eq!(healed.rgb[..300 * w as usize * 3], img.rgb[..300 * w as usize * 3]);

        // The same patch on a small version of the photo.
        let small = image(400, 280, |x, y| if object(x * 5, y * 5) { [0.9, 0.05, 0.05] } else { background(x * 5, y * 5) });
        let mut small_healed = small.clone();
        patches.iter().for_each(|p| drop(p.apply(&mut small_healed)));
        let i = (140 * 400 + 190) * 3;
        assert!((small_healed.rgb[i] - expected).abs() < 0.04);

        for u in undo.into_iter().rev() {
            u.restore(&mut healed);
        }
        assert_eq!(healed.rgb, img.rgb);
    }

    /// RAW values above white and very dark photos go through without clipping or colour steps.
    #[test]
    fn unusual_exposures_are_preserved() {
        for level in [0.004_f32, 3.0] {
            let img = image(700, 500, |x, _| if (300..380).contains(&x) { [level * 0.1; 3] } else { [level; 3] });
            let l = layer(700, 500, |x, _| (296..384).contains(&x));
            let mut healed = img.clone();
            for p in RemovalPlan::new(&l, 700).unwrap().compute(&img, &SmoothInpainter) {
                p.apply(&mut healed);
            }
            let v = healed.rgb[(250 * 700 + 340) * 3];
            assert!((v / level - 1.0).abs() < 0.02, "{v} vs {level}");
        }
    }

    #[test]
    fn patches_survive_the_disk_and_results_are_repeatable() {
        let img = image(1500, 1000, |x, y| [0.3 + grain(x, y) * 0.1, 0.4, 0.2]);
        let l = layer(750, 500, |x, y| (200..420).contains(&x) && (100..330).contains(&y));
        let plan = RemovalPlan::new(&l, 1500).unwrap();
        let first = plan.compute(&img, &SmoothInpainter);
        assert!(!first[0].offsets.is_empty());
        assert_eq!(first, plan.compute(&img, &SmoothInpainter));
        let bytes = patches_to_bytes(&first);
        assert_eq!(patches_from_bytes(&bytes).unwrap(), first);
        assert!(patches_from_bytes(&bytes[..bytes.len() - 1]).is_none());
        assert!(patches_from_bytes(b"otra cosa").is_none());
    }

    #[test]
    fn selecting_everything_does_not_break() {
        let img = image(300, 200, |x, y| [x as f32 / 300.0, y as f32 / 200.0, 0.5]);
        let l = layer(300, 200, |_, _| true);
        let mut healed = img.clone();
        for p in RemovalPlan::new(&l, 300).unwrap().compute(&img, &SmoothInpainter) {
            p.apply(&mut healed);
        }
        assert!(healed.rgb.iter().all(|v| v.is_finite()));
        let empty = RemovalPlan::new(&layer(300, 200, |_, _| false), 300).unwrap();
        assert!(empty.compute(&img, &SmoothInpainter).is_empty());
    }

    #[test]
    fn detector_silhouettes_become_clean_selections() {
        let (w, h) = (400, 300);
        // A ring-shaped object, a speck far away and a soft outline.
        let alpha: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - 200.0, (i / w) as f32 - 150.0);
                let d = (x * x + y * y).sqrt();
                if (12.0..60.0).contains(&d) { 255 } else if (60.0..63.0).contains(&d) { 90 } else if i == 401 { 255 } else { 0 }
            })
            .collect();
        let mask = selection_from_alpha(&alpha, w, h, Some((0.55, 0.5)));
        assert_eq!(mask.data[150 * w + 200], 1, "the gap in the middle is filled");
        assert_eq!(mask.data[401], 0, "specks are ignored");
        assert_eq!(mask.data[150 * w + 200 + 61], 1, "the outline is covered");
        assert_eq!(mask.data[150 * w + 200 + 70], 0);
    }

    #[test]
    fn far_away_removals_do_not_depend_on_each_other() {
        let a = RemovalPlan::new(&layer(1600, 1000, |x, y| (100..160).contains(&x) && (100..160).contains(&y)), 6000).unwrap();
        let b = RemovalPlan::new(&layer(1600, 1000, |x, y| (1400..1460).contains(&x) && (800..860).contains(&y)), 6000).unwrap();
        let c = RemovalPlan::new(&layer(1600, 1000, |x, y| (170..230).contains(&x) && (100..160).contains(&y)), 6000).unwrap();
        assert!(!b.depends_on(&a));
        assert!(c.depends_on(&a));
    }
}
