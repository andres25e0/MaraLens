//! Non-destructive Image Geometry, EXIF Orientation, Linear Area Downscaling, and
//! Invertible Viewport <-> Photo Coordinate Mapper for Photo-Space Masks (RF24, RF25, RF26).

use std::borrow::Cow;

use rayon::prelude::*;

use crate::decode::LinearImage;
use crate::recipe::{inscribed_crop_for_straighten, GeometrySettings};

fn needs_exif_orientation(img: &LinearImage) -> bool {
    (2..=8).contains(&img.metadata.exif_orientation)
}

/// Same as [apply_exif_orientation] but consumes the image, so upright photos are never copied.
pub fn into_exif_oriented(img: LinearImage) -> LinearImage {
    if needs_exif_orientation(&img) {
        apply_exif_orientation(&img)
    } else {
        img
    }
}

/// Render input ready for the pixel pipeline: EXIF orientation, geometry and optional downscale applied.
pub struct PreparedSource {
    /// Dimensions of the upright photo before geometry (photo-space masks are anchored to these).
    pub base_dims: (u32, u32),
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<f32>,
    pub alpha: Option<Vec<f32>>,
}

/// Orientation + geometry + downscale with at most ONE full-size copy of the source buffers.
pub fn prepare_source(
    source: &LinearImage,
    geom: &GeometrySettings,
    max_long_edge: Option<u32>,
) -> PreparedSource {
    let oriented = if needs_exif_orientation(source) {
        Cow::Owned(apply_exif_orientation(source))
    } else {
        Cow::Borrowed(source)
    };
    let base_dims = (oriented.width, oriented.height);
    if let Some((width, height, rgb, alpha)) =
        apply_geometry_and_scale(&oriented, geom, max_long_edge)
    {
        return PreparedSource { base_dims, width, height, rgb, alpha };
    }
    let img = oriented.into_owned();
    PreparedSource {
        base_dims,
        width: img.width,
        height: img.height,
        rgb: img.rgb,
        alpha: img.alpha,
    }
}

/// Applies EXIF orientation (1..=8) once so the image is upright before any manual geometry (RF24).
pub fn apply_exif_orientation(img: &LinearImage) -> LinearImage {
    if !needs_exif_orientation(img) {
        return img.clone();
    }
    let orient = img.metadata.exif_orientation;
    let w = img.width as usize;
    let h = img.height as usize;
    let swapped = matches!(orient, 5 | 6 | 7 | 8);
    let (out_w, out_h) = if swapped { (h, w) } else { (w, h) };
    let mut rgb = vec![0.0_f32; out_w * out_h * 3];
    let mut alpha = img.alpha.as_ref().map(|_| vec![1.0_f32; out_w * out_h]);

    // For every OUTPUT pixel, compute which source pixel lands there (inverse of the EXIF transform),
    // so rows can be filled independently in parallel.
    let source_index = move |ox: usize, oy: usize| -> usize {
        let (sx, sy) = match orient {
            2 => (w - 1 - ox, oy),
            3 => (w - 1 - ox, h - 1 - oy),
            4 => (ox, h - 1 - oy),
            5 => (oy, ox),
            6 => (oy, h - 1 - ox),
            7 => (w - 1 - oy, h - 1 - ox),
            8 => (w - 1 - oy, ox),
            _ => (ox, oy),
        };
        sy * w + sx
    };
    remap_rgb(&mut rgb, out_w, &img.rgb, source_index);
    if let (Some(src_a), Some(dst_a)) = (&img.alpha, &mut alpha) {
        remap_scalar(dst_a, out_w, src_a, source_index);
    }

    let mut meta = img.metadata.clone();
    meta.width = out_w as u32;
    meta.height = out_h as u32;
    meta.exif_orientation = 1;

    LinearImage {
        width: out_w as u32,
        height: out_h as u32,
        rgb,
        alpha,
        metadata: meta,
    }
}

fn remap_rgb<F>(dst: &mut [f32], out_w: usize, src: &[f32], source_index: F)
where
    F: Fn(usize, usize) -> usize + Sync,
{
    dst.par_chunks_mut(out_w * 3).enumerate().for_each(|(oy, row)| {
        for (ox, px) in row.chunks_exact_mut(3).enumerate() {
            let s = source_index(ox, oy) * 3;
            px.copy_from_slice(&src[s..s + 3]);
        }
    });
}

fn remap_scalar<F>(dst: &mut [f32], out_w: usize, src: &[f32], source_index: F)
where
    F: Fn(usize, usize) -> usize + Sync,
{
    dst.par_chunks_mut(out_w).enumerate().for_each(|(oy, row)| {
        for (ox, slot) in row.iter_mut().enumerate() {
            *slot = src[source_index(ox, oy)];
        }
    });
}

/// Integer crop window (in rotated-photo pixels) that a `GeometrySettings` resolves to.
/// Single source of truth for `apply_geometry`, `ViewportPhotoMapper` and `geometry_output_dims`.
#[derive(Debug, Clone, Copy)]
struct CropWindow {
    rot_w: usize,
    rot_h: usize,
    x0: usize,
    y0: usize,
    out_w: usize,
    out_h: usize,
}

fn resolve_crop_window(base_w: u32, base_h: u32, geom: &GeometrySettings) -> CropWindow {
    let (rot_w, rot_h) = if geom.rotate_90_steps % 2 == 1 {
        (base_h.max(1), base_w.max(1))
    } else {
        (base_w.max(1), base_h.max(1))
    };
    let (in_x, in_y, in_w, in_h) =
        inscribed_crop_for_straighten(rot_w, rot_h, geom.straighten_deg);
    // `1.0 - 0.99` is slightly below 0.01 in f32, and `clamp` panics when min > max.
    let eff_x = (in_x + geom.crop.x * in_w).clamp(0.0, 0.99);
    let eff_y = (in_y + geom.crop.y * in_h).clamp(0.0, 0.99);
    let eff_w = (geom.crop.w * in_w).min(1.0 - eff_x).max(0.01);
    let eff_h = (geom.crop.h * in_h).min(1.0 - eff_y).max(0.01);

    let (rot_w, rot_h) = (rot_w as usize, rot_h as usize);
    // On tiny images 0.99 * side can round up to `side`, which would start the crop outside the photo.
    let x0 = ((eff_x as f64 * rot_w as f64).round() as usize).min(rot_w - 1);
    let y0 = ((eff_y as f64 * rot_h as f64).round() as usize).min(rot_h - 1);
    CropWindow {
        rot_w,
        rot_h,
        x0,
        y0,
        out_w: ((eff_w as f64 * rot_w as f64).round() as usize).clamp(1, rot_w - x0),
        out_h: ((eff_h as f64 * rot_h as f64).round() as usize).clamp(1, rot_h - y0),
    }
}

/// Pixel dimensions `apply_geometry` produces for an EXIF-oriented photo of `base_w x base_h`.
pub fn geometry_output_dims(base_w: u32, base_h: u32, geom: &GeometrySettings) -> (u32, u32) {
    let win = resolve_crop_window(base_w, base_h, geom);
    (win.out_w as u32, win.out_h as u32)
}

type LinearBuffers<'a> = (u32, u32, Cow<'a, [f32]>, Option<Cow<'a, [f32]>>);

/// Applies manual 90-degree rotation steps, straighten angle (zero empty corners!), and normalized crop (RF25, RF26).
pub fn apply_geometry(
    oriented: &LinearImage,
    geom: &GeometrySettings,
) -> (u32, u32, Vec<f32>, Option<Vec<f32>>) {
    let (w, h, rgb, alpha) = geometry_cow(oriented, geom);
    (w, h, rgb.into_owned(), alpha.map(Cow::into_owned))
}

/// Geometry + optional downscale in one step. Returns `None` when neither changes a single pixel,
/// so callers can keep using the original buffers instead of cloning hundreds of MB.
pub fn apply_geometry_and_scale(
    oriented: &LinearImage,
    geom: &GeometrySettings,
    max_long_edge: Option<u32>,
) -> Option<(u32, u32, Vec<f32>, Option<Vec<f32>>)> {
    let (w, h, rgb, alpha) = geometry_cow(oriented, geom);
    if let Some(limit) = max_long_edge {
        if limit != 0 && w.max(h) > limit {
            return Some(downscale_linear(w, h, &rgb, alpha.as_deref(), limit));
        }
    }
    match rgb {
        Cow::Borrowed(_) => None,
        Cow::Owned(rgb) => Some((w, h, rgb, alpha.map(Cow::into_owned))),
    }
}

fn geometry_cow<'a>(oriented: &'a LinearImage, geom: &GeometrySettings) -> LinearBuffers<'a> {
    let CropWindow {
        rot_w,
        rot_h,
        x0: crop_x0,
        y0: crop_y0,
        out_w,
        out_h,
    } = resolve_crop_window(oriented.width, oriented.height, geom);
    let (rot_rgb, rot_alpha) = rotate_90_cw(
        oriented.width as usize,
        oriented.height as usize,
        &oriented.rgb,
        oriented.alpha.as_deref(),
        geom.rotate_90_steps % 4,
    );

    let angle = geom.straighten_deg;
    if angle.abs() < 1e-4 {
        if crop_x0 == 0 && crop_y0 == 0 && out_w == rot_w && out_h == rot_h {
            return (rot_w as u32, rot_h as u32, rot_rgb, rot_alpha);
        }
        let mut out_rgb = vec![0.0_f32; out_w * out_h * 3];
        out_rgb
            .par_chunks_mut(out_w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let start = ((crop_y0 + y) * rot_w + crop_x0) * 3;
                row.copy_from_slice(&rot_rgb[start..start + out_w * 3]);
            });
        let out_alpha = rot_alpha.as_deref().map(|src_a| {
            let mut dst_a = vec![1.0_f32; out_w * out_h];
            for (y, row) in dst_a.chunks_exact_mut(out_w).enumerate() {
                let start = (crop_y0 + y) * rot_w + crop_x0;
                row.copy_from_slice(&src_a[start..start + out_w]);
            }
            Cow::Owned(dst_a)
        });
        return (out_w as u32, out_h as u32, Cow::Owned(out_rgb), out_alpha);
    }

    let rad = (-angle).to_radians() as f64;
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let cx = (rot_w as f64 - 1.0) * 0.5;
    let cy = (rot_h as f64 - 1.0) * 0.5;
    let source_point = |x: usize, y: usize| -> (f64, f64) {
        let dx = (crop_x0 + x) as f64 - cx;
        let dy = (crop_y0 + y) as f64 - cy;
        (
            (dx * cos_a - dy * sin_a + cx).clamp(0.0, (rot_w - 1) as f64),
            (dx * sin_a + dy * cos_a + cy).clamp(0.0, (rot_h - 1) as f64),
        )
    };

    let mut out_rgb = vec![0.0_f32; out_w * out_h * 3];
    out_rgb
        .par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, row_rgb)| {
            for (x, dst) in row_rgb.chunks_exact_mut(3).enumerate() {
                let (sx, sy) = source_point(x, y);
                dst.copy_from_slice(&sample_bilinear_rgb(&rot_rgb, rot_w, rot_h, sx, sy));
            }
        });

    let out_alpha = rot_alpha.as_deref().map(|src_a| {
        let mut dst_a = vec![1.0_f32; out_w * out_h];
        dst_a
            .par_chunks_mut(out_w)
            .enumerate()
            .for_each(|(y, row_a)| {
                for (x, slot) in row_a.iter_mut().enumerate() {
                    let (sx, sy) = source_point(x, y);
                    *slot = sample_bilinear_scalar(src_a, rot_w, rot_h, sx, sy);
                }
            });
        Cow::Owned(dst_a)
    });

    (out_w as u32, out_h as u32, Cow::Owned(out_rgb), out_alpha)
}

fn rotate_90_cw<'a>(
    w: usize,
    h: usize,
    rgb: &'a [f32],
    alpha: Option<&'a [f32]>,
    steps: u8,
) -> (Cow<'a, [f32]>, Option<Cow<'a, [f32]>>) {
    if steps == 0 {
        return (Cow::Borrowed(rgb), alpha.map(Cow::Borrowed));
    }
    let out_w = if steps % 2 == 1 { h } else { w };
    let source_index = move |ox: usize, oy: usize| -> usize {
        let (sx, sy) = match steps {
            1 => (oy, h - 1 - ox),
            2 => (w - 1 - ox, h - 1 - oy),
            3 => (w - 1 - oy, ox),
            _ => (ox, oy),
        };
        sy * w + sx
    };
    let mut out_rgb = vec![0.0_f32; w * h * 3];
    remap_rgb(&mut out_rgb, out_w, rgb, source_index);
    let out_alpha = alpha.map(|src_a| {
        let mut dst_a = vec![1.0_f32; w * h];
        remap_scalar(&mut dst_a, out_w, src_a, source_index);
        Cow::Owned(dst_a)
    });
    (Cow::Owned(out_rgb), out_alpha)
}

#[inline]
fn sample_bilinear_rgb(rgb: &[f32], w: usize, h: usize, sx: f64, sy: f64) -> [f32; 3] {
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (sx - x0 as f64) as f32;
    let fy = (sy - y0 as f64) as f32;

    let i00 = (y0 * w + x0) * 3;
    let i10 = (y0 * w + x1) * 3;
    let i01 = (y1 * w + x0) * 3;
    let i11 = (y1 * w + x1) * 3;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    [
        rgb[i00] * w00 + rgb[i10] * w10 + rgb[i01] * w01 + rgb[i11] * w11,
        rgb[i00 + 1] * w00 + rgb[i10 + 1] * w10 + rgb[i01 + 1] * w01 + rgb[i11 + 1] * w11,
        rgb[i00 + 2] * w00 + rgb[i10 + 2] * w10 + rgb[i01 + 2] * w01 + rgb[i11 + 2] * w11,
    ]
}

#[inline]
fn sample_bilinear_scalar(data: &[f32], w: usize, h: usize, sx: f64, sy: f64) -> f32 {
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (sx - x0 as f64) as f32;
    let fy = (sy - y0 as f64) as f32;

    let v00 = data[y0 * w + x0];
    let v10 = data[y0 * w + x1];
    let v01 = data[y1 * w + x0];
    let v11 = data[y1 * w + x1];
    v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
}

/// High-quality area downscaler in linear RGB space (no upscaling!).
pub fn downscale_linear(
    w: u32,
    h: u32,
    rgb: &[f32],
    alpha: Option<&[f32]>,
    max_long_edge: u32,
) -> (u32, u32, Vec<f32>, Option<Vec<f32>>) {
    let long = w.max(h);
    if long <= max_long_edge || max_long_edge == 0 {
        return (w, h, rgb.to_vec(), alpha.map(|a| a.to_vec()));
    }
    let scale = max_long_edge as f64 / long as f64;
    let out_w = ((w as f64 * scale).round() as usize).max(1);
    let out_h = ((h as f64 * scale).round() as usize).max(1);
    let sw = w as usize;
    let sh = h as usize;
    let step_x = sw as f64 / out_w as f64;
    let step_y = sh as f64 / out_h as f64;

    let mut out_rgb = vec![0.0_f32; out_w * out_h * 3];
    out_rgb
        .par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(oy, row)| {
            let y0 = (oy as f64 * step_y).floor() as usize;
            let y1 = (((oy + 1) as f64 * step_y).ceil() as usize).min(sh).max(y0 + 1);
            for ox in 0..out_w {
                let x0 = (ox as f64 * step_x).floor() as usize;
                let x1 = (((ox + 1) as f64 * step_x).ceil() as usize).min(sw).max(x0 + 1);
                let mut sr = 0.0_f32;
                let mut sg = 0.0_f32;
                let mut sb = 0.0_f32;
                let mut count = 0.0_f32;
                for sy in y0..y1 {
                    let base = sy * sw;
                    for sx in x0..x1 {
                        let i = (base + sx) * 3;
                        sr += rgb[i];
                        sg += rgb[i + 1];
                        sb += rgb[i + 2];
                        count += 1.0;
                    }
                }
                let inv = 1.0 / count.max(1.0);
                row[ox * 3] = sr * inv;
                row[ox * 3 + 1] = sg * inv;
                row[ox * 3 + 2] = sb * inv;
            }
        });

    let out_alpha = alpha.map(|src_a| {
        let mut dst_a = vec![1.0_f32; out_w * out_h];
        dst_a
            .par_chunks_mut(out_w)
            .enumerate()
            .for_each(|(oy, row)| {
                let y0 = (oy as f64 * step_y).floor() as usize;
                let y1 = (((oy + 1) as f64 * step_y).ceil() as usize).min(sh).max(y0 + 1);
                for ox in 0..out_w {
                    let x0 = (ox as f64 * step_x).floor() as usize;
                    let x1 = (((ox + 1) as f64 * step_x).ceil() as usize).min(sw).max(x0 + 1);
                    let mut sa = 0.0_f32;
                    let mut count = 0.0_f32;
                    for sy in y0..y1 {
                        let base = sy * sw;
                        for sx in x0..x1 {
                            sa += src_a[base + sx];
                            count += 1.0;
                        }
                    }
                    row[ox] = sa / count.max(1.0);
                }
            });
        dst_a
    });

    (out_w as u32, out_h as u32, out_rgb, out_alpha)
}

/// Exact invertible affine mapper between post-geometry viewport coordinates `[0,1]^2`
/// and EXIF-oriented base photo coordinates `[0,1]^2`.
/// Matches `apply_geometry` mathematically so masks stay pixel-locked under any 90° rotation,
/// straighten angle (-45°..+45°), or crop rectangle!
#[derive(Debug, Clone, Copy)]
pub struct ViewportPhotoMapper {
    pub base_w: f64,
    pub base_h: f64,
    steps: u8,
    cos_neg: f64,
    sin_neg: f64,
    cos_pos: f64,
    sin_pos: f64,
    cx: f64,
    cy: f64,
    crop_x0: f64,
    crop_y0: f64,
    out_w: f64,
    out_h: f64,
    pub is_identity: bool,
}

impl ViewportPhotoMapper {
    pub fn new(base_w: u32, base_h: u32, geom: &GeometrySettings) -> Self {
        let bw = base_w.max(1) as f64;
        let bh = base_h.max(1) as f64;
        let steps = geom.rotate_90_steps % 4;
        let angle = geom.straighten_deg;
        let win = resolve_crop_window(base_w, base_h, geom);
        let rw = win.rot_w as f64;
        let rh = win.rot_h as f64;
        let crop_x0 = win.x0 as f64;
        let crop_y0 = win.y0 as f64;
        let out_w = win.out_w as f64;
        let out_h = win.out_h as f64;

        let rad_neg = (-angle).to_radians() as f64;
        let rad_pos = angle.to_radians() as f64;

        let is_identity = steps == 0
            && angle.abs() < 1e-4
            && crop_x0 == 0.0
            && crop_y0 == 0.0
            && (out_w - rw).abs() < 0.5
            && (out_h - rh).abs() < 0.5;

        Self {
            base_w: bw,
            base_h: bh,
            steps,
            cos_neg: rad_neg.cos(),
            sin_neg: rad_neg.sin(),
            cos_pos: rad_pos.cos(),
            sin_pos: rad_pos.sin(),
            cx: (rw - 1.0) * 0.5,
            cy: (rh - 1.0) * 0.5,
            crop_x0,
            crop_y0,
            out_w,
            out_h,
            is_identity,
        }
    }

    /// Maps normalized viewport `(u, v)` -> normalized EXIF-oriented base photo `(pu, pv)`.
    #[inline]
    pub fn viewport_to_photo(&self, u: f32, v: f32) -> (f32, f32) {
        if self.is_identity {
            return (u, v);
        }
        let vx = self.crop_x0 + (u as f64) * (self.out_w - 1.0).max(1.0);
        let vy = self.crop_y0 + (v as f64) * (self.out_h - 1.0).max(1.0);
        let dx = vx - self.cx;
        let dy = vy - self.cy;
        // Exact inverse straighten used by `apply_geometry`
        let rx = dx * self.cos_neg - dy * self.sin_neg + self.cx;
        let ry = dx * self.sin_neg + dy * self.cos_neg + self.cy;
        // Undo `rotate_90_cw(steps)`
        let (px, py) = match self.steps {
            1 => (ry, (self.base_h - 1.0) - rx),
            2 => ((self.base_w - 1.0) - rx, (self.base_h - 1.0) - ry),
            3 => ((self.base_w - 1.0) - ry, rx),
            _ => (rx, ry),
        };
        let pu = px / (self.base_w - 1.0).max(1.0);
        let pv = py / (self.base_h - 1.0).max(1.0);
        (pu as f32, pv as f32)
    }

    /// Maps normalized EXIF-oriented base photo `(pu, pv)` -> normalized viewport `(u, v)`.
    #[inline]
    pub fn photo_to_viewport(&self, pu: f32, pv: f32) -> (f32, f32) {
        if self.is_identity {
            return (pu, pv);
        }
        let px = (pu as f64) * (self.base_w - 1.0).max(1.0);
        let py = (pv as f64) * (self.base_h - 1.0).max(1.0);
        let (rx, ry) = match self.steps {
            1 => ((self.base_h - 1.0) - py, px),
            2 => ((self.base_w - 1.0) - px, (self.base_h - 1.0) - py),
            3 => (py, (self.base_w - 1.0) - px),
            _ => (px, py),
        };
        let dx = rx - self.cx;
        let dy = ry - self.cy;
        let vx = dx * self.cos_pos - dy * self.sin_pos + self.cx;
        let vy = dx * self.sin_pos + dy * self.cos_pos + self.cy;
        let u = (vx - self.crop_x0) / (self.out_w - 1.0).max(1.0);
        let v = (vy - self.crop_y0) / (self.out_h - 1.0).max(1.0);
        (u as f32, v as f32)
    }
}
