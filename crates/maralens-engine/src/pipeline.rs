use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::camera_profiles::{CameraMakeArchetype, CameraProfileParams, DetectedColorSpace};
use crate::color::{
    convert_linear_srgb_to_output_rgb_f32, linear_to_srgb_clamped, linear_to_srgb_extended,
    srgb_to_linear, wb_multipliers, OutputColorProfile,
};
use crate::decode::LinearImage;
use crate::masks::{apply_mask_local_pixel, MaskLocalParams};
use crate::recipe::{ColorGradingWheel, CurvePoint, Recipe};

pub use crate::geometry::{
    apply_exif_orientation, apply_geometry, downscale_linear, ViewportPhotoMapper,
};
pub use crate::masks::{evaluate_mask_alpha, evaluate_mask_alpha_for_viewport};

/// 4096-entry linear [0,1] -> sRGB u8 lookup table (eliminates millions of `powf` calls per frame!).
static LINEAR_TO_SRGB_U8_LUT: OnceLock<[u8; 4097]> = OnceLock::new();
/// 4096-entry linear [0,1] -> sRGB f32 lookup table for sub-millisecond HSL, curves & grading.
static LINEAR_TO_SRGB_F32_LUT: OnceLock<[f32; 4097]> = OnceLock::new();
/// 4096-entry sRGB [0,1] -> linear f32 lookup table.
static SRGB_TO_LINEAR_F32_LUT: OnceLock<[f32; 4097]> = OnceLock::new();

#[inline]
fn srgb_u8_lut() -> &'static [u8; 4097] {
    LINEAR_TO_SRGB_U8_LUT.get_or_init(|| {
        let mut lut = [0u8; 4097];
        for (i, slot) in lut.iter_mut().enumerate() {
            let lin = i as f32 / 4096.0;
            *slot = (linear_to_srgb_clamped(lin) * 255.0).round() as u8;
        }
        lut
    })
}

#[inline]
pub(crate) fn linear_to_srgb_f32_lut() -> &'static [f32; 4097] {
    LINEAR_TO_SRGB_F32_LUT.get_or_init(|| {
        let mut lut = [0.0_f32; 4097];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = linear_to_srgb_clamped(i as f32 / 4096.0);
        }
        lut
    })
}

#[inline]
fn srgb_to_linear_f32_lut() -> &'static [f32; 4097] {
    SRGB_TO_LINEAR_F32_LUT.get_or_init(|| {
        let mut lut = [0.0_f32; 4097];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = srgb_to_linear(i as f32 / 4096.0);
        }
        lut
    })
}

#[inline]
pub(crate) fn fast_linear_to_srgb_f32(v: f32, lut: &[f32; 4097]) -> f32 {
    if v < 0.0 {
        return -fast_linear_to_srgb_f32(-v, lut);
    }
    if v <= 0.0031308 {
        return v * 12.92;
    }
    if v >= 1.0 {
        return linear_to_srgb_extended(v);
    }
    let pos = v * 4096.0;
    let idx = pos as usize;
    let frac = pos - idx as f32;
    let a = lut[idx];
    let b = lut[idx + 1];
    a + (b - a) * frac
}

#[inline]
fn fast_srgb_to_linear_f32(v: f32, lut: &[f32; 4097]) -> f32 {
    if v < 0.0 {
        return -fast_srgb_to_linear_f32(-v, lut);
    }
    if v <= 0.04045 {
        return v / 12.92;
    }
    if v >= 1.0 {
        return srgb_to_linear(v);
    }
    let pos = v * 4096.0;
    let idx = pos as usize;
    let frac = pos - idx as f32;
    let a = lut[idx];
    let b = lut[idx + 1];
    a + (b - a) * frac
}

#[inline]
fn fast_linear_to_srgb_u8(v: f32, lut: &[u8; 4097]) -> u8 {
    if v <= 0.0 {
        return 0;
    }
    if v >= 1.0 {
        return 255;
    }
    let idx = (v * 4096.0 + 0.5) as usize;
    lut[idx.min(4096)]
}

/// 256-bin RGB histogram + clipping diagnostics (RF19).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistogramData {
    pub red: Vec<u32>,
    pub green: Vec<u32>,
    pub blue: Vec<u32>,
    pub luma: Vec<u32>,
    pub total_pixels: u64,
    pub shadow_clipped_pixels: u64,
    pub highlight_clipped_pixels: u64,
    pub is_reduced_view: bool,
}

/// Rendered output buffer (RGBA8 for viewport/PNG).
#[derive(Debug, Clone)]
pub struct RenderedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub histogram: HistogramData,
    pub used_gpu: bool,
    pub elapsed_ms: f64,
}

/// Full-precision processed linear result before output quantization (shared by preview & export!).
#[derive(Debug, Clone)]
pub struct ProcessedLinear {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<f32>,
    pub alpha: Option<Vec<f32>>,
    /// Optional mask overlay alpha [0..1] for Lightroom Rubylith red mask visualization in viewport.
    pub overlay_alpha: Option<Vec<f32>>,
}

/// Options controlling preview scaling, ICC output, photo-space mask anchoring, and Rubylith overlay.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// If Some(max_dim), downscales linearly before detail/output for fast interactive viewport rendering.
    pub max_long_edge: Option<u32>,
    /// Optional monitor ICC profile bytes for display transform (RF15).
    pub target_icc: Option<Vec<u8>>,
    /// Output profile when `target_icc` is None.
    pub output_profile: OutputColorProfile,
    /// Whether this render represents a reduced-resolution preview (reported in HistogramData per RF19).
    pub is_reduced_view: bool,
    /// Optional tile size for tiled detail processing (default 512 with halo margin = filter radius).
    pub tile_size: Option<u32>,
    /// Optional MaskLayer ID to visualize with translucent Lightroom Rubylith red overlay.
    pub overlay_mask_id: Option<String>,
    /// Dimensions (width, height) of the EXIF-oriented base photo BEFORE manual rotation/straighten/crop.
    /// Used so photo-space masks rotate and crop in exact pixel lockstep with the photograph!
    pub base_photo_dims: Option<(u32, u32)>,
    /// Detected camera/phone manufacturer archetype (used when `recipe.camera_profile == Auto`).
    pub camera_archetype: CameraMakeArchetype,
    /// Detected source color gamut (Display P3, Adobe RGB, RAW, sRGB, HDR).
    pub detected_color_space: DetectedColorSpace,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            max_long_edge: None,
            target_icc: None,
            output_profile: OutputColorProfile::Srgb,
            is_reduced_view: false,
            tile_size: Some(512),
            overlay_mask_id: None,
            base_photo_dims: None,
            camera_archetype: CameraMakeArchetype::Generic,
            detected_color_space: DetectedColorSpace::Srgb,
        }
    }
}

/// Deterministic Monotone Cubic Fritsch-Carlson Hermite spline evaluator (RF22, RF23, interpolator v1).
pub struct CurveLut {
    table: [f32; 1025],
    is_identity: bool,
}

impl CurveLut {
    pub fn from_points(points: &[CurvePoint]) -> Self {
        if points.len() == 2
            && (points[0].x - 0.0).abs() < 1e-6
            && (points[0].y - 0.0).abs() < 1e-6
            && (points[1].x - 1.0).abs() < 1e-6
            && (points[1].y - 1.0).abs() < 1e-6
        {
            let mut table = [0.0_f32; 1025];
            for (i, slot) in table.iter_mut().enumerate() {
                *slot = i as f32 / 1024.0;
            }
            return Self {
                table,
                is_identity: true,
            };
        }

        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a.x.total_cmp(&b.x));
        let n = pts.len();
        let mut h = vec![0.0_f64; n.saturating_sub(1)];
        let mut delta = vec![0.0_f64; n.saturating_sub(1)];
        for i in 0..n - 1 {
            h[i] = ((pts[i + 1].x - pts[i].x) as f64).max(1e-6);
            delta[i] = (pts[i + 1].y - pts[i].y) as f64 / h[i];
        }

        let mut m = vec![0.0_f64; n];
        if n == 2 {
            m[0] = delta[0];
            m[1] = delta[0];
        } else {
            m[0] = delta[0];
            m[n - 1] = delta[n - 2];
            for i in 1..n - 1 {
                if delta[i - 1] * delta[i] <= 0.0 {
                    m[i] = 0.0;
                } else {
                    let w1 = 2.0 * h[i] + h[i - 1];
                    let w2 = h[i] + 2.0 * h[i - 1];
                    m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
                }
            }
            for i in 0..n - 1 {
                if delta[i].abs() < 1e-12 {
                    m[i] = 0.0;
                    m[i + 1] = 0.0;
                } else {
                    let a = m[i] / delta[i];
                    let b = m[i + 1] / delta[i];
                    let s = a * a + b * b;
                    if s > 9.0 {
                        let tau = 3.0 / s.sqrt();
                        m[i] = tau * a * delta[i];
                        m[i + 1] = tau * b * delta[i];
                    }
                }
            }
        }

        let mut table = [0.0_f32; 1025];
        for (idx, slot) in table.iter_mut().enumerate() {
            let x = idx as f64 / 1024.0;
            let y = if x <= pts[0].x as f64 {
                pts[0].y as f64
            } else if x >= pts[n - 1].x as f64 {
                pts[n - 1].y as f64
            } else {
                let mut seg = 0;
                for i in 0..n - 1 {
                    if x >= pts[i].x as f64 && x <= pts[i + 1].x as f64 {
                        seg = i;
                        break;
                    }
                }
                let t = (x - pts[seg].x as f64) / h[seg];
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                h00 * pts[seg].y as f64
                    + h10 * h[seg] * m[seg]
                    + h01 * pts[seg + 1].y as f64
                    + h11 * h[seg] * m[seg + 1]
            };
            *slot = y.clamp(0.0, 1.0) as f32;
        }

        Self {
            table,
            is_identity: false,
        }
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        if self.is_identity {
            return x;
        }
        if x <= 0.0 {
            return self.table[0];
        }
        if x >= 1.0 {
            let top = self.table[1024];
            return if (top - 1.0).abs() < 1e-4 {
                top + (x - 1.0)
            } else {
                top
            };
        }
        let pos = x * 1024.0;
        let idx = pos as usize;
        let frac = pos - idx as f32;
        let a = self.table[idx];
        let b = self.table[(idx + 1).min(1024)];
        a + (b - a) * frac
    }

    pub fn eval_256_ramp(&self) -> [u8; 256] {
        let mut ramp = [0u8; 256];
        for i in 0..256 {
            let y = self.eval(i as f32 / 255.0).clamp(0.0, 1.0);
            ramp[i] = (y * 255.0).round() as u8;
        }
        ramp
    }
}

/// Helper: converts RGB [0,1] -> HSV (H in [0, 360), S in [0, 1], V in [0, inf)).
#[inline]
fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let s = if max_c > 1e-6 { (delta / max_c).clamp(0.0, 1.0) } else { 0.0 };
    let h = if delta <= 1e-6 {
        0.0
    } else if (max_c - r).abs() < 1e-7 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max_c - g).abs() < 1e-7 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    (h.rem_euclid(360.0), s, max_c)
}

#[inline]
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(360.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0).rem_euclid(2.0) - 1.0).abs());
    let m = v - c;
    let (rp, gp, bp) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    [rp + m, gp + m, bp + m]
}

/// Frame-constant precomputed pixel parameters (hoisted once outside the parallel pixel loop!).
struct PreparedPixelParams<'a> {
    camera_profile: CameraProfileParams,
    wb_exp_mul: [f32; 3],
    has_calibration: bool,
    cal_gain: [f32; 3],
    has_shadows_tint: bool,
    shadows_tint: f32,
    has_cal_matrix: bool,
    cal_mat: [[f32; 3]; 3],
    has_cal_sat: bool,
    cal_sat: [f32; 3],
    has_contrast: bool,
    contrast_gamma: f32,
    has_tones: bool,
    shadows: f32,
    highlights: f32,
    whites: f32,
    blacks: f32,
    has_dehaze: bool,
    dehaze: f32,
    has_sat_vib: bool,
    saturation: f32,
    vibrance: f32,
    /// Active HSL bands: (center_deg, half_width_deg, hue, sat, lum)
    active_hsl: [(f32, f32, f32, f32, f32); 8],
    active_hsl_len: usize,
    has_color_grading: bool,
    cg_mid: f32,
    cg_sh_lum: f32,
    cg_sh_sat: f32,
    cg_sh_tint: [f32; 3],
    cg_mid_lum: f32,
    cg_mid_sat: f32,
    cg_mid_tint: [f32; 3],
    cg_hi_lum: f32,
    cg_hi_sat: f32,
    cg_hi_tint: [f32; 3],
    has_curves: bool,
    master_lut: &'a CurveLut,
    red_lut: &'a CurveLut,
    green_lut: &'a CurveLut,
    blue_lut: &'a CurveLut,
    lin2srgb: &'static [f32; 4097],
    srgb2lin: &'static [f32; 4097],
}

impl<'a> PreparedPixelParams<'a> {
    fn new(
        recipe: &Recipe,
        camera_archetype: CameraMakeArchetype,
        detected_color_space: DetectedColorSpace,
        wb_mul: [f32; 3],
        exp_mul: f32,
        master_lut: &'a CurveLut,
        red_lut: &'a CurveLut,
        green_lut: &'a CurveLut,
        blue_lut: &'a CurveLut,
    ) -> Self {
        let camera_profile = CameraProfileParams::from_profile(
            recipe.camera_profile,
            camera_archetype,
            detected_color_space,
        );
        let cal = &recipe.calibration;
        let has_calibration = !cal.is_identity();
        let ws = if cal.white_scale.abs() > 1e-5 {
            2.0_f32.powf((cal.white_scale / 100.0) * 0.75)
        } else {
            1.0
        };
        let cal_gain = [
            ws * if cal.red_gain.abs() > 1e-5 {
                2.0_f32.powf((cal.red_gain / 100.0) * 0.85)
            } else {
                1.0
            },
            ws * if cal.green_gain.abs() > 1e-5 {
                2.0_f32.powf((cal.green_gain / 100.0) * 0.85)
            } else {
                1.0
            },
            ws * if cal.blue_gain.abs() > 1e-5 {
                2.0_f32.powf((cal.blue_gain / 100.0) * 0.85)
            } else {
                1.0
            },
        ];
        // Fold WB * Exposure * WhiteScale/RGBGain into ONE single multiply per channel!
        let wb_exp_mul = [
            wb_mul[0] * exp_mul * cal_gain[0],
            wb_mul[1] * exp_mul * cal_gain[1],
            wb_mul[2] * exp_mul * cal_gain[2],
        ];

        let has_cal_matrix = cal.red_hue.abs() > 1e-5
            || cal.green_hue.abs() > 1e-5
            || cal.blue_hue.abs() > 1e-5;
        let cal_mat = if has_cal_matrix {
            let rh = (cal.red_hue / 100.0) * 0.25;
            let gh = (cal.green_hue / 100.0) * 0.25;
            let bh = (cal.blue_hue / 100.0) * 0.25;
            let m00 = 1.0 - rh.abs() * 0.5;
            let m01 = -gh.min(0.0);
            let m02 = bh.max(0.0);
            let r_sum = (m00 + m01 + m02).max(0.2);
            let m10 = rh.max(0.0);
            let m11 = 1.0 - gh.abs() * 0.5;
            let m12 = -bh.min(0.0);
            let g_sum = (m10 + m11 + m12).max(0.2);
            let m20 = -rh.min(0.0);
            let m21 = gh.max(0.0);
            let m22 = 1.0 - bh.abs() * 0.5;
            let b_sum = (m20 + m21 + m22).max(0.2);
            [
                [m00 / r_sum, m01 / r_sum, m02 / r_sum],
                [m10 / g_sum, m11 / g_sum, m12 / g_sum],
                [m20 / b_sum, m21 / b_sum, m22 / b_sum],
            ]
        } else {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        };

        let has_cal_sat = cal.red_saturation.abs() > 1e-5
            || cal.green_saturation.abs() > 1e-5
            || cal.blue_saturation.abs() > 1e-5;

        const CENTERS: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 315.0];
        const HALF_WIDTHS: [f32; 8] = [32.0, 30.0, 42.0, 56.0, 48.0, 48.0, 46.0, 44.0];
        let ranges = recipe.hsl.as_array();
        let mut active_hsl = [(0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32); 8];
        let mut active_hsl_len = 0usize;
        for i in 0..8 {
            if !ranges[i].is_identity() {
                active_hsl[active_hsl_len] = (
                    CENTERS[i],
                    HALF_WIDTHS[i],
                    ranges[i].hue,
                    ranges[i].saturation,
                    ranges[i].luminance,
                );
                active_hsl_len += 1;
            }
        }

        let cg = &recipe.color_grading;
        let has_color_grading = !cg.is_identity();
        let wheel_tint = |w: &ColorGradingWheel| -> [f32; 3] {
            if w.saturation > 1e-4 {
                let t = hsv_to_rgb(w.hue, 1.0, 1.0);
                [t[0] - 0.5, t[1] - 0.5, t[2] - 0.5]
            } else {
                [0.0, 0.0, 0.0]
            }
        };

        Self {
            camera_profile,
            wb_exp_mul,
            has_calibration,
            cal_gain,
            has_shadows_tint: cal.shadows_tint.abs() > 1e-5,
            shadows_tint: cal.shadows_tint,
            has_cal_matrix,
            cal_mat,
            has_cal_sat,
            cal_sat: [cal.red_saturation, cal.green_saturation, cal.blue_saturation],
            has_contrast: recipe.light.contrast.abs() > 1e-5,
            contrast_gamma: 2.0_f32.powf(recipe.light.contrast / 100.0),
            has_tones: recipe.light.shadows.abs() > 1e-5
                || recipe.light.highlights.abs() > 1e-5
                || recipe.light.whites.abs() > 1e-5
                || recipe.light.blacks.abs() > 1e-5,
            shadows: recipe.light.shadows,
            highlights: recipe.light.highlights,
            whites: recipe.light.whites,
            blacks: recipe.light.blacks,
            has_dehaze: recipe.presence.dehaze.abs() > 1e-5,
            dehaze: recipe.presence.dehaze,
            has_sat_vib: recipe.color.saturation.abs() > 1e-5 || recipe.color.vibrance.abs() > 1e-5,
            saturation: recipe.color.saturation,
            vibrance: recipe.color.vibrance,
            active_hsl,
            active_hsl_len,
            has_color_grading,
            cg_mid: (0.5 + (cg.balance / 100.0) * 0.25).clamp(0.2, 0.8),
            cg_sh_lum: cg.shadows.luminance,
            cg_sh_sat: cg.shadows.saturation,
            cg_sh_tint: wheel_tint(&cg.shadows),
            cg_mid_lum: cg.midtones.luminance,
            cg_mid_sat: cg.midtones.saturation,
            cg_mid_tint: wheel_tint(&cg.midtones),
            cg_hi_lum: cg.highlights.luminance,
            cg_hi_sat: cg.highlights.saturation,
            cg_hi_tint: wheel_tint(&cg.highlights),
            has_curves: !master_lut.is_identity
                || !red_lut.is_identity
                || !green_lut.is_identity
                || !blue_lut.is_identity,
            master_lut,
            red_lut,
            green_lut,
            blue_lut,
            lin2srgb: linear_to_srgb_f32_lut(),
            srgb2lin: srgb_to_linear_f32_lut(),
        }
    }
}

/// Fast hoisted per-pixel evaluator using precomputed frame constants and 4096-entry sRGB LUTs.
#[inline(always)]
fn process_pixel_prepared(mut r: f32, mut g: f32, mut b: f32, p: &PreparedPixelParams<'_>) -> [f32; 3] {
    // 0. Camera & Smartphone Color Profile Archetype (Canon / Sony / Apple / Nikon / Fuji / Android)
    if p.camera_profile.active {
        let out = p.camera_profile.apply_pixel(r, g, b);
        r = out[0];
        g = out[1];
        b = out[2];
    }

    // 3 + 4 + 4b-gain: Fused White Balance * Exposure * Calibration White/RGB Scale
    r *= p.wb_exp_mul[0];
    g *= p.wb_exp_mul[1];
    b *= p.wb_exp_mul[2];

    // 4b. Calibration Shadows Tint + Primary Hue Matrix + Primary Saturation
    if p.has_calibration {
        if p.has_shadows_tint {
            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
            let w_sh = 1.0 - smoothstep(0.02, 0.35, fast_linear_to_srgb_f32(luma, p.lin2srgb));
            let shift = (p.shadows_tint / 100.0) * 0.18 * w_sh;
            g *= 1.0 - shift;
            r *= 1.0 + shift * 0.5;
            b *= 1.0 + shift * 0.5;
        }
        if p.has_cal_matrix {
            let nr = r * p.cal_mat[0][0] + g * p.cal_mat[0][1] + b * p.cal_mat[0][2];
            let ng = r * p.cal_mat[1][0] + g * p.cal_mat[1][1] + b * p.cal_mat[1][2];
            let nb = r * p.cal_mat[2][0] + g * p.cal_mat[2][1] + b * p.cal_mat[2][2];
            r = nr;
            g = ng;
            b = nb;
        }
        if p.has_cal_sat {
            let rp = r.max(0.0);
            let gp = g.max(0.0);
            let bp = b.max(0.0);
            let inv_sum = 1.0 / (rp + gp + bp).max(1e-5);
            let sat_delta = (rp * p.cal_sat[0] + gp * p.cal_sat[1] + bp * p.cal_sat[2])
                * inv_sum
                * 0.01;
            if sat_delta.abs() > 1e-5 {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let sf = (1.0 + sat_delta * 0.75).max(0.0);
                r = luma + (r - luma) * sf;
                g = luma + (g - luma) * sf;
                b = luma + (b - luma) * sf;
            }
        }
    }

    // 5. Contrast around mid-gray pivot (0.18 linear) (RF17)
    if p.has_contrast {
        const PIVOT: f32 = 0.18;
        r = apply_pivot_contrast(r, PIVOT, p.contrast_gamma);
        g = apply_pivot_contrast(g, PIVOT, p.contrast_gamma);
        b = apply_pivot_contrast(b, PIVOT, p.contrast_gamma);
    }

    // 6. Shadows, Highlights, Whites, Blacks with neutral center 0 (RF18)
    if p.has_tones {
        let luma_lin = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
        let t = fast_linear_to_srgb_f32(luma_lin, p.lin2srgb).clamp(0.0, 1.5);

        let w_shadows = gaussian_band(t, 0.22, 0.20) * (1.0 - smoothstep(0.45, 0.75, t));
        let w_highlights = gaussian_band(t, 0.78, 0.20) * smoothstep(0.30, 0.60, t);
        let tb = 1.0 - smoothstep(0.0, 0.22, t);
        let w_blacks = tb * tb.sqrt();
        let tw = smoothstep(0.75, 1.0, t);
        let w_whites = tw * tw.sqrt();

        let ev_delta = (p.shadows * 0.016) * w_shadows
            + (p.highlights * 0.014) * w_highlights
            + (p.whites * 0.011) * w_whites
            + (p.blacks * 0.012) * w_blacks;

        let gain = 2.0_f32.powf(ev_delta);
        let black_lift = if p.blacks.abs() > 1e-5 {
            (p.blacks * 0.00015) * w_blacks
        } else {
            0.0
        };
        r = r * gain + black_lift;
        g = g * gain + black_lift;
        b = b * gain + black_lift;
    }

    // 6b. Dehaze
    if p.has_dehaze {
        let d = p.dehaze * 0.01;
        let min_c = r.min(g).min(b).clamp(0.0, 0.8);
        let t_est = (1.0 - 0.65 * min_c * d).clamp(0.35, 1.8);
        let airlight = 0.04 * d;
        let inv_t = 1.0 / t_est;
        r = ((r - airlight) * inv_t).max(0.0);
        g = ((g - airlight) * inv_t).max(0.0);
        b = ((b - airlight) * inv_t).max(0.0);
    }

    // 7. Vibrance & Saturation (RF21)
    if p.has_sat_vib {
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if p.vibrance.abs() > 1e-5 {
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let chroma_sat = if max_c > 1e-5 {
                ((max_c - min_c) / max_c).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let vib_factor = if p.vibrance >= 0.0 {
                1.0 + (p.vibrance * 0.01) * (1.0 - chroma_sat).powf(1.6)
            } else {
                1.0 + (p.vibrance * 0.01) * (0.5 + 0.5 * chroma_sat)
            };
            r = luma + (r - luma) * vib_factor;
            g = luma + (g - luma) * vib_factor;
            b = luma + (b - luma) * vib_factor;
        }
        if p.saturation.abs() > 1e-5 {
            let sat_factor = (1.0 + p.saturation * 0.01).max(0.0);
            r = luma + (r - luma) * sat_factor;
            g = luma + (g - luma) * sat_factor;
            b = luma + (b - luma) * sat_factor;
        }
    }

    // 7b. Fast LUT-accelerated Smooth 8-Band Color Mixer / HSL
    if p.active_hsl_len > 0 {
        let sr = fast_linear_to_srgb_f32(r.max(0.0), p.lin2srgb);
        let sg = fast_linear_to_srgb_f32(g.max(0.0), p.lin2srgb);
        let sb = fast_linear_to_srgb_f32(b.max(0.0), p.lin2srgb);
        let (h, s, v) = rgb_to_hsv(sr, sg, sb);
        if s >= 1e-4 {
            let mut d_hue = 0.0_f32;
            let mut d_sat = 0.0_f32;
            let mut d_lum = 0.0_f32;
            let mut w_total = 0.0_f32;

            for i in 0..p.active_hsl_len {
                let (center, hw, bh, bs, bl) = p.active_hsl[i];
                let mut diff = (h - center).abs();
                if diff > 180.0 {
                    diff = 360.0 - diff;
                }
                if diff < hw {
                    // C1 raised-cosine smoothstep weight (zero trig needed, indistinguishable smoothness!)
                    let u = 1.0 - diff / hw;
                    let w = u * u * (3.0 - 2.0 * u);
                    d_hue += w * bh;
                    d_sat += w * bs;
                    d_lum += w * bl;
                    w_total += w;
                }
            }

            if w_total > 1e-5 {
                let chroma_gate = smoothstep(0.02, 0.14, s);
                let nh = (h + (d_hue * 0.32) * chroma_gate).rem_euclid(360.0);
                let ns = (s * (1.0 + (d_sat * 0.01) * chroma_gate)).clamp(0.0, 1.0);
                let nv = (v * (1.0 + (d_lum * 0.0045) * chroma_gate)).max(0.0);
                let out_srgb = hsv_to_rgb(nh, ns, nv);
                r = fast_srgb_to_linear_f32(out_srgb[0], p.srgb2lin);
                g = fast_srgb_to_linear_f32(out_srgb[1], p.srgb2lin);
                b = fast_srgb_to_linear_f32(out_srgb[2], p.srgb2lin);
            }
        }
    }

    // 7c. Fast 3-Way Color Grading (hoisted tint vectors + LUT luma)
    if p.has_color_grading {
        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
        let t = fast_linear_to_srgb_f32(luma, p.lin2srgb).clamp(0.0, 1.0);
        let w_sh = 1.0 - smoothstep(0.0, p.cg_mid + 0.15, t);
        let w_hi = smoothstep(p.cg_mid - 0.15, 1.0, t);
        let w_mid = (1.0 - w_sh - w_hi).max(0.0);

        let mut apply_w = |lum_v: f32, sat_v: f32, tint: [f32; 3], w: f32| {
            if w <= 1e-4 {
                return;
            }
            if lum_v.abs() > 1e-5 {
                let lg = 2.0_f32.powf((lum_v * 0.0065) * w);
                r *= lg;
                g *= lg;
                b *= lg;
            }
            if sat_v > 1e-4 {
                let strength = (sat_v * 0.0035) * w;
                let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.01);
                let ls = lum * strength;
                r = (r + tint[0] * ls).max(0.0);
                g = (g + tint[1] * ls).max(0.0);
                b = (b + tint[2] * ls).max(0.0);
            }
        };
        apply_w(p.cg_sh_lum, p.cg_sh_sat, p.cg_sh_tint, w_sh);
        apply_w(p.cg_mid_lum, p.cg_mid_sat, p.cg_mid_tint, w_mid);
        apply_w(p.cg_hi_lum, p.cg_hi_sat, p.cg_hi_tint, w_hi);
    }

    // 8. Tone Curves (Master + R/G/B) using fast LUTs (RF22, RF23)
    if p.has_curves {
        let sr = p
            .master_lut
            .eval(p.red_lut.eval(fast_linear_to_srgb_f32(r, p.lin2srgb)));
        let sg = p
            .master_lut
            .eval(p.green_lut.eval(fast_linear_to_srgb_f32(g, p.lin2srgb)));
        let sb = p
            .master_lut
            .eval(p.blue_lut.eval(fast_linear_to_srgb_f32(b, p.lin2srgb)));
        r = fast_srgb_to_linear_f32(sr, p.srgb2lin);
        g = fast_srgb_to_linear_f32(sg, p.srgb2lin);
        b = fast_srgb_to_linear_f32(sb, p.srgb2lin);
    }

    let _ = p.cal_gain; // kept for clarity
    [r, g, b]
}

/// Evaluates the complete per-pixel global tonal + color pipeline deterministically on a single pixel.
#[inline]
pub fn process_pixel_linear(
    r: f32,
    g: f32,
    b: f32,
    recipe: &Recipe,
    wb_mul: [f32; 3],
    exp_mul: f32,
    master_lut: &CurveLut,
    red_lut: &CurveLut,
    green_lut: &CurveLut,
    blue_lut: &CurveLut,
) -> [f32; 3] {
    let params = PreparedPixelParams::new(
        recipe,
        CameraMakeArchetype::Generic,
        DetectedColorSpace::Srgb,
        wb_mul,
        exp_mul,
        master_lut,
        red_lut,
        green_lut,
        blue_lut,
    );
    process_pixel_prepared(r, g, b, &params)
}

#[inline]
pub(crate) fn apply_pivot_contrast(v: f32, pivot: f32, gamma: f32) -> f32 {
    if v <= 0.0 {
        return v;
    }
    pivot * (v / pivot).powf(gamma)
}

#[inline]
pub(crate) fn gaussian_band(x: f32, center: f32, width: f32) -> f32 {
    let d = (x - center) / width;
    (-0.5 * d * d).exp()
}

#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Applies Clarity (local midtone contrast via fast separable Gaussian unsharp pass).
fn apply_clarity(w: usize, h: usize, rgb: &mut [f32], clarity: f32) {
    if clarity.abs() <= 1e-5 || w < 4 || h < 4 {
        return;
    }
    let strength = (clarity / 100.0) * 0.65;
    let radius: isize = 5;
    let sigma = 2.8_f32;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut ksum = 0.0_f32;
    for d in -radius..=radius {
        let v = (-(d * d) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        ksum += v;
    }
    for k in &mut kernel {
        *k /= ksum;
    }

    // Blur luminance channel only (3x faster and prevents color fringing!)
    let mut luma = vec![0.0_f32; w * h];
    luma.par_iter_mut().enumerate().for_each(|(i, slot)| {
        *slot = (0.2126 * rgb[i * 3] + 0.7152 * rgb[i * 3 + 1] + 0.0722 * rgb[i * 3 + 2]).max(0.0);
    });

    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, d) in (-radius..=radius).enumerate() {
                let sx = (x as isize + d).clamp(0, w as isize - 1) as usize;
                acc += luma[base + sx] * kernel[ki];
            }
            row[x] = acc;
        }
    });

    let mut blurred = vec![0.0_f32; w * h];
    blurred.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, d) in (-radius..=radius).enumerate() {
                let sy = (y as isize + d).clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x] * kernel[ki];
            }
            row[x] = acc;
        }
    });

    rgb.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
        let l = luma[i];
        if l <= 1e-5 {
            return;
        }
        let mid_w = 4.0 * linear_to_srgb_clamped(l) * (1.0 - linear_to_srgb_clamped(l));
        let detail = (l - blurred[i]) * strength * mid_w;
        let ratio = ((l + detail) / l).clamp(0.25, 2.5);
        px[0] *= ratio;
        px[1] *= ratio;
        px[2] *= ratio;
    });
}

/// Applies Noise Reduction and Sharpening using optional tile-based processing with a halo margin
/// equal to the filter radius, discarding margins upon assembly so tile seams never appear (Page 9, RF27, CP05).
pub fn apply_detail_filters(
    width: u32,
    height: u32,
    rgb: &[f32],
    noise_reduction: f32,
    sharpening: f32,
    sharpening_radius: f32,
    tile_size: Option<u32>,
) -> Vec<f32> {
    if noise_reduction <= 1e-5 && sharpening <= 1e-5 {
        return rgb.to_vec();
    }

    let w = width as usize;
    let h = height as usize;
    let nr_radius: usize = if noise_reduction > 1e-5 { 2 } else { 0 };
    let sharp_radius: usize = if sharpening > 1e-5 {
        sharpening_radius.ceil().clamp(1.0, 4.0) as usize
    } else {
        0
    };
    let halo = nr_radius + sharp_radius;

    let Some(ts) = tile_size.map(|v| v as usize).filter(|&v| v > 0 && (w > v || h > v)) else {
        return apply_detail_region(w, h, rgb, noise_reduction, sharpening, sharpening_radius);
    };

    let mut out = vec![0.0_f32; w * h * 3];
    let tiles_x = w.div_ceil(ts);
    let tiles_y = h.div_ceil(ts);
    let tile_coords: Vec<(usize, usize)> = (0..tiles_y)
        .flat_map(|ty| (0..tiles_x).map(move |tx| (tx, ty)))
        .collect();

    let tile_results: Vec<(usize, usize, usize, usize, Vec<f32>)> = tile_coords
        .into_par_iter()
        .map(|(tx, ty)| {
            let x0 = tx * ts;
            let y0 = ty * ts;
            let x1 = (x0 + ts).min(w);
            let y1 = (y0 + ts).min(h);

            let ex0 = x0.saturating_sub(halo);
            let ey0 = y0.saturating_sub(halo);
            let ex1 = (x1 + halo).min(w);
            let ey1 = (y1 + halo).min(h);
            let ew = ex1 - ex0;
            let eh = ey1 - ey0;

            let mut patch = vec![0.0_f32; ew * eh * 3];
            for py in 0..eh {
                let src_start = ((ey0 + py) * w + ex0) * 3;
                let dst_start = py * ew * 3;
                patch[dst_start..dst_start + ew * 3]
                    .copy_from_slice(&rgb[src_start..src_start + ew * 3]);
            }

            let filtered = apply_detail_region(
                ew,
                eh,
                &patch,
                noise_reduction,
                sharpening,
                sharpening_radius,
            );

            let cw = x1 - x0;
            let ch = y1 - y0;
            let off_x = x0 - ex0;
            let off_y = y0 - ey0;
            let mut inner = vec![0.0_f32; cw * ch * 3];
            for cy in 0..ch {
                let src_start = ((off_y + cy) * ew + off_x) * 3;
                let dst_start = cy * cw * 3;
                inner[dst_start..dst_start + cw * 3]
                    .copy_from_slice(&filtered[src_start..src_start + cw * 3]);
            }
            (x0, y0, cw, ch, inner)
        })
        .collect();

    for (x0, y0, cw, ch, inner) in tile_results {
        for cy in 0..ch {
            let src_start = cy * cw * 3;
            let dst_start = ((y0 + cy) * w + x0) * 3;
            out[dst_start..dst_start + cw * 3]
                .copy_from_slice(&inner[src_start..src_start + cw * 3]);
        }
    }

    out
}

fn apply_detail_region(
    w: usize,
    h: usize,
    rgb: &[f32],
    noise_reduction: f32,
    sharpening: f32,
    sharpening_radius: f32,
) -> Vec<f32> {
    let after_nr = if noise_reduction > 1e-5 {
        let strength = (noise_reduction / 100.0).clamp(0.0, 1.0);
        let sigma_range = 0.03 + 0.14 * strength;
        let inv_2_sigma_r2 = 1.0 / (2.0 * sigma_range * sigma_range);
        let inv_2_sigma_s2 = 1.0 / (2.0 * 1.4_f32 * 1.4_f32);
        let radius: isize = 2;

        let mut dst = vec![0.0_f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let ci = (y * w + x) * 3;
                let cr = rgb[ci];
                let cg = rgb[ci + 1];
                let cb = rgb[ci + 2];
                let cl = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

                let mut sum_r = 0.0_f32;
                let mut sum_g = 0.0_f32;
                let mut sum_b = 0.0_f32;
                let mut w_sum = 0.0_f32;

                for dy in -radius..=radius {
                    let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                    for dx in -radius..=radius {
                        let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                        let si = (sy * w + sx) * 3;
                        let nr = rgb[si];
                        let ng = rgb[si + 1];
                        let nb = rgb[si + 2];
                        let nl = 0.2126 * nr + 0.7152 * ng + 0.0722 * nb;

                        let dist2 = (dx * dx + dy * dy) as f32;
                        let dl = nl - cl;
                        let weight = (-dist2 * inv_2_sigma_s2 - dl * dl * inv_2_sigma_r2).exp();
                        sum_r += nr * weight;
                        sum_g += ng * weight;
                        sum_b += nb * weight;
                        w_sum += weight;
                    }
                }

                let inv_w = 1.0 / w_sum.max(1e-6);
                let fr = sum_r * inv_w;
                let fg = sum_g * inv_w;
                let fb = sum_b * inv_w;

                dst[ci] = cr + (fr - cr) * strength;
                dst[ci + 1] = cg + (fg - cg) * strength;
                dst[ci + 2] = cb + (fb - cb) * strength;
            }
        }
        dst
    } else {
        rgb.to_vec()
    };

    if sharpening <= 1e-5 {
        return after_nr;
    }

    let amount = (sharpening / 100.0) * 1.5;
    let r_int = sharpening_radius.ceil().clamp(1.0, 4.0) as isize;
    let sigma = sharpening_radius.clamp(0.5, 3.0);
    let mut kernel = Vec::with_capacity((2 * r_int + 1) as usize);
    let mut k_sum = 0.0_f32;
    for d in -r_int..=r_int {
        let v = (-(d * d) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        k_sum += v;
    }
    for k in &mut kernel {
        *k /= k_sum;
    }

    let mut tmp = vec![0.0_f32; w * h * 3];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sr = 0.0_f32;
            let mut sg = 0.0_f32;
            let mut sb = 0.0_f32;
            for (ki, d) in (-r_int..=r_int).enumerate() {
                let sx = (x as isize + d).clamp(0, (w - 1) as isize) as usize;
                let si = (row + sx) * 3;
                let kw = kernel[ki];
                sr += after_nr[si] * kw;
                sg += after_nr[si + 1] * kw;
                sb += after_nr[si + 2] * kw;
            }
            let di = (row + x) * 3;
            tmp[di] = sr;
            tmp[di + 1] = sg;
            tmp[di + 2] = sb;
        }
    }

    let mut out = vec![0.0_f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut br = 0.0_f32;
            let mut bg = 0.0_f32;
            let mut bb = 0.0_f32;
            for (ki, d) in (-r_int..=r_int).enumerate() {
                let sy = (y as isize + d).clamp(0, (h - 1) as isize) as usize;
                let si = (sy * w + x) * 3;
                let kw = kernel[ki];
                br += tmp[si] * kw;
                bg += tmp[si + 1] * kw;
                bb += tmp[si + 2] * kw;
            }
            let idx = (y * w + x) * 3;
            out[idx] = after_nr[idx] + (after_nr[idx] - br) * amount;
            out[idx + 1] = after_nr[idx + 1] + (after_nr[idx + 1] - bg) * amount;
            out[idx + 2] = after_nr[idx + 2] + (after_nr[idx + 2] - bb) * amount;
        }
    }

    out
}

/// Processes an ALREADY oriented, geometry-applied, and resolution-ready linear buffer!
/// Eliminates redundant 20 MP clones and downscales on every interactive slider drag (20x speedup!).
pub fn process_prepared_linear_cpu_full(
    w: u32,
    h: u32,
    src_rgb: &[f32],
    src_alpha: Option<&[f32]>,
    recipe: &Recipe,
    tile_size: Option<u32>,
    overlay_mask_id: Option<&str>,
    base_photo_dims: Option<(u32, u32)>,
    camera_archetype: CameraMakeArchetype,
    detected_color_space: DetectedColorSpace,
) -> ProcessedLinear {
    let mut rgb = src_rgb.to_vec();
    let wb_mul = wb_multipliers(recipe.white_balance.temperature, recipe.white_balance.tint);
    let exp_mul = 2.0_f32.powf(recipe.light.exposure);
    let master_lut = CurveLut::from_points(&recipe.curves.master);
    let red_lut = CurveLut::from_points(&recipe.curves.red);
    let green_lut = CurveLut::from_points(&recipe.curves.green);
    let blue_lut = CurveLut::from_points(&recipe.curves.blue);

    // Parallel global Camera Profile + tonal + color + HSL + Calibration + Color Grading + Curves pass
    let prepared = PreparedPixelParams::new(
        recipe,
        camera_archetype,
        detected_color_space,
        wb_mul,
        exp_mul,
        &master_lut,
        &red_lut,
        &green_lut,
        &blue_lut,
    );
    rgb.par_chunks_mut(3 * 1024).for_each(|block| {
        for px in block.chunks_exact_mut(3) {
            let out = process_pixel_prepared(px[0], px[1], px[2], &prepared);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    });

    // Global Clarity (local midtone contrast)
    if recipe.presence.clarity.abs() > 1e-5 {
        apply_clarity(w as usize, h as usize, &mut rgb, recipe.presence.clarity);
    }

    // Non-destructive Lightroom Masks (F02: strictly untouched when alpha == 0.0!)
    // Photo-space masks rotate/straighten/crop in exact lockstep + LRU-cached alpha!
    let mut overlay_alpha: Option<Vec<f32>> = None;
    for layer in &recipe.masks {
        let want_overlay = overlay_mask_id == Some(layer.id.as_str());
        let needs_apply = layer.enabled && layer.opacity > 1e-4 && !layer.adjustments.is_identity();
        if !want_overlay && !needs_apply {
            continue;
        }

        let mask_a = evaluate_mask_alpha_for_viewport(
            layer,
            w as usize,
            h as usize,
            &rgb,
            &recipe.geometry,
            base_photo_dims,
        );
        if needs_apply {
            let adj = &layer.adjustments;
            let mask_params = MaskLocalParams::new(adj);
            rgb.par_chunks_mut(3 * 1024)
                .enumerate()
                .for_each(|(chunk_idx, block)| {
                    let base_px = chunk_idx * 1024;
                    for (local_i, px) in block.chunks_exact_mut(3).enumerate() {
                        let a = mask_a[base_px + local_i];
                        if a <= 0.0 {
                            // F02 Guarantee: pixels outside the mask remain bit-for-bit identical!
                            continue;
                        }
                        let local = apply_mask_local_pixel(px[0], px[1], px[2], &mask_params);
                        if a >= 1.0 {
                            px[0] = local[0];
                            px[1] = local[1];
                            px[2] = local[2];
                        } else {
                            px[0] += (local[0] - px[0]) * a;
                            px[1] += (local[1] - px[1]) * a;
                            px[2] += (local[2] - px[2]) * a;
                        }
                    }
                });

            if adj.clarity.abs() > 1e-5 {
                let mut copy = rgb.clone();
                apply_clarity(w as usize, h as usize, &mut copy, adj.clarity);
                rgb.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                    let a = mask_a[i];
                    if a > 0.0 {
                        px[0] += (copy[i * 3] - px[0]) * a;
                        px[1] += (copy[i * 3 + 1] - px[1]) * a;
                        px[2] += (copy[i * 3 + 2] - px[2]) * a;
                    }
                });
            }
        }
        if want_overlay {
            overlay_alpha = Some((*mask_a).clone());
        }
    }

    let final_rgb = if recipe.detail.noise_reduction > 1e-5 || recipe.detail.sharpening > 1e-5 {
        apply_detail_filters(
            w,
            h,
            &rgb,
            recipe.detail.noise_reduction,
            recipe.detail.sharpening,
            recipe.detail.sharpening_radius,
            tile_size,
        )
    } else {
        rgb
    };

    ProcessedLinear {
        width: w,
        height: h,
        rgb: final_rgb,
        alpha: src_alpha.map(|a| a.to_vec()),
        overlay_alpha,
    }
}

pub fn process_prepared_linear_cpu_with_dims(
    w: u32,
    h: u32,
    src_rgb: &[f32],
    src_alpha: Option<&[f32]>,
    recipe: &Recipe,
    tile_size: Option<u32>,
    overlay_mask_id: Option<&str>,
    base_photo_dims: Option<(u32, u32)>,
) -> ProcessedLinear {
    process_prepared_linear_cpu_full(
        w,
        h,
        src_rgb,
        src_alpha,
        recipe,
        tile_size,
        overlay_mask_id,
        base_photo_dims,
        CameraMakeArchetype::Generic,
        DetectedColorSpace::Srgb,
    )
}

pub fn process_prepared_linear_cpu(
    w: u32,
    h: u32,
    src_rgb: &[f32],
    src_alpha: Option<&[f32]>,
    recipe: &Recipe,
    tile_size: Option<u32>,
    overlay_mask_id: Option<&str>,
) -> ProcessedLinear {
    process_prepared_linear_cpu_with_dims(
        w,
        h,
        src_rgb,
        src_alpha,
        recipe,
        tile_size,
        overlay_mask_id,
        None,
    )
}

/// Executes the full deterministic CPU linear pipeline (shared identically by preview & export!).
pub fn process_linear_cpu(
    source: &LinearImage,
    recipe: &Recipe,
    max_long_edge: Option<u32>,
    tile_size: Option<u32>,
) -> ProcessedLinear {
    let oriented = apply_exif_orientation(source);
    let base_dims = Some((oriented.width, oriented.height));
    let (gw, gh, g_rgb, g_alpha) = apply_geometry(&oriented, &recipe.geometry);

    let (w, h, rgb, alpha) = match max_long_edge {
        Some(limit) => downscale_linear(gw, gh, &g_rgb, g_alpha.as_deref(), limit),
        None => (gw, gh, g_rgb, g_alpha),
    };

    process_prepared_linear_cpu_full(
        w,
        h,
        &rgb,
        alpha.as_deref(),
        recipe,
        tile_size,
        None,
        base_dims,
        source.metadata.camera_archetype,
        source.metadata.detected_color_space,
    )
}

/// Renders a linear processed image into RGBA8 + exact 256-bin RGB Histogram (RF15, RF19).
/// Uses 4096-entry LUT + parallel Rayon reduction for blazing-fast sRGB output (< 2 ms at 1080p!).
pub fn finalize_rgba8_and_histogram(
    processed: &ProcessedLinear,
    options: &RenderOptions,
    used_gpu: bool,
    elapsed_ms: f64,
) -> RenderedFrame {
    let px_count = (processed.width as usize) * (processed.height as usize);
    let mut rgba8 = vec![255u8; px_count * 4];
    let use_fast_srgb_lut =
        options.target_icc.is_none() && options.output_profile == OutputColorProfile::Srgb;

    let (red_bins, green_bins, blue_bins, luma_bins, shadow_clipped, highlight_clipped) =
        if use_fast_srgb_lut {
            let lut = srgb_u8_lut();
            let alpha_slice = processed.alpha.as_deref();
            let overlay_slice = processed.overlay_alpha.as_deref();
            let src_rgb = &processed.rgb;

            // Parallel row-block conversion + thread-local histogram accumulation
            const CHUNK_PX: usize = 8192;
            let partials: Vec<([u32; 256], [u32; 256], [u32; 256], [u32; 256], u64, u64)> = rgba8
                .par_chunks_mut(CHUNK_PX * 4)
                .enumerate()
                .map(|(chunk_idx, out_chunk)| {
                    let start_px = chunk_idx * CHUNK_PX;
                    let count = out_chunk.len() / 4;
                    let mut rb = [0u32; 256];
                    let mut gb = [0u32; 256];
                    let mut bb = [0u32; 256];
                    let mut lb = [0u32; 256];
                    let mut sh_clip = 0u64;
                    let mut hi_clip = 0u64;

                    for local in 0..count {
                        let i = start_px + local;
                        let r = fast_linear_to_srgb_u8(src_rgb[i * 3], lut);
                        let g = fast_linear_to_srgb_u8(src_rgb[i * 3 + 1], lut);
                        let b = fast_linear_to_srgb_u8(src_rgb[i * 3 + 2], lut);
                        let a = alpha_slice
                            .map(|al| (al[i].clamp(0.0, 1.0) * 255.0).round() as u8)
                            .unwrap_or(255);

                        rb[r as usize] += 1;
                        gb[g as usize] += 1;
                        bb[b as usize] += 1;
                        let luma = ((54u32 * r as u32 + 183u32 * g as u32 + 19u32 * b as u32) >> 8)
                            as usize;
                        lb[luma] += 1;
                        if r == 0 && g == 0 && b == 0 {
                            sh_clip += 1;
                        }
                        if r == 255 || g == 255 || b == 255 {
                            hi_clip += 1;
                        }

                        // Apply optional Lightroom Rubylith red mask overlay AFTER histogram measurement
                        if let Some(ov) = overlay_slice {
                            let m = ov[i];
                            if m > 0.01 {
                                let blend = m * 0.48;
                                out_chunk[local * 4] =
                                    ((r as f32) * (1.0 - blend) + 235.0 * blend) as u8;
                                out_chunk[local * 4 + 1] =
                                    ((g as f32) * (1.0 - blend) + 42.0 * blend) as u8;
                                out_chunk[local * 4 + 2] =
                                    ((b as f32) * (1.0 - blend) + 42.0 * blend) as u8;
                                out_chunk[local * 4 + 3] = a;
                                continue;
                            }
                        }

                        out_chunk[local * 4] = r;
                        out_chunk[local * 4 + 1] = g;
                        out_chunk[local * 4 + 2] = b;
                        out_chunk[local * 4 + 3] = a;
                    }
                    (rb, gb, bb, lb, sh_clip, hi_clip)
                })
                .collect();

            let mut red_bins = vec![0u32; 256];
            let mut green_bins = vec![0u32; 256];
            let mut blue_bins = vec![0u32; 256];
            let mut luma_bins = vec![0u32; 256];
            let mut sh_total = 0u64;
            let mut hi_total = 0u64;
            for (rb, gb, bb, lb, sc, hc) in partials {
                for i in 0..256 {
                    red_bins[i] += rb[i];
                    green_bins[i] += gb[i];
                    blue_bins[i] += bb[i];
                    luma_bins[i] += lb[i];
                }
                sh_total += sc;
                hi_total += hc;
            }
            (red_bins, green_bins, blue_bins, luma_bins, sh_total, hi_total)
        } else {
            let encoded_rgb = convert_linear_srgb_to_output_rgb_f32(
                &processed.rgb,
                options.target_icc.as_deref(),
                options.output_profile,
            );
            let mut red_bins = vec![0u32; 256];
            let mut green_bins = vec![0u32; 256];
            let mut blue_bins = vec![0u32; 256];
            let mut luma_bins = vec![0u32; 256];
            let mut shadow_clipped: u64 = 0;
            let mut highlight_clipped: u64 = 0;
            let overlay_slice = processed.overlay_alpha.as_deref();

            for i in 0..px_count {
                let r = (encoded_rgb[i * 3].clamp(0.0, 1.0) * 255.0).round() as u8;
                let g = (encoded_rgb[i * 3 + 1].clamp(0.0, 1.0) * 255.0).round() as u8;
                let b = (encoded_rgb[i * 3 + 2].clamp(0.0, 1.0) * 255.0).round() as u8;
                let a = processed
                    .alpha
                    .as_ref()
                    .map(|al| (al[i].clamp(0.0, 1.0) * 255.0).round() as u8)
                    .unwrap_or(255);

                red_bins[r as usize] += 1;
                green_bins[g as usize] += 1;
                blue_bins[b as usize] += 1;
                let luma = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32)
                    .round()
                    .clamp(0.0, 255.0) as usize;
                luma_bins[luma] += 1;

                if r == 0 && g == 0 && b == 0 {
                    shadow_clipped += 1;
                }
                if r == 255 || g == 255 || b == 255 {
                    highlight_clipped += 1;
                }

                if let Some(ov) = overlay_slice {
                    let m = ov[i];
                    if m > 0.01 {
                        let blend = m * 0.48;
                        rgba8[i * 4] = ((r as f32) * (1.0 - blend) + 235.0 * blend) as u8;
                        rgba8[i * 4 + 1] = ((g as f32) * (1.0 - blend) + 42.0 * blend) as u8;
                        rgba8[i * 4 + 2] = ((b as f32) * (1.0 - blend) + 42.0 * blend) as u8;
                        rgba8[i * 4 + 3] = a;
                        continue;
                    }
                }
                rgba8[i * 4] = r;
                rgba8[i * 4 + 1] = g;
                rgba8[i * 4 + 2] = b;
                rgba8[i * 4 + 3] = a;
            }
            (
                red_bins,
                green_bins,
                blue_bins,
                luma_bins,
                shadow_clipped,
                highlight_clipped,
            )
        };

    RenderedFrame {
        width: processed.width,
        height: processed.height,
        rgba8,
        histogram: HistogramData {
            red: red_bins,
            green: green_bins,
            blue: blue_bins,
            luma: luma_bins,
            total_pixels: px_count as u64,
            shadow_clipped_pixels: shadow_clipped,
            highlight_clipped_pixels: highlight_clipped,
            is_reduced_view: options.is_reduced_view,
        },
        used_gpu,
        elapsed_ms,
    }
}

/// Samples a small 5x5 region on an already-oriented, geometry-applied linear image for WB eyedropper (RF20).
pub fn sample_linear_patch_for_wb(
    source: &LinearImage,
    recipe: &Recipe,
    norm_x: f32,
    norm_y: f32,
) -> [f32; 3] {
    let oriented = apply_exif_orientation(source);
    let (w, h, rgb, _) = apply_geometry(&oriented, &recipe.geometry);
    sample_patch_from_rgb(w, h, &rgb, norm_x, norm_y)
}

pub fn sample_patch_from_rgb(
    w: u32,
    h: u32,
    rgb: &[f32],
    norm_x: f32,
    norm_y: f32,
) -> [f32; 3] {
    let cx = ((norm_x.clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32).round() as isize)
        .clamp(0, (w as isize) - 1);
    let cy = ((norm_y.clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32).round() as isize)
        .clamp(0, (h as isize) - 1);

    let mut sr = 0.0_f32;
    let mut sg = 0.0_f32;
    let mut sb = 0.0_f32;
    let mut count = 0.0_f32;
    for dy in -2..=2 {
        let sy = (cy + dy).clamp(0, (h as isize) - 1) as usize;
        for dx in -2..=2 {
            let sx = (cx + dx).clamp(0, (w as isize) - 1) as usize;
            let idx = (sy * w as usize + sx) * 3;
            sr += rgb[idx];
            sg += rgb[idx + 1];
            sb += rgb[idx + 2];
            count += 1.0;
        }
    }
    let inv = 1.0 / count.max(1.0);
    [sr * inv, sg * inv, sb * inv]
}

/// Convenience full CPU render returning RGBA8 + 256-bin histogram.
pub fn render_cpu(source: &LinearImage, recipe: &Recipe, options: &RenderOptions) -> RenderedFrame {
    let started = std::time::Instant::now();
    let oriented = apply_exif_orientation(source);
    let base_dims = Some((oriented.width, oriented.height));
    let (gw, gh, g_rgb, g_alpha) = apply_geometry(&oriented, &recipe.geometry);
    let (w, h, rgb, alpha) = match options.max_long_edge {
        Some(limit) => downscale_linear(gw, gh, &g_rgb, g_alpha.as_deref(), limit),
        None => (gw, gh, g_rgb, g_alpha),
    };
    let archetype = if options.camera_archetype != CameraMakeArchetype::Generic {
        options.camera_archetype
    } else {
        source.metadata.camera_archetype
    };
    let cspace = if options.detected_color_space != DetectedColorSpace::Srgb {
        options.detected_color_space
    } else {
        source.metadata.detected_color_space
    };
    let processed = process_prepared_linear_cpu_full(
        w,
        h,
        &rgb,
        alpha.as_deref(),
        recipe,
        options.tile_size,
        options.overlay_mask_id.as_deref(),
        base_dims,
        archetype,
        cspace,
    );
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    finalize_rgba8_and_histogram(&processed, options, false, elapsed_ms)
}

/// Ultra-fast render operating directly on a pre-oriented, pre-cropped, pre-scaled preview buffer!
pub fn render_prepared_cpu(
    w: u32,
    h: u32,
    rgb: &[f32],
    alpha: Option<&[f32]>,
    recipe: &Recipe,
    options: &RenderOptions,
) -> RenderedFrame {
    let started = std::time::Instant::now();
    let processed = process_prepared_linear_cpu_full(
        w,
        h,
        rgb,
        alpha,
        recipe,
        options.tile_size,
        options.overlay_mask_id.as_deref(),
        options.base_photo_dims,
        options.camera_archetype,
        options.detected_color_space,
    );
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    finalize_rgba8_and_histogram(&processed, options, false, elapsed_ms)
}
