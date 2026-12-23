use std::path::Path;

use moxcms::{ColorProfile, Layout, ToneReprCurve, TransformOptions};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::camera_profiles::DetectedColorSpace;
use crate::error::{EngineError, EngineResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputColorProfile {
    Srgb,
    DisplayP3,
    AdobeRgb,
}

impl Default for OutputColorProfile {
    fn default() -> Self {
        Self::Srgb
    }
}

impl OutputColorProfile {
    pub fn to_moxcms_profile(self) -> ColorProfile {
        match self {
            OutputColorProfile::Srgb => ColorProfile::new_srgb(),
            OutputColorProfile::DisplayP3 => ColorProfile::new_display_p3(),
            OutputColorProfile::AdobeRgb => ColorProfile::new_adobe_rgb(),
        }
    }

    pub fn icc_bytes(self) -> Vec<u8> {
        self.to_moxcms_profile()
            .encode()
            .unwrap_or_default()
    }

    pub fn label(self) -> &'static str {
        match self {
            OutputColorProfile::Srgb => "sRGB IEC61966-2.1",
            OutputColorProfile::DisplayP3 => "Display P3",
            OutputColorProfile::AdobeRgb => "Adobe RGB (1998)",
        }
    }
}

/// Samples per parallel block. Must stay a multiple of 3 so no RGB pixel is split between threads.
const PAR_BLOCK: usize = 3 * 8192;

/// Runs a per-pixel RGB conversion in parallel blocks.
fn par_map_rgb<F>(src: &[f32], convert: F) -> Vec<f32>
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    let mut out = vec![0.0_f32; src.len()];
    out.par_chunks_mut(PAR_BLOCK)
        .zip(src.par_chunks(PAR_BLOCK))
        .for_each(|(dst_block, src_block)| {
            for (dst, px) in dst_block.chunks_exact_mut(3).zip(src_block.chunks_exact(3)) {
                convert(px, dst);
            }
        });
    out
}

/// Constructs a linear-TRC ColorProfile with exact sRGB primaries (working space, Figure 3).
pub fn linear_srgb_profile() -> ColorProfile {
    let mut profile = ColorProfile::new_srgb();
    // This code names the sRGB curve and wins over the curves below: with it, the profile is not linear.
    profile.cicp = None;
    let linear_trc = ToneReprCurve::Parametric(vec![1.0]);
    profile.red_trc = Some(linear_trc.clone());
    profile.green_trc = Some(linear_trc.clone());
    profile.blue_trc = Some(linear_trc);
    profile
}

/// Exact IEC 61966-2-1 sRGB EOTF (encoded -> linear), preserving negative/extended values.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c < 0.0 {
        return -srgb_to_linear(-c);
    }
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 sRGB OETF (linear -> encoded), clamping only when caller requests [0, 1].
#[inline]
pub fn linear_to_srgb_clamped(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Signed extended sRGB OETF used internally for tone curve evaluation while preserving HDR headroom.
#[inline]
pub fn linear_to_srgb_extended(c: f32) -> f32 {
    if c < 0.0 {
        return -linear_to_srgb_extended(-c);
    }
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts packed RGB f32 pixels from an already-constructed `moxcms::ColorProfile` into linear sRGB working space,
/// strictly preserving out-of-sRGB wide-gamut headroom (Display P3, Adobe RGB, ProPhoto) via extended-range f32 transforms!
pub fn convert_profile_to_linear_srgb_rgb_f32(
    src_profile: &ColorProfile,
    src_rgb_normalized: &[f32],
) -> EngineResult<Vec<f32>> {
    let dst_profile = linear_srgb_profile();
    let opts = TransformOptions {
        allow_extended_range_rgb_xyz: true,
        prefer_fixed_point: false,
        ..TransformOptions::default()
    };
    let transform = src_profile
        .create_transform_f32(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
        .map_err(|e| EngineError::InvalidFormat {
            detail: format!("No se pudo crear transformación ICC de entrada: {:?}", e),
        })?;
    let mut dst = vec![0.0_f32; src_rgb_normalized.len()];
    dst.par_chunks_mut(PAR_BLOCK)
        .zip(src_rgb_normalized.par_chunks(PAR_BLOCK))
        .try_for_each(|(d, s)| transform.transform(s, d))
        .map_err(|e| EngineError::InvalidFormat {
            detail: format!("Error al aplicar perfil ICC de entrada: {:?}", e),
        })?;
    Ok(dst)
}

/// Converts encoded RGB f32 pixels from a detected standard color space (Display P3, Adobe RGB,
/// Rec.2020, or sRGB) when EXIF/CICP/WIC identifies the gamut without an explicit ICC payload.
pub fn convert_detected_space_to_linear_srgb_rgb_f32(
    space: DetectedColorSpace,
    src_rgb_normalized: &[f32],
) -> EngineResult<Vec<f32>> {
    match space {
        DetectedColorSpace::DisplayP3 => {
            // Exact IEC Display P3 (sRGB EOTF) -> Linear sRGB D65 preserving wide-gamut headroom!
            Ok(par_map_rgb(src_rgb_normalized, |src, dst| {
                let r = srgb_to_linear(src[0]);
                let g = srgb_to_linear(src[1]);
                let b = srgb_to_linear(src[2]);
                dst[0] = 1.2249401 * r - 0.2249401 * g;
                dst[1] = -0.0420569 * r + 1.0420569 * g;
                dst[2] = -0.0196376 * r - 0.0786361 * g + 1.0982737 * b;
            }))
        }
        DetectedColorSpace::AdobeRgb => {
            // Exact Adobe RGB (1998) gamma 563/256 -> Linear sRGB D65 preserving wide-gamut greens/reds!
            const GAMMA: f32 = 563.0 / 256.0;
            Ok(par_map_rgb(src_rgb_normalized, |src, dst| {
                let r = src[0].max(0.0).powf(GAMMA);
                let g = src[1].max(0.0).powf(GAMMA);
                let b = src[2].max(0.0).powf(GAMMA);
                dst[0] = 1.3983553 * r - 0.3983553 * g;
                dst[1] = g;
                dst[2] = -0.0429290 * g + 1.0429290 * b;
            }))
        }
        DetectedColorSpace::Rec2020 => {
            // Standard BT.2020 transfer -> Linear sRGB D65 matrix
            Ok(par_map_rgb(src_rgb_normalized, |src, dst| {
                let r = srgb_to_linear(src[0]);
                let g = srgb_to_linear(src[1]);
                let b = srgb_to_linear(src[2]);
                dst[0] = 1.660491 * r - 0.587641 * g - 0.072850 * b;
                dst[1] = -0.124550 * r + 1.132900 * g - 0.008349 * b;
                dst[2] = -0.018151 * r - 0.100579 * g + 1.118730 * b;
            }))
        }
        _ => Ok(src_rgb_normalized.par_iter().map(|&v| srgb_to_linear(v)).collect()),
    }
}

/// Converts packed RGB f32 pixels from an embedded ICC profile into our linear sRGB working space (RF14).
/// Preserves out-of-range float values (> 1.0 or < 0.0) until output transform.
pub fn convert_icc_to_linear_srgb_rgb_f32(
    src_icc: &[u8],
    src_rgb_normalized: &[f32],
) -> EngineResult<Vec<f32>> {
    let src_profile = ColorProfile::new_from_slice(src_icc).map_err(|e| EngineError::InvalidFormat {
        detail: format!("Perfil ICC de entrada no válido: {:?}", e),
    })?;
    convert_profile_to_linear_srgb_rgb_f32(&src_profile, src_rgb_normalized)
}

/// Converts linear sRGB working space RGB f32 pixels into a target output or monitor ICC profile (RF15).
/// Returns encoded [0.0, 1.0] RGB f32 values ready for 8-bit or 16-bit quantization.
pub fn convert_linear_srgb_to_output_rgb_f32(
    linear_rgb: &[f32],
    target_icc_bytes: Option<&[u8]>,
    fallback_profile: OutputColorProfile,
) -> Vec<f32> {
    if target_icc_bytes.is_none() && fallback_profile == OutputColorProfile::Srgb {
        return linear_rgb.par_iter().map(|&v| linear_to_srgb_clamped(v)).collect();
    }

    let dst_profile = target_icc_bytes
        .and_then(|bytes| ColorProfile::new_from_slice(bytes).ok())
        .unwrap_or_else(|| fallback_profile.to_moxcms_profile());

    let src_profile = linear_srgb_profile();
    let opts = TransformOptions {
        allow_extended_range_rgb_xyz: true,
        prefer_fixed_point: false,
        ..TransformOptions::default()
    };
    if let Ok(transform) = src_profile.create_transform_f32(
        Layout::Rgb,
        &dst_profile,
        Layout::Rgb,
        opts,
    ) {
        // Keep finite extended-range values intact so Display P3 / Adobe RGB round-trips cleanly!
        let mut out = vec![0.0_f32; linear_rgb.len()];
        let converted = out
            .par_chunks_mut(PAR_BLOCK)
            .zip(linear_rgb.par_chunks(PAR_BLOCK))
            .try_for_each(|(dst, src)| {
                let sanitized: Vec<f32> = src
                    .iter()
                    .map(|&v| if v.is_finite() { v.clamp(-2.0, 4.0) } else { 0.0 })
                    .collect();
                transform.transform(&sanitized, dst)?;
                for v in dst.iter_mut() {
                    *v = v.clamp(0.0, 1.0);
                }
                Ok::<(), moxcms::CmsError>(())
            });
        if converted.is_ok() {
            return out;
        }
    }

    // Safe fallback to exact sRGB OETF
    linear_rgb.par_iter().map(|&v| linear_to_srgb_clamped(v)).collect()
}

/// Loads an ICC profile file from disk (e.g. Windows monitor .icm/.icc profile) if valid.
pub fn load_icc_profile_bytes(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    if ColorProfile::new_from_slice(&bytes).is_ok() {
        Some(bytes)
    } else {
        None
    }
}

/// Computes normalized linear RGB channel multipliers from (temperature, tint) in [-100, +100] (RF20).
/// Analytical exact inverse of `eyedropper_wb_from_linear_rgb`.
#[inline]
pub fn wb_multipliers(temperature: f32, tint: f32) -> [f32; 3] {
    if temperature.abs() < 1e-5 && tint.abs() < 1e-5 {
        return [1.0, 1.0, 1.0];
    }
    let r = 2.0_f32.powf((temperature + tint) / 100.0);
    let g = 1.0_f32;
    let b = 2.0_f32.powf((-temperature + tint) / 100.0);
    // Preserve approximate perceptual luminance so WB shifts don't cause exposure jumps
    let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(1e-4);
    [r / lum, g / lum, b / lum]
}

/// Computes exact (temperature, tint) to neutralize a sampled linear RGB neutral patch (RF20).
/// Rejects saturated or near-black pixels with `EngineError::SaturatedSample` so previous WB is preserved!
pub fn eyedropper_wb_from_linear_rgb(r: f32, g: f32, b: f32) -> EngineResult<(f32, f32)> {
    // Reject saturated/clipped highlights (>= 0.96 linear) or unusable crushed blacks (<= 0.002 linear)
    if !r.is_finite() || !g.is_finite() || !b.is_finite() {
        return Err(EngineError::SaturatedSample);
    }
    if r >= 0.96 || g >= 0.96 || b >= 0.96 || r <= 0.002 || g <= 0.002 || b <= 0.002 {
        return Err(EngineError::SaturatedSample);
    }
    let temp = 50.0 * (b / r).log2();
    let tint = 50.0 * ((g * g) / (r * b)).log2();
    Ok((temp.clamp(-100.0, 100.0), tint.clamp(-100.0, 100.0)))
}

/// Computes a concise human-readable description of an embedded ICC profile if available.
pub fn describe_icc_profile(icc: &[u8]) -> Option<String> {
    let profile = ColorProfile::new_from_slice(icc).ok()?;
    if let Some(desc) = profile.description {
        match desc {
            moxcms::ProfileText::PlainString(s) => Some(s),
            moxcms::ProfileText::Localizable(items) => {
                items.into_iter().next().map(|i| i.value)
            }
            moxcms::ProfileText::Description(d) => Some(d.ascii_string),
        }
    } else {
        Some("Perfil ICC incrustado".to_string())
    }
}
