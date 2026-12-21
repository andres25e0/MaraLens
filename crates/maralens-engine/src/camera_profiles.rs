//! Camera & Smartphone Color Scale Detection and Profile Archetypes (Canon, Sony, Apple, Nikon,
//! Fujifilm, Android Display P3 / Ultra HDR, and Pure Linear Neutral).
//!
//! Operates in MaraLens's unbounded linear sRGB working space right before user tonal/color edits
//! (matching Lightroom Classic's *Camera Profile* stage) and mirrors identically on CPU and GPU WGSL.

use serde::{Deserialize, Serialize};

/// Detected source color space / gamut from embedded ICC profiles, Windows WIC color contexts,
/// EXIF ColorSpace + DCF InteroperabilityIndex (`R03` = Adobe RGB), CICP/nclx headers, or RAW.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedColorSpace {
    Srgb,
    DisplayP3,
    AdobeRgb,
    ProPhotoRgb,
    Rec2020,
    CameraRawLinear,
    HdrLinear,
}

impl Default for DetectedColorSpace {
    fn default() -> Self {
        Self::Srgb
    }
}

impl DetectedColorSpace {
    pub fn label(self) -> &'static str {
        match self {
            DetectedColorSpace::Srgb => "sRGB",
            DetectedColorSpace::DisplayP3 => "Display P3 (Gama Amplia)",
            DetectedColorSpace::AdobeRgb => "Adobe RGB (1998)",
            DetectedColorSpace::ProPhotoRgb => "ProPhoto RGB",
            DetectedColorSpace::Rec2020 => "Rec. 2020",
            DetectedColorSpace::CameraRawLinear => "RAW Lineal (Sensor)",
            DetectedColorSpace::HdrLinear => "HDR Lineal (32-bit)",
        }
    }

    pub fn is_wide_gamut(self) -> bool {
        !matches!(self, DetectedColorSpace::Srgb)
    }
}

/// Detected camera or smartphone manufacturer archetype inferred from EXIF Make/Model & RAW metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMakeArchetype {
    Apple,
    Canon,
    Sony,
    Nikon,
    Fujifilm,
    Samsung,
    GooglePixel,
    Leica,
    Panasonic,
    Olympus,
    Generic,
}

impl Default for CameraMakeArchetype {
    fn default() -> Self {
        Self::Generic
    }
}

impl CameraMakeArchetype {
    pub fn label(self) -> &'static str {
        match self {
            CameraMakeArchetype::Apple => "Apple iPhone / iPad",
            CameraMakeArchetype::Canon => "Canon EOS",
            CameraMakeArchetype::Sony => "Sony Alpha",
            CameraMakeArchetype::Nikon => "Nikon",
            CameraMakeArchetype::Fujifilm => "Fujifilm",
            CameraMakeArchetype::Samsung => "Samsung Galaxy",
            CameraMakeArchetype::GooglePixel => "Google Pixel",
            CameraMakeArchetype::Leica => "Leica",
            CameraMakeArchetype::Panasonic => "Panasonic Lumix",
            CameraMakeArchetype::Olympus => "OM System / Olympus",
            CameraMakeArchetype::Generic => "Estándar",
        }
    }

    /// Infers camera/phone manufacturer archetype from EXIF Make + Model strings.
    pub fn detect(make: Option<&str>, model: Option<&str>) -> Self {
        let combined = format!(
            "{} {}",
            make.unwrap_or_default(),
            model.unwrap_or_default()
        )
        .to_ascii_lowercase();
        let s = combined.trim();
        if s.is_empty() {
            return Self::Generic;
        }
        if s.contains("apple") || s.contains("iphone") || s.contains("ipad") {
            Self::Apple
        } else if s.contains("canon") || s.contains("eos ") || s.contains("powershot") {
            Self::Canon
        } else if s.contains("sony")
            || s.contains("ilce")
            || s.contains("ilca")
            || s.contains("dsc-")
            || s.contains("zv-")
            || s.contains("fx3")
            || s.contains("fx30")
        {
            Self::Sony
        } else if s.contains("nikon") || s.contains("nikkor") {
            Self::Nikon
        } else if s.contains("fujifilm") || s.contains("fuji") || s.contains("x-t") || s.contains("gfx") {
            Self::Fujifilm
        } else if s.contains("samsung") || s.contains("sm-") || s.contains("galaxy") {
            Self::Samsung
        } else if s.contains("google") || s.contains("pixel") {
            Self::GooglePixel
        } else if s.contains("leica") {
            Self::Leica
        } else if s.contains("panasonic") || s.contains("lumix") || s.contains("dc-s") || s.contains("dc-gh") {
            Self::Panasonic
        } else if s.contains("olympus") || s.contains("om digital") || s.contains("e-m") || s.contains("om-1") {
            Self::Olympus
        } else {
            Self::Generic
        }
    }

    /// Default camera color profile recommended for this manufacturer archetype.
    pub fn recommended_profile(self, color_space: DetectedColorSpace) -> CameraColorProfile {
        match self {
            CameraMakeArchetype::Apple => CameraColorProfile::AppleDisplayP3Natural,
            CameraMakeArchetype::Canon => CameraColorProfile::CanonStandard,
            CameraMakeArchetype::Sony => CameraColorProfile::SonyStandard,
            CameraMakeArchetype::Nikon => CameraColorProfile::NikonStandard,
            CameraMakeArchetype::Fujifilm => CameraColorProfile::FujifilmClassicChrome,
            CameraMakeArchetype::Samsung | CameraMakeArchetype::GooglePixel => {
                CameraColorProfile::AndroidDisplayP3
            }
            CameraMakeArchetype::Leica | CameraMakeArchetype::Panasonic | CameraMakeArchetype::Olympus => {
                CameraColorProfile::Neutral
            }
            CameraMakeArchetype::Generic => {
                if color_space == DetectedColorSpace::DisplayP3 {
                    CameraColorProfile::AppleDisplayP3Natural
                } else {
                    CameraColorProfile::Neutral
                }
            }
        }
    }
}

/// Classifies an ICC profile description string into a canonical `DetectedColorSpace`.
pub fn classify_icc_description(desc: Option<&str>, is_raw: bool) -> DetectedColorSpace {
    if is_raw {
        return DetectedColorSpace::CameraRawLinear;
    }
    let Some(raw) = desc else {
        return DetectedColorSpace::Srgb;
    };
    let s = raw.to_ascii_lowercase();
    if s.contains("display p3")
        || s.contains("p3 d65")
        || s.contains("apple wide")
        || s.contains("dci-p3")
        || s.contains("p3-d65")
        || s.contains("p3")
    {
        DetectedColorSpace::DisplayP3
    } else if s.contains("adobe rgb") || s.contains("adobergb") || s.contains("r03") {
        DetectedColorSpace::AdobeRgb
    } else if s.contains("prophoto") || s.contains("romm") {
        DetectedColorSpace::ProPhotoRgb
    } else if s.contains("2020") || s.contains("bt2020") || s.contains("rec2020") {
        DetectedColorSpace::Rec2020
    } else if s.contains("hdr") || s.contains("exr") {
        DetectedColorSpace::HdrLinear
    } else {
        DetectedColorSpace::Srgb
    }
}

/// Lightroom-style Camera & Smartphone Color Profile Archetype stored non-destructively in `Recipe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraColorProfile {
    /// Exact mathematical identity (no color shift; preserves legacy tests & neutral editing).
    Neutral,
    /// Automatically resolves to the matching Canon, Sony, Apple, Nikon, Fuji or Android profile.
    Auto,
    // ---- Apple iPhone / iPad ----
    AppleDisplayP3Natural,
    AppleVividHdr,
    AppleLog,
    // ---- Canon EOS ----
    CanonStandard,
    CanonPortrait,
    CanonLandscape,
    CanonCLog,
    // ---- Sony Alpha / Cinema ----
    SonyStandard,
    SonySCinetone,
    SonyPortrait,
    SonySLog3,
    // ---- Nikon / Fujifilm / Android ----
    NikonStandard,
    FujifilmClassicChrome,
    FujifilmVelvia,
    AndroidDisplayP3,
}

impl Default for CameraColorProfile {
    fn default() -> Self {
        Self::Neutral
    }
}

impl CameraColorProfile {
    pub fn is_identity(self) -> bool {
        matches!(self, CameraColorProfile::Neutral)
    }

    pub fn label(self) -> &'static str {
        match self {
            CameraColorProfile::Neutral => "Neutro (Lineal puro)",
            CameraColorProfile::Auto => "Automático (Según cámara / teléfono)",
            CameraColorProfile::AppleDisplayP3Natural => "Apple iPhone — Natural (Display P3)",
            CameraColorProfile::AppleVividHdr => "Apple iPhone — Vívido HDR",
            CameraColorProfile::AppleLog => "Apple Log — Conversión Estándar",
            CameraColorProfile::CanonStandard => "Canon — Estándar (Picture Style)",
            CameraColorProfile::CanonPortrait => "Canon — Retrato (Piel cálida)",
            CameraColorProfile::CanonLandscape => "Canon — Paisaje (Cielo y follaje)",
            CameraColorProfile::CanonCLog => "Canon — C-Log a Estándar",
            CameraColorProfile::SonyStandard => "Sony — Creativo Estándar (ST)",
            CameraColorProfile::SonySCinetone => "Sony — S-Cinetone (Cine)",
            CameraColorProfile::SonyPortrait => "Sony — Retrato (PT)",
            CameraColorProfile::SonySLog3 => "Sony — S-Log3 a Estándar",
            CameraColorProfile::NikonStandard => "Nikon — Estándar (Picture Control)",
            CameraColorProfile::FujifilmClassicChrome => "Fujifilm — Classic Chrome",
            CameraColorProfile::FujifilmVelvia => "Fujifilm — Velvia (Vívido)",
            CameraColorProfile::AndroidDisplayP3 => "Android — Display P3 / Ultra HDR",
        }
    }

    /// Resolves `Auto` into a concrete archetype based on detected camera/phone metadata.
    pub fn resolve(
        self,
        archetype: CameraMakeArchetype,
        color_space: DetectedColorSpace,
    ) -> CameraColorProfile {
        if self == CameraColorProfile::Auto {
            archetype.recommended_profile(color_space)
        } else {
            self
        }
    }
}

/// GPU/CPU-shared linear color science kernel for a resolved `CameraColorProfile`.
/// Every matrix has row sums strictly equal to `1.0` so pure neutral grays remain exact!
#[derive(Debug, Clone, Copy)]
pub struct CameraProfileParams {
    pub active: bool,
    /// Linear 3x3 primary color science matrix (row sums == 1.0 -> preserves neutral white/gray!)
    pub matrix: [[f32; 3]; 3],
    /// Mid-gray (0.18) contrast power (`1.0` = neutral)
    pub contrast_gamma: f32,
    /// Soft filmic highlight knee roll-off (`0.0` = off, `0.08..0.38` = smooth highlight protection)
    pub highlight_rolloff: f32,
    /// Subtle shadow toe lift/deepening (`-0.012..+0.018`)
    pub shadow_lift: f32,
    /// Linear saturation multiplier (`1.0` = neutral)
    pub saturation: f32,
    /// Smart vibrance boost protecting already-saturated hues & skin (`0.0` = neutral)
    pub vibrance: f32,
    /// Warmth / tint subtle channel balance `[r_mul, g_mul, b_mul]` (normalized luminance)
    pub tone_balance: [f32; 3],
}

impl Default for CameraProfileParams {
    fn default() -> Self {
        Self::identity()
    }
}

impl CameraProfileParams {
    pub const fn identity() -> Self {
        Self {
            active: false,
            matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            contrast_gamma: 1.0,
            highlight_rolloff: 0.0,
            shadow_lift: 0.0,
            saturation: 1.0,
            vibrance: 0.0,
            tone_balance: [1.0, 1.0, 1.0],
        }
    }

    /// Compiles a `CameraColorProfile` (resolving `Auto` using detected camera metadata) into exact
    /// linear-space parameters mirrored between CPU and GPU WGSL shaders.
    pub fn from_profile(
        profile: CameraColorProfile,
        archetype: CameraMakeArchetype,
        color_space: DetectedColorSpace,
    ) -> Self {
        let resolved = profile.resolve(archetype, color_space);
        match resolved {
            CameraColorProfile::Neutral | CameraColorProfile::Auto => Self::identity(),

            // ---- APPLE iPHONE / iPAD ----
            // Balanced Display P3 Natural: Smart HDR soft highlight roll-off, golden skin fidelity, crisp sky blues
            CameraColorProfile::AppleDisplayP3Natural => Self {
                active: true,
                matrix: [
                    [1.035, -0.025, -0.010],
                    [-0.012, 1.022, -0.010],
                    [-0.015, -0.025, 1.040],
                ],
                contrast_gamma: 1.03,
                highlight_rolloff: 0.16,
                shadow_lift: 0.0025,
                saturation: 1.03,
                vibrance: 0.08,
                tone_balance: [1.012, 1.000, 0.986],
            },
            // Apple Vivid HDR: richer P3 chroma, clean punchy contrast, bright shadow clarity
            CameraColorProfile::AppleVividHdr => Self {
                active: true,
                matrix: [
                    [1.065, -0.045, -0.020],
                    [-0.020, 1.045, -0.025],
                    [-0.020, -0.035, 1.055],
                ],
                contrast_gamma: 1.09,
                highlight_rolloff: 0.22,
                shadow_lift: 0.004,
                saturation: 1.12,
                vibrance: 0.14,
                tone_balance: [1.015, 1.002, 0.982],
            },
            // Apple Log -> Standard Rec.709 / P3 recovery curve
            CameraColorProfile::AppleLog => Self {
                active: true,
                matrix: [
                    [1.080, -0.055, -0.025],
                    [-0.025, 1.055, -0.030],
                    [-0.020, -0.045, 1.065],
                ],
                contrast_gamma: 1.38,
                highlight_rolloff: 0.30,
                shadow_lift: -0.010,
                saturation: 1.24,
                vibrance: 0.12,
                tone_balance: [1.005, 1.000, 0.995],
            },

            // ---- CANON EOS ----
            // Canon Standard: iconic warm-rosy skin tones, punchy reds, lush warm greens, soft shoulder
            CameraColorProfile::CanonStandard => Self {
                active: true,
                matrix: [
                    [1.055, -0.040, -0.015],
                    [-0.018, 1.028, -0.010],
                    [0.010, -0.032, 1.022],
                ],
                contrast_gamma: 1.05,
                highlight_rolloff: 0.14,
                shadow_lift: 0.0,
                saturation: 1.05,
                vibrance: 0.07,
                tone_balance: [1.016, 0.996, 0.992],
            },
            // Canon Portrait: flattering rosy-peach skin, smooth midtones, gentle highlight compression
            CameraColorProfile::CanonPortrait => Self {
                active: true,
                matrix: [
                    [1.040, -0.028, -0.012],
                    [-0.015, 1.020, -0.005],
                    [0.016, -0.026, 1.010],
                ],
                contrast_gamma: 0.96,
                highlight_rolloff: 0.22,
                shadow_lift: 0.003,
                saturation: 0.98,
                vibrance: 0.06,
                tone_balance: [1.020, 0.994, 0.996],
            },
            // Canon Landscape: deep blue skies, vibrant foliage, crisp contrast
            CameraColorProfile::CanonLandscape => Self {
                active: true,
                matrix: [
                    [1.050, -0.030, -0.020],
                    [-0.030, 1.065, -0.035],
                    [-0.025, -0.040, 1.065],
                ],
                contrast_gamma: 1.10,
                highlight_rolloff: 0.12,
                shadow_lift: -0.002,
                saturation: 1.14,
                vibrance: 0.12,
                tone_balance: [0.995, 1.005, 1.012],
            },
            // Canon C-Log -> Standard photographic expansion
            CameraColorProfile::CanonCLog => Self {
                active: true,
                matrix: [
                    [1.090, -0.060, -0.030],
                    [-0.028, 1.058, -0.030],
                    [0.008, -0.048, 1.040],
                ],
                contrast_gamma: 1.36,
                highlight_rolloff: 0.28,
                shadow_lift: -0.010,
                saturation: 1.22,
                vibrance: 0.10,
                tone_balance: [1.014, 0.996, 0.994],
            },

            // ---- SONY ALPHA / CINEMA ----
            // Sony Creative Look ST: clean technical color, taming subtle yellow-green skin tint
            CameraColorProfile::SonyStandard => Self {
                active: true,
                matrix: [
                    [1.042, -0.032, -0.010],
                    [-0.008, 1.012, -0.004],
                    [-0.012, -0.024, 1.036],
                ],
                contrast_gamma: 1.04,
                highlight_rolloff: 0.12,
                shadow_lift: 0.0,
                saturation: 1.03,
                vibrance: 0.06,
                tone_balance: [1.006, 0.995, 1.006],
            },
            // Sony S-Cinetone: silky midtones, natural healthy skin, cinema highlight roll-off, rich shadows
            CameraColorProfile::SonySCinetone => Self {
                active: true,
                matrix: [
                    [1.030, -0.018, -0.012],
                    [-0.012, 1.018, -0.006],
                    [-0.005, -0.028, 1.033],
                ],
                contrast_gamma: 1.06,
                highlight_rolloff: 0.28,
                shadow_lift: -0.003,
                saturation: 0.95,
                vibrance: 0.08,
                tone_balance: [1.010, 0.997, 1.002],
            },
            // Sony Portrait (PT): soft midtone skin clarity, clean pink/peach neutrality
            CameraColorProfile::SonyPortrait => Self {
                active: true,
                matrix: [
                    [1.034, -0.024, -0.010],
                    [-0.010, 1.014, -0.004],
                    [0.010, -0.022, 1.012],
                ],
                contrast_gamma: 0.95,
                highlight_rolloff: 0.20,
                shadow_lift: 0.003,
                saturation: 0.96,
                vibrance: 0.05,
                tone_balance: [1.012, 0.994, 1.004],
            },
            // Sony S-Log3 -> Standard conversion
            CameraColorProfile::SonySLog3 => Self {
                active: true,
                matrix: [
                    [1.085, -0.058, -0.027],
                    [-0.020, 1.048, -0.028],
                    [-0.015, -0.045, 1.060],
                ],
                contrast_gamma: 1.44,
                highlight_rolloff: 0.34,
                shadow_lift: -0.012,
                saturation: 1.26,
                vibrance: 0.12,
                tone_balance: [1.006, 0.996, 1.004],
            },

            // ---- NIKON / FUJIFILM / ANDROID ----
            CameraColorProfile::NikonStandard => Self {
                active: true,
                matrix: [
                    [1.036, -0.022, -0.014],
                    [-0.016, 1.032, -0.016],
                    [-0.018, -0.020, 1.038],
                ],
                contrast_gamma: 1.05,
                highlight_rolloff: 0.14,
                shadow_lift: -0.001,
                saturation: 1.04,
                vibrance: 0.07,
                tone_balance: [1.004, 1.002, 0.994],
            },
            CameraColorProfile::FujifilmClassicChrome => Self {
                active: true,
                matrix: [
                    [1.018, 0.006, -0.024],
                    [-0.008, 0.990, 0.018],
                    [-0.018, 0.022, 0.996],
                ],
                contrast_gamma: 1.11,
                highlight_rolloff: 0.24,
                shadow_lift: -0.004,
                saturation: 0.87,
                vibrance: 0.04,
                tone_balance: [1.012, 1.002, 0.986],
            },
            CameraColorProfile::FujifilmVelvia => Self {
                active: true,
                matrix: [
                    [1.085, -0.055, -0.030],
                    [-0.032, 1.072, -0.040],
                    [-0.018, -0.050, 1.068],
                ],
                contrast_gamma: 1.14,
                highlight_rolloff: 0.16,
                shadow_lift: -0.004,
                saturation: 1.20,
                vibrance: 0.14,
                tone_balance: [1.008, 0.994, 1.010],
            },
            CameraColorProfile::AndroidDisplayP3 => Self {
                active: true,
                matrix: [
                    [1.030, -0.020, -0.010],
                    [-0.014, 1.028, -0.014],
                    [-0.014, -0.022, 1.036],
                ],
                contrast_gamma: 1.05,
                highlight_rolloff: 0.18,
                shadow_lift: 0.002,
                saturation: 1.04,
                vibrance: 0.09,
                tone_balance: [1.004, 1.000, 0.996],
            },
        }
    }

    /// Applies the camera color archetype deterministically to a single linear RGB pixel.
    /// Exact formula mirrored in `gpu.rs` (`WGSL_FULL_SHADER`)!
    #[inline(always)]
    pub fn apply_pixel(&self, mut r: f32, mut g: f32, mut b: f32) -> [f32; 3] {
        if !self.active {
            return [r, g, b];
        }

        // 1. Primary color science 3x3 matrix + subtle brand tone balance
        let mr = (r * self.matrix[0][0] + g * self.matrix[0][1] + b * self.matrix[0][2])
            * self.tone_balance[0];
        let mg = (r * self.matrix[1][0] + g * self.matrix[1][1] + b * self.matrix[1][2])
            * self.tone_balance[1];
        let mb = (r * self.matrix[2][0] + g * self.matrix[2][1] + b * self.matrix[2][2])
            * self.tone_balance[2];
        r = mr;
        g = mg;
        b = mb;

        // 2. Shadow toe lift/deepening + mid-gray (0.18) contrast curve
        if self.shadow_lift.abs() > 1e-6 {
            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
            let w_toe = (1.0 - (luma / 0.12).clamp(0.0, 1.0)).powi(2);
            let lift = self.shadow_lift * w_toe;
            r = (r + lift).max(0.0);
            g = (g + lift).max(0.0);
            b = (b + lift).max(0.0);
        }

        if (self.contrast_gamma - 1.0).abs() > 1e-5 {
            const PIVOT: f32 = 0.18;
            if r > 0.0 {
                r = PIVOT * (r / PIVOT).powf(self.contrast_gamma);
            }
            if g > 0.0 {
                g = PIVOT * (g / PIVOT).powf(self.contrast_gamma);
            }
            if b > 0.0 {
                b = PIVOT * (b / PIVOT).powf(self.contrast_gamma);
            }
        }

        // 3. Smooth filmic highlight knee roll-off (preserves color ratios, prevents harsh clipping)
        if self.highlight_rolloff > 1e-5 {
            const KNEE: f32 = 0.65;
            let peak = r.max(g).max(b);
            if peak > KNEE {
                let over = peak - KNEE;
                let compressed = KNEE + over / (1.0 + over * self.highlight_rolloff * 2.5);
                let scale = compressed / peak;
                r *= scale;
                g *= scale;
                b *= scale;
            }
        }

        // 4. Smart vibrance (skin-protecting) + linear saturation
        if (self.saturation - 1.0).abs() > 1e-5 || self.vibrance.abs() > 1e-5 {
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let mut factor = self.saturation;
            if self.vibrance.abs() > 1e-5 {
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let chroma = if max_c > 1e-5 {
                    ((max_c - min_c) / max_c).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                factor *= 1.0 + self.vibrance * (1.0 - chroma).powf(1.5);
            }
            let sf = factor.max(0.0);
            r = luma + (r - luma) * sf;
            g = luma + (g - luma) * sf;
            b = luma + (b - luma) * sf;
        }

        [r, g, b]
    }
}
