use serde::{Deserialize, Serialize};

use crate::camera_profiles::CameraColorProfile;
use crate::error::{EngineError, EngineResult};

pub const ENGINE_VERSION: u32 = 1;
pub const RECIPE_SCHEMA_VERSION: u32 = 1;
pub const PRESET_SCHEMA_VERSION: u32 = 1;
pub const CURVE_INTERPOLATOR_VERSION: u32 = 1;

/// Mask bitmaps travel with the recipe on every preview render. As base64 text they are about three
/// times smaller, and far quicker to parse, than the JSON number arrays written by MaraLens 1.0.0,
/// which are still accepted.
pub(crate) mod mask_bytes {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use serde::{de, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&STANDARD.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        struct BytesVisitor;
        impl<'de> de::Visitor<'de> for BytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("un mapa de máscara en base64 o una lista de bytes")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Vec<u8>, E> {
                STANDARD.decode(text).map_err(E::custom)
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<u8>, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 20));
                while let Some(byte) = seq.next_element()? {
                    out.push(byte);
                }
                Ok(out)
            }
        }
        d.deserialize_any(BytesVisitor)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdjustmentGroup {
    ColorProfile,
    Light,
    WhiteBalance,
    Color,
    Presence,
    Hsl,
    Calibration,
    ColorGrading,
    Curves,
    Detail,
    Geometry,
    Masks,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhiteBalanceMode {
    Camera,
    Relative,
    Custom,
}

impl Default for WhiteBalanceMode {
    fn default() -> Self {
        Self::Camera
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CropAspectMode {
    Free,
    Original,
    Ratio1x1,
    Ratio4x3,
    Ratio16x9,
}

impl Default for CropAspectMode {
    fn default() -> Self {
        Self::Original
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightSettings {
    /// -5.0 to +5.0 EV in 0.1 steps (RF16)
    pub exposure: f32,
    /// -100 to +100 with mid-gray pivot (RF17)
    pub contrast: f32,
    /// -100 to +100 targeting upper third (RF18)
    pub highlights: f32,
    /// -100 to +100 targeting lower third (RF18)
    pub shadows: f32,
    /// -100 to +100 targeting white extreme (RF18)
    pub whites: f32,
    /// -100 to +100 targeting black extreme (RF18)
    pub blacks: f32,
}

impl Default for LightSettings {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WhiteBalanceSettings {
    pub mode: WhiteBalanceMode,
    /// Relative warmth shift (-100..+100). For RAW, 0 corresponds to as-shot camera WB.
    pub temperature: f32,
    /// Green-magenta shift (-100..+100).
    pub tint: f32,
}

impl Default for WhiteBalanceSettings {
    fn default() -> Self {
        Self {
            mode: WhiteBalanceMode::Camera,
            temperature: 0.0,
            tint: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColorSettings {
    /// -100 to +100 (-100 produces pure neutral gray) (RF21)
    pub saturation: f32,
    /// -100 to +100 (positive affects already-saturated colors less) (RF21)
    pub vibrance: f32,
}

impl Default for ColorSettings {
    fn default() -> Self {
        Self {
            saturation: 0.0,
            vibrance: 0.0,
        }
    }
}

/// Lightroom-style Presence: Clarity & Dehaze.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PresenceSettings {
    /// -100 to +100 local midtone contrast
    pub clarity: f32,
    /// -100 to +100 atmospheric contrast & haze removal
    pub dehaze: f32,
}

impl Default for PresenceSettings {
    fn default() -> Self {
        Self {
            clarity: 0.0,
            dehaze: 0.0,
        }
    }
}

/// Per-range HSL adjustments (Hue, Saturation, Luminance) each in [-100, +100].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HslRange {
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

impl Default for HslRange {
    fn default() -> Self {
        Self {
            hue: 0.0,
            saturation: 0.0,
            luminance: 0.0,
        }
    }
}

impl HslRange {
    pub fn is_identity(&self) -> bool {
        self.hue.abs() < 1e-5 && self.saturation.abs() < 1e-5 && self.luminance.abs() < 1e-5
    }
}

/// 8-band smooth Color Mixer / HSL (Page 8 "Ampliación de color": smooth transitions without banding).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HslMixerSettings {
    pub red: HslRange,
    pub orange: HslRange,
    pub yellow: HslRange,
    pub green: HslRange,
    pub aqua: HslRange,
    pub blue: HslRange,
    pub purple: HslRange,
    pub magenta: HslRange,
}

impl Default for HslMixerSettings {
    fn default() -> Self {
        Self {
            red: HslRange::default(),
            orange: HslRange::default(),
            yellow: HslRange::default(),
            green: HslRange::default(),
            aqua: HslRange::default(),
            blue: HslRange::default(),
            purple: HslRange::default(),
            magenta: HslRange::default(),
        }
    }
}

impl HslMixerSettings {
    pub fn is_identity(&self) -> bool {
        self.red.is_identity()
            && self.orange.is_identity()
            && self.yellow.is_identity()
            && self.green.is_identity()
            && self.aqua.is_identity()
            && self.blue.is_identity()
            && self.purple.is_identity()
            && self.magenta.is_identity()
    }

    pub fn as_array(&self) -> [HslRange; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }
}

/// Lightroom Calibration + White/Red/Green/Blue Channel Scales.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CalibrationSettings {
    /// White point scale / global white level scaling (-100..+100)
    pub white_scale: f32,
    /// Shadows green-magenta tint (-100..+100)
    pub shadows_tint: f32,
    /// Primary Red hue shift (-100..+100)
    pub red_hue: f32,
    /// Primary Red saturation (-100..+100)
    pub red_saturation: f32,
    /// Red channel scale/gain (-100..+100)
    pub red_gain: f32,
    /// Primary Green hue shift (-100..+100)
    pub green_hue: f32,
    /// Primary Green saturation (-100..+100)
    pub green_saturation: f32,
    /// Green channel scale/gain (-100..+100)
    pub green_gain: f32,
    /// Primary Blue hue shift (-100..+100)
    pub blue_hue: f32,
    /// Primary Blue saturation (-100..+100)
    pub blue_saturation: f32,
    /// Blue channel scale/gain (-100..+100)
    pub blue_gain: f32,
}

impl Default for CalibrationSettings {
    fn default() -> Self {
        Self {
            white_scale: 0.0,
            shadows_tint: 0.0,
            red_hue: 0.0,
            red_saturation: 0.0,
            red_gain: 0.0,
            green_hue: 0.0,
            green_saturation: 0.0,
            green_gain: 0.0,
            blue_hue: 0.0,
            blue_saturation: 0.0,
            blue_gain: 0.0,
        }
    }
}

impl CalibrationSettings {
    pub fn is_identity(&self) -> bool {
        self.white_scale.abs() < 1e-5
            && self.shadows_tint.abs() < 1e-5
            && self.red_hue.abs() < 1e-5
            && self.red_saturation.abs() < 1e-5
            && self.red_gain.abs() < 1e-5
            && self.green_hue.abs() < 1e-5
            && self.green_saturation.abs() < 1e-5
            && self.green_gain.abs() < 1e-5
            && self.blue_hue.abs() < 1e-5
            && self.blue_saturation.abs() < 1e-5
            && self.blue_gain.abs() < 1e-5
    }
}

/// 3-Way Color Grading (Shadows / Midtones / Highlights wheels).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ColorGradingWheel {
    /// Hue angle in degrees [0, 360]
    pub hue: f32,
    /// Tint strength [0, 100]
    pub saturation: f32,
    /// Zone luminance shift [-100, +100]
    pub luminance: f32,
}

impl Default for ColorGradingWheel {
    fn default() -> Self {
        Self {
            hue: 0.0,
            saturation: 0.0,
            luminance: 0.0,
        }
    }
}

impl ColorGradingWheel {
    pub fn is_identity(&self) -> bool {
        self.saturation.abs() < 1e-5 && self.luminance.abs() < 1e-5
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ColorGradingSettings {
    pub shadows: ColorGradingWheel,
    pub midtones: ColorGradingWheel,
    pub highlights: ColorGradingWheel,
    /// Shifts midpoint between shadows & highlights [-100, +100]
    pub balance: f32,
}

impl Default for ColorGradingSettings {
    fn default() -> Self {
        Self {
            shadows: ColorGradingWheel::default(),
            midtones: ColorGradingWheel::default(),
            highlights: ColorGradingWheel::default(),
            balance: 0.0,
        }
    }
}

impl ColorGradingSettings {
    pub fn is_identity(&self) -> bool {
        self.shadows.is_identity()
            && self.midtones.is_identity()
            && self.highlights.is_identity()
    }
}

/// Non-destructive Lightroom-style mask local adjustments (F02).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MaskAdjustments {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub clarity: f32,
    pub sharpness: f32,
}

impl Default for MaskAdjustments {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            temperature: 0.0,
            tint: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
            clarity: 0.0,
            sharpness: 0.0,
        }
    }
}

impl MaskAdjustments {
    pub fn is_identity(&self) -> bool {
        self.exposure.abs() < 1e-5
            && self.contrast.abs() < 1e-5
            && self.highlights.abs() < 1e-5
            && self.shadows.abs() < 1e-5
            && self.whites.abs() < 1e-5
            && self.blacks.abs() < 1e-5
            && self.temperature.abs() < 1e-5
            && self.tint.abs() < 1e-5
            && self.saturation.abs() < 1e-5
            && self.vibrance.abs() < 1e-5
            && self.clarity.abs() < 1e-5
            && self.sharpness.abs() < 1e-5
    }
}

/// Parametric non-destructive brush stroke (normalized coordinates [0,1]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrushStroke {
    /// Sequence of normalized [x, y] points along stroke
    pub points: Vec<[f32; 2]>,
    /// Radius relative to image long edge [0.005..=0.4]
    pub radius: f32,
    /// Softness / feather [0.0..=1.0]
    pub feather: f32,
    /// Flow / opacity [0.05..=1.0]
    pub opacity: f32,
    /// When true, subtracts from mask instead of adding
    pub erase: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MaskKind {
    Radial {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        rotation_deg: f32,
        feather: f32,
    },
    Linear {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    },
    Brush {
        strokes: Vec<BrushStroke>,
    },
    AutoPerson {
        sensitivity: f32,
        feather: f32,
        #[serde(default)]
        refine_strokes: Vec<BrushStroke>,
        mask_width: u16,
        mask_height: u16,
        #[serde(with = "mask_bytes")]
        mask_alpha: Vec<u8>,
    },
    AutoSubject {
        sensitivity: f32,
        feather: f32,
        #[serde(default)]
        refine_strokes: Vec<BrushStroke>,
        mask_width: u16,
        mask_height: u16,
        #[serde(with = "mask_bytes")]
        mask_alpha: Vec<u8>,
    },
    AutoSky {
        sensitivity: f32,
        feather: f32,
        #[serde(default)]
        refine_strokes: Vec<BrushStroke>,
        mask_width: u16,
        mask_height: u16,
        #[serde(with = "mask_bytes")]
        mask_alpha: Vec<u8>,
    },
    AutoObject {
        seed_x: f32,
        seed_y: f32,
        box_w: f32,
        box_h: f32,
        sensitivity: f32,
        feather: f32,
        #[serde(default)]
        refine_strokes: Vec<BrushStroke>,
        mask_width: u16,
        mask_height: u16,
        #[serde(with = "mask_bytes")]
        mask_alpha: Vec<u8>,
    },
    AutoLayer {
        category: String,
        #[serde(default)]
        confidence: f32,
        #[serde(default)]
        refine_strokes: Vec<BrushStroke>,
        mask_width: u16,
        mask_height: u16,
        #[serde(with = "mask_bytes")]
        mask_alpha: Vec<u8>,
    },
    LuminanceRange {
        min_luma: f32,
        max_luma: f32,
        feather: f32,
    },
    ColorRange {
        target_r: f32,
        target_g: f32,
        target_b: f32,
        tolerance: f32,
        feather: f32,
    },
}

/// Editable non-destructive mask layer (F02). Pixels outside mask (alpha == 0) remain strictly untouched.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskLayer {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub inverted: bool,
    /// Layer opacity [0.0..=1.0]
    pub opacity: f32,
    /// When true (all modern masks), mask coordinates & alpha maps are anchored in EXIF-oriented
    /// base photo space so rotating, straightening, or cropping rotates the mask in exact lockstep!
    #[serde(default)]
    pub photo_space: bool,
    pub kind: MaskKind,
    pub adjustments: MaskAdjustments,
}

/// An object erased from the photo. The mask (1 = erase) is anchored to the EXIF-oriented, uncropped
/// photo; the replacement pixels are derived from it and never stored in the catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemovalLayer {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub mask_width: u16,
    pub mask_height: u16,
    /// Run lengths, see [`crate::removal::BinaryMask::to_rle`].
    #[serde(with = "mask_bytes")]
    pub mask_rle: Vec<u8>,
}

pub const MAX_REMOVALS: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurvePoint {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneCurves {
    /// Interpolator version persisted with normalized points (RF23)
    pub interpolator_version: u32,
    pub master: Vec<CurvePoint>,
    pub red: Vec<CurvePoint>,
    pub green: Vec<CurvePoint>,
    pub blue: Vec<CurvePoint>,
}

impl ToneCurves {
    pub fn identity_points() -> Vec<CurvePoint> {
        vec![
            CurvePoint { x: 0.0, y: 0.0 },
            CurvePoint { x: 1.0, y: 1.0 },
        ]
    }
}

impl Default for ToneCurves {
    fn default() -> Self {
        Self {
            interpolator_version: CURVE_INTERPOLATOR_VERSION,
            master: Self::identity_points(),
            red: Self::identity_points(),
            green: Self::identity_points(),
            blue: Self::identity_points(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetailSettings {
    /// 0 to 100 (0 = exact identity) (RF27)
    pub noise_reduction: f32,
    /// 0 to 100 (0 = exact identity) (RF27)
    pub sharpening: f32,
    /// Filter radius in pixels (0.5..=3.0)
    pub sharpening_radius: f32,
}

impl Default for DetailSettings {
    fn default() -> Self {
        Self {
            noise_reduction: 0.0,
            sharpening: 0.0,
            sharpening_radius: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropRect {
    /// Normalized coordinates [0.0, 1.0] over EXIF-oriented & rotated image (RF25)
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub aspect_mode: CropAspectMode,
    pub aspect_portrait: bool,
}

impl Default for CropRect {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
            aspect_mode: CropAspectMode::Original,
            aspect_portrait: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometrySettings {
    /// Manual clockwise 90-degree steps (0..=3). Four turns return to 0 (RF26).
    pub rotate_90_steps: u8,
    /// Straightening angle in degrees (-45.0..=45.0) (RF26).
    pub straighten_deg: f32,
    pub crop: CropRect,
}

impl Default for GeometrySettings {
    fn default() -> Self {
        Self {
            rotate_90_steps: 0,
            straighten_deg: 0.0,
            crop: CropRect::default(),
        }
    }
}

/// Complete non-destructive editing recipe for a photo (RF29-RF34 + F02 Masks + Full Color Suite).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub schema_version: u32,
    pub engine_version: u32,
    #[serde(default)]
    pub camera_profile: CameraColorProfile,
    pub light: LightSettings,
    pub white_balance: WhiteBalanceSettings,
    pub color: ColorSettings,
    #[serde(default)]
    pub presence: PresenceSettings,
    #[serde(default)]
    pub hsl: HslMixerSettings,
    #[serde(default)]
    pub calibration: CalibrationSettings,
    #[serde(default)]
    pub color_grading: ColorGradingSettings,
    pub curves: ToneCurves,
    pub detail: DetailSettings,
    pub geometry: GeometrySettings,
    #[serde(default)]
    pub masks: Vec<MaskLayer>,
    /// Applied in order, before everything else. Left out when empty so that photos without
    /// removals can still be opened by earlier versions of MaraLens.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removals: Vec<RemovalLayer>,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            schema_version: RECIPE_SCHEMA_VERSION,
            engine_version: ENGINE_VERSION,
            camera_profile: CameraColorProfile::default(),
            light: LightSettings::default(),
            white_balance: WhiteBalanceSettings::default(),
            color: ColorSettings::default(),
            presence: PresenceSettings::default(),
            hsl: HslMixerSettings::default(),
            calibration: CalibrationSettings::default(),
            color_grading: ColorGradingSettings::default(),
            curves: ToneCurves::default(),
            detail: DetailSettings::default(),
            geometry: GeometrySettings::default(),
            masks: Vec::new(),
            removals: Vec::new(),
        }
    }
}

impl Recipe {
    pub fn is_edited(&self) -> bool {
        let def = Self::default();
        self.camera_profile != def.camera_profile
            || self.light != def.light
            || self.white_balance.temperature.abs() > 1e-5
            || self.white_balance.tint.abs() > 1e-5
            || self.color != def.color
            || self.presence != def.presence
            || !self.hsl.is_identity()
            || !self.calibration.is_identity()
            || !self.color_grading.is_identity()
            || self.curves != def.curves
            || self.detail != def.detail
            || self.geometry != def.geometry
            || !self.masks.is_empty()
            || !self.removals.is_empty()
    }

    pub fn reset_geometry(&mut self) {
        self.geometry = GeometrySettings::default();
    }

    pub fn validate(&self) -> EngineResult<()> {
        if self.schema_version > RECIPE_SCHEMA_VERSION {
            return Err(EngineError::UnsupportedFutureVersion {
                found: self.schema_version,
                max_supported: RECIPE_SCHEMA_VERSION,
            });
        }
        if self.engine_version > ENGINE_VERSION {
            return Err(EngineError::UnsupportedFutureVersion {
                found: self.engine_version,
                max_supported: ENGINE_VERSION,
            });
        }
        validate_light(&self.light)?;
        validate_wb(&self.white_balance)?;
        validate_color(&self.color)?;
        validate_presence(&self.presence)?;
        validate_hsl(&self.hsl)?;
        validate_calibration(&self.calibration)?;
        validate_color_grading(&self.color_grading)?;
        validate_curves(&self.curves)?;
        validate_detail(&self.detail)?;
        validate_geometry(&self.geometry)?;
        validate_masks(&self.masks)?;
        validate_removals(&self.removals)?;
        Ok(())
    }

    /// Apply only the selected groups from `source` onto `self` (RF33).
    /// Erased objects are never copied: they only make sense on the photo they were marked on.
    pub fn apply_groups_from(&mut self, source: &Recipe, groups: &[AdjustmentGroup]) {
        for group in groups {
            match group {
                AdjustmentGroup::ColorProfile => self.camera_profile = source.camera_profile,
                AdjustmentGroup::Light => self.light = source.light.clone(),
                AdjustmentGroup::WhiteBalance => self.white_balance = source.white_balance.clone(),
                AdjustmentGroup::Color => self.color = source.color.clone(),
                AdjustmentGroup::Presence => self.presence = source.presence.clone(),
                AdjustmentGroup::Hsl => self.hsl = source.hsl.clone(),
                AdjustmentGroup::Calibration => self.calibration = source.calibration.clone(),
                AdjustmentGroup::ColorGrading => self.color_grading = source.color_grading.clone(),
                AdjustmentGroup::Curves => self.curves = source.curves.clone(),
                AdjustmentGroup::Detail => self.detail = source.detail.clone(),
                AdjustmentGroup::Geometry => self.geometry = source.geometry.clone(),
                AdjustmentGroup::Masks => self.masks = source.masks.clone(),
            }
        }
    }

    pub fn apply_partial(&mut self, partial: &PartialRecipeGroups) {
        if let Some(profile) = partial.camera_profile {
            self.camera_profile = profile;
        }
        if let Some(ref light) = partial.light {
            self.light = light.clone();
        }
        if let Some(ref wb) = partial.white_balance {
            self.white_balance = wb.clone();
        }
        if let Some(ref color) = partial.color {
            self.color = color.clone();
        }
        if let Some(ref presence) = partial.presence {
            self.presence = presence.clone();
        }
        if let Some(ref hsl) = partial.hsl {
            self.hsl = hsl.clone();
        }
        if let Some(ref cal) = partial.calibration {
            self.calibration = cal.clone();
        }
        if let Some(ref cg) = partial.color_grading {
            self.color_grading = cg.clone();
        }
        if let Some(ref curves) = partial.curves {
            self.curves = curves.clone();
        }
        if let Some(ref detail) = partial.detail {
            self.detail = detail.clone();
        }
        if let Some(ref geometry) = partial.geometry {
            self.geometry = geometry.clone();
        }
        if let Some(ref masks) = partial.masks {
            self.masks = masks.clone();
        }
    }

    pub fn extract_groups(&self, groups: &[AdjustmentGroup]) -> PartialRecipeGroups {
        let mut out = PartialRecipeGroups::default();
        for group in groups {
            match group {
                AdjustmentGroup::ColorProfile => out.camera_profile = Some(self.camera_profile),
                AdjustmentGroup::Light => out.light = Some(self.light.clone()),
                AdjustmentGroup::WhiteBalance => {
                    out.white_balance = Some(self.white_balance.clone())
                }
                AdjustmentGroup::Color => out.color = Some(self.color.clone()),
                AdjustmentGroup::Presence => out.presence = Some(self.presence.clone()),
                AdjustmentGroup::Hsl => out.hsl = Some(self.hsl.clone()),
                AdjustmentGroup::Calibration => out.calibration = Some(self.calibration.clone()),
                AdjustmentGroup::ColorGrading => {
                    out.color_grading = Some(self.color_grading.clone())
                }
                AdjustmentGroup::Curves => out.curves = Some(self.curves.clone()),
                AdjustmentGroup::Detail => out.detail = Some(self.detail.clone()),
                AdjustmentGroup::Geometry => out.geometry = Some(self.geometry.clone()),
                AdjustmentGroup::Masks => out.masks = Some(self.masks.clone()),
            }
        }
        out
    }

    pub fn from_json_strict(json: &str) -> EngineResult<Self> {
        let recipe: Recipe = serde_json::from_str(json).map_err(|e| EngineError::InvalidRecipe {
            detail: format!("JSON inválido: {}", e),
        })?;
        recipe.validate()?;
        Ok(recipe)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialRecipeGroups {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_profile: Option<CameraColorProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub light: Option<LightSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub white_balance: Option<WhiteBalanceSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<ColorSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence: Option<PresenceSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hsl: Option<HslMixerSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_grading: Option<ColorGradingSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curves: Option<ToneCurves>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<DetailSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry: Option<GeometrySettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masks: Option<Vec<MaskLayer>>,
}

impl PartialRecipeGroups {
    pub fn validate(&self) -> EngineResult<()> {
        if let Some(ref v) = self.light {
            validate_light(v)?;
        }
        if let Some(ref v) = self.white_balance {
            validate_wb(v)?;
        }
        if let Some(ref v) = self.color {
            validate_color(v)?;
        }
        if let Some(ref v) = self.presence {
            validate_presence(v)?;
        }
        if let Some(ref v) = self.hsl {
            validate_hsl(v)?;
        }
        if let Some(ref v) = self.calibration {
            validate_calibration(v)?;
        }
        if let Some(ref v) = self.color_grading {
            validate_color_grading(v)?;
        }
        if let Some(ref v) = self.curves {
            validate_curves(v)?;
        }
        if let Some(ref v) = self.detail {
            validate_detail(v)?;
        }
        if let Some(ref v) = self.geometry {
            validate_geometry(v)?;
        }
        if let Some(ref v) = self.masks {
            validate_masks(v)?;
        }
        Ok(())
    }

    pub fn included_groups(&self) -> Vec<AdjustmentGroup> {
        let mut g = Vec::new();
        if self.camera_profile.is_some() {
            g.push(AdjustmentGroup::ColorProfile);
        }
        if self.light.is_some() {
            g.push(AdjustmentGroup::Light);
        }
        if self.white_balance.is_some() {
            g.push(AdjustmentGroup::WhiteBalance);
        }
        if self.color.is_some() {
            g.push(AdjustmentGroup::Color);
        }
        if self.presence.is_some() {
            g.push(AdjustmentGroup::Presence);
        }
        if self.hsl.is_some() {
            g.push(AdjustmentGroup::Hsl);
        }
        if self.calibration.is_some() {
            g.push(AdjustmentGroup::Calibration);
        }
        if self.color_grading.is_some() {
            g.push(AdjustmentGroup::ColorGrading);
        }
        if self.curves.is_some() {
            g.push(AdjustmentGroup::Curves);
        }
        if self.detail.is_some() {
            g.push(AdjustmentGroup::Detail);
        }
        if self.geometry.is_some() {
            g.push(AdjustmentGroup::Geometry);
        }
        if self.masks.is_some() {
            g.push(AdjustmentGroup::Masks);
        }
        g
    }
}

/// Shareable preset JSON schema (RF32): excludes paths, thumbnails, and GPS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PresetDocument {
    pub schema_version: u32,
    pub engine_version: u32,
    pub name: String,
    pub groups: PartialRecipeGroups,
}

impl PresetDocument {
    pub fn from_json_strict(json: &str) -> EngineResult<Self> {
        let trimmed = json.trim();
        if trimmed.is_empty() {
            return Err(EngineError::InvalidRecipe {
                detail: "Contenido de ajuste vacío".into(),
            });
        }
        let raw_val: serde_json::Value =
            serde_json::from_str(trimmed).map_err(|e| EngineError::InvalidRecipe {
                detail: format!("JSON de ajuste mal formado: {}", e),
            })?;
        if let Some(ver) = raw_val.get("schema_version").and_then(|v| v.as_u64()) {
            if ver as u32 > PRESET_SCHEMA_VERSION {
                return Err(EngineError::UnsupportedFutureVersion {
                    found: ver as u32,
                    max_supported: PRESET_SCHEMA_VERSION,
                });
            }
        }
        if let Some(ver) = raw_val.get("engine_version").and_then(|v| v.as_u64()) {
            if ver as u32 > ENGINE_VERSION {
                return Err(EngineError::UnsupportedFutureVersion {
                    found: ver as u32,
                    max_supported: ENGINE_VERSION,
                });
            }
        }

        let doc: PresetDocument =
            serde_json::from_value(raw_val).map_err(|e| EngineError::InvalidRecipe {
                detail: format!("Campos incompatibles en ajuste: {}", e),
            })?;
        doc.validate()?;
        Ok(doc)
    }

    pub fn validate(&self) -> EngineResult<()> {
        if self.schema_version == 0 || self.schema_version > PRESET_SCHEMA_VERSION {
            return Err(EngineError::UnsupportedFutureVersion {
                found: self.schema_version,
                max_supported: PRESET_SCHEMA_VERSION,
            });
        }
        if self.engine_version == 0 || self.engine_version > ENGINE_VERSION {
            return Err(EngineError::UnsupportedFutureVersion {
                found: self.engine_version,
                max_supported: ENGINE_VERSION,
            });
        }
        let clean_name = self.name.trim();
        if clean_name.is_empty() || clean_name.chars().count() > 120 {
            return Err(EngineError::InvalidRecipe {
                detail: "El nombre del ajuste debe tener entre 1 y 120 caracteres".into(),
            });
        }
        if self.groups.included_groups().is_empty() {
            return Err(EngineError::InvalidRecipe {
                detail: "El ajuste debe incluir al menos un grupo de parámetros".into(),
            });
        }
        self.groups.validate()?;
        Ok(())
    }
}

fn check_finite_range(name: &str, value: f32, min: f32, max: f32) -> EngineResult<()> {
    if !value.is_finite() {
        return Err(EngineError::InvalidRecipe {
            detail: format!("El valor de '{}' no es finito", name),
        });
    }
    if value < min || value > max {
        return Err(EngineError::InvalidRecipe {
            detail: format!(
                "El valor de '{}' ({}) está fuera del rango [{}, {}]",
                name, value, min, max
            ),
        });
    }
    Ok(())
}

fn validate_light(l: &LightSettings) -> EngineResult<()> {
    check_finite_range("exposure", l.exposure, -5.0, 5.0)?;
    check_finite_range("contrast", l.contrast, -100.0, 100.0)?;
    check_finite_range("highlights", l.highlights, -100.0, 100.0)?;
    check_finite_range("shadows", l.shadows, -100.0, 100.0)?;
    check_finite_range("whites", l.whites, -100.0, 100.0)?;
    check_finite_range("blacks", l.blacks, -100.0, 100.0)?;
    Ok(())
}

fn validate_wb(wb: &WhiteBalanceSettings) -> EngineResult<()> {
    check_finite_range("temperature", wb.temperature, -100.0, 100.0)?;
    check_finite_range("tint", wb.tint, -100.0, 100.0)?;
    Ok(())
}

fn validate_color(c: &ColorSettings) -> EngineResult<()> {
    check_finite_range("saturation", c.saturation, -100.0, 100.0)?;
    check_finite_range("vibrance", c.vibrance, -100.0, 100.0)?;
    Ok(())
}

fn validate_presence(p: &PresenceSettings) -> EngineResult<()> {
    check_finite_range("clarity", p.clarity, -100.0, 100.0)?;
    check_finite_range("dehaze", p.dehaze, -100.0, 100.0)?;
    Ok(())
}

fn validate_hsl_range(name: &str, r: &HslRange) -> EngineResult<()> {
    check_finite_range(&format!("{}.hue", name), r.hue, -100.0, 100.0)?;
    check_finite_range(&format!("{}.saturation", name), r.saturation, -100.0, 100.0)?;
    check_finite_range(&format!("{}.luminance", name), r.luminance, -100.0, 100.0)?;
    Ok(())
}

fn validate_hsl(h: &HslMixerSettings) -> EngineResult<()> {
    validate_hsl_range("hsl.red", &h.red)?;
    validate_hsl_range("hsl.orange", &h.orange)?;
    validate_hsl_range("hsl.yellow", &h.yellow)?;
    validate_hsl_range("hsl.green", &h.green)?;
    validate_hsl_range("hsl.aqua", &h.aqua)?;
    validate_hsl_range("hsl.blue", &h.blue)?;
    validate_hsl_range("hsl.purple", &h.purple)?;
    validate_hsl_range("hsl.magenta", &h.magenta)?;
    Ok(())
}

fn validate_calibration(c: &CalibrationSettings) -> EngineResult<()> {
    check_finite_range("white_scale", c.white_scale, -100.0, 100.0)?;
    check_finite_range("shadows_tint", c.shadows_tint, -100.0, 100.0)?;
    check_finite_range("red_hue", c.red_hue, -100.0, 100.0)?;
    check_finite_range("red_saturation", c.red_saturation, -100.0, 100.0)?;
    check_finite_range("red_gain", c.red_gain, -100.0, 100.0)?;
    check_finite_range("green_hue", c.green_hue, -100.0, 100.0)?;
    check_finite_range("green_saturation", c.green_saturation, -100.0, 100.0)?;
    check_finite_range("green_gain", c.green_gain, -100.0, 100.0)?;
    check_finite_range("blue_hue", c.blue_hue, -100.0, 100.0)?;
    check_finite_range("blue_saturation", c.blue_saturation, -100.0, 100.0)?;
    check_finite_range("blue_gain", c.blue_gain, -100.0, 100.0)?;
    Ok(())
}

fn validate_wheel(name: &str, w: &ColorGradingWheel) -> EngineResult<()> {
    check_finite_range(&format!("{}.hue", name), w.hue, 0.0, 360.0)?;
    check_finite_range(&format!("{}.saturation", name), w.saturation, 0.0, 100.0)?;
    check_finite_range(&format!("{}.luminance", name), w.luminance, -100.0, 100.0)?;
    Ok(())
}

fn validate_color_grading(cg: &ColorGradingSettings) -> EngineResult<()> {
    validate_wheel("grading.shadows", &cg.shadows)?;
    validate_wheel("grading.midtones", &cg.midtones)?;
    validate_wheel("grading.highlights", &cg.highlights)?;
    check_finite_range("grading.balance", cg.balance, -100.0, 100.0)?;
    Ok(())
}

fn validate_curve_channel(name: &str, pts: &[CurvePoint]) -> EngineResult<()> {
    if pts.len() < 2 || pts.len() > 32 {
        return Err(EngineError::InvalidRecipe {
            detail: format!("La curva '{}' debe tener entre 2 y 32 puntos", name),
        });
    }
    let mut prev_x = -1.0_f32;
    for (idx, p) in pts.iter().enumerate() {
        check_finite_range(&format!("{}.x", name), p.x, 0.0, 1.0)?;
        check_finite_range(&format!("{}.y", name), p.y, 0.0, 1.0)?;
        if idx > 0 && p.x <= prev_x {
            return Err(EngineError::InvalidRecipe {
                detail: format!(
                    "Los puntos de la curva '{}' no pueden cruzarse en el eje horizontal",
                    name
                ),
            });
        }
        prev_x = p.x;
    }
    Ok(())
}

fn validate_curves(c: &ToneCurves) -> EngineResult<()> {
    if c.interpolator_version == 0 || c.interpolator_version > CURVE_INTERPOLATOR_VERSION {
        return Err(EngineError::UnsupportedFutureVersion {
            found: c.interpolator_version,
            max_supported: CURVE_INTERPOLATOR_VERSION,
        });
    }
    validate_curve_channel("master", &c.master)?;
    validate_curve_channel("red", &c.red)?;
    validate_curve_channel("green", &c.green)?;
    validate_curve_channel("blue", &c.blue)?;
    Ok(())
}

fn validate_detail(d: &DetailSettings) -> EngineResult<()> {
    check_finite_range("noise_reduction", d.noise_reduction, 0.0, 100.0)?;
    check_finite_range("sharpening", d.sharpening, 0.0, 100.0)?;
    check_finite_range("sharpening_radius", d.sharpening_radius, 0.5, 3.0)?;
    Ok(())
}

fn validate_geometry(g: &GeometrySettings) -> EngineResult<()> {
    if g.rotate_90_steps > 3 {
        return Err(EngineError::InvalidRecipe {
            detail: "rotate_90_steps debe estar entre 0 y 3".into(),
        });
    }
    check_finite_range("straighten_deg", g.straighten_deg, -45.0, 45.0)?;
    check_finite_range("crop.x", g.crop.x, 0.0, 1.0)?;
    check_finite_range("crop.y", g.crop.y, 0.0, 1.0)?;
    check_finite_range("crop.w", g.crop.w, 0.01, 1.0)?;
    check_finite_range("crop.h", g.crop.h, 0.01, 1.0)?;
    if g.crop.x + g.crop.w > 1.001 || g.crop.y + g.crop.h > 1.001 {
        return Err(EngineError::InvalidRecipe {
            detail: "El rectángulo de recorte excede los límites normalizados [0, 1]".into(),
        });
    }
    Ok(())
}

fn validate_brush_strokes(strokes: &[BrushStroke]) -> EngineResult<()> {
    for s in strokes {
        check_finite_range("stroke.radius", s.radius, 0.002, 0.5)?;
        check_finite_range("stroke.feather", s.feather, 0.0, 1.0)?;
        check_finite_range("stroke.opacity", s.opacity, 0.01, 1.0)?;
        for pt in &s.points {
            check_finite_range("stroke.x", pt[0], -0.5, 1.5)?;
            check_finite_range("stroke.y", pt[1], -0.5, 1.5)?;
        }
    }
    Ok(())
}

fn validate_removals(removals: &[RemovalLayer]) -> EngineResult<()> {
    if removals.len() > MAX_REMOVALS {
        return Err(EngineError::InvalidRecipe {
            detail: format!("Máximo {MAX_REMOVALS} objetos eliminados por fotografía"),
        });
    }
    for r in removals {
        if r.mask_width == 0 || r.mask_height == 0 || r.mask_width.max(r.mask_height) > 4096 {
            return Err(EngineError::InvalidRecipe {
                detail: "Tamaño inválido en una zona de eliminación de objetos".into(),
            });
        }
        crate::removal::validate_rle(r.mask_width, r.mask_height, &r.mask_rle)?;
    }
    Ok(())
}

fn validate_masks(masks: &[MaskLayer]) -> EngineResult<()> {
    if masks.len() > 24 {
        return Err(EngineError::InvalidRecipe {
            detail: "Máximo 24 máscaras por fotografía".into(),
        });
    }
    for m in masks {
        check_finite_range("mask.opacity", m.opacity, 0.0, 1.0)?;
        let a = &m.adjustments;
        check_finite_range("mask.exposure", a.exposure, -5.0, 5.0)?;
        check_finite_range("mask.contrast", a.contrast, -100.0, 100.0)?;
        check_finite_range("mask.highlights", a.highlights, -100.0, 100.0)?;
        check_finite_range("mask.shadows", a.shadows, -100.0, 100.0)?;
        check_finite_range("mask.whites", a.whites, -100.0, 100.0)?;
        check_finite_range("mask.blacks", a.blacks, -100.0, 100.0)?;
        check_finite_range("mask.temperature", a.temperature, -100.0, 100.0)?;
        check_finite_range("mask.tint", a.tint, -100.0, 100.0)?;
        check_finite_range("mask.saturation", a.saturation, -100.0, 100.0)?;
        check_finite_range("mask.vibrance", a.vibrance, -100.0, 100.0)?;
        check_finite_range("mask.clarity", a.clarity, -100.0, 100.0)?;
        check_finite_range("mask.sharpness", a.sharpness, 0.0, 100.0)?;

        match &m.kind {
            MaskKind::Radial {
                cx,
                cy,
                rx,
                ry,
                rotation_deg,
                feather,
            } => {
                check_finite_range("radial.cx", *cx, -0.5, 1.5)?;
                check_finite_range("radial.cy", *cy, -0.5, 1.5)?;
                check_finite_range("radial.rx", *rx, 0.01, 2.0)?;
                check_finite_range("radial.ry", *ry, 0.01, 2.0)?;
                check_finite_range("radial.rotation_deg", *rotation_deg, -180.0, 180.0)?;
                check_finite_range("radial.feather", *feather, 0.0, 100.0)?;
            }
            MaskKind::Linear { x0, y0, x1, y1 } => {
                check_finite_range("linear.x0", *x0, -0.5, 1.5)?;
                check_finite_range("linear.y0", *y0, -0.5, 1.5)?;
                check_finite_range("linear.x1", *x1, -0.5, 1.5)?;
                check_finite_range("linear.y1", *y1, -0.5, 1.5)?;
            }
            MaskKind::Brush { strokes } => validate_brush_strokes(strokes)?,
            MaskKind::AutoPerson {
                sensitivity,
                feather,
                refine_strokes,
                mask_width,
                mask_height,
                mask_alpha,
            }
            | MaskKind::AutoSubject {
                sensitivity,
                feather,
                refine_strokes,
                mask_width,
                mask_height,
                mask_alpha,
            }
            | MaskKind::AutoSky {
                sensitivity,
                feather,
                refine_strokes,
                mask_width,
                mask_height,
                mask_alpha,
            } => {
                check_finite_range("auto.sensitivity", *sensitivity, 0.0, 100.0)?;
                check_finite_range("auto.feather", *feather, 0.0, 100.0)?;
                validate_brush_strokes(refine_strokes)?;
                let expected = (*mask_width as usize) * (*mask_height as usize);
                if expected > 0 && mask_alpha.len() != expected {
                    return Err(EngineError::InvalidRecipe {
                        detail: "Tamaño inconsistente de mapa de máscara automática".into(),
                    });
                }
            }
            MaskKind::AutoLayer {
                confidence,
                refine_strokes,
                mask_width,
                mask_height,
                mask_alpha,
                ..
            } => {
                check_finite_range("layer.confidence", *confidence, 0.0, 1.0)?;
                validate_brush_strokes(refine_strokes)?;
                let expected = (*mask_width as usize) * (*mask_height as usize);
                if expected > 0 && mask_alpha.len() != expected {
                    return Err(EngineError::InvalidRecipe {
                        detail: "Tamaño inconsistente de mapa de capa detectada".into(),
                    });
                }
            }
            MaskKind::AutoObject {
                seed_x,
                seed_y,
                box_w,
                box_h,
                sensitivity,
                feather,
                refine_strokes,
                mask_width,
                mask_height,
                mask_alpha,
            } => {
                check_finite_range("object.seed_x", *seed_x, 0.0, 1.0)?;
                check_finite_range("object.seed_y", *seed_y, 0.0, 1.0)?;
                check_finite_range("object.box_w", *box_w, 0.01, 1.0)?;
                check_finite_range("object.box_h", *box_h, 0.01, 1.0)?;
                check_finite_range("object.sensitivity", *sensitivity, 0.0, 100.0)?;
                check_finite_range("object.feather", *feather, 0.0, 100.0)?;
                validate_brush_strokes(refine_strokes)?;
                let expected = (*mask_width as usize) * (*mask_height as usize);
                if expected > 0 && mask_alpha.len() != expected {
                    return Err(EngineError::InvalidRecipe {
                        detail: "Tamaño inconsistente de mapa de objeto".into(),
                    });
                }
            }
            MaskKind::LuminanceRange {
                min_luma,
                max_luma,
                feather,
            } => {
                check_finite_range("luma.min", *min_luma, 0.0, 1.0)?;
                check_finite_range("luma.max", *max_luma, 0.0, 1.0)?;
                check_finite_range("luma.feather", *feather, 0.0, 0.5)?;
            }
            MaskKind::ColorRange {
                target_r,
                target_g,
                target_b,
                tolerance,
                feather,
            } => {
                check_finite_range("color.r", *target_r, 0.0, 1.0)?;
                check_finite_range("color.g", *target_g, 0.0, 1.0)?;
                check_finite_range("color.b", *target_b, 0.0, 1.0)?;
                check_finite_range("color.tolerance", *tolerance, 0.01, 1.0)?;
                check_finite_range("color.feather", *feather, 0.0, 1.0)?;
            }
        }
    }
    Ok(())
}

/// Computes the maximal axis-aligned inscribed crop rectangle (normalized [0,1]) inside
/// an image rotated by `angle_deg` so that zero empty/black corners appear (RF26).
pub fn inscribed_crop_for_straighten(width: u32, height: u32, angle_deg: f32) -> (f32, f32, f32, f32) {
    let theta = angle_deg.to_radians().abs();
    if theta < 1e-5 || width == 0 || height == 0 {
        return (0.0, 0.0, 1.0, 1.0);
    }
    let w = width as f64;
    let h = height as f64;
    let (long_side, short_side) = if w >= h { (w, h) } else { (h, w) };
    let sin_a = (theta as f64).sin();
    let cos_a = (theta as f64).cos();
    let sin_2a = (2.0 * theta as f64).sin();

    let (wr, hr) = if short_side <= 2.0 * sin_a * cos_a * long_side {
        let x = 0.5 * short_side;
        if w >= h {
            (x / sin_a, x / cos_a)
        } else {
            (x / cos_a, x / sin_a)
        }
    } else {
        let cos_2a = cos_a * cos_a - sin_a * sin_a;
        if cos_2a.abs() < 1e-6 {
            let scale = 1.0 / (cos_a + sin_a);
            (w * scale, h * scale)
        } else {
            let wr_val = (w * cos_a - h * sin_a) / cos_2a;
            let hr_val = (h * cos_a - w * sin_a) / cos_2a;
            if wr_val > 0.0 && hr_val > 0.0 && sin_2a >= 0.0 {
                (wr_val.min(w), hr_val.min(h))
            } else {
                let scale = 1.0 / (cos_a + sin_a);
                (w * scale, h * scale)
            }
        }
    };

    let scale = (wr / w).min(hr / h).clamp(0.05, 1.0);
    let nw = scale as f32;
    let nh = scale as f32;
    let nx = (1.0 - nw) * 0.5;
    let ny = (1.0 - nh) * 0.5;
    (nx, ny, nw, nh)
}
