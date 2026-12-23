import type { RemovalShape } from "../utils/removalShapes";

export type AdjustmentGroup =
  | "color_profile"
  | "light"
  | "white_balance"
  | "color"
  | "presence"
  | "hsl"
  | "calibration"
  | "color_grading"
  | "curves"
  | "detail"
  | "geometry"
  | "masks";

export type DetectedColorSpace =
  | "srgb"
  | "display_p3"
  | "adobe_rgb"
  | "pro_photo_rgb"
  | "rec2020"
  | "camera_raw_linear"
  | "hdr_linear";

export type CameraMakeArchetype =
  | "apple"
  | "canon"
  | "sony"
  | "nikon"
  | "fujifilm"
  | "samsung"
  | "google_pixel"
  | "leica"
  | "panasonic"
  | "olympus"
  | "generic";

export type CameraColorProfile =
  | "neutral"
  | "auto"
  | "apple_display_p3_natural"
  | "apple_vivid_hdr"
  | "apple_log"
  | "canon_standard"
  | "canon_portrait"
  | "canon_landscape"
  | "canon_c_log"
  | "sony_standard"
  | "sony_s_cinetone"
  | "sony_portrait"
  | "sony_s_log3"
  | "nikon_standard"
  | "fujifilm_classic_chrome"
  | "fujifilm_velvia"
  | "android_display_p3";

export type WhiteBalanceMode = "camera" | "relative" | "custom";

export type CropAspectMode =
  | "free"
  | "original"
  | "ratio1x1"
  | "ratio4x3"
  | "ratio16x9";

export type OutputColorProfile = "srgb" | "display_p3" | "adobe_rgb";
export type ExportFormat = "jpeg" | "tiff16" | "png8";
export type ExportPresetKind = "web" | "archive" | "design" | "custom";

export interface LightSettings {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
}

export interface WhiteBalanceSettings {
  mode: WhiteBalanceMode;
  temperature: number;
  tint: number;
}

export interface ColorSettings {
  saturation: number;
  vibrance: number;
}

export interface PresenceSettings {
  clarity: number;
  dehaze: number;
}

export interface HslRange {
  hue: number;
  saturation: number;
  luminance: number;
}

export interface HslMixerSettings {
  red: HslRange;
  orange: HslRange;
  yellow: HslRange;
  green: HslRange;
  aqua: HslRange;
  blue: HslRange;
  purple: HslRange;
  magenta: HslRange;
}

export interface CalibrationSettings {
  white_scale: number;
  shadows_tint: number;
  red_hue: number;
  red_saturation: number;
  red_gain: number;
  green_hue: number;
  green_saturation: number;
  green_gain: number;
  blue_hue: number;
  blue_saturation: number;
  blue_gain: number;
}

export interface ColorGradingWheel {
  hue: number;
  saturation: number;
  luminance: number;
}

export interface ColorGradingSettings {
  shadows: ColorGradingWheel;
  midtones: ColorGradingWheel;
  highlights: ColorGradingWheel;
  balance: number;
}

export interface MaskAdjustments {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  temperature: number;
  tint: number;
  saturation: number;
  vibrance: number;
  clarity: number;
  sharpness: number;
}

export interface BrushStroke {
  points: [number, number][];
  radius: number;
  feather: number;
  opacity: number;
  erase: boolean;
}

/** Opaque to the UI: base64 text, or a byte list in recipes saved by MaraLens 1.0.0. */
export type MaskBitmap = string | number[];

export type MaskKind =
  | {
      type: "radial";
      cx: number;
      cy: number;
      rx: number;
      ry: number;
      rotation_deg: number;
      feather: number;
    }
  | {
      type: "linear";
      x0: number;
      y0: number;
      x1: number;
      y1: number;
    }
  | {
      type: "brush";
      strokes: BrushStroke[];
    }
  | {
      type: "auto_person";
      sensitivity: number;
      feather: number;
      refine_strokes: BrushStroke[];
      mask_width: number;
      mask_height: number;
      mask_alpha: MaskBitmap;
    }
  | {
      type: "auto_subject";
      sensitivity: number;
      feather: number;
      refine_strokes: BrushStroke[];
      mask_width: number;
      mask_height: number;
      mask_alpha: MaskBitmap;
    }
  | {
      type: "auto_sky";
      sensitivity: number;
      feather: number;
      refine_strokes: BrushStroke[];
      mask_width: number;
      mask_height: number;
      mask_alpha: MaskBitmap;
    }
  | {
      type: "auto_object";
      seed_x: number;
      seed_y: number;
      box_w: number;
      box_h: number;
      sensitivity: number;
      feather: number;
      refine_strokes: BrushStroke[];
      mask_width: number;
      mask_height: number;
      mask_alpha: MaskBitmap;
    }
  | {
      type: "auto_layer";
      category: string;
      confidence: number;
      refine_strokes: BrushStroke[];
      mask_width: number;
      mask_height: number;
      mask_alpha: MaskBitmap;
    }
  | {
      type: "luminance_range";
      min_luma: number;
      max_luma: number;
      feather: number;
    }
  | {
      type: "color_range";
      target_r: number;
      target_g: number;
      target_b: number;
      tolerance: number;
      feather: number;
    };

export interface MaskLayer {
  id: string;
  name: string;
  enabled: boolean;
  inverted: boolean;
  opacity: number;
  photo_space?: boolean;
  kind: MaskKind;
  adjustments: MaskAdjustments;
}

export interface DetectedMaskResponse {
  width: number;
  height: number;
  alpha: MaskBitmap;
  coverage_pct: number;
}

export interface DetectedLayer {
  id: string;
  label: string;
  category: string;
  confidence: number;
  coverage_pct: number;
  width: number;
  height: number;
  alpha: MaskBitmap;
}

export interface SamPointPrompt {
  x: number;
  y: number;
  positive: boolean;
}

/** Something in the photo that can be erased with one click. */
export interface RemovableObject {
  id: string;
  label: string;
  category: string;
  coverage_pct: number;
  shape: RemovalShape;
  /** The shadow it casts, when it has a clear one. */
  shadow: RemovalShape | null;
}

/** An area erased from the photo, filled in by the local AI. */
export interface RemovalLayer {
  id: string;
  name: string;
  enabled: boolean;
  mask_width: number;
  mask_height: number;
  /** Base64 run lengths, see `RemovalShape`. */
  mask_rle: string;
}

export interface AiEngineStatus {
  models_ready: boolean;
  has_detector: boolean;
  has_modnet: boolean;
  has_sam: boolean;
  has_inpaint: boolean;
  execution_provider: string;
  models_dir: string;
}

export interface CurvePoint {
  x: number;
  y: number;
}

export interface ToneCurves {
  interpolator_version: number;
  master: CurvePoint[];
  red: CurvePoint[];
  green: CurvePoint[];
  blue: CurvePoint[];
}

export interface DetailSettings {
  noise_reduction: number;
  sharpening: number;
  sharpening_radius: number;
}

export interface CropRect {
  x: number;
  y: number;
  w: number;
  h: number;
  aspect_mode: CropAspectMode;
  aspect_portrait: boolean;
}

export interface GeometrySettings {
  rotate_90_steps: number;
  straighten_deg: number;
  crop: CropRect;
}

export interface Recipe {
  schema_version: number;
  engine_version: number;
  camera_profile: CameraColorProfile;
  light: LightSettings;
  white_balance: WhiteBalanceSettings;
  color: ColorSettings;
  presence: PresenceSettings;
  hsl: HslMixerSettings;
  calibration: CalibrationSettings;
  color_grading: ColorGradingSettings;
  curves: ToneCurves;
  detail: DetailSettings;
  geometry: GeometrySettings;
  masks: MaskLayer[];
  /** Objects erased from the photo, in the order they were erased. */
  removals: RemovalLayer[];
}

export interface PartialRecipeGroups {
  camera_profile?: CameraColorProfile;
  light?: LightSettings;
  white_balance?: WhiteBalanceSettings;
  color?: ColorSettings;
  presence?: PresenceSettings;
  hsl?: HslMixerSettings;
  calibration?: CalibrationSettings;
  color_grading?: ColorGradingSettings;
  curves?: ToneCurves;
  detail?: DetailSettings;
  geometry?: GeometrySettings;
  masks?: MaskLayer[];
}

export interface PresetDocument {
  schema_version: number;
  engine_version: number;
  name: string;
  groups: PartialRecipeGroups;
}

export interface PresetRecord {
  id: string;
  name: string;
  schema_version: number;
  engine_version: number;
  groups: PartialRecipeGroups;
  created_at: string;
}

export interface PhotoRecord {
  id: string;
  path: string;
  folder: string;
  file_name: string;
  fingerprint: string;
  format: string;
  is_raw: boolean;
  width: number;
  height: number;
  orientation: number;
  has_alpha: boolean;
  icc_profile_name: string | null;
  assumed_srgb_warning: boolean;
  camera_model: string | null;
  captured_at: string | null;
  imported_at: string;
  stars: number;
  is_favorite: boolean;
  is_edited: boolean;
  is_missing: boolean;
  active_revision_id: string;
  active_revision_number: number;
  thumbnail_path: string | null;
  camera_archetype?: CameraMakeArchetype;
  detected_color_space?: DetectedColorSpace;
  recommended_profile?: CameraColorProfile;
}

export interface RevisionSummary {
  id: string;
  photo_id: string;
  number: number;
  label: string;
  engine_version: number;
  created_at: string;
  is_active: boolean;
}

export interface RevisionRecord extends RevisionSummary {
  recipe: Recipe;
}

export interface FolderSummary {
  folder_path: string;
  display_name: string;
  count: number;
}

export interface PhotoFilter {
  folder: string | null;
  favorites_only: boolean;
  edited_only: boolean;
  missing_only: boolean;
  min_stars: number;
  search_name: string | null;
  date_prefix: string | null;
  sort_by: "imported_desc" | "date_desc" | "name_asc" | "stars_desc";
}

export interface ImportFailureItem {
  file_name: string;
  path: string;
  code: string;
  reason: string;
  suggested_action: string;
}

export interface ImportReport {
  added_ids: string[];
  added_count: number;
  duplicate_count: number;
  skipped_count: number;
  errors: ImportFailureItem[];
  removable_media_detected: boolean;
}

export interface ThumbnailQueueStatus {
  running: boolean;
  cancelled: boolean;
  total: number;
  completed: number;
  pending: number;
}

export interface HistogramData {
  red: number[];
  green: number[];
  blue: number[];
  luma: number[];
  total_pixels: number;
  shadow_clipped_pixels: number;
  highlight_clipped_pixels: number;
  is_reduced_view: boolean;
}

export interface RenderFrameHeader {
  photo_id: string;
  request_seq: number;
  width: number;
  height: number;
  base_width: number;
  base_height: number;
  histogram: HistogramData;
  used_gpu: boolean;
  elapsed_ms: number;
  is_reduced_view: boolean;
  monitor_profile: string;
}

export interface DecodedRenderFrame {
  header: RenderFrameHeader;
  rgba: Uint8ClampedArray<ArrayBuffer>;
  /** Geometry the frame was rendered with; it can lag behind the recipe being edited. */
  geometry: GeometrySettings;
}

export interface BatchApplyResult {
  batch_op_id: string;
  affected_photo_ids: string[];
  groups: AdjustmentGroup[];
}

export interface BatchRevertResult {
  reverted_photo_ids: string[];
  skipped_photo_ids: string[];
}

export interface ExportSettings {
  preset_kind: ExportPresetKind;
  format: ExportFormat;
  jpeg_quality: number;
  max_long_edge: number | null;
  output_profile: OutputColorProfile;
  strip_gps: boolean;
  preserve_alpha: boolean;
  jpeg_matte_rgb: [number, number, number];
  name_suffix: string;
  destination_dir: string;
}

export interface ExportPreviewItem {
  photo_id: string;
  original_name: string;
  planned_filename: string;
  planned_path: string;
  collision_resolved: boolean;
  opaque_alpha_warning: boolean;
}

export type ExportItemStatus = "completed" | "cancelled" | "failed";

export interface ExportItemOutcome {
  photo_id: string;
  revision_id: string;
  output_path: string | null;
  width: number | null;
  height: number | null;
  status: ExportItemStatus;
  error_code: string | null;
  error_message: string | null;
}

export interface ExportBatchSummary {
  total: number;
  completed: number;
  cancelled: number;
  failed: number;
  items: ExportItemOutcome[];
}

export interface ExportProgressEvent {
  current: number;
  total: number;
  outcome: ExportItemOutcome;
}

export interface CacheStats {
  cache_dir: string;
  file_count: number;
  total_bytes: number;
  indexed_entries: number;
}

export interface MonitorProfileInfo {
  monitor_name: string;
  profile_name: string;
  has_custom_icc: boolean;
  single_stage_note: string;
}

export interface EngineStatusInfo {
  app_version: string;
  engine_version: number;
  gpu_enabled: boolean;
  backend_name: string;
  monitor: MonitorProfileInfo;
  telemetry_enabled: boolean;
  ai?: AiEngineStatus;
}

export interface RemovableCheckResult {
  has_removable: boolean;
  removable_paths: string[];
}

export type ActiveModule = "library" | "develop";
export type DevelopToolTab = "edit" | "masks" | "remove" | "crop";
export type SaveState = "saved" | "saving" | "error";

export function createDefaultHsl(): HslMixerSettings {
  const zero = (): HslRange => ({ hue: 0, saturation: 0, luminance: 0 });
  return {
    red: zero(),
    orange: zero(),
    yellow: zero(),
    green: zero(),
    aqua: zero(),
    blue: zero(),
    purple: zero(),
    magenta: zero(),
  };
}

export function createDefaultCalibration(): CalibrationSettings {
  return {
    white_scale: 0,
    shadows_tint: 0,
    red_hue: 0,
    red_saturation: 0,
    red_gain: 0,
    green_hue: 0,
    green_saturation: 0,
    green_gain: 0,
    blue_hue: 0,
    blue_saturation: 0,
    blue_gain: 0,
  };
}

export function createDefaultColorGrading(): ColorGradingSettings {
  return {
    shadows: { hue: 0, saturation: 0, luminance: 0 },
    midtones: { hue: 0, saturation: 0, luminance: 0 },
    highlights: { hue: 0, saturation: 0, luminance: 0 },
    balance: 0,
  };
}

export function createDefaultMaskAdjustments(): MaskAdjustments {
  return {
    exposure: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    temperature: 0,
    tint: 0,
    saturation: 0,
    vibrance: 0,
    clarity: 0,
    sharpness: 0,
  };
}

export function createDefaultRecipe(isRaw = false): Recipe {
  return {
    schema_version: 1,
    engine_version: 1,
    camera_profile: "neutral",
    light: {
      exposure: 0,
      contrast: 0,
      highlights: 0,
      shadows: 0,
      whites: 0,
      blacks: 0,
    },
    white_balance: {
      mode: isRaw ? "camera" : "relative",
      temperature: 0,
      tint: 0,
    },
    color: {
      saturation: 0,
      vibrance: 0,
    },
    presence: {
      clarity: 0,
      dehaze: 0,
    },
    hsl: createDefaultHsl(),
    calibration: createDefaultCalibration(),
    color_grading: createDefaultColorGrading(),
    curves: {
      interpolator_version: 1,
      master: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      red: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      green: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      blue: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
    },
    detail: {
      noise_reduction: 0,
      sharpening: 0,
      sharpening_radius: 1.0,
    },
    geometry: {
      rotate_90_steps: 0,
      straighten_deg: 0,
      crop: {
        x: 0,
        y: 0,
        w: 1,
        h: 1,
        aspect_mode: "original",
        aspect_portrait: false,
      },
    },
    masks: [],
    removals: [],
  };
}

/** Ensures any older saved recipe loaded from SQLite receives defaults for new groups. */
export function hydrateRecipe(raw: Partial<Recipe>): Recipe {
  const def = createDefaultRecipe(raw.white_balance?.mode === "camera");
  return {
    ...def,
    ...raw,
    camera_profile: raw.camera_profile ?? def.camera_profile,
    light: { ...def.light, ...(raw.light ?? {}) },
    white_balance: { ...def.white_balance, ...(raw.white_balance ?? {}) },
    color: { ...def.color, ...(raw.color ?? {}) },
    presence: { ...def.presence, ...(raw.presence ?? {}) },
    hsl: { ...def.hsl, ...(raw.hsl ?? {}) },
    calibration: { ...def.calibration, ...(raw.calibration ?? {}) },
    color_grading: {
      ...def.color_grading,
      ...(raw.color_grading ?? {}),
      shadows: { ...def.color_grading.shadows, ...(raw.color_grading?.shadows ?? {}) },
      midtones: { ...def.color_grading.midtones, ...(raw.color_grading?.midtones ?? {}) },
      highlights: { ...def.color_grading.highlights, ...(raw.color_grading?.highlights ?? {}) },
    },
    curves: { ...def.curves, ...(raw.curves ?? {}) },
    detail: { ...def.detail, ...(raw.detail ?? {}) },
    geometry: {
      ...def.geometry,
      ...(raw.geometry ?? {}),
      crop: { ...def.geometry.crop, ...(raw.geometry?.crop ?? {}) },
    },
    masks: Array.isArray(raw.masks) ? raw.masks : [],
    removals: Array.isArray(raw.removals) ? raw.removals : [],
  };
}

/** The engine rejects recipes with more masks than this. */
export const MAX_MASKS = 24;

/** The engine rejects recipes with more erased areas than this. */
export const MAX_REMOVALS = 100;

export function createDefaultFilter(): PhotoFilter {
  return {
    folder: null,
    favorites_only: false,
    edited_only: false,
    missing_only: false,
    min_stars: 0,
    search_name: null,
    date_prefix: null,
    sort_by: "imported_desc",
  };
}
