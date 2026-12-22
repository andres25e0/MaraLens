use std::borrow::Cow;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tiff::encoder::colortype;
use tiff::encoder::compression::Deflate;
use tiff::encoder::TiffEncoder;
use tiff::tags::Tag;
use uuid::Uuid;

use crate::color::{convert_linear_srgb_to_output_rgb_f32, OutputColorProfile};
use crate::decode::{decode_to_linear, detect_and_validate_format, LinearImage};
use crate::error::{EngineError, EngineResult};
use crate::pipeline::process_linear_cpu;
use crate::recipe::Recipe;
use crate::security::{display_path_string, AuthorizedScope};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Jpeg,
    Tiff16,
    Png8,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Jpeg => "jpg",
            ExportFormat::Tiff16 => "tif",
            ExportFormat::Png8 => "png",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportPresetKind {
    Web,
    Archive,
    Design,
    Custom,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportSettings {
    pub preset_kind: ExportPresetKind,
    pub format: ExportFormat,
    /// JPEG quality (1..=100), ignored for PNG/TIFF
    pub jpeg_quality: u8,
    /// Optional max long edge in pixels. Never upscales (Table 10).
    pub max_long_edge: Option<u32>,
    pub output_profile: OutputColorProfile,
    /// When true, GPS (EXIF & XMP) is completely omitted (RF36, Table 10).
    pub strip_gps: bool,
    /// Preserve transparency if source has alpha and format supports it (PNG).
    pub preserve_alpha: bool,
    /// Matte background RGB used when exporting transparent image to opaque JPEG (Page 11).
    pub jpeg_matte_rgb: [u8; 3],
    /// Optional prefix/suffix or counter naming template
    pub name_suffix: String,
    pub destination_dir: PathBuf,
}

impl ExportSettings {
    /// Table 10: Web — JPEG quality 85, long edge 2048px, sRGB, no GPS, no upscaling.
    pub fn preset_web(destination_dir: PathBuf) -> Self {
        Self {
            preset_kind: ExportPresetKind::Web,
            format: ExportFormat::Jpeg,
            jpeg_quality: 85,
            max_long_edge: Some(2048),
            output_profile: OutputColorProfile::Srgb,
            strip_gps: true,
            preserve_alpha: false,
            jpeg_matte_rgb: [255, 255, 255],
            name_suffix: String::new(),
            destination_dir,
        }
    }

    /// Table 10: Archive — TIFF RGB 16-bit, full size, embedded sRGB, lossless compression.
    pub fn preset_archive(destination_dir: PathBuf) -> Self {
        Self {
            preset_kind: ExportPresetKind::Archive,
            format: ExportFormat::Tiff16,
            jpeg_quality: 100,
            max_long_edge: None,
            output_profile: OutputColorProfile::Srgb,
            strip_gps: false,
            preserve_alpha: false,
            jpeg_matte_rgb: [255, 255, 255],
            name_suffix: String::new(),
            destination_dir,
        }
    }

    /// Table 10: Design — PNG 8-bit, cropped size, preserve transparency if present.
    pub fn preset_design(destination_dir: PathBuf) -> Self {
        Self {
            preset_kind: ExportPresetKind::Design,
            format: ExportFormat::Png8,
            jpeg_quality: 100,
            max_long_edge: None,
            output_profile: OutputColorProfile::Srgb,
            strip_gps: true,
            preserve_alpha: true,
            jpeg_matte_rgb: [255, 255, 255],
            name_suffix: String::new(),
            destination_dir,
        }
    }
}

/// Snapshot of a single export task captured BEFORE export begins so editing during export
/// never alters an in-progress output (Page 11).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportTaskInput {
    pub photo_id: String,
    pub revision_id: String,
    pub original_path: PathBuf,
    pub original_stem: String,
    pub has_alpha: bool,
    pub recipe_snapshot: Recipe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportPreviewItem {
    pub photo_id: String,
    pub original_name: String,
    pub planned_filename: String,
    pub planned_path: String,
    pub collision_resolved: bool,
    pub opaque_alpha_warning: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportItemStatus {
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportItemOutcome {
    pub photo_id: String,
    pub revision_id: String,
    pub output_path: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub status: ExportItemStatus,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportBatchSummary {
    pub total: usize,
    pub completed: usize,
    pub cancelled: usize,
    pub failed: usize,
    pub items: Vec<ExportItemOutcome>,
}

/// Previews output filenames with base name + suffix + collision disambiguation (RF35).
/// Guarantees two files named IMG_01 get unique names and NEVER match a cataloged original.
pub fn preview_export_plan(
    tasks: &[ExportTaskInput],
    settings: &ExportSettings,
    cataloged_original_keys: &HashSet<String>,
) -> Vec<ExportPreviewItem> {
    let mut used_lower: HashSet<String> = HashSet::new();
    let ext = settings.format.extension();
    let dest_canon = std::fs::canonicalize(&settings.destination_dir)
        .unwrap_or_else(|_| settings.destination_dir.clone());

    tasks
        .iter()
        .map(|task| {
            let base_stem = planned_stem(&task.original_stem, &settings.name_suffix);

            let mut counter: u32 = 0;
            let (planned_filename, planned_full, collision_resolved) = loop {
                let candidate_name = if counter == 0 {
                    format!("{}.{}", base_stem, ext)
                } else {
                    format!("{}_{}.{}", base_stem, counter + 1, ext)
                };
                let candidate_path = dest_canon.join(&candidate_name);
                let key_lower = candidate_path.to_string_lossy().to_lowercase();

                let conflicts_batch = used_lower.contains(&key_lower);
                let conflicts_original = cataloged_original_keys.contains(&key_lower);
                let conflicts_disk = candidate_path.exists();

                if !conflicts_batch && !conflicts_original && !conflicts_disk {
                    used_lower.insert(key_lower);
                    break (candidate_name, candidate_path, counter > 0);
                }
                counter += 1;
            };

            ExportPreviewItem {
                photo_id: task.photo_id.clone(),
                original_name: task
                    .original_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| task.original_stem.clone()),
                planned_filename,
                planned_path: display_path_string(&planned_full),
                collision_resolved,
                opaque_alpha_warning: task.has_alpha && settings.format == ExportFormat::Jpeg,
            }
        })
        .collect()
}

/// Executes a batch export with fixed recipe snapshots, atomic temp-file write + validation + publish,
/// cancellation preserving completed copies, and detailed summary (RF35-RF38).
/// Erases the objects removed in a task's recipe from its full-resolution photo. The replacement pixels
/// come from the AI engine and its cache, which this module knows nothing about.
pub type RemovalStep<'a> = &'a dyn Fn(&ExportTaskInput, LinearImage) -> EngineResult<LinearImage>;

pub fn execute_export_batch<F>(
    tasks: &[ExportTaskInput],
    settings: &ExportSettings,
    scope: &AuthorizedScope,
    cataloged_original_keys: &HashSet<String>,
    cancel_flag: &AtomicBool,
    apply_removals: RemovalStep<'_>,
    mut on_progress: F,
) -> ExportBatchSummary
where
    F: FnMut(usize, usize, &ExportItemOutcome),
{
    let plan = preview_export_plan(tasks, settings, cataloged_original_keys);
    let mut outcomes = Vec::with_capacity(tasks.len());
    let total = tasks.len();

    for (idx, (task, item)) in tasks.iter().zip(plan.iter()).enumerate() {
        if cancel_flag.load(Ordering::Relaxed) {
            let outcome = ExportItemOutcome {
                photo_id: task.photo_id.clone(),
                revision_id: task.revision_id.clone(),
                output_path: None,
                width: None,
                height: None,
                status: ExportItemStatus::Cancelled,
                error_code: Some(EngineError::Cancelled.code().to_string()),
                error_message: Some("Exportación cancelada".into()),
            };
            on_progress(idx + 1, total, &outcome);
            outcomes.push(outcome);
            continue;
        }

        let res = export_single_atomic(
            task,
            &item.planned_filename,
            settings,
            scope,
            cataloged_original_keys,
            apply_removals,
        );

        let outcome = match res {
            Ok((final_path, w, h)) => ExportItemOutcome {
                photo_id: task.photo_id.clone(),
                revision_id: task.revision_id.clone(),
                output_path: Some(display_path_string(&final_path)),
                width: Some(w),
                height: Some(h),
                status: ExportItemStatus::Completed,
                error_code: None,
                error_message: None,
            },
            Err(err) => ExportItemOutcome {
                photo_id: task.photo_id.clone(),
                revision_id: task.revision_id.clone(),
                output_path: None,
                width: None,
                height: None,
                status: ExportItemStatus::Failed,
                error_code: Some(err.code().to_string()),
                error_message: Some(err.to_string()),
            },
        };
        on_progress(idx + 1, total, &outcome);
        outcomes.push(outcome);
    }

    let completed = outcomes
        .iter()
        .filter(|o| o.status == ExportItemStatus::Completed)
        .count();
    let cancelled = outcomes
        .iter()
        .filter(|o| o.status == ExportItemStatus::Cancelled)
        .count();
    let failed = outcomes
        .iter()
        .filter(|o| o.status == ExportItemStatus::Failed)
        .count();

    ExportBatchSummary {
        total,
        completed,
        cancelled,
        failed,
        items: outcomes,
    }
}

/// Exports a single photo atomically:
/// 1. Validates authorized destination & blocks overwriting any cataloged original (RF35, RNF10).
/// 2. Decodes original read-only and processes using the SAME linear pipeline as the viewport.
/// 3. Writes to a temporary file inside the destination directory.
/// 4. Flushes, syncs, and validates magic header & integrity of the written file (RF37).
/// 5. Atomically renames temp file -> final path; deletes temp on ANY failure!
pub fn export_single_atomic(
    task: &ExportTaskInput,
    planned_filename: &str,
    settings: &ExportSettings,
    scope: &AuthorizedScope,
    cataloged_original_keys: &HashSet<String>,
    apply_removals: RemovalStep<'_>,
) -> EngineResult<(PathBuf, u32, u32)> {
    // Verify original availability (handles disconnected removable media gracefully!)
    if !task.original_path.exists() {
        return Err(EngineError::PhotoMissing);
    }

    // Validate write destination against authorized roots & never overwrite an original
    let final_path = scope.validate_export_target(
        &settings.destination_dir,
        planned_filename,
        cataloged_original_keys,
    )?;

    // Decode & run exact deterministic linear pipeline (same as preview, RF12-RF28)
    let mut linear = decode_to_linear(&task.original_path)?;
    if task.recipe_snapshot.removals.iter().any(|r| r.enabled) {
        linear = apply_removals(task, linear)?;
    }
    let mut processed =
        process_linear_cpu(&linear, &task.recipe_snapshot, settings.max_long_edge, Some(512));
    drop(linear);

    let encoded_rgb = convert_linear_srgb_to_output_rgb_f32(
        &processed.rgb,
        None,
        settings.output_profile,
    );
    // Release the linear buffer before encoding: a 24 MP photo keeps ~290 MB alive otherwise.
    processed.rgb = Vec::new();
    let icc_bytes = settings.output_profile.icc_bytes();

    // Temp file strictly in destination folder so rename is atomic on same filesystem (RF37)
    let temp_name = format!(
        ".maralens_tmp_{}.{}",
        Uuid::new_v4().simple(),
        settings.format.extension()
    );
    let temp_path = final_path
        .parent()
        .unwrap_or(&settings.destination_dir)
        .join(&temp_name);

    let write_res = match settings.format {
        ExportFormat::Jpeg => write_jpeg_clean(
            &temp_path,
            processed.width,
            processed.height,
            &encoded_rgb,
            processed.alpha.as_deref(),
            settings.jpeg_matte_rgb,
            settings.jpeg_quality.clamp(1, 100),
            &icc_bytes,
        ),
        ExportFormat::Tiff16 => write_tiff_16bit_lossless(
            &temp_path,
            processed.width,
            processed.height,
            &encoded_rgb,
            &icc_bytes,
        ),
        ExportFormat::Png8 => write_png_8bit(
            &temp_path,
            processed.width,
            processed.height,
            &encoded_rgb,
            if settings.preserve_alpha {
                processed.alpha.as_deref()
            } else {
                None
            },
            &icc_bytes,
        ),
    };

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }

    // Validate temporary output file before publishing (RF37)
    if let Err(err) = validate_written_export(&temp_path, settings.format, processed.width, processed.height) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }

    // Atomic publish via rename
    if let Err(io_err) = std::fs::rename(&temp_path, &final_path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(EngineError::from_io(io_err));
    }

    Ok((final_path, processed.width, processed.height))
}

/// Writes JPEG with embedded ICC profile and ZERO GPS/EXIF/XMP leakage (RF36, Table 10).
/// Composites alpha onto `matte_rgb` when source has transparency (Page 11).
fn write_jpeg_clean(
    path: &Path,
    width: u32,
    height: u32,
    encoded_rgb: &[f32],
    alpha: Option<&[f32]>,
    matte_rgb: [u8; 3],
    quality: u8,
    icc_bytes: &[u8],
) -> EngineResult<()> {
    let w = u16::try_from(width).map_err(|_| EngineError::DimensionLimitExceeded { width, height })?;
    let h = u16::try_from(height).map_err(|_| EngineError::DimensionLimitExceeded { width, height })?;
    let rgb8 = match alpha {
        None => quantize_u8(encoded_rgb),
        Some(a_slice) => {
            let matte = matte_rgb.map(|c| c as f32 / 255.0);
            let mut out = vec![0u8; encoded_rgb.len()];
            out.par_chunks_mut(3)
                .zip(encoded_rgb.par_chunks(3))
                .zip(a_slice.par_iter())
                .for_each(|((dst, px), &a)| {
                    let a = a.clamp(0.0, 1.0);
                    for c in 0..3 {
                        dst[c] = to_u8(px[c].clamp(0.0, 1.0) * a + matte[c] * (1.0 - a));
                    }
                });
            out
        }
    };

    let file = File::create(path).map_err(EngineError::from_io)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = jpeg_encoder::Encoder::new(&mut writer, quality);
    if !icc_bytes.is_empty() {
        encoder
            .add_icc_profile(icc_bytes)
            .map_err(|e| EngineError::ExportValidationFailed {
                detail: format!("Error al incrustar ICC en JPEG: {}", e),
            })?;
    }
    encoder
        .encode(&rgb8, w, h, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| match e {
            jpeg_encoder::EncodingError::IoError(io) => EngineError::from_io(io),
            other => EngineError::ExportValidationFailed {
                detail: format!("Error de codificación JPEG: {}", other),
            },
        })?;
    writer.flush().map_err(EngineError::from_io)?;
    writer
        .into_inner()
        .map_err(|e| EngineError::from_io(e.into_error()))?
        .sync_all()
        .map_err(EngineError::from_io)?;
    Ok(())
}

/// Writes lossless Deflate-compressed 16-bit RGB TIFF with embedded ICC profile tag 34675 (Table 10, RF36).
fn write_tiff_16bit_lossless(
    path: &Path,
    width: u32,
    height: u32,
    encoded_rgb: &[f32],
    icc_bytes: &[u8],
) -> EngineResult<()> {
    let rgb16: Vec<u16> = encoded_rgb
        .par_iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect();

    let file = File::create(path).map_err(EngineError::from_io)?;
    let mut writer = BufWriter::new(file);
    {
        let mut tiff = TiffEncoder::new(&mut writer).map_err(|e| EngineError::Io(e.to_string()))?;
        let mut img = tiff
            .new_image_with_compression::<colortype::RGB16, Deflate>(
                width,
                height,
                Deflate::default(),
            )
            .map_err(|e| EngineError::Io(e.to_string()))?;
        // Orientation = 1 (upright baked pixels, RF24)
        img.encoder()
            .write_tag(Tag::Orientation, 1u16)
            .map_err(|e| EngineError::Io(e.to_string()))?;
        // ICC Profile Tag 34675 (RF15, RF36)
        if !icc_bytes.is_empty() {
            img.encoder()
                .write_tag(Tag::Unknown(34675), icc_bytes)
                .map_err(|e| EngineError::Io(e.to_string()))?;
        }
        img.write_data(&rgb16)
            .map_err(|e| EngineError::Io(e.to_string()))?;
    }
    writer.flush().map_err(EngineError::from_io)?;
    writer
        .into_inner()
        .map_err(|e| EngineError::from_io(e.into_error()))?
        .sync_all()
        .map_err(EngineError::from_io)?;
    Ok(())
}

/// Writes 8-bit PNG preserving alpha transparency if present + embedded ICC profile (Table 10, RF36).
fn write_png_8bit(
    path: &Path,
    width: u32,
    height: u32,
    encoded_rgb: &[f32],
    alpha: Option<&[f32]>,
    icc_bytes: &[u8],
) -> EngineResult<()> {
    let file = File::create(path).map_err(EngineError::from_io)?;
    let mut writer = BufWriter::new(file);
    {
        let mut info = png::Info::with_size(width, height);
        info.bit_depth = png::BitDepth::Eight;
        info.color_type = if alpha.is_some() {
            png::ColorType::Rgba
        } else {
            png::ColorType::Rgb
        };
        if !icc_bytes.is_empty() {
            info.icc_profile = Some(Cow::Borrowed(icc_bytes));
        }

        let mut encoder = png::Encoder::with_info(&mut writer, info)
            .map_err(|e| EngineError::Io(e.to_string()))?;
        encoder.set_compression(png::Compression::Default);
        let mut png_writer = encoder
            .write_header()
            .map_err(|e| EngineError::Io(e.to_string()))?;

        let pixels = match alpha {
            None => quantize_u8(encoded_rgb),
            Some(a_slice) => {
                let mut rgba8 = vec![0u8; a_slice.len() * 4];
                rgba8
                    .par_chunks_mut(4)
                    .zip(encoded_rgb.par_chunks(3))
                    .zip(a_slice.par_iter())
                    .for_each(|((dst, px), &a)| {
                        dst[0] = to_u8(px[0]);
                        dst[1] = to_u8(px[1]);
                        dst[2] = to_u8(px[2]);
                        dst[3] = to_u8(a);
                    });
                rgba8
            }
        };
        png_writer
            .write_image_data(&pixels)
            .map_err(|e| EngineError::Io(e.to_string()))?;
    }
    writer.flush().map_err(EngineError::from_io)?;
    writer
        .into_inner()
        .map_err(|e| EngineError::from_io(e.into_error()))?
        .sync_all()
        .map_err(EngineError::from_io)?;
    Ok(())
}

/// Verifies written temp export is non-empty, passes magic-byte check, and matches expected dimensions (RF37).
fn validate_written_export(
    temp_path: &Path,
    expected_format: ExportFormat,
    expected_w: u32,
    expected_h: u32,
) -> EngineResult<()> {
    let meta = std::fs::metadata(temp_path).map_err(EngineError::from_io)?;
    if meta.len() < 32 {
        return Err(EngineError::ExportValidationFailed {
            detail: "El archivo exportado está vacío o incompleto".into(),
        });
    }
    let detected = detect_and_validate_format(temp_path)?;
    let matches_fmt = matches!(
        (expected_format, detected),
        (ExportFormat::Jpeg, crate::decode::ImageFormatKind::Jpeg)
            | (ExportFormat::Png8, crate::decode::ImageFormatKind::Png)
            | (ExportFormat::Tiff16, crate::decode::ImageFormatKind::Tiff)
    );
    if !matches_fmt {
        return Err(EngineError::ExportValidationFailed {
            detail: "La cabecera del archivo exportado no coincide con el formato solicitado".into(),
        });
    }
    let (w, h) = image::image_dimensions(temp_path).map_err(|e| {
        EngineError::ExportValidationFailed {
            detail: format!("No se pudieron verificar dimensiones del archivo exportado: {}", e),
        }
    })?;
    if w != expected_w || h != expected_h {
        return Err(EngineError::ExportValidationFailed {
            detail: format!(
                "Dimensiones verificadas ({}x{}) difieren de las esperadas ({}x{})",
                w, h, expected_w, expected_h
            ),
        });
    }
    Ok(())
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn quantize_u8(values: &[f32]) -> Vec<u8> {
    values.par_iter().map(|&v| to_u8(v)).collect()
}

fn replace_forbidden_filename_chars(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            other => other,
        })
        .collect()
}

/// Output file stem: original name + optional suffix, always valid as a Windows filename.
fn planned_stem(original_stem: &str, name_suffix: &str) -> String {
    let base = sanitize_filename_stem(original_stem);
    if name_suffix.trim().is_empty() {
        return base;
    }
    sanitize_filename_stem(&format!("{}{}", base, name_suffix))
}

fn sanitize_filename_stem(raw: &str) -> String {
    let cleaned = replace_forbidden_filename_chars(raw);
    // Windows silently drops trailing dots/spaces, which would make the planned name differ from the real one.
    let trimmed = cleaned.trim_start().trim_end_matches([' ', '.']);
    let device = trimmed.split('.').next().unwrap_or("").to_ascii_uppercase();
    let is_reserved = matches!(device.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (device.len() == 4
            && (device.starts_with("COM") || device.starts_with("LPT"))
            && device.ends_with(|c: char| c.is_ascii_digit()));
    if is_reserved {
        return format!("_{}", trimmed);
    }
    if trimmed.is_empty() {
        "foto".to_string()
    } else {
        trimmed.to_string()
    }
}
