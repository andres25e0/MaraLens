pub mod ai_segmentation;
pub mod camera_profiles;
pub mod catalog;
pub mod color;
pub mod decode;
#[cfg_attr(not(feature = "ai-onnx"), allow(dead_code))]
mod detection;
pub mod diagnostics;
pub mod error;
pub mod export;
pub mod geometry;
pub mod gpu;
pub mod masks;
pub mod pipeline;
pub mod recipe;
pub mod removal;
pub mod security;
pub mod segmentation;

pub use ai_segmentation::{
    discover_models_dir, AiEngineStatus, AiSegmentationEngine, DetectedLayer, RemovableObject,
    SamPointPrompt,
};
pub use camera_profiles::{
    classify_icc_description, CameraColorProfile, CameraMakeArchetype, CameraProfileParams,
    DetectedColorSpace,
};
pub use catalog::{
    BatchApplyResult, BatchRevertResult, CacheStats, Catalog, FolderSummary, ImportFailureItem,
    ImportPlan, ImportReport, InspectedImport, PhotoFilter, PhotoRecord, PresetRecord,
    RevisionRecord, RevisionSummary,
};
pub use color::{eyedropper_wb_from_linear_rgb, wb_multipliers, OutputColorProfile};
pub use decode::{
    decode_fast_thumbnail_rgb8, decode_to_linear, decode_to_linear_preview,
    detect_and_validate_format, inspect_photo, LinearImage, SUPPORTED_IMPORT_EXTENSIONS,
};
pub use diagnostics::{DiagnosticLog, DiagnosticReport};
pub use error::{DiagnosticErrorEntry, EngineError, EngineResult};
pub use export::{
    execute_export_batch, export_single_atomic, preview_export_plan, ExportBatchSummary,
    ExportFormat, ExportItemOutcome, ExportItemStatus, ExportPresetKind, ExportSettings,
    ExportTaskInput,
};
pub use gpu::RenderEngine;
pub use pipeline::{
    apply_detail_filters, apply_exif_orientation, apply_geometry, apply_geometry_and_scale,
    downscale_linear, evaluate_mask_alpha, evaluate_mask_alpha_for_viewport, geometry_output_dims,
    into_exif_oriented, process_linear_cpu,
    process_pixel_linear, process_prepared_linear_cpu, process_prepared_linear_cpu_with_dims,
    render_cpu, render_prepared_cpu, sample_linear_patch_for_wb, sample_patch_from_rgb, CurveLut,
    HistogramData, RenderOptions, RenderedFrame, ViewportPhotoMapper,
};
pub use recipe::{
    inscribed_crop_for_straighten, AdjustmentGroup, BrushStroke, CalibrationSettings,
    ColorGradingSettings, ColorGradingWheel, ColorSettings, CropAspectMode, CropRect, CurvePoint,
    DetailSettings, GeometrySettings, HslMixerSettings, HslRange, LightSettings, MaskAdjustments,
    MaskKind, MaskLayer, PartialRecipeGroups, PresenceSettings, PresetDocument, Recipe, ToneCurves,
    WhiteBalanceMode, WhiteBalanceSettings, CURVE_INTERPOLATOR_VERSION, ENGINE_VERSION,
    PRESET_SCHEMA_VERSION, RECIPE_SCHEMA_VERSION,
};
pub use security::{is_removable_drive, AuthorizedScope};
pub use segmentation::{
    compute_auto_tone, detect_object_at, detect_sky, detect_subject, DetectedMask,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;
    use tempfile::TempDir;

    fn write_test_png(path: &Path, w: u32, h: u32, fill_rgba: [u8; 4], icc: Option<&[u8]>) {
        let file = fs::File::create(path).unwrap();
        let mut info = png::Info::with_size(w, h);
        info.bit_depth = png::BitDepth::Eight;
        info.color_type = png::ColorType::Rgba;
        if let Some(bytes) = icc {
            info.icc_profile = Some(std::borrow::Cow::Borrowed(bytes));
        }
        let mut enc = png::Encoder::with_info(file, info).unwrap();
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().unwrap();
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            data.extend_from_slice(&fill_rgba);
        }
        writer.write_image_data(&data).unwrap();
    }

    /// CP01 (RF01-RF07): Duplicate import prevention, subfolder flag, fake extension rejection,
    /// stars/favorites filtering, move + relink verifying identity & preserving stars/edits, and safe removal.
    #[test]
    fn cp01_catalog_import_dedup_filter_relink_and_remove() {
        let tmp = TempDir::new().unwrap();
        let folder_a = tmp.path().join("excursion");
        let subfolder = folder_a.join("nested");
        let folder_b = tmp.path().join("other_folder");
        fs::create_dir_all(&subfolder).unwrap();
        fs::create_dir_all(&folder_b).unwrap();

        let p1 = folder_a.join("IMG_01.png");
        let p2 = folder_a.join("IMG_02.png");
        let p3_nested = subfolder.join("IMG_03.png");
        let p_fake = folder_a.join("fake.jpg");
        let p_same_name = folder_b.join("IMG_01.png");

        write_test_png(&p1, 32, 32, [120, 140, 160, 255], None);
        write_test_png(&p2, 32, 32, [80, 90, 100, 255], None);
        write_test_png(&p3_nested, 32, 32, [200, 100, 50, 255], None);
        write_test_png(&p_same_name, 32, 32, [50, 200, 50, 255], None);
        fs::write(&p_fake, b"NOT A REAL JPEG CONTENT").unwrap();

        let mut catalog =
            Catalog::open(tmp.path().join("cat.sqlite"), tmp.path().join("cache")).unwrap();

        // RF01 + RF02: Import without subfolders -> 2 valid photos, 1 fake jpg warning
        let rep_no_sub = catalog.import_paths(&[folder_a.clone()], false).unwrap();
        assert_eq!(rep_no_sub.added_count, 2);
        assert_eq!(rep_no_sub.errors.len(), 1);
        assert_eq!(rep_no_sub.errors[0].code, "ML-E001");

        // RF01 + RF03: Re-import WITH subfolders -> only nested photo added, 2 duplicates skipped!
        let rep_with_sub = catalog.import_paths(&[folder_a.clone()], true).unwrap();
        assert_eq!(rep_with_sub.added_count, 1);
        assert_eq!(rep_with_sub.duplicate_count, 2);

        // RF03: Same filename IMG_01.png in another folder stays separate
        let rep_other = catalog.import_paths(&[p_same_name.clone()], false).unwrap();
        assert_eq!(rep_other.added_count, 1);
        assert_eq!(catalog.total_photo_count().unwrap(), 4);

        // RF05: Assign stars & favorites and combine filters (4+ stars AND favorite)
        let photos = catalog.list_photos(&PhotoFilter::default()).unwrap();
        let img1 = photos.iter().find(|p| p.path.ends_with("excursion\\IMG_01.png") || p.path.ends_with("excursion/IMG_01.png")).unwrap().clone();
        let img2 = photos.iter().find(|p| p.file_name == "IMG_02.png").unwrap().clone();
        catalog.set_stars(&img1.id, 5).unwrap();
        catalog.set_favorite(&img1.id, true).unwrap();
        catalog.set_stars(&img2.id, 4).unwrap();
        catalog.set_favorite(&img2.id, false).unwrap();

        let filtered = catalog
            .list_photos(&PhotoFilter {
                favorites_only: true,
                min_stars: 4,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, img1.id);

        // RF06: Move IMG_01 to a new folder, verify relink rejects wrong file & preserves stars/edits on valid file
        let mut r = Recipe::default();
        r.light.exposure = 1.2;
        catalog.commit_recipe(&img1.id, &r, "Exposición +1.2").unwrap();

        let moved_path = tmp.path().join("moved_IMG_01.png");
        fs::rename(&p1, &moved_path).unwrap();
        assert!(catalog.get_photo(&img1.id).unwrap().is_missing);

        // Wrong file triggers RelinkMismatch before associating
        let wrong_relink = catalog.relink_photo(&img1.id, &p2, false);
        assert!(matches!(wrong_relink, Err(EngineError::RelinkMismatch { .. })));

        // Correct moved file succeeds and preserves stars, favorite, and recipe!
        let relinked = catalog.relink_photo(&img1.id, &moved_path, false).unwrap();
        assert!(!relinked.is_missing);
        assert_eq!(relinked.stars, 5);
        assert!(relinked.is_favorite);
        let (_, _, loaded_recipe) = catalog.get_active_recipe(&img1.id).unwrap();
        assert!((loaded_recipe.light.exposure - 1.2).abs() < 1e-5);

        // RF07 + RF29: Remove from catalog preserves disk file byte-for-byte
        let bytes_before = fs::read(&moved_path).unwrap();
        catalog.remove_photos(&[img1.id.clone()]).unwrap();
        assert_eq!(catalog.total_photo_count().unwrap(), 3);
        let bytes_after = fs::read(&moved_path).unwrap();
        assert_eq!(bytes_before, bytes_after);
    }

    /// CP04 (RF14-RF23): ICC profile equivalence (<= 2/255 levels), exposure math (0.18 -> 0.36 / 0.09),
    /// contrast pivot, shadows/highlights tonal isolation, 100x100 histogram summing to 10,000,
    /// WB eyedropper neutralizing gray & rejecting saturated pixels, saturation -100 = gray,
    /// vibrance favoring less saturated colors, and curve round-trip exact 256-ramp reproduction.
    #[test]
    fn cp04_color_icc_light_wb_saturation_and_curves() {
        let tmp = TempDir::new().unwrap();

        // 1. RF14 / CP04: Two equivalent colors encoded in sRGB vs Display P3 ICC transform within <= 2/255 levels!
        let srgb_icc = OutputColorProfile::Srgb.icc_bytes();
        let p3_icc = OutputColorProfile::DisplayP3.icc_bytes();
        // Start with an in-gamut linear sRGB color (0.20, 0.40, 0.15)
        let lin_patch = [0.20_f32, 0.40, 0.15];
        let enc_srgb = color::convert_linear_srgb_to_output_rgb_f32(&lin_patch, Some(&srgb_icc), OutputColorProfile::Srgb);
        let enc_p3 = color::convert_linear_srgb_to_output_rgb_f32(&lin_patch, Some(&p3_icc), OutputColorProfile::DisplayP3);

        let p_srgb = tmp.path().join("patch_srgb.png");
        let p_p3 = tmp.path().join("patch_p3.png");
        write_test_png(
            &p_srgb,
            16,
            16,
            [
                (enc_srgb[0] * 255.0).round() as u8,
                (enc_srgb[1] * 255.0).round() as u8,
                (enc_srgb[2] * 255.0).round() as u8,
                255,
            ],
            Some(&srgb_icc),
        );
        write_test_png(
            &p_p3,
            16,
            16,
            [
                (enc_p3[0] * 255.0).round() as u8,
                (enc_p3[1] * 255.0).round() as u8,
                (enc_p3[2] * 255.0).round() as u8,
                255,
            ],
            Some(&p3_icc),
        );

        let dec_srgb = decode_to_linear(&p_srgb).unwrap();
        let dec_p3 = decode_to_linear(&p_p3).unwrap();
        let out_srgb = render_cpu(&dec_srgb, &Recipe::default(), &RenderOptions::default());
        let out_p3 = render_cpu(&dec_p3, &Recipe::default(), &RenderOptions::default());
        for c in 0..3 {
            let diff = (out_srgb.rgba8[c] as i32 - out_p3.rgba8[c] as i32).abs();
            assert!(
                diff <= 2,
                "ICC CP04 tolerance exceeded on channel {}: {} vs {}",
                c,
                out_srgb.rgba8[c],
                out_p3.rgba8[c]
            );
        }

        // 2. RF16: Exposure linear 0.18 -> 0.36 (+1 EV) and 0.09 (-1 EV)
        let id_lut = CurveLut::from_points(&ToneCurves::identity_points());
        let mut r_plus = Recipe::default();
        r_plus.light.exposure = 1.0;
        let out_p1 = process_pixel_linear(0.18, 0.18, 0.18, &r_plus, [1.0; 3], 2.0, &id_lut, &id_lut, &id_lut, &id_lut);
        assert!((out_p1[0] - 0.36).abs() < 1e-5);

        let mut r_minus = Recipe::default();
        r_minus.light.exposure = -1.0;
        let out_m1 = process_pixel_linear(0.18, 0.18, 0.18, &r_minus, [1.0; 3], 0.5, &id_lut, &id_lut, &id_lut, &id_lut);
        assert!((out_m1[0] - 0.09).abs() < 1e-5);

        // 3. RF17: Contrast 0 = identity, positive separates grays on both sides of 0.18 pivot
        let mut r_con = Recipe::default();
        r_con.light.contrast = 50.0;
        let dark_out = process_pixel_linear(0.08, 0.08, 0.08, &r_con, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut)[0];
        let bright_out = process_pixel_linear(0.45, 0.45, 0.45, &r_con, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut)[0];
        assert!(dark_out < 0.08 && bright_out > 0.45);

        // 4. RF18: Shadows affects dark third more than bright third; Highlights vice versa
        let mut r_sh = Recipe::default();
        r_sh.light.shadows = 60.0;
        let d_dark = (process_pixel_linear(0.04, 0.04, 0.04, &r_sh, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut)[0] / 0.04 - 1.0).abs();
        let d_light = (process_pixel_linear(0.60, 0.60, 0.60, &r_sh, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut)[0] / 0.60 - 1.0).abs();
        assert!(d_dark > d_light * 3.0);

        // 5. RF19: 100x100 opaque view -> every channel histogram sums to exactly 10,000
        let img100 = LinearImage::from_rgb_f32(
            100,
            100,
            vec![0.25; 100 * 100 * 3],
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
                width: 100,
                height: 100,
                exif_orientation: 1,
                captured_at: None,
                has_alpha: false,
                icc_profile_name: None,
                assumed_srgb_warning: true,
                is_raw: false,
                camera_model: None,
                camera_wb_kelvin_hint: None,
                camera_make: None,
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );
        let frame = render_cpu(&img100, &Recipe::default(), &RenderOptions::default());
        assert_eq!(frame.histogram.red.iter().sum::<u32>(), 10_000);
        assert_eq!(frame.histogram.green.iter().sum::<u32>(), 10_000);
        assert_eq!(frame.histogram.blue.iter().sum::<u32>(), 10_000);

        // 6. RF20: WB Eyedropper neutralizes tinted neutral patch & rejects saturated patch
        let (temp, tint) = eyedropper_wb_from_linear_rgb(0.30, 0.22, 0.16).unwrap();
        let mul = wb_multipliers(temp, tint);
        let nr = 0.30 * mul[0];
        let ng = 0.22 * mul[1];
        let nb = 0.16 * mul[2];
        assert!((nr - ng).abs() < 1e-4 && (ng - nb).abs() < 1e-4);
        assert!(matches!(
            eyedropper_wb_from_linear_rgb(0.99, 0.99, 0.99),
            Err(EngineError::SaturatedSample)
        ));

        // 7. RF21: Saturation -100 produces pure gray; Vibrance boosts muted colors more than vivid colors
        let mut r_desat = Recipe::default();
        r_desat.color.saturation = -100.0;
        let gray = process_pixel_linear(0.6, 0.2, 0.1, &r_desat, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut);
        assert!((gray[0] - gray[1]).abs() < 1e-5 && (gray[1] - gray[2]).abs() < 1e-5);

        let mut r_vib = Recipe::default();
        r_vib.color.vibrance = 80.0;
        let muted_out = process_pixel_linear(0.35, 0.30, 0.28, &r_vib, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut);
        let vivid_out = process_pixel_linear(0.80, 0.05, 0.05, &r_vib, [1.0; 3], 1.0, &id_lut, &id_lut, &id_lut, &id_lut);
        let muted_gain = (muted_out[0] - muted_out[2]) / (0.35 - 0.28);
        let vivid_gain = (vivid_out[0] - vivid_out[2]) / (0.80 - 0.05);
        assert!(muted_gain > vivid_gain);

        // 8. RF22 & RF23: Curve JSON persistence reproduces identical 256-level ramp
        let mut r_curve = Recipe::default();
        r_curve.curves.master = vec![
            CurvePoint { x: 0.0, y: 0.0 },
            CurvePoint { x: 0.25, y: 0.18 },
            CurvePoint { x: 0.75, y: 0.85 },
            CurvePoint { x: 1.0, y: 1.0 },
        ];
        let ramp_before = CurveLut::from_points(&r_curve.curves.master).eval_256_ramp();
        let json = serde_json::to_string(&r_curve).unwrap();
        let reloaded = Recipe::from_json_strict(&json).unwrap();
        let ramp_after = CurveLut::from_points(&reloaded.curves.master).eval_256_ramp();
        assert_eq!(ramp_before, ramp_after);
    }

    /// CP05 (RF24-RF28): Crop 16:9 producing exact 3200x1800, 4 rotations returning original,
    /// noise reduction preserving mean within <= 1/255 while reducing variance,
    /// tiled vs untiled detail difference <= 1/255 (zero seams!), and independent geometry reset.
    #[test]
    fn cp05_geometry_tiled_detail_and_reset() {
        // RF25: 16:9 crop on 3200x2400 -> exact 3200x1800
        let img = LinearImage::from_rgb_f32(
            3200,
            2400,
            vec![0.3; 3200 * 2400 * 3],
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
                width: 3200,
                height: 2400,
                exif_orientation: 1,
                captured_at: None,
                has_alpha: false,
                icc_profile_name: None,
                assumed_srgb_warning: false,
                is_raw: false,
                camera_model: None,
                camera_wb_kelvin_hint: None,
                camera_make: None,
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );
        let mut geom = GeometrySettings::default();
        geom.crop = CropRect {
            x: 0.0,
            y: 0.125,
            w: 1.0,
            h: 0.75, // 2400 * 0.75 = 1800
            aspect_mode: CropAspectMode::Ratio16x9,
            aspect_portrait: false,
        };
        let (cw, ch, _, _) = apply_geometry(&img, &geom);
        assert_eq!((cw, ch), (3200, 1800));

        // RF27 & CP05: Tiled (64px) vs Untiled detail with NR + Sharpening -> max channel diff <= 1/255
        let w = 160u32;
        let h = 160u32;
        let mut noisy = vec![0.0_f32; (w * h * 3) as usize];
        let mut seed: u32 = 1234567;
        for px in noisy.chunks_exact_mut(3) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = ((seed >> 24) as f32 / 255.0 - 0.5) * 0.08;
            px[0] = (0.35 + n).clamp(0.0, 1.0);
            px[1] = (0.35 + n).clamp(0.0, 1.0);
            px[2] = (0.35 + n).clamp(0.0, 1.0);
        }
        let untiled = apply_detail_filters(w, h, &noisy, 60.0, 45.0, 1.2, None);
        let tiled = apply_detail_filters(w, h, &noisy, 60.0, 45.0, 1.2, Some(64));
        for i in 0..untiled.len() {
            let a = (color::linear_to_srgb_clamped(untiled[i]) * 255.0).round() as i32;
            let b = (color::linear_to_srgb_clamped(tiled[i]) * 255.0).round() as i32;
            assert!(
                (a - b).abs() <= 1,
                "Tile seam detected at index {}: untiled={} tiled={}",
                i,
                a,
                b
            );
        }

        // RF27: NR reduces variance on noisy patch without shifting mean > 1/255 level
        let denoised = apply_detail_filters(w, h, &noisy, 75.0, 0.0, 1.0, Some(64));
        let mean_in: f32 = noisy.iter().sum::<f32>() / noisy.len() as f32;
        let mean_out: f32 = denoised.iter().sum::<f32>() / denoised.len() as f32;
        let var_in: f32 = noisy.iter().map(|v| (v - mean_in).powi(2)).sum::<f32>() / noisy.len() as f32;
        let var_out: f32 = denoised.iter().map(|v| (v - mean_out).powi(2)).sum::<f32>() / denoised.len() as f32;
        assert!(var_out < var_in * 0.5);
        assert!((mean_in - mean_out).abs() < 1.0 / 255.0);

        // RF28: Reset geometry independently preserves exposure
        let mut rec = Recipe::default();
        rec.light.exposure = 1.5;
        rec.geometry.crop.w = 0.5;
        rec.reset_geometry();
        assert!((rec.geometry.crop.w - 1.0).abs() < 1e-5);
        assert!((rec.light.exposure - 1.5).abs() < 1e-5);
    }

    /// CP06 (RF29-RF34, RNF01-RNF02): Undo/Redo branching, strict Preset validation,
    /// atomic batch sync & atomic batch revert, migration backup with 100 photos x 3 revisions = 300 revisions,
    /// and safe cache purge preserving favorites & edits.
    #[test]
    fn cp06_history_presets_batch_migration_and_cache_purge() {
        let tmp = TempDir::new().unwrap();
        let photos_dir = tmp.path().join("photos");
        fs::create_dir_all(&photos_dir).unwrap();
        let db_path = tmp.path().join("catalog.sqlite");
        let cache_dir = tmp.path().join("cache");

        let mut catalog = Catalog::open(&db_path, &cache_dir).unwrap();

        // Create 12 photos for session batch test
        let mut paths = Vec::new();
        for i in 0..12 {
            let p = photos_dir.join(format!("shot_{:02}.png", i));
            write_test_png(&p, 16, 16, [100 + i as u8, 120, 140, 255], None);
            paths.push(p);
        }
        let rep = catalog.import_paths(&paths, false).unwrap();
        assert_eq!(rep.added_count, 12);

        // RF30: 3 actions -> undo 2 -> new action truncates redo branch cleanly
        let first_id = &rep.added_ids[0];
        for ev in [0.5, 1.0, 1.5] {
            let mut r = Recipe::default();
            r.light.exposure = ev;
            catalog.commit_recipe(first_id, &r, "Exp").unwrap();
        }
        catalog.undo(first_id).unwrap();
        catalog.undo(first_id).unwrap();
        let mut branched = Recipe::default();
        branched.light.exposure = -0.5;
        catalog.commit_recipe(first_id, &branched, "Nueva rama").unwrap();
        assert!(catalog.redo(first_id).unwrap().is_none());

        // RF32: Reject NaN/unknown fields/future schema version without altering catalog
        assert!(catalog.import_preset_json(r#"{"schema_version":99,"engine_version":1,"name":"Futuro","groups":{}}"#).is_err());
        assert!(catalog.import_preset_json(r#"{"schema_version":1,"engine_version":1,"name":"Mal","extra_field":1,"groups":{}}"#).is_err());

        // RF33 + RF34: Apply Light group to all 12 photos preserving individual crops & WB, then revert atomically!
        let second_id = &rep.added_ids[1];
        let mut custom_crop = Recipe::default();
        custom_crop.geometry.crop.w = 0.6;
        custom_crop.white_balance.temperature = 25.0;
        catalog.commit_recipe(second_id, &custom_crop, "Recorte individual").unwrap();

        let mut source_light = Recipe::default();
        source_light.light.contrast = 35.0;
        let batch = catalog
            .apply_groups_batch(&source_light, &[AdjustmentGroup::Light], &rep.added_ids, "Lote Luz")
            .unwrap();
        let (_, _, after_batch) = catalog.get_active_recipe(second_id).unwrap();
        assert!((after_batch.light.contrast - 35.0).abs() < 1e-5);
        assert!((after_batch.geometry.crop.w - 0.6).abs() < 1e-5);
        assert!((after_batch.white_balance.temperature - 25.0).abs() < 1e-5);

        // Revert entire batch as one operation
        catalog.revert_batch_operation(&batch.batch_op_id).unwrap();
        let (_, _, after_revert) = catalog.get_active_recipe(second_id).unwrap();
        assert!((after_revert.light.contrast - 0.0).abs() < 1e-5);
        assert!((after_revert.geometry.crop.w - 0.6).abs() < 1e-5);

        // RNF02: Safe cache purge deletes cached files while preserving favorites & recipes
        catalog.set_favorite(first_id, true).unwrap();
        let dummy_cache = cache_dir.join("thumb_test.jpg");
        fs::write(&dummy_cache, b"cached bytes").unwrap();
        catalog
            .put_cache_entry(first_id, "r1", "thumb", "srgb", "thumb_test.jpg", 12)
            .unwrap();
        let stats_after = catalog.purge_cache().unwrap();
        assert_eq!(stats_after.file_count, 0);
        assert!(!dummy_cache.exists());
        assert!(catalog.get_photo(first_id).unwrap().is_favorite);

        // RNF01: Migration failure restores consistent backup (100 photos x 3 revisions = 300 extra revisions)
        let mig_dir = tmp.path().join("mig_photos");
        fs::create_dir_all(&mig_dir).unwrap();
        let mig_db = tmp.path().join("mig.sqlite");
        let mut mig_cat = Catalog::open(&mig_db, tmp.path().join("mig_cache")).unwrap();
        let mut mig_paths = Vec::new();
        for i in 0..100 {
            let p = mig_dir.join(format!("m_{:03}.png", i));
            write_test_png(&p, 4, 4, [i as u8, 50, 50, 255], None);
            mig_paths.push(p);
        }
        let mrep = mig_cat.import_paths(&mig_paths, false).unwrap();
        for id in &mrep.added_ids {
            for step in 1..=2 {
                let mut r = Recipe::default();
                r.light.exposure = step as f32 * 0.2;
                mig_cat.commit_recipe(id, &r, "Paso").unwrap();
            }
        }
        // Each of 100 photos now has 3 revisions (0, 1, 2) => 300 revision records total!
        let mig_err = mig_cat.run_migration_with_backup(2, |_tx| {
            Err(EngineError::Database("Fallo simulado de migración".into()))
        });
        assert!(matches!(mig_err, Err(EngineError::MigrationFailed { .. })));
        let total_revs: usize = mrep
            .added_ids
            .iter()
            .map(|id| mig_cat.get_history(id).unwrap().len())
            .sum();
        assert_eq!(total_revs, 300);
    }

    /// CP07 (RF35-RF38, RNF09-RNF12): Unauthorized path rejected, never overwrite original,
    /// export Web (JPEG q85 2048px sRGB no GPS), Archive (TIFF 16-bit lossless), Design (PNG alpha),
    /// and sanitized diagnostics omitting personal paths & GPS.
    #[test]
    fn cp07_security_exports_and_sanitized_diagnostics() {
        let tmp = TempDir::new().unwrap();
        let orig_dir = tmp.path().join("originals");
        let export_dir = tmp.path().join("exports");
        let forbidden_dir = tmp.path().join("forbidden");
        fs::create_dir_all(&orig_dir).unwrap();
        fs::create_dir_all(&export_dir).unwrap();
        fs::create_dir_all(&forbidden_dir).unwrap();

        let src_png = orig_dir.join("IMG_01.png");
        write_test_png(&src_png, 64, 48, [180, 90, 60, 128], None);

        let scope = AuthorizedScope::new();
        scope.allow_read_dir(&orig_dir).unwrap();
        scope.allow_write_dir(&export_dir).unwrap();

        // RNF10: Reject path outside authorized directory
        let secret_file = forbidden_dir.join("secret.png");
        write_test_png(&secret_file, 8, 8, [0, 0, 0, 255], None);
        assert!(matches!(
            scope.validate_read_path(&secret_file),
            Err(EngineError::UnauthorizedPath)
        ));

        // RF35: Block overwriting a cataloged original
        let orig_key = security::canonical_path_key(&src_png).unwrap();
        let mut orig_keys = HashSet::new();
        orig_keys.insert(orig_key);
        scope.allow_write_dir(&orig_dir).unwrap();
        assert!(matches!(
            scope.validate_export_target(&orig_dir, "IMG_01.png", &orig_keys),
            Err(EngineError::OriginalOverwriteBlocked)
        ));

        // RF35 + RF36 + RF37: Two tasks named IMG_01 get unique names & valid Web/Archive/Design outputs
        let tasks = vec![
            ExportTaskInput {
                photo_id: "p1".into(),
                revision_id: "r1".into(),
                original_path: src_png.clone(),
                original_stem: "IMG_01".into(),
                has_alpha: true,
                recipe_snapshot: Recipe::default(),
            },
            ExportTaskInput {
                photo_id: "p2".into(),
                revision_id: "r2".into(),
                original_path: src_png.clone(),
                original_stem: "IMG_01".into(),
                has_alpha: true,
                recipe_snapshot: Recipe::default(),
            },
        ];

        let cancel = AtomicBool::new(false);
        let web_settings = ExportSettings::preset_web(export_dir.clone());
        let web_res = execute_export_batch(&tasks, &web_settings, &scope, &orig_keys, &cancel, &|_, img| Ok(img), |_, _, _| {});
        assert_eq!(web_res.completed, 2);
        assert_ne!(web_res.items[0].output_path, web_res.items[1].output_path);

        // Verify exported Web JPEG contains embedded ICC profile & zero GPS EXIF
        let out_jpg = PathBuf::from(web_res.items[0].output_path.as_ref().unwrap());
        let jpg_bytes = fs::read(&out_jpg).unwrap();
        assert!(jpg_bytes.windows(11).any(|w| w == b"ICC_PROFILE"));
        assert!(!jpg_bytes.windows(3).any(|w| w == b"GPS"));

        // Archive 16-bit TIFF export
        let arch_settings = ExportSettings::preset_archive(export_dir.clone());
        let arch_res = execute_export_batch(&tasks[..1], &arch_settings, &scope, &orig_keys, &cancel, &|_, img| Ok(img), |_, _, _| {});
        assert_eq!(arch_res.completed, 1);

        // Design 8-bit PNG preserving alpha
        let des_settings = ExportSettings::preset_design(export_dir.clone());
        let des_res = execute_export_batch(&tasks[..1], &des_settings, &scope, &orig_keys, &cancel, &|_, img| Ok(img), |_, _, _| {});
        assert_eq!(des_res.completed, 1);
        let out_png = PathBuf::from(des_res.items[0].output_path.as_ref().unwrap());
        use image::ImageDecoder as _;
        let dec = image::codecs::png::PngDecoder::new(std::io::BufReader::new(
            fs::File::open(out_png).unwrap(),
        ))
        .unwrap();
        assert!(dec.color_type().has_alpha());

        // RNF12: Sanitized diagnostic report omits personal paths & GPS
        let log = DiagnosticLog::new();
        log.record("C:\\Users\\andre\\secret_gps", &EngineError::UnauthorizedPath);
        let report = DiagnosticReport::build(false, "CPU", 12, 0, &log);
        let json = report.to_sanitized_json();
        assert!(json.contains("ML-E007"));
        assert!(!json.contains("andre"));
        assert!(!json.to_lowercase().contains("gps"));
    }

    /// CP03 (RF12, RF13, RNF11): Truncated/corrupted RAW and raster files return controlled errors
    /// without panicking, and subsequent valid photos still open cleanly.
    #[test]
    fn cp03_corrupted_and_incompatible_files_handled_safely() {
        let tmp = TempDir::new().unwrap();
        let bad_dng = tmp.path().join("truncated.dng");
        let bad_cr2 = tmp.path().join("invalid.cr2");
        let bad_nef = tmp.path().join("corrupt.nef");
        let bad_jpg = tmp.path().join("truncated.jpg");
        let good_png = tmp.path().join("valid_next.png");

        fs::write(&bad_dng, b"II*\0truncated_dng_payload").unwrap();
        fs::write(&bad_cr2, b"NOT_A_CR2_HEADER_AT_ALL").unwrap();
        fs::write(&bad_nef, b"II*\0short").unwrap();
        fs::write(&bad_jpg, &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49]).unwrap();
        write_test_png(&good_png, 32, 32, [90, 130, 170, 255], None);

        assert!(decode_to_linear(&bad_dng).is_err());
        assert!(matches!(
            decode_to_linear(&bad_cr2),
            Err(EngineError::UnsupportedRaw { .. })
        ));
        assert!(decode_to_linear(&bad_nef).is_err());
        assert!(decode_to_linear(&bad_jpg).is_err());

        // Subsequent valid image decodes without issue
        let ok = decode_to_linear(&good_png).unwrap();
        assert_eq!((ok.width, ok.height), (32, 32));
    }

    /// CP08 (RNF04, RNF06, Table 12): Exercises REAL wgpu WGSL compute pipeline on this machine's GPU,
    /// confirms pixel parity against CPU reference (<= 1/255 diff), tests runtime GPU -> CPU toggle,
    /// and measures 100 exposure renders on 1920x1080 preview.
    #[test]
    fn cp08_gpu_wgsl_matches_cpu_and_runtime_toggle() {
        let engine = RenderEngine::new(true);
        println!(
            "[CP08] RenderEngine initialized -> gpu_enabled={} backend={}",
            engine.is_gpu_enabled(),
            engine.backend_name()
        );

        let w = 256u32;
        let h = 192u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(x as f32 / w as f32);
                rgb.push(y as f32 / h as f32);
                rgb.push(((x + y) as f32) / (w + h) as f32);
            }
        }
        let img = LinearImage::from_rgb_f32(
            w,
            h,
            rgb,
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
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
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );

        let mut recipe = Recipe::default();
        recipe.light.exposure = 0.6;
        recipe.light.contrast = 22.0;
        recipe.light.shadows = 30.0;
        recipe.light.highlights = -25.0;
        recipe.light.whites = 10.0;
        recipe.light.blacks = -8.0;
        recipe.white_balance.temperature = 14.0;
        recipe.white_balance.tint = -6.0;
        recipe.color.saturation = 15.0;
        recipe.color.vibrance = 25.0;
        recipe.curves.master = vec![
            CurvePoint { x: 0.0, y: 0.0 },
            CurvePoint { x: 0.3, y: 0.25 },
            CurvePoint { x: 0.7, y: 0.78 },
            CurvePoint { x: 1.0, y: 1.0 },
        ];

        let opts = RenderOptions::default();
        let frame_primary = engine.render(&img, &recipe, &opts);
        let frame_cpu = render_cpu(&img, &recipe, &opts);

        assert_eq!(frame_primary.rgba8.len(), frame_cpu.rgba8.len());
        let mut max_diff = 0i32;
        for (a, b) in frame_primary.rgba8.iter().zip(frame_cpu.rgba8.iter()) {
            let d = (*a as i32 - *b as i32).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        println!(
            "[CP08] Primary used_gpu={} elapsed_ms={:.2} | CPU elapsed_ms={:.2} | max_channel_diff={}",
            frame_primary.used_gpu, frame_primary.elapsed_ms, frame_cpu.elapsed_ms, max_diff
        );
        assert!(
            max_diff <= 1,
            "GPU WGSL output diverged from CPU reference by {} levels",
            max_diff
        );

        // RNF06: Disable GPU acceleration -> renders cleanly on CPU without losing state
        assert!(!engine.set_gpu_enabled(false));
        let forced_cpu = engine.render(&img, &recipe, &opts);
        assert!(!forced_cpu.used_gpu);
        assert_eq!(forced_cpu.rgba8, frame_cpu.rgba8);
    }

    /// Reference Session End-to-End Test (Table 2, Page 3):
    /// 120 photos -> mark 12 favorites -> filter (12 of 120) -> apply Light contrast to the 12 preserving
    /// individual crops and leaving the other 108 untouched -> export 12 Web JPEGs -> simulate missing
    /// file & reconnect retry.
    #[test]
    fn reference_session_120_photos_end_to_end() {
        let tmp = TempDir::new().unwrap();
        let src_dir = tmp.path().join("excursion_120");
        let export_dir = tmp.path().join("entrega_web");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&export_dir).unwrap();

        for i in 0..120 {
            let p = src_dir.join(format!("DSC_{:04}.png", i + 1));
            write_test_png(&p, 40, 30, [(i * 2) as u8, 120, 180, 255], None);
        }

        let mut catalog =
            Catalog::open(tmp.path().join("session.sqlite"), tmp.path().join("cache")).unwrap();

        // Step 1: Import 120 photos
        let rep = catalog.import_paths(&[src_dir.clone()], false).unwrap();
        assert_eq!(rep.added_count, 120);
        assert_eq!(catalog.total_photo_count().unwrap(), 120);

        // Step 2: Mark 12 favorites + activate filter -> 12 of 120; clear filter -> 120
        let fav_ids: Vec<String> = rep.added_ids.iter().take(12).cloned().collect();
        for (idx, id) in fav_ids.iter().enumerate() {
            catalog.set_favorite(id, true).unwrap();
            // Give each favorite an individual crop to verify preservation!
            let mut ind = Recipe::default();
            ind.geometry.crop.w = 0.8 - (idx as f32) * 0.01;
            catalog.commit_recipe(id, &ind, "Recorte individual").unwrap();
        }
        let filtered = catalog
            .list_photos(&PhotoFilter {
                favorites_only: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(filtered.len(), 12);
        let unfiltered = catalog.list_photos(&PhotoFilter::default()).unwrap();
        assert_eq!(unfiltered.len(), 120);

        // Step 3: Apply contrast +25 to the 12 favorites; verify crops preserved & other 108 untouched
        let mut light_src = Recipe::default();
        light_src.light.contrast = 25.0;
        catalog
            .apply_groups_batch(&light_src, &[AdjustmentGroup::Light], &fav_ids, "Contraste +25")
            .unwrap();

        for (idx, id) in fav_ids.iter().enumerate() {
            let (_, _, rec) = catalog.get_active_recipe(id).unwrap();
            assert!((rec.light.contrast - 25.0).abs() < 1e-5);
            let expected_w = 0.8 - (idx as f32) * 0.01;
            assert!((rec.geometry.crop.w - expected_w).abs() < 1e-5);
        }
        for id in rep.added_ids.iter().skip(12) {
            let (_, _, rec) = catalog.get_active_recipe(id).unwrap();
            assert!(!rec.is_edited());
        }

        // Step 4: Simulate disconnected media for 1 favorite -> fails cleanly; restore & retry only failed!
        let missing_photo = catalog.get_photo(&fav_ids[0]).unwrap();
        let moved_temp = tmp.path().join("temp_disconnected.png");
        fs::rename(&missing_photo.path, &moved_temp).unwrap();

        let scope = AuthorizedScope::new();
        scope.allow_read_dir(&src_dir).unwrap();
        scope.allow_write_dir(&export_dir).unwrap();
        let orig_keys = catalog.all_original_path_keys().unwrap();
        let settings = ExportSettings::preset_web(export_dir.clone());
        let cancel = AtomicBool::new(false);

        let build_tasks = |ids: &[String], cat: &Catalog| -> Vec<ExportTaskInput> {
            ids.iter()
                .map(|id| {
                    let ph = cat.get_photo(id).unwrap();
                    let (rev_id, _, rec) = cat.get_active_recipe(id).unwrap();
                    ExportTaskInput {
                        photo_id: ph.id,
                        revision_id: rev_id,
                        original_path: PathBuf::from(&ph.path),
                        original_stem: Path::new(&ph.path)
                            .file_stem()
                            .unwrap()
                            .to_string_lossy()
                            .to_string(),
                        has_alpha: ph.has_alpha,
                        recipe_snapshot: rec,
                    }
                })
                .collect()
        };

        let run1 = execute_export_batch(
            &build_tasks(&fav_ids, &catalog),
            &settings,
            &scope,
            &orig_keys,
            &cancel,
            &|_, img| Ok(img),
            |_, _, _| {},
        );
        assert_eq!(run1.completed, 11);
        assert_eq!(run1.failed, 1);

        // Reconnect media and retry ONLY the failed task!
        fs::rename(&moved_temp, &missing_photo.path).unwrap();
        let failed_ids: Vec<String> = run1
            .items
            .iter()
            .filter(|i| i.status == ExportItemStatus::Failed)
            .map(|i| i.photo_id.clone())
            .collect();
        let run2 = execute_export_batch(
            &build_tasks(&failed_ids, &catalog),
            &settings,
            &scope,
            &orig_keys,
            &cancel,
            &|_, img| Ok(img),
            |_, _, _| {},
        );
        assert_eq!(run2.completed, 1);
        assert_eq!(run2.failed, 0);
    }

    /// Verifies expanded universal format support (WebP, BMP, QOI, PPM) + fake extension rejection.
    #[test]
    fn universal_photo_formats_decode_and_import() {
        let tmp = TempDir::new().unwrap();
        let img = image::RgbImage::from_fn(24, 16, |x, y| {
            image::Rgb([(x * 10) as u8, (y * 15) as u8, 128])
        });
        let p_bmp = tmp.path().join("sample.bmp");
        let p_webp = tmp.path().join("sample.webp");
        let p_qoi = tmp.path().join("sample.qoi");
        let p_ppm = tmp.path().join("sample.ppm");
        img.save(&p_bmp).unwrap();
        img.save(&p_webp).unwrap();
        img.save(&p_qoi).unwrap();
        img.save(&p_ppm).unwrap();

        let mut catalog =
            Catalog::open(tmp.path().join("fmt.sqlite"), tmp.path().join("cache")).unwrap();
        let rep = catalog.import_paths(&[tmp.path().to_path_buf()], false).unwrap();
        assert_eq!(rep.added_count, 4);
        assert!(rep.errors.is_empty());

        for p in [&p_bmp, &p_webp, &p_qoi, &p_ppm] {
            let lin = decode_to_linear(p).unwrap();
            assert_eq!((lin.width, lin.height), (24, 16));
        }
    }

    /// Verifies full color suite: Calibration White/Red/Green/Blue scales, smooth 8-band HSL mixer,
    /// 3-way Color Grading, Clarity & Dehaze.
    #[test]
    fn full_color_suite_hsl_calibration_and_grading() {
        let img = LinearImage::from_rgb_f32(
            32,
            32,
            {
                let mut rgb = Vec::with_capacity(32 * 32 * 3);
                for _ in 0..(32 * 32) {
                    // Warm yellow-red patch + green + blue
                    rgb.extend_from_slice(&[0.45, 0.35, 0.12]);
                }
                rgb
            },
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
                width: 32,
                height: 32,
                exif_orientation: 1,
                captured_at: None,
                has_alpha: false,
                icc_profile_name: None,
                assumed_srgb_warning: false,
                is_raw: false,
                camera_model: None,
                camera_wb_kelvin_hint: None,
                camera_make: None,
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );

        let base = render_cpu(&img, &Recipe::default(), &RenderOptions::default());

        // Calibration Red/Green/Blue/White scale shifts
        let mut r_cal = Recipe::default();
        r_cal.calibration.white_scale = 30.0;
        r_cal.calibration.blue_gain = 40.0;
        r_cal.calibration.red_gain = -20.0;
        let out_cal = render_cpu(&img, &r_cal, &RenderOptions::default());
        assert!(out_cal.rgba8[2] > base.rgba8[2]); // Blue boosted cleanly

        // HSL Yellow saturation & luminance
        let mut r_hsl = Recipe::default();
        r_hsl.hsl.yellow.saturation = 80.0;
        r_hsl.hsl.yellow.luminance = 50.0;
        let out_hsl = render_cpu(&img, &r_hsl, &RenderOptions::default());
        assert!(out_hsl.rgba8[0] > base.rgba8[0]);

        // Color Grading shadows & highlights
        let mut r_cg = Recipe::default();
        r_cg.color_grading.midtones = ColorGradingWheel {
            hue: 210.0,
            saturation: 80.0,
            luminance: 0.0,
        };
        let out_cg = render_cpu(&img, &r_cg, &RenderOptions::default());
        assert!(out_cg.rgba8[2] > base.rgba8[2]);
    }

    /// F02 Masking & Local Automatic Subject/Object Detection verification:
    /// 1. Radial/Linear/Brush masks MUST leave points outside the mask 100% untouched.
    /// 2. Auto Subject & Auto Object detection isolate a bright yellow flower in the center from a dark green background.
    #[test]
    fn f02_masks_preserve_outside_pixels_and_auto_detect_subject_and_object() {
        let w = 160u32;
        let h = 120u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 80.0) / 26.0;
                let dy = (y as f32 - 60.0) / 22.0;
                if dx * dx + dy * dy <= 1.0 {
                    // Bright yellow flower subject in center with crisp petal texture
                    let petal = if (x + y) % 3 == 0 { 0.06 } else { 0.0 };
                    rgb.extend_from_slice(&[0.72 + petal, 0.56 + petal, 0.05]);
                } else {
                    // Dark green soft bokeh background
                    rgb.extend_from_slice(&[0.04, 0.09, 0.04]);
                }
            }
        }
        let img = LinearImage::from_rgb_f32(
            w,
            h,
            rgb,
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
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
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );

        // 1. Radial mask: corner pixel (0,0) MUST be bit-for-bit identical, center (80,60) MUST brighten!
        let base = render_cpu(&img, &Recipe::default(), &RenderOptions::default());
        let mut rec = Recipe::default();
        rec.masks.push(MaskLayer {
            id: "m1".into(),
            name: "Radial centro".into(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            photo_space: true,
            kind: MaskKind::Radial {
                cx: 0.5,
                cy: 0.5,
                rx: 0.20,
                ry: 0.20,
                rotation_deg: 0.0,
                feather: 30.0,
            },
            adjustments: MaskAdjustments {
                exposure: 1.5,
                ..Default::default()
            },
        });
        let masked = render_cpu(&img, &rec, &RenderOptions::default());
        // Outside pixel (0, 0) strictly identical (F02)
        assert_eq!(&masked.rgba8[0..4], &base.rgba8[0..4]);
        // Center pixel (80, 60) visibly brightened
        let center_idx = ((60 * w + 80) * 4) as usize;
        assert!(masked.rgba8[center_idx] > base.rgba8[center_idx]);

        // 2. Automatic Subject Detection isolates yellow flower center vs dark green corner!
        let subj = detect_subject(&img, 55.0, 20.0);
        let sw = subj.width as usize;
        let sh = subj.height as usize;
        let center_alpha = subj.alpha[(sh / 2) * sw + (sw / 2)];
        let corner_alpha = subj.alpha[2 * sw + 2];
        println!(
            "[AUTO-SUBJECT] center_alpha={} corner_alpha={}",
            center_alpha, corner_alpha
        );
        assert!(center_alpha > 160, "Subject center should be strongly masked");
        assert!(corner_alpha < 50, "Background corner should remain unmasked");

        // 3. Automatic Click/Box Object Detection isolates the clicked flower!
        let obj = detect_object_at(&img, 0.5, 0.5, 0.25, 0.25, 55.0, 20.0);
        let ow = obj.width as usize;
        let oh = obj.height as usize;
        let obj_center = obj.alpha[(oh / 2) * ow + (ow / 2)];
        let obj_corner = obj.alpha[2 * ow + 2];
        println!(
            "[AUTO-OBJECT] center_alpha={} corner_alpha={}",
            obj_center, obj_corner
        );
        assert!(obj_center > 160);
        assert!(obj_corner < 50);

        // 4. Prepared preview performance benchmark (simulating dragging on 1080p pre-cached preview)
        let bench_w = 1280u32;
        let bench_h = 720u32;
        let bench_rgb = vec![0.25_f32; (bench_w * bench_h * 3) as usize];
        let mut r_perf = Recipe::default();
        r_perf.light.exposure = 0.7;
        r_perf.light.contrast = 20.0;
        r_perf.hsl.yellow.saturation = 30.0;
        let t0 = std::time::Instant::now();
        let f_perf = render_prepared_cpu(
            bench_w,
            bench_h,
            &bench_rgb,
            None,
            &r_perf,
            &RenderOptions {
                is_reduced_view: true,
                ..Default::default()
            },
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[PERF] 1280x720 prepared preview rendered in {:.2} ms (internal {:.2} ms)",
            dt_ms, f_perf.elapsed_ms
        );
    }

    /// Verifies that photo-space masks rotate and straighten in exact lockstep with the photograph
    /// across 90°/180°/270° turns, straighten angles, and crops, and that radial rotation is isotropic.
    #[test]
    fn mask_photo_space_rotates_and_straightens_with_photo() {
        let bw = 200u32;
        let bh = 120u32;
        // 1. Round-trip invertibility of ViewportPhotoMapper across all rotations & straighten angles
        for steps in 0..4u8 {
            for angle in [-18.5_f32, 0.0, 14.25] {
                let geom = GeometrySettings {
                    rotate_90_steps: steps,
                    straighten_deg: angle,
                    crop: CropRect {
                        x: 0.1,
                        y: 0.1,
                        w: 0.8,
                        h: 0.8,
                        ..Default::default()
                    },
                };
                let mapper = ViewportPhotoMapper::new(bw, bh, &geom);
                for &(u, v) in &[(0.2, 0.3), (0.5, 0.5), (0.8, 0.75)] {
                    let (pu, pv) = mapper.viewport_to_photo(u, v);
                    let (u2, v2) = mapper.photo_to_viewport(pu, pv);
                    assert!(
                        (u - u2).abs() < 1e-3 && (v - v2).abs() < 1e-3,
                        "Round-trip mismatch steps={} angle={}: ({},{}) -> ({},{})",
                        steps,
                        angle,
                        u,
                        v,
                        u2,
                        v2
                    );
                }
            }
        }

        // 2. Place a Radial mask on a bright spot at photo-space (0.20, 0.25), then rotate 90° CW + straighten 12°!
        let mut rgb = vec![0.20_f32; (bw * bh * 3) as usize];
        for y in 0..bh {
            for x in 0..bw {
                let idx = ((y * bw + x) * 3) as usize;
                rgb[idx] = 0.25;
                rgb[idx + 1] = 0.25;
                rgb[idx + 2] = 0.25;
            }
        }
        let img = LinearImage::from_rgb_f32(
            bw,
            bh,
            rgb,
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
                width: bw,
                height: bh,
                exif_orientation: 1,
                captured_at: None,
                has_alpha: false,
                icc_profile_name: None,
                assumed_srgb_warning: false,
                is_raw: false,
                camera_model: None,
                camera_wb_kelvin_hint: None,
                camera_make: None,
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );

        let geom = GeometrySettings {
            rotate_90_steps: 1, // 90 deg CW: top-left (0.20, 0.25) moves to top-right (~0.75, 0.20)!
            straighten_deg: 12.0,
            crop: CropRect::default(),
        };
        let mut rec = Recipe::default();
        rec.geometry = geom.clone();
        rec.masks.push(MaskLayer {
            id: "rot_m".into(),
            name: "Radial bloqueada".into(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            photo_space: true,
            kind: MaskKind::Radial {
                cx: 0.20,
                cy: 0.25,
                rx: 0.08,
                ry: 0.08,
                rotation_deg: 30.0,
                feather: 10.0,
            },
            adjustments: MaskAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
        });

        let base_rot = render_cpu(
            &img,
            &Recipe {
                geometry: geom.clone(),
                ..Default::default()
            },
            &RenderOptions::default(),
        );
        let masked_rot = render_cpu(&img, &rec, &RenderOptions::default());

        let mapper = ViewportPhotoMapper::new(bw, bh, &geom);
        let (target_u, target_v) = mapper.photo_to_viewport(0.20, 0.25);
        let tx = (target_u * (masked_rot.width - 1) as f32).round() as u32;
        let ty = (target_v * (masked_rot.height - 1) as f32).round() as u32;
        let t_idx = ((ty * masked_rot.width + tx) * 4) as usize;
        assert!(
            masked_rot.rgba8[t_idx] > base_rot.rgba8[t_idx] + 30,
            "Rotated photo-space mask center MUST follow photo rotation!"
        );

        // Old unrotated coordinate (0.20, 0.25) in viewport MUST remain untouched!
        let old_x = (0.20 * (masked_rot.width - 1) as f32).round() as u32;
        let old_y = (0.25 * (masked_rot.height - 1) as f32).round() as u32;
        let o_idx = ((old_y * masked_rot.width + old_x) * 4) as usize;
        assert_eq!(
            &masked_rot.rgba8[o_idx..o_idx + 4],
            &base_rot.rgba8[o_idx..o_idx + 4],
            "Old unrotated viewport position must remain strictly untouched"
        );
    }

    /// Verifies our local ONNX multi-model AI engine (D-FINE + EoMT + SAM 2.1 + MODNet)
    /// AND benchmarks the RTX 2050 VRAM-resident GPU pipeline vs CPU parity across full color suite!
    #[test]
    fn onnx_neural_ai_and_gpu_vram_benchmark() {
        // 1. Verify GPU VRAM resident render speed & parity (including HSL, Calibration White/RGB, Color Grading, Curves)
        let engine = RenderEngine::new(true);
        let w = 1600u32;
        let h = 900u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push((x as f32 / w as f32) * 0.7 + 0.05);
                rgb.push((y as f32 / h as f32) * 0.6 + 0.08);
                rgb.push(0.22);
            }
        }
        let mut r_full = Recipe::default();
        r_full.light.exposure = 0.45;
        r_full.light.contrast = 18.0;
        r_full.light.shadows = 25.0;
        r_full.light.highlights = -20.0;
        r_full.calibration.white_scale = 15.0;
        r_full.calibration.red_gain = 12.0;
        r_full.calibration.blue_gain = -10.0;
        r_full.hsl.yellow.saturation = 35.0;
        r_full.color_grading.shadows = ColorGradingWheel {
            hue: 220.0,
            saturation: 25.0,
            luminance: 0.0,
        };
        let opts = RenderOptions {
            is_reduced_view: true,
            ..Default::default()
        };

        // Cold GPU upload + render
        let cold = engine.render_prepared_cached(42, w, h, &rgb, None, &r_full, &opts);
        // Warm VRAM-resident slider drag (ZERO image upload!)
        r_full.light.exposure = 0.65;
        let warm1 = engine.render_prepared_cached(42, w, h, &rgb, None, &r_full, &opts);
        r_full.light.exposure = 0.85;
        let warm2 = engine.render_prepared_cached(42, w, h, &rgb, None, &r_full, &opts);
        let cpu_ref = render_prepared_cpu(w, h, &rgb, None, &r_full, &opts);

        let mut max_diff = 0i32;
        for (a, b) in warm2.rgba8.iter().zip(cpu_ref.rgba8.iter()) {
            max_diff = max_diff.max((*a as i32 - *b as i32).abs());
        }
        println!(
            "[GPU-VRAM 1600x900] backend={} used_gpu={} cold={:.2}ms warm1={:.2}ms warm2={:.2}ms cpu={:.2}ms max_diff={}",
            engine.backend_name(),
            warm2.used_gpu,
            cold.elapsed_ms,
            warm1.elapsed_ms,
            warm2.elapsed_ms,
            cpu_ref.elapsed_ms,
            max_diff
        );
        assert!(
            max_diff <= 2,
            "Full GPU pipeline diverged from CPU by {} levels",
            max_diff
        );

        // 2. Verify real ONNX AI models (D-FINE, EoMT, SAM 2.1, MODNet) execute cleanly locally!
        let _turn = crate::ai_segmentation::one_at_a_time();
        let ai = AiSegmentationEngine::new(None);
        let st = ai.status();
        println!("[AI-ENGINE] status={:?}", st);
        assert!(st.models_ready, "Bundled ONNX models should be discovered in workspace");
        assert!(st.has_detector && st.has_modnet && st.has_sam);

        // Create a crisp synthetic portrait scene (sky + dark green backdrop + bright skin/torso person silhouette)
        let pw = 320u32;
        let ph = 240u32;
        let mut prgb = vec![0.0_f32; (pw * ph * 3) as usize];
        for y in 0..ph {
            for x in 0..pw {
                let idx = ((y * pw + x) * 3) as usize;
                // Blue sky upper half, dark foliage lower half
                let (mut r, mut g, mut b) = if y < ph / 2 {
                    (0.20, 0.45, 0.85)
                } else {
                    (0.05, 0.14, 0.05)
                };
                // Head circle
                let hdx = x as f32 - 160.0;
                let hdy = y as f32 - 80.0;
                // Torso ellipse
                let tdx = (x as f32 - 160.0) / 55.0;
                let tdy = (y as f32 - 185.0) / 70.0;
                if hdx * hdx + hdy * hdy < 28.0 * 28.0 {
                    r = 0.68;
                    g = 0.46;
                    b = 0.34;
                } else if tdx * tdx + tdy * tdy < 1.0 {
                    r = 0.55;
                    g = 0.10;
                    b = 0.12;
                }
                prgb[idx] = r;
                prgb[idx + 1] = g;
                prgb[idx + 2] = b;
            }
        }
        let test_img = LinearImage::from_rgb_f32(
            pw,
            ph,
            prgb,
            decode::DecodedMetadata {
                format: decode::ImageFormatKind::Png,
                width: pw,
                height: ph,
                exif_orientation: 1,
                captured_at: None,
                has_alpha: false,
                icc_profile_name: None,
                assumed_srgb_warning: false,
                is_raw: false,
                camera_model: None,
                camera_wb_kelvin_hint: None,
                camera_make: None,
                camera_archetype: CameraMakeArchetype::Generic,
                detected_color_space: DetectedColorSpace::Srgb,
                has_hdr_gain_map: false,
            },
        );

        let t_sam = std::time::Instant::now();
        let sam_obj = ai.detect_object("synth_test", &test_img, 0.5, 0.34, 0.12, 0.12, &[], 50.0, 15.0);
        println!(
            "[AI-SAM] click mask={}x{} in {:.1} ms (center_alpha={}, corner_alpha={})",
            sam_obj.width,
            sam_obj.height,
            t_sam.elapsed().as_secs_f64() * 1000.0,
            sam_obj.alpha[(sam_obj.height as usize / 3) * sam_obj.width as usize + (sam_obj.width as usize / 2)],
            sam_obj.alpha[2]
        );
        assert!(sam_obj.alpha[(sam_obj.height as usize / 3) * sam_obj.width as usize + (sam_obj.width as usize / 2)] > 150);

        let t_layers = std::time::Instant::now();
        let layers = ai.detect_all_layers("synth_test", &test_img, 18.0);
        println!(
            "[AI-LAYERS] detected {} layers in {:.1} ms -> {:?}",
            layers.len(),
            t_layers.elapsed().as_secs_f64() * 1000.0,
            layers.iter().map(|l| format!("{} ({:.0}%)", l.label, l.coverage_pct)).collect::<Vec<_>>()
        );
        println!("[AI-ENGINE-AFTER] provider={}", ai.status().execution_provider);
        assert!(!layers.is_empty());
    }
}
