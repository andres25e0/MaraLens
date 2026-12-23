//! Regression tests for defects found in MaraLens 1.0.0. Each test names the wrong behavior it guards against.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use image::{DynamicImage, ImageBuffer, Luma, Rgb, RgbImage};
use maralens_engine::decode::DecodedMetadata;
use maralens_engine::export::preview_export_plan;
use maralens_engine::*;
use tempfile::TempDir;

fn save_rgb(path: &Path, w: u32, h: u32, color: [u8; 3]) {
    RgbImage::from_pixel(w, h, Rgb(color)).save(path).unwrap();
}

fn open_catalog(tmp: &TempDir) -> Catalog {
    Catalog::open(tmp.path().join("cat.sqlite"), tmp.path().join("cache")).unwrap()
}

fn import_solid(catalog: &mut Catalog, dir: &Path, names: &[&str]) -> Vec<String> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let path = dir.join(name);
            save_rgb(&path, 24, 16, [40 + i as u8 * 30, 90, 140]);
            catalog.import_paths(&[path], false).unwrap().added_ids[0].clone()
        })
        .collect()
}

fn with_exposure(ev: f32) -> Recipe {
    let mut recipe = Recipe::default();
    recipe.light.exposure = ev;
    recipe
}

fn metadata(w: u32, h: u32, orientation: u16) -> DecodedMetadata {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("m.png");
    save_rgb(&path, 4, 4, [1, 2, 3]);
    let mut meta = inspect_photo(&path).unwrap().0;
    meta.width = w;
    meta.height = h;
    meta.exif_orientation = orientation;
    meta
}

/// Every pixel has a unique value, so any misplaced one is detected.
fn numbered_image(w: u32, h: u32, orientation: u16) -> LinearImage {
    let rgb = (0..w * h * 3).map(|v| v as f32).collect();
    LinearImage::from_rgb_f32(w, h, rgb, metadata(w, h, orientation))
}

fn plan_names(stem: &str, suffix: &str) -> Vec<String> {
    let mut settings = ExportSettings::preset_web(PathBuf::from("Z:/does-not-exist"));
    settings.name_suffix = suffix.into();
    let task = |id: &str| ExportTaskInput {
        photo_id: id.into(),
        revision_id: "r".into(),
        original_path: PathBuf::from(format!("{stem}.png")),
        original_stem: stem.into(),
        has_alpha: false,
        recipe_snapshot: Recipe::default(),
    };
    preview_export_plan(&[task("a"), task("b")], &settings, &HashSet::new())
        .into_iter()
        .map(|item| item.planned_filename)
        .collect()
}

#[test]
fn export_without_suffix_keeps_the_original_name() {
    // Was "IMG_01foto.jpg".
    assert_eq!(plan_names("IMG_01", ""), ["IMG_01.jpg", "IMG_01_2.jpg"]);
    assert_eq!(plan_names("IMG_01", "  "), ["IMG_01.jpg", "IMG_01_2.jpg"]);
    assert_eq!(plan_names("IMG_01", "_web"), ["IMG_01_web.jpg", "IMG_01_web_2.jpg"]);
}

#[test]
fn export_names_are_always_valid_on_windows() {
    assert_eq!(plan_names("a:b?c", "")[0], "a_b_c.jpg");
    assert_eq!(plan_names("foto", "...")[0], "foto.jpg");
    assert_eq!(plan_names("con", "")[0], "_con.jpg");
    assert_eq!(plan_names("lpt1", "")[0], "_lpt1.jpg");
    assert_eq!(plan_names("console", "")[0], "console.jpg");
    assert_eq!(plan_names("día ñ 日本", "")[0], "día ñ 日本.jpg");
    assert_eq!(plan_names(" . ", "")[0], "foto.jpg");
}

#[test]
fn reverting_a_batch_never_destroys_later_edits() {
    let tmp = TempDir::new().unwrap();
    let mut catalog = open_catalog(&tmp);
    let ids = import_solid(&mut catalog, tmp.path(), &["a.png", "b.png", "c.png", "d.png"]);
    let [untouched, edited, undone, undone_then_edited] = [&ids[0], &ids[1], &ids[2], &ids[3]];

    let batch = catalog
        .apply_groups_batch(&with_exposure(1.0), &[AdjustmentGroup::Light], &ids, "Lote")
        .unwrap();
    catalog.commit_recipe(edited, &with_exposure(2.0), "Después").unwrap();
    catalog.undo(undone).unwrap();
    catalog.undo(undone_then_edited).unwrap();
    // Reuses the revision number the batch had, but it is not the batch.
    catalog.commit_recipe(undone_then_edited, &with_exposure(-1.0), "Otra").unwrap();

    let result = catalog.revert_batch_operation(&batch.batch_op_id).unwrap();
    assert_eq!(&result.reverted_photo_ids, &[untouched.clone()]);
    assert_eq!(&result.skipped_photo_ids, &[edited.clone(), undone_then_edited.clone()]);

    let exposure = |id: &str| catalog.get_active_recipe(id).unwrap().2.light.exposure;
    assert_eq!(exposure(untouched), 0.0);
    assert_eq!(exposure(edited), 2.0);
    assert_eq!(exposure(undone), 0.0);
    assert_eq!(exposure(undone_then_edited), -1.0);
    assert!(!catalog.get_photo(untouched).unwrap().is_edited);
}

#[test]
fn repeated_targets_get_a_single_batch_revision() {
    let tmp = TempDir::new().unwrap();
    let mut catalog = open_catalog(&tmp);
    let id = import_solid(&mut catalog, tmp.path(), &["a.png"]).remove(0);
    let batch = catalog
        .apply_groups_batch(
            &with_exposure(1.0),
            &[AdjustmentGroup::Light],
            &[id.clone(), id.clone()],
            "Lote",
        )
        .unwrap();
    assert_eq!(batch.affected_photo_ids, [id.clone()]);
    assert_eq!(catalog.list_history(&id).unwrap().len(), 2);
}

#[test]
fn confirming_an_unchanged_recipe_keeps_history_and_redo() {
    let tmp = TempDir::new().unwrap();
    let mut catalog = open_catalog(&tmp);
    let id = import_solid(&mut catalog, tmp.path(), &["a.png"]).remove(0);
    catalog.commit_recipe(&id, &with_exposure(1.0), "Uno").unwrap();
    catalog.commit_recipe(&id, &with_exposure(2.0), "Dos").unwrap();
    catalog.undo(&id).unwrap();

    let same = catalog.commit_recipe(&id, &with_exposure(1.0), "Sin cambios").unwrap();
    assert_eq!((same.number, same.label.as_str()), (1, "Uno"));
    let history = catalog.list_history(&id).unwrap();
    assert_eq!(history.len(), 3);
    assert_eq!(history.iter().filter(|r| r.is_active).count(), 1);
    assert!(history[1].is_active);
    assert!(catalog.redo(&id).unwrap().is_some());
}

#[test]
fn relink_refreshes_metadata_and_rejects_files_already_cataloged() {
    let tmp = TempDir::new().unwrap();
    let mut catalog = open_catalog(&tmp);
    let ids = import_solid(&mut catalog, tmp.path(), &["a.png", "b.png"]);

    let taken = catalog.relink_photo(&ids[0], &tmp.path().join("b.png"), true);
    assert!(matches!(taken, Err(EngineError::InvalidFormat { .. })), "{taken:?}");

    catalog.put_cache_entry(&ids[0], &catalog.get_photo(&ids[0]).unwrap().active_revision_id, "thumb", "srgb", "t.jpg", 4).unwrap();
    fs::write(tmp.path().join("cache").join("t.jpg"), b"old!").unwrap();
    let other = tmp.path().join("bigger.bmp");
    save_rgb(&other, 80, 50, [1, 2, 3]);
    let photo = catalog.relink_photo(&ids[0], &other, true).unwrap();
    assert_eq!((photo.width, photo.height, photo.format.as_str()), (80, 50, "BMP"));
    assert!(photo.thumbnail_path.is_none());
    assert!(!tmp.path().join("cache").join("t.jpg").exists());
}

#[test]
fn an_import_racing_with_another_counts_duplicates_instead_of_failing() {
    let tmp = TempDir::new().unwrap();
    let mut catalog = open_catalog(&tmp);
    let path = tmp.path().join("a.png");
    save_rgb(&path, 8, 8, [9, 9, 9]);
    let keys = catalog.all_original_path_keys().unwrap();
    let first = ImportPlan::discover(&[path.clone()], false, &keys).inspect();
    let second = ImportPlan::discover(&[path], false, &keys).inspect();
    assert_eq!(catalog.commit_import(first).unwrap().added_count, 1);
    let report = catalog.commit_import(second).unwrap();
    assert_eq!((report.added_count, report.duplicate_count), (0, 1));
}

#[test]
fn sixteen_bit_grayscale_keeps_its_precision() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("gray16.png");
    // 0..=255 in the low byte only: an 8-bit conversion collapses all of it into one or two levels.
    let gray = ImageBuffer::from_fn(256, 4, |x, _| Luma([0x4000u16 + x as u16]));
    DynamicImage::ImageLuma16(gray).save(&path).unwrap();
    for img in [decode_to_linear(&path).unwrap(), decode_to_linear_preview(&path, 1600).unwrap()] {
        let levels: HashSet<u32> = img.rgb.iter().map(|v| v.to_bits()).collect();
        assert!(levels.len() > 200, "only {} levels left", levels.len());
        let expected = color::srgb_to_linear(0x4000 as f32 / 65535.0);
        assert!((img.rgb[0] - expected).abs() < 1e-5);
    }
}

#[test]
fn thumbnails_of_wide_gamut_photos_are_color_managed() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("p3.png");
    let icc = OutputColorProfile::DisplayP3.icc_bytes();
    let mut info = png::Info::with_size(32, 32);
    info.bit_depth = png::BitDepth::Eight;
    info.color_type = png::ColorType::Rgb;
    info.icc_profile = Some(std::borrow::Cow::Borrowed(&icc));
    let mut writer = png::Encoder::with_info(fs::File::create(&path).unwrap(), info)
        .unwrap()
        .write_header()
        .unwrap();
    writer.write_image_data(&[180u8, 90, 60].repeat(32 * 32)).unwrap();
    writer.finish().unwrap();

    let viewport = render_cpu(
        &decode_to_linear(&path).unwrap(),
        &Recipe::default(),
        &RenderOptions::default(),
    );
    let (_, _, thumb) = decode_fast_thumbnail_rgb8(&path, 16).unwrap();
    for c in 0..3 {
        let diff = (thumb[c] as i32 - viewport.rgba8[c] as i32).abs();
        assert!(diff <= 1, "channel {c}: {} vs {}", thumb[c], viewport.rgba8[c]);
    }
    assert_ne!(&thumb[..3], &[180, 90, 60], "the ICC profile was ignored");
}

#[test]
fn thumbnails_never_enlarge_small_photos() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("icon.png");
    save_rgb(&path, 48, 32, [10, 20, 30]);
    let (w, h, _) = decode_fast_thumbnail_rgb8(&path, 360).unwrap();
    assert_eq!((w, h), (48, 32));
}

#[test]
fn exif_orientation_matches_the_image_crate_for_all_eight_values() {
    let (w, h) = (5u32, 3u32);
    let source = RgbImage::from_fn(w, h, |x, y| Rgb([(y * w + x) as u8, 0, 0]));
    for orientation in 1..=8u16 {
        let mut expected = DynamicImage::ImageRgb8(source.clone());
        expected.apply_orientation(image::metadata::Orientation::from_exif(orientation as u8).unwrap());
        let expected = expected.to_rgb8();

        let rgb = source.as_raw().iter().map(|&v| v as f32).collect();
        let img = LinearImage::from_rgb_f32(w, h, rgb, metadata(w, h, orientation));
        let oriented = apply_exif_orientation(&img);
        assert_eq!((oriented.width, oriented.height), expected.dimensions(), "{orientation}");
        let got: Vec<u8> = oriented.rgb.iter().map(|&v| v as u8).collect();
        assert_eq!(&got, expected.as_raw(), "orientation {orientation}");
    }
}

#[test]
fn rotations_compose_and_extreme_crops_stay_inside_the_photo() {
    let img = numbered_image(7, 4, 1);
    let mut geometry = GeometrySettings::default();
    geometry.rotate_90_steps = 1;
    let (w, h, once, _) = apply_geometry(&img, &geometry);
    assert_eq!((w, h), (4, 7));
    // Clockwise: the top-left output pixel is the bottom-left source pixel.
    assert_eq!(once[0], img.rgb[(3 * 7) * 3]);
    let mut current = img.clone();
    for _ in 0..4 {
        let (w, h, rgb, _) = apply_geometry(&current, &geometry);
        current = LinearImage::from_rgb_f32(w, h, rgb, metadata(w, h, 1));
    }
    assert_eq!(current.rgb, img.rgb);

    // 0.99 * 3 rounds up to 3 == width: used to read outside the buffer and panic.
    for (w, h) in [(1, 1), (2, 3), (3, 2), (40, 1)] {
        let tiny = numbered_image(w, h, 1);
        let mut geometry = GeometrySettings::default();
        geometry.crop.x = 0.99;
        geometry.crop.y = 0.99;
        geometry.crop.w = 0.01;
        geometry.crop.h = 0.01;
        let (cw, ch, rgb, _) = apply_geometry(&tiny, &geometry);
        assert_eq!((cw, ch), geometry_output_dims(w, h, &geometry));
        assert_eq!(rgb.len(), (cw * ch * 3) as usize);
    }
}

fn brush(points: Vec<[f32; 2]>) -> MaskLayer {
    mask(MaskKind::Brush {
        strokes: vec![BrushStroke {
            points,
            radius: 0.05,
            feather: 0.5,
            opacity: 1.0,
            erase: false,
        }],
    })
}

fn mask(kind: MaskKind) -> MaskLayer {
    let kind_json = serde_json::to_value(kind).unwrap();
    serde_json::from_value(serde_json::json!({
        "id": "m1", "name": "Máscara", "enabled": true, "inverted": false, "opacity": 1.0,
        "photo_space": true, "kind": kind_json,
        "adjustments": serde_json::to_value(MaskAdjustments::default()).unwrap(),
    }))
    .unwrap()
}

#[test]
fn brush_strokes_outside_the_photo_are_harmless() {
    let rgb = vec![0.5; 40 * 30 * 3];
    // Used to turn a negative coordinate into a huge unsigned one.
    let outside = brush(vec![[-0.8, -0.8], [-0.5, -0.4], [1.9, 1.7]]);
    let alpha = evaluate_mask_alpha(&outside, 40, 30, &rgb);
    assert_eq!(alpha.len(), 40 * 30);
    let far = evaluate_mask_alpha(&brush(vec![[-3.0, 0.5]]), 40, 30, &rgb);
    assert!(far.iter().all(|&a| a == 0.0));
    let partly = evaluate_mask_alpha(&brush(vec![[-0.02, 0.5]]), 40, 30, &rgb);
    assert!(partly.iter().any(|&a| a > 0.0));
}

#[test]
fn redetected_masks_are_never_served_from_a_stale_cache() {
    let (w, h) = (64usize, 64usize);
    let layer = |alpha: Vec<u8>| {
        mask(MaskKind::AutoSubject {
            sensitivity: 50.0,
            feather: 20.0,
            refine_strokes: Vec::new(),
            mask_width: w as u16,
            mask_height: h as u16,
            mask_alpha: alpha,
        })
    };
    let rgb = vec![0.5; w * h * 3];
    let evaluate = |layer: &MaskLayer| {
        evaluate_mask_alpha_for_viewport(
            layer, w, h, &rgb, &GeometrySettings::default(), Some((w as u32, h as u32)),
        )
    };
    let mut alpha = vec![0u8; w * h];
    let before = evaluate(&layer(alpha.clone()));
    alpha[5] = 255; // A position the old sampled key (1 of every 16 bytes) never looked at.
    let after = evaluate(&layer(alpha));
    assert_eq!(before[5], 0.0);
    assert_eq!(after[5], 1.0);
}

#[test]
fn thumbnails_from_versions_with_other_colors_are_generated_again() {
    let tmp = TempDir::new().unwrap();
    let mut catalog = open_catalog(&tmp);
    let id = import_solid(&mut catalog, tmp.path(), &["a.png"]).remove(0);
    let revision = catalog.get_photo(&id).unwrap().active_revision_id;
    let file = catalog.cache_dir().join("t.jpg");
    fs::write(&file, b"foto").unwrap();
    catalog.put_cache_entry(&id, &revision, "thumb", "srgb", "t.jpg", 4).unwrap();
    assert!(catalog.get_photo(&id).unwrap().thumbnail_path.is_some());

    // The row as versions up to 1.3.0 wrote it.
    let old_key = format!("{id}|{revision}|thumb|srgb|1");
    let changed = rusqlite::Connection::open(catalog.db_path())
        .unwrap()
        .execute("UPDATE cache SET clave = ?1, version_motor = 1", [&old_key])
        .unwrap();
    assert_eq!(changed, 1);
    assert!(catalog.get_photo(&id).unwrap().thumbnail_path.is_none());
    assert!(catalog.get_cache_file(&id, &revision, "thumb", "srgb").unwrap().is_none());

    // The new one takes its place, in the same file and without leaving the old row behind.
    catalog.put_cache_entry(&id, &revision, "thumb", "srgb", "t.jpg", 4).unwrap();
    assert!(file.exists());
    assert_eq!(catalog.cache_stats().unwrap().indexed_entries, 1);
}

#[test]
fn icc_output_matches_the_reference_when_split_across_threads() {
    // More pixels than one parallel block, all equal: every block must give the same answer.
    let pixels = [0.2_f32, 0.4, 0.15].repeat(20_000);
    for profile in [OutputColorProfile::Srgb, OutputColorProfile::DisplayP3, OutputColorProfile::AdobeRgb] {
        let one = color::convert_linear_srgb_to_output_rgb_f32(&pixels[..3], None, profile);
        let many = color::convert_linear_srgb_to_output_rgb_f32(&pixels, None, profile);
        assert_eq!(many.len(), pixels.len());
        for (i, v) in many.iter().enumerate() {
            assert!((v - one[i % 3]).abs() < 1e-5, "{profile:?} sample {i}: {v} vs {}", one[i % 3]);
        }
    }
}

#[test]
fn recipes_with_masks_from_version_1_0_0_still_load() {
    let layer = mask(MaskKind::AutoSky {
        sensitivity: 50.0,
        feather: 20.0,
        refine_strokes: Vec::new(),
        mask_width: 2,
        mask_height: 2,
        mask_alpha: vec![0, 7, 128, 255],
    });
    let mut recipe = Recipe::default();
    recipe.masks.push(layer);
    let json = serde_json::to_string(&recipe).unwrap();
    assert!(json.contains(r#""mask_alpha":"AAeA/w==""#));
    let legacy = json.replace(r#""AAeA/w==""#, "[0,7,128,255]");
    assert_eq!(Recipe::from_json_strict(&json).unwrap(), recipe);
    assert_eq!(Recipe::from_json_strict(&legacy).unwrap(), recipe);
}
