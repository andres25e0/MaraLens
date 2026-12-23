//! Comprehensive Functional, AI Accuracy, Camera Color Scale & GPU Parity Audit for MaraLens.

use std::fs;
use std::path::{Path, PathBuf};

use maralens_engine::{
    decode_to_linear, decode_to_linear_preview, inspect_photo, render_cpu, AiSegmentationEngine,
    CameraColorProfile, CameraMakeArchetype, CameraProfileParams, DetectedColorSpace,
    LinearImage, OutputColorProfile, Recipe, RenderEngine, RenderOptions,
};
use tempfile::TempDir;

fn write_png_with_icc(path: &Path, w: u32, h: u32, fill_rgb: [u8; 3], icc: Option<&[u8]>) {
    let file = fs::File::create(path).unwrap();
    let mut info = png::Info::with_size(w, h);
    info.bit_depth = png::BitDepth::Eight;
    info.color_type = png::ColorType::Rgb;
    if let Some(bytes) = icc {
        info.icc_profile = Some(std::borrow::Cow::Borrowed(bytes));
    }
    let mut enc = png::Encoder::with_info(file, info).unwrap();
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().unwrap();
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&fill_rgb);
    }
    writer.write_image_data(&data).unwrap();
}

/// Builds a minimal valid JPEG containing an EXIF APP1 block with:
/// Make="Canon", Model="Canon EOS R6", ColorSpace=65535 (Uncalibrated), InteropIndex="R03" (Adobe RGB!).
fn write_canon_adobe_rgb_r03_jpeg(path: &Path, fill_rgb: [u8; 3]) {
    let mut raw_jpg = Vec::new();
    let w = 16u16;
    let h = 16u16;
    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for _ in 0..(w as usize * h as usize) {
        rgb.extend_from_slice(&fill_rgb);
    }
    jpeg_encoder::Encoder::new(&mut raw_jpg, 100)
        .encode(&rgb, w, h, jpeg_encoder::ColorType::Rgb)
        .unwrap();

    // Construct clean Little-Endian TIFF EXIF payload inside APP1
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II"); // Little endian
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8

    // IFD0: 3 entries: Make (0x010F), Model (0x0110), ExifIFDPointer (0x8769)
    // Size of IFD0 = 2 + 3*12 + 4 = 42 bytes -> ends at offset 50
    let make_str = b"Canon\0"; // 6 bytes at 50..56
    let model_str = b"Canon EOS R6\0"; // 13 bytes at 56..69 -> pad to 70
    let exif_ifd_off = 70u32;
    // ExifIFD: 2 entries: ColorSpace (0xA001 = 65535), InteropIFDPointer (0xA005)
    // Size of ExifIFD = 2 + 2*12 + 4 = 30 bytes -> ends at 100
    let interop_ifd_off = 100u32;
    // InteropIFD: 1 entry: InteroperabilityIndex (0x0001 = "R03\0")

    tiff.extend_from_slice(&3u16.to_le_bytes());
    // Entry 1: Make
    tiff.extend_from_slice(&0x010Fu16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
    tiff.extend_from_slice(&(make_str.len() as u32).to_le_bytes());
    tiff.extend_from_slice(&50u32.to_le_bytes());
    // Entry 2: Model
    tiff.extend_from_slice(&0x0110u16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
    tiff.extend_from_slice(&(model_str.len() as u32).to_le_bytes());
    tiff.extend_from_slice(&56u32.to_le_bytes());
    // Entry 3: ExifIFDPointer
    tiff.extend_from_slice(&0x8769u16.to_le_bytes());
    tiff.extend_from_slice(&4u16.to_le_bytes()); // LONG
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&exif_ifd_off.to_le_bytes());
    // Next IFD = 0
    tiff.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(tiff.len(), 50);

    tiff.extend_from_slice(make_str);
    tiff.extend_from_slice(model_str);
    tiff.push(0); // pad to 70
    assert_eq!(tiff.len(), 70);

    // ExifIFD at 70
    tiff.extend_from_slice(&2u16.to_le_bytes());
    // ColorSpace = 0xFFFF (Uncalibrated)
    tiff.extend_from_slice(&0xA001u16.to_le_bytes());
    tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&0xFFFFu16.to_le_bytes());
    tiff.extend_from_slice(&0u16.to_le_bytes());
    // InteropIFDPointer
    tiff.extend_from_slice(&0xA005u16.to_le_bytes());
    tiff.extend_from_slice(&4u16.to_le_bytes()); // LONG
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&interop_ifd_off.to_le_bytes());
    tiff.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(tiff.len(), 100);

    // InteropIFD at 100
    tiff.extend_from_slice(&1u16.to_le_bytes());
    // InteroperabilityIndex = "R03\0" (4 bytes inline!)
    tiff.extend_from_slice(&0x0001u16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
    tiff.extend_from_slice(&4u32.to_le_bytes());
    tiff.extend_from_slice(b"R03\0");
    tiff.extend_from_slice(&0u32.to_le_bytes());

    let mut app1 = Vec::new();
    app1.extend_from_slice(&[0xFF, 0xE1]);
    let seg_len = (2 + 6 + tiff.len()) as u16;
    app1.extend_from_slice(&seg_len.to_be_bytes());
    app1.extend_from_slice(b"Exif\0\0");
    app1.extend_from_slice(&tiff);

    // Splice APP1 right after SOI (0xFF, 0xD8)
    let mut final_jpg = Vec::with_capacity(raw_jpg.len() + app1.len());
    final_jpg.extend_from_slice(&raw_jpg[..2]);
    final_jpg.extend_from_slice(&app1);
    final_jpg.extend_from_slice(&raw_jpg[2..]);
    fs::write(path, final_jpg).unwrap();
}

#[test]
fn real_photo_ai_models_and_layer_quality() {
    // Optional benchmark with real photos, which are not part of the repository.
    let Some(bench_dir) = std::env::var_os("MARALENS_AI_BENCH_DIR").map(PathBuf::from) else {
        println!("MARALENS_AI_BENCH_DIR is not set: skipping the real photo benchmark");
        return;
    };
    let ai = AiSegmentationEngine::new(None);
    let st = ai.status();
    println!("AI Status: {:?}", st);
    assert!(st.models_ready && st.has_detector && st.has_modnet && st.has_sam);

    // 1. Astronaut: print ASCII map of Persona 1 and all layers
    let astro = decode_to_linear_preview(&bench_dir.join("astronaut.png"), 1024).unwrap();
    let astro_layers = ai.detect_all_layers("astro", &astro, 20.0);
    println!(
        "astronaut layers: {:?}",
        astro_layers
            .iter()
            .map(|l| format!("{}({:.1}%)", l.label, l.coverage_pct))
            .collect::<Vec<_>>()
    );
    if let Some(p1) = astro_layers.iter().find(|l| l.category == "person") {
        println!("Persona 1 ASCII ({}x{}):", p1.width, p1.height);
        for ry in 0..16 {
            let y = ry * p1.height as usize / 16;
            let mut row = String::new();
            for rx in 0..32 {
                let x = rx * p1.width as usize / 32;
                let v = p1.alpha[y * p1.width as usize + x];
                row.push(if v > 180 { '#' } else if v > 80 { '+' } else { '.' });
            }
            println!("  {}", row);
        }
    }
    let astro_person_direct = ai.detect_person("astro", &astro, 52.0, 20.0);
    let astro_p_cov = astro_person_direct.alpha.iter().filter(|&&v| v > 120).count() as f32
        / astro_person_direct.alpha.len() as f32
        * 100.0;
    println!("astronaut detect_person direct cov: {:.1}%", astro_p_cov);
    assert!(
        astro_layers.iter().any(|l| l.category == "person" && l.coverage_pct >= 25.0),
        "Astronaut must detect full crisp person layer (>=25%)!"
    );
    assert!(
        astro_p_cov >= 25.0,
        "Astronaut detect_person must cover full head + spacesuit (>=25%), got {:.1}%",
        astro_p_cov
    );
    let astro_sam = ai.detect_object("astro", &astro, 0.5, 0.5, 0.05, 0.05, &[], 52.0, 18.0);
    let astro_sam_cov = astro_sam.alpha.iter().filter(|&&v| v > 120).count() as f32
        / astro_sam.alpha.len() as f32
        * 100.0;
    println!("astronaut SAM(0.5,0.5) cov: {:.1}%", astro_sam_cov);
    assert!(
        astro_sam_cov >= 10.0,
        "SAM center click on astronaut should select coherent subject, got {:.2}%",
        astro_sam_cov
    );

    // 2. People outdoor: multiple distinct people + "Todas las personas" convenience layer + grass/field
    let group = decode_to_linear_preview(&bench_dir.join("people_outdoor.jpg"), 1024).unwrap();
    let group_layers = ai.detect_all_layers("group", &group, 20.0);
    println!(
        "people_outdoor layers: {:?}",
        group_layers
            .iter()
            .map(|l| format!("{}({:.1}%)", l.label, l.coverage_pct))
            .collect::<Vec<_>>()
    );
    let person_layers: Vec<_> = group_layers.iter().filter(|l| l.category == "person").collect();
    assert!(
        person_layers.len() >= 4,
        "Expected 'Todas las personas' + >=3 individual people, got {:?}",
        person_layers.iter().map(|l| &l.label).collect::<Vec<_>>()
    );
    assert!(
        group_layers.iter().any(|l| l.label.contains("Todas las personas")),
        "Group shot should offer combined 'Todas las personas' layer"
    );

    // 3. Beach (no people!): detects Arena (id 154, NOT Agua!) and ZERO false person!
    let beach = decode_to_linear_preview(&bench_dir.join("beach.png"), 1024).unwrap();
    let beach_layers = ai.detect_all_layers("beach", &beach, 20.0);
    println!(
        "beach layers: {:?}",
        beach_layers
            .iter()
            .map(|l| format!("{}({:.1}%)", l.label, l.coverage_pct))
            .collect::<Vec<_>>()
    );
    assert!(
        beach_layers.iter().any(|l| l.label == "Arena"),
        "Beach should classify COCO id 154 as 'Arena'!"
    );
    assert!(
        !beach_layers.iter().any(|l| l.category == "person"),
        "Empty beach must NOT emit a false-positive Persona layer!"
    );
    let beach_person = ai.detect_person("beach", &beach, 52.0, 20.0);
    let beach_p_cov = beach_person.alpha.iter().filter(|&&v| v > 120).count() as f32
        / beach_person.alpha.len() as f32
        * 100.0;
    assert!(
        beach_p_cov < 0.2,
        "detect_person on empty beach must return empty mask, got {:.2}%",
        beach_p_cov
    );

    // 4. Cats (non-human animal!): detects Gato, ZERO false person!
    let cats = decode_to_linear_preview(&bench_dir.join("cats.jpg"), 1024).unwrap();
    let cats_layers = ai.detect_all_layers("cats", &cats, 20.0);
    println!(
        "cats layers: {:?}",
        cats_layers
            .iter()
            .map(|l| format!("{}({:.1}%)", l.label, l.coverage_pct))
            .collect::<Vec<_>>()
    );
    assert!(cats_layers.iter().any(|l| l.label.starts_with("Gato")));
    assert!(
        !cats_layers.iter().any(|l| l.category == "person"),
        "Cats photo must NOT trigger MODNet false-positive Persona layer!"
    );
    let cats_person = ai.detect_person("cats", &cats, 52.0, 20.0);
    let cats_p_cov = cats_person.alpha.iter().filter(|&&v| v > 120).count() as f32
        / cats_person.alpha.len() as f32
        * 100.0;
    assert!(
        cats_p_cov < 0.2,
        "detect_person on cats photo must return empty mask, got {:.2}%",
        cats_p_cov
    );

    // 5. Corgi: detects Perro + Pasto / Césped + Árboles (merged stuff 184 & 193!), zero person
    let corgi = decode_to_linear_preview(&bench_dir.join("corgi.jpg"), 1024).unwrap();
    let corgi_layers = ai.detect_all_layers("corgi", &corgi, 20.0);
    println!(
        "corgi layers: {:?}",
        corgi_layers
            .iter()
            .map(|l| format!("{}({:.1}%)", l.label, l.coverage_pct))
            .collect::<Vec<_>>()
    );
    assert!(corgi_layers.iter().any(|l| l.label.starts_with("Perro")));
    assert!(corgi_layers.iter().any(|l| l.label.contains("Pasto")));
    assert!(corgi_layers.iter().any(|l| l.label.contains("Árboles")));
    assert!(!corgi_layers.iter().any(|l| l.category == "person"));

    // 6. Street: multiple people + vehicles + trees + coherent SAM click (no 0.1% bug!)
    let street = decode_to_linear_preview(&bench_dir.join("street.jpg"), 1024).unwrap();
    let street_layers = ai.detect_all_layers("street", &street, 20.0);
    println!(
        "street layers: {:?}",
        street_layers
            .iter()
            .map(|l| format!("{}({:.1}%)", l.label, l.coverage_pct))
            .collect::<Vec<_>>()
    );
    assert!(street_layers.iter().any(|l| l.category == "person"));
    assert!(street_layers.iter().any(|l| l.category == "vehicle"));
    let street_sam = ai.detect_object("street", &street, 0.5, 0.5, 0.04, 0.04, &[], 52.0, 18.0);
    let street_sam_cov = street_sam.alpha.iter().filter(|&&v| v > 120).count() as f32
        / street_sam.alpha.len() as f32
        * 100.0;
    assert!(
        street_sam_cov >= 1.5,
        "SAM center click on street must avoid 0.1% micro-patch, got {:.2}%",
        street_sam_cov
    );
}

#[test]
fn color_scale_detection_display_p3_adobe_rgb_and_camera_archetypes() {
    let tmp = TempDir::new().unwrap();

    // 1. Apple Display P3 embedded ICC PNG
    let p3_path = tmp.path().join("iphone_p3.png");
    let p3_icc = OutputColorProfile::DisplayP3.icc_bytes();
    write_png_with_icc(&p3_path, 16, 16, [255, 0, 0], Some(&p3_icc));
    let (p3_meta, _) = inspect_photo(&p3_path).unwrap();
    assert_eq!(p3_meta.detected_color_space, DetectedColorSpace::DisplayP3);
    assert!(!p3_meta.assumed_srgb_warning);
    let p3_lin = decode_to_linear(&p3_path).unwrap();
    // Pure Display P3 red converts OUTSIDE sRGB gamut (R > 1.0 or negative G/B in unbounded linear sRGB!)
    assert!(
        p3_lin.rgb[0] > 1.05,
        "Display P3 red must preserve extended wide-gamut headroom (>1.05 linear sRGB), got {:?}",
        &p3_lin.rgb[..3]
    );

    // 2. Adobe RGB (1998) embedded ICC PNG
    let adobe_path = tmp.path().join("canon_adobe_icc.png");
    let adobe_icc = OutputColorProfile::AdobeRgb.icc_bytes();
    write_png_with_icc(&adobe_path, 16, 16, [0, 220, 0], Some(&adobe_icc));
    let (adobe_meta, _) = inspect_photo(&adobe_path).unwrap();
    assert_eq!(adobe_meta.detected_color_space, DetectedColorSpace::AdobeRgb);
    assert!(!adobe_meta.assumed_srgb_warning);

    // 3. Canon EOS JPEG with EXIF ColorSpace=65535 + DCF InteropIndex="R03" (NO embedded ICC!)
    let canon_r03 = tmp.path().join("IMG_CANON_R03.jpg");
    write_canon_adobe_rgb_r03_jpeg(&canon_r03, [40, 210, 50]);
    let (r03_meta, _) = inspect_photo(&canon_r03).unwrap();
    assert_eq!(r03_meta.camera_archetype, CameraMakeArchetype::Canon);
    assert_eq!(r03_meta.detected_color_space, DetectedColorSpace::AdobeRgb);
    assert!(!r03_meta.assumed_srgb_warning);
    let r03_lin = decode_to_linear_preview(&canon_r03, 512).unwrap();
    assert_eq!(r03_lin.metadata.detected_color_space, DetectedColorSpace::AdobeRgb);
    assert_eq!(r03_lin.metadata.camera_archetype, CameraMakeArchetype::Canon);

    // 4. Manufacturer detection across major cameras & smartphones
    assert_eq!(
        CameraMakeArchetype::detect(Some("Apple"), Some("iPhone 16 Pro")),
        CameraMakeArchetype::Apple
    );
    assert_eq!(
        CameraMakeArchetype::detect(Some("Canon"), Some("Canon EOS R5")),
        CameraMakeArchetype::Canon
    );
    assert_eq!(
        CameraMakeArchetype::detect(Some("SONY"), Some("ILCE-7M4")),
        CameraMakeArchetype::Sony
    );
    assert_eq!(
        CameraMakeArchetype::detect(Some("NIKON CORPORATION"), Some("NIKON Z 8")),
        CameraMakeArchetype::Nikon
    );
    assert_eq!(
        CameraMakeArchetype::detect(Some("FUJIFILM"), Some("X-T5")),
        CameraMakeArchetype::Fujifilm
    );
    assert_eq!(
        CameraMakeArchetype::detect(Some("samsung"), Some("SM-S928B")),
        CameraMakeArchetype::Samsung
    );
    assert_eq!(
        CameraMakeArchetype::detect(Some("Google"), Some("Pixel 9 Pro")),
        CameraMakeArchetype::GooglePixel
    );

    // 5. Verify all 17 camera profiles have row-sum == 1.0 matrices & finite outputs
    let all_profiles = [
        CameraColorProfile::Neutral,
        CameraColorProfile::Auto,
        CameraColorProfile::AppleDisplayP3Natural,
        CameraColorProfile::AppleVividHdr,
        CameraColorProfile::AppleLog,
        CameraColorProfile::CanonStandard,
        CameraColorProfile::CanonPortrait,
        CameraColorProfile::CanonLandscape,
        CameraColorProfile::CanonCLog,
        CameraColorProfile::SonyStandard,
        CameraColorProfile::SonySCinetone,
        CameraColorProfile::SonyPortrait,
        CameraColorProfile::SonySLog3,
        CameraColorProfile::NikonStandard,
        CameraColorProfile::FujifilmClassicChrome,
        CameraColorProfile::FujifilmVelvia,
        CameraColorProfile::AndroidDisplayP3,
    ];
    for prof in all_profiles {
        let params = CameraProfileParams::from_profile(
            prof,
            CameraMakeArchetype::Apple,
            DetectedColorSpace::DisplayP3,
        );
        for row in params.matrix {
            let sum = row[0] + row[1] + row[2];
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "Matrix row sum for {:?} must equal 1.0, got {}",
                prof,
                sum
            );
        }
        let out = params.apply_pixel(0.18, 0.35, 0.62);
        assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}

#[test]
fn gpu_cpu_parity_across_camera_profiles() {
    let w = 256u32;
    let h = 192u32;
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / (w - 1) as f32;
            let fy = y as f32 / (h - 1) as f32;
            rgb.push((fx * 1.15).powf(1.8));
            rgb.push((fy * 1.05).powf(1.6));
            rgb.push((((1.0 - fx) * 0.7 + fy * 0.4) * 0.95).powf(1.7));
        }
    }

    let img = LinearImage::from_rgb_f32(
        w,
        h,
        rgb,
        maralens_engine::decode::DecodedMetadata {
            format: maralens_engine::decode::ImageFormatKind::Png,
            width: w,
            height: h,
            exif_orientation: 1,
            captured_at: None,
            has_alpha: false,
            icc_profile_name: Some("Display P3".into()),
            assumed_srgb_warning: false,
            is_raw: false,
            camera_model: Some("Apple iPhone 15 Pro".into()),
            camera_wb_kelvin_hint: None,
            camera_make: Some("Apple".into()),
            camera_archetype: CameraMakeArchetype::Apple,
            detected_color_space: DetectedColorSpace::DisplayP3,
            has_hdr_gain_map: true,
        },
    );

    let engine = RenderEngine::new(true);
    let profiles = [
        CameraColorProfile::Auto,
        CameraColorProfile::AppleDisplayP3Natural,
        CameraColorProfile::AppleVividHdr,
        CameraColorProfile::CanonStandard,
        CameraColorProfile::CanonPortrait,
        CameraColorProfile::SonySCinetone,
        CameraColorProfile::SonySLog3,
        CameraColorProfile::FujifilmClassicChrome,
        CameraColorProfile::FujifilmVelvia,
        CameraColorProfile::AndroidDisplayP3,
    ];

    for prof in profiles {
        let mut recipe = Recipe::default();
        recipe.camera_profile = prof;
        recipe.light.exposure = 0.25;
        recipe.light.contrast = 12.0;
        recipe.light.shadows = 15.0;
        recipe.light.highlights = -18.0;
        recipe.white_balance.temperature = 6.0;
        recipe.calibration.white_scale = 5.0;
        recipe.hsl.blue.saturation = 14.0;

        let opts = RenderOptions {
            camera_archetype: CameraMakeArchetype::Apple,
            detected_color_space: DetectedColorSpace::DisplayP3,
            ..RenderOptions::default()
        };

        let gpu_frame = engine.render(&img, &recipe, &opts);
        let cpu_frame = render_cpu(&img, &recipe, &opts);
        assert_eq!(gpu_frame.rgba8.len(), cpu_frame.rgba8.len());
        let mut max_diff = 0u8;
        for (&g, &c) in gpu_frame.rgba8.iter().zip(cpu_frame.rgba8.iter()) {
            max_diff = max_diff.max(g.abs_diff(c));
        }
        println!(
            "Profile {:?}: used_gpu={}, elapsed={:.2}ms, max_diff={}",
            prof, gpu_frame.used_gpu, gpu_frame.elapsed_ms, max_diff
        );
        assert!(
            max_diff <= 1,
            "GPU/CPU parity exceeded 1 LSB for profile {:?}: max_diff={}",
            prof,
            max_diff
        );
    }
}
