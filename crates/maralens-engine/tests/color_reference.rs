//! Color checked against values that MaraLens did not produce.
//!
//! Up to 1.3.0 the color tests wrote their pictures with the same conversion that read them back, so a mistake
//! in both directions cancelled out. Here the ICC profiles are written byte by byte and the expected numbers
//! come from the published primaries and transfer curves of each color space (IEC 61966-2-1, Display P3 and
//! Adobe RGB 1998), computed with a separate program.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use maralens_engine::*;
use tempfile::TempDir;

/// The same four colors in every space. The first three columns are 8-bit values.
struct Reference {
    srgb: [u8; 3],
    p3: [u8; 3],
    adobe: [u8; 3],
    /// Pure 2.2 gamma with sRGB primaries, as many monitor profiles describe their screen.
    gamma22: [u8; 3],
    linear: [f32; 3],
}

const COLORS: [Reference; 4] = [
    Reference { srgb: [64, 128, 200], p3: [80, 126, 194], adobe: [89, 127, 196], gamma22: [66, 127, 199], linear: [0.05127, 0.21586, 0.57758] },
    Reference { srgb: [200, 120, 60], p3: [189, 124, 72], adobe: [180, 119, 66], gamma22: [199, 119, 62], linear: [0.57758, 0.18782, 0.04519] },
    Reference { srgb: [128, 128, 128], p3: [128, 128, 128], adobe: [127, 127, 127], gamma22: [127, 127, 127], linear: [0.21586, 0.21586, 0.21586] },
    Reference { srgb: [30, 45, 20], p3: [33, 45, 23], adobe: [40, 49, 28], gamma22: [35, 49, 27], linear: [0.01298, 0.02624, 0.00700] },
];

// Red, green and blue colorants adapted to D50, as stored in the profiles published for each space.
const SRGB_XYZ: [[f64; 3]; 3] = [[0.43607, 0.22249, 0.01392], [0.38515, 0.71687, 0.09708], [0.14307, 0.06061, 0.71410]];
const P3_XYZ: [[f64; 3]; 3] = [[0.51512, 0.24120, -0.00105], [0.29198, 0.69225, 0.04189], [0.15710, 0.06657, 0.78407]];
const ADOBE_XYZ: [[f64; 3]; 3] = [[0.60974, 0.31111, 0.01947], [0.20528, 0.62567, 0.06087], [0.14919, 0.06322, 0.74457]];

enum Curve {
    /// The sRGB transfer curve as an ICC parametric curve.
    Srgb,
    /// Pure power, in 1/256 steps.
    Gamma(u16),
}

/// Writes a display profile by hand, without the color library that MaraLens uses.
fn icc(colorants: [[f64; 3]; 3], curve: Curve) -> Vec<u8> {
    let fixed = |v: f64| ((v * 65536.0).round() as i32).to_be_bytes();
    let xyz = |v: [f64; 3]| [b"XYZ \0\0\0\0".to_vec(), v.iter().flat_map(|&c| fixed(c)).collect()].concat();
    let trc = match curve {
        Curve::Srgb => {
            let params = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];
            [b"para\0\0\0\0\0\x03\0\0".to_vec(), params.iter().flat_map(|&p| fixed(p)).collect()].concat()
        }
        Curve::Gamma(g) => [b"curv\0\0\0\0\0\0\0\x01".to_vec(), g.to_be_bytes().to_vec(), vec![0, 0]].concat(),
    };
    let text = |t: &str| {
        let utf16: Vec<u8> = t.encode_utf16().flat_map(u16::to_be_bytes).collect();
        let head = [b"mluc\0\0\0\0\0\0\0\x01\0\0\0\x0cenUS".to_vec(), (utf16.len() as u32).to_be_bytes().to_vec(), vec![0, 0, 0, 28]];
        let mut tag = [head.concat(), utf16].concat();
        tag.resize(tag.len().next_multiple_of(4), 0);
        tag
    };
    let tags: [(&[u8; 4], Vec<u8>); 9] = [
        (b"desc", text("Prueba externa")),
        (b"cprt", text("CC0")),
        (b"wtpt", xyz([0.9642, 1.0, 0.8249])),
        (b"rXYZ", xyz(colorants[0])),
        (b"gXYZ", xyz(colorants[1])),
        (b"bXYZ", xyz(colorants[2])),
        (b"rTRC", trc.clone()),
        (b"gTRC", trc.clone()),
        (b"bTRC", trc),
    ];

    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let mut data = Vec::new();
    let data_start = 128 + 4 + 12 * tags.len();
    for (name, tag) in &tags {
        table.extend_from_slice(*name);
        table.extend_from_slice(&((data_start + data.len()) as u32).to_be_bytes());
        table.extend_from_slice(&(tag.len() as u32).to_be_bytes());
        data.extend_from_slice(tag);
    }
    let mut out = vec![0u8; 128];
    out[0..4].copy_from_slice(&((data_start + data.len()) as u32).to_be_bytes());
    out[8..12].copy_from_slice(&[4, 0x30, 0, 0]);
    out[12..24].copy_from_slice(b"mntrRGB XYZ ");
    out[24..36].copy_from_slice(&[7, 234, 0, 12, 0, 23, 0, 0, 0, 0, 0, 0]);
    out[36..40].copy_from_slice(b"acsp");
    out[68..80].copy_from_slice(&[0, 0, 0xF6, 0xD6, 0, 1, 0, 0, 0, 0, 0xD3, 0x2D]);
    [out, table, data].concat()
}

fn write_png(path: &Path, color: [u8; 3], profile: Option<&[u8]>) {
    let mut info = png::Info::with_size(24, 24);
    info.bit_depth = png::BitDepth::Eight;
    info.color_type = png::ColorType::Rgb;
    info.icc_profile = profile.map(std::borrow::Cow::Borrowed);
    let mut writer = png::Encoder::with_info(fs::File::create(path).unwrap(), info).unwrap().write_header().unwrap();
    writer.write_image_data(&color.repeat(24 * 24)).unwrap();
    writer.finish().unwrap();
}

#[track_caller]
fn assert_color(what: &str, got: &[u8], expected: [u8; 3]) {
    let close = got.iter().zip(expected).all(|(&g, e)| g.abs_diff(e) <= 1);
    assert!(close, "{what}: got {:?}, the reference is {expected:?}", &got[..3]);
}

/// Every reference color as a photo in each of the four ways a file can describe it.
fn photos(dir: &Path) -> Vec<(String, PathBuf, &'static Reference)> {
    let mut list = Vec::new();
    for (i, color) in COLORS.iter().enumerate() {
        for (name, value, profile) in [
            ("sin perfil", color.srgb, None),
            ("sRGB", color.srgb, Some(icc(SRGB_XYZ, Curve::Srgb))),
            ("Display P3", color.p3, Some(icc(P3_XYZ, Curve::Srgb))),
            ("Adobe RGB", color.adobe, Some(icc(ADOBE_XYZ, Curve::Gamma(563)))),
        ] {
            let path = dir.join(format!("{i} {name}.png"));
            write_png(&path, value, profile.as_deref());
            list.push((format!("{:?} {name}", color.srgb), path, color));
        }
    }
    list
}

#[test]
fn photos_with_a_profile_look_right_in_the_viewer_and_the_thumbnail() {
    let tmp = TempDir::new().unwrap();
    for (what, path, color) in photos(tmp.path()) {
        let photo = decode_to_linear(&path).unwrap();
        for c in 0..3 {
            // One 8-bit step, expressed in linear light.
            let step = 0.012 * color.linear[c].sqrt() + 0.0005;
            let diff = (photo.rgb[c] - color.linear[c]).abs();
            assert!(diff <= step, "{what}: linear {:?}, the reference is {:?}", &photo.rgb[..3], color.linear);
        }
        let view = render_cpu(&photo, &Recipe::default(), &RenderOptions::default());
        assert_color(&format!("{what} (visor)"), &view.rgba8[..3], color.srgb);
        let (_, _, thumbnail) = decode_fast_thumbnail_rgb8(&path, 16).unwrap();
        assert_color(&format!("{what} (miniatura)"), &thumbnail[..3], color.srgb);
    }
}

#[test]
fn exported_copies_hold_the_right_numbers_in_every_profile() {
    let tmp = TempDir::new().unwrap();
    for (n, (what, path, color)) in photos(tmp.path()).into_iter().enumerate() {
        for (profile, expected) in [
            (OutputColorProfile::Srgb, color.srgb),
            (OutputColorProfile::DisplayP3, color.p3),
            (OutputColorProfile::AdobeRgb, color.adobe),
        ] {
            let out_dir = tmp.path().join(format!("{n}_{profile:?}"));
            fs::create_dir(&out_dir).unwrap();
            let mut settings = ExportSettings::preset_web(out_dir.clone());
            settings.format = ExportFormat::Png8;
            settings.output_profile = profile;
            let scope = AuthorizedScope::new();
            scope.allow_write_dir(&out_dir).unwrap();
            let task = ExportTaskInput {
                photo_id: "foto".into(),
                revision_id: "revision".into(),
                original_path: path.clone(),
                original_stem: "copia".into(),
                has_alpha: false,
                recipe_snapshot: Recipe::default(),
            };
            let cancel = AtomicBool::new(false);
            let done = execute_export_batch(&[task], &settings, &scope, &Default::default(), &cancel, &|_, img| Ok(img), |_, _, _| {});
            assert_eq!(done.completed, 1, "{what}: {:?}", done.items);

            let file = fs::read_dir(&out_dir).unwrap().next().unwrap().unwrap().path();
            let copy = image::open(&file).unwrap().to_rgb8();
            assert_color(&format!("{what} exportada en {profile:?}"), &copy.get_pixel(5, 5).0, expected);
            // The copy, opened again as any other photo, is still the same color.
            let again = render_cpu(&decode_to_linear(&file).unwrap(), &Recipe::default(), &RenderOptions::default());
            assert_color(&format!("{what} reabierta desde {profile:?}"), &again.rgba8[..3], color.srgb);
        }
    }
}

#[test]
fn a_monitor_with_its_own_profile_receives_the_right_numbers() {
    let tmp = TempDir::new().unwrap();
    let monitor = icc(SRGB_XYZ, Curve::Gamma(563));
    let options = RenderOptions { target_icc: Some(monitor), ..RenderOptions::default() };
    for (what, path, color) in photos(tmp.path()) {
        let view = render_cpu(&decode_to_linear(&path).unwrap(), &Recipe::default(), &options);
        assert_color(&format!("{what} (monitor)"), &view.rgba8[..3], color.gamma22);
    }
}
