use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use image::imageops::FilterType;
use image::{DynamicImage, ImageDecoder, ImageReader};
use rawler::decoders::RawDecodeParams;
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::rawsource::RawSource;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::camera_profiles::{classify_icc_description, CameraMakeArchetype, DetectedColorSpace};
use crate::color::{
    convert_detected_space_to_linear_srgb_rgb_f32, convert_icc_to_linear_srgb_rgb_f32,
    describe_icc_profile, srgb_to_linear,
};
use crate::error::{EngineError, EngineResult};

/// 256-entry exact sRGB u8 -> linear f32 lookup table (eliminates 60M `powf(2.4)` calls per 20MP JPEG!).
static SRGB_U8_TO_LINEAR_LUT: OnceLock<[f32; 256]> = OnceLock::new();

#[inline]
pub fn srgb_u8_to_linear_lut() -> &'static [f32; 256] {
    SRGB_U8_TO_LINEAR_LUT.get_or_init(|| {
        let mut lut = [0.0_f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = srgb_to_linear(i as f32 / 255.0);
        }
        lut
    })
}

fn apply_exif_to_dynamic(img: DynamicImage, orient: u16) -> DynamicImage {
    match orient {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// Safety limits enforced on decode (RNF11).
pub const MAX_IMAGE_SIDE: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 120_000_000; // 120 MP cap
pub const MAX_DECODE_MEMORY_BYTES: u64 = 2_400_000_000; // ~2.4 GB single decode cap
pub const MAX_DECODE_DURATION: Duration = Duration::from_secs(30);

/// Complete list of supported photographic extensions (standard raster, HDR, mobile HEIC/AVIF via Windows WIC,
/// and 29 camera RAW formats via rawler).
pub const SUPPORTED_IMPORT_EXTENSIONS: &[&str] = &[
    // Standard & Modern Raster
    "jpg", "jpeg", "jpe", "jfif", "png", "tif", "tiff", "webp", "bmp", "gif", "ico", "tga",
    "ppm", "pgm", "pbm", "pnm", "hdr", "exr", "qoi",
    // Next-gen / Mobile (via Windows WIC native codecs)
    "heic", "heif", "hif", "avif", "jxl",
    // Camera RAW (Canon, Nikon, Sony, Fujifilm, Olympus, Panasonic, Leica, Pentax, Hasselblad, etc.)
    "dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "ori", "rw2",
    "rwl", "pef", "3fr", "fff", "iiq", "srw", "erf", "kdc", "dcr", "dcs", "mef", "mos", "mrw",
    "x3f", "ari", "raw",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormatKind {
    Jpeg,
    Png,
    Tiff,
    Webp,
    Bmp,
    Gif,
    Ico,
    Tga,
    Pnm,
    Hdr,
    Exr,
    Qoi,
    WicHeifAvif,
    RawDng,
    RawNef,
    RawCr2,
    RawOther,
}

impl ImageFormatKind {
    pub fn is_raw(self) -> bool {
        matches!(
            self,
            ImageFormatKind::RawDng
                | ImageFormatKind::RawNef
                | ImageFormatKind::RawCr2
                | ImageFormatKind::RawOther
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            ImageFormatKind::Jpeg => "JPEG",
            ImageFormatKind::Png => "PNG",
            ImageFormatKind::Tiff => "TIFF",
            ImageFormatKind::Webp => "WebP",
            ImageFormatKind::Bmp => "BMP",
            ImageFormatKind::Gif => "GIF",
            ImageFormatKind::Ico => "ICO",
            ImageFormatKind::Tga => "TGA",
            ImageFormatKind::Pnm => "PNM",
            ImageFormatKind::Hdr => "HDR",
            ImageFormatKind::Exr => "EXR",
            ImageFormatKind::Qoi => "QOI",
            ImageFormatKind::WicHeifAvif => "HEIF/AVIF",
            ImageFormatKind::RawDng => "DNG (RAW)",
            ImageFormatKind::RawNef => "NEF (RAW)",
            ImageFormatKind::RawCr2 => "CR2 (RAW)",
            ImageFormatKind::RawOther => "RAW",
        }
    }
}

/// Decoded metadata extracted without modifying the original file (RF02, RF14, RF24).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedMetadata {
    pub format: ImageFormatKind,
    pub width: u32,
    pub height: u32,
    pub exif_orientation: u16,
    pub captured_at: Option<String>,
    pub has_alpha: bool,
    pub icc_profile_name: Option<String>,
    pub assumed_srgb_warning: bool,
    pub is_raw: bool,
    pub camera_model: Option<String>,
    pub camera_wb_kelvin_hint: Option<u32>,
    #[serde(default)]
    pub camera_make: Option<String>,
    #[serde(default)]
    pub camera_archetype: CameraMakeArchetype,
    #[serde(default)]
    pub detected_color_space: DetectedColorSpace,
    #[serde(default)]
    pub has_hdr_gain_map: bool,
}

/// EXIF + XMP + container color hints parsed without decoding full pixels.
#[derive(Debug, Clone)]
pub struct ExifColorHints {
    pub orientation: u16,
    pub captured_at: Option<String>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub camera_archetype: CameraMakeArchetype,
    /// Inferred gamut from EXIF ColorSpace + InteropIndex (`R03` = Adobe RGB) or ISOBMFF `nclx`/XMP.
    pub inferred_color_space: Option<DetectedColorSpace>,
    pub has_hdr_gain_map: bool,
}

/// Linear working-space floating-point image (sRGB primaries, unbounded f32) + optional alpha (Figure 3).
#[derive(Debug, Clone)]
pub struct LinearImage {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB f32 in linear sRGB primaries (len = width * height * 3).
    pub rgb: Vec<f32>,
    /// Optional alpha channel [0.0, 1.0] (len = width * height) when source has transparency.
    pub alpha: Option<Vec<f32>>,
    pub metadata: DecodedMetadata,
}

impl LinearImage {
    pub fn from_rgb_f32(width: u32, height: u32, rgb: Vec<f32>, metadata: DecodedMetadata) -> Self {
        Self {
            width,
            height,
            rgb,
            alpha: None,
            metadata,
        }
    }

    pub fn pixel_count(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }
}

/// Validates file magic bytes against extension to reject fake extensions (RF02).
pub fn detect_and_validate_format(path: &Path) -> EngineResult<ImageFormatKind> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let mut file = File::open(path).map_err(EngineError::from_io)?;
    let mut header = [0u8; 32];
    let n = file.read(&mut header).map_err(EngineError::from_io)?;
    if n < 8 {
        return Err(EngineError::CorruptedFile {
            detail: "Archivo demasiado pequeño o truncado".into(),
        });
    }

    let is_jpeg_magic = header[0] == 0xFF && header[1] == 0xD8 && header[2] == 0xFF;
    let is_png_magic = header[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let is_tiff_le = header[0..4] == [b'I', b'I', 0x2A, 0x00];
    let is_tiff_be = header[0..4] == [b'M', b'M', 0x00, 0x2A];
    let is_bigtiff_le = header[0..4] == [b'I', b'I', 0x2B, 0x00];
    let is_bigtiff_be = header[0..4] == [b'M', b'M', 0x00, 0x2B];
    let is_orf_magic = header[0..4] == [b'I', b'I', b'R', b'O'] || header[0..4] == [b'I', b'I', b'R', b'S'];
    let is_rw2_magic = header[0..4] == [b'I', b'I', 0x55, 0x00];
    let is_tiff_magic = is_tiff_le || is_tiff_be || is_bigtiff_le || is_bigtiff_be;
    let is_cr2_magic = is_tiff_magic && n >= 10 && header[8] == b'C' && header[9] == b'R';
    let is_bmff_magic = n >= 12 && &header[4..8] == b"ftyp";
    let is_webp_magic = n >= 12 && &header[0..4] == b"RIFF" && &header[8..12] == b"WEBP";
    let is_bmp_magic = &header[0..2] == b"BM";
    let is_gif_magic = &header[0..6] == b"GIF87a" || &header[0..6] == b"GIF89a";
    let is_ico_magic = header[0..4] == [0x00, 0x00, 0x01, 0x00];
    let is_exr_magic = header[0..4] == [0x76, 0x2F, 0x31, 0x01];
    let is_qoi_magic = &header[0..4] == b"qoif";
    let is_hdr_magic = header.starts_with(b"#?RADIANCE") || header.starts_with(b"#?RGBE");
    let is_pnm_magic = header[0] == b'P' && (b'1'..=b'7').contains(&header[1]);
    let is_raf_magic = n >= 16 && &header[0..15] == b"FUJIFILMCCD-RAW";
    let is_jxl_magic = (header[0] == 0xFF && header[1] == 0x0A)
        || (n >= 12 && header[0..12] == [0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A]);

    match ext.as_str() {
        "jpg" | "jpeg" | "jpe" | "jfif" => {
            if is_jpeg_magic {
                Ok(ImageFormatKind::Jpeg)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "La extensión es JPEG pero el contenido real no corresponde a JPEG"
                        .into(),
                })
            }
        }
        "png" => {
            if is_png_magic {
                Ok(ImageFormatKind::Png)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "La extensión es PNG pero el contenido real no corresponde a PNG".into(),
                })
            }
        }
        "tif" | "tiff" => {
            if is_tiff_magic && !is_cr2_magic {
                Ok(ImageFormatKind::Tiff)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "La extensión es TIFF pero el contenido real no corresponde a TIFF"
                        .into(),
                })
            }
        }
        "webp" => {
            if is_webp_magic {
                Ok(ImageFormatKind::Webp)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma WebP válida".into(),
                })
            }
        }
        "bmp" => {
            if is_bmp_magic {
                Ok(ImageFormatKind::Bmp)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma BMP válida".into(),
                })
            }
        }
        "gif" => {
            if is_gif_magic {
                Ok(ImageFormatKind::Gif)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma GIF válida".into(),
                })
            }
        }
        "ico" => {
            if is_ico_magic {
                Ok(ImageFormatKind::Ico)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma ICO válida".into(),
                })
            }
        }
        "tga" => Ok(ImageFormatKind::Tga),
        "ppm" | "pgm" | "pbm" | "pnm" => {
            if is_pnm_magic {
                Ok(ImageFormatKind::Pnm)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma PNM válida".into(),
                })
            }
        }
        "hdr" => {
            if is_hdr_magic {
                Ok(ImageFormatKind::Hdr)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma Radiance HDR válida".into(),
                })
            }
        }
        "exr" => {
            if is_exr_magic {
                Ok(ImageFormatKind::Exr)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma OpenEXR válida".into(),
                })
            }
        }
        "qoi" => {
            if is_qoi_magic {
                Ok(ImageFormatKind::Qoi)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no contiene firma QOI válida".into(),
                })
            }
        }
        "heic" | "heif" | "hif" | "avif" => {
            if is_bmff_magic {
                Ok(ImageFormatKind::WicHeifAvif)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no posee una cabecera ISOBMFF (HEIC/AVIF) válida".into(),
                })
            }
        }
        "jxl" => {
            if is_jxl_magic {
                Ok(ImageFormatKind::WicHeifAvif)
            } else {
                Err(EngineError::InvalidFormat {
                    detail: "El archivo no posee una firma JPEG XL válida".into(),
                })
            }
        }
        "dng" => {
            if is_tiff_magic {
                Ok(ImageFormatKind::RawDng)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo .dng no posee una cabecera TIFF/DNG válida".into(),
                })
            }
        }
        "nef" | "nrw" => {
            if is_tiff_magic {
                Ok(ImageFormatKind::RawNef)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo Nikon RAW no posee cabecera TIFF válida".into(),
                })
            }
        }
        "cr2" => {
            if is_cr2_magic {
                Ok(ImageFormatKind::RawCr2)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo .cr2 no posee la firma CR2 válida".into(),
                })
            }
        }
        "cr3" => {
            if is_bmff_magic {
                Ok(ImageFormatKind::RawOther)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo .cr3 no posee cabecera ISOBMFF válida".into(),
                })
            }
        }
        "raf" => {
            if is_raf_magic {
                Ok(ImageFormatKind::RawOther)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo Fujifilm .raf no posee firma válida".into(),
                })
            }
        }
        "orf" | "ori" => {
            if is_orf_magic || is_tiff_magic {
                Ok(ImageFormatKind::RawOther)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo Olympus .orf no posee firma válida".into(),
                })
            }
        }
        "rw2" => {
            if is_rw2_magic || is_tiff_magic {
                Ok(ImageFormatKind::RawOther)
            } else {
                Err(EngineError::UnsupportedRaw {
                    detail: "El archivo Panasonic .rw2 no posee firma válida".into(),
                })
            }
        }
        "arw" | "srf" | "sr2" | "pef" | "rwl" | "3fr" | "fff" | "iiq" | "srw" | "erf" | "kdc"
        | "dcr" | "dcs" | "mef" | "mos" | "mrw" | "crw" | "x3f" | "ari" | "raw" => {
            Ok(ImageFormatKind::RawOther)
        }
        _ => Err(EngineError::InvalidFormat {
            detail: format!("Extensión '.{}' no admitida", ext),
        }),
    }
}

/// Computes a fast, strong identity fingerprint (file size + SHA-256 of head, mid, and tail chunks)
/// used to confirm file identity during relink (RF06) without rewriting or locking originals.
pub fn compute_file_fingerprint(path: &Path) -> EngineResult<String> {
    let mut file = File::open(path).map_err(EngineError::from_io)?;
    let meta = file.metadata().map_err(EngineError::from_io)?;
    let len = meta.len();

    let mut hasher = Sha256::new();
    hasher.update(len.to_le_bytes());

    const CHUNK: usize = 65_536;
    let mut buf = vec![0u8; CHUNK];

    if len <= (CHUNK as u64) * 3 {
        loop {
            let n = file.read(&mut buf).map_err(EngineError::from_io)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    } else {
        let n = file.read(&mut buf).map_err(EngineError::from_io)?;
        hasher.update(&buf[..n]);
        file.seek(SeekFrom::Start(len / 2))
            .map_err(EngineError::from_io)?;
        let n = file.read(&mut buf).map_err(EngineError::from_io)?;
        hasher.update(&buf[..n]);
        file.seek(SeekFrom::Start(len - CHUNK as u64))
            .map_err(EngineError::from_io)?;
        let n = file.read(&mut buf).map_err(EngineError::from_io)?;
        hasher.update(&buf[..n]);
    }

    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{:02x}", b)).collect())
}

/// Checks image dimensions against RNF11 limits before allocating full pixel buffers.
pub fn check_dimension_bounds(width: u32, height: u32) -> EngineResult<()> {
    if width == 0 || height == 0 {
        return Err(EngineError::CorruptedFile {
            detail: "Dimensiones nulas en cabecera".into(),
        });
    }
    if width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
        return Err(EngineError::DimensionLimitExceeded { width, height });
    }
    let pixels = (width as u64).saturating_mul(height as u64);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(EngineError::DimensionLimitExceeded { width, height });
    }
    let est_bytes = pixels.saturating_mul(16);
    if est_bytes > MAX_DECODE_MEMORY_BYTES {
        return Err(EngineError::MemoryLimitExceeded { bytes: est_bytes });
    }
    Ok(())
}

fn format_camera_display(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let mk = make.map(str::trim).filter(|s| !s.is_empty());
    let md = model.map(str::trim).filter(|s| !s.is_empty());
    match (mk, md) {
        (Some(m), Some(d)) => {
            if d.to_ascii_lowercase().starts_with(&m.to_ascii_lowercase()) {
                Some(d.to_string())
            } else {
                Some(format!("{} {}", m, d))
            }
        }
        (None, Some(d)) => Some(d.to_string()),
        (Some(m), None) => Some(m.to_string()),
        (None, None) => None,
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Scans header / XMP / ISOBMFF `colr`/`nclx` metadata (first 128 KB) for Apple HDR Gain Maps,
/// Android Ultra HDR, Display P3 primaries (`colour_primaries == 12`), and Rec.2020 (`== 9`).
fn scan_container_color_hints(path: &Path) -> (Option<DetectedColorSpace>, bool) {
    let Ok(mut f) = File::open(path) else {
        return (None, false);
    };
    let mut buf = vec![0u8; 131_072];
    let n = f.read(&mut buf).unwrap_or(0);
    if n < 16 {
        return (None, false);
    }
    let slice = &buf[..n];

    let has_hdr_gain_map = find_subslice(slice, b"hdrgainmap").is_some()
        || find_subslice(slice, b"HDRGainMap").is_some()
        || find_subslice(slice, b"hdrgm:Version").is_some()
        || find_subslice(slice, b"GainMapMax").is_some();

    // Check ISOBMFF `colr` + `nclx` box (HEIC/HEIF/AVIF): 4 bytes "nclx" + u16 BE colour_primaries
    let mut detected: Option<DetectedColorSpace> = None;
    let mut offset = 0usize;
    while let Some(pos) = find_subslice(&slice[offset..], b"nclx") {
        let abs = offset + pos;
        if abs + 6 <= slice.len() {
            let primaries = u16::from_be_bytes([slice[abs + 4], slice[abs + 5]]);
            if primaries == 12 {
                detected = Some(DetectedColorSpace::DisplayP3);
                break;
            } else if primaries == 9 {
                detected = Some(DetectedColorSpace::Rec2020);
                break;
            } else if primaries == 1 && detected.is_none() {
                detected = Some(DetectedColorSpace::Srgb);
            }
        }
        offset = abs + 4;
    }

    if detected.is_none() {
        if find_subslice(slice, b"Display P3").is_some()
            || find_subslice(slice, b"Apple Wide Color").is_some()
            || find_subslice(slice, b"P3-D65").is_some()
        {
            detected = Some(DetectedColorSpace::DisplayP3);
        } else if find_subslice(slice, b"Adobe RGB").is_some() {
            detected = Some(DetectedColorSpace::AdobeRgb);
        }
    }

    (detected, has_hdr_gain_map)
}

/// Reads EXIF orientation, timestamp, camera Make/Model, EXIF ColorSpace, DCF InteropIndex (`R03`),
/// and Apple/Android HDR Gain Map + Display P3 container hints without decoding full pixels.
pub fn read_exif_and_color_hints(path: &Path) -> ExifColorHints {
    let (container_space, has_hdr_gain_map) = scan_container_color_hints(path);
    let mut orientation = 1u16;
    let mut captured_at = None;
    let mut camera_make = None;
    let mut raw_model = None;
    let mut exif_space_tag: Option<u32> = None;
    let mut interop_index: Option<String> = None;

    if let Ok(file) = File::open(path) {
        let mut reader = BufReader::new(file);
        if let Ok(exif_data) = exif::Reader::new().read_from_container(&mut reader) {
            orientation = exif_data
                .get_field(exif::Tag::Orientation, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0))
                .map(|v| v as u16)
                .filter(|&v| (1..=8).contains(&v))
                .unwrap_or(1);

            captured_at = exif_data
                .get_field(exif::Tag::DateTimeOriginal, exif::In::PRIMARY)
                .or_else(|| exif_data.get_field(exif::Tag::DateTime, exif::In::PRIMARY))
                .map(|f| f.display_value().to_string().trim_matches('"').to_string());

            camera_make = exif_data
                .get_field(exif::Tag::Make, exif::In::PRIMARY)
                .map(|f| f.display_value().to_string().trim_matches('"').trim().to_string())
                .filter(|s| !s.is_empty());

            raw_model = exif_data
                .get_field(exif::Tag::Model, exif::In::PRIMARY)
                .map(|f| f.display_value().to_string().trim_matches('"').trim().to_string())
                .filter(|s| !s.is_empty());

            exif_space_tag = exif_data
                .get_field(exif::Tag::ColorSpace, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0));

            // DCF 2.0 InteroperabilityIndex (Canon/Sony/Nikon set "R03" for Adobe RGB 1998!)
            for field in exif_data.fields() {
                if field.tag == exif::Tag::InteroperabilityIndex
                    || (field.tag.0 == exif::Context::Interop && field.tag.1 == 0x0001)
                {
                    let val = field
                        .display_value()
                        .to_string()
                        .trim_matches('"')
                        .trim()
                        .to_ascii_uppercase();
                    if !val.is_empty() {
                        interop_index = Some(val);
                        break;
                    }
                }
            }
        }
    }

    let camera_archetype = CameraMakeArchetype::detect(camera_make.as_deref(), raw_model.as_deref());
    let camera_model = format_camera_display(camera_make.as_deref(), raw_model.as_deref());

    // Priority: DCF R03 Adobe RGB -> Container nclx/XMP P3/Rec2020 -> EXIF ColorSpace=1 (sRGB)
    let inferred_color_space = if interop_index.as_deref() == Some("R03")
        || (exif_space_tag == Some(0xFFFF)
            && matches!(container_space, Some(DetectedColorSpace::AdobeRgb)))
    {
        Some(DetectedColorSpace::AdobeRgb)
    } else if container_space.is_some() {
        container_space
    } else if exif_space_tag == Some(1) {
        Some(DetectedColorSpace::Srgb)
    } else {
        None
    };

    ExifColorHints {
        orientation,
        captured_at,
        camera_make,
        camera_model,
        camera_archetype,
        inferred_color_space,
        has_hdr_gain_map,
    }
}

/// Reads EXIF orientation (1..=8), capture timestamp, and camera model without full pixel decode.
pub fn read_exif_summary(path: &Path) -> (u16, Option<String>, Option<String>) {
    let h = read_exif_and_color_hints(path);
    (h.orientation, h.captured_at, h.camera_model)
}

/// Inspects a photo cleanly during import (validating magic bytes, bounds, EXIF & color scale).
pub fn inspect_photo(path: &Path) -> EngineResult<(DecodedMetadata, String)> {
    let format = detect_and_validate_format(path)?;
    let fingerprint = compute_file_fingerprint(path)?;
    let hints = read_exif_and_color_hints(path);

    if format.is_raw() {
        let raw_img = rawler::decode_file(path).map_err(|e| {
            let msg = e.to_string();
            if msg.to_lowercase().contains("unsupported") {
                EngineError::UnsupportedRaw { detail: msg }
            } else {
                EngineError::CorruptedFile { detail: msg }
            }
        })?;
        let width = raw_img.width as u32;
        let height = raw_img.height as u32;
        check_dimension_bounds(width, height)?;
        let raw_orient = rawler_orientation_to_exif(raw_img.orientation);
        let final_orient = if hints.orientation != 1 {
            hints.orientation
        } else {
            raw_orient
        };
        let make = hints.camera_make.or_else(|| {
            if raw_img.make.is_empty() {
                None
            } else {
                Some(raw_img.make.clone())
            }
        });
        let raw_model_opt = if raw_img.model.is_empty() {
            None
        } else {
            Some(raw_img.model.as_str())
        };
        let model = hints
            .camera_model
            .or_else(|| format_camera_display(make.as_deref(), raw_model_opt));
        let archetype = CameraMakeArchetype::detect(make.as_deref(), model.as_deref());
        let icc_label = if archetype != CameraMakeArchetype::Generic {
            format!("RAW Lineal ({}) -> RGB lineal", archetype.label())
        } else {
            "Cámara RAW -> RGB lineal sRGB".to_string()
        };
        Ok((
            DecodedMetadata {
                format,
                width,
                height,
                exif_orientation: final_orient,
                captured_at: hints.captured_at,
                has_alpha: false,
                icc_profile_name: Some(icc_label),
                assumed_srgb_warning: false,
                is_raw: true,
                camera_model: model,
                camera_wb_kelvin_hint: Some(5500),
                camera_make: make,
                camera_archetype: archetype,
                detected_color_space: DetectedColorSpace::CameraRawLinear,
                has_hdr_gain_map: hints.has_hdr_gain_map,
            },
            fingerprint,
        ))
    } else if format == ImageFormatKind::WicHeifAvif {
        let img = decode_via_windows_wic(path, &hints)?;
        Ok((img.metadata, fingerprint))
    } else {
        let (width, height, has_alpha, icc_bytes) = probe_raster_header(path, format)?;
        check_dimension_bounds(width, height)?;
        let (icc_name, detected_space, assumed_srgb_warning) =
            resolve_raster_color_identity(format, icc_bytes.as_deref(), &hints);
        Ok((
            DecodedMetadata {
                format,
                width,
                height,
                exif_orientation: hints.orientation,
                captured_at: hints.captured_at,
                has_alpha,
                icc_profile_name: Some(icc_name),
                assumed_srgb_warning,
                is_raw: false,
                camera_model: hints.camera_model,
                camera_wb_kelvin_hint: None,
                camera_make: hints.camera_make,
                camera_archetype: hints.camera_archetype,
                detected_color_space: detected_space,
                has_hdr_gain_map: hints.has_hdr_gain_map,
            },
            fingerprint,
        ))
    }
}

fn resolve_raster_color_identity(
    format: ImageFormatKind,
    icc_bytes: Option<&[u8]>,
    hints: &ExifColorHints,
) -> (String, DetectedColorSpace, bool) {
    if matches!(format, ImageFormatKind::Exr | ImageFormatKind::Hdr) {
        return ("Lineal HDR / EXR".into(), DetectedColorSpace::HdrLinear, false);
    }
    if let Some(bytes) = icc_bytes {
        if !bytes.is_empty() {
            let desc = describe_icc_profile(bytes)
                .unwrap_or_else(|| "Perfil ICC incrustado".to_string());
            let space = classify_icc_description(Some(&desc), false);
            let label = if hints.has_hdr_gain_map {
                format!("{} + HDR Gain Map", desc)
            } else {
                desc
            };
            return (label, space, false);
        }
    }
    match hints.inferred_color_space {
        Some(DetectedColorSpace::AdobeRgb) => (
            "Adobe RGB (1998) — EXIF R03".into(),
            DetectedColorSpace::AdobeRgb,
            false,
        ),
        Some(DetectedColorSpace::DisplayP3) => (
            if hints.has_hdr_gain_map {
                "Display P3 + HDR Gain Map".into()
            } else {
                "Display P3 (Detectado)".into()
            },
            DetectedColorSpace::DisplayP3,
            false,
        ),
        Some(DetectedColorSpace::Rec2020) => {
            ("Rec. 2020 (Detectado)".into(), DetectedColorSpace::Rec2020, false)
        }
        Some(DetectedColorSpace::Srgb) => (
            if hints.has_hdr_gain_map {
                "sRGB + HDR Gain Map".into()
            } else {
                "sRGB (EXIF)".into()
            },
            DetectedColorSpace::Srgb,
            false,
        ),
        _ => ("sRGB (asumido)".into(), DetectedColorSpace::Srgb, true),
    }
}

fn probe_raster_header(
    path: &Path,
    format: ImageFormatKind,
) -> EngineResult<(u32, u32, bool, Option<Vec<u8>>)> {
    let file = File::open(path).map_err(EngineError::from_io)?;
    let reader = BufReader::new(file);
    match format {
        ImageFormatKind::Jpeg => {
            let mut dec = image::codecs::jpeg::JpegDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Cabecera JPEG inválida: {}", e),
                }
            })?;
            let (w, h) = dec.dimensions();
            let icc = dec.icc_profile().ok().flatten();
            Ok((w, h, false, icc))
        }
        ImageFormatKind::Png => {
            let mut dec = image::codecs::png::PngDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Cabecera PNG inválida: {}", e),
                }
            })?;
            let (w, h) = dec.dimensions();
            let has_alpha = dec.color_type().has_alpha();
            let icc = dec.icc_profile().ok().flatten();
            Ok((w, h, has_alpha, icc))
        }
        ImageFormatKind::Tiff => {
            let mut dec = image::codecs::tiff::TiffDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Cabecera TIFF inválida: {}", e),
                }
            })?;
            let (w, h) = dec.dimensions();
            let has_alpha = dec.color_type().has_alpha();
            let icc = dec.icc_profile().ok().flatten();
            Ok((w, h, has_alpha, icc))
        }
        ImageFormatKind::Webp => {
            let mut dec = image::codecs::webp::WebPDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Cabecera WebP inválida: {}", e),
                }
            })?;
            let (w, h) = dec.dimensions();
            let has_alpha = dec.color_type().has_alpha();
            let icc = dec.icc_profile().ok().flatten();
            Ok((w, h, has_alpha, icc))
        }
        _ => {
            let img_reader = ImageReader::open(path)
                .map_err(EngineError::from_io)?
                .with_guessed_format()
                .map_err(EngineError::from_io)?;
            let dec = img_reader.into_decoder().map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("No se pudo leer cabecera de imagen: {}", e),
                }
            })?;
            let (w, h) = dec.dimensions();
            let has_alpha = dec.color_type().has_alpha();
            Ok((w, h, has_alpha, None))
        }
    }
}

/// Ultra-fast EXIF-oriented RGB8 thumbnail decoder (used for unedited thumbnails in Library & Filmstrip!).
/// Uses RAW embedded previews (~8 ms) and 8-bit fast resize (~15 ms) instead of 240 MB 20 MP linear decodes!
pub fn decode_fast_thumbnail_rgb8(path: &Path, max_dim: u32) -> EngineResult<(u32, u32, Vec<u8>)> {
    let format = detect_and_validate_format(path)?;
    let (exif_orientation, _, _) = read_exif_summary(path);

    if format.is_raw() {
        // Try instant camera-embedded JPEG preview / thumbnail before doing full Bayer demosaic!
        if let Ok(rawfile) = RawSource::new(path) {
            if let Ok(dec) = rawler::get_decoder(&rawfile) {
                let params = RawDecodeParams::default();
                let embedded = dec
                    .preview_image(&rawfile, &params)
                    .ok()
                    .flatten()
                    .or_else(|| dec.thumbnail_image(&rawfile, &params).ok().flatten());
                if let Some(dyn_img) = embedded {
                    let oriented = apply_exif_to_dynamic(dyn_img, exif_orientation);
                    let thumb = oriented.resize(max_dim, max_dim, FilterType::Triangle).to_rgb8();
                    let (w, h) = thumb.dimensions();
                    return Ok((w, h, thumb.into_raw()));
                }
            }
        }
        // Fallback: linear RAW develop -> oriented -> downscale
        let lin = decode_to_linear_preview(path, max_dim)?;
        let rgb8: Vec<u8> = lin
            .rgb
            .par_iter()
            .map(|&v| (crate::color::linear_to_srgb_clamped(v) * 255.0).round() as u8)
            .collect();
        return Ok((lin.width, lin.height, rgb8));
    }

    if matches!(format, ImageFormatKind::WicHeifAvif | ImageFormatKind::Exr | ImageFormatKind::Hdr) {
        let lin = decode_to_linear_preview(path, max_dim)?;
        let rgb8: Vec<u8> = lin
            .rgb
            .par_iter()
            .map(|&v| (crate::color::linear_to_srgb_clamped(v) * 255.0).round() as u8)
            .collect();
        return Ok((lin.width, lin.height, rgb8));
    }

    let dyn_img = decode_dynamic_raster(path, format)?;
    let oriented = apply_exif_to_dynamic(dyn_img, exif_orientation);
    let thumb = oriented.resize(max_dim, max_dim, FilterType::Triangle).to_rgb8();
    let (w, h) = thumb.dimensions();
    Ok((w, h, thumb.into_raw()))
}

/// Fast EXIF-oriented linear preview decoder capped at `max_long_edge` (e.g. 1600 px).
/// For standard 8-bit JPEGs/PNGs/WebPs without custom ICC, resizes in 8-bit BEFORE linearizing,
/// cutting RAM by ~10x and load time by ~12x! Returned `metadata.exif_orientation` is baked to 1.
pub fn decode_to_linear_preview(path: &Path, max_long_edge: u32) -> EngineResult<LinearImage> {
    let started = Instant::now();
    let format = detect_and_validate_format(path)?;
    let hints = read_exif_and_color_hints(path);

    // Fast path for standard 8-bit sRGB rasters (JPEG/PNG/WebP/BMP/GIF/TGA/QOI) WITHOUT custom ICC
    // or wide-gamut EXIF/P3 color spaces (Adobe RGB R03 & Display P3 go through full moxcms accuracy!)
    if !format.is_raw()
        && !matches!(
            format,
            ImageFormatKind::WicHeifAvif | ImageFormatKind::Exr | ImageFormatKind::Hdr
        )
    {
        let (probe_w, probe_h, has_alpha_header, icc_bytes) = probe_raster_header(path, format)?;
        check_dimension_bounds(probe_w, probe_h)?;
        let has_custom_icc = icc_bytes.as_ref().map(|b| !b.is_empty()).unwrap_or(false);
        let is_wide_inferred = hints
            .inferred_color_space
            .map(|s| s.is_wide_gamut())
            .unwrap_or(false);

        if !has_custom_icc && !is_wide_inferred {
            let dyn_img = decode_dynamic_raster(path, format)?;
            let is_8bit = !matches!(
                dyn_img,
                DynamicImage::ImageRgb16(_)
                    | DynamicImage::ImageRgba16(_)
                    | DynamicImage::ImageRgb32F(_)
                    | DynamicImage::ImageRgba32F(_)
            );
            if is_8bit {
                let oriented = apply_exif_to_dynamic(dyn_img, hints.orientation);
                let (ow, oh) = (oriented.width(), oriented.height());
                let resized = if ow.max(oh) > max_long_edge {
                    oriented.resize(max_long_edge, max_long_edge, FilterType::Triangle)
                } else {
                    oriented
                };
                let w = resized.width();
                let h = resized.height();
                let lut = srgb_u8_to_linear_lut();

                let (rgb, alpha) = if has_alpha_header || resized.color().has_alpha() {
                    let rgba = resized.to_rgba8();
                    let raw = rgba.as_raw();
                    let px = (w as usize) * (h as usize);
                    let mut out_rgb = vec![0.0_f32; px * 3];
                    let mut out_a = vec![1.0_f32; px];
                    out_rgb
                        .par_chunks_mut(3)
                        .zip(out_a.par_iter_mut())
                        .enumerate()
                        .for_each(|(i, (dst, a_slot))| {
                            let s = i * 4;
                            dst[0] = lut[raw[s] as usize];
                            dst[1] = lut[raw[s + 1] as usize];
                            dst[2] = lut[raw[s + 2] as usize];
                            *a_slot = raw[s + 3] as f32 / 255.0;
                        });
                    (out_rgb, Some(out_a))
                } else {
                    let rgb8 = resized.to_rgb8();
                    let raw = rgb8.as_raw();
                    let out_rgb: Vec<f32> = raw.par_iter().map(|&v| lut[v as usize]).collect();
                    (out_rgb, None)
                };

                let (icc_name, det_space, warn) =
                    resolve_raster_color_identity(format, None, &hints);

                return Ok(LinearImage {
                    width: w,
                    height: h,
                    rgb,
                    alpha,
                    metadata: DecodedMetadata {
                        format,
                        width: w,
                        height: h,
                        exif_orientation: 1, // Already oriented!
                        captured_at: hints.captured_at,
                        has_alpha: has_alpha_header,
                        icc_profile_name: Some(icc_name),
                        assumed_srgb_warning: warn,
                        is_raw: false,
                        camera_model: hints.camera_model,
                        camera_wb_kelvin_hint: None,
                        camera_make: hints.camera_make,
                        camera_archetype: hints.camera_archetype,
                        detected_color_space: det_space,
                        has_hdr_gain_map: hints.has_hdr_gain_map,
                    },
                });
            }
        }
    }

    // Full accuracy path (ICC-tagged, 16-bit, HDR/EXR, WIC HEIC/AVIF, RAW): decode, orient once, downscale, drop full!
    let full = decode_to_linear(path)?;
    let oriented = crate::pipeline::apply_exif_orientation(&full);
    drop(full);
    let (pw, ph, prgb, palpha) = crate::pipeline::downscale_linear(
        oriented.width,
        oriented.height,
        &oriented.rgb,
        oriented.alpha.as_deref(),
        max_long_edge,
    );
    let mut meta = oriented.metadata;
    meta.width = pw;
    meta.height = ph;
    meta.exif_orientation = 1;
    let _ = started;
    Ok(LinearImage {
        width: pw,
        height: ph,
        rgb: prgb,
        alpha: palpha,
        metadata: meta,
    })
}

fn decode_dynamic_raster(path: &Path, format: ImageFormatKind) -> EngineResult<DynamicImage> {
    let file = File::open(path).map_err(EngineError::from_io)?;
    let reader = BufReader::new(file);
    match format {
        ImageFormatKind::Jpeg => {
            let dec = image::codecs::jpeg::JpegDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Error JPEG: {}", e),
                }
            })?;
            DynamicImage::from_decoder(dec)
        }
        ImageFormatKind::Png => {
            let dec = image::codecs::png::PngDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Error PNG: {}", e),
                }
            })?;
            DynamicImage::from_decoder(dec)
        }
        ImageFormatKind::Tiff => {
            let dec = image::codecs::tiff::TiffDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Error TIFF: {}", e),
                }
            })?;
            DynamicImage::from_decoder(dec)
        }
        ImageFormatKind::Webp => {
            let dec = image::codecs::webp::WebPDecoder::new(reader).map_err(|e| {
                EngineError::CorruptedFile {
                    detail: format!("Error WebP: {}", e),
                }
            })?;
            DynamicImage::from_decoder(dec)
        }
        _ => ImageReader::open(path)
            .map_err(EngineError::from_io)?
            .with_guessed_format()
            .map_err(EngineError::from_io)?
            .decode(),
    }
    .map_err(|e| EngineError::CorruptedFile {
        detail: format!("Imagen truncada o corrupta: {}", e),
    })
}

/// Full bounded decode into linear sRGB working space (RF12, RF13, RF14, RNF11).
/// Originals are opened strictly read-only.
pub fn decode_to_linear(path: &Path) -> EngineResult<LinearImage> {
    let started = Instant::now();
    let format = detect_and_validate_format(path)?;
    let hints = read_exif_and_color_hints(path);

    let img = if format.is_raw() {
        decode_raw_linear(path, format, &hints, started)?
    } else if format == ImageFormatKind::WicHeifAvif {
        decode_via_windows_wic(path, &hints)?
    } else {
        decode_raster_linear(path, format, &hints, started)?
    };

    if started.elapsed() > MAX_DECODE_DURATION {
        return Err(EngineError::DecodeTimeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    }

    Ok(img)
}

/// Decodes HEIC / HEIF / AVIF / JPEG XL via native Windows 11 WIC (Windows Imaging Component),
/// reading embedded `IWICColorContext` ICC profiles (fixes Apple iPhone Display P3 HEIC!).
#[cfg(windows)]
fn decode_via_windows_wic(
    path: &Path,
    hints: &ExifColorHints,
) -> EngineResult<LinearImage> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_WICPixelFormat32bppRGBA, IWICColorContext,
        IWICImagingFactory, WICBitmapDitherTypeNone, WICBitmapPaletteTypeCustom,
        WICColorContextExifColorSpace, WICColorContextProfile, WICDecodeMetadataCacheOnDemand,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
    };

    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).map_err(
                |e| EngineError::InvalidFormat {
                    detail: format!("No se pudo inicializar Windows WIC: {}", e),
                },
            )?;

        let wide_path: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        let decoder = factory
            .CreateDecoderFromFilename(
                PCWSTR(wide_path.as_ptr()),
                None,
                windows::Win32::Foundation::GENERIC_READ,
                WICDecodeMetadataCacheOnDemand,
            )
            .map_err(|_| EngineError::InvalidFormat {
                detail: "Windows no dispone del códec HEIF/AVIF instalado para este archivo. Instala 'Extensiones de imagen HEIF' o 'AV1' desde Microsoft Store.".into(),
            })?;

        let frame = decoder.GetFrame(0).map_err(|e| EngineError::CorruptedFile {
            detail: format!("Error al leer fotograma HEIF/AVIF: {}", e),
        })?;

        let mut w = 0u32;
        let mut h = 0u32;
        frame
            .GetSize(&mut w, &mut h)
            .map_err(|e| EngineError::CorruptedFile {
                detail: format!("Error de dimensiones WIC: {}", e),
            })?;
        check_dimension_bounds(w, h)?;

        // Extract embedded ICC color context (crucial for Apple iPhone Display P3 HEIC/HEIF/AVIF!)
        let mut wic_icc_bytes: Option<Vec<u8>> = None;
        let mut wic_exif_cs: Option<u32> = None;
        let mut ctx_count = 0u32;
        if frame.GetColorContexts(&mut [], &mut ctx_count).is_ok() && ctx_count > 0 {
            let mut contexts: Vec<Option<IWICColorContext>> = (0..ctx_count.min(4))
                .map(|_| factory.CreateColorContext().ok())
                .collect();
            let mut actual = 0u32;
            if frame.GetColorContexts(&mut contexts, &mut actual).is_ok() {
                for ctx in contexts.into_iter().take(actual as usize).flatten() {
                    if let Ok(ctype) = ctx.GetType() {
                        if ctype == WICColorContextProfile {
                            let mut byte_len = 0u32;
                            if ctx.GetProfileBytes(&mut [], &mut byte_len).is_ok()
                                && byte_len > 0
                                && byte_len <= 16_777_216
                            {
                                let mut buf = vec![0u8; byte_len as usize];
                                let mut read_len = 0u32;
                                if ctx.GetProfileBytes(&mut buf, &mut read_len).is_ok()
                                    && read_len > 0
                                {
                                    buf.truncate(read_len as usize);
                                    wic_icc_bytes = Some(buf);
                                    break;
                                }
                            }
                        } else if ctype == WICColorContextExifColorSpace {
                            if let Ok(cs) = ctx.GetExifColorSpace() {
                                wic_exif_cs = Some(cs);
                            }
                        }
                    }
                }
            }
        }

        let converter = factory
            .CreateFormatConverter()
            .map_err(|e| EngineError::Io(e.to_string()))?;
        converter
            .Initialize(
                &frame,
                &GUID_WICPixelFormat32bppRGBA,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .map_err(|e| EngineError::CorruptedFile {
                detail: format!("Error de conversión WIC a RGBA: {}", e),
            })?;

        let stride = w.saturating_mul(4);
        let mut rgba = vec![0u8; (stride as usize) * (h as usize)];
        converter
            .CopyPixels(std::ptr::null(), stride, &mut rgba)
            .map_err(|e| EngineError::CorruptedFile {
                detail: format!("Error al copiar píxeles WIC: {}", e),
            })?;

        let px_count = (w as usize) * (h as usize);
        let mut encoded_rgb = Vec::with_capacity(px_count * 3);
        let mut has_any_trans = false;
        let mut alpha = Vec::with_capacity(px_count);
        for chunk in rgba.chunks_exact(4) {
            encoded_rgb.push(chunk[0] as f32 / 255.0);
            encoded_rgb.push(chunk[1] as f32 / 255.0);
            encoded_rgb.push(chunk[2] as f32 / 255.0);
            if chunk[3] < 255 {
                has_any_trans = true;
            }
            alpha.push(chunk[3] as f32 / 255.0);
        }

        let (rgb, icc_name, detected_space) = if let Some(ref icc) = wic_icc_bytes {
            let desc = describe_icc_profile(icc).unwrap_or_else(|| "Perfil ICC (WIC)".into());
            let space = classify_icc_description(Some(&desc), false);
            let label = if hints.has_hdr_gain_map {
                format!("{} + HDR Gain Map", desc)
            } else {
                desc
            };
            match convert_icc_to_linear_srgb_rgb_f32(icc, &encoded_rgb) {
                Ok(lin) => (lin, label, space),
                Err(_) => (
                    encoded_rgb.par_iter().map(|&v| srgb_to_linear(v)).collect(),
                    "sRGB (WIC)".into(),
                    DetectedColorSpace::Srgb,
                ),
            }
        } else {
            let space = if wic_exif_cs == Some(2) {
                DetectedColorSpace::AdobeRgb
            } else if let Some(s) = hints.inferred_color_space {
                s
            } else if hints.camera_archetype == CameraMakeArchetype::Apple {
                // Modern Apple iPhone HEIC defaults to Display P3 when container omits explicit ICC
                DetectedColorSpace::DisplayP3
            } else {
                DetectedColorSpace::Srgb
            };
            let lin = convert_detected_space_to_linear_srgb_rgb_f32(space, &encoded_rgb)
                .unwrap_or_else(|_| encoded_rgb.par_iter().map(|&v| srgb_to_linear(v)).collect());
            let label = if hints.has_hdr_gain_map {
                format!("{} + HDR Gain Map (WIC)", space.label())
            } else {
                format!("{} (WIC)", space.label())
            };
            (lin, label, space)
        };

        Ok(LinearImage {
            width: w,
            height: h,
            rgb,
            alpha: if has_any_trans { Some(alpha) } else { None },
            metadata: DecodedMetadata {
                format: ImageFormatKind::WicHeifAvif,
                width: w,
                height: h,
                exif_orientation: hints.orientation,
                captured_at: hints.captured_at.clone(),
                has_alpha: has_any_trans,
                icc_profile_name: Some(icc_name),
                assumed_srgb_warning: false,
                is_raw: false,
                camera_model: hints.camera_model.clone(),
                camera_wb_kelvin_hint: None,
                camera_make: hints.camera_make.clone(),
                camera_archetype: hints.camera_archetype,
                detected_color_space: detected_space,
                has_hdr_gain_map: hints.has_hdr_gain_map,
            },
        })
    }
}

#[cfg(not(windows))]
fn decode_via_windows_wic(
    _path: &Path,
    _hints: &ExifColorHints,
) -> EngineResult<LinearImage> {
    Err(EngineError::InvalidFormat {
        detail: "El decodificador WIC de HEIF/AVIF solo está disponible en Windows".into(),
    })
}

/// Full-resolution RAW development applying black level, WB, Bayer demosaic, and camera matrix ONCE
/// into linear sRGB f32 working space (RF12, RF13, Figure 3).
fn decode_raw_linear(
    path: &Path,
    format: ImageFormatKind,
    hints: &ExifColorHints,
    started: Instant,
) -> EngineResult<LinearImage> {
    let raw_img = rawler::decode_file(path).map_err(|e| {
        let msg = e.to_string();
        if msg.to_lowercase().contains("unsupported") {
            EngineError::UnsupportedRaw { detail: msg }
        } else {
            EngineError::CorruptedFile { detail: msg }
        }
    })?;

    check_dimension_bounds(raw_img.width as u32, raw_img.height as u32)?;
    if started.elapsed() > MAX_DECODE_DURATION {
        return Err(EngineError::DecodeTimeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    }

    let developer = RawDevelop {
        steps: vec![
            ProcessingStep::Rescale,
            ProcessingStep::Demosaic,
            ProcessingStep::CropActiveArea,
            ProcessingStep::WhiteBalance,
            ProcessingStep::Calibrate,
            ProcessingStep::CropDefault,
        ],
    };

    let intermediate = developer.develop_intermediate(&raw_img).map_err(|e| {
        EngineError::CorruptedFile {
            detail: format!("Fallo en revelado lineal RAW: {}", e),
        }
    })?;

    let (width, height, rgb) = match intermediate {
        Intermediate::ThreeColor(c2d) => {
            let dim = c2d.dim();
            let w = dim.w as u32;
            let h = dim.h as u32;
            check_dimension_bounds(w, h)?;
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in &c2d.data {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            (w, h, rgb)
        }
        Intermediate::FourColor(c2d) => {
            let dim = c2d.dim();
            let w = dim.w as u32;
            let h = dim.h as u32;
            check_dimension_bounds(w, h)?;
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in &c2d.data {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            (w, h, rgb)
        }
        Intermediate::Monochrome(mono) => {
            let dim = mono.dim();
            let w = dim.w as u32;
            let h = dim.h as u32;
            check_dimension_bounds(w, h)?;
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for &v in &mono.data {
                rgb.push(v);
                rgb.push(v);
                rgb.push(v);
            }
            (w, h, rgb)
        }
    };

    let raw_orient = rawler_orientation_to_exif(raw_img.orientation);
    let final_orient = if hints.orientation != 1 {
        hints.orientation
    } else {
        raw_orient
    };
    let make = hints.camera_make.clone().or_else(|| {
        if raw_img.make.is_empty() {
            None
        } else {
            Some(raw_img.make.clone())
        }
    });
    let raw_model_opt = if raw_img.model.is_empty() {
        None
    } else {
        Some(raw_img.model.as_str())
    };
    let model = hints
        .camera_model
        .clone()
        .or_else(|| format_camera_display(make.as_deref(), raw_model_opt));
    let archetype = CameraMakeArchetype::detect(make.as_deref(), model.as_deref());
    let icc_label = if archetype != CameraMakeArchetype::Generic {
        format!("RAW Lineal ({}) -> RGB lineal", archetype.label())
    } else {
        "Cámara RAW -> RGB lineal sRGB".to_string()
    };

    Ok(LinearImage {
        width,
        height,
        rgb,
        alpha: None,
        metadata: DecodedMetadata {
            format,
            width,
            height,
            exif_orientation: final_orient,
            captured_at: hints.captured_at.clone(),
            has_alpha: false,
            icc_profile_name: Some(icc_label),
            assumed_srgb_warning: false,
            is_raw: true,
            camera_model: model,
            camera_wb_kelvin_hint: Some(5500),
            camera_make: make,
            camera_archetype: archetype,
            detected_color_space: DetectedColorSpace::CameraRawLinear,
            has_hdr_gain_map: hints.has_hdr_gain_map,
        },
    })
}

fn decode_raster_linear(
    path: &Path,
    format: ImageFormatKind,
    hints: &ExifColorHints,
    started: Instant,
) -> EngineResult<LinearImage> {
    let (probe_w, probe_h, has_alpha_header, icc_bytes) = probe_raster_header(path, format)?;
    check_dimension_bounds(probe_w, probe_h)?;

    let dyn_img = decode_dynamic_raster(path, format)?;

    if started.elapsed() > MAX_DECODE_DURATION {
        return Err(EngineError::DecodeTimeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    }

    let width = dyn_img.width();
    let height = dyn_img.height();
    check_dimension_bounds(width, height)?;

    // OpenEXR & Radiance HDR are ALREADY in scene-referred linear float RGB!
    let already_linear_hdr = matches!(format, ImageFormatKind::Exr | ImageFormatKind::Hdr);
    let has_custom_icc = icc_bytes.as_ref().map(|b| !b.is_empty()).unwrap_or(false);
    let is_wide_inferred = hints
        .inferred_color_space
        .map(|s| s.is_wide_gamut())
        .unwrap_or(false);

    // Ultra-fast parallel 256-entry LUT direct path for 8-bit sRGB rasters without custom ICC or wide gamut!
    if !already_linear_hdr && !has_custom_icc && !is_wide_inferred {
        let is_8bit = !matches!(
            dyn_img,
            DynamicImage::ImageRgb16(_)
                | DynamicImage::ImageRgba16(_)
                | DynamicImage::ImageRgb32F(_)
                | DynamicImage::ImageRgba32F(_)
        );
        if is_8bit {
            let lut = srgb_u8_to_linear_lut();
            let (linear_rgb, alpha) = if has_alpha_header || dyn_img.color().has_alpha() {
                let rgba = dyn_img.to_rgba8();
                let raw = rgba.as_raw();
                let px_count = (width as usize) * (height as usize);
                let mut rgb = vec![0.0_f32; px_count * 3];
                let mut a = vec![1.0_f32; px_count];
                rgb.par_chunks_mut(3)
                    .zip(a.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (dst, a_slot))| {
                        let s = i * 4;
                        dst[0] = lut[raw[s] as usize];
                        dst[1] = lut[raw[s + 1] as usize];
                        dst[2] = lut[raw[s + 2] as usize];
                        *a_slot = raw[s + 3] as f32 / 255.0;
                    });
                (rgb, Some(a))
            } else {
                let rgb8 = dyn_img.to_rgb8();
                let raw = rgb8.as_raw();
                let rgb: Vec<f32> = raw.par_iter().map(|&v| lut[v as usize]).collect();
                (rgb, None)
            };
            let (icc_name, det_space, warn) = resolve_raster_color_identity(format, None, hints);
            return Ok(LinearImage {
                width,
                height,
                rgb: linear_rgb,
                alpha,
                metadata: DecodedMetadata {
                    format,
                    width,
                    height,
                    exif_orientation: hints.orientation,
                    captured_at: hints.captured_at.clone(),
                    has_alpha: has_alpha_header,
                    icc_profile_name: Some(icc_name),
                    assumed_srgb_warning: warn,
                    is_raw: false,
                    camera_model: hints.camera_model.clone(),
                    camera_wb_kelvin_hint: None,
                    camera_make: hints.camera_make.clone(),
                    camera_archetype: hints.camera_archetype,
                    detected_color_space: det_space,
                    has_hdr_gain_map: hints.has_hdr_gain_map,
                },
            });
        }
    }

    let (encoded_rgb, alpha) = match dyn_img {
        DynamicImage::ImageRgb16(buf) => {
            let rgb: Vec<f32> = buf.as_raw().par_iter().map(|&v| v as f32 / 65535.0).collect();
            (rgb, None)
        }
        DynamicImage::ImageRgba16(buf) => {
            let raw = buf.as_raw();
            let px_count = (width as usize) * (height as usize);
            let mut rgb = vec![0.0_f32; px_count * 3];
            let mut a = vec![1.0_f32; px_count];
            rgb.par_chunks_mut(3)
                .zip(a.par_iter_mut())
                .enumerate()
                .for_each(|(i, (dst, a_slot))| {
                    let s = i * 4;
                    dst[0] = raw[s] as f32 / 65535.0;
                    dst[1] = raw[s + 1] as f32 / 65535.0;
                    dst[2] = raw[s + 2] as f32 / 65535.0;
                    *a_slot = raw[s + 3] as f32 / 65535.0;
                });
            (rgb, Some(a))
        }
        DynamicImage::ImageRgb32F(buf) => (buf.into_raw(), None),
        DynamicImage::ImageRgba32F(buf) => {
            let raw = buf.into_raw();
            let px_count = (width as usize) * (height as usize);
            let mut rgb = Vec::with_capacity(px_count * 3);
            let mut a = Vec::with_capacity(px_count);
            for chunk in raw.chunks_exact(4) {
                rgb.push(chunk[0]);
                rgb.push(chunk[1]);
                rgb.push(chunk[2]);
                a.push(chunk[3].clamp(0.0, 1.0));
            }
            (rgb, Some(a))
        }
        other => {
            if has_alpha_header || other.color().has_alpha() {
                let rgba = other.to_rgba8();
                let raw = rgba.as_raw();
                let px_count = (width as usize) * (height as usize);
                let mut rgb = vec![0.0_f32; px_count * 3];
                let mut a = vec![1.0_f32; px_count];
                rgb.par_chunks_mut(3)
                    .zip(a.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (dst, a_slot))| {
                        let s = i * 4;
                        dst[0] = raw[s] as f32 / 255.0;
                        dst[1] = raw[s + 1] as f32 / 255.0;
                        dst[2] = raw[s + 2] as f32 / 255.0;
                        *a_slot = raw[s + 3] as f32 / 255.0;
                    });
                (rgb, Some(a))
            } else {
                let rgb8 = other.to_rgb8();
                let rgb: Vec<f32> = rgb8.as_raw().par_iter().map(|&v| v as f32 / 255.0).collect();
                (rgb, None)
            }
        }
    };

    let (linear_rgb, icc_profile_name, detected_space, assumed_srgb_warning) = if already_linear_hdr {
        (
            encoded_rgb,
            Some("Lineal HDR / EXR".into()),
            DetectedColorSpace::HdrLinear,
            false,
        )
    } else {
        match icc_bytes {
            Some(ref bytes) if !bytes.is_empty() => {
                let desc = describe_icc_profile(bytes)
                    .unwrap_or_else(|| "Perfil ICC incrustado".to_string());
                let space = classify_icc_description(Some(&desc), false);
                let label = if hints.has_hdr_gain_map {
                    format!("{} + HDR Gain Map", desc)
                } else {
                    desc
                };
                match convert_icc_to_linear_srgb_rgb_f32(bytes, &encoded_rgb) {
                    Ok(lin) => (lin, Some(label), space, false),
                    Err(_) => {
                        let lin = encoded_rgb.par_iter().map(|&v| srgb_to_linear(v)).collect();
                        (
                            lin,
                            Some("sRGB (respaldo por ICC inválido)".into()),
                            DetectedColorSpace::Srgb,
                            true,
                        )
                    }
                }
            }
            _ => {
                let (label, space, warn) = resolve_raster_color_identity(format, None, hints);
                let lin = if space.is_wide_gamut() {
                    convert_detected_space_to_linear_srgb_rgb_f32(space, &encoded_rgb)
                        .unwrap_or_else(|_| {
                            encoded_rgb.par_iter().map(|&v| srgb_to_linear(v)).collect()
                        })
                } else {
                    encoded_rgb.par_iter().map(|&v| srgb_to_linear(v)).collect()
                };
                (lin, Some(label), space, warn)
            }
        }
    };

    Ok(LinearImage {
        width,
        height,
        rgb: linear_rgb,
        alpha,
        metadata: DecodedMetadata {
            format,
            width,
            height,
            exif_orientation: hints.orientation,
            captured_at: hints.captured_at.clone(),
            has_alpha: has_alpha_header,
            icc_profile_name,
            assumed_srgb_warning,
            is_raw: false,
            camera_model: hints.camera_model.clone(),
            camera_wb_kelvin_hint: None,
            camera_make: hints.camera_make.clone(),
            camera_archetype: hints.camera_archetype,
            detected_color_space: detected_space,
            has_hdr_gain_map: hints.has_hdr_gain_map,
        },
    })
}

fn rawler_orientation_to_exif(orient: rawler::Orientation) -> u16 {
    match orient {
        rawler::Orientation::Normal => 1,
        rawler::Orientation::HorizontalFlip => 2,
        rawler::Orientation::Rotate180 => 3,
        rawler::Orientation::VerticalFlip => 4,
        rawler::Orientation::Transpose => 5,
        rawler::Orientation::Rotate90 => 6,
        rawler::Orientation::Transverse => 7,
        rawler::Orientation::Rotate270 => 8,
        rawler::Orientation::Unknown => 1,
    }
}
