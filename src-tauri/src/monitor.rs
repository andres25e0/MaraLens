use std::path::PathBuf;

use maralens_engine::color::{describe_icc_profile, load_icc_profile_bytes};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorProfileInfo {
    pub monitor_name: String,
    pub profile_name: String,
    pub has_custom_icc: bool,
    pub single_stage_note: String,
}

#[derive(Debug, Clone)]
pub struct LoadedMonitorProfile {
    pub info: MonitorProfileInfo,
    pub icc_bytes: Option<Vec<u8>>,
}

/// Reads the active Windows monitor ICC profile using Win32 GDI `GetICMProfileW` (RF15).
/// When the user moves the window across monitors, calling this refreshes the active display profile.
/// Note on WebView2: standard 2D `<canvas>` submits sRGB-encoded values to Chromium/WebView2 without
/// double-profiling when MaraLens performs a single final output transform in Rust (Page 6).
pub fn query_monitor_profile(monitor_device_hint: Option<&str>) -> LoadedMonitorProfile {
    #[cfg(windows)]
    {
        if let Some((dev_name, icc_path)) = lookup_windows_icm_path(monitor_device_hint) {
            if let Some(bytes) = load_icc_profile_bytes(&icc_path) {
                let desc = describe_icc_profile(&bytes)
                    .or_else(|| {
                        icc_path
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                    })
                    .unwrap_or_else(|| "Perfil ICC del monitor".to_string());
                let is_default_srgb = desc.to_lowercase().contains("srgb");
                return LoadedMonitorProfile {
                    info: MonitorProfileInfo {
                        monitor_name: dev_name,
                        profile_name: desc,
                        has_custom_icc: !is_default_srgb,
                        single_stage_note: "Transformación final única en motor Rust (sin doble conversión WebView2)".into(),
                    },
                    icc_bytes: Some(bytes),
                };
            }
        }
    }

    let _ = monitor_device_hint;
    LoadedMonitorProfile {
        info: MonitorProfileInfo {
            monitor_name: "Pantalla principal".into(),
            profile_name: "sRGB IEC61966-2.1 (estándar)".into(),
            has_custom_icc: false,
            single_stage_note:
                "Transformación final única en motor Rust hacia sRGB (WebView2 estándar)".into(),
        },
        icc_bytes: None,
    }
}

#[cfg(windows)]
fn lookup_windows_icm_path(monitor_hint: Option<&str>) -> Option<(String, PathBuf)> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Graphics::Gdi::{CreateDCW, DeleteDC, GetDC, ReleaseDC};
    use windows_sys::Win32::UI::ColorSystem::GetICMProfileW;

    unsafe {
        let (hdc, owned_dc, name) = if let Some(dev) = monitor_hint.filter(|s| !s.is_empty()) {
            let driver: Vec<u16> = OsStr::new("DISPLAY")
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let device: Vec<u16> = OsStr::new(dev)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let dc = CreateDCW(
                driver.as_ptr(),
                device.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
            );
            if !dc.is_null() {
                (dc, true, dev.to_string())
            } else {
                (GetDC(std::ptr::null_mut()), false, "Pantalla principal".to_string())
            }
        } else {
            (GetDC(std::ptr::null_mut()), false, "Pantalla principal".to_string())
        };

        if hdc.is_null() {
            return None;
        }

        let mut buf = vec![0u16; 1024];
        let mut len: u32 = buf.len() as u32;
        let ok = GetICMProfileW(hdc, &mut len, buf.as_mut_ptr());

        if owned_dc {
            DeleteDC(hdc);
        } else {
            ReleaseDC(std::ptr::null_mut(), hdc);
        }

        if ok == 0 {
            return None;
        }

        let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let path_str = String::from_utf16_lossy(&buf[..nul_pos]);
        if path_str.is_empty() {
            None
        } else {
            Some((name, PathBuf::from(path_str)))
        }
    }
}
