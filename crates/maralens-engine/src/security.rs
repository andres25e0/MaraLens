use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::error::{EngineError, EngineResult};

/// Normalizes a filesystem path into a canonical key for deduplication (RF03)
/// and strict sandbox boundary checks (RNF10).
pub fn normalize_existing_path(path: &Path) -> EngineResult<PathBuf> {
    std::fs::canonicalize(path).map_err(EngineError::from_io)
}

/// Normalizes a path string consistently on Windows (case-insensitive drive/path canonicalization).
pub fn canonical_path_key(path: &Path) -> EngineResult<String> {
    let canon = normalize_existing_path(path)?;
    let s = canon.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        Ok(s.to_lowercase())
    }
    #[cfg(not(windows))]
    {
        Ok(s)
    }
}

/// Strips Windows verbatim prefix `\\?\` for clean display in UI while keeping exact path semantics.
pub fn display_path_string(path: &Path) -> String {
    let s = path.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{}", stripped)
    } else if let Some(stripped) = s.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        s.to_string()
    }
}

/// Registry of directories authorized by explicit user dialog selection or app data ownership (RNF10).
/// Every filesystem read/write initiated from IPC is checked against canonicalized boundaries here,
/// blocking symlink or junction escapes outside authorized roots.
#[derive(Debug, Default)]
pub struct AuthorizedScope {
    read_roots: RwLock<Vec<PathBuf>>,
    write_roots: RwLock<Vec<PathBuf>>,
}

impl AuthorizedScope {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn allow_read_dir(&self, dir: &Path) -> EngineResult<PathBuf> {
        let canon = normalize_existing_path(dir)?;
        if !canon.is_dir() {
            return Err(EngineError::UnauthorizedPath);
        }
        let mut guard = self.read_roots.write().unwrap();
        if !guard.iter().any(|p| p == &canon) {
            guard.push(canon.clone());
        }
        Ok(canon)
    }

    pub fn allow_read_file(&self, file: &Path) -> EngineResult<PathBuf> {
        let canon = normalize_existing_path(file)?;
        if let Some(parent) = canon.parent() {
            let _ = self.allow_read_dir(parent);
        }
        Ok(canon)
    }

    pub fn allow_write_dir(&self, dir: &Path) -> EngineResult<PathBuf> {
        let canon = normalize_existing_path(dir)?;
        if !canon.is_dir() {
            return Err(EngineError::UnauthorizedPath);
        }
        let mut guard = self.write_roots.write().unwrap();
        if !guard.iter().any(|p| p == &canon) {
            guard.push(canon.clone());
        }
        Ok(canon)
    }

    /// Validates that `candidate` resolves (following all symlinks/junctions) strictly inside
    /// an authorized read directory (RNF10).
    pub fn validate_read_path(&self, candidate: &Path) -> EngineResult<PathBuf> {
        let canon = normalize_existing_path(candidate)?;
        let guard = self.read_roots.read().unwrap();
        if guard.iter().any(|root| path_starts_with_ci(&canon, root)) {
            Ok(canon)
        } else {
            Err(EngineError::UnauthorizedPath)
        }
    }

    /// Validates that `dest_dir` is an authorized write directory, `file_name` is a single safe
    /// filename component, and the final target NEVER overwrites any cataloged original file (RF35, RNF10).
    pub fn validate_export_target(
        &self,
        dest_dir: &Path,
        file_name: &str,
        cataloged_original_keys: &HashSet<String>,
    ) -> EngineResult<PathBuf> {
        let canon_dir = normalize_existing_path(dest_dir)?;
        let guard = self.write_roots.read().unwrap();
        if !guard.iter().any(|root| path_starts_with_ci(&canon_dir, root)) {
            return Err(EngineError::UnauthorizedPath);
        }

        // Disallow path traversal or separators in target filename
        if file_name.is_empty()
            || file_name.contains('/')
            || file_name.contains('\\')
            || file_name == "."
            || file_name == ".."
            || file_name.contains('\0')
        {
            return Err(EngineError::UnauthorizedPath);
        }

        let target = canon_dir.join(file_name);

        // If target already exists (including as a symlink!), canonicalize and verify it stays inside dest_dir
        let target_key = if target.exists() {
            let resolved = normalize_existing_path(&target)?;
            if !path_starts_with_ci(&resolved, &canon_dir) {
                return Err(EngineError::UnauthorizedPath);
            }
            path_key_from_canonical(&resolved)
        } else {
            path_key_from_canonical(&target)
        };

        if cataloged_original_keys.contains(&target_key) {
            return Err(EngineError::OriginalOverwriteBlocked);
        }

        Ok(target)
    }
}

fn path_key_from_canonical(path: &Path) -> String {
    let s = path.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        s.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        s
    }
}

fn path_starts_with_ci(path: &Path, root: &Path) -> bool {
    #[cfg(windows)]
    {
        let p = path.to_string_lossy().to_lowercase();
        let r = root.to_string_lossy().to_lowercase();
        if p == r {
            return true;
        }
        let r_slash = if r.ends_with('\\') {
            r
        } else {
            format!("{}\\", r)
        };
        p.starts_with(&r_slash)
    }
    #[cfg(not(windows))]
    {
        path.starts_with(root)
    }
}

/// Detects whether a path resides on a removable drive (SD card, USB stick, optical media) (RF01).
pub fn is_removable_drive(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;

        const DRIVE_REMOVABLE: u32 = 2;
        const DRIVE_CDROM: u32 = 5;

        let display = display_path_string(path);
        let bytes = display.as_bytes();
        if bytes.len() >= 2 && bytes[1] == b':' {
            let root = format!("{}:\\", display.chars().next().unwrap_or('C'));
            let wide: Vec<u16> = std::ffi::OsStr::new(&root)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let drive_type = unsafe { GetDriveTypeW(wide.as_ptr()) };
            return drive_type == DRIVE_REMOVABLE || drive_type == DRIVE_CDROM;
        }
        false
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}
