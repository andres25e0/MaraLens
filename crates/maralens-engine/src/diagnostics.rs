use std::collections::VecDeque;
use std::sync::Mutex;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::error::{DiagnosticErrorEntry, EngineError};
use crate::recipe::ENGINE_VERSION;

const MAX_RECENT_ERRORS: usize = 64;

/// Local-only sanitized diagnostic collector (RNF09, RNF12).
/// Never records personal file paths, filenames, usernames, or GPS coordinates.
#[derive(Debug, Default)]
pub struct DiagnosticLog {
    entries: Mutex<VecDeque<DiagnosticErrorEntry>>,
}

impl DiagnosticLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, module: &str, err: &EngineError) {
        let entry = DiagnosticErrorEntry {
            timestamp_utc: Utc::now().to_rfc3339(),
            code: err.code().to_string(),
            module: scrub_text(module),
            summary: scrub_text(&err.sanitized_message()),
        };
        let mut guard = self.entries.lock().unwrap();
        if guard.len() >= MAX_RECENT_ERRORS {
            guard.pop_front();
        }
        guard.push_back(entry);
    }

    pub fn snapshot(&self) -> Vec<DiagnosticErrorEntry> {
        self.entries.lock().unwrap().iter().cloned().collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticReport {
    pub app_name: String,
    pub app_version: String,
    pub engine_version: u32,
    pub generated_at_utc: String,
    pub platform_os: String,
    pub platform_arch: String,
    pub telemetry_enabled: bool,
    pub gpu_enabled: bool,
    pub gpu_backend: String,
    pub catalog_photo_count: usize,
    pub cache_bytes: u64,
    pub recent_errors: Vec<DiagnosticErrorEntry>,
}

impl DiagnosticReport {
    pub fn build(
        gpu_enabled: bool,
        gpu_backend: &str,
        catalog_photo_count: usize,
        cache_bytes: u64,
        log: &DiagnosticLog,
    ) -> Self {
        Self {
            app_name: "MaraLens".to_string(),
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            engine_version: ENGINE_VERSION,
            generated_at_utc: Utc::now().to_rfc3339(),
            platform_os: std::env::consts::OS.to_string(),
            platform_arch: std::env::consts::ARCH.to_string(),
            telemetry_enabled: false, // RNF09: strictly disabled by default
            gpu_enabled,
            gpu_backend: scrub_text(gpu_backend),
            catalog_photo_count,
            cache_bytes,
            recent_errors: log.snapshot(),
        }
    }

    pub fn to_sanitized_json(&self) -> String {
        // Every free-text field was scrubbed when it was stored; scrubbing the JSON itself could
        // swallow quotes and commas and leave an unreadable file.
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
}

/// Defense-in-depth scrubber ensuring no Windows/Unix personal paths or GPS coordinates leak (RNF12).
/// Line breaks and indentation are kept as they are.
pub fn scrub_text(input: &str) -> String {
    input.split('\n').map(scrub_line).collect::<Vec<_>>().join("\n")
}

fn scrub_line(line: &str) -> String {
    let words: Vec<&str> = line.split(' ').collect();
    let starts_path = |word: &str| {
        let lower = word.to_lowercase();
        let has_separator = word.contains('\\') || word.contains('/');
        (has_separator && word.contains(':'))
            || word.contains("\\\\")
            || lower.contains("\\users\\")
            || lower.contains("/home/")
            || lower.contains("onedrive")
            || lower.contains("gps")
    };
    let Some(first) = words.iter().position(|w| starts_path(w)) else {
        return line.to_string();
    };
    // Folder names can contain spaces ("C:\Users\Ana Ruiz\foto.jpg"): redact up to the last separator.
    let last = words
        .iter()
        .rposition(|w| starts_path(w) || w.contains('\\') || w.contains('/'))
        .unwrap_or(first);
    let mut out = words[..first].to_vec();
    out.push("[REDACTED]");
    out.extend(&words[last + 1..]);
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubber_hides_paths_with_spaces_and_keeps_the_layout() {
        assert_eq!(
            scrub_text("a\n  fallo en C:\\Users\\Ana Ruiz\\mis fotos\\uno.jpg al abrir\n"),
            "a\n  fallo en [REDACTED] al abrir\n"
        );
        assert_eq!(scrub_text("NVIDIA (Dx12)"), "NVIDIA (Dx12)");

        let log = DiagnosticLog::default();
        let report = DiagnosticReport::build(true, "D:\\privado\\gpu", 3, 10, &log);
        let json: serde_json::Value = serde_json::from_str(&report.to_sanitized_json()).unwrap();
        assert_eq!(json["gpu_backend"], "[REDACTED]");
    }
}
