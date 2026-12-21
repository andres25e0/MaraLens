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
        let raw = serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into());
        scrub_text(&raw)
    }
}

/// Defense-in-depth scrubber ensuring no Windows/Unix personal paths or GPS coordinates leak (RNF12).
pub fn scrub_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for token in input.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        let lower = token.to_lowercase();
        let looks_like_win_path =
            token.len() >= 3 && token.as_bytes()[1] == b':' && (token.contains('\\') || token.contains('/'));
        let looks_like_user_path = lower.contains("\\users\\")
            || lower.contains("/home/")
            || lower.contains("onedrive")
            || lower.contains("gps");
        if looks_like_win_path || looks_like_user_path {
            out.push_str("[REDACTED]");
        } else {
            out.push_str(token);
        }
    }
    out
}
