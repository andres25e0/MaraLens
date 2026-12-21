use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Formato de archivo no válido o extensión inconsistente: {detail}")]
    InvalidFormat { detail: String },

    #[error("Variante RAW no compatible o no admitida: {detail}")]
    UnsupportedRaw { detail: String },

    #[error("Archivo dañado o truncado: {detail}")]
    CorruptedFile { detail: String },

    #[error("Dimensiones de imagen fuera del límite seguro ({width}x{height})")]
    DimensionLimitExceeded { width: u32, height: u32 },

    #[error("Presupuesto de memoria excedido al decodificar ({bytes} bytes)")]
    MemoryLimitExceeded { bytes: u64 },

    #[error("Tiempo máximo de decodificación excedido ({elapsed_ms} ms)")]
    DecodeTimeout { elapsed_ms: u64 },

    #[error("Ruta fuera de las carpetas autorizadas")]
    UnauthorizedPath,

    #[error("Operación bloqueada: no se permite sobrescribir un archivo original")]
    OriginalOverwriteBlocked,

    #[error("Receta o ajuste preestablecido inválido: {detail}")]
    InvalidRecipe { detail: String },

    #[error("Versión futura de receta/ajuste no soportada (v{found}, máx v{max_supported})")]
    UnsupportedFutureVersion { found: u32, max_supported: u32 },

    #[error("Punto saturado: selecciona un área gris neutra sin recorte para equilibrar blancos")]
    SaturatedSample,

    #[error("Error de almacenamiento insuficiente en disco destino")]
    DiskFull,

    #[error("Validación fallida del archivo exportado antes de publicarlo: {detail}")]
    ExportValidationFailed { detail: String },

    #[error("El archivo original no está disponible en disco")]
    PhotoMissing,

    #[error("La identidad del archivo elegido no coincide con el original catalogado")]
    RelinkMismatch {
        expected_fingerprint: String,
        actual_fingerprint: String,
    },

    #[error("Operación cancelada por el usuario")]
    Cancelled,

    #[error("Aceleración GPU no disponible: {detail}")]
    GpuUnavailable { detail: String },

    #[error("Error de migración del catálogo (respaldo preservado): {detail}")]
    MigrationFailed { detail: String },

    #[error("Error de base de datos del catálogo: {0}")]
    Database(String),

    #[error("Error de entrada/salida: {0}")]
    Io(String),
}

impl EngineError {
    pub fn code(&self) -> &'static str {
        match self {
            EngineError::InvalidFormat { .. } => "ML-E001",
            EngineError::UnsupportedRaw { .. } => "ML-E002",
            EngineError::CorruptedFile { .. } => "ML-E003",
            EngineError::DimensionLimitExceeded { .. } => "ML-E004",
            EngineError::MemoryLimitExceeded { .. } => "ML-E005",
            EngineError::DecodeTimeout { .. } => "ML-E006",
            EngineError::UnauthorizedPath => "ML-E007",
            EngineError::OriginalOverwriteBlocked => "ML-E008",
            EngineError::InvalidRecipe { .. } => "ML-E009",
            EngineError::UnsupportedFutureVersion { .. } => "ML-E010",
            EngineError::SaturatedSample => "ML-E011",
            EngineError::DiskFull => "ML-E012",
            EngineError::ExportValidationFailed { .. } => "ML-E013",
            EngineError::PhotoMissing => "ML-E014",
            EngineError::RelinkMismatch { .. } => "ML-E015",
            EngineError::Cancelled => "ML-E016",
            EngineError::GpuUnavailable { .. } => "ML-E017",
            EngineError::MigrationFailed { .. } => "ML-E018",
            EngineError::Database(_) => "ML-E019",
            EngineError::Io(_) => "ML-E020",
        }
    }

    /// Returns a privacy-safe summary with no file paths, usernames, or GPS data (RNF12).
    pub fn sanitized_message(&self) -> String {
        match self {
            EngineError::InvalidFormat { .. } => "Invalid or mismatched image format".into(),
            EngineError::UnsupportedRaw { .. } => "Unsupported RAW camera variant".into(),
            EngineError::CorruptedFile { .. } => "Corrupted or truncated image payload".into(),
            EngineError::DimensionLimitExceeded { width, height } => {
                format!("Image dimensions {}x{} exceed safety limit", width, height)
            }
            EngineError::MemoryLimitExceeded { bytes } => {
                format!("Memory budget exceeded ({} bytes)", bytes)
            }
            EngineError::DecodeTimeout { elapsed_ms } => {
                format!("Decode timeout after {} ms", elapsed_ms)
            }
            EngineError::UnauthorizedPath => "Access outside authorized directory rejected".into(),
            EngineError::OriginalOverwriteBlocked => {
                "Attempt to overwrite cataloged original blocked".into()
            }
            EngineError::InvalidRecipe { .. } => "Invalid recipe or preset parameters".into(),
            EngineError::UnsupportedFutureVersion {
                found,
                max_supported,
            } => format!(
                "Unsupported future schema v{} (max v{})",
                found, max_supported
            ),
            EngineError::SaturatedSample => "White balance eyedropper hit saturated pixel".into(),
            EngineError::DiskFull => "Insufficient storage space on destination drive".into(),
            EngineError::ExportValidationFailed { .. } => {
                "Export temporary file validation failed".into()
            }
            EngineError::PhotoMissing => "Original source media unavailable".into(),
            EngineError::RelinkMismatch { .. } => "Relink candidate identity mismatch".into(),
            EngineError::Cancelled => "Operation cancelled by user".into(),
            EngineError::GpuUnavailable { .. } => "GPU backend unavailable; CPU fallback active".into(),
            EngineError::MigrationFailed { .. } => "Catalog schema migration rolled back".into(),
            EngineError::Database(_) => "Catalog SQLite error".into(),
            EngineError::Io(_) => "Filesystem I/O error".into(),
        }
    }

    pub fn from_io(err: std::io::Error) -> Self {
        let raw_os = err.raw_os_error();
        // Windows ERROR_DISK_FULL (112), ERROR_HANDLE_DISK_FULL (39), Unix ENOSPC (28)
        if err.kind() == std::io::ErrorKind::StorageFull
            || matches!(raw_os, Some(112) | Some(39) | Some(28))
        {
            EngineError::DiskFull
        } else {
            EngineError::Io(err.to_string())
        }
    }
}

impl From<rusqlite::Error> for EngineError {
    fn from(value: rusqlite::Error) -> Self {
        EngineError::Database(value.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticErrorEntry {
    pub timestamp_utc: String,
    pub code: String,
    pub module: String,
    pub summary: String,
}

pub type EngineResult<T> = Result<T, EngineError>;
