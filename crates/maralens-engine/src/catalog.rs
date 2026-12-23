use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::Utc;
use rayon::prelude::*;
use rusqlite::backup::Backup;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use walkdir::WalkDir;

use crate::camera_profiles::{
    classify_icc_description, CameraColorProfile, CameraMakeArchetype, DetectedColorSpace,
};
use crate::decode::{
    compute_file_fingerprint, inspect_photo, DecodedMetadata, SUPPORTED_IMPORT_EXTENSIONS,
};
use crate::error::{EngineError, EngineResult};
use crate::recipe::{AdjustmentGroup, PartialRecipeGroups, PresetDocument, Recipe, ENGINE_VERSION};
use crate::security::{canonical_path_key, display_path_string, is_removable_drive};

pub const CATALOG_SCHEMA_VERSION: i32 = 1;

/// Version of the pixels kept in the cache. Raise it whenever the same photo and recipe give a different
/// picture, so that what earlier versions stored is generated again.
/// 2: colors of photos with an embedded ICC profile (1.3.1).
const CACHE_VERSION: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotoRecord {
    pub id: String,
    pub path: String,
    pub folder: String,
    pub file_name: String,
    pub fingerprint: String,
    pub format: String,
    pub is_raw: bool,
    pub width: u32,
    pub height: u32,
    pub orientation: u16,
    pub has_alpha: bool,
    pub icc_profile_name: Option<String>,
    pub assumed_srgb_warning: bool,
    pub camera_model: Option<String>,
    pub captured_at: Option<String>,
    pub imported_at: String,
    pub stars: u8,
    pub is_favorite: bool,
    pub is_edited: bool,
    pub is_missing: bool,
    pub active_revision_id: String,
    pub active_revision_number: i64,
    pub thumbnail_path: Option<String>,
    /// Computed manufacturer archetype (Apple, Canon, Sony, Nikon, Fujifilm, Android, Generic).
    #[serde(default)]
    pub camera_archetype: CameraMakeArchetype,
    /// Computed detected color scale (sRGB, Display P3, Adobe RGB, RAW Linear, HDR Linear, etc.).
    #[serde(default)]
    pub detected_color_space: DetectedColorSpace,
    /// Recommended camera color profile for one-click Auto matching.
    #[serde(default)]
    pub recommended_profile: CameraColorProfile,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevisionRecord {
    pub id: String,
    pub photo_id: String,
    pub number: i64,
    pub label: String,
    pub recipe: Recipe,
    pub engine_version: u32,
    pub created_at: String,
    pub is_active: bool,
}

/// History entry without its recipe. Recipes can embed large AI mask bitmaps, so listing a long
/// history with them would ship megabytes the History panel never uses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevisionSummary {
    pub id: String,
    pub photo_id: String,
    pub number: i64,
    pub label: String,
    pub engine_version: u32,
    pub created_at: String,
    pub is_active: bool,
}

impl From<RevisionRecord> for RevisionSummary {
    fn from(r: RevisionRecord) -> Self {
        Self {
            id: r.id,
            photo_id: r.photo_id,
            number: r.number,
            label: r.label,
            engine_version: r.engine_version,
            created_at: r.created_at,
            is_active: r.is_active,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetRecord {
    pub id: String,
    pub name: String,
    pub schema_version: u32,
    pub engine_version: u32,
    pub groups: PartialRecipeGroups,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderSummary {
    pub folder_path: String,
    pub display_name: String,
    pub count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhotoFilter {
    pub folder: Option<String>,
    pub favorites_only: bool,
    pub edited_only: bool,
    pub missing_only: bool,
    pub min_stars: u8,
    pub search_name: Option<String>,
    pub date_prefix: Option<String>,
    /// "imported_desc", "date_desc", "name_asc", "stars_desc"
    pub sort_by: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportFailureItem {
    pub file_name: String,
    pub path: String,
    pub code: String,
    pub reason: String,
    pub suggested_action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportReport {
    pub added_ids: Vec<String>,
    pub added_count: usize,
    pub duplicate_count: usize,
    pub skipped_count: usize,
    pub errors: Vec<ImportFailureItem>,
    pub removable_media_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchApplyResult {
    pub batch_op_id: String,
    pub affected_photo_ids: Vec<String>,
    pub groups: Vec<AdjustmentGroup>,
}

/// Outcome of reverting a batch. Photos edited again after the batch keep those edits and are
/// reported in `skipped_photo_ids`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchRevertResult {
    pub reverted_photo_ids: Vec<String>,
    pub skipped_photo_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStats {
    pub cache_dir: String,
    pub file_count: usize,
    pub total_bytes: u64,
    pub indexed_entries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportJobRecord {
    pub id: String,
    pub revision_id: String,
    pub photo_id: String,
    pub destination: String,
    pub status: String,
    pub error: Option<String>,
    pub created_at: String,
}

/// Files discovered for an import, before reading any of them. Needs no catalog access, so the slow
/// disk work can run while other commands keep using the database.
pub struct ImportPlan {
    candidates: Vec<ImportCandidate>,
    duplicate_count: usize,
    skipped_count: usize,
    errors: Vec<ImportFailureItem>,
    removable_media_detected: bool,
}

struct ImportCandidate {
    path: PathBuf,
    file_name: String,
    path_key: String,
}

/// Import whose files were already validated and fingerprinted; ready for `Catalog::commit_import`.
pub struct InspectedImport {
    plan: ImportPlan,
    accepted: Vec<(ImportCandidate, DecodedMetadata, String)>,
}

impl ImportPlan {
    /// Walks the inputs, filters unsupported extensions and drops files already in `known_keys`
    /// (normalized paths from `Catalog::all_original_path_keys`) (RF01, RF03).
    pub fn discover(
        inputs: &[PathBuf],
        include_subfolders: bool,
        known_keys: &HashSet<String>,
    ) -> Self {
        let (files, removable_media_detected) =
            Catalog::collect_import_paths(inputs, include_subfolders);
        let mut plan = Self {
            candidates: Vec::new(),
            duplicate_count: 0,
            skipped_count: 0,
            errors: Vec::new(),
            removable_media_detected,
        };
        let mut seen_keys = HashSet::new();

        for path in files {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if !SUPPORTED_IMPORT_EXTENSIONS.contains(&ext.as_str()) {
                plan.skipped_count += 1;
                continue;
            }

            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "desconocido".into());
            match canonical_path_key(&path) {
                Ok(path_key) => {
                    if known_keys.contains(&path_key) || !seen_keys.insert(path_key.clone()) {
                        plan.duplicate_count += 1;
                    } else {
                        plan.candidates.push(ImportCandidate { path, file_name, path_key });
                    }
                }
                Err(err) => plan.errors.push(ImportFailureItem {
                    file_name,
                    path: display_path_string(&path),
                    code: err.code().to_string(),
                    reason: err.to_string(),
                    suggested_action: "Verificar permisos de lectura o elegir otra ubicación".into(),
                }),
            }
        }
        plan
    }

    /// Validates headers and fingerprints every candidate across CPU cores (RF02).
    pub fn inspect(mut self) -> InspectedImport {
        let inspected: Vec<_> = std::mem::take(&mut self.candidates)
            .into_par_iter()
            .map(|candidate| {
                let result = inspect_photo(&candidate.path);
                (candidate, result)
            })
            .collect();

        let mut accepted = Vec::with_capacity(inspected.len());
        for (candidate, result) in inspected {
            match result {
                Ok((meta, fingerprint)) => accepted.push((candidate, meta, fingerprint)),
                Err(err) => {
                    let action = match err {
                        EngineError::InvalidFormat { .. } => {
                            "Comprobar que la extensión coincida con el contenido real del archivo"
                        }
                        EngineError::UnsupportedRaw { .. } => {
                            "Convertir el RAW a DNG estándar o verificar compatibilidad de cámara"
                        }
                        EngineError::CorruptedFile { .. } => {
                            "Volver a intentar la lectura desde la copia de respaldo"
                        }
                        _ => "Volver a intentar la lectura o elegir otra ubicación",
                    };
                    self.errors.push(ImportFailureItem {
                        file_name: candidate.file_name,
                        path: display_path_string(&candidate.path),
                        code: err.code().to_string(),
                        reason: err.to_string(),
                        suggested_action: action.into(),
                    });
                }
            }
        }
        InspectedImport { plan: self, accepted }
    }
}

/// Columns read by `map_photo_row`, in order. The thumbnail joined is the one of the ACTIVE revision.
const PHOTO_SELECT: &str = r#"
    SELECT f.id, f.ruta, f.carpeta, f.nombre_archivo, f.huella, f.formato, f.es_raw,
           f.ancho, f.alto, f.orientacion, f.tiene_alfa, f.perfil_icc,
           f.aviso_srgb_asumido, f.modelo_camara, f.fecha_captura, f.fecha_importacion,
           f.estrellas, f.favorita, f.editada, f.revision_activa_id,
           COALESCE(r.numero, 0),
           (SELECT c.archivo_cache FROM cache c
             WHERE c.foto_id = f.id AND c.revision_id = f.revision_activa_id
               AND c.escala = 'thumb' AND c.version_motor = ?1
             LIMIT 1)
    FROM foto f
    LEFT JOIN revision r ON r.id = f.revision_activa_id
"#;

/// Maps a `PHOTO_SELECT` row. `is_missing` is left false: it needs a disk access the caller decides on.
fn map_photo_row(row: &rusqlite::Row<'_>, cache_dir: &Path) -> rusqlite::Result<PhotoRecord> {
    let is_raw = row.get::<_, i64>(6)? != 0;
    let icc_profile_name: Option<String> = row.get(11)?;
    let camera_model: Option<String> = row.get(13)?;
    let camera_archetype = CameraMakeArchetype::detect(None, camera_model.as_deref());
    let detected_color_space = classify_icc_description(icc_profile_name.as_deref(), is_raw);
    let recommended_profile = camera_archetype.recommended_profile(detected_color_space);
    let thumbnail: Option<String> = row.get(21)?;
    Ok(PhotoRecord {
        id: row.get(0)?,
        path: row.get(1)?,
        folder: row.get(2)?,
        file_name: row.get(3)?,
        fingerprint: row.get(4)?,
        format: row.get(5)?,
        is_raw,
        width: row.get(7)?,
        height: row.get(8)?,
        orientation: row.get(9)?,
        has_alpha: row.get::<_, i64>(10)? != 0,
        icc_profile_name,
        assumed_srgb_warning: row.get::<_, i64>(12)? != 0,
        camera_model,
        captured_at: row.get(14)?,
        imported_at: row.get(15)?,
        stars: row.get::<_, u8>(16)?,
        is_favorite: row.get::<_, i64>(17)? != 0,
        is_edited: row.get::<_, i64>(18)? != 0,
        is_missing: false,
        active_revision_id: row.get(19)?,
        active_revision_number: row.get(20)?,
        thumbnail_path: thumbnail.map(|rel| display_path_string(&cache_dir.join(rel))),
        camera_archetype,
        detected_color_space,
        recommended_profile,
    })
}

/// (photo id, revision active before the batch, number of the revision the batch added, its id).
type BatchPreviousState = (String, String, i64, String);

fn parse_batch_states(json: &str) -> EngineResult<Vec<BatchPreviousState>> {
    if let Ok(states) = serde_json::from_str(json) {
        return Ok(states);
    }
    // Batches stored by MaraLens 1.0.0 lack the id of the revision they added.
    let legacy: Vec<(String, String, i64)> =
        serde_json::from_str(json).map_err(|e| EngineError::Database(e.to_string()))?;
    Ok(legacy
        .into_iter()
        .map(|(photo, previous, number)| (photo, previous, number, String::new()))
        .collect())
}

/// Deletes every cached file of a photo along with its index rows.
fn discard_photo_cache(conn: &Connection, cache_dir: &Path, photo_id: &str) -> EngineResult<()> {
    let mut stmt = conn.prepare_cached("SELECT archivo_cache FROM cache WHERE foto_id = ?1")?;
    let files: Vec<String> = stmt
        .query_map(params![photo_id], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for rel in files {
        let _ = std::fs::remove_file(cache_dir.join(rel));
    }
    conn.execute("DELETE FROM cache WHERE foto_id = ?1", params![photo_id])?;
    Ok(())
}

/// SQLite-backed non-destructive catalog & external cache manager (Table 13, RNF01, RNF02).
pub struct Catalog {
    db_path: PathBuf,
    cache_dir: PathBuf,
    conn: Connection,
}

impl Catalog {
    pub fn open(db_path: impl AsRef<Path>, cache_dir: impl AsRef<Path>) -> EngineResult<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        let cache_dir = cache_dir.as_ref().to_path_buf();

        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).map_err(EngineError::from_io)?;
        }
        std::fs::create_dir_all(&cache_dir).map_err(EngineError::from_io)?;

        let conn = Connection::open(&db_path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;

        let mut catalog = Self {
            db_path,
            cache_dir,
            conn,
        };
        catalog.ensure_migrated()?;
        Ok(catalog)
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Creates a consistent SQLite backup using SQLite Online Backup API (RNF01).
    pub fn create_consistent_backup(&self, backup_path: &Path) -> EngineResult<()> {
        if let Some(parent) = backup_path.parent() {
            std::fs::create_dir_all(parent).map_err(EngineError::from_io)?;
        }
        let mut dst = Connection::open(backup_path)?;
        let backup = Backup::new(&self.conn, &mut dst)?;
        backup.run_to_completion(64, Duration::from_millis(5), None)?;
        Ok(())
    }

    /// Runs schema initialization/migrations with automatic pre-migration consistent backup (RNF01).
    fn ensure_migrated(&mut self) -> EngineResult<()> {
        let current_ver: i32 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;

        if current_ver == CATALOG_SCHEMA_VERSION {
            return Ok(());
        }

        if current_ver > CATALOG_SCHEMA_VERSION {
            return Err(EngineError::UnsupportedFutureVersion {
                found: current_ver as u32,
                max_supported: CATALOG_SCHEMA_VERSION as u32,
            });
        }

        // Before altering an existing populated database, write a consistent backup (RNF01)
        if current_ver > 0 {
            let backup_name = format!(
                "catalog_backup_v{}_{}.sqlite",
                current_ver,
                Utc::now().format("%Y%m%d_%H%M%S")
            );
            let backup_path = self
                .db_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("backups")
                .join(backup_name);
            self.create_consistent_backup(&backup_path)?;
        }

        let tx = self.conn.transaction()?;
        tx.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS foto (
                id TEXT PRIMARY KEY,
                ruta TEXT NOT NULL,
                ruta_clave TEXT NOT NULL UNIQUE,
                carpeta TEXT NOT NULL,
                nombre_archivo TEXT NOT NULL,
                huella TEXT NOT NULL,
                formato TEXT NOT NULL,
                es_raw INTEGER NOT NULL DEFAULT 0,
                ancho INTEGER NOT NULL,
                alto INTEGER NOT NULL,
                orientacion INTEGER NOT NULL DEFAULT 1,
                tiene_alfa INTEGER NOT NULL DEFAULT 0,
                perfil_icc TEXT,
                aviso_srgb_asumido INTEGER NOT NULL DEFAULT 0,
                modelo_camara TEXT,
                fecha_captura TEXT,
                fecha_importacion TEXT NOT NULL,
                estrellas INTEGER NOT NULL DEFAULT 0 CHECK (estrellas BETWEEN 0 AND 5),
                favorita INTEGER NOT NULL DEFAULT 0 CHECK (favorita IN (0, 1)),
                editada INTEGER NOT NULL DEFAULT 0 CHECK (editada IN (0, 1)),
                revision_activa_id TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS revision (
                id TEXT PRIMARY KEY,
                foto_id TEXT NOT NULL REFERENCES foto(id) ON DELETE CASCADE,
                numero INTEGER NOT NULL,
                etiqueta TEXT NOT NULL,
                receta_json TEXT NOT NULL,
                motor INTEGER NOT NULL,
                fecha TEXT NOT NULL,
                UNIQUE(foto_id, numero)
            );

            CREATE INDEX IF NOT EXISTS idx_revision_foto ON revision(foto_id, numero);

            CREATE TABLE IF NOT EXISTS ajuste (
                id TEXT PRIMARY KEY,
                nombre TEXT NOT NULL,
                version INTEGER NOT NULL,
                motor INTEGER NOT NULL,
                grupos_json TEXT NOT NULL,
                fecha TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trabajo (
                id TEXT PRIMARY KEY,
                revision_id TEXT NOT NULL,
                foto_id TEXT NOT NULL,
                destino TEXT NOT NULL,
                estado TEXT NOT NULL,
                error TEXT,
                fecha TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cache (
                clave TEXT PRIMARY KEY,
                foto_id TEXT NOT NULL REFERENCES foto(id) ON DELETE CASCADE,
                revision_id TEXT NOT NULL,
                escala TEXT NOT NULL,
                perfil TEXT NOT NULL,
                version_motor INTEGER NOT NULL,
                archivo_cache TEXT NOT NULL,
                tamano_bytes INTEGER NOT NULL DEFAULT 0,
                fecha TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_cache_foto ON cache(foto_id);

            CREATE TABLE IF NOT EXISTS lote_operacion (
                id TEXT PRIMARY KEY,
                grupos_json TEXT NOT NULL,
                estado_previo_json TEXT NOT NULL,
                revertida INTEGER NOT NULL DEFAULT 0,
                fecha TEXT NOT NULL
            );
            "#,
        )?;
        tx.pragma_update(None, "user_version", CATALOG_SCHEMA_VERSION)?;
        tx.commit()?;
        Ok(())
    }

    /// Executes a controlled migration step with automatic backup and rollback verification (RNF01 test hook).
    pub fn run_migration_with_backup<F>(&mut self, target_version: i32, step: F) -> EngineResult<PathBuf>
    where
        F: FnOnce(&rusqlite::Transaction<'_>) -> EngineResult<()>,
    {
        let current_ver: i32 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        let backup_path = self
            .db_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("backups")
            .join(format!(
                "pre_migration_v{}_to_v{}_{}.sqlite",
                current_ver,
                target_version,
                Uuid::new_v4().simple()
            ));
        self.create_consistent_backup(&backup_path)?;

        let tx = self.conn.transaction()?;
        match step(&tx) {
            Ok(()) => {
                tx.pragma_update(None, "user_version", target_version)?;
                tx.commit()?;
                Ok(backup_path)
            }
            Err(err) => {
                drop(tx); // automatic SQLite rollback
                Err(EngineError::MigrationFailed {
                    detail: format!(
                        "{}; respaldo consistente disponible en {}",
                        err,
                        display_path_string(&backup_path)
                    ),
                })
            }
        }
    }

    /// Restores catalog state from a previously created consistent backup (RNF01).
    pub fn restore_from_backup(backup_path: &Path, target_db_path: &Path, cache_dir: &Path) -> EngineResult<Self> {
        let src = Connection::open(backup_path)?;
        let mut dst = Connection::open(target_db_path)?;
        {
            let backup = Backup::new(&src, &mut dst)?;
            backup.run_to_completion(64, Duration::from_millis(5), None)?;
        }
        drop(src);
        drop(dst);
        Self::open(target_db_path, cache_dir)
    }

    /// Discovers candidate files from a list of files and/or folders (RF01).
    pub fn collect_import_paths(inputs: &[PathBuf], include_subfolders: bool) -> (Vec<PathBuf>, bool) {
        let mut files = Vec::new();
        let mut removable = false;

        for input in inputs {
            if is_removable_drive(input) {
                removable = true;
            }
            if input.is_file() {
                files.push(input.clone());
            } else if input.is_dir() {
                let walker = if include_subfolders {
                    WalkDir::new(input)
                } else {
                    WalkDir::new(input).max_depth(1)
                };
                for entry in walker.into_iter().flatten() {
                    if entry.file_type().is_file() {
                        files.push(entry.into_path());
                    }
                }
            }
        }
        (files, removable)
    }

    /// Imports files and folders validating magic bytes, deduplicating canonical paths,
    /// and distinguishing identical names in different folders (RF01, RF02, RF03).
    pub fn import_paths(
        &mut self,
        inputs: &[PathBuf],
        include_subfolders: bool,
    ) -> EngineResult<ImportReport> {
        let known_keys = self.all_original_path_keys()?;
        self.commit_import(ImportPlan::discover(inputs, include_subfolders, &known_keys).inspect())
    }

    /// Stores inspected photos in a single atomic transaction (eliminates per-file fsync stall!).
    pub fn commit_import(&mut self, import: InspectedImport) -> EngineResult<ImportReport> {
        let InspectedImport { plan, accepted } = import;
        let mut duplicate_count = plan.duplicate_count;
        let mut added_ids = Vec::new();
        let tx = self.conn.transaction()?;
        for (candidate, meta, fingerprint) in accepted {
            let ImportCandidate { path, file_name, path_key } = candidate;
            let canon_display =
                display_path_string(&std::fs::canonicalize(&path).unwrap_or(path.clone()));
            let folder_display = Path::new(&canon_display)
                .parent()
                .map(display_path_string)
                .unwrap_or_default();

            let photo_id = Uuid::new_v4().to_string();
            let rev_id = Uuid::new_v4().to_string();
            let now = Utc::now().to_rfc3339();
            let mut initial_recipe = Recipe::default();
            if !meta.is_raw {
                initial_recipe.white_balance.mode = crate::recipe::WhiteBalanceMode::Relative;
            }
            let recipe_json = serde_json::to_string(&initial_recipe).unwrap();

            let inserted = tx.execute(
                r#"
                INSERT INTO foto (
                    id, ruta, ruta_clave, carpeta, nombre_archivo, huella, formato, es_raw,
                    ancho, alto, orientacion, tiene_alfa, perfil_icc, aviso_srgb_asumido,
                    modelo_camara, fecha_captura, fecha_importacion, estrellas, favorita,
                    editada, revision_activa_id
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                    ?9, ?10, ?11, ?12, ?13, ?14,
                    ?15, ?16, ?17, 0, 0,
                    0, ?18
                )
                ON CONFLICT(ruta_clave) DO NOTHING
                "#,
                params![
                    photo_id,
                    canon_display,
                    path_key,
                    folder_display,
                    file_name,
                    fingerprint,
                    meta.format.label(),
                    if meta.is_raw { 1 } else { 0 },
                    meta.width,
                    meta.height,
                    meta.exif_orientation,
                    if meta.has_alpha { 1 } else { 0 },
                    meta.icc_profile_name,
                    if meta.assumed_srgb_warning { 1 } else { 0 },
                    meta.camera_model,
                    meta.captured_at,
                    now,
                    rev_id,
                ],
            )?;
            if inserted == 0 {
                // Another import cataloged the same file while this one was reading the disk.
                duplicate_count += 1;
                continue;
            }
            tx.execute(
                r#"
                INSERT INTO revision (id, foto_id, numero, etiqueta, receta_json, motor, fecha)
                VALUES (?1, ?2, 0, 'Original importado', ?3, ?4, ?5)
                "#,
                params![rev_id, photo_id, recipe_json, ENGINE_VERSION, now],
            )?;
            added_ids.push(photo_id);
        }
        tx.commit()?;

        let added_count = added_ids.len();
        Ok(ImportReport {
            added_ids,
            added_count,
            duplicate_count,
            skipped_count: plan.skipped_count,
            errors: plan.errors,
            removable_media_detected: plan.removable_media_detected,
        })
    }

    pub fn list_photos(&self, filter: &PhotoFilter) -> EngineResult<Vec<PhotoRecord>> {
        let mut stmt = self.conn.prepare(PHOTO_SELECT)?;
        let rows = stmt.query_map(params![CACHE_VERSION], |row| {
            map_photo_row(row, &self.cache_dir)
        })?;
        let search = filter
            .search_name
            .as_deref()
            .map(|q| q.trim().to_lowercase())
            .filter(|q| !q.is_empty());

        let mut list = Vec::new();
        for item in rows {
            let photo = item?;
            if let Some(ref f_dir) = filter.folder {
                if !f_dir.is_empty() && !photo.folder.eq_ignore_ascii_case(f_dir) {
                    continue;
                }
            }
            if filter.favorites_only && !photo.is_favorite {
                continue;
            }
            if filter.edited_only && !photo.is_edited {
                continue;
            }
            if photo.stars < filter.min_stars {
                continue;
            }
            if let Some(ref q) = search {
                if !photo.file_name.to_lowercase().contains(q) {
                    continue;
                }
            }
            if let Some(ref date_p) = filter.date_prefix {
                let dp = date_p.trim();
                if !dp.is_empty() {
                    let effective_date = photo
                        .captured_at
                        .as_deref()
                        .unwrap_or(&photo.imported_at);
                    if !effective_date.starts_with(dp) {
                        continue;
                    }
                }
            }
            list.push(photo);
        }

        // Touch the disk only for photos that passed the other filters, and in parallel: on network or
        // sleeping external drives each check can take tens of milliseconds.
        list.par_iter_mut()
            .for_each(|photo| photo.is_missing = !Path::new(&photo.path).exists());
        if filter.missing_only {
            list.retain(|photo| photo.is_missing);
        }

        match filter.sort_by.as_deref() {
            Some("name_asc") => list.sort_by_cached_key(|p| p.file_name.to_lowercase()),
            Some("stars_desc") => list.sort_by(|a, b| b.stars.cmp(&a.stars).then(a.file_name.cmp(&b.file_name))),
            Some("date_desc") => list.sort_by(|a, b| {
                let da = a.captured_at.as_deref().unwrap_or(&a.imported_at);
                let db = b.captured_at.as_deref().unwrap_or(&b.imported_at);
                db.cmp(da)
            }),
            _ => list.sort_by(|a, b| b.imported_at.cmp(&a.imported_at).then(a.file_name.cmp(&b.file_name))),
        }

        Ok(list)
    }

    pub fn total_photo_count(&self) -> EngineResult<usize> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM foto", [], |r| r.get(0))?;
        Ok(count as usize)
    }

    pub fn get_photo(&self, photo_id: &str) -> EngineResult<PhotoRecord> {
        let mut photo = self
            .conn
            .prepare_cached(&format!("{PHOTO_SELECT} WHERE f.id = ?2"))?
            .query_row(params![CACHE_VERSION, photo_id], |row| {
                map_photo_row(row, &self.cache_dir)
            })
            .optional()?
            .ok_or(EngineError::PhotoMissing)?;
        photo.is_missing = !Path::new(&photo.path).exists();
        Ok(photo)
    }

    pub fn list_folders(&self) -> EngineResult<Vec<FolderSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT carpeta, COUNT(*) FROM foto GROUP BY carpeta ORDER BY carpeta ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            let folder_path: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            let display_name = Path::new(&folder_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| folder_path.clone());
            Ok(FolderSummary {
                folder_path,
                display_name,
                count: count as usize,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn all_original_path_keys(&self) -> EngineResult<HashSet<String>> {
        let mut stmt = self.conn.prepare("SELECT ruta_clave FROM foto")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut set = HashSet::new();
        for r in rows {
            set.insert(r?);
        }
        Ok(set)
    }

    /// Sets 0..=5 stars (RF05).
    pub fn set_stars(&mut self, photo_id: &str, stars: u8) -> EngineResult<()> {
        let clamped = stars.min(5);
        self.conn.execute(
            "UPDATE foto SET estrellas = ?1 WHERE id = ?2",
            params![clamped, photo_id],
        )?;
        Ok(())
    }

    /// Toggles/sets favorite flag (RF05).
    pub fn set_favorite(&mut self, photo_id: &str, favorite: bool) -> EngineResult<()> {
        self.conn.execute(
            "UPDATE foto SET favorita = ?1 WHERE id = ?2",
            params![if favorite { 1 } else { 0 }, photo_id],
        )?;
        Ok(())
    }

    /// Removes photos from catalog ONLY; originals on disk remain byte-for-byte untouched (RF07, RF29).
    pub fn remove_photos(&mut self, photo_ids: &[String]) -> EngineResult<usize> {
        let tx = self.conn.transaction()?;
        let mut removed = 0usize;
        for id in photo_ids {
            discard_photo_cache(&tx, &self.cache_dir, id)?;
            removed += tx.execute("DELETE FROM foto WHERE id = ?1", params![id])?;
        }
        tx.commit()?;
        Ok(removed)
    }

    /// Relinks a moved original after verifying identity fingerprint (RF06).
    /// Returns `EngineError::RelinkMismatch` if `force_mismatch` is false and fingerprints differ,
    /// allowing the UI to warn the user BEFORE associating! Preserves all stars, favorites & recipes!
    pub fn relink_photo(
        &mut self,
        photo_id: &str,
        new_path: &Path,
        force_mismatch: bool,
    ) -> EngineResult<PhotoRecord> {
        let expected_fp: String = self
            .conn
            .query_row(
                "SELECT huella FROM foto WHERE id = ?1",
                params![photo_id],
                |r| r.get(0),
            )
            .map_err(|_| EngineError::PhotoMissing)?;

        let actual_fp = compute_file_fingerprint(new_path)?;
        if actual_fp != expected_fp && !force_mismatch {
            return Err(EngineError::RelinkMismatch {
                expected_fingerprint: expected_fp,
                actual_fingerprint: actual_fp,
            });
        }

        let new_key = canonical_path_key(new_path)?;
        let owner: Option<String> = self
            .conn
            .query_row(
                "SELECT nombre_archivo FROM foto WHERE ruta_clave = ?1 AND id <> ?2",
                params![new_key, photo_id],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(name) = owner {
            return Err(EngineError::InvalidFormat {
                detail: format!("'{}' ya está en el catálogo como otra fotografía", name),
            });
        }
        let (meta, actual_fp) = inspect_photo(new_path)?;
        let canon_display =
            display_path_string(&std::fs::canonicalize(new_path).unwrap_or_else(|_| new_path.to_path_buf()));
        let folder_display = Path::new(&canon_display)
            .parent()
            .map(display_path_string)
            .unwrap_or_default();
        let file_name = new_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        let tx = self.conn.transaction()?;
        tx.execute(
            r#"
            UPDATE foto SET
                ruta = ?1, ruta_clave = ?2, carpeta = ?3, nombre_archivo = ?4, huella = ?5,
                formato = ?6, es_raw = ?7, ancho = ?8, alto = ?9, orientacion = ?10,
                tiene_alfa = ?11, perfil_icc = ?12, aviso_srgb_asumido = ?13,
                modelo_camara = ?14, fecha_captura = ?15
            WHERE id = ?16
            "#,
            params![
                canon_display,
                new_key,
                folder_display,
                file_name,
                actual_fp,
                meta.format.label(),
                meta.is_raw,
                meta.width,
                meta.height,
                meta.exif_orientation,
                meta.has_alpha,
                meta.icc_profile_name,
                meta.assumed_srgb_warning,
                meta.camera_model,
                meta.captured_at,
                photo_id
            ],
        )?;
        // The previous thumbnail may belong to a different picture (forced relink).
        discard_photo_cache(&tx, &self.cache_dir, photo_id)?;
        tx.commit()?;

        self.get_photo(photo_id)
    }

    /// Returns the active recipe for a photo.
    pub fn get_active_recipe(&self, photo_id: &str) -> EngineResult<(String, i64, Recipe)> {
        let (rev_id, num, json): (String, i64, String) = self.conn.query_row(
            r#"
            SELECT r.id, r.numero, r.receta_json
            FROM foto f
            JOIN revision r ON r.id = f.revision_activa_id
            WHERE f.id = ?1
            "#,
            params![photo_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        let recipe = Recipe::from_json_strict(&json)?;
        Ok((rev_id, num, recipe))
    }

    /// Lists ordered revision history for a photo (RF30).
    pub fn get_history(&self, photo_id: &str) -> EngineResult<Vec<RevisionRecord>> {
        let active_id: String = self.conn.query_row(
            "SELECT revision_activa_id FROM foto WHERE id = ?1",
            params![photo_id],
            |r| r.get(0),
        )?;
        let mut stmt = self.conn.prepare(
            "SELECT id, foto_id, numero, etiqueta, receta_json, motor, fecha FROM revision WHERE foto_id = ?1 ORDER BY numero ASC",
        )?;
        let rows = stmt.query_map(params![photo_id], |row| {
            let id: String = row.get(0)?;
            let json: String = row.get(4)?;
            let recipe = Recipe::from_json_strict(&json).unwrap_or_default();
            Ok(RevisionRecord {
                is_active: id == active_id,
                id,
                photo_id: row.get(1)?,
                number: row.get(2)?,
                label: row.get(3)?,
                recipe,
                engine_version: row.get(5)?,
                created_at: row.get(6)?,
            })
        })?;
        let mut history = Vec::new();
        for r in rows {
            history.push(r?);
        }
        Ok(history)
    }

    /// Lists ordered revision history without loading the recipes (RF30).
    pub fn list_history(&self, photo_id: &str) -> EngineResult<Vec<RevisionSummary>> {
        let mut stmt = self.conn.prepare_cached(
            r#"
            SELECT r.id, r.foto_id, r.numero, r.etiqueta, r.motor, r.fecha,
                   r.id = f.revision_activa_id
            FROM revision r JOIN foto f ON f.id = r.foto_id
            WHERE r.foto_id = ?1 ORDER BY r.numero ASC
            "#,
        )?;
        let rows = stmt.query_map(params![photo_id], |row| {
            Ok(RevisionSummary {
                id: row.get(0)?,
                photo_id: row.get(1)?,
                number: row.get(2)?,
                label: row.get(3)?,
                engine_version: row.get(4)?,
                created_at: row.get(5)?,
                is_active: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Atomically commits a new confirmed revision for a photo, truncating any redo branch (RF30, RF31).
    pub fn commit_recipe(
        &mut self,
        photo_id: &str,
        recipe: &Recipe,
        label: &str,
    ) -> EngineResult<RevisionRecord> {
        recipe.validate()?;
        let recipe_json = serde_json::to_string(recipe).unwrap();
        let now = Utc::now().to_rfc3339();
        let new_rev_id = Uuid::new_v4().to_string();

        let tx = self.conn.transaction()?;
        let (active_id, active_num, active_label, active_json, active_engine, active_date): (
            String,
            i64,
            String,
            String,
            u32,
            String,
        ) = tx.query_row(
            r#"
            SELECT r.id, r.numero, r.etiqueta, r.receta_json, r.motor, r.fecha FROM foto f
            JOIN revision r ON r.id = f.revision_activa_id
            WHERE f.id = ?1
            "#,
            params![photo_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )?;

        // Confirming a control without changing anything must not add a step nor discard the redo branch.
        if active_json == recipe_json {
            return Ok(RevisionRecord {
                id: active_id,
                photo_id: photo_id.to_string(),
                number: active_num,
                label: active_label,
                recipe: recipe.clone(),
                engine_version: active_engine,
                created_at: active_date,
                is_active: true,
            });
        }

        // Truncate redo branch strictly for this photo (RF30: other photos stay untouched!)
        tx.execute(
            "DELETE FROM revision WHERE foto_id = ?1 AND numero > ?2",
            params![photo_id, active_num],
        )?;

        let next_num = active_num + 1;
        tx.execute(
            r#"
            INSERT INTO revision (id, foto_id, numero, etiqueta, receta_json, motor, fecha)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            "#,
            params![
                new_rev_id,
                photo_id,
                next_num,
                label,
                recipe_json,
                ENGINE_VERSION,
                now
            ],
        )?;

        let edited = if recipe.is_edited() { 1 } else { 0 };
        tx.execute(
            "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
            params![new_rev_id, edited, photo_id],
        )?;
        tx.commit()?;

        Ok(RevisionRecord {
            id: new_rev_id,
            photo_id: photo_id.to_string(),
            number: next_num,
            label: label.to_string(),
            recipe: recipe.clone(),
            engine_version: ENGINE_VERSION,
            created_at: now,
            is_active: true,
        })
    }

    /// Undo one revision step for a photo (Ctrl+Z, RF30).
    pub fn undo(&mut self, photo_id: &str) -> EngineResult<Option<RevisionRecord>> {
        let tx = self.conn.transaction()?;
        let active_num: i64 = tx.query_row(
            "SELECT r.numero FROM foto f JOIN revision r ON r.id = f.revision_activa_id WHERE f.id = ?1",
            params![photo_id],
            |r| r.get(0),
        )?;
        let prev: Option<(String, i64, String, String, u32, String)> = tx
            .query_row(
                "SELECT id, numero, etiqueta, receta_json, motor, fecha FROM revision WHERE foto_id = ?1 AND numero < ?2 ORDER BY numero DESC LIMIT 1",
                params![photo_id, active_num],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .optional()?;

        let Some((id, number, label, json, motor, fecha)) = prev else {
            return Ok(None);
        };
        let recipe = Recipe::from_json_strict(&json)?;
        let edited = if recipe.is_edited() { 1 } else { 0 };
        tx.execute(
            "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
            params![id, edited, photo_id],
        )?;
        tx.commit()?;

        Ok(Some(RevisionRecord {
            id,
            photo_id: photo_id.to_string(),
            number,
            label,
            recipe,
            engine_version: motor,
            created_at: fecha,
            is_active: true,
        }))
    }

    /// Redo one revision step for a photo (Ctrl+Y, RF30).
    pub fn redo(&mut self, photo_id: &str) -> EngineResult<Option<RevisionRecord>> {
        let tx = self.conn.transaction()?;
        let active_num: i64 = tx.query_row(
            "SELECT r.numero FROM foto f JOIN revision r ON r.id = f.revision_activa_id WHERE f.id = ?1",
            params![photo_id],
            |r| r.get(0),
        )?;
        let next: Option<(String, i64, String, String, u32, String)> = tx
            .query_row(
                "SELECT id, numero, etiqueta, receta_json, motor, fecha FROM revision WHERE foto_id = ?1 AND numero > ?2 ORDER BY numero ASC LIMIT 1",
                params![photo_id, active_num],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .optional()?;

        let Some((id, number, label, json, motor, fecha)) = next else {
            return Ok(None);
        };
        let recipe = Recipe::from_json_strict(&json)?;
        let edited = if recipe.is_edited() { 1 } else { 0 };
        tx.execute(
            "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
            params![id, edited, photo_id],
        )?;
        tx.commit()?;

        Ok(Some(RevisionRecord {
            id,
            photo_id: photo_id.to_string(),
            number,
            label,
            recipe,
            engine_version: motor,
            created_at: fecha,
            is_active: true,
        }))
    }

    /// Jumps active revision to any history entry for a photo (RF30).
    pub fn select_revision(&mut self, photo_id: &str, revision_id: &str) -> EngineResult<RevisionRecord> {
        let tx = self.conn.transaction()?;
        let row: (String, i64, String, String, u32, String) = tx.query_row(
            "SELECT id, numero, etiqueta, receta_json, motor, fecha FROM revision WHERE id = ?1 AND foto_id = ?2",
            params![revision_id, photo_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )?;
        let recipe = Recipe::from_json_strict(&row.3)?;
        let edited = if recipe.is_edited() { 1 } else { 0 };
        tx.execute(
            "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
            params![row.0, edited, photo_id],
        )?;
        tx.commit()?;
        Ok(RevisionRecord {
            id: row.0,
            photo_id: photo_id.to_string(),
            number: row.1,
            label: row.2,
            recipe,
            engine_version: row.4,
            created_at: row.5,
            is_active: true,
        })
    }

    /// Atomically applies selected adjustment groups to multiple target photos (RF33, RF34).
    /// Wrapped in a single SQLite transaction: if ANY target fails, NONE of the photos are modified!
    pub fn apply_groups_batch(
        &mut self,
        source_recipe: &Recipe,
        groups: &[AdjustmentGroup],
        target_photo_ids: &[String],
        label: &str,
    ) -> EngineResult<BatchApplyResult> {
        source_recipe.validate()?;
        if groups.is_empty() || target_photo_ids.is_empty() {
            return Err(EngineError::InvalidRecipe {
                detail: "Debes seleccionar al menos un grupo y una fotografía".into(),
            });
        }

        let batch_op_id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let tx = self.conn.transaction()?;

        // Store previous active revision IDs so entire batch can be reverted atomically (RF34)
        let mut prev_states: Vec<BatchPreviousState> = Vec::with_capacity(target_photo_ids.len());
        let mut seen = HashSet::new();

        for photo_id in target_photo_ids.iter().filter(|id| seen.insert(id.as_str())) {
            let (prev_rev_id, prev_num, prev_json): (String, i64, String) = tx
                .query_row(
                    "SELECT r.id, r.numero, r.receta_json FROM foto f JOIN revision r ON r.id = f.revision_activa_id WHERE f.id = ?1",
                    params![photo_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .map_err(|_| EngineError::PhotoMissing)?;

            let mut updated = Recipe::from_json_strict(&prev_json)?;
            updated.apply_groups_from(source_recipe, groups);
            updated.validate()?;

            tx.execute(
                "DELETE FROM revision WHERE foto_id = ?1 AND numero > ?2",
                params![photo_id, prev_num],
            )?;

            let new_rev_id = Uuid::new_v4().to_string();
            let next_num = prev_num + 1;
            let new_json = serde_json::to_string(&updated).unwrap();
            tx.execute(
                "INSERT INTO revision (id, foto_id, numero, etiqueta, receta_json, motor, fecha) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![new_rev_id, photo_id, next_num, label, new_json, ENGINE_VERSION, now],
            )?;

            let edited = if updated.is_edited() { 1 } else { 0 };
            tx.execute(
                "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
                params![new_rev_id, edited, photo_id],
            )?;
            prev_states.push((photo_id.clone(), prev_rev_id, next_num, new_rev_id));
        }
        let affected_photo_ids = prev_states.iter().map(|s| s.0.clone()).collect();

        let groups_json = serde_json::to_string(groups).unwrap();
        let prev_json = serde_json::to_string(&prev_states).unwrap();
        tx.execute(
            "INSERT INTO lote_operacion (id, grupos_json, estado_previo_json, revertida, fecha) VALUES (?1, ?2, ?3, 0, ?4)",
            params![batch_op_id, groups_json, prev_json, now],
        )?;
        tx.commit()?;

        Ok(BatchApplyResult {
            batch_op_id,
            affected_photo_ids,
            groups: groups.to_vec(),
        })
    }

    /// Atomically reverts a collective batch operation as one single operation (RF34).
    /// Photos edited again after the batch are left untouched so no later work is ever destroyed.
    pub fn revert_batch_operation(&mut self, batch_op_id: &str) -> EngineResult<BatchRevertResult> {
        let tx = self.conn.transaction()?;
        let prev_json: String = tx
            .query_row(
                "SELECT estado_previo_json FROM lote_operacion WHERE id = ?1 AND revertida = 0",
                params![batch_op_id],
                |r| r.get(0),
            )
            .map_err(|_| EngineError::InvalidRecipe {
                detail: "Operación en lote no encontrada o ya revertida".into(),
            })?;

        let prev_states = parse_batch_states(&prev_json)?;

        let mut result = BatchRevertResult::default();
        for (photo_id, prev_rev_id, added_num, batch_rev_id) in prev_states {
            let active: Option<(String, i64)> = tx
                .query_row(
                    "SELECT r.id, r.numero FROM foto f JOIN revision r ON r.id = f.revision_activa_id WHERE f.id = ?1",
                    params![photo_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let Some((active_id, active_num)) = active else {
                continue; // Removed from the catalog since then.
            };
            if active_num < added_num {
                continue; // The user already undid the batch on this photo.
            }
            let batch_is_active =
                active_num == added_num && (batch_rev_id.is_empty() || active_id == batch_rev_id);
            let previous: Option<String> = tx
                .query_row(
                    "SELECT receta_json FROM revision WHERE id = ?1 AND foto_id = ?2",
                    params![prev_rev_id, photo_id],
                    |r| r.get(0),
                )
                .optional()?;
            let (true, Some(json)) = (batch_is_active, previous) else {
                result.skipped_photo_ids.push(photo_id);
                continue;
            };
            let edited = Recipe::from_json_strict(&json)?.is_edited();
            tx.execute(
                "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
                params![prev_rev_id, edited, photo_id],
            )?;
            tx.execute(
                "DELETE FROM revision WHERE foto_id = ?1 AND numero >= ?2",
                params![photo_id, added_num],
            )?;
            result.reverted_photo_ids.push(photo_id);
        }

        tx.execute(
            "UPDATE lote_operacion SET revertida = 1 WHERE id = ?1",
            params![batch_op_id],
        )?;
        tx.commit()?;
        Ok(result)
    }

    // ---- Presets (Ajuste, Table 13, RF32) ----

    pub fn save_preset(&mut self, doc: &PresetDocument) -> EngineResult<PresetRecord> {
        doc.validate()?;
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let groups_json = serde_json::to_string(&doc.groups).unwrap();
        self.conn.execute(
            "INSERT INTO ajuste (id, nombre, version, motor, grupos_json, fecha) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![id, doc.name.trim(), doc.schema_version, doc.engine_version, groups_json, now],
        )?;
        Ok(PresetRecord {
            id,
            name: doc.name.trim().to_string(),
            schema_version: doc.schema_version,
            engine_version: doc.engine_version,
            groups: doc.groups.clone(),
            created_at: now,
        })
    }

    pub fn list_presets(&self) -> EngineResult<Vec<PresetRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, nombre, version, motor, grupos_json, fecha FROM ajuste ORDER BY nombre ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            let json: String = r.get(4)?;
            let groups: PartialRecipeGroups = serde_json::from_str(&json).unwrap_or_default();
            Ok(PresetRecord {
                id: r.get(0)?,
                name: r.get(1)?,
                schema_version: r.get(2)?,
                engine_version: r.get(3)?,
                groups,
                created_at: r.get(5)?,
            })
        })?;
        let mut list = Vec::new();
        for r in rows {
            list.push(r?);
        }
        Ok(list)
    }

    /// Deleting a preset NEVER removes values already applied to photos (Table 13).
    pub fn delete_preset(&mut self, preset_id: &str) -> EngineResult<()> {
        self.conn
            .execute("DELETE FROM ajuste WHERE id = ?1", params![preset_id])?;
        Ok(())
    }

    pub fn export_preset_json(&self, preset_id: &str) -> EngineResult<String> {
        let (name, version, motor, groups_json): (String, u32, u32, String) = self.conn.query_row(
            "SELECT nombre, version, motor, grupos_json FROM ajuste WHERE id = ?1",
            params![preset_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )?;
        let groups: PartialRecipeGroups =
            serde_json::from_str(&groups_json).map_err(|e| EngineError::InvalidRecipe {
                detail: e.to_string(),
            })?;
        let doc = PresetDocument {
            schema_version: version,
            engine_version: motor,
            name,
            groups,
        };
        serde_json::to_string_pretty(&doc).map_err(|e| EngineError::InvalidRecipe {
            detail: e.to_string(),
        })
    }

    pub fn import_preset_json(&mut self, json: &str) -> EngineResult<PresetRecord> {
        let doc = PresetDocument::from_json_strict(json)?;
        self.save_preset(&doc)
    }

    // ---- Export Jobs (Trabajo, Table 13) ----

    pub fn record_export_job(
        &mut self,
        revision_id: &str,
        photo_id: &str,
        destination: &str,
        status: &str,
        error: Option<&str>,
    ) -> EngineResult<String> {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO trabajo (id, revision_id, foto_id, destino, estado, error, fecha) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![id, revision_id, photo_id, destination, status, error, now],
        )?;
        Ok(id)
    }

    // ---- External Disposable Cache (Caché, Table 13, RNF02) ----

    /// Registers a cache file keyed by (photo_id, revision_id, scale, profile, cache version).
    /// Changing any of these fields invalidates the previous cache entry!
    pub fn put_cache_entry(
        &mut self,
        photo_id: &str,
        revision_id: &str,
        scale: &str,
        profile: &str,
        rel_filename: &str,
        bytes_len: u64,
    ) -> EngineResult<()> {
        let key = format!(
            "{}|{}|{}|{}|{}",
            photo_id, revision_id, scale, profile, CACHE_VERSION
        );
        let now = Utc::now().to_rfc3339();

        // Only the latest revision is worth keeping per scale: drop the files it supersedes.
        let superseded: Vec<(String, String)> = self
            .conn
            .prepare_cached(
                "SELECT clave, archivo_cache FROM cache WHERE foto_id = ?1 AND escala = ?2 AND perfil = ?3 AND clave <> ?4",
            )?
            .query_map(params![photo_id, scale, profile, key], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (old_key, old_file) in superseded {
            if old_file != rel_filename {
                let _ = std::fs::remove_file(self.cache_dir.join(old_file));
            }
            self.conn
                .execute("DELETE FROM cache WHERE clave = ?1", params![old_key])?;
        }

        self.conn.execute(
            r#"
            INSERT OR REPLACE INTO cache
                (clave, foto_id, revision_id, escala, perfil, version_motor, archivo_cache, tamano_bytes, fecha)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            "#,
            params![
                key,
                photo_id,
                revision_id,
                scale,
                profile,
                CACHE_VERSION,
                rel_filename,
                bytes_len as i64,
                now
            ],
        )?;
        Ok(())
    }

    pub fn get_cache_file(
        &self,
        photo_id: &str,
        revision_id: &str,
        scale: &str,
        profile: &str,
    ) -> EngineResult<Option<PathBuf>> {
        let key = format!(
            "{}|{}|{}|{}|{}",
            photo_id, revision_id, scale, profile, CACHE_VERSION
        );
        let rel: Option<String> = self
            .conn
            .query_row(
                "SELECT archivo_cache FROM cache WHERE clave = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(filename) = rel {
            let full = self.cache_dir.join(filename);
            if full.exists() {
                return Ok(Some(full));
            }
        }
        Ok(None)
    }

    /// Deletes the oldest cache files of one kind until they take at most `max_bytes`.
    pub fn prune_cache(&mut self, scale: &str, max_bytes: u64) -> EngineResult<()> {
        let entries: Vec<(String, String, i64)> = self
            .conn
            .prepare_cached(
                "SELECT clave, archivo_cache, tamano_bytes FROM cache WHERE escala = ?1 ORDER BY fecha DESC",
            )?
            .query_map(params![scale], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let mut kept = 0u64;
        for (key, file, bytes) in entries {
            kept += bytes.max(0) as u64;
            if kept > max_bytes {
                let _ = std::fs::remove_file(self.cache_dir.join(file));
                self.conn.execute("DELETE FROM cache WHERE clave = ?1", params![key])?;
            }
        }
        Ok(())
    }

    pub fn cache_stats(&self) -> EngineResult<CacheStats> {
        let mut file_count = 0usize;
        let mut total_bytes = 0u64;
        if self.cache_dir.exists() {
            for entry in WalkDir::new(&self.cache_dir).into_iter().flatten() {
                if entry.file_type().is_file() {
                    file_count += 1;
                    total_bytes += entry.metadata().map(|m| m.len()).unwrap_or(0);
                }
            }
        }
        let indexed_entries: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM cache", [], |r| r.get(0))?;
        Ok(CacheStats {
            cache_dir: display_path_string(&self.cache_dir),
            file_count,
            total_bytes,
            indexed_entries: indexed_entries as usize,
        })
    }

    /// Safely purges all temporary thumbnails and rendered cache files outside SQLite (RNF02).
    /// Preserves all catalog photos, favorites, stars, edit revisions, presets, and original files!
    pub fn purge_cache(&mut self) -> EngineResult<CacheStats> {
        if self.cache_dir.exists() {
            for entry in WalkDir::new(&self.cache_dir).min_depth(1).into_iter().flatten() {
                if entry.file_type().is_file() {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        self.conn.execute("DELETE FROM cache", [])?;
        self.cache_stats()
    }
}
