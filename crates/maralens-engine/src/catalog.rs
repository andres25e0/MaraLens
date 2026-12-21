use std::collections::{HashMap, HashSet};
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
use crate::decode::{compute_file_fingerprint, inspect_photo, SUPPORTED_IMPORT_EXTENSIONS};
use crate::error::{EngineError, EngineResult};
use crate::recipe::{AdjustmentGroup, PartialRecipeGroups, PresetDocument, Recipe, ENGINE_VERSION};
use crate::security::{canonical_path_key, display_path_string, is_removable_drive};

pub const CATALOG_SCHEMA_VERSION: i32 = 1;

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
        let (candidate_files, removable) = Self::collect_import_paths(inputs, include_subfolders);
        // Filter extensions and check duplicates against existing catalog first
        let mut duplicate_count = 0usize;
        let mut skipped_count = 0usize;
        let mut errors = Vec::new();
        let mut to_inspect: Vec<(PathBuf, String, String)> = Vec::new();
        let mut seen_keys = std::collections::HashSet::new();

        for path in candidate_files {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();

            if !SUPPORTED_IMPORT_EXTENSIONS.contains(&ext.as_str()) {
                skipped_count += 1;
                continue;
            }

            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "desconocido".into());

            let path_key = match canonical_path_key(&path) {
                Ok(k) => k,
                Err(err) => {
                    errors.push(ImportFailureItem {
                        file_name,
                        path: display_path_string(&path),
                        code: err.code().to_string(),
                        reason: err.to_string(),
                        suggested_action: "Verificar permisos de lectura o elegir otra ubicación"
                            .into(),
                    });
                    continue;
                }
            };

            if !seen_keys.insert(path_key.clone()) {
                duplicate_count += 1;
                continue;
            }

            // RF03: detect already cataloged normalized path
            let exists: Option<String> = self
                .conn
                .query_row(
                    "SELECT id FROM foto WHERE ruta_clave = ?1",
                    params![path_key],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_some() {
                duplicate_count += 1;
                continue;
            }

            to_inspect.push((path, file_name, path_key));
        }

        // Parallel header validation + fingerprinting across CPU cores (massive speedup for folders!)
        let inspected: Vec<(
            PathBuf,
            String,
            String,
            EngineResult<(crate::decode::DecodedMetadata, String)>,
        )> = to_inspect
            .into_par_iter()
            .map(|(path, file_name, path_key)| {
                let res = inspect_photo(&path);
                (path, file_name, path_key, res)
            })
            .collect();

        // Single atomic SQLite transaction for all valid imported photos (eliminates per-file fsync stall!)
        let mut added_ids = Vec::new();
        let tx = self.conn.transaction()?;
        for (path, file_name, path_key, res) in inspected {
            let (meta, fingerprint) = match res {
                Ok(v) => v,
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
                    errors.push(ImportFailureItem {
                        file_name,
                        path: display_path_string(&path),
                        code: err.code().to_string(),
                        reason: err.to_string(),
                        suggested_action: action.into(),
                    });
                    continue;
                }
            };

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

            tx.execute(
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
            skipped_count,
            errors,
            removable_media_detected: removable,
        })
    }

    pub fn list_photos(&self, filter: &PhotoFilter) -> EngineResult<Vec<PhotoRecord>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT f.id, f.ruta, f.carpeta, f.nombre_archivo, f.huella, f.formato, f.es_raw,
                   f.ancho, f.alto, f.orientacion, f.tiene_alfa, f.perfil_icc,
                   f.aviso_srgb_asumido, f.modelo_camara, f.fecha_captura, f.fecha_importacion,
                   f.estrellas, f.favorita, f.editada, f.revision_activa_id,
                   COALESCE(r.numero, 0)
            FROM foto f
            LEFT JOIN revision r ON r.id = f.revision_activa_id
            "#,
        )?;

        let thumb_map = self.load_thumbnail_map()?;
        let rows = stmt.query_map([], |row| {
            let path: String = row.get(1)?;
            let id: String = row.get(0)?;
            let is_raw = row.get::<_, i64>(6)? != 0;
            let icc_profile_name: Option<String> = row.get(11)?;
            let camera_model: Option<String> = row.get(13)?;
            let camera_archetype = CameraMakeArchetype::detect(None, camera_model.as_deref());
            let detected_color_space =
                classify_icc_description(icc_profile_name.as_deref(), is_raw);
            let recommended_profile = camera_archetype.recommended_profile(detected_color_space);
            let is_missing = !Path::new(&path).exists();
            Ok(PhotoRecord {
                id: id.clone(),
                path,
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
                is_missing,
                active_revision_id: row.get(19)?,
                active_revision_number: row.get(20)?,
                thumbnail_path: thumb_map.get(&id).cloned(),
                camera_archetype,
                detected_color_space,
                recommended_profile,
            })
        })?;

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
            if filter.missing_only && !photo.is_missing {
                continue;
            }
            if photo.stars < filter.min_stars {
                continue;
            }
            if let Some(ref q) = filter.search_name {
                let ql = q.trim().to_lowercase();
                if !ql.is_empty() && !photo.file_name.to_lowercase().contains(&ql) {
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

        match filter.sort_by.as_deref() {
            Some("name_asc") => list.sort_by(|a, b| a.file_name.to_lowercase().cmp(&b.file_name.to_lowercase())),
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
        let all = self.list_photos(&PhotoFilter::default())?;
        all.into_iter()
            .find(|p| p.id == photo_id)
            .ok_or(EngineError::PhotoMissing)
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
            // Also delete associated cache files safely
            let mut stmt = tx.prepare("SELECT archivo_cache FROM cache WHERE foto_id = ?1")?;
            let files: Vec<String> = stmt
                .query_map(params![id], |r| r.get(0))?
                .filter_map(|r| r.ok())
                .collect();
            drop(stmt);
            for rel in files {
                let _ = std::fs::remove_file(self.cache_dir.join(rel));
            }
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

        self.conn.execute(
            "UPDATE foto SET ruta = ?1, ruta_clave = ?2, carpeta = ?3, nombre_archivo = ?4, huella = ?5 WHERE id = ?6",
            params![canon_display, new_key, folder_display, file_name, actual_fp, photo_id],
        )?;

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
        let active_num: i64 = tx.query_row(
            r#"
            SELECT r.numero FROM foto f
            JOIN revision r ON r.id = f.revision_activa_id
            WHERE f.id = ?1
            "#,
            params![photo_id],
            |r| r.get(0),
        )?;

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
        let mut prev_states: Vec<(String, String, i64)> = Vec::with_capacity(target_photo_ids.len());

        for photo_id in target_photo_ids {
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
            prev_states.push((photo_id.clone(), prev_rev_id, next_num));
        }

        let groups_json = serde_json::to_string(groups).unwrap();
        let prev_json = serde_json::to_string(&prev_states).unwrap();
        tx.execute(
            "INSERT INTO lote_operacion (id, grupos_json, estado_previo_json, revertida, fecha) VALUES (?1, ?2, ?3, 0, ?4)",
            params![batch_op_id, groups_json, prev_json, now],
        )?;
        tx.commit()?;

        Ok(BatchApplyResult {
            batch_op_id,
            affected_photo_ids: target_photo_ids.to_vec(),
            groups: groups.to_vec(),
        })
    }

    /// Atomically reverts a collective batch operation as one single operation (RF34).
    pub fn revert_batch_operation(&mut self, batch_op_id: &str) -> EngineResult<Vec<String>> {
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

        let prev_states: Vec<(String, String, i64)> = serde_json::from_str(&prev_json)
            .map_err(|e| EngineError::Database(e.to_string()))?;

        let mut reverted_ids = Vec::with_capacity(prev_states.len());
        for (photo_id, prev_rev_id, added_num) in prev_states {
            let exists: Option<String> = tx
                .query_row(
                    "SELECT receta_json FROM revision WHERE id = ?1 AND foto_id = ?2",
                    params![prev_rev_id, photo_id],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(json) = exists {
                let recipe = Recipe::from_json_strict(&json).unwrap_or_default();
                let edited = if recipe.is_edited() { 1 } else { 0 };
                tx.execute(
                    "UPDATE foto SET revision_activa_id = ?1, editada = ?2 WHERE id = ?3",
                    params![prev_rev_id, edited, photo_id],
                )?;
                tx.execute(
                    "DELETE FROM revision WHERE foto_id = ?1 AND numero >= ?2",
                    params![photo_id, added_num],
                )?;
                reverted_ids.push(photo_id);
            }
        }

        tx.execute(
            "UPDATE lote_operacion SET revertida = 1 WHERE id = ?1",
            params![batch_op_id],
        )?;
        tx.commit()?;
        Ok(reverted_ids)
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

    /// Registers a cache file keyed by (photo_id, revision_id, scale, profile, engine_version).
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
            photo_id, revision_id, scale, profile, ENGINE_VERSION
        );
        let now = Utc::now().to_rfc3339();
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
                ENGINE_VERSION,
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
            photo_id, revision_id, scale, profile, ENGINE_VERSION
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

    fn load_thumbnail_map(&self) -> EngineResult<HashMap<String, String>> {
        let mut stmt = self.conn.prepare(
            "SELECT foto_id, archivo_cache FROM cache WHERE escala = 'thumb' AND version_motor = ?1",
        )?;
        let rows = stmt.query_map(params![ENGINE_VERSION], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (photo_id, rel) = row?;
            let full = self.cache_dir.join(&rel);
            if full.exists() {
                map.insert(photo_id, display_path_string(&full));
            }
        }
        Ok(map)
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
