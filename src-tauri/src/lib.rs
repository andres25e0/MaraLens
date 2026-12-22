mod cache;
mod commands;
mod monitor;
mod removals;

use std::path::PathBuf;
use tauri::Manager;

use crate::commands::AppState;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            // Store SQLite catalog & disposable cache in LocalAppData so uninstalling
            // never destroys the user's catalog or originals without permission (RNF15).
            // MARALENS_DATA_DIR selects another folder, to test without touching the real catalog.
            let data_dir = std::env::var_os("MARALENS_DATA_DIR")
                .map(PathBuf::from)
                .or_else(|| app.path().app_local_data_dir().ok())
                .unwrap_or_else(|| PathBuf::from(".maralens_data"));
            std::fs::create_dir_all(&data_dir)?;

            // Install a sanitized panic hook to aid local troubleshooting if anything unexpected ever happens
            let panic_log_path = data_dir.join("last_panic.log");
            std::panic::set_hook(Box::new(move |info| {
                let loc = info
                    .location()
                    .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
                    .unwrap_or_else(|| "unknown".into());
                let msg = format!("MaraLens panic at {}: {}", loc, info);
                let _ = std::fs::write(&panic_log_path, msg);
            }));

            // Resolve bundled local ONNX models directory (works in both NSIS install and portable dev!)
            let models_dir = app
                .path()
                .resource_dir()
                .ok()
                .map(|r| r.join("resources").join("models"))
                .filter(|p| p.join("detr_panoptic.onnx").is_file() || p.join("mobilesam_encoder.onnx").is_file())
                .or_else(|| {
                    app.path()
                        .resource_dir()
                        .ok()
                        .map(|r| r.join("models"))
                        .filter(|p| p.join("detr_panoptic.onnx").is_file() || p.join("mobilesam_encoder.onnx").is_file())
                });

            let state = AppState::initialize(data_dir, models_dir)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            app.manage(state);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::check_removable_paths,
            commands::import_paths,
            commands::get_thumbnail_queue_status,
            commands::cancel_thumbnail_queue,
            commands::resume_thumbnail_queue,
            commands::list_photos,
            commands::get_photo,
            commands::get_total_photo_count,
            commands::list_folders,
            commands::set_photo_stars,
            commands::set_photo_favorite,
            commands::remove_photos,
            commands::relink_photo,
            commands::get_photo_recipe,
            commands::get_photo_history,
            commands::commit_recipe,
            commands::undo_photo,
            commands::redo_photo,
            commands::select_revision,
            commands::preload_photo_previews,
            commands::render_photo_binary,
            commands::get_thumbnail_binary,
            commands::sample_wb_eyedropper,
            commands::get_ai_engine_status,
            commands::detect_all_ai_layers,
            commands::detect_mask_person,
            commands::detect_mask_subject,
            commands::detect_mask_sky,
            commands::detect_mask_object,
            commands::detect_removable_objects,
            commands::select_object_to_remove,
            commands::prepare_removals,
            commands::warm_up_removal,
            commands::compute_auto_tone,
            commands::list_presets,
            commands::save_preset,
            commands::delete_preset,
            commands::export_preset_json,
            commands::import_preset_json,
            commands::read_preset_file_and_import,
            commands::write_preset_to_file,
            commands::apply_groups_batch,
            commands::revert_batch_operation,
            commands::preview_export,
            commands::start_export,
            commands::cancel_export,
            commands::get_cache_stats,
            commands::purge_cache,
            commands::get_engine_status,
            commands::set_gpu_enabled,
            commands::refresh_monitor_profile,
            commands::get_sanitized_diagnostics,
            commands::export_diagnostics_file,
        ])
        .run(tauri::generate_context!())
        .expect("Error al iniciar MaraLens");
}
