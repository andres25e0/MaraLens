# Mapa de Navegación del Proyecto — MaraLens

Guía arquitectónica y mapa completo de archivos para navegar, mantener y extender **MaraLens** (editor fotográfico no destructivo de escritorio 100 % local para Windows 11 x64, licenciado bajo `GPL-3.0-only`).

---

## 1. Arquitectura General del Sistema

```mermaid
flowchart TD
    subgraph UI["Frontend — React 18 + TypeScript + Vite (src/)"]
        APP["App.tsx (Estado global, atajos, orquestación)"]
        VP["ViewportCanvas.tsx (Canvas Zero-Copy, Zoom 100%, Recorte, Handles Máscaras)"]
        RP["RightPanel.tsx (Histograma, Perfil Cámara, Luz, WB, Color, HSL, Calibración, Curvas)"]
        MP["MasksPanel.tsx (Estudio de Capas IA + Máscaras Paramétricas)"]
        LP["LeftPanel.tsx (Navegador, Carpetas, Filtros, Ajustes, Historial)"]
        LIB["LibraryGrid.tsx & Filmstrip.tsx (Cola de miniaturas throttled)"]
        API["src/api/backend.ts (Cliente IPC binario + invoke Tauri)"]
    end

    subgraph TAURI["Shell de Escritorio — Tauri 2 (src-tauri/src/)"]
        TLIB["lib.rs (Arranque, panic hook, registro de 49 comandos IPC)"]
        CMD["commands.rs (AppState y comandos async off-UI-thread)"]
        CACHE["cache.rs (Caché 2 niveles: 24 previews 1600px + 1 full-res, worker miniaturas)"]
        MON["monitor.rs (Perfil ICC del monitor Windows WCS/GDI)"]
    end

    subgraph ENGINE["Motor Puro Rust Headless (crates/maralens-engine/src/)"]
        DEC["decode.rs (RAW rawler, WIC HEIC/AVIF + ICC P3, EXIF R03 Adobe RGB, LUT 8-bit)"]
        COL["color.rs (Gestión ICC v2/v4 moxcms, EOTF/OETF sRGB, Balance de blancos)"]
        PROF["camera_profiles.rs (Arquetipos Apple, Canon, Sony, Nikon, Fujifilm, Android)"]
        GEO["geometry.rs (EXIF, Rotación 90°, Enderezado inscrito, Recorte, ViewportPhotoMapper)"]
        PIPE["pipeline.rs (Motor lineal f32 CPU Rayon, Curvas Fritsch-Carlson, Detalle por bloques)"]
        GPU["gpu.rs (Compute Shader WGSL residente en VRAM + Histograma atómico GPU)"]
        MSK["masks.rs (Evaluación de máscaras photo-space, pincel, caché LRU de alfa)"]
        AI["ai_segmentation.rs (ONNX Runtime DirectML/CPU: DETR-Panoptic + MobileSAM + MODNet)"]
        CV["segmentation.rs (Respaldo CV clásico + Auto-Tono)"]
        CAT["catalog.rs (Catálogo SQLite WAL atómico, historial, presets, lotes, respaldos)"]
        EXP["export.rs (Exportación atómica JPEG/TIFF-16/PNG-8 sin GPS, sin sobrescribir originales)"]
        SEC["security.rs (Ámbito canónico de rutas + detección de medios extraíbles)"]
    end

    subgraph LOCAL["Hardware y Recursos Locales (100% Offline)"]
        VRAM["GPU RTX / DX12 / Vulkan (wgpu VRAM)"]
        DML["ONNX Runtime + DirectML.dll + 4 modelos .onnx"]
        DB["SQLite WAL + Caché de miniaturas (%LOCALAPPDATA%\\org.maralens.editor)"]
    end

    APP --> VP & RP & LP & LIB
    RP --> MP
    APP --> API
    API -- "IPC Binario RGBA8 + JSON" --> CMD
    TLIB --> CMD
    CMD --> CACHE & MON & CAT & PIPE & GPU & AI & EXP
    CACHE --> DEC & GEO & PIPE
    DEC --> COL & PROF
    PIPE --> PROF & GEO & MSK & COL
    GPU --> PROF & VRAM
    AI --> DML & CV
    CAT --> DB & SEC
    EXP --> DEC & PIPE & COL & SEC
```

---

## 2. Pipeline Lineal de Color y Revelado

Todos los formatos (RAW de cámara, HEIC/HEIF/AVIF de iPhone Display P3, JPEG Adobe RGB EXIF `R03`, TIFF 16-bit, HDR/EXR) convergen a un **espacio de trabajo RGB lineal `f32` sin recorte** con primarias sRGB y se procesan con paridad exacta entre CPU y GPU:

```mermaid
flowchart LR
    A["Decodificación<br/>(ICC / WIC P3 / EXIF R03 / RAW)"] --> B["Espacio Lineal f32"]
    B --> C["0. Perfil de Cámara<br/>(Apple / Canon / Sony / Fuji / Nikon)"]
    C --> D["1. Balance de Blancos<br/>+ Exposición + Escalas RGB"]
    D --> E["2. Calibración Primaria<br/>(Matriz 3x3 + Matiz Sombras)"]
    E --> F["3. Contraste (Pivote 0.18)<br/>+ Luces/Sombras/Blancos/Negros"]
    F --> G["4. Neblina + Vibrancia<br/>+ Saturación"]
    G --> H["5. Mezclador HSL (8 bandas)<br/>+ Gradación 3 Vías"]
    H --> I["6. Curvas de Tonos<br/>(Fritsch-Carlson RGB)"]
    I --> J["7. Claridad + Máscaras Locales<br/>(Bloqueo Photo-Space)"]
    J --> K["8. Ruido y Enfoque<br/>(Bloques con Halo)"]
    K --> L["9. Perfil ICC Salida / Monitor<br/>+ Histograma 256 bins"]
```

---

## 3. Árbol de Directorios y Mapa de Archivos

### Raíz del Workspace
| Archivo / Carpeta | Propósito |
| --- | --- |
| [Cargo.toml](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/Cargo.toml) | Workspace Cargo (`maralens-engine` + `src-tauri`) y perfil `release` (`opt-level=3`, `lto="thin"`). |
| [package.json](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/package.json) | Scripts de frontend (`dev`, `build`, `tauri`) y dependencias React/Vite/Lucide. |
| [rust-toolchain.toml](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/rust-toolchain.toml) | Toolchain fijado `x86_64-pc-windows-msvc` para compilaciones reproducibles. |
| [PROJECT_MAP.md](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/PROJECT_MAP.md) | Este mapa arquitectónico y guía rápida de navegación. |
| [README.md](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/README.md) | Documentación de usuario, características y pasos de compilación. |
| [THIRD_PARTY_LICENSES.md](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/THIRD_PARTY_LICENSES.md) | Inventario de licencias de crates Rust, paquetes npm y modelos ONNX. |
| [SHA256SUMS.txt](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/SHA256SUMS.txt) | Sumas criptográficas SHA-256 de `maralens.exe` y del instalador NSIS. |

---

### Motor Fotográfico Headless (`crates/maralens-engine/`)
Biblioteca 100 % independiente de la interfaz, testeable sin ventana y preparada para futuras plataformas (F01).

| Módulo | Responsabilidad principal |
| --- | --- |
| [lib.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/lib.rs) | Fachada pública del motor, re-exportaciones y pruebas de aceptación (`CP01`–`CP08`). |
| [decode.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/decode.rs) | Validación por firma mágica, límites de seguridad, decodificación RAW (`rawler`), decodificación nativa Windows WIC para HEIC/HEIF/AVIF **con extracción de perfiles ICC Display P3 (`IWICColorContext`)**, lectura EXIF `Make`/`Model`/`ColorSpace`/`InteropIndex` (`R03` = Adobe RGB), detección de Apple HDR Gain Map / Android Ultra HDR, LUT 8-bit y miniaturas rápidas. |
| [color.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/color.rs) | Gestión de color ICC v2/v4 (`moxcms`), conversiones exactas sRGB/Display P3/Adobe RGB/Rec.2020 ↔ lineal `f32`, multiplicadores de balance de blancos y cuentagotas gris. |
| [camera_profiles.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/camera_profiles.rs) | Detección automática de escala de color (`DetectedColorSpace`) y fabricante (`CameraMakeArchetype`), más 17 arquetipos de perfil de cámara/teléfono (**Apple iPhone Display P3 / Vívido HDR / Apple Log**, **Canon Estándar / Retrato / Paisaje / C-Log**, **Sony ST / S-Cinetone / Retrato / S-Log3**, **Nikon**, **Fujifilm Classic Chrome / Velvia**, **Android Display P3**, **Neutro**). |
| [recipe.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/recipe.rs) | Esquema estricto y versionado de `Recipe`, `MaskLayer`, `PresetDocument`, `AdjustmentGroup`, validación finita y rectángulo inscrito para enderezado. |
| [geometry.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/geometry.rs) | Orientación EXIF, rotación 90°, enderezado sin esquinas vacías, recorte normalizado, downscaler de área lineal y `ViewportPhotoMapper` (mapeo afín invertible para fijar máscaras al espacio de la foto). |
| [masks.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/masks.rs) | Evaluación de máscaras no destructivas (Radial isotrópica, Lineal, Pincel, IA Persona/Sujeto/Cielo/Objeto/Capa, Luminancia y Color), caché LRU de alfa (`MASK_ALPHA_CACHE`), rasterización de trazos y mezcla local en espacio lineal. |
| [pipeline.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/pipeline.rs) | Evaluador de píxeles en CPU (`PreparedPixelParams`), interpolador de curvas `CurveLut` (Fritsch-Carlson), Claridad, reducción de ruido/enfoque por bloques con halo sin costuras e histograma RGB de 256 bins. |
| [gpu.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/gpu.rs) | Compute Shader WGSL (`wgpu`) residente en VRAM (`ResidentGpuSlot`) con paridad exacta frente a CPU (incluye Perfil de Cámara, Calibración, HSL, Color Grading, Curvas e histograma atómico en GPU). |
| [ai_segmentation.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/ai_segmentation.rs) | Motor IA local multi-modelo sobre ONNX Runtime (`ort` + DirectML GPU / CPU): **DETR-ResNet50-Panoptic** (200 clases COCO-Panoptic completas a 800 px), **MobileSAM** (fusión multi-punto positivo+negativo + selección coherente de objeto completo), **MODNet** (recorte fino de cabello con protección anti-falsos positivos en mascotas/paisajes) y Guided Filter. |
| [segmentation.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/segmentation.rs) | Respaldo clásico de visión por computadora (Sujeto, Cielo, Objeto) y algoritmo de Auto-Tono en 1 clic. |
| [catalog.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/catalog.rs) | Catálogo SQLite WAL no destructivo, importación paralela en transacción única, historial Undo/Redo por foto, filtros, revinculación con SHA-256, ajustes JSON, sincronización por lotes atómica y respaldos en caliente. |
| [export.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/export.rs) | Planificación anti-colisiones y exportación atómica (temporal → validación → publicación) en JPEG, TIFF 16-bit y PNG 8-bit con incrustación ICC y eliminación de GPS. |
| [security.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/security.rs) | Validación canónica de rutas autorizadas (`AuthorizedScope`) y detección de unidades extraíbles en Windows. |
| [error.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/error.rs) y [diagnostics.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/src/diagnostics.rs) | Códigos de error estructurados y registro de diagnósticos sanitizados sin datos personales. |
| [tests/functional_audit.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/crates/maralens-engine/tests/functional_audit.rs) | Auditoría funcional completa: pruebas sobre fotografías reales (IA DETR/SAM/MODNet), escalas de color Display P3 / Adobe RGB, perfiles Canon/Sony/Apple y paridad CPU vs GPU WGSL. |

---

### Backend de Escritorio Tauri (`src-tauri/`)
| Archivo | Responsabilidad principal |
| --- | --- |
| [src/main.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src-tauri/src/main.rs) | Punto de entrada Windows (`windows_subsystem = "windows"`). |
| [src/lib.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src-tauri/src/lib.rs) | Inicialización de Tauri, resolución de modelos locales ONNX, hook de pánico y registro de comandos IPC. |
| [src/cache.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src-tauri/src/cache.rs) | Caché LRU de 2 niveles (`TwoTierSourceCache`: 24 previews 1600 px + 1 full-res 1:1), claves VRAM y pool de workers de miniaturas en segundo plano. |
| [src/commands.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src-tauri/src/commands.rs) | `AppState` y comandos `#[tauri::command]` asíncronos (importación, render binario IPC, detección IA, presets, lotes y exportación). |
| [src/monitor.rs](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src-tauri/src/monitor.rs) | Lectura del perfil ICC del monitor activo en Windows (`WcsGetDefaultColorProfile`). |
| [tauri.conf.json](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src-tauri/tauri.conf.json) | Configuración de ventana, capacidades mínimas, empaquetado NSIS offline y recursos (`DirectML.dll` + modelos `.onnx`). |
| `resources/models/` | 4 redes neuronales locales open-source (`detr_panoptic.onnx`, `mobilesam_encoder.onnx`, `mobilesam_decoder.onnx`, `modnet_portrait.onnx`) + `DirectML.dll`. |

---

### Interfaz de Usuario React + TypeScript (`src/`)
| Archivo | Responsabilidad principal |
| --- | --- |
| [src/main.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/main.tsx) & [src/index.css](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/index.css) | Punto de entrada React, `ErrorBoundary` y hoja de estilos oscura estilo Lightroom Classic. |
| [src/App.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/App.tsx) | Estado maestro, cola de render progresivo (960 px al arrastrar → 1600 px al soltar), pre-carga de vecinos, atajos globales y flujos de máscaras IA. |
| [src/types/maralens.ts](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/types/maralens.ts) | Contratos TypeScript espejados con Rust (`Recipe`, `CameraColorProfile`, `MaskLayer`, `PhotoRecord`, `hydrateRecipe`). |
| [src/api/backend.ts](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/api/backend.ts) | Wrapper tipado sobre `invoke`, decodificador binario `ArrayBuffer → ImageData` y diálogos nativos. |
| [src/utils/geometry.ts](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/utils/geometry.ts) | Espejo TypeScript de `ViewportPhotoMapper` para proyectar handles de máscaras y trazos de pincel bajo rotación/enderezado/recorte. |
| [src/utils/format.ts](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/utils/format.ts) | Etiquetas localizadas en español (grupos, perfiles de cámara, espacios de color, proporciones) e interpolador SVG de curvas. |
| [src/components/ViewportCanvas.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/ViewportCanvas.tsx) | Lienzo interactivo Zero-Copy, zoom real 100 %, vista Antes/Después dividida, recorte interactivo, pincel, caja MobileSAM y manija de rotación directa en máscaras radiales. |
| [src/components/RightPanel.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/RightPanel.tsx) | Panel de Revelado (`React.memo`): Histograma, **Selector de Perfil de Cámara y Escala de Color**, Luz, Balance de Blancos, Presencia, Color, Calibración RGB/Blancos, HSL 8 bandas, Gradación 3 vías, Curvas, Detalle y pestañas de Máscaras/Recorte. |
| [src/components/MasksPanel.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/MasksPanel.tsx) | Estudio de Capas IA (descubrimiento multi-capa, Persona, Sujeto, Cielo, Objeto MobileSAM) y controles locales de cada máscara. |
| [src/components/LeftPanel.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/LeftPanel.tsx) | Navegador, árbol de carpetas, filtros combinables, ajustes preestablecidos JSON e historial de revisiones. |
| [src/components/LibraryGrid.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/LibraryGrid.tsx) & [Filmstrip.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/Filmstrip.tsx) | Cuadrícula de biblioteca y tira inferior de miniaturas con concurrencia limitada y limpieza de Blob URLs. |
| [TopBar.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/TopBar.tsx), [HistogramView.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/HistogramView.tsx), [ToneCurveEditor.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/ToneCurveEditor.tsx), [DevelopSlider.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/DevelopSlider.tsx) | Barra superior, histograma Canvas, editor interactivo de curvas y sliders táctiles/teclado. |
| [ImportDialog.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/ImportDialog.tsx), [ExportDialog.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/ExportDialog.tsx), [BatchSyncDialog.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/BatchSyncDialog.tsx), [PreferencesDialog.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/PreferencesDialog.tsx), [RelinkDialog.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/RelinkDialog.tsx), [ConfirmDialog.tsx](file:///c:/Users/andre/OneDrive/Documentos/MaraLens/src/components/ConfirmDialog.tsx) | Diálogos modales accesibles (importación, exportación, sincronización de lotes, preferencias/GPU/IA/caché y revinculación). |

---

## 4. Guía Rápida: ¿Dónde editar si quiero cambiar…?

| Tarea | Archivos exactos a tocar |
| --- | --- |
| **Agregar o ajustar un perfil de cámara (Canon, Sony, Apple, etc.)** | `crates/maralens-engine/src/camera_profiles.rs` → `src/types/maralens.ts` → `src/utils/format.ts` |
| **Mejorar detección de escala de color / metadatos EXIF / WIC / RAW** | `crates/maralens-engine/src/decode.rs` y `crates/maralens-engine/src/color.rs` |
| **Ajustar umbrales, fusión o modelos de segmentación IA** | `crates/maralens-engine/src/ai_segmentation.rs` |
| **Modificar un ajuste global de color/luz (CPU + GPU en paridad)** | `crates/maralens-engine/src/pipeline.rs` y `crates/maralens-engine/src/gpu.rs` |
| **Cambiar el comportamiento de máscaras o rotación geométrica** | `crates/maralens-engine/src/geometry.rs`, `crates/maralens-engine/src/masks.rs` y `src/utils/geometry.ts` |
| **Ajustar límites de RAM, caché LRU o workers de miniaturas** | `src-tauri/src/cache.rs` |
| **Agregar un nuevo comando Tauri IPC** | `src-tauri/src/commands.rs` → `src-tauri/src/lib.rs` → `src/api/backend.ts` |

---

## 5. Comandos Útiles de Desarrollo y Verificación

```powershell
# 1. Compilar y verificar tipos del frontend (TypeScript + Vite)
npm.cmd run build

# 2. Ejecutar toda la suite de pruebas en release (motor + auditoría IA + color + paridad GPU)
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo test --release --workspace -- --nocapture --test-threads=1

# 3. Compilar ejecutable de producción (.exe) e instalador NSIS offline
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
npm.cmd run tauri build
```
