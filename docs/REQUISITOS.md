# Especificación de Requisitos y Matriz de Trazabilidad — MaraLens

> **Documento original de referencia:** [Lista_de_requerimientos.pdf](../Lista_de_requerimientos.pdf) *(Versión 1.0 · 20 de diciembre de 2026 · 20 páginas — Especificación técnica y funcional: Rust, Tauri 2 y React para Windows 11 x64).*

Este documento resume de forma clara, navegable y auditable todos los requisitos funcionales (`RF`), no funcionales (`RNF`), pruebas críticas (`CP`) y objetivos de evolución (`F`) definidos en la lista original de requerimientos, junto con el módulo exacto donde fueron implementados en **MaraLens v1.0** y las pruebas automatizadas que los verifican.

---

## 1. Alcance y principios rectores

- **Plataforma objetivo:** Windows 11 x64 (aplicación nativa de escritorio basada en **Rust**, **Tauri 2** y **React + TypeScript**).
- **Filosofía libre y sin fricción:** 100 % local y sin conexión, sin cuenta, sin suscripción, sin marca de agua y con telemetría desactivada por defecto.
- **Edición no destructiva:** los archivos fotográficos originales se leen en modo de solo lectura y **jamás** se modifican, renombran ni sobrescriben en disco.
- **Convención de códigos:**
  - `RF` — Requisitos funcionales del producto.
  - `RNF` — Requisitos no funcionales de arquitectura, rendimiento, seguridad, accesibilidad y distribución.
  - `CP` — Casos de prueba críticos de aceptación.
  - `F` — Evolución futura planificada.

---

## 2. Sesión de referencia (flujo extremo a extremo)

El documento original establece una sesión típica de trabajo que valida el flujo completo del editor:

1. **Importar** 120 fotografías por referencia (sin duplicar los archivos en disco).
2. **Seleccionar** 12 fotografías favoritas con contador visible (`12 de 120`).
3. **Revelar** y aplicar un ajuste de contraste en lote sobre la selección (reversible atómicamente en un paso).
4. **Exportar** las 12 fotografías a JPEG eliminando coordenadas GPS sin tocar los originales.
5. **Recuperación segura** ante la desconexión de una tarjeta o medio extraíble: conserva el catálogo, avisa de archivos sin vínculo y permite revincularlos verificando su identidad criptográfica.

- **Verificación automatizada:** `reference_session_120_photos_end_to_end` en [`crates/maralens-engine/src/lib.rs`](../crates/maralens-engine/src/lib.rs).

---

## 3. Requisitos Funcionales (`RF01`–`RF38`)

### 3.1 Biblioteca e Importación (`RF01`–`RF07`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF01** | Importar archivos individuales, carpetas, arrastre (*drag & drop*) y opción de incluir subcarpetas. | Cumplido | `catalog.rs`, `ImportDialog.tsx`, `commands.rs` |
| **RF02** | Validación por contenido real (firmas mágicas): JPEG, PNG y TIFF RGB 8/16 bits. | Ampliado (29 RAW + HEIC/AVIF/WebP/EXR/HDR) | `decode.rs` |
| **RF03** | Deduplicación por ruta normalizada; distinguir nombres iguales en carpetas distintas. | Cumplido | `catalog.rs` |
| **RF04** | Generación de miniaturas orientadas correctamente mediante cola cancelable y reanudable. | Cumplido | `cache.rs`, `LibraryGrid.tsx`, `Filmstrip.tsx` |
| **RF05** | Calificación por estrellas (`0`–`5`), favoritas y filtros combinables (fecha, nombre, estado). | Cumplido | `catalog.rs`, `LeftPanel.tsx` |
| **RF06** | Revinculación de originales movidos verificando su identidad con huella `SHA-256`. | Cumplido | `catalog.rs`, `RelinkDialog.tsx` |
| **RF07** | Quitar fotografías del catálogo con confirmación sin borrar ni alterar bytes en disco. | Cumplido | `catalog.rs`, `ConfirmDialog.tsx` |

### 3.2 Interfaz y Visor (`RF08`–`RF11`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF08** | Alternar vista **Ajustar** / **100 % real** (`1 px` imagen = `1 px` físico ajustado a DPI). | Cumplido | `ViewportCanvas.tsx`, `App.tsx` |
| **RF09** | Zoom con rueda del ratón anclado al cursor y desplazamiento mediante `Espacio + arrastrar`. | Cumplido | `ViewportCanvas.tsx` |
| **RF10** | Mantener tecla (`\`) para ver el original (y vista dividida) sin añadir pasos al historial. | Cumplido | `App.tsx`, `ViewportCanvas.tsx` |
| **RF11** | Ocultar paneles en pantallas desde `1280 × 720`, recorrer fotos con flechas; los campos numéricos capturan flechas sin cambiar de foto. | Cumplido | `App.tsx`, `DevelopSlider.tsx` |

### 3.3 Revelado RAW y Gestión de Color (`RF12`–`RF15`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF12** | Abrir archivos RAW (`DNG`, `NEF`, `CR2`…) a resolución completa y detectar archivos incompatibles o dañados sin cerrar la app. | Ampliado (29 formatos RAW + HEIC/HEIF/AVIF WIC) | `decode.rs` (`rawler` + Windows WIC) |
| **RF13** | Nivel de negro, balance de blancos, demosaico y matriz de cámara aplicados una sola vez en espacio RGB lineal. | Cumplido | `decode.rs`, `pipeline.rs` |
| **RF14** | Leer perfil ICC incrustado; asumir `sRGB` con aviso visible cuando falte. | Ampliado (Display P3 WIC, EXIF `R03` Adobe RGB, HDR Gain Map) | `decode.rs`, `color.rs`, `camera_profiles.rs` |
| **RF15** | Conversión al perfil ICC del monitor en una sola etapa e incrustación de perfil ICC al exportar. | Cumplido | `monitor.rs`, `color.rs`, `export.rs` |

### 3.4 Exposición, Contraste e Histograma (`RF16`–`RF19`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF16** | Exposición de `-5` a `+5 EV` en pasos de `0.1` (`0.18 → 0.36` en `+1 EV` lineal). | Cumplido | `pipeline.rs`, `gpu.rs`, `RightPanel.tsx` |
| **RF17** | Contraste de `-100` a `+100` con pivote en gris medio (`0.18` lineal). | Cumplido | `pipeline.rs`, `gpu.rs` |
| **RF18** | Controles de Luces, Sombras, Blancos y Negros con centro neutro en `0`. | Cumplido | `pipeline.rs`, `gpu.rs`, `RightPanel.tsx` |
| **RF19** | Histograma RGB de 256 intervalos, avisos de recorte e indicador de vista reducida o completa. | Cumplido | `pipeline.rs`, `gpu.rs`, `HistogramView.tsx` |

### 3.5 Balance de Blancos, Saturación y Curvas (`RF20`–`RF23`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF20** | Balance de cámara (RAW) / relativo (raster), temperatura, matiz y cuentagotas gris con rechazo de píxeles saturados. | Cumplido | `color.rs`, `commands.rs`, `ViewportCanvas.tsx` |
| **RF21** | Saturación (`-100` = gris neutro) e Intensidad/Vibrancia (`-100..+100`) protegiendo colores ya saturados. | Ampliado (+ HSL 8 bandas, Calibración RGB/Blancos, Gradación 3 vías, 17 Perfiles de Cámara) | `pipeline.rs`, `gpu.rs`, `camera_profiles.rs`, `RightPanel.tsx` |
| **RF22** | Curva de tonos general y canales `R`, `G`, `B` (añadir, mover, eliminar puntos sin cruce horizontal y restablecer diagonal). | Cumplido | `ToneCurveEditor.tsx`, `recipe.rs` |
| **RF23** | Guardar puntos normalizados y versión del interpolador (Fritsch-Carlson v1, LUT reproducible). | Cumplido | `recipe.rs`, `pipeline.rs`, `gpu.rs` |

### 3.6 Recorte, Orientación y Detalle (`RF24`–`RF28`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF24** | Interpretar orientación EXIF antes de giros manuales; exportar sin doble rotación. | Cumplido | `decode.rs`, `geometry.rs`, `export.rs` |
| **RF25** | Recorte normalizado (`Libre`, `Original`, `1:1`, `4:3`, `16:9` y cambio de orientación). | Cumplido | `geometry.rs`, `ViewportCanvas.tsx`, `RightPanel.tsx` |
| **RF26** | Rotación en pasos de 90° (4 giros = estado inicial) y enderezado con rectángulo inscrito sin esquinas vacías. | Cumplido | `geometry.rs`, `recipe.rs` |
| **RF27** | Reducción de ruido y enfoque regulables por bloques con margen de halo sin costuras (vista 100 %). | Cumplido | `pipeline.rs` |
| **RF28** | Restablecer geometría de forma independiente a los ajustes de color y tono. | Cumplido | `recipe.rs`, `RightPanel.tsx` |

### 3.7 Edición No Destructiva, Historial y Lotes (`RF29`–`RF34`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF29** | Archivos originales siempre en solo lectura (verificable byte a byte). | Cumplido | `decode.rs`, `catalog.rs`, `export.rs` |
| **RF30** | Deshacer (`Ctrl+Z`), rehacer (`Ctrl+Y`) e historial ordenado por fotografía. | Cumplido | `catalog.rs`, `LeftPanel.tsx`, `App.tsx` |
| **RF31** | Autoguardado atómico en SQLite con indicador visible de estado («Guardado»). | Cumplido | `catalog.rs`, `TopBar.tsx` |
| **RF32** | Ajustes preestablecidos JSON versionados (importar/exportar con validación estricta, sin rutas ni GPS). | Cumplido | `recipe.rs`, `catalog.rs`, `LeftPanel.tsx` |
| **RF33** | Copiar únicamente grupos seleccionados en lote con vista previa del alcance. | Cumplido | `catalog.rs`, `BatchSyncDialog.tsx` |
| **RF34** | Reversión atómica de una operación colectiva en lote en un solo paso. | Cumplido | `catalog.rs`, `App.tsx` |

### 3.8 Exportación Segura (`RF35`–`RF38`)

| ID | Requisito | Estado | Implementación |
| --- | --- | --- | --- |
| **RF35** | Previsualización de nombres de salida y resolución anti-colisiones sin sobrescribir jamás originales. | Cumplido | `export.rs`, `ExportDialog.tsx` |
| **RF36** | Selección de formato, calidad, perfil ICC, redimensionamiento y eliminación de GPS (EXIF/XMP). | Cumplido | `export.rs`, `ExportDialog.tsx` |
| **RF37** | Escritura a archivo temporal + validación antes de publicar atómicamente en destino. | Cumplido | `export.rs` |
| **RF38** | Progreso en vivo, cancelación conservando archivos terminados y reintento de fallos. | Cumplido | `export.rs`, `commands.rs`, `ExportDialog.tsx` |

#### Perfiles de exportación iniciales (Tabla 10 del documento original)

| Perfil | Formato | Perfil ICC | Redimensionado / Alfa | Metadatos GPS |
| --- | --- | --- | --- | --- |
| **Web** | JPEG (calidad 85) | `sRGB` incrustado | Lado mayor `2048 px` sin ampliación | Eliminados |
| **Archivo** | TIFF RGB 16 bits sin pérdida (Deflate) | `sRGB` incrustado | Resolución completa | Eliminados por defecto |
| **Diseño** | PNG 8 bits | `sRGB` incrustado | Recorte aplicado, preserva canal alfa | Eliminados |

---

## 4. Requisitos No Funcionales y Calidad (`RNF01`–`RNF16`)

| ID | Área | Requisito | Estado y evidencia |
| --- | --- | --- | --- |
| **RNF01** | Datos | Respaldo consistente de SQLite previo a migración y restauración verificada. | Cumplido (`catalog.rs`, prueba `cp06`). |
| **RNF02** | Caché | Consulta de uso y purga segura de caché preservando catálogo y originales. | Cumplido (`catalog.rs`, `cache.rs`, `PreferencesDialog.tsx`). |
| **RNF03** | Rendimiento | Arranque ágil (< 4 s) sin congelar la interfaz durante importación o revelado. | Cumplido (comandos asíncronos off-UI-thread y arranque verificado en release). |
| **RNF04** | Rendimiento | Vista previa fluida (< 100 ms en 1080p al arrastrar controles). | Cumplido (~3 ms en GPU VRAM WGSL + render progresivo 960 px → 1600 px). |
| **RNF05** | Memoria | Consumo acotado de RAM (< 4 GB) con caché LRU estructurada. | Cumplido (`TwoTierSourceCache`: 24 vistas 1600 px + 1 full-res en `cache.rs`). |
| **RNF06** | Portabilidad | Respaldo completo en CPU cuando la aceleración GPU esté desactivada o no disponible. | Cumplido (toggle en tiempo real + prueba `cp08_gpu_wgsl_matches_cpu_and_runtime_toggle`). |
| **RNF07** | Accesibilidad | Navegación completa por teclado, foco visible y cierre con `Escape`. | Cumplido (`App.tsx`, `DevelopSlider.tsx`, diálogos modales). |
| **RNF08** | Accesibilidad | Contraste conforme a **WCAG 2.2 AA** (`≥ 4.5:1` texto, `≥ 3:1` componentes). | Cumplido (`src/index.css`). |
| **RNF09** | Privacidad | Funcionamiento 100 % local y telemetría desactivada por defecto. | Cumplido (cero conexiones salientes en tiempo de ejecución). |
| **RNF10** | Seguridad | Capacidades Tauri mínimas por ventana y validación canónica de rutas en Rust. | Cumplido (`src-tauri/capabilities/`, `security.rs`). |
| **RNF11** | Robustez | Límites acotados de dimensiones, memoria y tiempo de decodificación. | Cumplido (`decode.rs`, prueba `cp03`). |
| **RNF12** | Soporte | Exportación de diagnóstico local sanitizado sin rutas personales, fotos ni GPS. | Cumplido (`diagnostics.rs`, prueba `cp07`). |
| **RNF13** | Empaquetado | Compilación release nativa (`maralens.exe`) reproducible. | Cumplido (`Cargo.toml`, `rust-toolchain.toml`). |
| **RNF14** | Instalación | Instalador NSIS para Windows con WebView2 `offlineInstaller`. | Cumplido (`src-tauri/tauri.conf.json`). |
| **RNF15** | Ciclo de vida | Actualización y desinstalación segura sin eliminar catálogos ni fotografías del usuario. | Cumplido (datos de usuario en `%LOCALAPPDATA%\org.maralens.editor`, originales intactos). |
| **RNF16** | Distribución | Publicación con licencia libre (`GPL-3.0-only`), inventario de terceros y `SHA256SUMS.txt`. | Cumplido ([`LICENSE`](../LICENSE), [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md), [`SHA256SUMS.txt`](../SHA256SUMS.txt)). |

---

## 5. Evolución Futura (`F01`–`F02`) y Ampliaciones en v1.0

| ID | Objetivo del documento original | Estado actual en MaraLens v1.0 |
| --- | --- | --- |
| **F01** | Adaptación móvil ARM64 reutilizando el motor de revelado sin interfaz. | **Preparado arquitectónicamente:** `crates/maralens-engine` es 100 % independiente de Tauri y de la UI. |
| **F02** | Máscaras paramétricas (radial, lineal, pincel) y selección local por IA con licencias libres verificadas y refinamiento manual. | **Implementado y verificado en v1.0:** máscaras radiales/lineales/pincel/luminancia/color fijadas en *photo-space* (giran y se recortan con la foto) + modelos ONNX 100 % locales (desde la v1.3: `D-FINE` 365 clases, `EoMT` para la escena, `SAM 2.1` para siluetas y clics, y `MODNet` para cabello) acelerados por DirectML GPU / CPU. |

### Correcciones de la v1.3.1

| Corrección | Descripción | Verificación |
| --- | --- | --- |
| **Color de las fotos con perfil ICC** (`RF14`) | Una foto con un perfil incrustado se veía más clara y menos contrastada de lo debido, y así salía su copia en sRGB. | `photos_with_a_profile_look_right_in_the_viewer_and_the_thumbnail` (`color_reference.rs`) |
| **Copias en Display P3 y Adobe RGB** (`RF15`) | Una foto sin perfil salía demasiado oscura en esos dos perfiles. También afectaba a los monitores con un perfil propio. | `exported_copies_hold_the_right_numbers_in_every_profile` y `a_monitor_with_its_own_profile_receives_the_right_numbers` (`color_reference.rs`) |
| **Miniaturas y rellenos anteriores** (`RNF02`) | Lo que otras versiones guardaron en la caché con los colores equivocados se vuelve a calcular solo. | `thumbnails_from_versions_with_other_colors_are_generated_again` (`regressions.rs`) |

Estas pruebas usan valores calculados fuera de MaraLens a partir de las normas de cada espacio de color. La prueba anterior creaba sus imágenes con la misma conversión con la que luego las leía, y por eso no vio el fallo.

### Ampliaciones incorporadas en v1.3

| Ampliación | Descripción | Verificación |
| --- | --- | --- |
| **Detección nueva** | `D-FINE` (365 clases, foto completa y por zonas) y `EoMT` (escena) sustituyen a DETR; `SAM 2.1` sustituye a MobileSAM. | 100 fotos de COCO con etiquetas de LVIS, no usadas para ajustar nada: encuentra el 42 % de todos los objetos etiquetados (antes 28 %), 31 % con silueta fina (antes 19 %) y 8 repetidos (antes 122). En una RTX 2050 la lista aparece en 0,5 s de mediana (antes 2 s) |
| **Clic sobre lo que se ve** | Un clic en una persona, un animal o un vehículo lo selecciona entero. | 43 objetos etiquetados: acierta el 91 % (72 % sin esta mejora) |
| **Recuadro sin precisión** | Un recuadro dibujado a mano se ajusta al objeto reconocido que rodea; si queda dentro de él, se respeta para elegir solo una parte. La sombra ya no incluye los objetos vecinos. | 268 recuadros con error de hasta un 25 %: silueta fina en el 62 % de los objetos sueltos (antes del ajuste, 54 %) y en el 70 % de las partes (63 %) |
| **Memoria de la gráfica** | Las redes que no se usan durante tres minutos se descargan, y antes si falta espacio. Las siluetas y la escena se calculan a media precisión en la gráfica: mitad de memoria y el doble de rápido, con la misma calidad en 583 objetos etiquetados. | `memory_is_given_back_and_everything_keeps_working` |

### Ampliaciones incorporadas en v1.2

| Ampliación | Descripción | Verificación |
| --- | --- | --- |
| **Eliminar objetos** | Selección automática, por clic, por recuadro o con pincel, y relleno local con `LaMa` (ONNX, Apache-2.0). Se guarda en la receta como una máscara, así que respeta el historial, el antes/después, las miniaturas y la exportación a resolución completa. | Pruebas de `removal.rs`, `erased_objects_disappear_everywhere_and_come_back` y `erased_objects_survive_a_restart_and_a_lost_cache` |
| **IA con menos memoria** | Los modelos devuelven la memoria de trabajo después de cada uso, también en las máscaras automáticas. La prueba `the_graphics_card_gives_the_same_results_as_the_cpu` comprueba que los resultados no cambian. | Medido con una foto de 25 MP tras buscar y eliminar un objeto: de 4,1 GB a 1,4 GB |

### Ampliaciones adicionales incorporadas en v1.0
- **Arquetipos de color de cámaras y smartphones (`camera_profiles.rs`):** 17 perfiles con paridad CPU/GPU para **Apple iPhone** (Display P3 Natural, Vívido HDR, Apple Log), **Canon** (Estándar, Retrato, Paisaje, C-Log), **Sony** (ST, S-Cinetone, Retrato, S-Log3), **Nikon**, **Fujifilm** (Classic Chrome, Velvia), **Android Display P3** y **Neutro**.
- **Suite de color avanzada:** Mezclador HSL de 8 bandas, Calibración primaria RGB y escala de blancos, Gradación de color en 3 vías (Sombras/Medios/Luces), Claridad y Borrar neblina.

---

## 6. Matriz de Casos de Prueba Críticos (`CP01`–`CP09`)

| Caso | Escenario del documento original | Verificación en MaraLens |
| --- | --- | --- |
| **CP01** | Importación, deduplicación por ruta, filtros combinables, revinculación con `SHA-256` y eliminación del catálogo sin tocar disco. | `cp01_catalog_import_dedup_filter_relink_and_remove` (`lib.rs`) |
| **CP02** | Interfaz responsiva `1280 × 720`, atajos de teclado, `100 %` real DPI, comparación `\`, navegación con foco numérico. | Verificado en pruebas de escritorio y componentes (`App.tsx`, `DevelopSlider.tsx`, `ViewportCanvas.tsx`) |
| **CP03** | Manejo seguro de archivos dañados, truncados o incompatibles sin pánico ni bloqueo. | `cp03_corrupted_and_incompatible_files_handled_safely` (`lib.rs`) |
| **CP04** | Gestión ICC, exposición (`+1 EV`), contraste pivote `0.18`, balance de blancos, saturación/intensidad y curvas Fritsch-Carlson. | `cp04_color_icc_light_wb_saturation_and_curves` (`lib.rs`) y valores de referencia externos (`color_reference.rs`) |
| **CP05** | Orientación EXIF, rotación 90°, enderezado inscrito sin bordes vacíos, ruido/enfoque por bloques sin costuras y reinicio geométrico. | `cp05_geometry_tiled_detail_and_reset` (`lib.rs`) |
| **CP06** | Historial Undo/Redo, ajustes preestablecidos JSON, sincronización en lote reversible, migración/respaldo SQLite y purga de caché. | `cp06_history_presets_batch_migration_and_cache_purge` (`lib.rs`) |
| **CP07** | Validación canónica de rutas, exportación atómica anti-colisiones sin GPS ni sobrescritura de originales y diagnóstico sanitizado. | `cp07_security_exports_and_sanitized_diagnostics` (`lib.rs`) |
| **CP08** | Paridad visual y numérica entre GPU WGSL y CPU, más conmutación segura en tiempo de ejecución. | `cp08_gpu_wgsl_matches_cpu_and_runtime_toggle` (`lib.rs`) y `gpu_cpu_parity_across_camera_profiles` (`functional_audit.rs`) |
| **CP09** | Empaquetado release, arranque estable en Windows 11, instalador NSIS offline e integridad `SHA-256`. | `npm run tauri build` + prueba de estabilidad en vivo + [`SHA256SUMS.txt`](../SHA256SUMS.txt) |
| **Extras v1.0** | Sesión de 120 fotos, formatos universales, suite HSL/Calibración, rotación de máscaras en *photo-space*, IA ONNX (detección, siluetas y retrato) y escalas Display P3 / Adobe RGB. | `reference_session_120_photos_end_to_end`, `universal_photo_formats_decode_and_import`, `full_color_suite_hsl_calibration_and_grading`, `f02_masks_preserve_outside_pixels_and_auto_detect_subject_and_object`, `mask_photo_space_rotates_and_straightens_with_photo`, `onnx_neural_ai_and_gpu_vram_benchmark`, `real_photo_ai_models_and_layer_quality`, `color_scale_detection_display_p3_adobe_rgb_and_camera_archetypes` |

---

## 7. Referencias técnicas (del documento original)

- **LibRaw / Rawler:** decodificación RAW abierta y flujo lineal de cámara.
- **Rust Project:** seguridad de memoria y compilación nativa reproducible.
- **SQLite Atomic Commit & WAL:** persistencia transaccional y respaldos en caliente.
- **Tauri v2:** capacidades mínimas por ventana, WebView2 y empaquetado NSIS Windows.
- **wgpu:** cómputo gráfico portable (DirectX 12 / Vulkan / WGSL).
- **W3C WCAG 2.2 (nivel AA):** contraste y accesibilidad por teclado.
