# Inventario de Licencias de Terceros — MaraLens v1.2

Todos los componentes incluidos cuentan con licencias compatibles con la distribución de **MaraLens** bajo **GPL-3.0-only**. No se incluyen fuentes privativas ni servicios en la nube.

## Dependencias Rust (`Cargo.lock`)

| Biblioteca | Uso en MaraLens | Licencia |
| --- | --- | --- |
| `tauri` / `tauri-build` / `tauri-plugin-dialog` | Marco de escritorio Windows WebView2 y diálogos nativos | Apache-2.0 / MIT |
| `rusqlite` (`bundled`) | Catálogo local SQLite atómico y API de respaldo | MIT (SQLite: Dominio Público) |
| `rawler` | Decodificación RAW (DNG, NEF, CR2) y revelado lineal | LGPL-2.1 |
| `moxcms` | Gestión de color ICC v2/v4 (entrada, monitor, salida) | BSD-3-Clause / Apache-2.0 |
| `image` | Decodificación raster JPEG, PNG, TIFF 8/16 bits | MIT / Apache-2.0 |
| `jpeg-encoder` | Codificación JPEG con incrustación ICC limpia sin GPS | MIT / Apache-2.0 |
| `tiff` | Codificación TIFF RGB de 16 bits con compresión Deflate e ICC | MIT / Apache-2.0 |
| `png` | Codificación PNG de 8 bits con canal alfa e ICC | MIT / Apache-2.0 |
| `kamadak-exif` | Lectura de orientación EXIF, fecha de captura y cámara | BSD-2-Clause |
| `wgpu` / `pollster` / `bytemuck` | Aceleración opcional GPU (WGSL / D3D12) con respaldo CPU | MIT / Apache-2.0 |
| `rayon` | Procesamiento paralelo multi-hilo en CPU | MIT / Apache-2.0 |
| `serde` / `serde_json` | Serialización estricta de recetas y ajustes JSON | MIT / Apache-2.0 |
| `base64` | Codificación compacta de las máscaras de IA guardadas en las recetas | MIT / Apache-2.0 |
| `sha2` | Huellas de verificación de identidad en revinculación | MIT / Apache-2.0 |
| `chrono` / `uuid` / `walkdir` / `thiserror` | Utilidades de fechas, identificadores, recorrido y errores | MIT / Apache-2.0 |
| `windows` / `windows-sys` | Decodificador WIC HEIF/AVIF + `IWICColorContext`, perfil ICC de pantalla y unidades extraíbles | MIT / Apache-2.0 |
| `ort` (ONNX Runtime + DirectML) | Inferencia neuronal 100 % local acelerada en GPU DirectX 12 y CPU | MIT / Apache-2.0 |

## Modelos de Inteligencia Artificial Empaquetados (100 % Offline)

| Modelo (`src-tauri/resources/models/`) | Uso en MaraLens | Licencia |
| --- | --- | --- |
| `dfine_objects365.onnx` ([`D-FINE-M`](https://github.com/Peterande/D-FINE), entrenado con Objects365) | Encuentra y nombra objetos de 365 clases | Apache-2.0 (ver nota sobre Objects365) |
| `eomt_panoptic.onnx` ([`EoMT-S`](https://github.com/tue-mps/eomt), entrenado con COCO) | Separa la escena completa: cielo, vegetación, arquitectura y objetos comunes | MIT |
| `sam2_encoder.onnx` + `sam2_decoder.onnx` ([`SAM 2.1 Tiny`](https://github.com/facebookresearch/sam2)) | Silueta exacta de cada objeto detectado, y selección por clic o recuadro | Apache-2.0 |
| `modnet_portrait.onnx` (`MODNet`) | Recorte fino de cabello y siluetas de retrato humano | Apache-2.0 |
| `lama_inpaint.onnx` ([`LaMa`, `advimman/lama`](https://github.com/advimman/lama)) | Rellena el hueco que deja un objeto eliminado | Apache-2.0 |

**Cambios sobre LaMa (sección 4 de la licencia Apache-2.0):** el modelo original fue convertido a ONNX por [`Carve/LaMa-ONNX`](https://huggingface.co/Carve/LaMa-ONNX) y sus pesos comprimidos a 4 y 8 bits por [`othytenk/lama-int4-int8`](https://huggingface.co/othytenk/lama-int4-int8) (`lama_r4.onnx`), ambos bajo Apache-2.0. Para MaraLens se fijó además el tamaño de lote en 1 y se simplificó el grafo con ONNX Runtime, sin cambiar los pesos, para que cargue más rápido.

**Cambios sobre los modelos de detección:** los pesos no se modificaron más allá de guardarlos comprimidos (8 bits en D-FINE y SAM 2.1, 16 bits en EoMT). EoMT y SAM 2.1 se convirtieron además para calcular a media precisión (16 bits).

- D-FINE procede de [`onnx-community/dfine_m_obj365-ONNX`](https://huggingface.co/onnx-community/dfine_m_obj365-ONNX). Se fijó el tamaño de entrada y se reescribieron cuatro multiplicaciones que DirectML calculaba mal, con el mismo resultado matemático.
- EoMT procede de [`tue-mps/coco_panoptic_eomt_small_640_2x`](https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_2x) y se convirtió a ONNX para MaraLens.
- SAM 2.1 procede de [`onnx-community/sam2.1-hiera-tiny-ONNX`](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX).

**Nota sobre Objects365:** el código y los pesos de D-FINE se publican bajo Apache-2.0, pero sus autores advierten que los pesos entrenados con el conjunto de datos [Objects365](https://www.objects365.org/) podrían estar sujetos a las condiciones de ese conjunto. Quien quiera usar este modelo en un producto comercial debe revisarlas por su cuenta. MaraLens es un proyecto libre y gratuito, y no incluye ninguna imagen de Objects365.

## Dependencias Frontend (`package-lock.json`)

| Paquete | Uso en MaraLens | Licencia |
| --- | --- | --- |
| `react` / `react-dom` | Interfaz de usuario reactiva | MIT |
| `typescript` / `vite` / `@vitejs/plugin-react` | Compilación y empaquetado de interfaz | Apache-2.0 / MIT |
| `@tauri-apps/api` / `@tauri-apps/plugin-dialog` | IPC binario y selectores nativos del sistema | Apache-2.0 / MIT |
| `lucide-react` | Iconografía vectorial libre de interfaz | ISC |

## Recursos gráficos y tipografía

- **Icono de aplicación (`src-tauri/icons/`)**: obra original del proyecto MaraLens (GPL-3.0-only).
- **Tipografía**: fuentes del sistema de Windows (`Segoe UI Variable` / `Segoe UI`), sin redistribución ni descarga externa.
