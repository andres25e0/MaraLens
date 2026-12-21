# MaraLens

Editor fotográfico no destructivo de código abierto para **Windows 11 x64**, construido con **Rust**, **Tauri 2** y **React + TypeScript**, con estética de cuarto oscuro inspirada en **Adobe Lightroom Classic**.

Todo el flujo funciona **100 % en local**, sin cuenta, sin conexión, sin suscripción, sin marca de agua y con telemetría desactivada por defecto.

## Características principales (v1.0)

- **Biblioteca local SQLite no destructiva (RF01–RF07, RF29):** guarda referencias a originales en disco (nunca altera los archivos fuente), valida firmas reales de archivo (JPEG, PNG, TIFF RGB 8/16 bits, DNG, NEF, CR2), evita duplicados por ruta normalizada, distingue nombres iguales en carpetas distintas, genera miniaturas orientadas en cola cancelable/reanudable, permite estrellas (0–5), favoritas, filtros combinables y revinculación con verificación de huella criptográfica.
- **Visor estilo Lightroom Classic (RF08–RF11):** escala real 100 % (1 píxel de imagen = 1 píxel físico ajustado a `devicePixelRatio`), zoom con rueda anclado al cursor, desplazamiento con `Espacio + arrastrar`, comparación temporal manteniendo `\` (o vista dividida) sin añadir pasos al historial, paneles colapsables a partir de `1280 × 720` y navegación completa por teclado.
- **Revelado RAW lineal, perfiles de cámara y gestión ICC (RF12–RF15):** conversión de RAW (29 formatos: DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2…), HEIC/HEIF/AVIF vía Windows WIC con lectura de perfiles ICC Display P3 (`IWICColorContext`), detección EXIF DCF `R03` (Adobe RGB 1998) y marcas HDR Gain Map hacia espacio de trabajo **RGB lineal flotante**; incluye selector de **Perfil de Cámara** para **Apple iPhone (Display P3 Natural / Vívido HDR / Apple Log)**, **Canon (Estándar / Retrato / Paisaje / C-Log)**, **Sony (ST / S-Cinetone / Retrato / S-Log3)**, **Nikon**, **Fujifilm (Classic Chrome / Velvia)** y **Android Display P3**, ejecutados en GPU VRAM y CPU con paridad exacta.
- **Máscaras locales y Estudio de Capas IA 100 % offline (F02):** redes neuronales locales sobre ONNX Runtime + DirectML GPU (`DETR-ResNet50-Panoptic` 200 clases, `MobileSAM` interactivo clic/recuadro con fusión multi-punto y `MODNet` para recorte fino de cabello) más máscaras paramétricas radiales/lineales/pincel/luminancia ancladas al espacio real de la fotografía (giran y se recortan en sincronía exacta con la imagen).
- **Arquitectura modular y mapa de navegación (RNF01–RNF12):**
  - Consulta [PROJECT_MAP.md](PROJECT_MAP.md) para ver el diagrama de arquitectura completo, el flujo de datos y el mapa archivo por archivo.
  - `crates/maralens-engine`: biblioteca pura en Rust (`decode`, `color`, `camera_profiles`, `geometry`, `masks`, `pipeline`, `gpu`, `ai_segmentation`, `catalog`, `export`, `security`).
  - `src-tauri`: caché LRU de dos niveles (`cache.rs`), transporte binario IPC (`commands.rs`) y lectura ICC de pantalla (`monitor.rs`).
  - Respaldo consistente de SQLite previo a migraciones (`RNF01`), purga segura de caché (`RNF02`), aceleración opcional `wgpu` WGSL con respaldo automático en CPU (`RNF06`), accesibilidad WCAG 2.2 AA (`RNF07–RNF08`), capacidades Tauri acotadas por ventana con validación canónica de rutas en Rust (`RNF10`) y diagnóstico local depurado sin datos personales (`RNF12`).

## Requisitos del entorno de desarrollo (Windows 11 x64)

1. **Git** y **Visual Studio Code** (extensiones `rust-analyzer` y `Tauri`).
2. **Visual Studio Build Tools 2022** con carga de trabajo *Desarrollo de escritorio con C++* (enlazador MSVC y Windows 11 SDK).
3. **WebView2 Runtime** (incluido en Windows 11).
4. **Rustup** con destino `x86_64-pc-windows-msvc` (fijado en `rust-toolchain.toml`).
5. **Node.js LTS** y **npm**.

> **Nota sobre Control Inteligente de Aplicaciones (Windows 11 Smart App Control):** si Windows 11 tiene activado *Control Inteligente de Aplicaciones* en modo de cumplimiento, el sistema bloqueará los binarios nativos sin firma generados localmente durante la compilación (`build_script_build.exe` de Cargo y el módulo nativo de Rollup, código `4551`). Para compilar en desarrollo local, el usuario puede desactivarlo en *Seguridad de Windows → Control de aplicaciones y navegador → Configuración de Control inteligente de aplicaciones*.

## Reproducción y compilación

```powershell
# 1. Instalar dependencias de frontend respetando package-lock.json
npm ci

# 2. Ejecutar pruebas unitarias y de aceptación del motor (CP01, CP04, CP05, CP06, CP07)
cargo test -p maralens-engine -- --nocapture

# 3. Ejecutar en modo desarrollo de escritorio
npm run tauri dev

# 4. Generar ejecutable de producción e instalador NSIS con WebView2 offlineInstaller (RNF13-RNF14)
npm run tauri build
```

Artefactos generados (workspace Cargo):
- Ejecutable de producción: `target/release/maralens.exe`
- Instalador NSIS sin conexión: `target/release/bundle/nsis/MaraLens_1.0.0_x64-setup.exe`

Para verificar las sumas SHA-256 de publicación (`RNF16`, registradas en `SHA256SUMS.txt`):

```powershell
Get-FileHash target\release\maralens.exe, target\release\bundle\nsis\*.exe -Algorithm SHA256
```

## Licencia y firma de código

- Código propio licenciado bajo **GPL-3.0-only** (ver [LICENSE](LICENSE)).
- Inventario de licencias de terceros disponible en [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- Las compilaciones locales de desarrollo no incluyen firma de código Authenticode; las publicaciones oficiales indicarán explícitamente el estado de firma en sus notas de versión.
