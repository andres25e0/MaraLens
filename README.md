# MaraLens

<p align="center">
  <a href="https://github.com/andres25e0/MaraLens/releases/latest/download/MaraLens-Instalador.exe"><img src="docs/assets/boton-descargar.svg" alt="Descargar MaraLens para Windows" width="400"></a>
</p>

<p align="center">
  <a href="#descargar-e-instalar">Cómo se instala</a> · <a href="https://github.com/andres25e0/MaraLens/releases">Novedades y versiones anteriores</a>
</p>

[![Licencia: GPL-3.0](https://img.shields.io/badge/Licencia-GPL--3.0--only-blue.svg)](LICENSE)
[![Plataforma: Windows 11 x64](https://img.shields.io/badge/Plataforma-Windows%2011%20x64-0078D6.svg)](#compilación-y-pruebas-desde-el-código-fuente)
[![Lenguaje principal](https://img.shields.io/github/languages/top/andres25e0/MaraLens?logo=rust&color=dea584)](https://github.com/andres25e0/MaraLens)
[![Lenguajes](https://img.shields.io/github/languages/count/andres25e0/MaraLens?label=lenguajes)](https://github.com/andres25e0/MaraLens)
[![Stack: Rust + Tauri 2 + React](https://img.shields.io/badge/Stack-Rust%20%7C%20Tauri%202%20%7C%20React-orange.svg)](PROJECT_MAP.md)
[![100 % Local y Offline](https://img.shields.io/badge/Privacidad-100%25%20Local%20y%20Offline-2ea44f.svg)](docs/REQUISITOS.md)

**MaraLens** es un editor fotográfico no destructivo de **código abierto y software libre** para **Windows 11 x64**, desarrollado con **Rust**, **Tauri 2** y **React + TypeScript**, con una interfaz de cuarto oscuro inspirada en **Adobe Lightroom Classic**.

Todo el flujo funciona **100 % en local**: sin cuenta, sin conexión a internet, sin suscripción, sin marca de agua y con telemetría desactivada por defecto.

---

## Descargar e instalar

1. Descarga [`MaraLens-Instalador.exe`](https://github.com/andres25e0/MaraLens/releases/latest/download/MaraLens-Instalador.exe) y ábrelo.
2. Se instala solo, crea los accesos directos en el escritorio y en el menú Inicio, y abre la aplicación.

No pide permisos de administrador ni necesita internet: incluye los modelos de IA y todo lo demás. Para actualizar, abre el instalador nuevo; tu catálogo se conserva. Para quitarlo, ve a *Configuración → Aplicaciones → Aplicaciones instaladas*.

> **Si Windows muestra «Windows protegió su PC»:** pulsa **Más información → Ejecutar de todas formas**. Aparece porque el instalador todavía no lleva firma digital. Si el *Control inteligente de aplicaciones* está activado, Windows puede bloquearlo sin ofrecer esa opción.

---

## Documentación del Proyecto

| Documento | Descripción |
| --- | --- |
| [**Documento técnico (PDF)**](Documento_Tecnico_MaraLens.pdf) · [Word](Documento_Tecnico_MaraLens.docx) | Explicación completa en formato APA 7: requisitos, normativas, casos de uso, arquitectura, color, IA, pruebas y limitaciones (67 páginas). |
| [**Lista de Requerimientos (PDF original)**](Lista_de_requerimientos.pdf) | Especificación técnica y funcional original completa (20 páginas, v1.0). |
| [**Especificación y Matriz de Requisitos**](docs/REQUISITOS.md) | Versión legible en Markdown con trazabilidad completa (`RF01–RF38`, `RNF01–RNF16`, `CP01–CP09`, `F01–F02`) y mapa de pruebas. |
| [**Guía de Uso**](docs/GUIA_DE_USO.md) | Manual paso a paso: instalación, importación, atajos de teclado, perfiles de cámara, máscaras IA y exportación segura. |
| [**Mapa de Navegación y Arquitectura**](PROJECT_MAP.md) | Diagramas Mermaid, flujo lineal de color y guía archivo por archivo para desarrolladores. |
| [**Guía de Contribución**](CONTRIBUTING.md) | Flujo para reportar fallos, abrir *Pull Requests* y criterios de calidad. |
| [**Licencia Libre (GPL-3.0)**](LICENSE) | Texto oficial completo de la *GNU General Public License v3.0*. |
| [**Licencias de Terceros**](THIRD_PARTY_LICENSES.md) | Inventario transparente de crates Rust, paquetes npm y modelos ONNX locales. |
| [**Sumas de Integridad (`SHA256SUMS.txt`)**](SHA256SUMS.txt) | Huellas criptográficas SHA-256 de los binarios de publicación. |

---

## Características Principales (v1.3)

- **Detección mucho más completa (novedad de la 1.3):** reconoce 365 clases de cosas, mira las fotos grandes también por zonas para no perder lo pequeño y recorta mejor cada silueta. Un clic sobre una persona, un animal o un vehículo lo selecciona entero. Todo sigue funcionando sin internet.
- **Colores fieles (corregido en la 1.3.1):** las fotos con perfil de color incrustado se ven y se exportan con sus colores exactos, y las copias en Display P3 y Adobe RGB salen con el tono correcto. Se comprueba con valores calculados fuera del programa.
- **Eliminar objetos con IA:** la aplicación encuentra sola personas, vehículos, animales y cosas; haz clic en lo que sobra o píntalo a mano, y **LaMa**, una red de código abierto que viene incluida, rellena el hueco. Incluye la sombra del objeto, conserva el grano y la textura a resolución completa y se puede deshacer siempre: tu foto original no se toca.
- **Biblioteca local SQLite no destructiva (`RF01–RF07`, `RF29`):** guarda únicamente referencias en disco sin modificar jamás los originales; valida firmas reales de archivo, deduplica por ruta normalizada, genera miniaturas orientadas en cola cancelable/reanudable, soporta estrellas (`0–5`), favoritas, filtros combinables y revinculación con verificación `SHA-256`.
- **Visor estilo Lightroom Classic (`RF08–RF11`):** escala real `100 %` (`1 px = 1 px` físico ajustado a DPI), zoom con rueda anclado al cursor, desplazamiento con `Espacio + arrastrar`, comparación temporal manteniendo `\` (o vista dividida) sin ensuciar el historial, paneles colapsables desde `1280 × 720` y navegación completa por teclado.
- **Revelado RAW lineal, gestión ICC y 17 Perfiles de Cámara (`RF12–RF15`, `RF21`):**
  - Compatible con **29 formatos RAW** (`DNG`, `CR2`, `CR3`, `NEF`, `ARW`, `RAF`, `ORF`, `RW2`…), **HEIC/HEIF/AVIF** vía Windows WIC con lectura de perfiles ICC **Display P3** (`IWICColorContext`), detección EXIF DCF `R03` (**Adobe RGB 1998**), Apple HDR Gain Map / Android Ultra HDR, `JPEG`, `PNG`, `TIFF` 8/16-bit, `WebP`, `EXR` y `HDR`.
  - Perfiles con paridad CPU/GPU para **Apple iPhone** (*Display P3 Natural*, *Vívido HDR*, *Apple Log*), **Canon** (*Estándar*, *Retrato*, *Paisaje*, *C-Log*), **Sony** (*ST*, *S-Cinetone*, *Retrato*, *S-Log3*), **Nikon**, **Fujifilm** (*Classic Chrome*, *Velvia*) y **Android Display P3**.
- **Suite de color, curvas y detalle (`RF16–RF28`):** exposición en pasos de `0.1 EV`, contraste con pivote lineal `0.18`, luces/sombras/blancos/negros, balance de blancos con cuentagotas gris, **mezclador HSL de 8 bandas**, **calibración primaria RGB y escala de blancos**, **gradación en 3 vías**, curvas `RGB` *Fritsch-Carlson*, recorte, enderezado sin esquinas vacías y reducción de ruido/enfoque por bloques sin costuras.
- **Máscaras locales e Inteligencia Artificial 100 % offline (`F02`):** inferencia local con ONNX Runtime + DirectML GPU/CPU (`D-FINE` reconoce 365 clases de cosas, `EoMT` separa cielo, vegetación y arquitectura, `SAM 2.1` recorta cada silueta y lo que señales con un clic o un recuadro, y `MODNet` afina el cabello) más máscaras radiales, lineales, pincel, luminancia y color fijadas al espacio de la foto (*photo-space*: giran y se recortan en sincronía exacta con la imagen).
- **Historial, lotes atómicos y exportación segura (`RF30–RF38`):** deshacer/rehacer persistente en SQLite, presets JSON versionados, sincronización en lote con reversión atómica en 1 paso y exportación atómica (temporal → validación → publicación) en **Web** (JPEG sRGB sin GPS), **Archivo** (TIFF 16-bit) y **Diseño** (PNG 8-bit) sin sobrescribir jamás originales.
- **Rendimiento, accesibilidad y privacidad (`RNF01–RNF16`):** Compute Shader WGSL residente en VRAM (`wgpu`) con respaldo completo en CPU, caché LRU de dos niveles, accesibilidad WCAG 2.2 AA, capacidades Tauri mínimas con validación canónica de rutas en Rust y diagnóstico local sanitizado.

---

## Arquitectura del Proyecto

```text
MaraLens/
├── crates/maralens-engine/   # Motor puro en Rust sin UI (RAW, color, GPU WGSL, IA ONNX, SQLite, exportación)
├── src-tauri/                # Backend Tauri 2 Windows (IPC binario, caché LRU 2 niveles, ICC monitor, modelos ONNX)
├── src/                      # Interfaz React 19 + TypeScript + Vite (estilo Lightroom Classic)
├── scripts/                  # Utilidades de compilación (build-exe.mjs)
├── docs/                     # Documentación legible en Markdown (REQUISITOS.md, GUIA_DE_USO.md)
├── Documento_Tecnico_MaraLens.pdf   # Documento técnico en formato APA 7 (también en .docx)
├── Lista_de_requerimientos.pdf
├── PROJECT_MAP.md            # Diagramas de arquitectura y mapa detallado archivo por archivo
├── LICENSE                   # GNU General Public License v3.0 completa
└── THIRD_PARTY_LICENSES.md   # Licencias de dependencias y modelos IA
```

Para explorar la arquitectura en detalle y localizar rápidamente cada módulo, consulta [**PROJECT_MAP.md**](PROJECT_MAP.md).

---

## Compilación y Pruebas desde el Código Fuente

### Requisitos en Windows 11 x64
1. **Git** y **Visual Studio Code** (recomendado: extensiones `rust-analyzer` y `Tauri`).
2. **Visual Studio Build Tools 2022** con la carga de trabajo *Desarrollo de escritorio con C++* (MSVC + Windows 11 SDK).
3. **WebView2 Runtime** (incluido en Windows 11).
4. **Rustup** con destino `x86_64-pc-windows-msvc` (fijado en `rust-toolchain.toml`).
5. **Node.js LTS** y **npm**.

> **Nota sobre Control Inteligente de Aplicaciones (Windows 11 Smart App Control):** si está activado en modo de cumplimiento, Windows puede bloquear binarios nativos sin firma generados localmente durante la compilación (código `4551`). Para compilar en local, revisa *Seguridad de Windows → Control de aplicaciones y navegador → Control inteligente de aplicaciones*.

### Comandos

```powershell
# 1. Instalar dependencias de frontend respetando package-lock.json
npm ci

# 2. Verificar tipos y compilación de la interfaz (TypeScript + Vite)
npm run build

# 3. Ejecutar la suite completa de pruebas en release (motor, CP01–CP08, IA ONNX, color y paridad GPU)
cargo test --release --workspace -- --nocapture --test-threads=1

# 4. Ejecutar en modo desarrollo de escritorio
npm run tauri dev

# 5. Compilar y dejar MaraLens.exe en la carpeta principal, listo para abrir con doble clic
npm run exe

# 6. Compilar también el instalador de un clic, MaraLens-Instalador.exe (RNF13–RNF14)
npm run instalador
```

Artefactos generados:
- **Ejecutable para abrir directamente: `MaraLens.exe`**, en la carpeta principal del proyecto (junto a su `DirectML.dll`; no los separes ni los saques de la carpeta, porque la IA local usa los modelos de `src-tauri/resources/models/`).
- Ejecutable de producción original: `target/release/maralens.exe`
- **Instalador sin conexión: `MaraLens-Instalador.exe`**, en la carpeta principal del proyecto. Se instala al abrirlo; para instalarlo sin ventanas, añade `/S`.

Los ejecutables no se guardan en Git: cada persona los genera con los comandos anteriores.

Para hacer pruebas sin tocar tu catálogo real, define la variable de entorno `MARALENS_DATA_DIR` con otra carpeta antes de abrir la aplicación. La prueba de IA con fotografías reales es opcional y usa la carpeta indicada en `MARALENS_AI_BENCH_DIR`.

Verificación de integridad `SHA-256` ([`SHA256SUMS.txt`](SHA256SUMS.txt)):

```powershell
Get-FileHash MaraLens.exe, MaraLens-Instalador.exe -Algorithm SHA256
```

---

## Licencia Libre y de Código Abierto

**MaraLens** es **software libre y de código abierto**, publicado bajo la licencia **[GNU General Public License v3.0 (`GPL-3.0-only`)](LICENSE)**.

Esto garantiza a cualquier persona las cuatro libertades esenciales del software libre:
1. **Usar** el programa libremente con cualquier propósito (personal, educativo o comercial), sin registros ni suscripciones.
2. **Estudiar** cómo funciona leyendo todo su código fuente.
3. **Modificar** el programa para adaptarlo a tus necesidades.
4. **Redistribuir** copias originales o modificadas, manteniendo siempre la misma licencia libre `GPL-3.0` y el acceso al código fuente.

- Consulta el texto legal completo en [**LICENSE**](LICENSE).
- Consulta las licencias compatibles de bibliotecas y modelos IA empaquetados en [**THIRD_PARTY_LICENSES.md**](THIRD_PARTY_LICENSES.md).
- Las compilaciones locales de desarrollo no incluyen firma de código Authenticode; las publicaciones oficiales indicarán explícitamente el estado de firma en sus notas de versión.
