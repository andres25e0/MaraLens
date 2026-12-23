# Guía de Uso — MaraLens v1.3

Bienvenido a **MaraLens**, un editor fotográfico no destructivo, 100 % local y de código abierto (`GPL-3.0`) para **Windows 11 x64**. Esta guía explica cómo instalarlo, organizar tu biblioteca, revelar tus fotografías con perfiles de cámara y máscaras con IA local, y exportar resultados seguros sin alterar jamás tus archivos originales.

---

## 1. Instalación y Requisitos

- **Sistema operativo:** Windows 11 (64 bits, `x86_64`).
- **Hardware recomendado:** CPU multinúcleo, 8–16 GB de RAM y GPU compatible con DirectX 12 / Vulkan (opcional: si se desactiva o no hay GPU compatible, MaraLens cambia automáticamente a procesamiento completo en CPU con resultados equivalentes).
- **Conexión a internet:** **No requerida.** Todo el revelado, el catálogo SQLite y los modelos de inteligencia artificial corren 100 % en tu equipo.

### Formas de ejecutar MaraLens
1. **Instalador (recomendado):** descarga [`MaraLens-Instalador.exe`](https://github.com/andres25e0/MaraLens/releases/latest/download/MaraLens-Instalador.exe) y ábrelo. Se instala solo, crea los accesos directos y abre la aplicación. No necesita internet ni permisos de administrador.
2. **Ejecutable directo:** si tienes el proyecto en tu equipo, haz doble clic en `MaraLens.exe`, en la carpeta principal. Si todavía no existe, créalo con `npm run exe`.
3. **Desde el código fuente:** sigue los pasos de compilación en el [README principal](../README.md#compilación-y-pruebas-desde-el-código-fuente).

> **Avisos de Windows:** MaraLens todavía no lleva firma digital. Si aparece «Windows protegió su PC», pulsa **Más información → Ejecutar de todas formas**. Si el *Control inteligente de aplicaciones* está activado y lo bloquea, puedes revisarlo en *Seguridad de Windows → Control de aplicaciones y navegador → Control inteligente de aplicaciones*.

---

## 2. Importar y Organizar tu Biblioteca (Sin Tocar Originales)

MaraLens funciona como un catálogo referenciado en SQLite: **nunca modifica, mueve ni borra tus fotografías originales en disco**.

1. Haz clic en **Importar** (o presiona `Ctrl+I`) o arrastra archivos/carpetas a la ventana.
2. Elige archivos individuales o una carpeta completa (con opción de incluir **subcarpetas**).
3. Formatos compatibles validados por firma real:
   - **RAW de cámara (29 formatos):** `DNG`, `CR2`, `CR3`, `NEF`, `ARW`, `RAF`, `ORF`, `RW2`, `PEF`, `SRW`, `3FR`, `IIQ` y más.
   - **Smartphones y gama amplia:** `HEIC`, `HEIF`, `AVIF` (Apple iPhone Display P3 / HDR Gain Map y Android Ultra HDR vía Windows WIC).
   - **Raster estándar y HDR:** `JPEG`, `PNG`, `TIFF` (8 y 16 bits), `WebP`, `BMP`, `EXR`, `HDR`.
4. **Clasificación rápida:**
   - Califica de `0` a `5` estrellas con las teclas numéricas `0`–`5`.
   - Marca o quita **Favorita** con `F` o `P`.
   - Combina filtros en el panel izquierdo: *Favoritas*, *Editadas*, *Sin vínculo*, estrellas mínimas, búsqueda por nombre y fecha.
5. **Revinculación segura:** si mueves una carpeta en Windows o desconectas una tarjeta SD, MaraLens marca las fotos como **Sin vínculo** sin perder tus ediciones; utiliza **Revincular** para localizar la nueva ruta verificando la huella criptográfica `SHA-256`.
6. **Quitar del catálogo:** elimina únicamente la referencia en la base de datos SQLite tras confirmar; tus archivos en disco quedan intactos.

---

## 3. Atajos de Teclado

| Atajo | Acción |
| --- | --- |
| `Ctrl + I` | Abrir diálogo de importación |
| `Ctrl + E` | Abrir diálogo de exportación |
| `G` | Ir al módulo **Biblioteca** (cuadrícula) |
| `D` | Ir al módulo **Revelar** (editor) |
| `←` / `→` | Fotografía anterior / siguiente *(en campos numéricos y sliders, modifican el valor sin cambiar de foto)* |
| `0` – `5` | Asignar calificación de estrellas (`0` quita estrellas) |
| `F` o `P` | Marcar o desmarcar como **Favorita** |
| `Z` | Alternar zoom **Ajustar** / **100 % real** (`1 px = 1 px` físico) |
| `Rueda del ratón` | Zoom progresivo anclado al cursor |
| `Espacio + arrastrar` | Desplazar (paneo) el lienzo con zoom |
| `\` *(mantener)* | Ver fotografía original (*Antes*) sin crear paso en el historial |
| `J` | Activar/desactivar avisos de recorte de luces y sombras en el visor |
| `W` | Activar/desactivar **Cuentagotas gris** de Balance de Blancos |
| `R` | Abrir/cerrar herramienta de **Recorte y rotación** |
| `M` | Abrir/cerrar **Estudio de Máscaras** |
| `B` | Abrir/cerrar **Eliminar objetos** |
| `Intro` *(en Borrar)* | Eliminar lo seleccionado |
| `O` *(en Máscaras)* | Mostrar/ocultar superposición roja de la máscara activa |
| `Ctrl + Z` / `Ctrl + Y` | Deshacer / Rehacer paso del historial |
| `F6` / `F7` / `F8` | Ocultar o mostrar Tira inferior (`F6`), Panel izquierdo (`F7`) y Panel derecho (`F8`) |
| `Supr` o `Alt + Retroceso` *(en un slider)* | Restablecer únicamente ese control a su valor neutro |
| `Shift + flechas` *(en un slider)* | Ajuste rápido (`×10` pasos) |
| `Escape` | Cerrar herramienta activa (recorte, cuentagotas, pincel, selección IA) o diálogo modal |

---

## 4. Módulo Revelar: Color, Perfiles de Cámara y Tono

El motor procesa todas las imágenes en **RGB lineal de 32 bits en coma flotante** con paridad exacta entre GPU (`wgpu`) y CPU (`Rayon`):

1. **Perfil de Cámara y Escala de Color:**
   - MaraLens detecta automáticamente el espacio de color real de entrada (perfiles ICC incrustados, **Apple Display P3** vía WIC, **Adobe RGB 1998** vía EXIF `R03`, Apple HDR Gain Map / Android Ultra HDR y cámara RAW).
   - Puedes elegir entre **17 perfiles de color** en el panel derecho:
     - *Automático (Cámara / Neutro)*
     - **Apple iPhone:** *Display P3 Natural*, *Vívido HDR*, *Apple Log*
     - **Canon:** *Estándar*, *Retrato*, *Paisaje*, *C-Log*
     - **Sony:** *ST (Estándar)*, *S-Cinetone*, *Retrato*, *S-Log3*
     - **Nikon:** *Estándar*, *Paisaje*
     - **Fujifilm:** *Classic Chrome*, *Velvia*
     - **Android:** *Display P3*
2. **Luz:** Exposición (`-5` a `+5 EV` en pasos de `0.1`), Contraste (pivote en gris medio `0.18`), Luces, Sombras, Blancos y Negros.
3. **Balance de Blancos:** Temperatura, Matiz y **Cuentagotas gris (`W`)** con rechazo automático de píxeles recortados/saturados.
4. **Color avanzado:**
   - Presencia: Claridad, Borrar neblina, Intensidad (Vibrancia) y Saturación.
   - **Mezclador HSL de 8 bandas** (Rojo, Naranja, Amarillo, Verde, Aguamarina, Azul, Púrpura, Magenta).
   - **Calibración primaria y escala de blancos:** ajuste fino de Blancos y canales Rojo, Verde y Azul.
   - **Gradación de color en 3 vías:** tintes independientes para Sombras, Medios tonos y Luces.
   - **Curvas de tonos:** curva general y canales individuales `R`, `G`, `B` con interpolación monótona *Fritsch-Carlson*.
5. **Geometría (`R`) y Detalle:**
   - Orientación EXIF automática, rotaciones de 90°, enderezado continuo sin bordes vacíos y recorte (`Libre`, `Original`, `1:1`, `4:3`, `16:9`).
   - Reducción de ruido y enfoque procesados por bloques con margen de halo sin costuras (recomendado inspeccionar al `100 %` con `Z`).
   - Botón **Restablecer geometría** independiente del color.

---

## 5. Estudio de Máscaras e Inteligencia Artificial 100 % Local (`M`)

Presiona `M` o abre la pestaña **Máscaras** en el panel derecho para editar zonas concretas de la fotografía:

- **Detección automática de capas (IA Local):**
  - **Descubrir capas:** busca en toda la foto y lista cada persona, animal, vehículo y objeto (reconoce más de 300 clases de cosas), además del cielo, la vegetación y la arquitectura. En fotos grandes también mira por zonas, para no pasar por alto lo pequeño.
  - **Persona:** combina la detección con `MODNet` para lograr un recorte limpio incluso en el cabello (protegido contra falsos positivos en mascotas o paisajes).
  - **Sujeto / Cielo:** segmentación en 1 clic sin salir de tu PC.
  - **Objeto:** haz clic o dibuja un recuadro sobre cualquier elemento específico y refina con puntos positivos/negativos. Un clic sobre una persona, un animal o un vehículo lo selecciona entero; si solo quieres una parte, como la camisa, enciérrala en un recuadro.
- **Máscaras paramétricas y de rango:** Degradado **Radial** (con manija interactiva de rotación), Degradado **Lineal**, **Pincel** manual, **Rango de Luminancia** y **Rango de Color**.
- **Anclaje geométrico real (*Photo-Space*):** todas las máscaras (incluidas IA, pincel, radiales y lineales) quedan fijadas a las coordenadas de la fotografía; si rotas, enderezas o recortas después, las máscaras giran y se ajustan en perfecta sincronía con la imagen.

---

## 6. Eliminar Objetos (`B`)

Presiona `B` o abre la pestaña **Borrar** en el panel derecho. Todo ocurre en tu computadora: no se envía ninguna foto a internet.

1. **Elige qué quitar.** Puedes combinar estas formas:
   - **Detección automática:** al abrir la pestaña, MaraLens busca personas, animales, vehículos y objetos. Primero muestra la lista y enseguida mira de cerca los más pequeños para afinar su contorno. Lo que lleva puesto una persona (gorra, lentes, zapatos) se selecciona junto con ella. Márcalos en la lista o haz clic sobre ellos en la foto.
   - **Clic o recuadro:** con la herramienta **Objeto**, haz clic en cualquier otra cosa o enciérrala en un recuadro. No hace falta que sea exacto: si rodea algo reconocido, se ajusta solo.
   - **A mano:** pinta la zona con el **Pincel** y corrige con el **Borrador**. Sirve para cables, manchas, basura o reflejos.
2. **Ajusta la selección**, que se ve en rojo. **Ampliar** y **Reducir** mueven su borde, y `Ctrl + Z` deshace el último cambio. Con **Incluir la sombra del objeto** se marca también su sombra.
3. **Pulsa «Eliminar lo seleccionado»** o la tecla `Intro`.

Consejos:

- Marca el objeto **completo, con su sombra**. Si queda un trozo fuera, el relleno intentará continuarlo.
- Si varios objetos se tapan entre sí, selecciónalos juntos y elimínalos de una vez.
- Si algo no quedó bien, vuelve a pintar encima y elimina otra vez.
- Funciona mejor sobre fondos como cielo, pasto, calle, agua o paredes. Un hueco enorme o un fondo con letras o rostros es más difícil.

En **Eliminados** puedes volver a mostrar cada objeto o restaurarlo cuando quieras, aunque hayas cerrado el programa. La primera eliminación después de abrir la aplicación tarda unos segundos más, mientras se carga el modelo.

---

## 7. Ajustes Preestablecidos, Lotes y Exportación Segura

- **Ajustes preestablecidos (Presets JSON):** guarda tu estilo desde el panel izquierdo y compártelo como archivo `.json` versionado (nunca incluye rutas locales ni GPS).
- **Sincronización por lotes:** selecciona varias fotos en Biblioteca o en la tira inferior (`Ctrl+clic` o `Shift+clic`), pulsa **Sincronizar…**, marca solo los grupos de ajustes que quieras copiar y revisa el resumen. Si cambias de opinión, un solo `Ctrl+Z` revierte todo el lote de forma atómica.
- **Exportación segura (`Ctrl+E`):**
  - Elige entre los perfiles listos para usar (**Web** JPEG `2048 px` sRGB sin GPS, **Archivo** TIFF 16-bit lossless, **Diseño** PNG 8-bit con alfa) o personaliza calidad, tamaño y perfil ICC.
  - Previsualiza los nombres de archivo resultantes: MaraLens resuelve colisiones automáticamente y **bloquea cualquier intento de sobrescribir un archivo original**.
  - Cada archivo se escribe primero a un temporal, se valida y luego se publica atómicamente. Puedes cancelar en cualquier momento conservando las fotos ya terminadas o reintentar solo las fallidas.

---

## 8. Preferencias, Rendimiento y Diagnóstico

Abre el icono de **Preferencias (⚙)** en la barra superior para:
- **Activar o desactivar la aceleración GPU (`wgpu`):** útil para comprobar paridad o trabajar en equipos sin soporte gráfico.
- **Consultar y purgar la caché de miniaturas:** libera espacio en disco en `%LOCALAPPDATA%\org.maralens.editor` sin tocar el catálogo ni tus fotos.
- **Exportar diagnóstico local:** genera un reporte `.json` sanitizado (sin nombres de usuario, rutas privadas, fotografías ni coordenadas GPS) para adjuntar al reportar un *issue*.
