# Contribuir a MaraLens

¡Gracias por tu interés en contribuir a **MaraLens**! Este es un proyecto de **software libre y código abierto (`GPL-3.0-only`)**, abierto a mejoras de código, correcciones, traducciones y documentación.

## Antes de empezar

- Revisa el [**Mapa de Navegación y Arquitectura**](PROJECT_MAP.md) para ubicar rápidamente cada módulo y ver dónde realizar cambios.
- Consulta la [**Especificación y Matriz de Requisitos**](docs/REQUISITOS.md) y el documento original [**Lista_de_requerimientos.pdf**](Lista_de_requerimientos.pdf) para mantener alineadas las garantías de seguridad y diseño.

## Flujo de colaboración

1. Crea un *issue* describiendo el fallo o la propuesta de mejora. Para reportes de fallos, adjunta el archivo JSON generado desde **Preferencias → Exportar diagnóstico local** (el reporte omite rutas personales, fotografías y coordenadas GPS).
2. Haz *fork* del repositorio y crea una rama descriptiva (`feat/...`, `fix/...` o `docs/...`).
3. Mantén el motor (`crates/maralens-engine`) 100 % libre de dependencias de interfaz gráfica o Tauri para preservar las pruebas sin ventana y la portabilidad futura (`F01`).
4. Si modificas el pipeline de color o luz, mantén la paridad exacta entre CPU (`pipeline.rs`) y GPU WGSL (`gpu.rs`).
5. Verifica localmente antes de abrir tu *Pull Request*:

```powershell
npx tsc --noEmit
npm run build
cargo test --release --workspace -- --test-threads=1
```

6. Toda contribución de código propio se incorpora bajo la licencia libre **[GPL-3.0-only](LICENSE)**.
7. Si agregas una dependencia nueva (Rust, npm o modelo IA), actualiza [**THIRD_PARTY_LICENSES.md**](THIRD_PARTY_LICENSES.md) confirmando compatibilidad con `GPL-3.0-only`.

## Criterios que bloquean publicación

- Cualquier modificación, renombrado o pérdida de archivos fotográficos originales en disco (`RF29`).
- Corrupción del catálogo SQLite o fallos en la restauración de respaldo previo a migración (`RNF01`).
- Escritura fuera de carpetas autorizadas o sobrescritura de un archivo original al exportar (`RF35`, `RNF10`).
- Divergencia visual/numérica entre el motor GPU WGSL y el respaldo en CPU (`RNF06`).
