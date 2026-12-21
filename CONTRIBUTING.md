# Contribuir a MaraLens

¡Gracias por tu interés en contribuir a **MaraLens**!

## Flujo de colaboración

1. Crea un *issue* describiendo el fallo o mejora (para fallos, adjunta el archivo JSON exportado desde **Preferencias → Exportar diagnóstico local**, que omite rutas personales, fotografías y coordenadas GPS).
2. Haz *fork* del repositorio y crea una rama descriptiva (`feat/...` o `fix/...`).
3. Mantén el motor (`crates/maralens-engine`) libre de dependencias de interfaz gráfica o Tauri para preservar las pruebas sin ventana y la portabilidad a ARM64.
4. Verifica antes de abrir tu *Pull Request*:
   - `cargo test --workspace`
   - `npx tsc --noEmit`
   - `npm run build`
5. Toda contribución de código propio se incorpora bajo la licencia **GPL-3.0-only**.
6. Si agregas una dependencia nueva (Rust o npm), actualiza [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) confirmando compatibilidad de licencia.

## Criterios que bloquean publicación

- Cualquier modificación o pérdida de archivos originales en disco.
- Corrupción del catálogo SQLite o fallos en la restauración de respaldo previo a migración.
- Escritura fuera de carpetas autorizadas o sobrescritura de un archivo original al exportar.
