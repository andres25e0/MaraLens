// Compila MaraLens y deja el resultado a la vista en la carpeta principal del proyecto.
//   npm run exe          MaraLens.exe, para abrirlo directamente
//   npm run instalador   además MaraLens-Instalador.exe, para instalarlo en cualquier equipo
import { spawnSync } from "node:child_process";
import { copyFileSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const release = join(root, "target", "release");
const withInstaller = process.argv.includes("--instalador");

const command = withInstaller ? "npx tauri build" : "npx tauri build --no-bundle";
const build = spawnSync(command, { cwd: root, stdio: "inherit", shell: true });
if (build.status !== 0) process.exit(build.status ?? 1);

try {
  copyFileSync(join(release, "maralens.exe"), join(root, "MaraLens.exe"));
  // La IA local usa esta versión de DirectML; tiene que estar junto al ejecutable.
  copyFileSync(join(root, "src-tauri", "resources", "DirectML.dll"), join(root, "DirectML.dll"));
  if (withInstaller) {
    const { version } = JSON.parse(readFileSync(join(root, "src-tauri", "tauri.conf.json"), "utf8"));
    // Nombre sin versión: así el enlace de descarga del README sirve para todas las versiones.
    copyFileSync(
      join(release, "bundle", "nsis", `MaraLens_${version}_x64-setup.exe`),
      join(root, "MaraLens-Instalador.exe"),
    );
  }
} catch (err) {
  if (err.code !== "EBUSY" && err.code !== "EPERM") throw err;
  console.error("\nNo se pudo reemplazar el ejecutable: cierra MaraLens y vuelve a intentarlo.");
  process.exit(1);
}
console.log(`\nListo: haz doble clic en ${join(root, withInstaller ? "MaraLens-Instalador.exe" : "MaraLens.exe")}`);
