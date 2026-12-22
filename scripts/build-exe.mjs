// Compila MaraLens y deja el ejecutable listo para abrir en la carpeta principal del proyecto.
// Uso: npm run exe
import { spawnSync } from "node:child_process";
import { copyFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const release = join(root, "target", "release");

const build = spawnSync("npx tauri build --no-bundle", { cwd: root, stdio: "inherit", shell: true });
if (build.status !== 0) process.exit(build.status ?? 1);

try {
  copyFileSync(join(release, "maralens.exe"), join(root, "MaraLens.exe"));
  // La IA local usa esta versión de DirectML; tiene que estar junto al ejecutable.
  copyFileSync(join(root, "src-tauri", "resources", "DirectML.dll"), join(root, "DirectML.dll"));
} catch (err) {
  if (err.code !== "EBUSY" && err.code !== "EPERM") throw err;
  console.error("\nNo se pudo reemplazar MaraLens.exe: cierra MaraLens y vuelve a intentarlo.");
  process.exit(1);
}
console.log(`\nListo: haz doble clic en ${join(root, "MaraLens.exe")}`);
