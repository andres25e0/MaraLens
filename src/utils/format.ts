import type {
  AdjustmentGroup,
  CameraColorProfile,
  CameraMakeArchetype,
  CropAspectMode,
  CurvePoint,
  DetectedColorSpace,
} from "../types/maralens";

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(1)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

export function formatSigned(val: number, decimals = 0, suffix = ""): string {
  const fixed = val.toFixed(decimals);
  const prefix = val > 0 ? "+" : "";
  return `${prefix}${fixed}${suffix}`;
}

export function formatShortDate(iso: string | null): string {
  if (!iso) return "Sin fecha";
  // Supports EXIF "YYYY:MM:DD HH:MM:SS" or RFC3339 "YYYY-MM-DDTHH:MM:SSZ"
  const norm = iso.replace(/^(\d{4}):(\d{2}):(\d{2})/, "$1-$2-$3");
  return norm.slice(0, 10);
}

export const GROUP_LABELS: Record<AdjustmentGroup, string> = {
  color_profile: "Perfil de cámara y arquetipo de color (Canon / Sony / Apple / Fuji)",
  light: "Luz (Exposición, Contraste, Luces, Sombras, Blancos, Negros)",
  white_balance: "Balance de blancos (Temperatura y Matiz)",
  color: "Color (Intensidad y Saturación)",
  presence: "Presencia (Claridad y Borrar neblina)",
  hsl: "Mezclador de color / HSL (8 rangos de color)",
  calibration: "Escala de Blancos y Canales RGB (Calibración)",
  color_grading: "Gradación de color (Sombras, Medios tonos, Luces)",
  curves: "Curva de tonos (RGB y canales)",
  detail: "Detalle (Reducción de ruido y Enfoque)",
  geometry: "Recorte y geometría (Recorte, Rotación y Enderezado)",
  masks: "Máscaras locales (Radial, Lineal, Pincel, Sujeto/Objeto)",
};

export const COLOR_SPACE_LABELS: Record<DetectedColorSpace, string> = {
  srgb: "sRGB",
  display_p3: "Display P3 (Gama Amplia)",
  adobe_rgb: "Adobe RGB (1998)",
  pro_photo_rgb: "ProPhoto RGB",
  rec2020: "Rec. 2020",
  camera_raw_linear: "RAW Lineal (Sensor)",
  hdr_linear: "HDR Lineal (32-bit)",
};

export const CAMERA_ARCHETYPE_LABELS: Record<CameraMakeArchetype, string> = {
  apple: "Apple iPhone / iPad",
  canon: "Canon EOS",
  sony: "Sony Alpha",
  nikon: "Nikon",
  fujifilm: "Fujifilm",
  samsung: "Samsung Galaxy",
  google_pixel: "Google Pixel",
  leica: "Leica",
  panasonic: "Panasonic Lumix",
  olympus: "OM System / Olympus",
  generic: "Estándar",
};

export const CAMERA_PROFILE_GROUPS: Array<{
  group: string;
  options: Array<{ value: CameraColorProfile; label: string }>;
}> = [
  {
    group: "Base",
    options: [
      { value: "neutral", label: "Neutro (Lineal puro)" },
      { value: "auto", label: "Automático (Detección de cámara / teléfono)" },
    ],
  },
  {
    group: "Apple iPhone / iPad",
    options: [
      { value: "apple_display_p3_natural", label: "Apple iPhone — Natural (Display P3)" },
      { value: "apple_vivid_hdr", label: "Apple iPhone — Vívido HDR" },
      { value: "apple_log", label: "Apple Log — Conversión Estándar" },
    ],
  },
  {
    group: "Canon EOS",
    options: [
      { value: "canon_standard", label: "Canon — Estándar (Picture Style)" },
      { value: "canon_portrait", label: "Canon — Retrato (Piel cálida)" },
      { value: "canon_landscape", label: "Canon — Paisaje (Cielo y follaje)" },
      { value: "canon_c_log", label: "Canon — C-Log a Estándar" },
    ],
  },
  {
    group: "Sony Alpha / Cinema",
    options: [
      { value: "sony_standard", label: "Sony — Creativo Estándar (ST)" },
      { value: "sony_s_cinetone", label: "Sony — S-Cinetone (Cine)" },
      { value: "sony_portrait", label: "Sony — Retrato (PT)" },
      { value: "sony_s_log3", label: "Sony — S-Log3 a Estándar" },
    ],
  },
  {
    group: "Nikon / Fujifilm / Android",
    options: [
      { value: "nikon_standard", label: "Nikon — Estándar (Picture Control)" },
      { value: "fujifilm_classic_chrome", label: "Fujifilm — Classic Chrome" },
      { value: "fujifilm_velvia", label: "Fujifilm — Velvia (Vívido)" },
      { value: "android_display_p3", label: "Android — Display P3 / Ultra HDR" },
    ],
  },
];

export const CAMERA_PROFILE_LABELS: Record<CameraColorProfile, string> =
  CAMERA_PROFILE_GROUPS.reduce((acc, g) => {
    for (const o of g.options) acc[o.value] = o.label;
    return acc;
  }, {} as Record<CameraColorProfile, string>);

export const ASPECT_LABELS: Record<CropAspectMode, string> = {
  free: "Libre",
  original: "Original",
  ratio1x1: "1:1",
  ratio4x3: "4:3",
  ratio16x9: "16:9",
};

export function targetAspectRatio(
  mode: CropAspectMode,
  portrait: boolean,
  imageW: number,
  imageH: number
): number | null {
  if (mode === "free") return null;
  let base: number;
  switch (mode) {
    case "original":
      base = imageW > 0 && imageH > 0 ? imageW / imageH : 1.5;
      break;
    case "ratio1x1":
      base = 1.0;
      break;
    case "ratio4x3":
      base = 4 / 3;
      break;
    case "ratio16x9":
      base = 16 / 9;
      break;
  }
  if (mode === "ratio1x1") return 1.0;
  return portrait ? 1 / base : base;
}

/**
 * Matches the Rust `CurveLut` Monotone Cubic Fritsch-Carlson Hermite interpolator
 * for smooth SVG rendering in the ToneCurveEditor (RF22, RF23).
 */
export function evaluateCurveSpline(points: CurvePoint[], samples = 128): CurvePoint[] {
  const pts = [...points].sort((a, b) => a.x - b.x);
  const n = pts.length;
  if (n < 2) {
    return [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ];
  }

  const h: number[] = [];
  const delta: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const hi = Math.max(pts[i + 1].x - pts[i].x, 1e-6);
    h.push(hi);
    delta.push((pts[i + 1].y - pts[i].y) / hi);
  }

  const m = new Array<number>(n).fill(0);
  if (n === 2) {
    m[0] = delta[0];
    m[1] = delta[0];
  } else {
    m[0] = delta[0];
    m[n - 1] = delta[n - 2];
    for (let i = 1; i < n - 1; i++) {
      if (delta[i - 1] * delta[i] <= 0) {
        m[i] = 0;
      } else {
        const w1 = 2 * h[i] + h[i - 1];
        const w2 = h[i] + 2 * h[i - 1];
        m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
      }
    }
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(delta[i]) < 1e-12) {
        m[i] = 0;
        m[i + 1] = 0;
      } else {
        const a = m[i] / delta[i];
        const b = m[i + 1] / delta[i];
        const s = a * a + b * b;
        if (s > 9) {
          const tau = 3 / Math.sqrt(s);
          m[i] = tau * a * delta[i];
          m[i + 1] = tau * b * delta[i];
        }
      }
    }
  }

  const out: CurvePoint[] = [];
  for (let i = 0; i <= samples; i++) {
    const x = i / samples;
    let y: number;
    if (x <= pts[0].x) {
      y = pts[0].y;
    } else if (x >= pts[n - 1].x) {
      y = pts[n - 1].y;
    } else {
      let seg = 0;
      for (let j = 0; j < n - 1; j++) {
        if (x >= pts[j].x && x <= pts[j + 1].x) {
          seg = j;
          break;
        }
      }
      const t = (x - pts[seg].x) / h[seg];
      const t2 = t * t;
      const t3 = t2 * t;
      y =
        (2 * t3 - 3 * t2 + 1) * pts[seg].y +
        (t3 - 2 * t2 + t) * h[seg] * m[seg] +
        (-2 * t3 + 3 * t2) * pts[seg + 1].y +
        (t3 - t2) * h[seg] * m[seg + 1];
    }
    out.push({ x, y: Math.max(0, Math.min(1, y)) });
  }
  return out;
}
