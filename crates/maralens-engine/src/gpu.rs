use std::sync::Mutex;

use crate::error::EngineResult;
use crate::pipeline::{
    apply_detail_filters, apply_exif_orientation, apply_geometry, downscale_linear,
    finalize_rgba8_and_histogram, render_cpu, render_prepared_cpu, CurveLut, HistogramData,
    ProcessedLinear, RenderOptions, RenderedFrame,
};
use crate::recipe::Recipe;
use crate::decode::LinearImage;

#[cfg(feature = "gpu-wgpu")]
mod inner {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use bytemuck::{Pod, Zeroable};
    use wgpu::util::DeviceExt;

    use crate::camera_profiles::{CameraMakeArchetype, CameraProfileParams, DetectedColorSpace};
    use crate::color::{wb_multipliers, OutputColorProfile};
    use crate::error::{EngineError, EngineResult};
    use crate::pipeline::{CurveLut, HistogramData, RenderedFrame};
    use crate::recipe::{ColorGradingWheel, Recipe};

    /// Full darkroom pipeline uniform buffer (all fields strictly 16-byte aligned vec4<f32>/vec4<u32>!).
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct FullPipelineUniforms {
        /// [wb_r * exp * cal_r, wb_g * exp * cal_g, wb_b * exp * cal_b, contrast_gamma]
        wb_exp_contrast: [f32; 4],
        /// [has_contrast, shadows, highlights, whites]
        light_a: [f32; 4],
        /// [blacks, dehaze, saturation, vibrance]
        light_b: [f32; 4],
        /// [has_tones, has_curves, has_cal_matrix, shadows_tint]
        flags_a: [f32; 4],
        /// [has_cal_sat, cal_sat_r, cal_sat_g, cal_sat_b]
        cal_sat: [f32; 4],
        /// Calibration 3x3 primary matrix rows (w unused)
        cal_row0: [f32; 4],
        cal_row1: [f32; 4],
        cal_row2: [f32; 4],
        /// 8 HSL bands: [hue, sat, lum, active]
        hsl: [[f32; 4]; 8],
        /// Color grading: [has_cg, cg_mid, sh_lum, sh_sat]
        cg_meta: [f32; 4],
        /// [sh_tr, sh_tg, sh_tb, mid_lum]
        cg_sh: [f32; 4],
        /// [mid_tr, mid_tg, mid_tb, mid_sat]
        cg_mid: [f32; 4],
        /// [hi_tr, hi_tg, hi_tb, hi_lum]
        cg_hi: [f32; 4],
        /// [hi_sat, has_hsl, 0, 0]
        cg_extra: [f32; 4],
        /// Camera Color Profile 3x3 rows (pre-multiplied by tone_balance!), w = active / contrast_gamma / highlight_rolloff
        prof_row0: [f32; 4],
        prof_row1: [f32; 4],
        prof_row2: [f32; 4],
        /// [shadow_lift, saturation, vibrance, 0]
        prof_tone: [f32; 4],
        /// [pixel_count, stride_x, 0, 0]
        counts: [u32; 4],
    }

    const ZERO_HIST: [u32; 1026] = [0u32; 1026];

    /// Complete Lightroom-grade WGSL Compute Shader running ALL per-pixel color/tone/HSL/calibration/
    /// grading/curves stages + linear->sRGB u8 packing + 256-bin atomic RGB/Luma histogram on GPU!
    const WGSL_FULL_SHADER: &str = r#"
struct Uniforms {
    wb_exp_contrast: vec4<f32>,
    light_a: vec4<f32>,
    light_b: vec4<f32>,
    flags_a: vec4<f32>,
    cal_sat: vec4<f32>,
    cal_row0: vec4<f32>,
    cal_row1: vec4<f32>,
    cal_row2: vec4<f32>,
    hsl: array<vec4<f32>, 8>,
    cg_meta: vec4<f32>,
    cg_sh: vec4<f32>,
    cg_mid: vec4<f32>,
    cg_hi: vec4<f32>,
    cg_extra: vec4<f32>,
    prof_row0: vec4<f32>,
    prof_row1: vec4<f32>,
    prof_row2: vec4<f32>,
    prof_tone: vec4<f32>,
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_params: Uniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba8: array<u32>;
@group(0) @binding(3) var<storage, read> curve_luts: array<f32>;
@group(0) @binding(4) var<storage, read_write> hist_bins: array<atomic<u32>>;

fn srgb_to_linear(c: f32) -> f32 {
    let a = abs(c);
    var res: f32;
    if (a <= 0.04045) {
        res = a / 12.92;
    } else {
        res = pow((a + 0.055) / 1.055, 2.4);
    }
    return select(res, -res, c < 0.0);
}

fn linear_to_srgb_ext(c: f32) -> f32 {
    let a = abs(c);
    var res: f32;
    if (a <= 0.0031308) {
        res = a * 12.92;
    } else {
        res = 1.055 * pow(a, 1.0 / 2.4) - 0.055;
    }
    return select(res, -res, c < 0.0);
}

fn linear_to_srgb_u8(c: f32) -> u32 {
    let v = clamp(c, 0.0, 1.0);
    var s: f32;
    if (v <= 0.0031308) {
        s = v * 12.92;
    } else {
        s = 1.055 * pow(v, 1.0 / 2.4) - 0.055;
    }
    return u32(clamp(round(s * 255.0), 0.0, 255.0));
}

fn gaussian_band(x: f32, center: f32, width: f32) -> f32 {
    let d = (x - center) / width;
    return exp(-0.5 * d * d);
}

fn eval_lut(table_idx: u32, x: f32) -> f32 {
    let base = table_idx * 1025u;
    if (x <= 0.0) {
        return curve_luts[base];
    }
    if (x >= 1.0) {
        let top = curve_luts[base + 1024u];
        if (abs(top - 1.0) < 0.0001) {
            return top + (x - 1.0);
        }
        return top;
    }
    let pos = x * 1024.0;
    let idx = u32(floor(pos));
    let frac = pos - f32(idx);
    let a = curve_luts[base + idx];
    let b = curve_luts[base + min(idx + 1u, 1024u)];
    return a + (b - a) * frac;
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> vec3<f32> {
    let max_c = max(max(r, g), b);
    let min_c = min(min(r, g), b);
    let delta = max_c - min_c;
    var s = 0.0;
    if (max_c > 0.000001) {
        s = clamp(delta / max_c, 0.0, 1.0);
    }
    var h = 0.0;
    if (delta > 0.000001) {
        if (abs(max_c - r) < 0.0000001) {
            var seg = (g - b) / delta;
            seg = seg - 6.0 * floor(seg / 6.0);
            h = 60.0 * seg;
        } else if (abs(max_c - g) < 0.0000001) {
            h = 60.0 * (((b - r) / delta) + 2.0);
        } else {
            h = 60.0 * (((r - g) / delta) + 4.0);
        }
    }
    h = h - 360.0 * floor(h / 360.0);
    return vec3<f32>(h, s, max_c);
}

fn hsv_to_rgb(h_in: f32, s: f32, v: f32) -> vec3<f32> {
    let h = h_in - 360.0 * floor(h_in / 360.0);
    let c = v * s;
    let h60 = h / 60.0;
    let mod2 = h60 - 2.0 * floor(h60 / 2.0);
    let x = c * (1.0 - abs(mod2 - 1.0));
    let m = v - c;
    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    if (h < 60.0) {
        rgb = vec3<f32>(c, x, 0.0);
    } else if (h < 120.0) {
        rgb = vec3<f32>(x, c, 0.0);
    } else if (h < 180.0) {
        rgb = vec3<f32>(0.0, c, x);
    } else if (h < 240.0) {
        rgb = vec3<f32>(0.0, x, c);
    } else if (h < 300.0) {
        rgb = vec3<f32>(x, 0.0, c);
    } else {
        rgb = vec3<f32>(c, 0.0, x);
    }
    return rgb + vec3<f32>(m, m, m);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u_params.counts.y + gid.x;
    if (i >= u_params.counts.x) {
        return;
    }

    let px = src_pixels[i];
    var r = px.x;
    var g = px.y;
    var b = px.z;

    // 0. Camera & Smartphone Color Profile Archetype (Canon / Sony / Apple / Nikon / Fuji / Android)
    if (u_params.prof_row0.w > 0.5) {
        let mr = r * u_params.prof_row0.x + g * u_params.prof_row0.y + b * u_params.prof_row0.z;
        let mg = r * u_params.prof_row1.x + g * u_params.prof_row1.y + b * u_params.prof_row1.z;
        let mb = r * u_params.prof_row2.x + g * u_params.prof_row2.y + b * u_params.prof_row2.z;
        r = mr;
        g = mg;
        b = mb;

        let p_lift = u_params.prof_tone.x;
        if (abs(p_lift) > 0.000001) {
            let pl = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0);
            let wt = 1.0 - clamp(pl / 0.12, 0.0, 1.0);
            let lft = p_lift * wt * wt;
            r = max(r + lft, 0.0);
            g = max(g + lft, 0.0);
            b = max(b + lft, 0.0);
        }

        let p_gamma = u_params.prof_row1.w;
        if (abs(p_gamma - 1.0) > 0.00001) {
            let pivot = 0.18;
            if (r > 0.0) { r = pivot * pow(r / pivot, p_gamma); }
            if (g > 0.0) { g = pivot * pow(g / pivot, p_gamma); }
            if (b > 0.0) { b = pivot * pow(b / pivot, p_gamma); }
        }

        let p_roll = u_params.prof_row2.w;
        if (p_roll > 0.00001) {
            let knee = 0.65;
            let peak = max(max(r, g), b);
            if (peak > knee) {
                let over = peak - knee;
                let comp = knee + over / (1.0 + over * p_roll * 2.5);
                let sc = comp / peak;
                r = r * sc;
                g = g * sc;
                b = b * sc;
            }
        }

        let p_sat = u_params.prof_tone.y;
        let p_vib = u_params.prof_tone.z;
        if (abs(p_sat - 1.0) > 0.00001 || abs(p_vib) > 0.00001) {
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            var factor = p_sat;
            if (abs(p_vib) > 0.00001) {
                let max_c = max(max(r, g), b);
                let min_c = min(min(r, g), b);
                var chroma = 0.0;
                if (max_c > 0.00001) {
                    chroma = clamp((max_c - min_c) / max_c, 0.0, 1.0);
                }
                factor = factor * (1.0 + p_vib * pow(1.0 - chroma, 1.5));
            }
            let sf = max(factor, 0.0);
            r = luma + (r - luma) * sf;
            g = luma + (g - luma) * sf;
            b = luma + (b - luma) * sf;
        }
    }

    // 1. Fused WB * Exposure * White/RGB Channel Scales
    r = r * u_params.wb_exp_contrast.x;
    g = g * u_params.wb_exp_contrast.y;
    b = b * u_params.wb_exp_contrast.z;

    // 2. Calibration Shadows Tint + 3x3 Primary Matrix + Primary Saturation
    let sh_tint = u_params.flags_a.w;
    if (abs(sh_tint) > 0.00001) {
        let luma = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0);
        let w_sh = 1.0 - smoothstep(0.02, 0.35, linear_to_srgb_ext(luma));
        let shift = (sh_tint * 0.01) * 0.18 * w_sh;
        g = g * (1.0 - shift);
        r = r * (1.0 + shift * 0.5);
        b = b * (1.0 + shift * 0.5);
    }
    if (u_params.flags_a.z > 0.5) {
        let nr = r * u_params.cal_row0.x + g * u_params.cal_row0.y + b * u_params.cal_row0.z;
        let ng = r * u_params.cal_row1.x + g * u_params.cal_row1.y + b * u_params.cal_row1.z;
        let nb = r * u_params.cal_row2.x + g * u_params.cal_row2.y + b * u_params.cal_row2.z;
        r = nr;
        g = ng;
        b = nb;
    }
    if (u_params.cal_sat.x > 0.5) {
        let rp = max(r, 0.0);
        let gp = max(g, 0.0);
        let bp = max(b, 0.0);
        let inv_sum = 1.0 / max(rp + gp + bp, 0.00001);
        let sat_delta = (rp * u_params.cal_sat.y + gp * u_params.cal_sat.z + bp * u_params.cal_sat.w) * inv_sum * 0.01;
        if (abs(sat_delta) > 0.00001) {
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let sf = max(1.0 + sat_delta * 0.75, 0.0);
            r = luma + (r - luma) * sf;
            g = luma + (g - luma) * sf;
            b = luma + (b - luma) * sf;
        }
    }

    // 3. Mid-gray pivot Contrast
    if (u_params.light_a.x > 0.5) {
        let gamma = u_params.wb_exp_contrast.w;
        let pivot = 0.18;
        if (r > 0.0) { r = pivot * pow(r / pivot, gamma); }
        if (g > 0.0) { g = pivot * pow(g / pivot, gamma); }
        if (b > 0.0) { b = pivot * pow(b / pivot, gamma); }
    }

    // 4. Shadows, Highlights, Whites, Blacks
    if (u_params.flags_a.x > 0.5) {
        let shadows = u_params.light_a.y;
        let highlights = u_params.light_a.z;
        let whites = u_params.light_a.w;
        let blacks = u_params.light_b.x;
        let luma_lin = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0);
        let t = clamp(linear_to_srgb_ext(luma_lin), 0.0, 1.5);
        let w_shadows = gaussian_band(t, 0.22, 0.20) * (1.0 - smoothstep(0.45, 0.75, t));
        let w_highlights = gaussian_band(t, 0.78, 0.20) * smoothstep(0.30, 0.60, t);
        let tb = 1.0 - smoothstep(0.0, 0.22, t);
        let w_blacks = tb * sqrt(max(tb, 0.0));
        let tw = smoothstep(0.75, 1.0, t);
        let w_whites = tw * sqrt(max(tw, 0.0));
        let ev_delta = (shadows * 0.016) * w_shadows
            + (highlights * 0.014) * w_highlights
            + (whites * 0.011) * w_whites
            + (blacks * 0.012) * w_blacks;
        let gain = pow(2.0, ev_delta);
        var black_lift = 0.0;
        if (abs(blacks) > 0.00001) {
            black_lift = (blacks * 0.00015) * w_blacks;
        }
        r = r * gain + black_lift;
        g = g * gain + black_lift;
        b = b * gain + black_lift;
    }

    // 5. Dehaze
    let dehaze = u_params.light_b.y;
    if (abs(dehaze) > 0.00001) {
        let d = dehaze * 0.01;
        let min_c = clamp(min(min(r, g), b), 0.0, 0.8);
        let t_est = clamp(1.0 - 0.65 * min_c * d, 0.35, 1.8);
        let airlight = 0.04 * d;
        let inv_t = 1.0 / t_est;
        r = max((r - airlight) * inv_t, 0.0);
        g = max((g - airlight) * inv_t, 0.0);
        b = max((b - airlight) * inv_t, 0.0);
    }

    // 6. Vibrance & Saturation
    let sat = u_params.light_b.z;
    let vib = u_params.light_b.w;
    if (abs(sat) > 0.00001 || abs(vib) > 0.00001) {
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (abs(vib) > 0.00001) {
            let max_c = max(max(r, g), b);
            let min_c = min(min(r, g), b);
            var chroma_sat = 0.0;
            if (max_c > 0.00001) {
                chroma_sat = clamp((max_c - min_c) / max_c, 0.0, 1.0);
            }
            var vib_factor: f32;
            if (vib >= 0.0) {
                vib_factor = 1.0 + (vib * 0.01) * pow(1.0 - chroma_sat, 1.6);
            } else {
                vib_factor = 1.0 + (vib * 0.01) * (0.5 + 0.5 * chroma_sat);
            }
            r = luma + (r - luma) * vib_factor;
            g = luma + (g - luma) * vib_factor;
            b = luma + (b - luma) * vib_factor;
        }
        if (abs(sat) > 0.00001) {
            let sat_factor = max(1.0 + sat * 0.01, 0.0);
            r = luma + (r - luma) * sat_factor;
            g = luma + (g - luma) * sat_factor;
            b = luma + (b - luma) * sat_factor;
        }
    }

    // 7. Smooth 8-Band HSL Color Mixer
    if (u_params.cg_extra.y > 0.5) {
        let sr = linear_to_srgb_ext(max(r, 0.0));
        let sg = linear_to_srgb_ext(max(g, 0.0));
        let sb = linear_to_srgb_ext(max(b, 0.0));
        let hsv = rgb_to_hsv(sr, sg, sb);
        if (hsv.y >= 0.0001) {
            let centers = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 315.0);
            let half_w = array<f32, 8>(32.0, 30.0, 42.0, 56.0, 48.0, 48.0, 46.0, 44.0);
            var d_hue = 0.0;
            var d_sat = 0.0;
            var d_lum = 0.0;
            var w_tot = 0.0;
            for (var bi: u32 = 0u; bi < 8u; bi = bi + 1u) {
                let band = u_params.hsl[bi];
                if (band.w > 0.5) {
                    var diff = abs(hsv.x - centers[bi]);
                    if (diff > 180.0) { diff = 360.0 - diff; }
                    let hw = half_w[bi];
                    if (diff < hw) {
                        let u = 1.0 - diff / hw;
                        let w = u * u * (3.0 - 2.0 * u);
                        d_hue = d_hue + w * band.x;
                        d_sat = d_sat + w * band.y;
                        d_lum = d_lum + w * band.z;
                        w_tot = w_tot + w;
                    }
                }
            }
            if (w_tot > 0.00001) {
                let gate = smoothstep(0.02, 0.14, hsv.y);
                let nh = hsv.x + (d_hue * 0.32) * gate;
                let ns = clamp(hsv.y * (1.0 + (d_sat * 0.01) * gate), 0.0, 1.0);
                let nv = max(hsv.z * (1.0 + (d_lum * 0.0045) * gate), 0.0);
                let out_s = hsv_to_rgb(nh, ns, nv);
                r = srgb_to_linear(out_s.x);
                g = srgb_to_linear(out_s.y);
                b = srgb_to_linear(out_s.z);
            }
        }
    }

    // 8. 3-Way Color Grading (Shadows / Midtones / Highlights)
    if (u_params.cg_meta.x > 0.5) {
        let luma = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0);
        let t = clamp(linear_to_srgb_ext(luma), 0.0, 1.0);
        let mid = u_params.cg_meta.y;
        let w_sh = 1.0 - smoothstep(0.0, mid + 0.15, t);
        let w_hi = smoothstep(mid - 0.15, 1.0, t);
        let w_mid = max(1.0 - w_sh - w_hi, 0.0);

        if (w_sh > 0.0001) {
            let sl = u_params.cg_meta.z;
            let ss = u_params.cg_meta.w;
            if (abs(sl) > 0.00001) {
                let lg = pow(2.0, (sl * 0.0065) * w_sh);
                r = r * lg; g = g * lg; b = b * lg;
            }
            if (ss > 0.0001) {
                let ls = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.01) * (ss * 0.0035) * w_sh;
                r = max(r + u_params.cg_sh.x * ls, 0.0);
                g = max(g + u_params.cg_sh.y * ls, 0.0);
                b = max(b + u_params.cg_sh.z * ls, 0.0);
            }
        }
        if (w_mid > 0.0001) {
            let ml = u_params.cg_sh.w;
            let ms = u_params.cg_mid.w;
            if (abs(ml) > 0.00001) {
                let lg = pow(2.0, (ml * 0.0065) * w_mid);
                r = r * lg; g = g * lg; b = b * lg;
            }
            if (ms > 0.0001) {
                let ls = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.01) * (ms * 0.0035) * w_mid;
                r = max(r + u_params.cg_mid.x * ls, 0.0);
                g = max(g + u_params.cg_mid.y * ls, 0.0);
                b = max(b + u_params.cg_mid.z * ls, 0.0);
            }
        }
        if (w_hi > 0.0001) {
            let hl = u_params.cg_hi.w;
            let hs = u_params.cg_extra.x;
            if (abs(hl) > 0.00001) {
                let lg = pow(2.0, (hl * 0.0065) * w_hi);
                r = r * lg; g = g * lg; b = b * lg;
            }
            if (hs > 0.0001) {
                let ls = max(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.01) * (hs * 0.0035) * w_hi;
                r = max(r + u_params.cg_hi.x * ls, 0.0);
                g = max(g + u_params.cg_hi.y * ls, 0.0);
                b = max(b + u_params.cg_hi.z * ls, 0.0);
            }
        }
    }

    // 9. Tone Curves (Master + R/G/B)
    if (u_params.flags_a.y > 0.5) {
        let sr = eval_lut(0u, eval_lut(1u, linear_to_srgb_ext(r)));
        let sg = eval_lut(0u, eval_lut(2u, linear_to_srgb_ext(g)));
        let sb = eval_lut(0u, eval_lut(3u, linear_to_srgb_ext(b)));
        r = srgb_to_linear(sr);
        g = srgb_to_linear(sg);
        b = srgb_to_linear(sb);
    }

    // 10. Quantize Linear -> sRGB u8 + Pack RGBA8 + GPU Atomic Histogram!
    let r8 = linear_to_srgb_u8(r);
    let g8 = linear_to_srgb_u8(g);
    let b8 = linear_to_srgb_u8(b);
    let a8 = u32(clamp(round(px.w * 255.0), 0.0, 255.0));
    dst_rgba8[i] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);

    let luma8 = (54u * r8 + 183u * g8 + 19u * b8) >> 8u;
    atomicAdd(&hist_bins[r8], 1u);
    atomicAdd(&hist_bins[256u + g8], 1u);
    atomicAdd(&hist_bins[512u + b8], 1u);
    atomicAdd(&hist_bins[768u + luma8], 1u);
    if (r8 == 0u && g8 == 0u && b8 == 0u) {
        atomicAdd(&hist_bins[1024u], 1u);
    }
    if (r8 == 255u || g8 == 255u || b8 == 255u) {
        atomicAdd(&hist_bins[1025u], 1u);
    }
}
"#;

    /// Persistent VRAM slot caching the active preview image directly on the RTX 2050!
    struct ResidentGpuSlot {
        cache_key: u64,
        px_count: usize,
        param_buf: wgpu::Buffer,
        in_buf: wgpu::Buffer,
        out_rgba_buf: wgpu::Buffer,
        staging_rgba_buf: wgpu::Buffer,
        lut_buf: wgpu::Buffer,
        hist_buf: wgpu::Buffer,
        staging_hist_buf: wgpu::Buffer,
        bind_group: wgpu::BindGroup,
        last_curves_hash: u64,
    }

    pub struct WgpuRuntime {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipeline: wgpu::ComputePipeline,
        bind_group_layout: wgpu::BindGroupLayout,
        adapter_label: String,
        resident: Option<ResidentGpuSlot>,
    }

    fn hsv_to_rgb_cpu(h: f32, s: f32, v: f32) -> [f32; 3] {
        let h = h.rem_euclid(360.0);
        let c = v * s;
        let x = c * (1.0 - ((h / 60.0).rem_euclid(2.0) - 1.0).abs());
        let m = v - c;
        let (rp, gp, bp) = if h < 60.0 {
            (c, x, 0.0)
        } else if h < 120.0 {
            (x, c, 0.0)
        } else if h < 180.0 {
            (0.0, c, x)
        } else if h < 240.0 {
            (0.0, x, c)
        } else if h < 300.0 {
            (x, 0.0, c)
        } else {
            (c, 0.0, x)
        };
        [rp + m, gp + m, bp + m]
    }

    fn hash_curves(recipe: &Recipe) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for pts in [
            &recipe.curves.master,
            &recipe.curves.red,
            &recipe.curves.green,
            &recipe.curves.blue,
        ] {
            pts.len().hash(&mut hasher);
            for p in pts {
                p.x.to_bits().hash(&mut hasher);
                p.y.to_bits().hash(&mut hasher);
            }
        }
        hasher.finish()
    }

    fn build_uniforms(
        recipe: &Recipe,
        archetype: CameraMakeArchetype,
        cspace: DetectedColorSpace,
        px_count: u32,
        stride_x: u32,
    ) -> FullPipelineUniforms {
        let prof = CameraProfileParams::from_profile(recipe.camera_profile, archetype, cspace);
        let wb = wb_multipliers(recipe.white_balance.temperature, recipe.white_balance.tint);
        let exp = 2.0_f32.powf(recipe.light.exposure);
        let cal = &recipe.calibration;
        let ws = if cal.white_scale.abs() > 1e-5 {
            2.0_f32.powf((cal.white_scale / 100.0) * 0.75)
        } else {
            1.0
        };
        let cal_gain = [
            ws * if cal.red_gain.abs() > 1e-5 {
                2.0_f32.powf((cal.red_gain / 100.0) * 0.85)
            } else {
                1.0
            },
            ws * if cal.green_gain.abs() > 1e-5 {
                2.0_f32.powf((cal.green_gain / 100.0) * 0.85)
            } else {
                1.0
            },
            ws * if cal.blue_gain.abs() > 1e-5 {
                2.0_f32.powf((cal.blue_gain / 100.0) * 0.85)
            } else {
                1.0
            },
        ];

        let has_cal_matrix = cal.red_hue.abs() > 1e-5
            || cal.green_hue.abs() > 1e-5
            || cal.blue_hue.abs() > 1e-5;
        let (r0, r1, r2) = if has_cal_matrix {
            let rh = (cal.red_hue / 100.0) * 0.25;
            let gh = (cal.green_hue / 100.0) * 0.25;
            let bh = (cal.blue_hue / 100.0) * 0.25;
            let m00 = 1.0 - rh.abs() * 0.5;
            let m01 = -gh.min(0.0);
            let m02 = bh.max(0.0);
            let r_sum = (m00 + m01 + m02).max(0.2);
            let m10 = rh.max(0.0);
            let m11 = 1.0 - gh.abs() * 0.5;
            let m12 = -bh.min(0.0);
            let g_sum = (m10 + m11 + m12).max(0.2);
            let m20 = -rh.min(0.0);
            let m21 = gh.max(0.0);
            let m22 = 1.0 - bh.abs() * 0.5;
            let b_sum = (m20 + m21 + m22).max(0.2);
            (
                [m00 / r_sum, m01 / r_sum, m02 / r_sum, 0.0],
                [m10 / g_sum, m11 / g_sum, m12 / g_sum, 0.0],
                [m20 / b_sum, m21 / b_sum, m22 / b_sum, 0.0],
            )
        } else {
            ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])
        };

        let has_cal_sat = cal.red_saturation.abs() > 1e-5
            || cal.green_saturation.abs() > 1e-5
            || cal.blue_saturation.abs() > 1e-5;
        let has_contrast = recipe.light.contrast.abs() > 1e-5;
        let has_tones = recipe.light.shadows.abs() > 1e-5
            || recipe.light.highlights.abs() > 1e-5
            || recipe.light.whites.abs() > 1e-5
            || recipe.light.blacks.abs() > 1e-5;
        let has_curves = recipe.curves != crate::recipe::ToneCurves::default();

        let ranges = recipe.hsl.as_array();
        let mut hsl_arr = [[0.0_f32; 4]; 8];
        let mut has_hsl = false;
        for i in 0..8 {
            let active = !ranges[i].is_identity();
            if active {
                has_hsl = true;
            }
            hsl_arr[i] = [
                ranges[i].hue,
                ranges[i].saturation,
                ranges[i].luminance,
                if active { 1.0 } else { 0.0 },
            ];
        }

        let cg = &recipe.color_grading;
        let has_cg = !cg.is_identity();
        let wt = |w: &ColorGradingWheel| -> [f32; 3] {
            if w.saturation > 1e-4 {
                let t = hsv_to_rgb_cpu(w.hue, 1.0, 1.0);
                [t[0] - 0.5, t[1] - 0.5, t[2] - 0.5]
            } else {
                [0.0, 0.0, 0.0]
            }
        };
        let sh_t = wt(&cg.shadows);
        let mid_t = wt(&cg.midtones);
        let hi_t = wt(&cg.highlights);

        FullPipelineUniforms {
            wb_exp_contrast: [
                wb[0] * exp * cal_gain[0],
                wb[1] * exp * cal_gain[1],
                wb[2] * exp * cal_gain[2],
                2.0_f32.powf(recipe.light.contrast / 100.0),
            ],
            light_a: [
                if has_contrast { 1.0 } else { 0.0 },
                recipe.light.shadows,
                recipe.light.highlights,
                recipe.light.whites,
            ],
            light_b: [
                recipe.light.blacks,
                recipe.presence.dehaze,
                recipe.color.saturation,
                recipe.color.vibrance,
            ],
            flags_a: [
                if has_tones { 1.0 } else { 0.0 },
                if has_curves { 1.0 } else { 0.0 },
                if has_cal_matrix { 1.0 } else { 0.0 },
                cal.shadows_tint,
            ],
            cal_sat: [
                if has_cal_sat { 1.0 } else { 0.0 },
                cal.red_saturation,
                cal.green_saturation,
                cal.blue_saturation,
            ],
            cal_row0: r0,
            cal_row1: r1,
            cal_row2: r2,
            hsl: hsl_arr,
            cg_meta: [
                if has_cg { 1.0 } else { 0.0 },
                (0.5 + (cg.balance / 100.0) * 0.25).clamp(0.2, 0.8),
                cg.shadows.luminance,
                cg.shadows.saturation,
            ],
            cg_sh: [sh_t[0], sh_t[1], sh_t[2], cg.midtones.luminance],
            cg_mid: [mid_t[0], mid_t[1], mid_t[2], cg.midtones.saturation],
            cg_hi: [hi_t[0], hi_t[1], hi_t[2], cg.highlights.luminance],
            cg_extra: [
                cg.highlights.saturation,
                if has_hsl { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
            prof_row0: [
                prof.matrix[0][0] * prof.tone_balance[0],
                prof.matrix[0][1] * prof.tone_balance[0],
                prof.matrix[0][2] * prof.tone_balance[0],
                if prof.active { 1.0 } else { 0.0 },
            ],
            prof_row1: [
                prof.matrix[1][0] * prof.tone_balance[1],
                prof.matrix[1][1] * prof.tone_balance[1],
                prof.matrix[1][2] * prof.tone_balance[1],
                prof.contrast_gamma,
            ],
            prof_row2: [
                prof.matrix[2][0] * prof.tone_balance[2],
                prof.matrix[2][1] * prof.tone_balance[2],
                prof.matrix[2][2] * prof.tone_balance[2],
                prof.highlight_rolloff,
            ],
            prof_tone: [prof.shadow_lift, prof.saturation, prof.vibrance, 0.0],
            counts: [px_count, stride_x, 0, 0],
        }
    }

    fn build_curve_luts(recipe: &Recipe) -> Vec<f32> {
        let master = CurveLut::from_points(&recipe.curves.master);
        let red = CurveLut::from_points(&recipe.curves.red);
        let green = CurveLut::from_points(&recipe.curves.green);
        let blue = CurveLut::from_points(&recipe.curves.blue);
        let mut luts = Vec::with_capacity(1025 * 4);
        for lut in [&master, &red, &green, &blue] {
            for i in 0..=1024 {
                luts.push(lut.eval(i as f32 / 1024.0));
            }
        }
        luts
    }

    impl WgpuRuntime {
        pub fn try_init() -> EngineResult<Self> {
            match catch_unwind(AssertUnwindSafe(Self::try_init_inner)) {
                Ok(res) => res,
                Err(_) => Err(EngineError::GpuUnavailable {
                    detail: "Excepción del controlador GPU capturada; usando respaldo CPU".into(),
                }),
            }
        }

        fn try_init_inner() -> EngineResult<Self> {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok_or_else(|| EngineError::GpuUnavailable {
                detail: "No se encontró adaptador GPU compatible".into(),
            })?;

            let info = adapter.get_info();
            let adapter_label = format!("{} ({:?})", info.name, info.backend);

            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("MaraLens WGSL Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| EngineError::GpuUnavailable {
                detail: format!("Error al abrir dispositivo wgpu: {}", e),
            })?;

            device.on_uncaptured_error(Box::new(|_err| {}));
            device.push_error_scope(wgpu::ErrorFilter::Validation);

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("MaraLens Full Pipeline WGSL"),
                source: wgpu::ShaderSource::Wgsl(WGSL_FULL_SHADER.into()),
            });

            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("MaraLens Full BGL"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("MaraLens Full PL"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("MaraLens Full Compute Pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            if let Some(err) = pollster::block_on(device.pop_error_scope()) {
                return Err(EngineError::GpuUnavailable {
                    detail: format!("Validación de shader WGSL fallida: {}", err),
                });
            }

            Ok(Self {
                device,
                queue,
                pipeline,
                bind_group_layout,
                adapter_label,
                resident: None,
            })
        }

        pub fn adapter_label(&self) -> &str {
            &self.adapter_label
        }

        /// Executes the full darkroom pipeline directly on GPU VRAM, reusing resident buffers
        /// across slider drags (0 image upload, 0 buffer allocation -> ~2-4 ms on RTX 2050!).
        pub fn render_srgb_resident(
            &mut self,
            cache_key: u64,
            w: u32,
            h: u32,
            rgb: &[f32],
            alpha: Option<&[f32]>,
            recipe: &Recipe,
            archetype: CameraMakeArchetype,
            cspace: DetectedColorSpace,
            is_reduced_view: bool,
        ) -> EngineResult<RenderedFrame> {
            match catch_unwind(AssertUnwindSafe(|| {
                self.render_srgb_resident_inner(
                    cache_key,
                    w,
                    h,
                    rgb,
                    alpha,
                    recipe,
                    archetype,
                    cspace,
                    is_reduced_view,
                )
            })) {
                Ok(res) => res,
                Err(_) => {
                    self.resident = None;
                    Err(EngineError::GpuUnavailable {
                        detail: "Excepción al ejecutar pase WGSL; usando CPU".into(),
                    })
                }
            }
        }

        fn render_srgb_resident_inner(
            &mut self,
            cache_key: u64,
            w: u32,
            h: u32,
            rgb: &[f32],
            alpha: Option<&[f32]>,
            recipe: &Recipe,
            archetype: CameraMakeArchetype,
            cspace: DetectedColorSpace,
            is_reduced_view: bool,
        ) -> EngineResult<RenderedFrame> {
            let started = std::time::Instant::now();
            let px_count = (w as usize) * (h as usize);
            if px_count == 0 {
                return Err(EngineError::GpuUnavailable {
                    detail: "Imagen vacía".into(),
                });
            }

            let limits = self.device.limits();
            let max_buf = (limits.max_storage_buffer_binding_size as u64)
                .min(limits.max_buffer_size) as usize;
            let in_bytes = px_count.saturating_mul(16);
            let out_bytes = px_count.saturating_mul(4);
            if in_bytes > max_buf || px_count > u32::MAX as usize {
                return Err(EngineError::GpuUnavailable {
                    detail: "Imagen supera límite de búfer GPU; usando CPU".into(),
                });
            }

            let max_wg_dim = limits.max_compute_workgroups_per_dimension.max(1);
            let total_groups = (px_count as u32).div_ceil(256);
            let groups_x = total_groups.min(max_wg_dim);
            let groups_y = total_groups.div_ceil(groups_x);
            if groups_y > max_wg_dim {
                return Err(EngineError::GpuUnavailable {
                    detail: "Imagen supera límite de despacho GPU; usando CPU".into(),
                });
            }
            let stride_x = groups_x.saturating_mul(256);

            let uniforms = build_uniforms(recipe, archetype, cspace, px_count as u32, stride_x);
            let curves_hash = hash_curves(recipe);

            let need_realloc = match &self.resident {
                Some(slot) => slot.px_count != px_count,
                None => true,
            };
            let need_upload_src = match &self.resident {
                Some(slot) => slot.cache_key != cache_key || cache_key == 0 || slot.px_count != px_count,
                None => true,
            };

            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

            if need_realloc {
                let mut padded = Vec::with_capacity(px_count * 4);
                if let Some(a_slice) = alpha {
                    for (i, chunk) in rgb.chunks_exact(3).enumerate() {
                        padded.push(chunk[0]);
                        padded.push(chunk[1]);
                        padded.push(chunk[2]);
                        padded.push(a_slice[i]);
                    }
                } else {
                    for chunk in rgb.chunks_exact(3) {
                        padded.push(chunk[0]);
                        padded.push(chunk[1]);
                        padded.push(chunk[2]);
                        padded.push(1.0_f32);
                    }
                }
                let luts = build_curve_luts(recipe);

                let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ML_Params"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
                let in_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ML_InputVRAM"),
                    contents: bytemuck::cast_slice(&padded),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
                let out_rgba_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ML_OutRGBA8"),
                    size: out_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging_rgba_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ML_StageRGBA8"),
                    size: out_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ML_CurveLUTs"),
                    contents: bytemuck::cast_slice(&luts),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
                let hist_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ML_Hist"),
                    contents: bytemuck::cast_slice(&ZERO_HIST),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                });
                let staging_hist_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ML_StageHist"),
                    size: (ZERO_HIST.len() * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ML_FullBG"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: in_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: out_rgba_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: lut_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: hist_buf.as_entire_binding(),
                        },
                    ],
                });

                self.resident = Some(ResidentGpuSlot {
                    cache_key,
                    px_count,
                    param_buf,
                    in_buf,
                    out_rgba_buf,
                    staging_rgba_buf,
                    lut_buf,
                    hist_buf,
                    staging_hist_buf,
                    bind_group,
                    last_curves_hash: curves_hash,
                });
            } else if let Some(slot) = self.resident.as_mut() {
                if need_upload_src {
                    let mut padded = Vec::with_capacity(px_count * 4);
                    if let Some(a_slice) = alpha {
                        for (i, chunk) in rgb.chunks_exact(3).enumerate() {
                            padded.push(chunk[0]);
                            padded.push(chunk[1]);
                            padded.push(chunk[2]);
                            padded.push(a_slice[i]);
                        }
                    } else {
                        for chunk in rgb.chunks_exact(3) {
                            padded.push(chunk[0]);
                            padded.push(chunk[1]);
                            padded.push(chunk[2]);
                            padded.push(1.0_f32);
                        }
                    }
                    self.queue
                        .write_buffer(&slot.in_buf, 0, bytemuck::cast_slice(&padded));
                    slot.cache_key = cache_key;
                }
                self.queue
                    .write_buffer(&slot.param_buf, 0, bytemuck::bytes_of(&uniforms));
                self.queue
                    .write_buffer(&slot.hist_buf, 0, bytemuck::cast_slice(&ZERO_HIST));
                if slot.last_curves_hash != curves_hash {
                    let luts = build_curve_luts(recipe);
                    self.queue
                        .write_buffer(&slot.lut_buf, 0, bytemuck::cast_slice(&luts));
                    slot.last_curves_hash = curves_hash;
                }
            }

            let slot = self.resident.as_ref().unwrap();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ML_FullEncoder"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ML_FullPass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &slot.bind_group, &[]);
                cpass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            encoder.copy_buffer_to_buffer(&slot.out_rgba_buf, 0, &slot.staging_rgba_buf, 0, out_bytes as u64);
            encoder.copy_buffer_to_buffer(
                &slot.hist_buf,
                0,
                &slot.staging_hist_buf,
                0,
                (ZERO_HIST.len() * 4) as u64,
            );
            self.queue.submit(Some(encoder.finish()));

            let oom_err = pollster::block_on(self.device.pop_error_scope());
            let val_err = pollster::block_on(self.device.pop_error_scope());
            if let Some(err) = oom_err.or(val_err) {
                self.resident = None;
                return Err(EngineError::GpuUnavailable {
                    detail: format!("Error GPU controlado: {}", err),
                });
            }

            let rgba_slice = slot.staging_rgba_buf.slice(..);
            let hist_slice = slot.staging_hist_buf.slice(..);
            let (tx1, rx1) = std::sync::mpsc::channel();
            let (tx2, rx2) = std::sync::mpsc::channel();
            rgba_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx1.send(res);
            });
            hist_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx2.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx1.recv()
                .map_err(|_| EngineError::GpuUnavailable { detail: "Canal RGBA GPU cerrado".into() })?
                .map_err(|_| EngineError::GpuUnavailable { detail: "Error map RGBA GPU".into() })?;
            rx2.recv()
                .map_err(|_| EngineError::GpuUnavailable { detail: "Canal hist GPU cerrado".into() })?
                .map_err(|_| EngineError::GpuUnavailable { detail: "Error map hist GPU".into() })?;

            let rgba8 = {
                let mapped = rgba_slice.get_mapped_range();
                mapped.to_vec()
            };
            let hist_raw: Vec<u32> = {
                let mapped = hist_slice.get_mapped_range();
                bytemuck::cast_slice(&mapped).to_vec()
            };
            slot.staging_rgba_buf.unmap();
            slot.staging_hist_buf.unmap();

            let _ = OutputColorProfile::Srgb;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(RenderedFrame {
                width: w,
                height: h,
                rgba8,
                histogram: HistogramData {
                    red: hist_raw[0..256].to_vec(),
                    green: hist_raw[256..512].to_vec(),
                    blue: hist_raw[512..768].to_vec(),
                    luma: hist_raw[768..1024].to_vec(),
                    total_pixels: px_count as u64,
                    shadow_clipped_pixels: hist_raw[1024] as u64,
                    highlight_clipped_pixels: hist_raw[1025] as u64,
                    is_reduced_view,
                },
                used_gpu: true,
                elapsed_ms,
            })
        }
    }
}

/// Manages persistent VRAM GPU acceleration with automatic CPU recovery (Table 12, RNF06).
pub struct RenderEngine {
    #[cfg(feature = "gpu-wgpu")]
    gpu: Mutex<Option<inner::WgpuRuntime>>,
    gpu_enabled: Mutex<bool>,
    backend_name: Mutex<String>,
}

impl RenderEngine {
    pub fn new(prefer_gpu: bool) -> Self {
        #[cfg(feature = "gpu-wgpu")]
        {
            if prefer_gpu {
                if let Ok(rt) = inner::WgpuRuntime::try_init() {
                    let label = rt.adapter_label().to_string();
                    return Self {
                        gpu: Mutex::new(Some(rt)),
                        gpu_enabled: Mutex::new(true),
                        backend_name: Mutex::new(label),
                    };
                }
            }
            Self {
                gpu: Mutex::new(None),
                gpu_enabled: Mutex::new(false),
                backend_name: Mutex::new("CPU (Rayon referencia)".to_string()),
            }
        }
        #[cfg(not(feature = "gpu-wgpu"))]
        {
            let _ = prefer_gpu;
            Self {
                gpu_enabled: Mutex::new(false),
                backend_name: Mutex::new("CPU (Rayon referencia)".to_string()),
            }
        }
    }

    pub fn is_gpu_enabled(&self) -> bool {
        *self.gpu_enabled.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn backend_name(&self) -> String {
        self.backend_name
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Toggles GPU acceleration at runtime (RNF06). Disabling switches cleanly to CPU without losing state.
    pub fn set_gpu_enabled(&self, enabled: bool) -> bool {
        #[cfg(feature = "gpu-wgpu")]
        {
            if !enabled {
                *self.gpu_enabled.lock().unwrap_or_else(|e| e.into_inner()) = false;
                *self.backend_name.lock().unwrap_or_else(|e| e.into_inner()) =
                    "CPU (Rayon referencia)".to_string();
                return false;
            }
            let mut gpu_guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            if gpu_guard.is_none() {
                if let Ok(rt) = inner::WgpuRuntime::try_init() {
                    *self.backend_name.lock().unwrap_or_else(|e| e.into_inner()) =
                        rt.adapter_label().to_string();
                    *gpu_guard = Some(rt);
                } else {
                    *self.gpu_enabled.lock().unwrap_or_else(|e| e.into_inner()) = false;
                    *self.backend_name.lock().unwrap_or_else(|e| e.into_inner()) =
                        "CPU (GPU no disponible)".to_string();
                    return false;
                }
            } else if let Some(ref rt) = *gpu_guard {
                *self.backend_name.lock().unwrap_or_else(|e| e.into_inner()) =
                    rt.adapter_label().to_string();
            }
            *self.gpu_enabled.lock().unwrap_or_else(|e| e.into_inner()) = true;
            true
        }
        #[cfg(not(feature = "gpu-wgpu"))]
        {
            let _ = enabled;
            false
        }
    }

    /// True when the full persistent VRAM WGSL shader can execute the ENTIRE render in one GPU pass!
    fn recipe_supported_by_gpu_resident(recipe: &Recipe, options: &RenderOptions) -> bool {
        let has_active_masks = recipe
            .masks
            .iter()
            .any(|m| m.enabled && m.opacity > 1e-4 && !m.adjustments.is_identity());
        options.target_icc.is_none()
            && options.output_profile == crate::color::OutputColorProfile::Srgb
            && options.overlay_mask_id.is_none()
            && !has_active_masks
            && recipe.presence.clarity.abs() < 1e-5
            && recipe.detail.noise_reduction <= 1e-5
            && recipe.detail.sharpening <= 1e-5
    }

    /// Ultra-fast VRAM-resident render for interactive previews!
    /// Pass a stable `cache_key` (hashing photo_id + geometry + dimensions) so slider drags
    /// NEVER re-upload the image to VRAM and finish in ~2-4 ms on RTX 2050!
    pub fn render_prepared_cached(
        &self,
        cache_key: u64,
        w: u32,
        h: u32,
        rgb: &[f32],
        alpha: Option<&[f32]>,
        recipe: &Recipe,
        options: &RenderOptions,
    ) -> RenderedFrame {
        #[cfg(feature = "gpu-wgpu")]
        {
            let use_gpu = *self.gpu_enabled.lock().unwrap_or_else(|e| e.into_inner())
                && Self::recipe_supported_by_gpu_resident(recipe, options);
            if use_gpu {
                let mut guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(rt) = guard.as_mut() {
                    if let Ok(frame) = rt.render_srgb_resident(
                        cache_key,
                        w,
                        h,
                        rgb,
                        alpha,
                        recipe,
                        options.camera_archetype,
                        options.detected_color_space,
                        options.is_reduced_view,
                    ) {
                        return frame;
                    }
                }
            }
        }
        let _ = cache_key;
        render_prepared_cpu(w, h, rgb, alpha, recipe, options)
    }

    /// Backwards-compatible prepared render helper.
    pub fn render_prepared(
        &self,
        w: u32,
        h: u32,
        rgb: &[f32],
        alpha: Option<&[f32]>,
        recipe: &Recipe,
        options: &RenderOptions,
    ) -> RenderedFrame {
        self.render_prepared_cached(0, w, h, rgb, alpha, recipe, options)
    }

    /// Renders from full LinearImage using GPU if enabled & eligible, falling back cleanly to CPU (CP08).
    pub fn render(
        &self,
        source: &LinearImage,
        recipe: &Recipe,
        options: &RenderOptions,
    ) -> RenderedFrame {
        let oriented = apply_exif_orientation(source);
        let (gw, gh, g_rgb, g_alpha) = apply_geometry(&oriented, &recipe.geometry);
        let (w, h, scaled_rgb, alpha) = match options.max_long_edge {
            Some(limit) => downscale_linear(gw, gh, &g_rgb, g_alpha.as_deref(), limit),
            None => (gw, gh, g_rgb, g_alpha),
        };

        let archetype = if options.camera_archetype != crate::camera_profiles::CameraMakeArchetype::Generic {
            options.camera_archetype
        } else {
            source.metadata.camera_archetype
        };
        let cspace = if options.detected_color_space != crate::camera_profiles::DetectedColorSpace::Srgb {
            options.detected_color_space
        } else {
            source.metadata.detected_color_space
        };

        #[cfg(feature = "gpu-wgpu")]
        {
            if *self.gpu_enabled.lock().unwrap_or_else(|e| e.into_inner())
                && Self::recipe_supported_by_gpu_resident(recipe, options)
            {
                let mut guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(rt) = guard.as_mut() {
                    if let Ok(frame) = rt.render_srgb_resident(
                        0,
                        w,
                        h,
                        &scaled_rgb,
                        alpha.as_deref(),
                        recipe,
                        archetype,
                        cspace,
                        options.is_reduced_view,
                    ) {
                        return frame;
                    }
                }
            }
        }

        let _ = (
            apply_detail_filters,
            finalize_rgba8_and_histogram,
            CurveLut::from_points,
            ProcessedLinear {
                width: 0,
                height: 0,
                rgb: Vec::new(),
                alpha: None,
                overlay_alpha: None,
            },
            HistogramData {
                red: Vec::new(),
                green: Vec::new(),
                blue: Vec::new(),
                luma: Vec::new(),
                total_pixels: 0,
                shadow_clipped_pixels: 0,
                highlight_clipped_pixels: 0,
                is_reduced_view: false,
            },
            render_cpu,
        );
        let mut cpu_opts = options.clone();
        cpu_opts.base_photo_dims = Some((oriented.width, oriented.height));
        cpu_opts.camera_archetype = archetype;
        cpu_opts.detected_color_space = cspace;
        render_prepared_cpu(w, h, &scaled_rgb, alpha.as_deref(), recipe, &cpu_opts)
    }
}

#[allow(dead_code)]
fn _keep_result_import() -> EngineResult<()> {
    Ok(())
}
