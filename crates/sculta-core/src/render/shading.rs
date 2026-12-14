//! Studio PBR shading (Cook-Torrance GGX + Fresnel-Schlick + analytic studio softbox IBL)
//! and transmissive Fresnel + refraction compositing for zero-GPU `Studio` mode.

use super::OrthoCam;
use crate::math::Vec3;

const INV_PI: f32 = std::f32::consts::FRAC_1_PI;

/// Camera-aligned studio light rig (direct key/fill/rim + analytic studio softbox dome).
#[derive(Clone, Copy)]
pub(super) struct StudioLights {
    pub key_dir: Vec3,
    pub fill_dir: Vec3,
    pub rim_dir: Vec3,
    cam_up: Vec3,
    /// Three softbox panel directions pointing from scene toward panel.
    sb_overhead: Vec3,
    sb_key_strip: Vec3,
    sb_fill_panel: Vec3,
}

impl StudioLights {
    pub(super) fn from_camera(cam: &OrthoCam, key_dir: Vec3, fill_dir: Vec3) -> Self {
        let rim_dir = (-cam.right * 0.35 + cam.up * 0.45 + cam.fwd * 0.82).normalized();
        let sb_overhead = (cam.up * 0.88 + cam.right * 0.24 - cam.fwd * 0.41).normalized();
        let sb_key_strip = (cam.right * 0.78 + cam.up * 0.36 - cam.fwd * 0.51).normalized();
        let sb_fill_panel = (-cam.right * 0.80 + cam.up * 0.32 - cam.fwd * 0.50).normalized();
        Self {
            key_dir,
            fill_dir,
            rim_dir,
            cam_up: cam.up,
            sb_overhead,
            sb_key_strip,
            sb_fill_panel,
        }
    }
}

#[inline]
fn finite_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Fast sRGB `[0, 1]` -> linear RGB `[0, 1]` conversion (cubic polynomial, <0.001 max error).
#[inline]
pub(super) fn srgb_to_linear(c: f32) -> f32 {
    let x = finite_clamp(c, 0.0, 1.0, 0.0);
    x * (x * (x * 0.305_306_01 + 0.682_171_1) + 0.012_522_878)
}

/// Fast linear RGB `[0, 1]` -> sRGB `[0, 1]` conversion (3-sqrt polynomial, <0.5/255 error).
#[inline]
pub(super) fn linear_to_srgb(c: f32) -> f32 {
    let x = if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else if c.is_infinite() && c.is_sign_positive() {
        1.0
    } else {
        0.0
    };
    let s1 = x.sqrt();
    let s2 = s1.sqrt();
    let s3 = s2.sqrt();
    (0.662_002_7 * s1 + 0.684_122_1 * s2 - 0.323_583_6 * s3 - 0.022_541_147 * x).clamp(0.0, 1.0)
}

#[inline]
fn emissive_channel_to_linear(e: f32) -> f32 {
    if e.is_nan() || e <= 0.0 {
        0.0
    } else if e.is_infinite() {
        1e6
    } else if e <= 1.0 {
        srgb_to_linear(e)
    } else {
        e.min(1e6)
    }
}

#[inline]
fn srgb3_to_linear(c: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear(c[0]),
        srgb_to_linear(c[1]),
        srgb_to_linear(c[2]),
    ]
}

/// ACES-filmic shoulder tone map operating in linear RGB.
/// Guards against `NaN` and `v * v` overflow to `inf / inf = NaN` for extreme HDR intensities.
#[inline]
fn tonemap_aces(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_infinite() && x.is_sign_positive() {
            1.0
        } else {
            0.0
        };
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1e6 {
        return 1.0;
    }
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
fn linear_tonemap_to_srgb255(rgb: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb(tonemap_aces(rgb[0])) * 255.0,
        linear_to_srgb(tonemap_aces(rgb[1])) * 255.0,
        linear_to_srgb(tonemap_aces(rgb[2])) * 255.0,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x2 * x
}

/// Analytic procedural studio photo-tent environment map blurred by `roughness`.
#[inline]
pub(super) fn sample_studio_env(dir: Vec3, roughness: f32, lights: &StudioLights) -> [f32; 3] {
    let up = (dir.dot(lights.cam_up) as f32).clamp(-1.0, 1.0);

    // Base studio cyclorama gradient: dark ground bounce, bright horizon wrap, clean studio dome.
    let (mut r, mut g, mut b) = if up >= 0.0 {
        let horizon = 1.0 - smoothstep(0.0, 0.35 + 0.25 * roughness, up);
        let zenith = smoothstep(0.25, 1.0, up);
        (
            0.22 + 0.22 * horizon + 0.16 * zenith,
            0.24 + 0.23 * horizon + 0.18 * zenith,
            0.28 + 0.25 * horizon + 0.20 * zenith,
        )
    } else {
        let t = (-up).clamp(0.0, 1.0);
        let floor = 1.0 - smoothstep(0.0, 0.65, t);
        (
            0.09 + 0.22 * floor,
            0.10 + 0.23 * floor,
            0.12 + 0.26 * floor,
        )
    };

    // Analytic softbox lobes widen and soften as roughness increases.
    let width = 0.07 + 0.58 * roughness;
    let energy = 0.32 + 0.68 * (1.0 - roughness);
    let edge0 = 1.0 - width;

    let a1 = (dir.dot(lights.sb_overhead) as f32).max(0.0);
    let l1 = smoothstep(edge0, 1.0, a1) * energy;
    r += 2.35 * l1;
    g += 2.28 * l1;
    b += 2.18 * l1;

    let a2 = (dir.dot(lights.sb_key_strip) as f32).max(0.0);
    let l2 = smoothstep(edge0, 1.0, a2) * energy;
    r += 1.65 * l2;
    g += 1.72 * l2;
    b += 1.85 * l2;

    let a3 = (dir.dot(lights.sb_fill_panel) as f32).max(0.0);
    let l3 = smoothstep(edge0, 1.0, a3) * energy;
    r += 0.95 * l3;
    g += 1.08 * l3;
    b += 1.32 * l3;

    [r, g, b]
}

/// Smooth hemisphere diffuse studio irradiance for ambient diffuse IBL.
#[inline]
fn sample_studio_irradiance(n: Vec3, lights: &StudioLights) -> [f32; 3] {
    let h = 0.5 + 0.5 * (n.dot(lights.cam_up) as f32).clamp(-1.0, 1.0);
    [
        0.16 + 0.30 * h,
        0.17 + 0.32 * h,
        0.20 + 0.34 * h,
    ]
}

/// Evaluate one directional light with Cook-Torrance GGX specular + energy-conserving Lambert diffuse.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "inline per-pixel BRDF kernel taking surface frame, material parameters, and light properties"
)]
fn eval_direct_light(
    n: Vec3,
    v: Vec3,
    ndotv: f32,
    l: Vec3,
    l_color: [f32; 3],
    albedo: [f32; 3],
    f0: [f32; 3],
    metallic: f32,
    a2: f32,
    k_smith: f32,
    attenuation: f32,
) -> [f32; 3] {
    if attenuation <= 1e-4 {
        return [0.0; 3];
    }
    let ndotl = (n.dot(l) as f32).max(0.0);
    if ndotl <= 1e-4 {
        return [0.0; 3];
    }

    let h = (v + l).normalized();
    let ndoth = (n.dot(h) as f32).max(0.0);
    let vdoth = (v.dot(h) as f32).clamp(0.0, 1.0);

    // GGX Normal Distribution Function
    let denom_d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * INV_PI / (denom_d * denom_d).max(1e-6);

    // Smith-Schlick-GGX Geometry Term
    let gv = ndotv / (ndotv * (1.0 - k_smith) + k_smith).max(1e-5);
    let gl = ndotl / (ndotl * (1.0 - k_smith) + k_smith).max(1e-5);
    let spec_factor = (d * gv * gl) / (4.0 * ndotv * ndotl).max(1e-4);

    // Fresnel-Schlick
    let fres = pow5(1.0 - vdoth);
    let f = [
        f0[0] + (1.0 - f0[0]) * fres,
        f0[1] + (1.0 - f0[1]) * fres,
        f0[2] + (1.0 - f0[2]) * fres,
    ];

    let one_minus_m = 1.0 - metallic;
    let scale = ndotl * attenuation;
    [
        ((1.0 - f[0]) * one_minus_m * albedo[0] * INV_PI + spec_factor * f[0]) * l_color[0] * scale,
        ((1.0 - f[1]) * one_minus_m * albedo[1] * INV_PI + spec_factor * f[1]) * l_color[1] * scale,
        ((1.0 - f[2]) * one_minus_m * albedo[2] * INV_PI + spec_factor * f[2]) * l_color[2] * scale,
    ]
}

/// Evaluate specular-only direct contribution (used for dielectric Fresnel highlights on glass).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "inline per-pixel glass specular helper taking surface frame, roughness, and light vector"
)]
fn eval_direct_spec(
    n: Vec3,
    v: Vec3,
    ndotv: f32,
    l: Vec3,
    l_color: [f32; 3],
    a2: f32,
    k_smith: f32,
    attenuation: f32,
) -> [f32; 3] {
    if attenuation <= 1e-4 {
        return [0.0; 3];
    }
    let ndotl = (n.dot(l) as f32).max(0.0);
    if ndotl <= 1e-4 {
        return [0.0; 3];
    }
    let h = (v + l).normalized();
    let ndoth = (n.dot(h) as f32).max(0.0);
    let denom_d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * INV_PI / (denom_d * denom_d).max(1e-6);
    let gv = ndotv / (ndotv * (1.0 - k_smith) + k_smith).max(1e-5);
    let gl = ndotl / (ndotl * (1.0 - k_smith) + k_smith).max(1e-5);
    let spec = ((d * gv * gl) / (4.0 * ndotv * ndotl).max(1e-4)) * ndotl * attenuation;
    [spec * l_color[0], spec * l_color[1], spec * l_color[2]]
}

/// Evaluate linear Studio PBR radiance (direct GGX + studio softbox IBL + emission).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot per-pixel Studio PBR shader taking material properties, surface frame, lights, and shadow"
)]
pub(super) fn shade_pbr_linear(
    base_srgb: [f32; 3],
    emissive_srgb: [f32; 3],
    metallic: f32,
    roughness: f32,
    n: Vec3,
    v: Vec3,
    lights: &StudioLights,
    shadow: f32,
) -> [f32; 3] {
    let albedo = srgb3_to_linear(base_srgb);
    let m = finite_clamp(metallic, 0.0, 1.0, 0.0);
    let r = finite_clamp(roughness, 0.04, 1.0, 0.55);
    let alpha = r * r;
    let a2 = alpha * alpha;
    let k_smith = ((r + 1.0) * (r + 1.0)) * 0.125;

    let f0 = [
        0.04 + (albedo[0] - 0.04) * m,
        0.04 + (albedo[1] - 0.04) * m,
        0.04 + (albedo[2] - 0.04) * m,
    ];
    let ndotv = (n.dot(v) as f32).clamp(1e-4, 1.0);

    // Direct 3-point studio lighting (key is shadow-mapped).
    let key = eval_direct_light(
        n, v, ndotv, lights.key_dir, [2.45, 2.38, 2.28], albedo, f0, m, a2, k_smith, shadow,
    );
    let fill = eval_direct_light(
        n, v, ndotv, lights.fill_dir, [0.58, 0.66, 0.78], albedo, f0, m, a2, k_smith, 1.0,
    );
    let rim = eval_direct_light(
        n, v, ndotv, lights.rim_dir, [0.42, 0.46, 0.54], albedo, f0, m, a2, k_smith, 1.0,
    );

    // Analytic Studio Softbox IBL reflection + hemisphere diffuse irradiance.
    let refl = (n * (2.0 * f64::from(ndotv)) - v).normalized();
    let env_spec = sample_studio_env(refl, r, lights);
    let env_irr = sample_studio_irradiance(n, lights);

    let fres_ibl = pow5(1.0 - ndotv);
    let max_f = 1.0 - r;
    let f_ibl = [
        f0[0] + (max_f.max(f0[0]) - f0[0]) * fres_ibl,
        f0[1] + (max_f.max(f0[1]) - f0[1]) * fres_ibl,
        f0[2] + (max_f.max(f0[2]) - f0[2]) * fres_ibl,
    ];
    let spec_damp = 1.0 - 0.42 * r * r;
    let one_minus_m = 1.0 - m;

    // Subtle ambient occlusion from key shadow so shadowed cavities feel grounded.
    let ibl_shadow = 0.72 + 0.28 * finite_clamp(shadow, 0.0, 1.0, 1.0);
    let em = [
        emissive_channel_to_linear(emissive_srgb[0]),
        emissive_channel_to_linear(emissive_srgb[1]),
        emissive_channel_to_linear(emissive_srgb[2]),
    ];

    [
        key[0]
            + fill[0]
            + rim[0]
            + (env_spec[0] * f_ibl[0] * spec_damp
                + (1.0 - f_ibl[0]) * one_minus_m * albedo[0] * env_irr[0])
                * ibl_shadow
            + em[0],
        key[1]
            + fill[1]
            + rim[1]
            + (env_spec[1] * f_ibl[1] * spec_damp
                + (1.0 - f_ibl[1]) * one_minus_m * albedo[1] * env_irr[1])
                * ibl_shadow
            + em[1],
        key[2]
            + fill[2]
            + rim[2]
            + (env_spec[2] * f_ibl[2] * spec_damp
                + (1.0 - f_ibl[2]) * one_minus_m * albedo[2] * env_irr[2])
                * ibl_shadow
            + em[2],
    ]
}

/// Evaluate Studio PBR and return tone-mapped display sRGB in `0.0..=255.0`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot per-pixel Studio PBR shader returning display sRGB"
)]
pub(super) fn shade_pbr_srgb255(
    base_srgb: [f32; 3],
    emissive_srgb: [f32; 3],
    metallic: f32,
    roughness: f32,
    n: Vec3,
    v: Vec3,
    lights: &StudioLights,
    shadow: f32,
) -> [f32; 3] {
    linear_tonemap_to_srgb255(shade_pbr_linear(
        base_srgb,
        emissive_srgb,
        metallic,
        roughness,
        n,
        v,
        lights,
        shadow,
    ))
}

/// Composite SSR-Lite refracted opaque background + dielectric Fresnel reflection rim + surface PBR.
/// Returns display sRGB in `0.0..=255.0` and the Fresnel reflectivity `[0, 1]`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "per-pixel transmissive glass shader combining refracted background, IOR Fresnel, and Studio IBL"
)]
pub(super) fn shade_transmissive_srgb255(
    refracted_bg_srgb: [f32; 3],
    base_srgb: [f32; 3],
    emissive_srgb: [f32; 3],
    metallic: f32,
    roughness: f32,
    transmission: f32,
    ior: f32,
    n: Vec3,
    v: Vec3,
    lights: &StudioLights,
    shadow: f32,
) -> ([f32; 3], f32) {
    let ior = finite_clamp(ior, 1.0, 3.0, 1.5);
    let trans = finite_clamp(transmission, 0.0, 1.0, 0.0);
    let r = finite_clamp(roughness, 0.04, 1.0, 0.55);
    let m = finite_clamp(metallic, 0.0, 1.0, 0.0);
    let alpha = r * r;
    let a2 = alpha * alpha;
    let k_smith = ((r + 1.0) * (r + 1.0)) * 0.125;

    let ndotv = (n.dot(v) as f32).abs().clamp(1e-4, 1.0);
    let r0_root = (ior - 1.0) / (ior + 1.0);
    let r0 = r0_root * r0_root;
    let fresnel = (r0 + (1.0 - r0) * pow5(1.0 - ndotv)).clamp(0.0, 1.0);

    // Refracted background tinted by linear glass base color (avoiding double tonemap).
    let bg_lin = srgb3_to_linear(refracted_bg_srgb);
    let base_lin = srgb3_to_linear(base_srgb);
    let trans_lin = [
        bg_lin[0] * base_lin[0],
        bg_lin[1] * base_lin[1],
        bg_lin[2] * base_lin[2],
    ];

    // Studio IBL + direct key/fill GGX reflection at Fresnel rim.
    let refl_dir = (n * (2.0 * f64::from(ndotv)) - v).normalized();
    let env_refl = sample_studio_env(refl_dir, r, lights);
    let spec_k = eval_direct_spec(n, v, ndotv, lights.key_dir, [2.45, 2.38, 2.28], a2, k_smith, shadow);
    let spec_f = eval_direct_spec(n, v, ndotv, lights.fill_dir, [0.58, 0.66, 0.78], a2, k_smith, 1.0);
    let refl_tm = [
        tonemap_aces(env_refl[0] + spec_k[0] + spec_f[0]),
        tonemap_aces(env_refl[1] + spec_k[1] + spec_f[1]),
        tonemap_aces(env_refl[2] + spec_k[2] + spec_f[2]),
    ];

    let surf_tm = if trans < 0.999 {
        let s = shade_pbr_linear(base_srgb, [0.0; 3], m, r, n, v, lights, shadow);
        [tonemap_aces(s[0]), tonemap_aces(s[1]), tonemap_aces(s[2])]
    } else {
        [0.0; 3]
    };

    let em_tm = [
        tonemap_aces(emissive_channel_to_linear(emissive_srgb[0])),
        tonemap_aces(emissive_channel_to_linear(emissive_srgb[1])),
        tonemap_aces(emissive_channel_to_linear(emissive_srgb[2])),
    ];

    let w_trans = trans * (1.0 - fresnel);
    let w_surf = (1.0 - trans) * (1.0 - fresnel);
    let out_lin = [
        trans_lin[0] * w_trans + surf_tm[0] * w_surf + refl_tm[0] * fresnel + em_tm[0],
        trans_lin[1] * w_trans + surf_tm[1] * w_surf + refl_tm[1] * fresnel + em_tm[1],
        trans_lin[2] * w_trans + surf_tm[2] * w_surf + refl_tm[2] * fresnel + em_tm[2],
    ];
    let out_srgb = [
        linear_to_srgb(out_lin[0]) * 255.0,
        linear_to_srgb(out_lin[1]) * 255.0,
        linear_to_srgb(out_lin[2]) * 255.0,
    ];
    (out_srgb, fresnel)
}
