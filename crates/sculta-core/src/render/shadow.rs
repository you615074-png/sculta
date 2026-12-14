//! 512x512 orthographic directional shadow map with normal-slope bias and 2x2 PCF soft shadows.

use super::{raster_order, TriCoverage};
use crate::math::Vec3;
use crate::simd::F32x4;

/// Fixed shadow map resolution per view (512x512).
pub(super) const SHADOW_RES: usize = 512;

/// Reusable orthographic shadow map rendered from the primary key light direction.
pub(super) struct ShadowMap {
    res: usize,
    depth: Vec<f32>,
    proj: Vec<[f32; 3]>,
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from light toward scene (-key_dir)
    u_min: f64,
    v_max: f64,
    d_min: f64,
    inv_u_span: f64,
    inv_v_span: f64,
    inv_d_span: f64,
    texel_world: f64,
    valid: bool,
}

impl ShadowMap {
    pub(super) const fn empty() -> Self {
        Self {
            res: SHADOW_RES,
            depth: Vec::new(),
            proj: Vec::new(),
            right: Vec3::X,
            up: Vec3::Y,
            fwd: Vec3::Z,
            u_min: 0.0,
            v_max: 0.0,
            d_min: 0.0,
            inv_u_span: 1.0,
            inv_v_span: 1.0,
            inv_d_span: 1.0,
            texel_world: 0.0,
            valid: false,
        }
    }

    /// Build a 512x512 orthographic depth map from `key_dir` (which points from scene toward light).
    /// Only opaque triangles cast shadows.
    pub(super) fn build(&mut self, verts: &[Vec3], opaque_tris: &[[usize; 3]], key_dir: Vec3) {
        self.res = SHADOW_RES;
        let len = self.res * self.res;
        if self.depth.len() != len {
            self.depth.resize(len, 2.0);
        }
        self.depth.fill(2.0);
        self.valid = false;

        if verts.is_empty() || opaque_tris.is_empty() {
            return;
        }

        let fwd = (-key_dir).normalized();
        if fwd.len_sq() < 0.5 {
            return;
        }
        let up_ref = if fwd.z.abs() > 0.95 { Vec3::Y } else { Vec3::Z };
        let right = fwd.cross(up_ref).normalized();
        let up = right.cross(fwd).normalized();

        let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &p in verts {
            let u = p.dot(right);
            let v = p.dot(up);
            let d = p.dot(fwd);
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
            d_min = d_min.min(d);
            d_max = d_max.max(d);
        }
        if !u_min.is_finite() || !v_min.is_finite() || !d_min.is_finite() {
            return;
        }

        // Small padding keeps silhouettes strictly inside [0, res).
        let u_pad = ((u_max - u_min) * 0.03).max(1e-3);
        let v_pad = ((v_max - v_min) * 0.03).max(1e-3);
        let d_pad = ((d_max - d_min) * 0.03).max(1e-3);
        u_min -= u_pad;
        u_max += u_pad;
        v_min -= v_pad;
        v_max += v_pad;
        d_min -= d_pad;
        d_max += d_pad;

        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let d_span = (d_max - d_min).max(1e-4);
        let inv_u_span = 1.0 / u_span;
        let inv_v_span = 1.0 / v_span;
        let inv_d_span = 1.0 / d_span;
        let res_f = self.res as f64;

        self.right = right;
        self.up = up;
        self.fwd = fwd;
        self.u_min = u_min;
        self.v_max = v_max;
        self.d_min = d_min;
        self.inv_u_span = inv_u_span;
        self.inv_v_span = inv_v_span;
        self.inv_d_span = inv_d_span;
        self.texel_world = u_span.max(v_span) / res_f;
        self.valid = true;

        if self.proj.len() != verts.len() {
            self.proj.resize(verts.len(), [0.0; 3]);
        }
        for (dst, &p) in self.proj.iter_mut().zip(verts) {
            let sx = (p.dot(right) - u_min) * inv_u_span * res_f;
            let sy = (v_max - p.dot(up)) * inv_v_span * res_f;
            let sz = (p.dot(fwd) - d_min) * inv_d_span;
            *dst = [sx as f32, sy as f32, sz as f32];
        }

        let res_i = self.res as i32;
        for &[i0, i1, i2] in opaque_tris {
            let p0 = self.proj[i0];
            let p1 = self.proj[i1];
            let p2 = self.proj[i2];
            raster_depth_tri(&mut self.depth, self.res, res_i, p0, p1, p2);
        }
    }

    /// Evaluate 2x2 PCF visibility in `[0.0, 1.0]` (`1.0` = fully lit, `0.0` = fully occluded)
    /// using normal-offset + slope-scaled depth bias.
    #[inline]
    pub(super) fn sample_pcf(&self, world_pos: Vec3, world_n: Vec3, key_dir: Vec3) -> f32 {
        if !self.valid {
            return 1.0;
        }
        let ndotl = world_n.dot(key_dir);
        if ndotl <= 1e-4 {
            return 0.0;
        }
        let slope = (1.0 - ndotl.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        // Normal-offset bias prevents self-shadowing acne on curved and grazing faces.
        let n_offset = self.texel_world * (0.65 + 1.45 * slope);
        let biased = world_pos + world_n * n_offset;

        let res_f = self.res as f64;
        let lx = ((biased.dot(self.right) - self.u_min) * self.inv_u_span * res_f) as f32;
        let ly = ((self.v_max - biased.dot(self.up)) * self.inv_v_span * res_f) as f32;
        let lz = ((biased.dot(self.fwd) - self.d_min) * self.inv_d_span) as f32;

        if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
            return 1.0;
        }
        let limit = self.res as f32;
        if lx < 0.0 || ly < 0.0 || lx >= limit || ly >= limit {
            return 1.0;
        }

        let base_bias = ((1.25 * self.texel_world * self.inv_d_span) as f32).clamp(0.001, 0.02);
        let depth_bias = base_bias + (slope as f32) * 0.003;
        let cmp_z = lz - depth_bias;

        let fx = lx - 0.5;
        let fy = ly - 0.5;
        let max_idx = (self.res - 2) as f32;
        let x0 = fx.floor().clamp(0.0, max_idx) as usize;
        let y0 = fy.floor().clamp(0.0, max_idx) as usize;
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);

        let row0 = y0 * self.res;
        let row1 = row0 + self.res;
        let v00 = if cmp_z <= self.depth[row0 + x0] { 1.0 } else { 0.0 };
        let v10 = if cmp_z <= self.depth[row0 + x0 + 1] { 1.0 } else { 0.0 };
        let v01 = if cmp_z <= self.depth[row1 + x0] { 1.0 } else { 0.0 };
        let v11 = if cmp_z <= self.depth[row1 + x0 + 1] { 1.0 } else { 0.0 };

        (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
    }
}

/// Fast depth-only 4-wide SIMD triangle rasterizer for the shadow map.
fn raster_depth_tri(
    zbuf: &mut [f32],
    res: usize,
    res_i: i32,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
) {
    let order = raster_order(p0[2], p1[2], p2[2]);
    let [p0, p1, p2] = order.map(|i| [p0, p1, p2][i]);
    let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
    let abs_area = area.abs();
    if abs_area < 1e-4 {
        return;
    }

    let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).max(0);
    let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).min(res_i - 1);
    let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).max(0);
    let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).min(res_i - 1);
    if x0 > x1 || y0 > y1 {
        return;
    }

    let sign = area.signum();
    let inv_area_s = 1.0 / abs_area;
    let e1_dx = (p2[1] - p0[1]) * sign;
    let e1_dy = (p0[0] - p2[0]) * sign;
    let e2_dx = (p0[1] - p1[1]) * sign;
    let e2_dy = (p1[0] - p0[0]) * sign;

    let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
    let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
    let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
    let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

    let px0 = x0 as f32 + 0.5;
    let py0 = y0 as f32 + 0.5;
    let w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
    let w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
    let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;

    let dz_dx4 = F32x4::splat(dz_dx * 4.0);
    let x0u = x0 as usize;
    let x1u = x1 as usize;
    let Some(mut coverage) = TriCoverage::new(p0, p1, p2, y0) else {
        return;
    };

    for y in y0..=y1 {
        if let Some((sx0, sx1)) = coverage.next_span(x0, x1) {
            let (s0, s1) = (sx0 - x0u, sx1 - x0u);
            let row = y as usize * res;
            let z_slice = &mut zbuf[row + x0u..=row + x1u];
            let mut dx = s0;
            let end = s1 + 1;
            if dx + 4 <= end {
                let mut z_v = F32x4::step_from(z_row + s0 as f32 * dz_dx, dz_dx);
                while dx + 4 <= end {
                    let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                    let pass = z_v.lt(zcur);
                    if pass.any() {
                        F32x4::select(pass, z_v, zcur).store_slice(&mut z_slice[dx..dx + 4]);
                    }
                    z_v = z_v + dz_dx4;
                    dx += 4;
                }
            }
            if dx < end {
                let mut z = z_row + dx as f32 * dz_dx;
                while dx < end {
                    if z < z_slice[dx] {
                        z_slice[dx] = z;
                    }
                    z += dz_dx;
                    dx += 1;
                }
            }
        }
        z_row += dz_dy;
    }
}
