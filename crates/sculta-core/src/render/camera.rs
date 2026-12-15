use super::{OrthoCam, PolyMesh, Vec3};
use serde::Deserialize;
use std::collections::HashMap;

/// Maximum accepted camera image width or height in pixels.
pub const MAX_CAMERA_DIM: usize = 2048;
/// Minimum accepted orthographic vertical span (prevents extreme projection overflow).
pub const MIN_ORTHO_HEIGHT: f64 = 1e-6;
/// Minimum accepted perspective vertical field of view in degrees.
pub const MIN_FOV_Y_DEGREES: f64 = 1e-3;
/// Maximum accepted perspective vertical field of view in degrees.
pub const MAX_FOV_Y_DEGREES: f64 = 179.9;

/// One frame of a camera path, in Sculta's right-handed Z-up scene coordinates.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub width: usize,
    pub height: usize,
    pub ortho_height: Option<f64>,
    pub fov_y_degrees: Option<f64>,
}

impl Camera {
    /// Validate camera dimensions, finite/non-degenerate frame vectors, and projection bounds.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_CAMERA_DIM).contains(&self.width)
            || !(1..=MAX_CAMERA_DIM).contains(&self.height)
        {
            return Err(format!(
                "camera width and height must each be in 1..={MAX_CAMERA_DIM}"
            ));
        }
        let eye = Vec3::from_array(self.eye);
        let target = Vec3::from_array(self.target);
        let up = Vec3::from_array(self.up);
        if !eye.is_finite() || !target.is_finite() || !up.is_finite() {
            return Err("eye, target and up must contain only finite coordinates".into());
        }
        let direction = target - eye;
        if !direction.is_finite() || !direction.len().is_finite() || direction.len() <= 1e-15 {
            return Err("eye and target must define a finite non-zero view direction".into());
        }
        if !up.len().is_finite() || up.len() <= 1e-15 {
            return Err("up must be a finite non-zero vector".into());
        }
        let axes = OrthoCam::from_dir(direction, up.normalized());
        if !axes.right.is_finite() || axes.right.len_sq() < 0.99 {
            return Err("eye, target and up must define a finite camera frame".into());
        }
        let height = self.height as f64;
        match (self.ortho_height, self.fov_y_degrees) {
            (Some(h), None) if h.is_finite() && h >= MIN_ORTHO_HEIGHT && (height / h).is_finite() => {
                Ok(())
            }
            (None, Some(a))
                if a.is_finite()
                    && (MIN_FOV_Y_DEGREES..=MAX_FOV_Y_DEGREES).contains(&a)
                    && (height * 0.5 / (a.to_radians() * 0.5).tan()).is_finite() =>
            {
                Ok(())
            }
            _ => Err(format!(
                "supply exactly one of ortho_height >= {MIN_ORTHO_HEIGHT:e} or fov_y_degrees in [{MIN_FOV_Y_DEGREES:e}, {MAX_FOV_Y_DEGREES}]"
            )),
        }
    }
}

pub(super) struct Frame {
    pub axes: OrthoCam,
    pub eye: Vec3,
    center: [f64; 2],
    scale: f64,
    pub perspective: bool,
    pub near: f64,
    depth_origin: f64,
    depth_span: f64,
}

impl Frame {
    pub fn new(camera: &Camera, mesh: &PolyMesh) -> Result<Self, String> {
        camera.validate()?;
        let eye = Vec3::from_array(camera.eye);
        let direction = Vec3::from_array(camera.target) - eye;
        let axes = OrthoCam::from_dir(direction, Vec3::from_array(camera.up).normalized());
        let height = camera.height as f64;
        let (scale, perspective) = match (camera.ortho_height, camera.fov_y_degrees) {
            (Some(h), None) => (height / h, false),
            (None, Some(a)) => (height * 0.5 / (a.to_radians() * 0.5).tan(), true),
            _ => unreachable!("Camera::validate ensures an exclusive projection"),
        };
        let near = direction.len() * 1e-4;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &p in &mesh.verts {
            if !p.is_finite() {
                return Err("cannot render mesh with non-finite vertex coordinates".into());
            }
            let d = (p - eye).dot(axes.fwd).max(near);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        if perspective {
            // Negative reciprocal eye distance interpolates linearly on screen.
            lo = -1.0 / lo;
            hi = -1.0 / hi;
        }
        Ok(Self {
            axes,
            eye,
            center: [camera.width as f64 * 0.5, height * 0.5],
            scale,
            perspective,
            near,
            // Put the far plane at zero in perspective. When a face crosses the
            // near plane, visible depths otherwise cluster near 1 and rounding
            // can swallow small steps across a scanline. Depth differences
            // and the less-than comparison keep the same scale and direction.
            depth_origin: if perspective { hi } else { lo },
            depth_span: (hi - lo).max(1e-12),
        })
    }

    pub fn distance(&self, p: Vec3) -> f64 {
        (p - self.eye).dot(self.axes.fwd)
    }

    // Invert the perspective mapping at a projected corner. With the far plane
    // at zero, both terms have the same sign, even across a large depth range.
    pub fn reciprocal_distance(&self, depth: f32) -> f64 {
        debug_assert!(self.perspective);
        -(f64::from(depth) * self.depth_span + self.depth_origin)
    }

    pub fn buffer_depth(&self, d: f64) -> f64 {
        let z = if self.perspective { -1.0 / d } else { d };
        (z - self.depth_origin) / self.depth_span
    }

    pub fn project(&self, p: Vec3) -> [f64; 3] {
        let offset = p - self.eye;
        let d = offset.dot(self.axes.fwd);
        let s = if self.perspective {
            self.scale / d
        } else {
            self.scale
        };
        [
            self.center[0] + offset.dot(self.axes.right) * s,
            self.center[1] - offset.dot(self.axes.up) * s,
            d,
        ]
    }

    // Clip against the near plane. Keep shared intersections
    // indexed so the feature-edge pass does not outline triangle boundaries.
    pub fn clip(&self, mesh: &PolyMesh) -> Option<PolyMesh> {
        if mesh.verts.iter().all(|&p| self.distance(p) >= self.near) {
            return None;
        }
        let mut out = PolyMesh::new();
        out.materials = mesh.materials.clone();
        out.smooth_angle_deg = mesh.smooth_angle_deg;
        out.weighted_normals = mesh.weighted_normals;
        out.verts = mesh.verts.clone();
        let mut intersections = HashMap::new();
        for (i, face) in mesh.faces.iter().enumerate() {
            if face
                .verts
                .iter()
                .all(|&v| self.distance(mesh.verts[v]) >= self.near)
            {
                out.faces.push(face.clone());
                continue;
            }
            // Intersections share positions, but each face owns its corner colours and UVs.
            let has_colors = face.colors.len() == face.verts.len();
            let has_uvs = face.uvs.len() == face.verts.len();
            for tri in mesh.triangulate_face_corners(i) {
                let mut colors = Vec::new();
                let mut uvs = Vec::new();
                let mut clipped = smallvec::SmallVec::<[usize; 4]>::new();
                for (u, v) in tri.into_iter().zip([tri[1], tri[2], tri[0]]) {
                    let (a, b) = (face.verts[u], face.verts[v]);
                    let (p, q) = (mesh.verts[a], mesh.verts[b]);
                    let (da, db) = (self.distance(p), self.distance(q));
                    if da >= self.near {
                        clipped.push(a);
                        if has_colors {
                            colors.push(face.colors[u]);
                        }
                        if has_uvs {
                            uvs.push(face.uvs[u]);
                        }
                    }
                    if (da < self.near && db > self.near) || (da > self.near && db < self.near) {
                        let t = (self.near - da) / (db - da);
                        let k = crate::mesh::edge_key(a, b);
                        clipped.push(
                            *intersections
                                .entry(k)
                                .or_insert_with(|| out.add_vert(p + (q - p) * t)),
                        );
                        if has_colors {
                            let (x, y) = (face.colors[u], face.colors[v]);
                            colors.push(std::array::from_fn(|j| x[j] + (y[j] - x[j]) * t as f32));
                        }
                        if has_uvs {
                            let (x, y) = (face.uvs[u], face.uvs[v]);
                            uvs.push([
                                x[0] + (y[0] - x[0]) * t as f32,
                                x[1] + (y[1] - x[1]) * t as f32,
                            ]);
                        }
                    }
                }
                if clipped.len() >= 3 {
                    let index = out.add_face(clipped, face.op_id, None);
                    out.faces[index].mat_id = face.mat_id;
                    out.faces[index].colors = colors;
                    out.faces[index].uvs = uvs;
                }
            }
        }
        out.compact_unused_verts();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_keeps_face_local_rgba_on_a_shared_edge() {
        let mut mesh = PolyMesh::new();
        let a = mesh.add_vert(Vec3::new(-1., 0., 0.));
        let b = mesh.add_vert(Vec3::new(1., 2., 0.));
        let c = mesh.add_vert(Vec3::new(-1., 2., 1.));
        let d = mesh.add_vert(Vec3::new(1., 0., -1.));
        let red = [1., 0., 0., 0.];
        let blue = [0., 0., 1., 1.];
        let green = [0., 1., 0., 1.];
        let first = mesh.add_face(vec![a, b, c], 3, None);
        mesh.faces[first].colors = vec![red, blue, green];
        let second = mesh.add_face(vec![b, a, d], 4, None);
        mesh.faces[second].colors = vec![green; 3];
        mesh.faces[second].mat_id = 1;

        // The near plane at y = 1 bisects both crossing edges of each triangle.
        let camera = Camera {
            eye: [0.; 3],
            target: [0., 10000., 0.],
            up: [0., 0., 1.],
            width: 128,
            height: 128,
            ortho_height: None,
            fov_y_degrees: Some(90.),
        };
        let cut = Frame::new(&camera, &mesh)
            .expect("valid camera")
            .clip(&mesh)
            .expect("near plane cuts mesh");
        let (quad, tri) = (&cut.faces[0], &cut.faces[1]);
        assert_eq!(quad.verts[0], tri.verts[1]);
        assert_eq!(
            quad.colors,
            [[0.5, 0., 0.5, 0.5], blue, green, [0.5, 0.5, 0., 0.5]]
        );
        assert_eq!(tri.colors, [green; 3]);
        assert_eq!((tri.op_id, tri.mat_id), (4, 1));
    }

    #[test]
    fn clip_interpolates_face_local_uvs_across_near_plane() {
        let mut mesh = PolyMesh::new();
        let a = mesh.add_vert(Vec3::new(-1., 0., 0.));
        let b = mesh.add_vert(Vec3::new(1., 2., 0.));
        let c = mesh.add_vert(Vec3::new(-1., 2., 1.));
        let d = mesh.add_vert(Vec3::new(1., 0., -1.));
        let first = mesh.add_face(vec![a, b, c], 3, None);
        mesh.faces[first].uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let second = mesh.add_face(vec![b, a, d], 4, None);
        mesh.faces[second].uvs = vec![[0.2, 0.8], [0.8, 0.2], [0.5, 0.5]];

        let camera = Camera {
            eye: [0.; 3],
            target: [0., 10000., 0.],
            up: [0., 0., 1.],
            width: 128,
            height: 128,
            ortho_height: None,
            fov_y_degrees: Some(90.),
        };
        let cut = Frame::new(&camera, &mesh)
            .expect("valid camera")
            .clip(&mesh)
            .expect("near plane cuts mesh");
        let (quad, tri) = (&cut.faces[0], &cut.faces[1]);
        assert_eq!(quad.uvs.len(), quad.verts.len());
        assert_eq!(tri.uvs.len(), tri.verts.len());
        assert_eq!(quad.uvs, [[0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.5]]);
        // Second triangle keeps vertex `b` ([0.2, 0.8]) and bisects edges (b,a) and (b,d).
        assert_eq!(tri.uvs[0], [0.2, 0.8]);
        assert!((tri.uvs[1][0] - 0.5).abs() < 1e-6 && (tri.uvs[1][1] - 0.5).abs() < 1e-6);
        assert!((tri.uvs[2][0] - 0.35).abs() < 1e-6 && (tri.uvs[2][1] - 0.65).abs() < 1e-6);
    }
}
