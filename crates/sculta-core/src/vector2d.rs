//! Shared outline kernel. Contours are implicitly closed, in Cartesian XY coordinates.
//! Crossing or touching boundaries have no unique manifold extrusion and are refused.

use crate::curves::{make_extrude_2d_with_holes, pt_in_poly_2d};
use crate::{MeshInvariants, PolyMesh};
use std::f64::consts::{FRAC_PI_2, TAU};

pub type Point = (f64, f64);
pub type Contour = Vec<Point>;
pub(crate) const MAX_FACES: usize = 200_000;
pub(crate) const MAX_POINTS: usize = MAX_FACES / 3;
pub(crate) const MAX_CONTOURS: usize = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FillRule {
    EvenOdd,
    #[default]
    NonZero,
}

#[derive(Clone, Copy, Debug)]
pub struct CurveOptions {
    /// Absolute maximum chord deviation, in model units. Takes priority over curve_segs.
    pub chord_tolerance: Option<f64>,
    /// Approximate segments per quarter turn or curved Bezier, from 1 to 256.
    pub curve_segs: usize,
}

impl Default for CurveOptions {
    fn default() -> Self {
        Self {
            chord_tolerance: None,
            curve_segs: 12,
        }
    }
}

pub(crate) fn midpoint(a: Point, b: Point) -> Point {
    ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5)
}

fn distance(a: Point, b: Point) -> f64 {
    (b.0 - a.0).hypot(b.1 - a.1)
}

fn cross(a: Point, b: Point, c: Point) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

// Distance to the finite chord (also catches collinear control points beyond the ends).
fn deviation(p: Point, a: Point, b: Point) -> f64 {
    let (x, y) = (b.0 - a.0, b.1 - a.1);
    let len2 = x * x + y * y;
    if len2 == 0.0 {
        return distance(p, a);
    }
    let t = (((p.0 - a.0) * x + (p.1 - a.1) * y) / len2).clamp(0.0, 1.0);
    distance(p, (a.0 + t * x, a.1 + t * y))
}

pub(crate) fn finite((x, y): Point) -> bool {
    x.is_finite() && y.is_finite()
}

fn push(out: &mut Contour, p: Point) -> Result<(), String> {
    if !finite(p) {
        return Err("non-finite curve coordinate".into());
    }
    if out.len() >= MAX_POINTS {
        return Err("curve exceeds point budget".into());
    }
    out.push(p);
    Ok(())
}

/// Endpoint-parameterized SVG elliptical arc, with axis rotation in degrees.
#[derive(Clone, Copy, Debug)]
pub struct Arc {
    pub radii: Point,
    pub rotation: f64,
    pub large: bool,
    pub sweep: bool,
}

impl CurveOptions {
    pub(crate) fn validate(self) -> Result<(), String> {
        if !(1..=256).contains(&self.curve_segs)
            || self
                .chord_tolerance
                .is_some_and(|t| !t.is_finite() || t <= 0.0)
        {
            return Err(
                "expected positive finite chord tolerance and curve_segs in 1..=256".into(),
            );
        }
        Ok(())
    }

    /// Append a quadratic segment from the current endpoint, using exact degree elevation.
    pub fn quadratic(self, out: &mut Contour, control: Point, end: Point) -> Result<(), String> {
        let start = *out.last().ok_or("quadratic needs a start point")?;
        let elevate = |p: Point| ((p.0 + 2.0 * control.0) / 3.0, (p.1 + 2.0 * control.1) / 3.0);
        self.cubic(out, elevate(start), elevate(end), end)
    }

    /// Subdivide at t=1/2 until the entire control hull is within tolerance.
    pub fn cubic(self, out: &mut Contour, b: Point, c: Point, d: Point) -> Result<(), String> {
        self.validate()?;
        let a = *out.last().ok_or("cubic needs a start point")?;
        let scale = distance(a, b) + distance(b, c) + distance(c, d);
        if !scale.is_finite() {
            return Err("non-finite Bezier".into());
        }
        let tol = self
            .chord_tolerance
            .unwrap_or(scale / (self.curve_segs as f64).powi(2));
        fn split(
            out: &mut Contour,
            [a, b, c, d]: [Point; 4],
            tol: f64,
            depth: usize,
        ) -> Result<(), String> {
            if deviation(b, a, d).max(deviation(c, a, d)) <= tol {
                return push(out, d);
            }
            if depth == 20 {
                return Err("Bezier tolerance requires too many subdivisions".into());
            }
            let (ab, bc, cd) = (midpoint(a, b), midpoint(b, c), midpoint(c, d));
            let (abc, bcd) = (midpoint(ab, bc), midpoint(bc, cd));
            let mid = midpoint(abc, bcd);
            split(out, [a, ab, abc, mid], tol, depth + 1)?;
            split(out, [mid, bcd, cd, d], tol, depth + 1)
        }
        split(out, [a, b, c, d], tol, 0)
    }

    /// Append an elliptical arc following SVG 2 appendix B.2, preserving the exact endpoint.
    pub fn arc(self, out: &mut Contour, arc: Arc, end: Point) -> Result<(), String> {
        self.validate()?;
        let start = *out.last().ok_or("arc needs a start point")?;
        if !finite(start) || !finite(end) || !finite(arc.radii) || !arc.rotation.is_finite() {
            return Err("non-finite arc".into());
        }
        if start == end {
            return Ok(());
        }
        let (mut rx, mut ry) = (arc.radii.0.abs(), arc.radii.1.abs());
        if rx == 0.0 || ry == 0.0 {
            return push(out, end);
        }
        let (s, c) = arc.rotation.to_radians().sin_cos();
        let (dx, dy) = ((start.0 - end.0) * 0.5, (start.1 - end.1) * 0.5);
        let (mut x, mut y) = ((c * dx + s * dy) / rx, (c * dy - s * dx) / ry);
        let r = x.hypot(y);
        if r == 0.0 || !r.is_finite() {
            return Err("ill-conditioned arc".into());
        }
        if r > 1.0 {
            rx *= r;
            ry *= r;
            x /= r;
            y /= r;
        }
        let sign = if arc.large == arc.sweep { -1.0 } else { 1.0 };
        let k = sign * (1.0 - r * r).max(0.0).sqrt() / r;
        let (cx, cy) = (k * y, -k * x);
        let theta = (y - cy).atan2(x - cx);
        let mut delta = (-y - cy).atan2(-x - cx) - theta;
        if arc.sweep && delta < 0.0 {
            delta += TAU;
        }
        if !arc.sweep && delta > 0.0 {
            delta -= TAU;
        }
        // Bounding-circle sagitta also bounds the ellipse after contraction of one axis.
        let step = match self.chord_tolerance {
            Some(tol) => (4.0 * (0.5 * tol / rx.max(ry)).min(1.0).sqrt().asin()).min(FRAC_PI_2),
            None => FRAC_PI_2 / self.curve_segs as f64,
        };
        // Include cardinal extrema of half-ellipses even at custom tolerances.
        let mut n = (delta.abs() / step).ceil().max(1.0) as usize;
        if (delta.abs() - std::f64::consts::PI).abs() < 1e-12 && n % 2 == 1 {
            n = n.saturating_add(1);
        }
        if n > MAX_POINTS.saturating_sub(out.len()) {
            return Err("arc exceeds point budget".into());
        }
        let mid = midpoint(start, end);
        for i in 1..n {
            let (sin, cos) = (theta + delta * i as f64 / n as f64).sin_cos();
            let (px, py) = (rx * (cx + cos), ry * (cy + sin));
            push(out, (mid.0 + c * px - s * py, mid.1 + s * px + c * py))?;
        }
        push(out, end)
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Point,
    max: Point,
}

impl Bounds {
    fn new(points: &[Point]) -> Self {
        let mut bounds = Self {
            min: points[0],
            max: points[0],
        };
        for &(x, y) in points {
            bounds.min.0 = bounds.min.0.min(x);
            bounds.min.1 = bounds.min.1.min(y);
            bounds.max.0 = bounds.max.0.max(x);
            bounds.max.1 = bounds.max.1.max(y);
        }
        bounds
    }

    fn contains(self, other: Self) -> bool {
        self.min.0 <= other.min.0
            && self.min.1 <= other.min.1
            && self.max.0 >= other.max.0
            && self.max.1 >= other.max.1
    }
}

/// Remove coincident points and collinear points lying *between* their neighbors.
/// Reversals are kept so that intersection detection can report them.
pub fn clean_contour(points: &[Point]) -> Result<Contour, String> {
    if points.len() < 3 || points.len() > MAX_POINTS || !points.iter().copied().all(finite) {
        return Err("expected 3 or more finite points within contour budget".into());
    }
    let bounds = Bounds::new(points);
    let eps = distance(bounds.min, bounds.max) * 1e-10;
    let mut result = Vec::with_capacity(points.len());
    for &p in points {
        if result.last().is_some_and(|&q| distance(p, q) <= eps) {
            continue;
        }
        while result.len() >= 2
            && deviation(result[result.len() - 1], result[result.len() - 2], p) <= eps
        {
            result.pop();
        }
        result.push(p);
    }
    let mut first = 0;
    while result.len() - first >= 3 {
        let last = result.len() - 1;
        if deviation(result[last], result[last - 1], result[first]) <= eps {
            result.pop();
        } else if deviation(result[first], result[last], result[first + 1]) <= eps {
            first += 1;
        } else {
            break;
        }
    }
    result.drain(..first);
    if result.len() < 3 {
        return Err("degenerate contour after removing duplicate/collinear points".into());
    }
    Ok(result)
}

// Sweep by left endpoint. Only active edges with overlapping Y intervals need precise tests.
pub(crate) fn check_intersections(rings: &[&[Point]]) -> Result<(), String> {
    struct Edge {
        ring: usize,
        index: usize,
        a: Point,
        b: Point,
        bounds: Bounds,
    }
    let mut edges = Vec::new();
    for (ring, points) in rings.iter().enumerate() {
        for (index, &a) in points.iter().enumerate() {
            let b = points[(index + 1) % points.len()];
            edges.push(Edge {
                ring,
                index,
                a,
                b,
                bounds: Bounds::new(&[a, b]),
            });
        }
    }
    edges.sort_unstable_by(|a, b| a.bounds.min.0.total_cmp(&b.bounds.min.0));
    let mut active: Vec<Edge> = Vec::new();
    let mut work = 0usize;
    for e in edges {
        work += active.len();
        if work > 16_000_000 {
            return Err("contour intersection check exceeds work budget".into());
        }
        active.retain(|f| f.bounds.max.0 >= e.bounds.min.0);
        for f in &active {
            if f.bounds.max.1 < e.bounds.min.1 || e.bounds.max.1 < f.bounds.min.1 {
                continue;
            }
            if e.ring == f.ring {
                let diff = e.index.abs_diff(f.index);
                if diff == 1 || diff + 1 == rings[e.ring].len() {
                    continue;
                }
            }
            let same_side = |a, b, c, d| {
                let (u, v) = (cross(a, b, c), cross(a, b, d));
                u > 0.0 && v > 0.0 || u < 0.0 && v < 0.0
            };
            if !same_side(e.a, e.b, f.a, f.b) && !same_side(f.a, f.b, e.a, e.b) {
                return Err(format!(
                    "self-intersection or touching contours at ring {} edge {} and ring {} edge {}",
                    e.ring, e.index, f.ring, f.index
                ));
            }
        }
        active.push(e);
    }
    Ok(())
}

#[derive(Debug)]
pub struct Region {
    /// Counterclockwise outer boundary.
    pub outer: Contour,
    /// Clockwise direct holes. Islands inside these holes get separate regions.
    pub holes: Vec<Contour>,
}

/// Build a containment forest in descending order of area. A nonzero winding may
/// change without changing fill, in which case no interior wall should be emitted.
pub fn filled_regions(contours: Vec<Contour>, rule: FillRule) -> Result<Vec<Region>, String> {
    if contours.len() > MAX_CONTOURS || contours.iter().map(Vec::len).sum::<usize>() > MAX_POINTS {
        return Err("vector contours exceed point or contour budget".into());
    }
    let rings = contours
        .iter()
        .map(|p| clean_contour(p))
        .collect::<Result<Vec<_>, _>>()?;
    check_intersections(&rings.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
    let mut nodes = Vec::with_capacity(rings.len());
    for ring in &rings {
        let area = ring
            .windows(2)
            .map(|s| cross(ring[0], s[0], s[1]))
            .sum::<f64>();
        if !area.is_finite() || area == 0.0 {
            return Err("degenerate contour area".into());
        }
        nodes.push((area, Bounds::new(ring)));
    }
    let mut order: Vec<usize> = (0..rings.len()).collect();
    order.sort_by(|&a, &b| nodes[b].0.abs().total_cmp(&nodes[a].0.abs()));
    let mut state = vec![(0i32, None); rings.len()];
    let mut regions: Vec<Region> = Vec::new();
    for (pos, &i) in order.iter().enumerate() {
        // The smallest containing ring is the parent, including invisible nonzero boundaries.
        let parent =
            order[..pos].iter().rev().copied().find(|&j| {
                nodes[j].1.contains(nodes[i].1) && pt_in_poly_2d(rings[i][0], &rings[j])
            });
        let (before, mut owner) = parent.map_or((0, None), |j| state[j]);
        let after = match rule {
            FillRule::EvenOdd => 1 - before,
            FillRule::NonZero => before + nodes[i].0.signum() as i32,
        };
        if (before == 0) != (after == 0) {
            let mut boundary = rings[i].clone();
            if (after != 0) != (nodes[i].0 > 0.0) {
                boundary.reverse();
            }
            if after != 0 {
                owner = Some(regions.len());
                regions.push(Region {
                    outer: boundary,
                    holes: Vec::new(),
                });
            } else {
                let idx: usize = owner.take().ok_or("unowned hole")?;
                regions[idx].holes.push(boundary);
            }
        }
        state[i] = (after, owner);
    }
    Ok(regions)
}

/// Extrude each filled island and its immediate holes as one closed solid.
pub fn extrude_contours(
    contours: Vec<Contour>,
    rule: FillRule,
    z0: f64,
    z1: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let regions = filled_regions(contours, rule)?;
    if regions.is_empty() {
        return Err("no filled contours".into());
    }
    let faces = regions
        .iter()
        .map(|region| {
            let n = region.outer.len() + region.holes.iter().map(Vec::len).sum::<usize>();
            n + 2 * (n + 2 * region.holes.len() - 2)
        })
        .sum::<usize>();
    if faces > MAX_FACES {
        return Err("vector extrusion exceeds total face budget".into());
    }
    let mut mesh = PolyMesh::new();
    for region in regions {
        let solid = make_extrude_2d_with_holes(&region.outer, &region.holes, z0, z1, op_id)?;
        mesh.append_mesh(&solid);
    }
    let inv = MeshInvariants::compute(&mesh);
    if !inv.watertight
        || !inv.consistent_winding
        || inv.degenerate_faces != 0
        || !inv.signed_volume.is_finite()
        || inv.signed_volume <= 0.0
    {
        return Err(
            "vector extrusion produced a degenerate solid, check coordinates and tolerance".into(),
        );
    }
    Ok(mesh)
}
