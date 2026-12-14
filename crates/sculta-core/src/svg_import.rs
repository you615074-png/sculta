//! Filled SVG geometry, without a DOM, filesystem access, CSS engine, strokes or external resources.
//! Viewports use CSS pixels (one model unit per px). Y is reflected about the viewport
//! midline, or negated in an unbounded document. Subpaths automatically close for fill.

use crate::vector2d::{
    self, Arc, Contour, CurveOptions, FillRule, Point, MAX_CONTOURS, MAX_POINTS,
};
use crate::PolyMesh;
use std::fmt::Write;

struct Numbers<'a>(&'a str);

impl Numbers<'_> {
    fn peek(&mut self) -> Option<u8> {
        self.0 = self
            .0
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == ',');
        self.0.as_bytes().first().copied()
    }

    fn num(&mut self) -> Result<f64, String> {
        self.peek();
        let bytes = self.0.as_bytes();
        let signed = |i| usize::from(matches!(bytes.get(i), Some(b'+' | b'-')));
        let mut i = signed(0);
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if bytes.get(i) == Some(&b'.') {
            i += 1;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        }
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            i += 1;
            i += signed(i);
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        }
        let value = self.0[..i]
            .parse::<f64>()
            .map_err(|_| "SVG expected a number")?;
        if !value.is_finite() {
            return Err("SVG number must be finite".into());
        }
        self.0 = &self.0[i..];
        Ok(value)
    }

    fn flag(&mut self) -> Result<bool, String> {
        let Some(flag @ (b'0' | b'1')) = self.peek() else {
            return Err("SVG arc flags must be 0 or 1".into());
        };
        self.0 = &self.0[1..];
        Ok(flag == b'1')
    }

    fn pair(&mut self, origin: Point) -> Result<Point, String> {
        Ok((origin.0 + self.num()?, origin.1 + self.num()?))
    }
}

/// Read SVG path data in its original coordinate system. Also used for the compact ASCII font.
pub fn parse_path(data: &str, curves: CurveOptions) -> Result<Vec<Contour>, String> {
    curves.validate()?;
    let mut s = Numbers(data);
    let mut paths = Vec::new();
    let mut path = Contour::new();
    let mut current = (0.0, 0.0);
    let mut cmd = 0;
    let mut quadratic = None;
    let mut cubic = None;
    let mut count = 0;
    let mut moved = false;
    let reflect =
        |p: Point, ctrl: Option<Point>| ctrl.map_or(p, |q| (2.0 * p.0 - q.0, 2.0 * p.1 - q.1));
    while let Some(ch) = s.peek() {
        if ch.is_ascii_alphabetic() {
            cmd = ch;
            s.0 = &s.0[1..];
        }
        let relative = cmd.is_ascii_lowercase();
        let origin = if relative { current } else { (0., 0.) };
        let (q, c) = (quadratic.take(), cubic.take());
        let op = cmd.to_ascii_uppercase();
        if op != b'M' && !moved {
            return Err("SVG path must start with moveto".into());
        }
        if op == b'M' || op == b'Z' {
            if op == b'Z' {
                current = path
                    .first()
                    .copied()
                    .ok_or("SVG closepath without subpath")?;
                cmd = 0;
            }
            count += path.len();
            if path.len() >= 3 {
                paths.push(std::mem::take(&mut path));
            }
            path.clear();
            if op == b'M' {
                moved = true;
                current = s.pair(origin)?;
                path.push(current);
                cmd = if relative { b'l' } else { b'L' };
            }
        } else {
            if path.is_empty() {
                path.push(current);
            }
            match op {
                b'L' => path.push(s.pair(origin)?),
                b'H' => path.push((origin.0 + s.num()?, current.1)),
                b'V' => path.push((current.0, origin.1 + s.num()?)),
                b'C' | b'S' => {
                    let c1 = if op == b'C' {
                        s.pair(origin)?
                    } else {
                        reflect(current, c)
                    };
                    let c2 = s.pair(origin)?;
                    curves.cubic(&mut path, c1, c2, s.pair(origin)?)?;
                    cubic = Some(c2);
                }
                b'Q' | b'T' => {
                    let ctrl = if op == b'Q' {
                        s.pair(origin)?
                    } else {
                        reflect(current, q)
                    };
                    curves.quadratic(&mut path, ctrl, s.pair(origin)?)?;
                    quadratic = Some(ctrl);
                }
                b'A' => {
                    let arc = Arc {
                        radii: s.pair((0., 0.))?,
                        rotation: s.num()?,
                        large: s.flag()?,
                        sweep: s.flag()?,
                    };
                    curves.arc(&mut path, arc, s.pair(origin)?)?;
                }
                _ => {
                    return Err(format!(
                        "SVG unsupported or missing path command '{}'",
                        cmd as char
                    ))
                }
            }
            current = *path.last().ok_or("empty SVG path segment")?;
        }
        if count + path.len() > MAX_POINTS || paths.len() > MAX_CONTOURS {
            return Err("SVG path exceeds contour budget".into());
        }
    }
    if path.len() >= 3 {
        paths.push(path);
    }
    Ok(paths)
}

// SVG column-vector convention [a c e; b d f; 0 0 1].
#[derive(Clone, Copy)]
struct Matrix(f64, f64, f64, f64, f64, f64);

impl Matrix {
    const ID: Self = Self(1., 0., 0., 1., 0., 0.);

    fn translate(x: f64, y: f64) -> Self {
        Self(1., 0., 0., 1., x, y)
    }

    fn apply(self, (x, y): Point) -> Point {
        (
            self.0 * x + self.2 * y + self.4,
            self.1 * x + self.3 * y + self.5,
        )
    }

    fn times(self, Self(a, b, c, d, e, f): Self) -> Self {
        let (x, y) = self.apply((e, f));
        Self(
            self.0 * a + self.2 * b,
            self.1 * a + self.3 * b,
            self.0 * c + self.2 * d,
            self.1 * c + self.3 * d,
            x,
            y,
        )
    }

    fn parse(mut data: &str) -> Result<Self, String> {
        let mut result = Self::ID;
        while !data.trim().is_empty() {
            let (name, tail) = data.split_once('(').ok_or("SVG transform missing '('")?;
            let (args, tail) = tail.split_once(')').ok_or("SVG transform missing ')'")?;
            data = tail.trim_start_matches(|c: char| c == ',' || c.is_ascii_whitespace());
            let mut s = Numbers(args);
            let mut values = Vec::new();
            while s.peek().is_some() {
                if values.len() >= 6 {
                    return Err("too many SVG transform arguments".into());
                }
                values.push(s.num()?);
            }
            let matrix = match (name.trim(), values.as_slice()) {
                ("matrix", &[a, b, c, d, e, f]) => Self(a, b, c, d, e, f),
                ("translate", &[x]) => Self::translate(x, 0.),
                ("translate", &[x, y]) => Self::translate(x, y),
                ("scale", &[k]) => Self(k, 0., 0., k, 0., 0.),
                ("scale", &[x, y]) => Self(x, 0., 0., y, 0., 0.),
                ("rotate", &[deg]) | ("rotate", &[deg, _, _]) => {
                    let (s, c) = deg.to_radians().sin_cos();
                    let rotation = Self(c, s, -s, c, 0., 0.);
                    if let &[_, x, y] = values.as_slice() {
                        Self::translate(x, y)
                            .times(rotation)
                            .times(Self::translate(-x, -y))
                    } else {
                        rotation
                    }
                }
                ("skewX", &[deg]) => Self(1., 0., deg.to_radians().tan(), 1., 0., 0.),
                ("skewY", &[deg]) => Self(1., deg.to_radians().tan(), 0., 1., 0., 0.),
                _ => return Err(format!("invalid SVG transform '{name}'")),
            };
            result = result.times(matrix);
        }
        Ok(result)
    }
}

struct Tag<'a> {
    name: &'a str,
    attrs: Vec<(&'a str, &'a str)>,
    closing: bool,
    empty: bool,
}

impl<'a> Tag<'a> {
    // Consume an entire quoted value before looking for '>', even for ignored attributes.
    fn next(xml: &mut &'a str) -> Result<Option<Self>, String> {
        loop {
            let Some((_, rest)) = xml.split_once('<') else {
                return Ok(None);
            };
            if rest.starts_with("!--") || rest.starts_with('?') || rest.starts_with("![CDATA[") {
                let end = if rest.starts_with("!--") {
                    "-->"
                } else if rest.starts_with('?') {
                    "?>"
                } else {
                    "]]>"
                };
                *xml = rest.split_once(end).ok_or("unterminated SVG markup")?.1;
                continue;
            }
            if rest.starts_with('!') {
                return Err("SVG document types and entities are unsupported".into());
            }
            let closing = rest.starts_with('/');
            let rest = rest.strip_prefix('/').unwrap_or(rest);
            let end = rest
                .find(|c: char| c.is_ascii_whitespace() || c == '/' || c == '>')
                .ok_or("incomplete SVG tag")?;
            if end == 0 {
                return Err("missing SVG tag name".into());
            }
            let name = &rest[..end];
            let mut tail = rest[end..].trim_start();
            let mut attrs = Vec::new();
            while !tail.starts_with('>') && !tail.starts_with("/>") {
                if attrs.len() >= 256 || closing {
                    return Err("invalid SVG attribute list".into());
                }
                let n = tail
                    .find(|c: char| c.is_ascii_whitespace() || matches!(c, '=' | '>' | '/'))
                    .ok_or("missing SVG attribute")?;
                let key = &tail[..n];
                if key.is_empty() || attrs.iter().any(|&(k, _)| k == key) {
                    return Err("missing or duplicate SVG attribute".into());
                }
                tail = tail[n..]
                    .trim_start()
                    .strip_prefix('=')
                    .ok_or("expected '=' in SVG attribute")?
                    .trim_start();
                let quote = tail
                    .chars()
                    .next()
                    .filter(|&c| c == '\'' || c == '"')
                    .ok_or("SVG attribute must be quoted")?;
                let (value, rest) = tail[1..]
                    .split_once(quote)
                    .ok_or("unclosed SVG attribute")?;
                attrs.push((key, value));
                tail = rest.trim_start();
            }
            let empty = tail.starts_with('/');
            if empty && closing {
                return Err("invalid SVG closing tag".into());
            }
            *xml = &tail[1 + usize::from(empty)..];
            return Ok(Some(Self {
                name,
                attrs,
                closing,
                empty,
            }));
        }
    }

    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.trim())
    }

    fn property(&self, key: &str) -> Option<&str> {
        self.attr("style")
            .and_then(|style| {
                style
                    .rsplit(';')
                    .filter_map(|s| s.split_once(':'))
                    .find(|(k, _)| k.trim() == key)
                    .map(|(_, v)| v.trim())
            })
            .or_else(|| self.attr(key))
    }

    fn length(&self, key: &str, default: f64) -> Result<f64, String> {
        let Some(value) = self.attr(key) else {
            return Ok(default);
        };
        let mut s = Numbers(value);
        let number = s.num()?;
        let factor = match s.0.trim() {
            "" | "px" => 1.,
            "mm" => 96. / 25.4,
            "cm" => 96. / 2.54,
            "in" => 96.,
            "pt" => 96. / 72.,
            "pc" => 16.,
            "%" if matches!(key, "width" | "height") && self.name == "svg" && default > 0.0 => {
                default / 100.
            }
            unit => return Err(format!("unsupported SVG unit '{unit}'")),
        };
        Ok(number * factor)
    }

    fn viewport(&self) -> Result<Matrix, String> {
        let (x, y, w, h) = if let Some(data) = self.attr("viewBox") {
            let mut s = Numbers(data);
            let (x, y) = s.pair((0., 0.))?;
            let (w, h) = s.pair((0., 0.))?;
            if w <= 0. || h <= 0. || s.peek().is_some() {
                return Err("invalid SVG viewBox".into());
            }
            (x, y, w, h)
        } else {
            (0., 0., 0., 0.)
        };
        let width = self.length("width", w)?;
        let height = self.length("height", h)?;
        if width < 0. || height < 0. || (w > 0. && (width == 0. || height == 0.)) {
            return Err("invalid SVG viewport".into());
        }
        if w == 0. {
            return Ok(Matrix(1., 0., 0., -1., 0., height));
        }
        let (mut sx, mut sy) = (width / w, height / h);
        let (mut ox, mut oy) = (0., 0.);
        let mode = self.attr("preserveAspectRatio").unwrap_or("xMidYMid meet");
        if mode != "none" {
            let align = mode
                .split_ascii_whitespace()
                .next()
                .ok_or("invalid preserveAspectRatio")?;
            sx = if mode.ends_with("slice") {
                sx.max(sy)
            } else {
                sx.min(sy)
            };
            sy = sx;
            let offset = |size: f64, min: &str, max: &str| {
                if align.contains(min) {
                    0.
                } else if align.contains(max) {
                    size
                } else {
                    size * 0.5
                }
            };
            ox = offset(width - w * sx, "xMin", "xMax");
            oy = offset(height - h * sy, "YMin", "YMax");
        }
        Ok(Matrix(sx, 0., 0., -sy, ox - x * sx, height - oy + y * sy))
    }

    fn contours(&self, name: &str, curves: CurveOptions) -> Result<Vec<Contour>, String> {
        let get = |key| self.length(key, 0.);
        match name {
            "path" => parse_path(self.attr("d").unwrap_or(""), curves),
            "polygon" | "polyline" => {
                let mut s = Numbers(self.attr("points").unwrap_or(""));
                let mut path = Vec::new();
                while s.peek().is_some() {
                    if path.len() >= MAX_POINTS {
                        return Err("SVG polygon exceeds point budget".into());
                    }
                    path.push(s.pair((0., 0.))?);
                }
                Ok(if path.len() >= 3 {
                    vec![path]
                } else {
                    Vec::new()
                })
            }
            "circle" | "ellipse" => {
                let (x, y) = (get("cx")?, get("cy")?);
                let (rx, ry) = if name == "circle" {
                    let r = get("r")?;
                    (r, r)
                } else {
                    (get("rx")?, get("ry")?)
                };
                if rx <= 0. || ry <= 0. {
                    return Err("SVG ellipse needs positive radii".into());
                }
                let arc = Arc {
                    radii: (rx, ry),
                    rotation: 0.,
                    large: false,
                    sweep: true,
                };
                let mut path = vec![(x + rx, y)];
                curves.arc(&mut path, arc, (x - rx, y))?;
                curves.arc(&mut path, arc, (x + rx, y))?;
                Ok(vec![path])
            }
            "rect" => {
                let (x, y, w, h) = (get("x")?, get("y")?, get("width")?, get("height")?);
                let rx = self.length("rx", get("ry")?)?.min(w / 2.);
                let ry = self.length("ry", get("rx")?)?.min(h / 2.);
                if w <= 0. || h <= 0. || rx < 0. || ry < 0. {
                    return Err("invalid SVG rect size or radii".into());
                }
                if rx == 0. || ry == 0. {
                    return Ok(vec![vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h)]]);
                }
                let arc = Arc {
                    radii: (rx, ry),
                    rotation: 0.,
                    large: false,
                    sweep: true,
                };
                let mut path = Vec::new();
                for (start, end) in [
                    ((x + w - rx, y), (x + w, y + ry)),
                    ((x + w, y + h - ry), (x + w - rx, y + h)),
                    ((x + rx, y + h), (x, y + h - ry)),
                    ((x, y + ry), (x + rx, y)),
                ] {
                    path.push(start);
                    curves.arc(&mut path, arc, end)?;
                }
                Ok(vec![path])
            }
            _ => Err(format!("unsupported SVG geometry <{name}>")),
        }
    }
}

#[derive(Clone, Copy)]
struct Context {
    matrix: Matrix,
    rule: FillRule,
    fill: bool,
    hidden: bool,
}

/// Import a UTF-8 SVG document as a filled solid at Z = 0..depth.
pub fn import_svg_bytes(bytes: &[u8], depth: f64, op_id: u32) -> Result<PolyMesh, String> {
    import_svg_bytes_with_options(bytes, depth, CurveOptions::default(), op_id)
}

/// Import with custom curve accuracy. Each element's fill rule is applied independently.
/// Disjoint or nested elements are supported. Intersecting outlines require a union first.
pub fn import_svg_bytes_with_options(
    bytes: &[u8],
    depth: f64,
    curves: CurveOptions,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if bytes.len() > 8 * 1024 * 1024 {
        return Err("SVG exceeds 8 MiB".into());
    }
    if !depth.is_finite() || depth <= 0. {
        return Err("SVG depth must be finite and positive".into());
    }
    curves.validate()?;
    let mut xml = std::str::from_utf8(bytes).map_err(|_| "SVG must be UTF-8")?;
    let mut stack: Vec<(&str, Context)> = Vec::new();
    let mut rings = Vec::new();
    let mut total = 0;
    let mut root = false;
    while let Some(tag) = Tag::next(&mut xml)? {
        if tag.closing {
            if stack.pop().map(|entry| entry.0) != Some(tag.name) {
                return Err(format!("mismatched SVG end tag </{}>", tag.name));
            }
            continue;
        }
        let name = tag.name.rsplit(':').next().unwrap_or(tag.name);
        let mut context = if let Some(&(_, parent)) = stack.last() {
            parent
        } else {
            if root || name != "svg" {
                return Err("expected a single SVG root".into());
            }
            root = true;
            Context {
                matrix: tag.viewport()?,
                rule: FillRule::NonZero,
                fill: true,
                hidden: false,
            }
        };
        context.hidden |= matches!(
            name,
            "defs"
                | "metadata"
                | "desc"
                | "title"
                | "clipPath"
                | "mask"
                | "symbol"
                | "style"
                | "script"
        ) || tag.property("display") == Some("none")
            || tag.property("visibility") == Some("hidden");
        if !context.hidden {
            if let Some(rule) = tag.property("fill-rule") {
                context.rule = match rule {
                    "evenodd" => FillRule::EvenOdd,
                    "nonzero" => FillRule::NonZero,
                    "inherit" => context.rule,
                    _ => return Err("invalid SVG fill-rule".into()),
                };
            }
            if let Some(fill) = tag.property("fill").filter(|&v| v != "inherit") {
                context.fill = fill != "none";
            }
            if let Some(data) = tag.attr("transform") {
                context.matrix = context.matrix.times(Matrix::parse(data)?);
            }
            if context.fill && !matches!(name, "svg" | "g" | "a" | "line") {
                let Matrix(a, b, c, d, _, _) = context.matrix;
                // Largest singular value bounds the stretch of every transformed chord.
                let stretch = 0.5 * ((a + d).hypot(b - c) + (a - d).hypot(b + c));
                let local = CurveOptions {
                    chord_tolerance: curves.chord_tolerance.map(|t| t / stretch),
                    ..curves
                };
                let mut contours = tag.contours(name, local)?;
                for point in contours.iter_mut().flatten() {
                    *point = context.matrix.apply(*point);
                }
                total += contours.iter().map(Vec::len).sum::<usize>();
                if total > MAX_POINTS || rings.len() + contours.len() > MAX_CONTOURS {
                    return Err("SVG exceeds total contour budget".into());
                }
                // Normalize each element before combining them to avoid winding cancellation
                // between unrelated shapes, including shapes under a reflection.
                for region in vector2d::filled_regions(contours, context.rule)? {
                    rings.push(region.outer);
                    rings.extend(region.holes);
                }
            }
        }
        if !tag.empty {
            if stack.len() >= 128 {
                return Err("SVG nesting exceeds 128 elements".into());
            }
            stack.push((tag.name, context));
        }
    }
    if !stack.is_empty() {
        return Err("unclosed SVG element".into());
    }
    vector2d::extrude_contours(rings, FillRule::NonZero, 0., depth, op_id)
}

/// Write one horizontal section as a filled, even-odd SVG path. The section report
/// exposes only aggregate statistics, so recover loops using the same half-open
/// classification as [crate::spatial::section_z]. Join by edge identity, not rounding.
pub fn export_section_svg(mesh: &PolyMesh, z: f64) -> Result<String, String> {
    if !z.is_finite() {
        return Err("section Z must be finite".into());
    }
    let section = crate::spatial::section_z(mesh, z);
    if section.loops == 0 {
        return Err("section does not intersect solid".into());
    }
    let mut edges = std::collections::BTreeMap::new();
    for fi in 0..mesh.faces.len() {
        for tri in mesh.triangulate_face(fi) {
            let mut ends = [None, None];
            for k in 0..3 {
                let (i, j) = (tri[k], tri[(k + 1) % 3]);
                let (a, b) = (mesh.verts[i], mesh.verts[j]);
                if (a.z >= z) == (b.z >= z) {
                    continue;
                }
                let key = if a.z == z {
                    (i, i)
                } else if b.z == z {
                    (j, j)
                } else {
                    (i.min(j), i.max(j))
                };
                let p = a.lerp(b, (z - a.z) / (b.z - a.z));
                ends[usize::from(a.z >= z)] = Some((key, (p.x, p.y)));
            }
            if let [Some((a, p)), Some((b, _))] = ends {
                if a != b && edges.insert(a, (b, p)).is_some() {
                    return Err("branching section at this Z".into());
                }
            }
        }
    }
    let [x, _] = section.bbox_min;
    let y = -section.bbox_max[1];
    let [w, h] = section.size;
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}"><path fill-rule="evenodd" d=""#
    );
    let mut loops = 0;
    while let Some(&start) = edges.keys().next() {
        let mut path = Vec::new();
        let mut key = start;
        loop {
            let (next, p) = edges.remove(&key).ok_or("open section loop")?;
            path.push(p);
            if next == start {
                break;
            }
            key = next;
        }
        let path = vector2d::clean_contour(&path)?;
        for (i, (px, py)) in path.into_iter().enumerate() {
            let cmd = if i == 0 { 'M' } else { 'L' };
            write!(svg, "{cmd}{px} {}", -py).map_err(|_| "cannot format SVG")?;
        }
        svg.push('Z');
        loops += 1;
    }
    if loops != section.loops {
        return Err("ambiguous section loops at this Z".into());
    }
    svg.push_str("\"/></svg>");
    Ok(svg)
}
