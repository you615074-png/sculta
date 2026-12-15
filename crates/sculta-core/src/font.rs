//! Compact geometric ASCII outlines and a borrowed, bounded TrueType reader.
//! Horizontal layout uses advances only, without shaping, kerning, hinting or variation axes.

use crate::vector2d::{midpoint, Contour, CurveOptions, Point, MAX_CONTOURS, MAX_POINTS};

#[derive(Clone, Copy, Debug, Default)]
pub enum TextStyle<'a> {
    /// Original 5x7 block font with its original character set.
    Pixel,
    /// Built-in, case-sensitive printable ASCII.
    #[default]
    Vector,
    TrueType(&'a TrueTypeFont<'a>),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TextOptions<'a> {
    pub style: TextStyle<'a>,
    pub curves: CurveOptions,
}

// All offsets below are relative to an already bounded table or glyph slice.
#[derive(Clone, Copy, Debug)]
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn slice(self, offset: usize, len: usize) -> Result<Self, String> {
        self.0
            .get(offset..)
            .and_then(|s| s.get(..len))
            .map(Self)
            .ok_or_else(|| "TTF truncated table or invalid offset".into())
    }

    fn word(self, offset: usize) -> Result<u16, String> {
        let b = self.slice(offset, 2)?.0;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn long(self, offset: usize) -> Result<usize, String> {
        let b = self.slice(offset, 4)?.0;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let b = self.slice(0, n)?.0;
        self.0 = &self.0[n..];
        Ok(b)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let v = self.word(0)?;
        self.take(2)?;
        Ok(v)
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }
    fn fixed(&mut self) -> Result<f64, String> {
        Ok(f64::from(self.i16()?) / 16384.)
    }
}

const MAX_TTC_FONTS: usize = 1024;
const MAX_SFNT_TABLES: usize = 256;

struct Sfnt<'a> {
    file: Bytes<'a>,
    dir: Bytes<'a>,
    num_tables: usize,
}

impl<'a> Sfnt<'a> {
    fn open(data: &'a [u8], font_index: usize) -> Result<Self, String> {
        let file = Bytes(data);
        let magic = data
            .get(..4)
            .ok_or_else(|| "expected a TrueType .ttf or .ttc font".to_string())?;
        let (forbidden_dirs, dir_offset) = match magic {
            b"\0\x01\0\0" | b"true" => {
                if font_index != 0 {
                    return Err(format!(
                        "standalone TrueType .ttf only has font index 0 (got {font_index})"
                    ));
                }
                (Vec::new(), 0usize)
            }
            b"ttcf" => {
                let major = file.word(4)?;
                let minor = file.word(6)?;
                let dsig_tail = match (major, minor) {
                    (1, 0) => 0usize,
                    (2, 0) => 12usize,
                    _ => return Err(format!("TTC unsupported version {major}.{minor}")),
                };
                let num_fonts = file.long(8)?;
                if num_fonts == 0 || num_fonts > MAX_TTC_FONTS {
                    return Err("TTC invalid font count".into());
                }
                let offsets_len = num_fonts
                    .checked_mul(4)
                    .ok_or("TTC offset table overflow")?;
                let offsets_end = 12usize
                    .checked_add(offsets_len)
                    .ok_or("TTC offset table overflow")?;
                let header_len = offsets_end
                    .checked_add(dsig_tail)
                    .ok_or("TTC header overflow")?;
                // Ensure the full TTC header and offset table fit within the file.
                file.slice(0, header_len)?;
                if font_index >= num_fonts {
                    return Err(format!(
                        "TTC font index {font_index} out of range (collection has {num_fonts} fonts)"
                    ));
                }
                // Validate every TTC member directory header and collect all forbidden directory spans
                // so no table record in the selected face can overlap the TTC header or any face's directory.
                let mut forbidden = Vec::with_capacity(num_fonts + 1);
                forbidden.push((0usize, header_len));
                let mut selected_offset = 0usize;
                for fi in 0..num_fonts {
                    let entry_offset = 12usize
                        .checked_add(fi.checked_mul(4).ok_or("TTC font index overflow")?)
                        .ok_or("TTC font index overflow")?;
                    let off = file.long(entry_offset)?;
                    if off < header_len {
                        return Err("TTC invalid font directory offset".into());
                    }
                    let hdr = file.slice(off, 12)?;
                    let nt = hdr.word(4)? as usize;
                    if nt == 0 || nt > MAX_SFNT_TABLES {
                        return Err("TTF invalid table count".into());
                    }
                    let rlen = nt.checked_mul(16).ok_or("TTF table directory overflow")?;
                    let dlen = 12usize
                        .checked_add(rlen)
                        .ok_or("TTF table directory overflow")?;
                    file.slice(off, dlen)?;
                    let dend = off
                        .checked_add(dlen)
                        .ok_or("TTF table directory overflow")?;
                    forbidden.push((off, dend));
                    if fi == font_index {
                        if !matches!(hdr.slice(0, 4)?.0, b"\0\x01\0\0" | b"true") {
                            return Err("TTC member is not a TrueType (glyf) font".into());
                        }
                        selected_offset = off;
                    }
                }
                (forbidden, selected_offset)
            }
            _ => return Err("expected a TrueType .ttf or .ttc font".into()),
        };

        let header = file.slice(dir_offset, 12)?;
        let num_tables = header.word(4)? as usize;
        if num_tables == 0 || num_tables > MAX_SFNT_TABLES {
            return Err("TTF invalid table count".into());
        }
        let records_len = num_tables
            .checked_mul(16)
            .ok_or("TTF table directory overflow")?;
        let dir_len = 12usize
            .checked_add(records_len)
            .ok_or("TTF table directory overflow")?;
        let dir = file.slice(dir_offset, dir_len)?;
        let dir_end = dir_offset
            .checked_add(dir_len)
            .ok_or("TTF table directory overflow")?;
        let mut forbidden = forbidden_dirs;
        if forbidden.is_empty() {
            forbidden.push((dir_offset, dir_end));
        }

        let mut table_ranges: Vec<(usize, usize)> = Vec::with_capacity(num_tables);
        for i in 0..num_tables {
            let record = dir.slice(12 + i * 16, 16)?;
            let table_off = record.long(8)?;
            let table_len = record.long(12)?;
            let table_end = table_off
                .checked_add(table_len)
                .ok_or("TTF table offset overflow")?;
            file.slice(table_off, table_len)?;
            for &(r_start, r_end) in &forbidden {
                if (table_off >= r_start && table_off < r_end)
                    || (table_off < r_end && table_end > r_start)
                {
                    return Err("TTF table overlaps header or directory".into());
                }
            }
            table_ranges.push((table_off, table_end));
        }
        // Reject intra-face overlapping table byte ranges (legitimate cross-face sharing in a TTC
        // is unaffected because only the selected face's own table records are checked here).
        table_ranges.sort_unstable();
        for pair in table_ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err("TTF overlapping table records".into());
            }
        }
        Ok(Self {
            file,
            dir,
            num_tables,
        })
    }

    fn table(&self, key: &[u8; 4]) -> Result<Bytes<'a>, String> {
        for i in 0..self.num_tables {
            let record = self.dir.slice(12 + i * 16, 16)?;
            if record.0.starts_with(key) {
                return self.file.slice(record.long(8)?, record.long(12)?);
            }
        }
        Err(format!("TTF missing {}", String::from_utf8_lossy(key)))
    }
}

/// A TrueType (glyf) font loaded from a `.ttf` file or `.ttc` collection.
/// The input bytes are borrowed for the font's lifetime.
#[derive(Debug)]
pub struct TrueTypeFont<'a> {
    glyf: Bytes<'a>,
    loca: Bytes<'a>,
    hmtx: Bytes<'a>,
    bmp: Option<Bytes<'a>>,
    unicode: Option<Bytes<'a>>,
    long_offsets: bool,
    num_metrics: usize,
    num_glyphs: usize,
    units_per_em: u16,
}

#[derive(Clone, Copy, Default)]
struct GlyphPoint {
    pos: Point,
    on: bool,
}

type Outline = Vec<Vec<GlyphPoint>>;

#[derive(Default)]
struct GlyphBudget {
    components: usize,
    points: usize,
    contours: usize,
}

impl<'a> TrueTypeFont<'a> {
    /// Read the directory, horizontal metrics, locations and Unicode mapping tables from a
    /// TrueType `.ttf` or TrueType Collection `.ttc` (face index 0).
    /// Outlines are decoded lazily and never execute font instructions.
    pub fn from_bytes(data: &'a [u8]) -> Result<Self, String> {
        Self::from_bytes_index(data, 0)
    }

    /// Like [`Self::from_bytes`], selecting `font_index` from a `.ttc` TrueType Collection
    /// (must be `0` for a standalone `.ttf`).
    pub fn from_bytes_index(data: &'a [u8], font_index: usize) -> Result<Self, String> {
        let sfnt = Sfnt::open(data, font_index)?;
        let head = sfnt.table(b"head")?;
        let units_per_em = head.word(18)?;
        let long_offsets = match head.word(50)? {
            0 => false,
            1 => true,
            _ => return Err("TTF invalid loca format".into()),
        };
        let num_glyphs = sfnt.table(b"maxp")?.word(4)? as usize;
        let num_metrics = sfnt.table(b"hhea")?.word(34)? as usize;
        if !(16..=16384).contains(&units_per_em) || !(1..=num_glyphs).contains(&num_metrics) {
            return Err("TTF invalid em or glyph metrics".into());
        }
        let hmtx = sfnt
            .table(b"hmtx")?
            .slice(0, 2 * (num_metrics + num_glyphs))?;
        let loca = sfnt
            .table(b"loca")?
            .slice(0, (num_glyphs + 1) * if long_offsets { 4 } else { 2 })?;
        let glyf = sfnt.table(b"glyf")?;
        let cmap = sfnt.table(b"cmap")?;
        let (mut bmp, mut unicode) = (None, None);
        for i in 0..cmap.word(2)? as usize {
            let record = cmap.slice(4 + 8 * i, 8)?;
            let (platform, encoding) = (record.word(0)?, record.word(2)?);
            if platform != 0 && !(platform == 3 && matches!(encoding, 1 | 10)) {
                continue;
            }
            let offset = record.long(4)?;
            let sub = Bytes(cmap.0.get(offset..).ok_or("TTF invalid cmap offset")?);
            match sub.word(0)? {
                4 if bmp.is_none() => {
                    let table = sub.slice(0, sub.word(2)? as usize)?;
                    let count = table.word(6)? as usize;
                    if count == 0 || count % 2 != 0 || table.0.len() < 16 + 4 * count {
                        return Err("TTF invalid cmap 4".into());
                    }
                    bmp = Some(table);
                }
                12 if unicode.is_none() => {
                    let table = sub.slice(0, sub.long(4)?)?;
                    if table.long(12)? > (table.0.len() - 16) / 12 {
                        return Err("TTF invalid cmap 12".into());
                    }
                    unicode = Some(table);
                }
                _ => {}
            }
        }
        if bmp.is_none() && unicode.is_none() {
            return Err("TTF needs Unicode cmap format 4 or 12".into());
        }
        let font = Self {
            glyf,
            loca,
            hmtx,
            bmp,
            unicode,
            long_offsets,
            num_metrics,
            num_glyphs,
            units_per_em,
        };
        let mut prev = 0;
        for i in 0..=num_glyphs {
            let current = font.offset(i)?;
            if current < prev || current > glyf.0.len() {
                return Err("TTF invalid glyph location".into());
            }
            prev = current;
        }
        Ok(font)
    }

    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    fn offset(&self, i: usize) -> Result<usize, String> {
        if self.long_offsets {
            self.loca.long(i * 4)
        } else {
            Ok(self.loca.word(i * 2)? as usize * 2)
        }
    }

    fn lookup(&self, cp: usize) -> Result<usize, String> {
        if let Some(table) = self.unicode {
            let (mut lo, mut hi) = (0, table.long(12)?);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let group = table.slice(16 + 12 * mid, 12)?;
                let first = group.long(0)?;
                if cp < first {
                    hi = mid;
                } else if cp > group.long(4)? {
                    lo = mid + 1;
                } else {
                    return group
                        .long(8)?
                        .checked_add(cp - first)
                        .ok_or_else(|| "TTF glyph id overflow".into());
                }
            }
        }
        if let Some(table) = self.bmp.filter(|_| cp <= 0xffff) {
            let n = table.word(6)? as usize / 2;
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if cp > table.word(14 + mid * 2)? as usize {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo == n {
                return Ok(0);
            }
            let start = table.word(16 + 2 * n + 2 * lo)? as usize;
            if cp < start {
                return Ok(0);
            }
            let delta = table.word(16 + 4 * n + 2 * lo)?;
            let pos = 16 + 6 * n + 2 * lo;
            let range = table.word(pos)? as usize;
            let id = if range == 0 {
                cp as u16
            } else {
                let glyph = table.word(pos + range + 2 * (cp - start))?;
                if glyph == 0 {
                    return Ok(0);
                }
                glyph
            };
            return Ok(id.wrapping_add(delta) as usize);
        }
        Ok(0)
    }

    pub fn glyph_index(&self, ch: char) -> Result<u16, String> {
        let id = self.lookup(ch as usize)?;
        if id == 0 || id >= self.num_glyphs {
            return Err(format!("text3d: unsupported character '{ch}' in TTF"));
        }
        Ok(id as u16)
    }

    fn read_glyph(
        &self,
        id: usize,
        depth: u8,
        budget: &mut GlyphBudget,
    ) -> Result<Outline, String> {
        budget.components += 1;
        if depth > 16 || budget.components > 1024 || id >= self.num_glyphs {
            return Err("TTF invalid composite reference, cycle or glyph complexity limit".into());
        }
        let start = self.offset(id)?;
        let mut data = self.glyf.slice(start, self.offset(id + 1)? - start)?;
        if data.0.is_empty() {
            return Ok(Vec::new());
        }
        let count = data.i16()?;
        data.take(8)?; // bounding box
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > 0 {
            return simple(data, count as usize, budget);
        }
        if count != -1 {
            return Err("TTF invalid glyph contour count".into());
        }
        let mut paths = Outline::new();
        let mut instructions = false;
        loop {
            let flags = data.u16()?;
            let child_id = data.u16()? as usize;
            let xy = flags & 2 != 0;
            let mut argument = || -> Result<i32, String> {
                if flags & 1 != 0 {
                    let v = data.u16()?;
                    Ok(if xy { v as i16 as i32 } else { v as i32 })
                } else {
                    let v = data.u8()?;
                    Ok(if xy { v as i8 as i32 } else { v as i32 })
                }
            };
            let (arg1, arg2) = (argument()?, argument()?);
            let (a, b, c, d) = match flags & (8 | 64 | 128) {
                0 => (1., 0., 0., 1.),
                8 => {
                    let k = data.fixed()?;
                    (k, 0., 0., k)
                }
                64 => (data.fixed()?, 0., 0., data.fixed()?),
                128 => (data.fixed()?, data.fixed()?, data.fixed()?, data.fixed()?),
                _ => return Err("TTF conflicting component scales".into()),
            };
            let transform = |(x, y): Point| (a * x + c * y, b * x + d * y);
            let mut child = self.read_glyph(child_id, depth + 1, budget)?;
            let (dx, dy) = if xy {
                let offset = (arg1 as f64, arg2 as f64);
                if flags & 0x1800 == 0x0800 {
                    transform(offset)
                } else {
                    offset
                }
            } else {
                // Point attachment uses original point numbers, before implied midpoints.
                let p = paths
                    .iter()
                    .flatten()
                    .nth(arg1 as usize)
                    .ok_or("TTF bad parent point")?
                    .pos;
                let q = transform(
                    child
                        .iter()
                        .flatten()
                        .nth(arg2 as usize)
                        .ok_or("TTF bad component point")?
                        .pos,
                );
                (p.0 - q.0, p.1 - q.1)
            };
            for p in child.iter_mut().flatten() {
                let (x, y) = transform(p.pos);
                p.pos = (x + dx, y + dy);
            }
            paths.extend(child);
            instructions |= flags & 0x100 != 0;
            if flags & 32 == 0 {
                break;
            }
        }
        if instructions {
            let len = data.u16()?;
            data.take(len as usize)?;
        }
        Ok(paths)
    }

    /// Flatten one glyph in font design units. Returns contours and horizontal advance.
    pub fn glyph(&self, ch: char, curves: CurveOptions) -> Result<(Vec<Contour>, u16), String> {
        curves.validate()?;
        let id = self.glyph_index(ch)? as usize;
        let advance = self.hmtx.word(id.min(self.num_metrics - 1) * 4)?;
        let outline = self.read_glyph(id, 0, &mut GlyphBudget::default())?;
        let mut paths = Vec::new();
        let mut total = 0;
        for points in outline {
            if points.len() < 2 {
                continue;
            }
            let first = points[0];
            let last = points[points.len() - 1];
            let start = if first.on {
                first.pos
            } else if last.on {
                last.pos
            } else {
                midpoint(first.pos, last.pos)
            };
            let mut path = vec![start];
            let mut control = None;
            for point in points.into_iter().skip(usize::from(first.on)) {
                if point.on {
                    if let Some(ctrl) = control.take() {
                        curves.quadratic(&mut path, ctrl, point.pos)?;
                    } else {
                        path.push(point.pos);
                    }
                } else if let Some(ctrl) = control.replace(point.pos) {
                    curves.quadratic(&mut path, ctrl, midpoint(ctrl, point.pos))?;
                }
            }
            if let Some(ctrl) = control {
                curves.quadratic(&mut path, ctrl, start)?;
            }
            total += path.len();
            if total > MAX_POINTS {
                return Err("TTF flattened glyph exceeds point budget".into());
            }
            if path.len() >= 3 {
                paths.push(path);
            }
        }
        Ok((paths, advance))
    }
}

fn simple(mut data: Bytes<'_>, n: usize, budget: &mut GlyphBudget) -> Result<Outline, String> {
    budget.contours += n;
    if budget.contours > MAX_CONTOURS {
        return Err("TTF too many contours".into());
    }
    let mut ends = Vec::with_capacity(n);
    let mut count = 0;
    for _ in 0..n {
        let end = data.u16()? as usize + 1;
        if end <= count {
            return Err("TTF invalid contour endpoints".into());
        }
        ends.push(end);
        count = end;
    }
    budget.points += count;
    if budget.points > MAX_POINTS {
        return Err("TTF too many points".into());
    }
    let instructions = data.u16()? as usize;
    data.take(instructions)?;
    let mut flags = Vec::with_capacity(count);
    while flags.len() < count {
        let f = data.u8()?;
        let repeat = if f & 8 != 0 { data.u8()? as usize } else { 0 };
        let end = flags.len() + 1 + repeat;
        if end > count {
            return Err("TTF invalid repeated flags".into());
        }
        flags.resize(end, f);
    }
    let mut points = vec![GlyphPoint::default(); count];
    for axis in 0..2 {
        let mut value = 0.;
        for (p, &f) in points.iter_mut().zip(&flags) {
            let short = f & (2 << axis) != 0;
            let same_or_positive = f & (16 << axis) != 0;
            value += if short {
                let step = f64::from(data.u8()?);
                if same_or_positive {
                    step
                } else {
                    -step
                }
            } else if same_or_positive {
                0.
            } else {
                f64::from(data.i16()?)
            };
            p.on = f & 1 != 0;
            if axis == 0 {
                p.pos.0 = value;
            } else {
                p.pos.1 = value;
            }
        }
    }
    let mut start = 0;
    Ok(ends
        .into_iter()
        .map(|end| {
            let ring = points[start..end].to_vec();
            start = end;
            ring
        })
        .collect())
}

pub(crate) fn vector_text(
    text: &str,
    height: f64,
    depth: f64,
    options: TextOptions<'_>,
    op_id: u32,
) -> Result<crate::PolyMesh, String> {
    use crate::vector2d::{extrude_contours, FillRule};
    let (em, rule) = match options.style {
        TextStyle::TrueType(font) => (f64::from(font.units_per_em()), FillRule::NonZero),
        _ => (100., FillRule::EvenOdd),
    };
    let scale = height / em;
    let mut curves = options.curves;
    curves.chord_tolerance = curves.chord_tolerance.map(|v| v / scale);
    curves.validate()?;
    let mut contours = Vec::new();
    let mut pen = 0.;
    let mut points = 0;
    for ch in text.chars() {
        let (mut paths, advance) = match options.style {
            TextStyle::TrueType(font) => font.glyph(ch, curves)?,
            _ => {
                if !(' '..='~').contains(&ch) {
                    return Err(format!(
                        "text3d: unsupported character '{ch}' in ASCII font"
                    ));
                }
                let (advance, d) = ASCII[ch as usize - 32];
                (
                    crate::svg_import::parse_path(d, curves)?,
                    u16::from(advance),
                )
            }
        };
        points += paths.iter().map(Vec::len).sum::<usize>();
        if points > MAX_POINTS || contours.len() + paths.len() > MAX_CONTOURS {
            return Err("text3d exceeds vector point budget".into());
        }
        for p in paths.iter_mut().flatten() {
            p.0 = (pen + p.0) * scale;
            p.1 *= scale;
        }
        pen += f64::from(advance);
        contours.extend(paths);
    }
    let mut mesh = extrude_contours(contours, rule, 0., depth, op_id)?;
    let center = mesh.aabb().center();
    mesh.translate(crate::math::Vec3::new(-center.x, -center.y, 0.));
    mesh.tag_all_faces("text");
    Ok(mesh)
}

// Original geometric sans outlines for Sculta. Advance and path coordinates are
// quantized to 1/100 cap height (baseline 0, x-height 72). Reuse the path reader
// for implicit line runs, quadratic handles and smooth mirrored curves.
const ASCII: [(u8,&str);95] = [
    (40, ""), // space
    (33, "M 0 100 H 18 L 15 29 H 3 Z  M 0 0 H 18 V 18 H 0 Z"), // !
    (50, "M 0 100 H 14 L 12 70 H 2 Z  M 23 100 H 37 L 35 70 H 25 Z"), // "
    (91, "M 6 65 V 77 H 21 L 25 100 H 38 L 34 77 H 53 L 57 100 H 70 L 66 77 H 78 V 65 H 64 L 59 36 H 72 V 24 H 57 L 53 0 H 40 L 44 24 H 25 L 21 0 H 8 L 12 24 H 0 V 36 H 14 L 19 65 Z  M 32 65 L 27 36 H 46 L 51 65 Z"), // #
    (82, "M 27 -12 V 0 Q 8 2 0 17 L 12 26 Q 19 14 34 14 Q 51 14 51 27 Q 51 37 30 43 Q 2 51 2 72 Q 2 94 27 99 V 112 H 39 V 100 Q 56 98 65 85 L 53 76 Q 46 86 33 86 Q 18 86 18 74 Q 18 64 39 58 Q 67 50 67 28 Q 67 4 39 0 V -12 Z"), // $
    (107, "M 6 0 L 73 100 H 87 L 20 0 Z  M 0 76 Q 0 100 20 100 Q 40 100 40 76 Q 40 52 20 52 Q 0 52 0 76 Z  M 11 76 Q 11 63 20 63 Q 29 63 29 76 Q 29 89 20 89 Q 11 89 11 76 Z  M 53 24 Q 53 48 73 48 Q 93 48 93 24 Q 93 0 73 0 Q 53 0 53 24 Z  M 64 24 Q 64 11 73 11 Q 82 11 82 24 Q 82 37 73 37 Q 64 37 64 24 Z"), // %
    (98, "M 63 0 L 55 9 Q 44 0 29 0 Q 0 0 0 26 Q 0 42 19 55 Q 8 69 8 78 Q 8 100 32 100 Q 55 100 55 79 Q 55 65 39 53 L 55 33 Q 59 41 60 50 H 75 Q 73 32 65 21 L 82 0 Z  M 29 65 Q 41 73 41 79 Q 41 87 32 87 Q 23 87 23 79 Q 23 73 29 65 Z  M 28 44 Q 15 36 15 27 Q 15 14 30 14 Q 39 14 46 20 Z"), // &
    (28, "M 0 100 H 15 L 11 70 H 1 Z"), // '
    (48, "M 31 108 Q 15 80 15 46 Q 15 12 31 -16 H 16 Q 0 8 0 46 Q 0 84 16 108 Z"), // (
    (48, "M 0 108 Q 16 80 16 46 Q 16 12 0 -16 H 15 Q 31 8 31 46 Q 31 84 15 108 Z"), // )
    (78, "M 24 100 H 37 L 36 78 L 56 86 L 60 73 L 39 68 L 53 50 L 42 43 L 30 61 L 18 43 L 7 50 L 21 68 L 0 73 L 4 86 L 25 78 Z"), // *
    (80, "M 26 80 H 40 V 55 H 66 V 41 H 40 V 16 H 26 V 41 H 0 V 55 H 26 Z"), // +
    (34, "M 3 18 H 21 V 3 L 11 -17 H 0 L 6 0 H 3 Z"), // ,
    (63, "M 0 53 H 49 V 39 H 0 Z"), // -
    (33, "M 0 0 H 18 V 18 H 0 Z"), // .
    (68, "M 0 -7 L 39 105 H 54 L 15 -7 Z"), // /
    (82, "M 34 100 Q 68 100 68 50 Q 68 0 34 0 Q 0 0 0 50 Q 0 100 34 100 Z  M 34 85 Q 16 85 16 50 Q 16 15 34 15 Q 52 15 52 50 Q 52 85 34 85 Z"), // 0
    (68, "M 0 78 L 27 100 H 40 V 14 H 54 V 0 H 5 V 14 H 24 V 79 L 9 67 Z"), // 1
    (81, "M 0 76 Q 7 100 34 100 Q 65 100 65 73 Q 65 56 48 40 L 21 15 H 66 V 0 H 0 V 13 L 36 49 Q 49 62 49 72 Q 49 85 34 85 Q 20 85 15 71 Z"), // 2
    (81, "M 1 82 Q 10 100 34 100 Q 64 100 64 74 Q 64 58 49 52 Q 67 46 67 28 Q 67 0 33 0 Q 8 0 0 20 L 14 27 Q 20 14 33 14 Q 51 14 51 29 Q 51 44 31 44 H 22 V 58 H 32 Q 48 58 48 72 Q 48 86 33 86 Q 20 86 14 75 Z"), // 3
    (87, "M 0 35 L 42 100 H 59 V 36 H 72 V 22 H 59 V 0 H 43 V 22 H 0 Z  M 17 36 H 43 V 77 Z"), // 4
    (82, "M 7 100 H 63 V 85 H 21 L 19 64 Q 26 68 36 68 Q 67 68 67 35 Q 67 0 32 0 Q 10 0 0 19 L 13 27 Q 20 14 32 14 Q 51 14 51 35 Q 51 54 34 54 Q 23 54 16 46 L 3 49 Z"), // 5
    (83, "M 63 85 L 51 76 Q 46 86 35 86 Q 17 86 16 57 Q 24 67 39 67 Q 69 67 69 34 Q 69 0 35 0 Q 0 0 0 45 Q 0 100 36 100 Q 55 100 63 85 Z  M 35 53 Q 17 53 17 34 Q 17 14 35 14 Q 53 14 53 34 Q 53 53 35 53 Z"), // 6
    (80, "M 0 100 H 66 V 87 L 29 0 H 11 L 48 85 H 0 Z"), // 7
    (84, "M 15 53 Q 3 59 3 75 Q 3 100 35 100 Q 67 100 67 75 Q 67 59 55 53 Q 70 46 70 28 Q 70 0 35 0 Q 0 0 0 28 Q 0 46 15 53 Z  M 35 86 Q 19 86 19 73 Q 19 60 35 60 Q 51 60 51 73 Q 51 86 35 86 Z  M 35 46 Q 16 46 16 30 Q 16 14 35 14 Q 54 14 54 30 Q 54 46 35 46 Z"), // 8
    (83, "M 6 15 L 18 24 Q 23 14 34 14 Q 52 14 53 43 Q 45 33 30 33 Q 0 33 0 66 Q 0 100 34 100 Q 69 100 69 55 Q 69 0 33 0 Q 14 0 6 15 Z  M 34 47 Q 52 47 52 66 Q 52 86 34 86 Q 16 86 16 66 Q 16 47 34 47 Z"), // 9
    (33, "M 0 0 H 18 V 18 H 0 Z  M 0 54 H 18 V 72 H 0 Z"), // :
    (35, "M 3 18 H 21 V 3 L 11 -17 H 0 L 6 0 H 3 Z  M 3 54 H 21 V 72 H 3 Z"), // ;
    (79, "M 0 55 L 64 86 V 70 L 17 48 L 64 26 V 10 L 0 41 Z"), // <
    (80, "M 0 70 H 66 V 56 H 0 Z  M 0 40 H 66 V 26 H 0 Z"), // =
    (79, "M 64 55 L 0 86 V 70 L 47 48 L 0 26 V 10 L 64 41 Z"), // >
    (78, "M 0 77 Q 6 100 31 100 Q 62 100 62 74 Q 62 60 47 50 Q 36 43 36 29 H 21 Q 21 49 36 61 Q 46 68 46 74 Q 46 86 31 86 Q 18 86 14 72 Z  M 20 18 H 38 V 0 H 20 Z"), // ?
    (119, "M 75 72 V 35 Q 90 35 90 53 Q 90 87 52 87 Q 13 87 13 47 Q 13 9 53 9 Q 73 9 85 18 L 91 7 Q 76 -4 53 -4 Q 0 -4 0 47 Q 0 100 52 100 Q 103 100 103 53 Q 103 23 74 23 Q 65 23 63 30 Q 57 22 46 22 Q 25 22 25 47 Q 25 73 46 73 Q 57 73 62 66 V 72 Z  M 50 61 Q 38 61 38 47 Q 38 33 50 33 Q 62 33 62 47 Q 62 61 50 61 Z"), // @

    (100, "M 0 0 L 34 100 H 52 L 86 0 H 68 L 61 22 H 25 L 18 0 Z  M 30 37 H 56 L 43 78 Z"), // A
    (87, "M 0 0 V 100 H 38 Q 69 100 69 74 Q 69 59 56 53 Q 73 47 73 28 Q 73 0 39 0 Z  M 17 86 V 59 H 36 Q 52 59 52 73 Q 52 86 36 86 Z  M 17 45 V 14 H 38 Q 56 14 56 30 Q 56 45 38 45 Z"), // B
    (94, "M 80 77 L 65 70 Q 59 85 43 85 Q 17 85 17 50 Q 17 15 43 15 Q 60 15 66 31 L 81 24 Q 71 0 42 0 Q 0 0 0 50 Q 0 100 42 100 Q 70 100 80 77 Z"), // C
    (95, "M 0 100 H 34 Q 80 100 80 50 Q 80 0 34 0 H 0 Z  M 17 85 V 15 H 33 Q 63 15 63 50 Q 63 85 33 85 Z"), // D
    (81, "M 0 0 V 100 H 65 V 85 H 17 V 59 H 60 V 44 H 17 V 15 H 67 V 0 Z"), // E
    (79, "M 0 0 V 100 H 65 V 85 H 17 V 57 H 59 V 42 H 17 V 0 Z"), // F
    (99, "M 81 78 L 67 70 Q 59 85 43 85 Q 17 85 17 50 Q 17 15 45 15 Q 59 15 68 22 V 40 H 44 V 54 H 84 V 14 Q 69 0 44 0 Q 0 0 0 50 Q 0 100 43 100 Q 70 100 81 78 Z"), // G
    (91, "M 0 0 V 100 H 17 V 59 H 59 V 100 H 76 V 0 H 59 V 44 H 17 V 0 Z"), // H
    (47, "M 0 100 H 32 V 86 H 24 V 14 H 32 V 0 H 0 V 14 H 8 V 86 H 0 Z"), // I
    (78, "M 45 100 H 62 V 31 Q 62 0 31 0 Q 0 0 0 31 V 36 H 16 V 31 Q 16 15 31 15 Q 45 15 45 31 Z"), // J
    (94, "M 0 0 V 100 H 17 V 55 L 57 100 H 78 L 40 58 L 80 0 H 59 L 29 45 L 17 32 V 0 Z"), // K
    (78, "M 0 100 H 17 V 15 H 64 V 0 H 0 Z"), // L
    (110, "M 0 0 V 100 H 21 L 48 32 L 75 100 H 96 V 0 H 80 V 71 L 55 8 H 41 L 16 71 V 0 Z"), // M
    (94, "M 0 0 V 100 H 17 L 62 30 V 100 H 79 V 0 H 62 L 17 70 V 0 Z"), // N
    (102, "M 44 100 Q 88 100 88 50 Q 88 0 44 0 Q 0 0 0 50 Q 0 100 44 100 Z  M 44 85 Q 17 85 17 50 Q 17 15 44 15 Q 71 15 71 50 Q 71 85 44 85 Z"), // O
    (86, "M 0 0 V 100 H 36 Q 72 100 72 68 Q 72 36 36 36 H 17 V 0 Z  M 17 85 V 51 H 36 Q 55 51 55 68 Q 55 85 36 85 Z"), // P
    (106, "M 44 100 Q 88 100 88 50 Q 88 22 74 11 L 91 -7 L 79 -17 L 60 2 Q 53 0 44 0 Q 0 0 0 50 Q 0 100 44 100 Z  M 44 85 Q 17 85 17 50 Q 17 15 44 15 H 47 L 36 27 L 47 37 L 62 23 Q 71 30 71 50 Q 71 85 44 85 Z"), // Q
    (91, "M 0 0 V 100 H 37 Q 72 100 72 69 Q 72 46 51 40 L 76 0 H 56 L 33 37 H 17 V 0 Z  M 17 85 V 52 H 37 Q 55 52 55 69 Q 55 85 37 85 Z"), // R
    (87, "M 70 82 L 57 73 Q 51 85 34 85 Q 17 85 17 73 Q 17 64 40 58 Q 73 50 73 28 Q 73 0 36 0 Q 10 0 0 20 L 14 28 Q 21 15 37 15 Q 56 15 56 27 Q 56 38 32 44 Q 1 52 1 72 Q 1 100 35 100 Q 59 100 70 82 Z"), // S
    (92, "M 0 100 H 78 V 85 H 47 V 0 H 30 V 85 H 0 Z"), // T
    (93, "M 0 100 H 17 V 37 Q 17 15 39 15 Q 61 15 61 37 V 100 H 78 V 37 Q 78 0 39 0 Q 0 0 0 37 Z"), // U
    (100, "M 0 100 H 18 L 43 22 L 68 100 H 86 L 52 0 H 34 Z"), // V
    (131, "M 0 100 H 18 L 34 25 L 51 100 H 66 L 83 25 L 99 100 H 117 L 92 0 H 75 L 58 69 L 42 0 H 25 Z"), // W
    (97, "M 0 100 H 20 L 42 65 L 64 100 H 83 L 52 51 L 84 0 H 64 L 42 37 L 19 0 H 0 L 32 51 Z"), // X
    (97, "M 0 100 H 19 L 42 58 L 65 100 H 84 L 50 41 V 0 H 33 V 41 Z"), // Y
    (89, "M 1 100 H 74 V 87 L 21 15 H 75 V 0 H 0 V 13 L 53 85 H 1 Z"), // Z
    (49, "M 0 108 H 34 V 95 H 15 V -10 H 34 V -23 H 0 Z"), // [
    (68, "M 0 105 H 15 L 54 -7 H 39 Z"), // \
    (49, "M 0 108 H 34 V -23 H 0 V -10 H 19 V 95 H 0 Z"), // ]
    (79, "M 0 58 L 25 100 H 40 L 65 58 H 49 L 32 87 L 16 58 Z"), // ^
    (89, "M 0 -9 H 75 V -22 H 0 Z"), // _
    (44, "M 0 101 H 18 L 30 81 H 17 Z"), // grave
    (77, "M 2 56 Q 10 72 32 72 Q 62 72 62 46 V 0 H 47 V 8 Q 40 0 25 0 Q 0 0 0 21 Q 0 44 30 44 H 46 V 47 Q 46 59 31 59 Q 19 59 14 50 Z  M 46 32 H 31 Q 16 32 16 22 Q 16 12 29 12 Q 46 12 46 27 Z"), // a
    (82, "M 0 100 H 16 V 63 Q 23 72 37 72 Q 68 72 68 36 Q 68 0 37 0 Q 23 0 16 9 V 0 H 0 Z  M 34 58 Q 16 58 16 36 Q 16 14 34 14 Q 52 14 52 36 Q 52 58 34 58 Z"), // b
    (77, "M 63 55 L 50 48 Q 45 58 34 58 Q 16 58 16 36 Q 16 14 34 14 Q 45 14 50 24 L 63 17 Q 55 0 34 0 Q 0 0 0 36 Q 0 72 34 72 Q 55 72 63 55 Z"), // c
    (82, "M 68 100 H 52 V 63 Q 45 72 31 72 Q 0 72 0 36 Q 0 0 31 0 Q 45 0 52 9 V 0 H 68 Z  M 34 58 Q 16 58 16 36 Q 16 14 34 14 Q 52 14 52 36 Q 52 58 34 58 Z"), // d
    (81, "M 66 31 H 16 Q 18 13 35 13 Q 47 13 53 22 L 65 15 Q 56 0 34 0 Q 0 0 0 36 Q 0 72 34 72 Q 66 72 66 36 Z  M 16 43 H 50 Q 48 59 34 59 Q 19 59 16 43 Z"), // e
    (58, "M 11 0 V 58 H 0 V 72 H 11 V 78 Q 11 103 36 103 H 45 V 89 H 38 Q 27 89 27 78 V 72 H 44 V 58 H 27 V 0 Z"), // f
    (82, "M 52 72 H 68 V 3 Q 68 -29 33 -29 Q 13 -29 3 -17 L 14 -7 Q 21 -16 33 -16 Q 52 -16 52 3 V 10 Q 44 1 31 1 Q 0 1 0 36 Q 0 72 31 72 Q 44 72 52 63 Z  M 34 58 Q 16 58 16 36 Q 16 15 34 15 Q 52 15 52 36 Q 52 58 34 58 Z"), // g
    (79, "M 0 0 V 100 H 16 V 62 Q 24 72 38 72 Q 64 72 64 44 V 0 H 48 V 42 Q 48 58 34 58 Q 16 58 16 39 V 0 Z"), // h
    (33, "M 1 72 H 17 V 0 H 1 Z  M 0 100 H 18 V 83 H 0 Z"), // i
    (44, "M 13 72 H 29 V -5 Q 29 -29 6 -29 H 0 V -15 H 4 Q 13 -15 13 -5 Z  M 12 100 H 30 V 83 H 12 Z"), // j
    (78, "M 0 0 V 100 H 16 V 41 L 43 72 H 63 L 35 42 L 65 0 H 46 L 24 31 L 16 22 V 0 Z"), // k
    (34, "M 0 100 H 16 V 0 H 0 Z"), // l
    (118, "M 0 0 V 72 H 15 V 63 Q 22 72 35 72 Q 49 72 55 61 Q 63 72 79 72 Q 104 72 104 44 V 0 H 88 V 43 Q 88 58 75 58 Q 60 58 60 41 V 0 H 44 V 43 Q 44 58 31 58 Q 16 58 16 41 V 0 Z"), // m
    (79, "M 0 0 V 72 H 15 V 62 Q 23 72 38 72 Q 64 72 64 44 V 0 H 48 V 42 Q 48 58 34 58 Q 16 58 16 39 V 0 Z"), // n
    (83, "M 34 72 Q 68 72 68 36 Q 68 0 34 0 Q 0 0 0 36 Q 0 72 34 72 Z  M 34 58 Q 16 58 16 36 Q 16 14 34 14 Q 52 14 52 36 Q 52 58 34 58 Z"), // o
    (82, "M 0 -28 H 16 V 9 Q 23 0 37 0 Q 68 0 68 36 Q 68 72 37 72 Q 23 72 16 63 V 72 H 0 Z  M 34 58 Q 16 58 16 36 Q 16 14 34 14 Q 52 14 52 36 Q 52 58 34 58 Z"), // p
    (82, "M 68 -28 H 52 V 9 Q 45 0 31 0 Q 0 0 0 36 Q 0 72 31 72 Q 45 72 52 63 V 72 H 68 Z  M 34 58 Q 16 58 16 36 Q 16 14 34 14 Q 52 14 52 36 Q 52 58 34 58 Z"), // q
    (60, "M 0 0 V 72 H 15 V 60 Q 22 72 39 72 H 45 V 56 H 38 Q 16 56 16 31 V 0 Z"), // r
    (73, "M 57 58 L 45 50 Q 40 59 28 59 Q 16 59 16 52 Q 16 46 32 43 Q 59 38 59 21 Q 59 0 29 0 Q 9 0 0 15 L 12 23 Q 18 13 30 13 Q 43 13 43 20 Q 43 27 26 30 Q 1 35 1 51 Q 1 72 29 72 Q 49 72 57 58 Z"), // s
    (60, "M 11 92 H 27 V 72 H 45 V 58 H 27 V 24 Q 27 14 37 14 H 45 V 0 H 34 Q 11 0 11 23 V 58 H 0 V 72 H 11 Z"), // t
    (79, "M 64 72 V 0 H 49 V 10 Q 41 0 26 0 Q 0 0 0 28 V 72 H 16 V 30 Q 16 14 30 14 Q 48 14 48 33 V 72 Z"), // u
    (84, "M 0 72 H 17 L 35 19 L 53 72 H 70 L 43 0 H 27 Z"), // v
    (113, "M 0 72 H 17 L 30 21 L 43 72 H 56 L 69 21 L 82 72 H 99 L 77 0 H 61 L 49 46 L 38 0 H 22 Z"), // w
    (83, "M 0 72 H 19 L 35 48 L 51 72 H 69 L 44 37 L 70 0 H 51 L 35 25 L 18 0 H 0 L 26 37 Z"), // x
    (84, "M 0 72 H 17 L 36 21 L 53 72 H 70 L 41 -7 Q 34 -29 13 -29 H 6 V -15 H 13 Q 23 -15 26 -5 L 27 0 Z"), // y
    (75, "M 1 72 H 60 V 60 L 20 14 H 61 V 0 H 0 V 12 L 40 58 H 1 Z"), // z
    (61, "M 45 108 V 95 H 38 Q 28 95 28 84 V 64 Q 28 49 16 43 Q 28 37 28 22 V 2 Q 28 -9 38 -9 H 45 V -22 H 35 Q 13 -22 13 1 V 22 Q 13 36 0 36 V 50 Q 13 50 13 64 V 85 Q 13 108 35 108 Z"), // {
    (32, "M 0 108 H 15 V -22 H 0 Z"), // |
    (61, "M 0 108 V 95 H 7 Q 17 95 17 84 V 64 Q 17 49 29 43 Q 17 37 17 22 V 2 Q 17 -9 7 -9 H 0 V -22 H 10 Q 32 -22 32 1 V 22 Q 32 36 45 36 V 50 Q 32 50 32 64 V 85 Q 32 108 10 108 Z"), // }
    (87, "M 0 38 Q 4 60 21 60 Q 29 60 40 54 Q 49 49 52 49 Q 59 49 61 60 H 73 Q 69 37 52 37 Q 44 37 33 43 Q 24 48 21 48 Q 14 48 12 38 Z"), // ~
];
