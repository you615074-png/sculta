//! Minimal zero-dependency pure-Rust PNG decoder (RFC 1951 Inflate + 5 PNG scanline filters)
//! and texture sampler for `Studio` software rendering.
//!
//! Supports 8-bit Grayscale (0), RGB (2), Indexed/Palette (3), Grayscale+Alpha (4), and
//! RGBA (6) non-interlaced PNGs, with strict anti-decompression-bomb dimension and byte caps.

use crate::mesh::Texture;
use std::sync::Arc;

/// Maximum accepted image width or height in pixels.
pub const MAX_PNG_DIM: u32 = 4096;
/// Maximum accepted decoded RGBA output or inflated scanline byte size per image (32 MiB).
pub const MAX_PNG_BYTES: usize = 32 * 1024 * 1024;
/// Maximum total decoded RGBA texture memory allowed across a single Studio render (32 MiB).
pub const MAX_SCENE_TEXTURE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum number of chunks accepted in a single PNG stream (prevents empty-chunk floods).
const MAX_PNG_CHUNKS: usize = 65_536;

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Decoded RGBA8 image returned by [`decode_png`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    /// Row-major straight sRGB RGBA8 pixels (`y = 0` at top, matching glTF `TEXCOORD_0`).
    pub rgba: Vec<u8>,
}

/// glTF 2.0 texture coordinate wrap mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WrapMode {
    Repeat,
    ClampToEdge,
    MirroredRepeat,
}

impl WrapMode {
    fn from_gltf(code: u16) -> Self {
        match code {
            33071 => Self::ClampToEdge,
            33648 => Self::MirroredRepeat,
            _ => Self::Repeat, // 10497 (REPEAT) or 0 (glTF default = REPEAT)
        }
    }
}

/// Decoded texture ready for fast bilinear/nearest sampling during `Studio` rasterization.
/// Shares decoded RGBA pixel buffers via `Arc<DecodedImage>` across materials and samplers.
#[derive(Debug)]
pub(super) struct DecodedTexture {
    pub image: Arc<DecodedImage>,
    pub wrap_s: WrapMode,
    pub wrap_t: WrapMode,
    pub nearest: bool,
}

impl DecodedTexture {
    /// Wrap an already-decoded shared image with a material's glTF sampler settings.
    pub(super) fn from_decoded_image(image: Arc<DecodedImage>, sampler: [u16; 4]) -> Self {
        let mag = sampler[0];
        let min = sampler[1];
        let nearest = mag == 9728 || (mag == 0 && matches!(min, 9728 | 9984 | 9986));
        Self {
            image,
            wrap_s: WrapMode::from_gltf(sampler[2]),
            wrap_t: WrapMode::from_gltf(sampler[3]),
            nearest,
        }
    }

    /// Check whether a [`Texture`] carries a PNG stream eligible for decoding.
    pub(super) fn is_png(tex: &Texture) -> bool {
        tex.mime == "image/png" || tex.data.starts_with(&PNG_SIG)
    }

    /// Sample straight sRGB `[r, g, b, a]` in `0.0..=1.0` at Sculta V-up UV `(u, v)`.
    ///
    /// Sculta stores mesh UVs in V-up convention (`v = 0` at bottom, `v = 1` at top;
    /// `import.rs` and `export.rs` flip `1.0 - v` across the glTF V-down boundary), while
    /// decoded PNG scanlines are top-down (`y = 0` at top), so `v` is flipped before wrapping.
    #[inline]
    pub(super) fn sample_rgba(&self, u: f32, v: f32) -> [f32; 4] {
        let w = self.image.width;
        let h = self.image.height;
        if w == 0 || h == 0 {
            return [1.0; 4];
        }
        let u = if u.is_finite() { u } else { 0.0 };
        let v = if v.is_finite() { 1.0 - v } else { 1.0 };
        let v = if v.is_finite() { v } else { 1.0 };
        if self.nearest {
            let uu = wrap_coord(u, self.wrap_s);
            let vv = wrap_coord(v, self.wrap_t);
            let x = ((uu * w as f32).floor() as isize).clamp(0, w as isize - 1) as usize;
            let y = ((vv * h as f32).floor() as isize).clamp(0, h as isize - 1) as usize;
            return self.fetch(x, y);
        }

        let fx = wrap_coord(u, self.wrap_s) * w as f32 - 0.5;
        let fy = wrap_coord(v, self.wrap_t) * h as f32 - 0.5;
        let x0_i = fx.floor() as isize;
        let y0_i = fy.floor() as isize;
        let tx = (fx - x0_i as f32).clamp(0.0, 1.0);
        let ty = (fy - y0_i as f32).clamp(0.0, 1.0);

        let x0 = wrap_index(x0_i, w, self.wrap_s);
        let x1 = wrap_index(x0_i + 1, w, self.wrap_s);
        let y0 = wrap_index(y0_i, h, self.wrap_t);
        let y1 = wrap_index(y0_i + 1, h, self.wrap_t);

        let c00 = self.fetch(x0, y0);
        let c10 = self.fetch(x1, y0);
        let c01 = self.fetch(x0, y1);
        let c11 = self.fetch(x1, y1);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
        ]
    }

    #[inline]
    fn fetch(&self, x: usize, y: usize) -> [f32; 4] {
        let idx = (y * self.image.width + x) * 4;
        const INV_255: f32 = 1.0 / 255.0;
        [
            self.image.rgba[idx] as f32 * INV_255,
            self.image.rgba[idx + 1] as f32 * INV_255,
            self.image.rgba[idx + 2] as f32 * INV_255,
            self.image.rgba[idx + 3] as f32 * INV_255,
        ]
    }
}

#[inline]
fn wrap_coord(t: f32, mode: WrapMode) -> f32 {
    match mode {
        WrapMode::ClampToEdge => t.clamp(0.0, 1.0),
        WrapMode::Repeat => t.rem_euclid(1.0),
        WrapMode::MirroredRepeat => {
            let p = t.rem_euclid(2.0);
            if p <= 1.0 { p } else { 2.0 - p }
        }
    }
}

#[inline]
fn wrap_index(i: isize, len: usize, mode: WrapMode) -> usize {
    let n = len as isize;
    match mode {
        WrapMode::ClampToEdge => i.clamp(0, n - 1) as usize,
        WrapMode::Repeat => i.rem_euclid(n) as usize,
        WrapMode::MirroredRepeat => {
            let period = 2 * n;
            let p = i.rem_euclid(period);
            if p < n { p as usize } else { (period - 1 - p) as usize }
        }
    }
}

/// Decode a non-interlaced 8-bit PNG into straight sRGB RGBA8 pixels.
///
/// Supports color types 0 (Grayscale), 2 (RGB), 3 (Indexed with `PLTE` + optional `tRNS`),
/// 4 (Grayscale+Alpha), and 6 (RGBA), and all 5 PNG scanline filters.
/// Rejects images larger than [`MAX_PNG_DIM`] on either axis or exceeding [`MAX_PNG_BYTES`].
pub fn decode_png(bytes: &[u8]) -> Result<DecodedImage, String> {
    decode_png_with_budget(bytes, MAX_PNG_BYTES)
}

/// Decode a PNG enforcing an explicit decoded RGBA byte cap `max_rgba_bytes` (capped at [`MAX_PNG_BYTES`]).
/// Rejects over-budget images at `IHDR` before inflating or allocating pixel buffers.
pub(super) fn decode_png_with_budget(
    bytes: &[u8],
    max_rgba_bytes: usize,
) -> Result<DecodedImage, String> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIG {
        return Err("invalid PNG signature".into());
    }
    let rgba_limit = max_rgba_bytes.min(MAX_PNG_BYTES);
    let mut pos = 8usize;

    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut seen_ihdr = false;
    let mut seen_plte = false;
    let mut seen_trns = false;
    let mut seen_idat = false;
    let mut idat_finished = false;
    let mut seen_iend = false;
    let mut chunk_count = 0usize;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut first_idat: Option<&[u8]> = None;
    let mut idat_buf: Vec<u8> = Vec::new();
    let mut total_idat_len = 0usize;

    while pos < bytes.len() {
        chunk_count += 1;
        if chunk_count > MAX_PNG_CHUNKS {
            return Err(format!("PNG chunk count exceeds limit {MAX_PNG_CHUNKS}"));
        }
        if pos + 12 > bytes.len() {
            return Err("truncated PNG chunk header".into());
        }
        let len = u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]) as usize;
        let tag: [u8; 4] = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_string())?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| "PNG chunk length overflow".to_string())?;
        if crc_end > bytes.len() {
            return Err("truncated PNG chunk payload".into());
        }
        let data = &bytes[data_start..data_end];
        let expected_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let actual_crc = super::crc32(&tag, data);
        if actual_crc != expected_crc {
            return Err(format!(
                "PNG chunk CRC mismatch in {:?}",
                String::from_utf8_lossy(&tag)
            ));
        }
        pos = crc_end;

        if !seen_ihdr {
            if &tag != b"IHDR" {
                return Err("PNG missing leading IHDR chunk".into());
            }
            if data.len() != 13 {
                return Err("PNG IHDR chunk must be 13 bytes".into());
            }
            width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
            height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
            let bit_depth = data[8];
            color_type = data[9];
            let compression = data[10];
            let filter_method = data[11];
            let interlace = data[12];
            if width == 0 || height == 0 {
                return Err("PNG dimensions must be positive".into());
            }
            if width > MAX_PNG_DIM || height > MAX_PNG_DIM {
                return Err(format!(
                    "PNG dimensions {width}x{height} exceed limit {MAX_PNG_DIM}x{MAX_PNG_DIM}"
                ));
            }
            if bit_depth != 8 {
                return Err(format!("unsupported PNG bit depth {bit_depth} (expected 8)"));
            }
            if !matches!(color_type, 0 | 2 | 3 | 4 | 6) {
                return Err(format!("unsupported PNG color type {color_type}"));
            }
            if compression != 0 || filter_method != 0 {
                return Err("unsupported PNG compression or filter method".into());
            }
            if interlace != 0 {
                return Err("interlaced PNGs are not supported".into());
            }
            let rgba_bytes = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| "PNG decoded size overflow".to_string())?;
            if rgba_bytes > rgba_limit {
                return Err(format!(
                    "PNG decoded RGBA size {rgba_bytes} exceeds limit {rgba_limit}"
                ));
            }
            seen_ihdr = true;
            continue;
        }

        if seen_idat && &tag != b"IDAT" {
            idat_finished = true;
        }

        match &tag {
            b"IHDR" => return Err("duplicate PNG IHDR chunk".into()),
            b"PLTE" => {
                if seen_plte {
                    return Err("duplicate PNG PLTE chunk".into());
                }
                if seen_idat {
                    return Err("PNG PLTE chunk must appear before IDAT".into());
                }
                if matches!(color_type, 0 | 4) {
                    return Err("PNG PLTE chunk not allowed for grayscale color type".into());
                }
                if data.is_empty() || data.len() % 3 != 0 || data.len() > 256 * 3 {
                    return Err("invalid PNG PLTE chunk length".into());
                }
                palette.reserve(data.len() / 3);
                for rgb in data.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
                seen_plte = true;
            }
            b"tRNS" => {
                if seen_trns {
                    return Err("duplicate PNG tRNS chunk".into());
                }
                if seen_idat {
                    return Err("PNG tRNS chunk must appear before IDAT".into());
                }
                if color_type == 3 && !seen_plte {
                    return Err("PNG tRNS chunk must appear after PLTE for indexed images".into());
                }
                if data.len() > 256 {
                    return Err("invalid PNG tRNS chunk length".into());
                }
                trns = data.to_vec();
                seen_trns = true;
            }
            b"IDAT" => {
                if idat_finished {
                    return Err("non-contiguous PNG IDAT chunks".into());
                }
                seen_idat = true;
                if data.is_empty() {
                    continue;
                }
                total_idat_len = total_idat_len
                    .checked_add(data.len())
                    .ok_or_else(|| "PNG IDAT size overflow".to_string())?;
                if total_idat_len > MAX_PNG_BYTES {
                    return Err(format!(
                        "PNG compressed IDAT size {total_idat_len} exceeds limit {MAX_PNG_BYTES}"
                    ));
                }
                if idat_buf.is_empty() && first_idat.is_none() {
                    first_idat = Some(data);
                } else {
                    if let Some(first) = first_idat.take() {
                        idat_buf.reserve(first.len() + data.len());
                        idat_buf.extend_from_slice(first);
                    }
                    idat_buf.extend_from_slice(data);
                }
            }
            b"IEND" => {
                if !data.is_empty() {
                    return Err("PNG IEND chunk must be empty".into());
                }
                seen_iend = true;
                break;
            }
            _ => {
                // Bit 5 of the first tag byte is 0 for critical chunks (ISO/IEC 15948).
                if (tag[0] & 0x20) == 0 {
                    return Err(format!(
                        "unknown critical PNG chunk {:?}",
                        String::from_utf8_lossy(&tag)
                    ));
                }
            }
        }
    }

    if !seen_ihdr || !seen_iend || !seen_idat || total_idat_len == 0 {
        return Err("incomplete PNG stream (missing IHDR, IDAT, or IEND)".into());
    }
    if color_type == 3 && palette.is_empty() {
        return Err("indexed PNG missing PLTE chunk".into());
    }

    let bpp: usize = match color_type {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => return Err(format!("unsupported PNG color type {color_type}")),
    };
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w
        .checked_mul(bpp)
        .ok_or_else(|| "PNG row stride overflow".to_string())?;
    let stride = row_bytes
        .checked_add(1)
        .ok_or_else(|| "PNG row stride overflow".to_string())?;
    let expected_raw_len = stride
        .checked_mul(h)
        .ok_or_else(|| "PNG raw image size overflow".to_string())?;
    if expected_raw_len > MAX_PNG_BYTES {
        return Err(format!(
            "PNG raw scanline size {expected_raw_len} exceeds limit {MAX_PNG_BYTES}"
        ));
    }

    let zlib_bytes: &[u8] = if !idat_buf.is_empty() {
        &idat_buf
    } else if let Some(first) = first_idat {
        first
    } else {
        return Err("PNG has no compressed image data".into());
    };

    let raw = inflate_zlib(zlib_bytes, expected_raw_len)?;
    if raw.len() != expected_raw_len {
        return Err(format!(
            "PNG inflated byte count {} does not match expected {}",
            raw.len(),
            expected_raw_len
        ));
    }

    let rgba = unfilter_and_expand(&raw, w, h, bpp, color_type, &palette, &trns)?;
    Ok(DecodedImage {
        width: w,
        height: h,
        rgba,
    })
}

fn unfilter_and_expand(
    raw: &[u8],
    w: usize,
    h: usize,
    bpp: usize,
    color_type: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
) -> Result<Vec<u8>, String> {
    let row_bytes = w * bpp;
    let stride = row_bytes + 1;
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    let mut rgba = vec![0u8; w * h * 4];

    let trns_gray = (color_type == 0 && trns.len() == 2)
        .then(|| u16::from_be_bytes([trns[0], trns[1]]));
    let trns_rgb = (color_type == 2 && trns.len() == 6).then(|| {
        [
            u16::from_be_bytes([trns[0], trns[1]]),
            u16::from_be_bytes([trns[2], trns[3]]),
            u16::from_be_bytes([trns[4], trns[5]]),
        ]
    });

    for y in 0..h {
        let src = &raw[y * stride..(y + 1) * stride];
        let filter = src[0];
        let scan = &src[1..];
        match filter {
            0 => cur.copy_from_slice(scan),
            1 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { cur[i - bpp] } else { 0 };
                    cur[i] = scan[i].wrapping_add(a);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    cur[i] = scan[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                    let b = prev[i] as u16;
                    cur[i] = scan[i].wrapping_add(((a + b) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { cur[i - bpp] } else { 0 };
                    let b = prev[i];
                    let c = if i >= bpp { prev[i - bpp] } else { 0 };
                    cur[i] = scan[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => return Err(format!("invalid PNG scanline filter type {other}")),
        }

        let dst_row = &mut rgba[y * w * 4..(y + 1) * w * 4];
        match color_type {
            0 => {
                for (x, &g) in cur.iter().enumerate() {
                    let a = if trns_gray == Some(u16::from(g)) { 0 } else { 255 };
                    let di = x * 4;
                    dst_row[di] = g;
                    dst_row[di + 1] = g;
                    dst_row[di + 2] = g;
                    dst_row[di + 3] = a;
                }
            }
            2 => {
                for (x, px) in cur.chunks_exact(3).enumerate() {
                    let a = if trns_rgb
                        == Some([u16::from(px[0]), u16::from(px[1]), u16::from(px[2])])
                    {
                        0
                    } else {
                        255
                    };
                    let di = x * 4;
                    dst_row[di] = px[0];
                    dst_row[di + 1] = px[1];
                    dst_row[di + 2] = px[2];
                    dst_row[di + 3] = a;
                }
            }
            3 => {
                for (x, &idx) in cur.iter().enumerate() {
                    let rgb = *palette
                        .get(idx as usize)
                        .ok_or_else(|| format!("PNG palette index {idx} out of bounds"))?;
                    let a = trns.get(idx as usize).copied().unwrap_or(255);
                    let di = x * 4;
                    dst_row[di] = rgb[0];
                    dst_row[di + 1] = rgb[1];
                    dst_row[di + 2] = rgb[2];
                    dst_row[di + 3] = a;
                }
            }
            4 => {
                for (x, px) in cur.chunks_exact(2).enumerate() {
                    let di = x * 4;
                    dst_row[di] = px[0];
                    dst_row[di + 1] = px[0];
                    dst_row[di + 2] = px[0];
                    dst_row[di + 3] = px[1];
                }
            }
            6 => {
                dst_row.copy_from_slice(&cur);
            }
            _ => return Err(format!("unsupported PNG color type {color_type}")),
        }

        std::mem::swap(&mut prev, &mut cur);
    }

    Ok(rgba)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Inflate a zlib-wrapped RFC 1951 deflate stream with a hard output cap `max_out`.
fn inflate_zlib(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("truncated zlib stream".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err("unsupported zlib compression method (expected deflate)".into());
    }
    if (cmf >> 4) > 7 {
        return Err("invalid zlib window size".into());
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("invalid zlib header checksum".into());
    }
    if (flg & 0x20) != 0 {
        return Err("preset zlib dictionaries are not supported".into());
    }

    let mut br = BitReader::new(&data[2..]);
    let mut out = Vec::with_capacity(max_out.min(65536));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_le()? as usize;
                let nlen = br.read_u16_le()? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err("deflate stored block length complement mismatch".into());
                }
                if out.len().saturating_add(len) > max_out {
                    return Err("deflate output exceeds maximum allowed size".into());
                }
                let slice = br.read_bytes(len)?;
                out.extend_from_slice(slice);
            }
            1 => {
                let (lit_tree, dist_tree) = fixed_huffman_trees()?;
                decode_huffman_block(&mut br, &lit_tree, &dist_tree, &mut out, max_out)?;
            }
            2 => {
                let (lit_tree, dist_tree) = read_dynamic_trees(&mut br)?;
                decode_huffman_block(&mut br, &lit_tree, &dist_tree, &mut out, max_out)?;
            }
            _ => return Err("reserved deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }

    // Read the 4-byte Adler-32 trailer at the exact byte-aligned boundary after BFINAL.
    br.align_byte();
    let trailer = br
        .read_bytes(4)
        .map_err(|_| "truncated zlib Adler-32 trailer".to_string())?;
    let expected_adler = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    if adler32(&out) != expected_adler {
        return Err("zlib Adler-32 checksum mismatch".into());
    }
    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, min_bits: u8) {
        while self.bit_cnt < min_bits && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            return Err("unexpected end of deflate bitstream".into());
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        // Put back any whole buffered bytes so we can borrow directly from `self.data`.
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.byte_pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        let end = self
            .byte_pos
            .checked_add(len)
            .ok_or_else(|| "deflate stored block overflow".to_string())?;
        if end > self.data.len() {
            return Err("unexpected end of deflate stored block".into());
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

const MAX_BITS: usize = 15;
const FAST_BITS: u8 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;

/// Canonical Huffman table with 9-bit fast LUT and canonical fallback for 10..=15-bit codes.
struct HuffmanTable {
    /// Entry packs `(sym << 4) | bits` when `bits > 0`, or `0` when code is longer than `FAST_BITS`.
    fast: [u16; FAST_SIZE],
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HuffmanKind {
    CodeLength,
    LitLen,
    Dist,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8], kind: HuffmanKind) -> Result<Self, String> {
        let max_allowed = match kind {
            HuffmanKind::CodeLength => 7,
            HuffmanKind::LitLen | HuffmanKind::Dist => MAX_BITS,
        };
        let mut counts = [0u16; MAX_BITS + 1];
        let mut max_len = 0usize;
        for &len in lengths {
            let l = usize::from(len);
            if l > max_allowed {
                return Err(format!("Huffman code length {l} exceeds {max_allowed}"));
            }
            if l > 0 {
                counts[l] += 1;
                max_len = max_len.max(l);
            }
        }

        if max_len == 0 {
            return match kind {
                HuffmanKind::Dist => Ok(Self {
                    fast: [0; FAST_SIZE],
                    counts,
                    symbols: Vec::new(),
                }),
                HuffmanKind::CodeLength | HuffmanKind::LitLen => {
                    Err("empty Huffman tree".into())
                }
            };
        }

        // Validate Kraft code space against both over-subscribed and under-subscribed trees
        // (matching RFC 1951 / zlib inflate_table rules).
        let mut left = 1i32;
        for &c in &counts[1..=max_len] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err("over-subscribed Huffman tree".into());
            }
        }
        if left > 0 {
            let single_symbol_ok =
                matches!(kind, HuffmanKind::LitLen | HuffmanKind::Dist) && max_len == 1 && counts[1] == 1;
            if !single_symbol_ok {
                return Err("incomplete (under-subscribed) Huffman tree".into());
            }
        }

        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for bits in 1..=MAX_BITS {
            offsets[bits] = total;
            total += counts[bits];
        }

        let mut symbols = vec![0u16; usize::from(total)];
        let mut next_off = offsets;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = usize::from(len);
                symbols[usize::from(next_off[l])] = sym as u16;
                next_off[l] += 1;
            }
        }

        // Populate 9-bit reversed-bit LUT for O(1) decoding of short codes.
        let mut fast = [0u16; FAST_SIZE];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for (bits, &count) in counts.iter().enumerate().skip(1).take(usize::from(FAST_BITS)) {
            let cnt = usize::from(count);
            let step = 1usize << bits;
            for _ in 0..cnt {
                let sym = symbols[sym_idx];
                sym_idx += 1;
                let rev = reverse_bits(code, bits as u8) as usize;
                let packed = (sym << 4) | (bits as u16);
                let mut idx = rev;
                while idx < FAST_SIZE {
                    fast[idx] = packed;
                    idx += step;
                }
                code += 1;
            }
            code <<= 1;
        }

        Ok(Self {
            fast,
            counts,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        br.fill(MAX_BITS as u8);
        if br.bit_cnt == 0 {
            return Err("unexpected end of Huffman stream".into());
        }
        let peek = (br.bit_buf as usize) & (FAST_SIZE - 1);
        let entry = self.fast[peek];
        if entry != 0 {
            let bits = (entry & 0xF) as u8;
            if br.bit_cnt >= bits {
                br.bit_buf >>= bits;
                br.bit_cnt -= bits;
                return Ok(entry >> 4);
            }
        }

        // Fallback canonical bit-by-bit decode for codes > 9 bits or near end-of-stream.
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=MAX_BITS {
            let bit = br.read_bits(1)? as i32;
            code |= bit;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                let sym_pos = index + (code - first) as usize;
                return self
                    .symbols
                    .get(sym_pos)
                    .copied()
                    .ok_or_else(|| "invalid Huffman symbol".to_string());
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code".into())
    }
}

#[inline]
fn reverse_bits(val: u32, bits: u8) -> u32 {
    val.reverse_bits() >> (32 - u32::from(bits))
}

fn fixed_huffman_trees() -> Result<(HuffmanTable, HuffmanTable), String> {
    let mut lit_lengths = [0u8; 288];
    for item in &mut lit_lengths[0..=143] {
        *item = 8;
    }
    for item in &mut lit_lengths[144..=255] {
        *item = 9;
    }
    for item in &mut lit_lengths[256..=279] {
        *item = 7;
    }
    for item in &mut lit_lengths[280..=287] {
        *item = 8;
    }
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTable::from_lengths(&lit_lengths, HuffmanKind::LitLen)?,
        HuffmanTable::from_lengths(&dist_lengths, HuffmanKind::Dist)?,
    ))
}

fn read_dynamic_trees(br: &mut BitReader<'_>) -> Result<(HuffmanTable, HuffmanTable), String> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("invalid dynamic Huffman header counts".into());
    }

    let mut cl_lengths = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lengths[idx] = br.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTable::from_lengths(&cl_lengths, HuffmanKind::CodeLength)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_tree.decode(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let Some(&prev) = lengths.last() else {
                    return Err("deflate repeat code 16 with no previous length".into());
                };
                let rep = br.read_bits(2)? as usize + 3;
                if lengths.len() + rep > total {
                    return Err("deflate code length repeat overflows table".into());
                }
                lengths.resize(lengths.len() + rep, prev);
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if lengths.len() + rep > total {
                    return Err("deflate zero repeat overflows table".into());
                }
                lengths.resize(lengths.len() + rep, 0);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if lengths.len() + rep > total {
                    return Err("deflate long zero repeat overflows table".into());
                }
                lengths.resize(lengths.len() + rep, 0);
            }
            _ => return Err("invalid code length symbol".into()),
        }
    }

    if lengths[256] == 0 {
        return Err("dynamic Huffman table missing end-of-block symbol 256".into());
    }
    let lit_tree = HuffmanTable::from_lengths(&lengths[..hlit], HuffmanKind::LitLen)?;
    let dist_tree = HuffmanTable::from_lengths(&lengths[hlit..], HuffmanKind::Dist)?;
    Ok((lit_tree, dist_tree))
}

fn decode_huffman_block(
    br: &mut BitReader<'_>,
    lit_tree: &HuffmanTable,
    dist_tree: &HuffmanTable,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), String> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
        1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        12, 13, 13,
    ];

    loop {
        let sym = lit_tree.decode(br)?;
        if sym < 256 {
            if out.len() >= max_out {
                return Err("deflate output exceeds maximum allowed size".into());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = usize::from(sym - 257);
            if li >= LEN_BASE.len() {
                return Err(format!("invalid deflate length symbol {sym}"));
            }
            let len = usize::from(LEN_BASE[li]) + br.read_bits(LEN_EXTRA[li])? as usize;
            let di = usize::from(dist_tree.decode(br)?);
            if di >= DIST_BASE.len() {
                return Err(format!("invalid deflate distance symbol {di}"));
            }
            let dist = usize::from(DIST_BASE[di]) + br.read_bits(DIST_EXTRA[di])? as usize;
            if dist == 0 || dist > out.len() {
                return Err("deflate back-reference distance out of bounds".into());
            }
            if out.len().saturating_add(len) > max_out {
                return Err("deflate output exceeds maximum allowed size".into());
            }
            let start = out.len() - dist;
            if dist >= len {
                out.extend_from_within(start..start + len);
            } else {
                out.reserve(len);
                for i in 0..len {
                    let b = out[start + i];
                    out.push(b);
                }
            }
        }
    }
}
