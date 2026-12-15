//! Pixel-level verification tests for `RenderQuality::Studio` (512x512 shadow maps,
//! Cook-Torrance GGX PBR + analytic studio softbox IBL, pure-Rust PNG texture decoding
//! and sampling, SSR-Lite screen-space refraction, and anti-bomb PNG safety).

use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh, Texture};
use sculta_core::primitives::{make_box, make_sphere};
use sculta_core::render::{
    decode_png, render_camera_png_bytes_with_quality, render_quad_png_bytes,
    render_quad_png_bytes_with_quality, render_view_png_bytes, render_view_png_bytes_with_quality,
    Camera, PreviewOptions, RenderQuality,
};
use std::sync::Arc;

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        let mut c = (crc ^ u32::from(b)) & 0xFF;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        crc = c ^ (crc >> 8);
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(tag, data).to_be_bytes());
}

/// Wrap raw bytes in a valid stored-block (BTYPE=00) zlib stream.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(65535).collect()
    };
    for (idx, ch) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        z.push(u8::from(is_last));
        let len = ch.len() as u16;
        let nlen = !len;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&nlen.to_le_bytes());
        z.extend_from_slice(ch);
    }
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ai, bi, ci) = (i32::from(a), i32::from(b), i32::from(c));
    let p = ai + bi - ci;
    let (pa, pb, pc) = ((p - ai).abs(), (p - bi).abs(), (p - ci).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Encode raw pixel rows into a valid PNG with explicit color type, filter byte, optional PLTE/tRNS.
fn make_test_png(
    w: u32,
    h: u32,
    color_type: u8,
    filter: u8,
    pixels: &[u8],
    plte: Option<&[[u8; 3]]>,
    trns: Option<&[u8]>,
) -> Vec<u8> {
    let bpp = match color_type {
        0 | 3 => 1usize,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => 4,
    };
    let row_bytes = w as usize * bpp;
    let mut raw = Vec::with_capacity(h as usize * (1 + row_bytes));
    let mut prev = vec![0u8; row_bytes];
    for y in 0..h as usize {
        let row = &pixels[y * row_bytes..(y + 1) * row_bytes];
        raw.push(filter);
        for i in 0..row_bytes {
            let a = if i >= bpp { row[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let fbyte = match filter {
                0 => row[i],
                1 => row[i].wrapping_sub(a),
                2 => row[i].wrapping_sub(b),
                3 => row[i].wrapping_sub(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => row[i].wrapping_sub(paeth(a, b, c)),
                _ => row[i],
            };
            raw.push(fbyte);
        }
        prev.copy_from_slice(row);
    }

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    push_chunk(&mut png, b"IHDR", &ihdr);
    if let Some(pal) = plte {
        let mut pdata = Vec::with_capacity(pal.len() * 3);
        for rgb in pal {
            pdata.extend_from_slice(rgb);
        }
        push_chunk(&mut png, b"PLTE", &pdata);
    }
    if let Some(t) = trns {
        push_chunk(&mut png, b"tRNS", t);
    }
    let z = zlib_stored(&raw);
    push_chunk(&mut png, b"IDAT", &z);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

fn avg_luma(rgba: &[u8], w: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> f64 {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            sum += 0.2126 * f64::from(rgba[i])
                + 0.7152 * f64::from(rgba[i + 1])
                + 0.0722 * f64::from(rgba[i + 2]);
            cnt += 1;
        }
    }
    sum / (cnt.max(1) as f64)
}

#[test]
fn fast_mode_is_default_and_bit_identical() {
    assert_eq!(RenderQuality::default(), RenderQuality::Fast);
    assert_eq!(RenderQuality::parse("fast"), Ok(RenderQuality::Fast));
    assert_eq!(RenderQuality::parse("STUDIO"), Ok(RenderQuality::Studio));
    assert!(RenderQuality::parse("ultra").is_err());

    let mesh = make_box(2.0, 1.5, 1.0, 0);
    let a = render_quad_png_bytes(&mesh, 256).expect("fast quad");
    let b = render_quad_png_bytes_with_quality(&mesh, 256, RenderQuality::Fast).expect("fast explicit");
    assert_eq!(a, b);
}

#[test]
fn shadow_map_darkens_occluded_floor_pixels() {
    let camera = Camera {
        eye: [0.0, -4.5, 3.6],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: 256,
        height: 256,
        ortho_height: Some(5.5),
        fov_y_degrees: None,
    };

    let make_floor = || {
        let mut floor = make_box(6.0, 6.0, 0.2, 0);
        floor.translate(Vec3::new(0.0, 0.0, -0.1));
        let mat = floor.add_material(Material {
            color: [0.85, 0.85, 0.85, 1.0],
            metallic: 0.0,
            roughness: 0.85,
            ..Default::default()
        });
        for f in &mut floor.faces {
            f.mat_id = mat;
        }
        floor
    };

    let floor_only = make_floor();
    let mut with_caster = make_floor();
    // Place an opaque caster along key_dir from (0, 0, 0) so its shadow lands squarely on center of floor,
    // while sitting high enough in Z that it does not occlude the camera's view of (0, 0, 0).
    let fwd = (Vec3::ZERO - Vec3::new(0.0, -4.5, 3.6)).normalized();
    let right = fwd.cross(Vec3::Z).normalized();
    let up = right.cross(fwd).normalized();
    let key_dir = (right * 0.45 + up * 0.65 - fwd * 0.62).normalized();

    let mut caster = make_box(1.1, 1.1, 0.4, 1);
    caster.translate(key_dir * 2.2);
    let cmat = caster.add_material(Material {
        color: [0.6, 0.3, 0.3, 1.0],
        ..Default::default()
    });
    for f in &mut caster.faces {
        f.mat_id = cmat;
    }
    with_caster.append_mesh(&caster);

    let unoccluded_png =
        render_camera_png_bytes_with_quality(&floor_only, &camera, RenderQuality::Studio)
            .expect("render unoccluded studio");
    let shadowed_png =
        render_camera_png_bytes_with_quality(&with_caster, &camera, RenderQuality::Studio)
            .expect("render shadowed studio");

    let unocc = decode_png(&unoccluded_png).expect("decode unoccluded");
    let shad = decode_png(&shadowed_png).expect("decode shadowed");

    // Center pixel patch corresponds to world (0, 0, 0) on the floor.
    let luma_lit = avg_luma(&unocc.rgba, unocc.width, 120, 136, 120, 136);
    let luma_shadow = avg_luma(&shad.rgba, shad.width, 120, 136, 120, 136);
    assert!(
        luma_lit - luma_shadow > 25.0,
        "expected visible shadow darkening at floor center: lit={luma_lit:.1}, shadowed={luma_shadow:.1}"
    );

    // Far-left lit floor region should remain unshadowed and free of shadow acne.
    let side_lit_base = avg_luma(&unocc.rgba, unocc.width, 40, 60, 140, 160);
    let side_lit_with = avg_luma(&shad.rgba, shad.width, 40, 60, 140, 160);
    assert!(
        (side_lit_base - side_lit_with).abs() < 4.0,
        "unoccluded floor should match closely: base={side_lit_base:.1}, with={side_lit_with:.1}"
    );
}

#[test]
fn metallic_and_roughness_distinguish_specular_and_ibl() {
    let make_mat_sphere = |color: [f32; 4], metallic: f32, roughness: f32| {
        let mut s = make_sphere(1.0, 32, 20, 0);
        s.smooth_angle_deg = Some(60.0);
        let mat = s.add_material(Material {
            color,
            metallic,
            roughness,
            ..Default::default()
        });
        for f in &mut s.faces {
            f.mat_id = mat;
        }
        s
    };

    let shiny_metal = make_mat_sphere([0.92, 0.78, 0.45, 1.0], 1.0, 0.08);
    let matte_dielectric = make_mat_sphere([0.92, 0.78, 0.45, 1.0], 0.0, 0.92);
    let glossy_blue = make_mat_sphere([0.12, 0.18, 0.72, 1.0], 0.0, 0.08);
    let matte_blue = make_mat_sphere([0.12, 0.18, 0.72, 1.0], 0.0, 0.92);

    // Fast mode ignores metallic/roughness so metal & dielectric render identically.
    let fast_m = render_view_png_bytes(&shiny_metal, 192, "iso").expect("fast metal");
    let fast_d = render_view_png_bytes(&matte_dielectric, 192, "iso").expect("fast dielectric");
    assert_eq!(fast_m, fast_d);

    let opts = PreviewOptions {
        transparent: true,
        hide_labels: true,
    };
    let studio_metal = decode_png(
        &render_view_png_bytes_with_quality(&shiny_metal, 192, "iso", opts, RenderQuality::Studio)
            .expect("studio metal"),
    )
    .expect("decode metal");
    let studio_matte = decode_png(
        &render_view_png_bytes_with_quality(
            &matte_dielectric,
            192,
            "iso",
            opts,
            RenderQuality::Studio,
        )
        .expect("studio matte"),
    )
    .expect("decode matte");
    let studio_glossy_blue = decode_png(
        &render_view_png_bytes_with_quality(&glossy_blue, 192, "iso", opts, RenderQuality::Studio)
            .expect("studio glossy blue"),
    )
    .expect("decode glossy blue");
    let studio_matte_blue = decode_png(
        &render_view_png_bytes_with_quality(&matte_blue, 192, "iso", opts, RenderQuality::Studio)
            .expect("studio matte blue"),
    )
    .expect("decode matte blue");

    let opaque_luma_stats = |img: &sculta_core::render::DecodedImage| -> (f64, f64, f64) {
        let mut lumas = Vec::new();
        for px in img.rgba.chunks_exact(4) {
            if px[3] == 255 {
                let l = 0.2126 * f64::from(px[0])
                    + 0.7152 * f64::from(px[1])
                    + 0.0722 * f64::from(px[2]);
                lumas.push(l);
            }
        }
        lumas.sort_by(f64::total_cmp);
        let lo = lumas[lumas.len() / 20];
        let hi = lumas[lumas.len() * 98 / 100];
        let mean = lumas.iter().sum::<f64>() / lumas.len() as f64;
        (lo, hi, mean)
    };

    let (m_lo, m_hi, _) = opaque_luma_stats(&studio_metal);
    let (d_lo, d_hi, _) = opaque_luma_stats(&studio_matte);
    assert!(
        (m_hi - m_lo) > (d_hi - d_lo) + 25.0,
        "polished metal should have wider specular/IBL contrast than matte dielectric: metal=[{m_lo:.1}..{m_hi:.1}], matte=[{d_lo:.1}..{d_hi:.1}]"
    );

    // Glossy blue dielectric should exhibit a bright neutral-white specular hotspot (high red channel)
    // that matte blue lacks.
    let max_red = |img: &sculta_core::render::DecodedImage| -> u8 {
        img.rgba
            .chunks_exact(4)
            .filter(|px| px[3] == 255)
            .map(|px| px[0])
            .max()
            .unwrap_or(0)
    };
    let glossy_r = max_red(&studio_glossy_blue);
    let matte_r = max_red(&studio_matte_blue);
    assert!(
        i32::from(glossy_r) > i32::from(matte_r) + 50,
        "glossy blue plastic should show bright white GGX specular highlight: glossy_r={glossy_r}, matte_r={matte_r}"
    );
}

#[test]
fn png_decoder_handles_all_filters_and_color_types_and_textures_render() {
    // 1. Verify all 5 scanline filters (None, Sub, Up, Average, Paeth) across 8-bit RGB & RGBA.
    let pixels_rgba: Vec<u8> = (0..16u8)
        .flat_map(|i| [i.wrapping_mul(17), i.wrapping_mul(37), 255 - i * 11, 200 + (i % 55)])
        .collect();
    for filter in 0..=4u8 {
        let png = make_test_png(4, 4, 6, filter, &pixels_rgba, None, None);
        let decoded = decode_png(&png).expect("decode rgba filter");
        assert_eq!((decoded.width, decoded.height), (4, 4));
        assert_eq!(decoded.rgba, pixels_rgba, "filter {filter} RGBA mismatch");
    }

    // 2. Verify Grayscale (0), RGB (2), Indexed (3 with PLTE+tRNS), and Gray+Alpha (4).
    let gray_png = make_test_png(2, 2, 0, 4, &[10, 80, 160, 240], None, None);
    let gray = decode_png(&gray_png).expect("decode gray");
    assert_eq!(gray.rgba[0..4], [10, 10, 10, 255]);
    assert_eq!(gray.rgba[12..16], [240, 240, 240, 255]);

    let rgb_png = make_test_png(2, 1, 2, 3, &[255, 0, 10, 0, 200, 50], None, None);
    let rgb = decode_png(&rgb_png).expect("decode rgb");
    assert_eq!(rgb.rgba, [255, 0, 10, 255, 0, 200, 50, 255]);

    let pal = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
    let idx_png = make_test_png(3, 1, 3, 1, &[0, 1, 2], Some(&pal), Some(&[255, 128]));
    let idx = decode_png(&idx_png).expect("decode indexed");
    assert_eq!(idx.rgba, [255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255]);

    let ga_png = make_test_png(2, 1, 4, 2, &[90, 255, 180, 64], None, None);
    let ga = decode_png(&ga_png).expect("decode gray+alpha");
    assert_eq!(ga.rgba, [90, 90, 90, 255, 180, 180, 180, 64]);

    // 3. Apply a crisp 2-color (left red, right blue) base_color_tex + green emissive_tex onto a quad,
    //    render in Studio mode (both ortho and perspective + near-plane clipping), and verify pixels.
    let mut base_px = Vec::with_capacity(4 * 4 * 4);
    let mut em_px = Vec::with_capacity(4 * 4 * 4);
    for _y in 0..4 {
        for x in 0..4 {
            if x < 2 {
                base_px.extend_from_slice(&[245, 20, 20, 255]);
                em_px.extend_from_slice(&[0, 0, 0, 255]);
            } else {
                base_px.extend_from_slice(&[20, 20, 245, 255]);
                em_px.extend_from_slice(&[0, 240, 0, 255]);
            }
        }
    }
    let base_png = make_test_png(4, 4, 6, 4, &base_px, None, None);
    let em_png = make_test_png(4, 4, 6, 1, &em_px, None, None);

    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(-1.0, 0.0, 1.0),
    ];
    let fi = mesh.add_face(vec![0, 1, 2, 3], 0, None);
    mesh.faces[fi].uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mat_id = mesh.add_material(Material {
        color: [1.0, 1.0, 1.0, 1.0],
        metallic: 0.0,
        roughness: 0.85,
        double_sided: true,
        base_color_tex: Some(Texture {
            name: "split".into(),
            mime: "image/png",
            data: Arc::from(base_png),
            sampler: [9728, 9728, 33071, 33071], // NEAREST + CLAMP_TO_EDGE
        }),
        ..Default::default()
    });
    mesh.faces[fi].mat_id = mat_id;

    let cam = Camera {
        eye: [0.0, -3.0, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: 160,
        height: 160,
        ortho_height: None,
        fov_y_degrees: Some(50.0),
    };
    let rendered = decode_png(
        &render_camera_png_bytes_with_quality(&mesh, &cam, RenderQuality::Studio)
            .expect("render textured quad"),
    )
    .expect("decode textured quad");

    // Left quadrant inside the quad should be strongly red; right quadrant strongly blue.
    let left_i = (80 * rendered.width + 55) * 4;
    let right_i = (80 * rendered.width + 105) * 4;
    assert!(
        i32::from(rendered.rgba[left_i]) > i32::from(rendered.rgba[left_i + 2]) + 80,
        "expected red on left of textured face, got {:?}",
        &rendered.rgba[left_i..left_i + 4]
    );
    assert!(
        i32::from(rendered.rgba[right_i + 2]) > i32::from(rendered.rgba[right_i]) + 80,
        "expected blue on right of textured face, got {:?}",
        &rendered.rgba[right_i..right_i + 4]
    );

    // Now test emissive_tex on a black base material: right side must glow green!
    mesh.materials[mat_id as usize].color = [0.02, 0.02, 0.02, 1.0];
    mesh.materials[mat_id as usize].base_color_tex = None;
    mesh.materials[mat_id as usize].emissive = [1.0, 1.0, 1.0];
    mesh.materials[mat_id as usize].emissive_strength = 1.5;
    mesh.materials[mat_id as usize].emissive_tex = Some(Texture {
        name: "em".into(),
        mime: "image/png",
        data: Arc::from(em_png),
        sampler: [9728, 9728, 33071, 33071],
    });
    let em_rendered = decode_png(
        &render_camera_png_bytes_with_quality(&mesh, &cam, RenderQuality::Studio)
            .expect("render emissive quad"),
    )
    .expect("decode emissive quad");
    assert!(
        i32::from(em_rendered.rgba[right_i + 1]) > i32::from(em_rendered.rgba[left_i + 1]) + 100,
        "expected green emissive glow on right half: left={:?}, right={:?}",
        &em_rendered.rgba[left_i..left_i + 4],
        &em_rendered.rgba[right_i..right_i + 4]
    );
}

#[test]
fn transmissive_lens_refracts_background_and_adds_fresnel() {
    // Background wall split at x = 0: bright red on left (x < 0), bright blue on right (x > 0).
    let build_scene = |ior: f32| {
        let mut scene = PolyMesh::new();
        let mut left_wall = make_box(2.5, 0.2, 4.0, 0);
        left_wall.translate(Vec3::new(-1.25, 1.6, 0.0));
        let lmat = left_wall.add_material(Material {
            color: [0.95, 0.08, 0.08, 1.0],
            roughness: 0.9,
            ..Default::default()
        });
        for f in &mut left_wall.faces {
            f.mat_id = lmat;
        }
        scene.append_mesh(&left_wall);

        let mut right_wall = make_box(2.5, 0.2, 4.0, 1);
        right_wall.translate(Vec3::new(1.25, 1.6, 0.0));
        let rmat = right_wall.add_material(Material {
            color: [0.08, 0.08, 0.95, 1.0],
            roughness: 0.9,
            ..Default::default()
        });
        for f in &mut right_wall.faces {
            f.mat_id = rmat;
        }
        scene.append_mesh(&right_wall);

        // Smooth curved glass sphere centered slightly to the right of the red/blue seam
        // so its curved normal shifts background rays across the red/blue boundary.
        let mut lens = make_sphere(0.95, 32, 20, 2);
        lens.smooth_angle_deg = Some(60.0);
        lens.translate(Vec3::new(0.25, 0.0, 0.0));
        let gmat = lens.add_material(Material {
            color: [0.98, 0.99, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.06,
            transmission: 0.95,
            ior,
            ..Default::default()
        });
        for f in &mut lens.faces {
            f.mat_id = gmat;
        }
        scene.append_mesh(&lens);
        scene
    };

    let cam = Camera {
        eye: [0.0, -4.5, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: 240,
        height: 240,
        ortho_height: Some(3.2),
        fov_y_degrees: None,
    };

    let no_refract = decode_png(
        &render_camera_png_bytes_with_quality(&build_scene(1.0), &cam, RenderQuality::Studio)
            .expect("render ior=1.0"),
    )
    .expect("decode ior=1.0");
    let refract = decode_png(
        &render_camera_png_bytes_with_quality(&build_scene(1.8), &cam, RenderQuality::Studio)
            .expect("render ior=1.8"),
    )
    .expect("decode ior=1.8");

    // Near the red/blue seam (x ~ 120) inside the curved glass sphere, IOR=1.8 must bend pixels
    // differently from IOR=1.0 (pulling red/blue across the vertical seam).
    let mut shifted_pixels = 0usize;
    for y in 85..155 {
        for x in 105..135 {
            let i = (y * refract.width + x) * 4;
            let dr = (i32::from(refract.rgba[i]) - i32::from(no_refract.rgba[i])).abs();
            let db = (i32::from(refract.rgba[i + 2]) - i32::from(no_refract.rgba[i + 2])).abs();
            if dr + db > 60 {
                shifted_pixels += 1;
            }
        }
    }
    assert!(
        shifted_pixels > 120,
        "expected strong screen-space refraction shift between IOR=1.0 and IOR=1.8, got only {shifted_pixels} shifted pixels"
    );

    // Fresnel rim check: glass sphere over a dark wall must be brighter near grazing rim than center.
    let mut dark_scene = make_box(5.0, 0.2, 5.0, 0);
    dark_scene.translate(Vec3::new(0.0, 1.6, 0.0));
    let dmat = dark_scene.add_material(Material {
        color: [0.02, 0.02, 0.03, 1.0],
        roughness: 0.95,
        ..Default::default()
    });
    for f in &mut dark_scene.faces {
        f.mat_id = dmat;
    }
    let mut glass = make_sphere(0.95, 32, 20, 1);
    glass.smooth_angle_deg = Some(60.0);
    let gmat = glass.add_material(Material {
        color: [0.95, 0.97, 1.0, 1.0],
        roughness: 0.06,
        transmission: 0.95,
        ior: 1.5,
        ..Default::default()
    });
    for f in &mut glass.faces {
        f.mat_id = gmat;
    }
    dark_scene.append_mesh(&glass);

    let rim_img = decode_png(
        &render_camera_png_bytes_with_quality(&dark_scene, &cam, RenderQuality::Studio)
            .expect("render glass over dark wall"),
    )
    .expect("decode dark glass");
    // Center of sphere (x=120, y=120) has ndotv~1 (low Fresnel); grazing rim at x=188..191
    // (radius=0.95 -> ~71.2px from center) has high Fresnel reflectivity.
    let center_luma = avg_luma(&rim_img.rgba, rim_img.width, 114, 126, 114, 126);
    let rim_luma = avg_luma(&rim_img.rgba, rim_img.width, 188, 191, 115, 125);
    assert!(
        rim_luma > center_luma + 45.0,
        "expected bright Fresnel reflection rim on glass sphere: center={center_luma:.1}, rim={rim_luma:.1}"
    );
}

#[test]
fn dynamic_huffman_png_and_sampler_wrap_and_near_plane_uv_clipping() {
    // 1. Decode a genuine Dynamic-Huffman (BTYPE=10) zlib stream inside a 2x1 RGBA PNG.
    //    Payload: 9 bytes = [filter=0, 255, 0, 128, 255, 16, 200, 64, 255]
    //    Construct minimal dynamic Huffman block with HLIT=257 (codes 0..=256), HDIST=1, HCLEN=15:
    //    Use code length 8 for all 0..=256? Even simpler: assign 4-bit codes to only the 8 unique symbols
    //    {0, 16, 64, 128, 200, 255, 256} (7 symbols -> 3-bit codes for 6 symbols, 2-bit for 1 symbol:
    //    sum 2^-l = 1*1/4 + 6*1/8 = 1.0 exact!).
    let raw_scan = [0u8, 255, 0, 128, 255, 16, 200, 64, 255];
    let mut bits: u64 = 0;
    let mut nbits: u32 = 0;
    let mut zbytes = vec![0x78u8, 0x9C];
    let mut push_bits = |val: u32, cnt: u32| {
        bits |= u64::from(val) << nbits;
        nbits += cnt;
        while nbits >= 8 {
            zbytes.push((bits & 0xFF) as u8);
            bits >>= 8;
            nbits -= 8;
        }
    };
    let rev = |v: u32, n: u32| v.reverse_bits() >> (32 - n);

    // BFINAL=1, BTYPE=10 (dynamic)
    push_bits(1, 1);
    push_bits(2, 2);
    // HLIT = 257 - 257 = 0, HDIST = 1 - 1 = 0, HCLEN = 19 - 4 = 15
    push_bits(0, 5);
    push_bits(0, 5);
    push_bits(15, 4);
    // Code-length alphabet (CL_ORDER = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15]):
    // We use symbols {0, 2, 3, 18}: 4 symbols -> each length 2!
    // Canonical codes for {0, 2, 3, 18} all length 2:
    //   0  -> 00 (rev 00)
    //   2  -> 01 (rev 10)
    //   3  -> 10 (rev 01)
    //   18 -> 11 (rev 11)
    let cl_order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    for &sym in &cl_order {
        let len = if matches!(sym, 0 | 2 | 3 | 18) { 2 } else { 0 };
        push_bits(len, 3);
    }
    // Emit 257 literal lengths + 1 dist length = 258 lengths:
    //   sym 0   -> len 2
    //   sym 1..=15 (15 zeros) -> 18 + (15-11)=4 (7 bits)
    //   sym 16  -> len 3
    //   sym 17..=63 (47 zeros) -> 18 + (47-11)=36
    //   sym 64  -> len 3
    //   sym 65..=127 (63 zeros) -> 18 + (63-11)=52
    //   sym 128 -> len 3
    //   sym 129..=199 (71 zeros) -> 18 + (71-11)=60
    //   sym 200 -> len 3
    //   sym 201..=254 (54 zeros) -> 18 + (54-11)=43
    //   sym 255 -> len 3
    //   sym 256 -> len 3
    //   dist 0  -> len 0
    let emit_cl = |push: &mut dyn FnMut(u32, u32), sym: u32| {
        let code = match sym {
            0 => 0b00,
            2 => 0b01,
            3 => 0b10,
            18 => 0b11,
            _ => 0,
        };
        push(rev(code, 2), 2);
    };
    emit_cl(&mut push_bits, 2); // sym 0: len 2
    emit_cl(&mut push_bits, 18);
    push_bits(15 - 11, 7);
    emit_cl(&mut push_bits, 3); // sym 16: len 3
    emit_cl(&mut push_bits, 18);
    push_bits(47 - 11, 7);
    emit_cl(&mut push_bits, 3); // sym 64: len 3
    emit_cl(&mut push_bits, 18);
    push_bits(63 - 11, 7);
    emit_cl(&mut push_bits, 3); // sym 128: len 3
    emit_cl(&mut push_bits, 18);
    push_bits(71 - 11, 7);
    emit_cl(&mut push_bits, 3); // sym 200: len 3
    emit_cl(&mut push_bits, 18);
    push_bits(54 - 11, 7);
    emit_cl(&mut push_bits, 3); // sym 255: len 3
    emit_cl(&mut push_bits, 3); // sym 256: len 3
    emit_cl(&mut push_bits, 0); // dist 0: len 0

    // Canonical literal codes:
    //   len 2: sym 0   -> 00
    //   len 3: sym 16  -> 010 (2)
    //          sym 64  -> 011 (3)
    //          sym 128 -> 100 (4)
    //          sym 200 -> 101 (5)
    //          sym 255 -> 110 (6)
    //          sym 256 -> 111 (7)
    for &b in &raw_scan {
        let (code, len) = match b {
            0 => (0b00, 2),
            16 => (0b010, 3),
            64 => (0b011, 3),
            128 => (0b100, 3),
            200 => (0b101, 3),
            255 => (0b110, 3),
            _ => (0, 2),
        };
        push_bits(rev(code, len), len);
    }
    push_bits(rev(0b111, 3), 3); // EOB 256
    if nbits > 0 {
        zbytes.push((bits & 0xFF) as u8);
    }
    zbytes.extend_from_slice(&adler32(&raw_scan).to_be_bytes());

    let mut dyn_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&2u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    push_chunk(&mut dyn_png, b"IHDR", &ihdr);
    push_chunk(&mut dyn_png, b"IDAT", &zbytes);
    push_chunk(&mut dyn_png, b"IEND", &[]);

    let decoded = decode_png(&dyn_png).expect("decode dynamic Huffman PNG");
    assert_eq!((decoded.width, decoded.height), (2, 1));
    assert_eq!(decoded.rgba, [255, 0, 128, 255, 16, 200, 64, 255]);

    // 2. Sampler wrapS: REPEAT vs CLAMP_TO_EDGE on UVs spanning [0.0, 2.0].
    let split_png = make_test_png(
        2,
        1,
        6,
        0,
        &[240, 20, 20, 255, 20, 20, 240, 255],
        None,
        None,
    );
    let render_with_wrap = |wrap_s: u16| {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 1.0),
        ];
        let fi = mesh.add_face(vec![0, 1, 2, 3], 0, None);
        mesh.faces[fi].uvs = vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
        let mid = mesh.add_material(Material {
            color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.9,
            double_sided: true,
            base_color_tex: Some(Texture {
                name: "wrap".into(),
                mime: "image/png",
                data: Arc::from(split_png.clone()),
                sampler: [9728, 9728, wrap_s, 33071],
            }),
            ..Default::default()
        });
        mesh.faces[fi].mat_id = mid;
        let cam = Camera {
            eye: [0.0, -3.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 160,
            height: 160,
            ortho_height: Some(2.4),
            fov_y_degrees: None,
        };
        decode_png(
            &render_camera_png_bytes_with_quality(&mesh, &cam, RenderQuality::Studio)
                .expect("render wrap"),
        )
        .expect("decode wrap")
    };
    let rep = render_with_wrap(10497); // REPEAT
    let clamp = render_with_wrap(33071); // CLAMP_TO_EDGE
    // At x = 95 (just right of center, u ~ 1.2): REPEAT wraps to u=0.2 (red), CLAMP stays at u=1.0 (blue).
    let idx = (80 * rep.width + 95) * 4;
    assert!(
        i32::from(rep.rgba[idx]) > i32::from(rep.rgba[idx + 2]) + 60,
        "REPEAT at u~1.2 should wrap back to red, got {:?}",
        &rep.rgba[idx..idx + 4]
    );
    assert!(
        i32::from(clamp.rgba[idx + 2]) > i32::from(clamp.rgba[idx]) + 60,
        "CLAMP_TO_EDGE at u~1.2 should clamp to blue, got {:?}",
        &clamp.rgba[idx..idx + 4]
    );

    // 3. Perspective near-plane clipping preserves face UVs during Studio rendering:
    //    Quad extends behind camera eye (y = -1..3), left half red (u < 0.5), right half blue (u > 0.5).
    let mut clipped_mesh = PolyMesh::new();
    clipped_mesh.verts = vec![
        Vec3::new(-2.0, -1.0, -1.0),
        Vec3::new(2.0, -1.0, -1.0),
        Vec3::new(2.0, 3.0, -1.0),
        Vec3::new(-2.0, 3.0, -1.0),
    ];
    let fi = clipped_mesh.add_face(vec![0, 1, 2, 3], 0, None);
    clipped_mesh.faces[fi].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mid = clipped_mesh.add_material(Material {
        color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.9,
        double_sided: true,
        base_color_tex: Some(Texture {
            name: "clip_tex".into(),
            mime: "image/png",
            data: Arc::from(split_png),
            sampler: [9728, 9728, 33071, 33071],
        }),
        ..Default::default()
    });
    clipped_mesh.faces[fi].mat_id = mid;
    let clip_cam = Camera {
        eye: [0.0, 0.0, 0.0],
        target: [0.0, 2.0, -0.4],
        up: [0.0, 0.0, 1.0],
        width: 160,
        height: 160,
        ortho_height: None,
        fov_y_degrees: Some(75.0),
    };
    let clipped_img = decode_png(
        &render_camera_png_bytes_with_quality(&clipped_mesh, &clip_cam, RenderQuality::Studio)
            .expect("render near-plane clipped textured floor"),
    )
    .expect("decode clipped floor");
    let left_px = (120 * clipped_img.width + 45) * 4;
    let right_px = (120 * clipped_img.width + 115) * 4;
    assert!(
        i32::from(clipped_img.rgba[left_px]) > i32::from(clipped_img.rgba[left_px + 2]) + 60,
        "clipped quad left side should stay red, got {:?}",
        &clipped_img.rgba[left_px..left_px + 4]
    );
    assert!(
        i32::from(clipped_img.rgba[right_px + 2]) > i32::from(clipped_img.rgba[right_px]) + 60,
        "clipped quad right side should stay blue, got {:?}",
        &clipped_img.rgba[right_px..right_px + 4]
    );
}

#[test]
fn studio_512px_renders_cleanly_and_reports_timing() {
    let base = make_box(2.4, 1.6, 1.0, 1);
    let sub3 = sculta_core::ops::subsurf_catmull_clark(&base, 3, 2);
    let bench_med_ms = |view: &str, quality: RenderQuality| -> f64 {
        let _ = render_view_png_bytes_with_quality(&sub3, 512, view, PreviewOptions::default(), quality)
            .expect("warmup");
        let mut times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            let png = render_view_png_bytes_with_quality(
                &sub3,
                512,
                view,
                PreviewOptions::default(),
                quality,
            )
            .expect("render");
            assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };

    let fast_iso = bench_med_ms("iso", RenderQuality::Fast);
    let studio_iso = bench_med_ms("iso", RenderQuality::Studio);
    let fast_quad = bench_med_ms("quad", RenderQuality::Fast);
    let studio_quad = bench_med_ms("quad", RenderQuality::Studio);
    println!(
        "512x512 sub3 median: Fast iso={fast_iso:.2}ms quad={fast_quad:.2}ms | Studio iso={studio_iso:.2}ms quad={studio_quad:.2}ms"
    );
}

#[test]
fn invalid_and_oversized_pngs_are_safely_rejected() {
    // 1. Bad signature & truncated data
    assert!(decode_png(b"").is_err());
    assert!(decode_png(b"not a png file at all").is_err());
    assert!(decode_png(&[137, 80, 78, 71, 13, 10, 26, 10, 0, 0]).is_err());

    // 2. Oversized dimensions (> 4096) rejected before allocating
    let mut wide_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&5000u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&64u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    push_chunk(&mut wide_png, b"IHDR", &ihdr);
    push_chunk(&mut wide_png, b"IDAT", &zlib_stored(&[0]));
    push_chunk(&mut wide_png, b"IEND", &[]);
    assert!(decode_png(&wide_png).is_err());

    // 3. Exceeding 32 MiB RGBA decoded budget (4096 x 2049 x 4 > 32 MiB) rejected immediately
    let mut huge_bytes_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    ihdr[0..4].copy_from_slice(&4096u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&2049u32.to_be_bytes());
    push_chunk(&mut huge_bytes_png, b"IHDR", &ihdr);
    push_chunk(&mut huge_bytes_png, b"IDAT", &zlib_stored(&[0]));
    push_chunk(&mut huge_bytes_png, b"IEND", &[]);
    assert!(decode_png(&huge_bytes_png).is_err());

    // 4. Decompression bomb: tiny IHDR (4x4 RGBA = 68 raw bytes) but IDAT inflates to >10,000 bytes
    let mut bomb_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    ihdr[0..4].copy_from_slice(&4u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&4u32.to_be_bytes());
    push_chunk(&mut bomb_png, b"IHDR", &ihdr);
    push_chunk(&mut bomb_png, b"IDAT", &zlib_stored(&vec![0u8; 10_000]));
    push_chunk(&mut bomb_png, b"IEND", &[]);
    assert!(decode_png(&bomb_png).is_err());

    // 5. Corrupted CRC & invalid filter byte & missing PLTE
    let mut good = make_test_png(2, 2, 6, 0, &[128; 16], None, None);
    let last = good.len() - 1;
    good[last] ^= 0xFF;
    assert!(decode_png(&good).is_err());

    let bad_filter = make_test_png(2, 2, 6, 9, &[0; 16], None, None);
    assert!(decode_png(&bad_filter).is_err());

    let missing_plte = make_test_png(2, 2, 3, 0, &[0, 0, 0, 0], None, None);
    assert!(decode_png(&missing_plte).is_err());

    // 6. Rendering a mesh with a corrupt/oversized PNG texture must safely fall back to mat.color
    let mut mesh = make_box(1.0, 1.0, 1.0, 0);
    for f in &mut mesh.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    let mat = mesh.add_material(Material {
        color: [0.8, 0.2, 0.2, 1.0],
        base_color_tex: Some(Texture {
            name: "corrupt".into(),
            mime: "image/png",
            data: Arc::from(bomb_png),
            sampler: [0; 4],
        }),
        ..Default::default()
    });
    for f in &mut mesh.faces {
        f.mat_id = mat;
    }
    let fallback_png = render_view_png_bytes_with_quality(
        &mesh,
        128,
        "front",
        PreviewOptions::default(),
        RenderQuality::Studio,
    )
    .expect("studio render should gracefully fall back on corrupt texture");
    let decoded = decode_png(&fallback_png).expect("rendered fallback PNG is valid");
    let center = (64 * decoded.width + 64) * 4;
    assert!(
        i32::from(decoded.rgba[center]) > i32::from(decoded.rgba[center + 2]) + 50,
        "fallback should retain red material color, got {:?}",
        &decoded.rgba[center..center + 4]
    );
}

/// Build a tiny valid 8-bit Grayscale PNG of arbitrary size `w x h` filled with constant byte `val`
/// using Fixed-Huffman RLE matches (a 1024x1024 PNG compresses to ~2.5 KB).
fn make_solid_gray_png(w: u32, h: u32, val: u8) -> Vec<u8> {
    // Sub-filtered scanlines: first pixel = val, remaining w-1 pixels = 0 (runs of 0).
    let row_len = 1 + w as usize;
    let total_raw = row_len * h as usize;
    // Compute Adler-32 of raw stream analytically (filter byte = 1, first pixel = val, rest = 0).
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    let mut row = vec![0u8; row_len];
    row[0] = 1; // Sub filter
    row[1] = val;
    for _ in 0..h {
        for &b in &row {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    let adler = (s2 << 16) | s1;

    // Fixed-Huffman bit writer
    let mut out = vec![0x78u8, 0x01];
    let mut bitbuf = 0u64;
    let mut bitcnt = 0u32;
    let mut push = |v: u32, n: u32| {
        bitbuf |= u64::from(v) << bitcnt;
        bitcnt += n;
        while bitcnt >= 8 {
            out.push((bitbuf & 0xFF) as u8);
            bitbuf >>= 8;
            bitcnt -= 8;
        }
    };
    let rev = |v: u32, n: u32| v.reverse_bits() >> (32 - n);
    let write_lit = |push: &mut dyn FnMut(u32, u32), sym: u32| {
        let (code, bits) = if sym <= 143 {
            (0x30 + sym, 8)
        } else if sym <= 255 {
            (0x190 + (sym - 144), 9)
        } else if sym <= 279 {
            (sym - 256, 7)
        } else {
            (0xC0 + (sym - 280), 8)
        };
        push(rev(code, bits), bits);
    };
    let write_len_dist1 = |push: &mut dyn FnMut(u32, u32), len: usize| {
        // Only emit len == 258 (sym 285, 0 extra) or len in 3..=10 (sym 257..=264, 0 extra)
        if len == 258 {
            write_lit(push, 285);
        } else {
            write_lit(push, 257 + (len as u32 - 3));
        }
        // dist = 1 -> code 0 (5 bits)
        push(0, 5);
    };

    push(1, 1); // BFINAL = 1
    push(1, 2); // BTYPE = 01 (fixed)

    // Emit each row: [1, val, 0, 0, ... (w - 1 zeros)]
    for _ in 0..h {
        write_lit(&mut push, 1);
        write_lit(&mut push, u32::from(val));
        if w > 1 {
            write_lit(&mut push, 0);
            let mut rem = (w as usize) - 2;
            while rem >= 258 {
                write_len_dist1(&mut push, 258);
                rem -= 258;
            }
            while rem >= 10 {
                write_len_dist1(&mut push, 10);
                rem -= 10;
            }
            if rem >= 3 {
                write_len_dist1(&mut push, rem);
            } else {
                for _ in 0..rem {
                    write_lit(&mut push, 0);
                }
            }
        }
    }
    write_lit(&mut push, 256); // EOB
    if bitcnt > 0 {
        out.push((bitbuf & 0xFF) as u8);
    }
    out.extend_from_slice(&adler.to_be_bytes());
    let _ = total_raw;

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 0; // Grayscale
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &out);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

#[test]
fn shared_texture_dedup_on_demand_and_scene_budget_enforcement() {
    // 1. 8 materials sharing the same 1024x1024 PNG (4 MiB RGBA) with 8 different samplers
    //    must share one decoded buffer (4 MiB total), and an unreferenced 4096x2048 (32 MiB)
    //    material must NOT be decoded or consume scene budget.
    let shared_1k_png = make_solid_gray_png(1024, 1024, 240);
    let unused_huge_png = make_solid_gray_png(4096, 2048, 128);
    let blue_2x2 = make_test_png(2, 2, 6, 0, &[20, 20, 240, 255].repeat(4), None, None);

    let mut mesh = PolyMesh::new();
    // Unreferenced material #0 with a full 32 MiB image — must be skipped on-demand.
    let _unused = mesh.add_material(Material {
        color: [1.0, 1.0, 1.0, 1.0],
        base_color_tex: Some(Texture {
            name: "unused_32m".into(),
            mime: "image/png",
            data: Arc::from(unused_huge_png),
            sampler: [0; 4],
        }),
        ..Default::default()
    });
    // Materials #1..=#8 all reference identical 1024x1024 PNG bytes (with distinct Arcs and samplers).
    for s in 0..8u16 {
        let mid = mesh.add_material(Material {
            color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.9,
            double_sided: true,
            base_color_tex: Some(Texture {
                name: format!("shared_{s}"),
                mime: "image/png",
                data: Arc::from(shared_1k_png.clone()),
                sampler: [
                    if s % 2 == 0 { 9728 } else { 9729 },
                    9729,
                    match s % 3 {
                        0 => 10497,
                        1 => 33071,
                        _ => 33648,
                    },
                    10497,
                ],
            }),
            ..Default::default()
        });
        let x0 = -1.0 + f64::from(s) * 0.1;
        let base_v = mesh.verts.len();
        mesh.verts.extend_from_slice(&[
            Vec3::new(x0, 0.5, -0.5),
            Vec3::new(x0 + 0.08, 0.5, -0.5),
            Vec3::new(x0 + 0.08, 0.5, 0.5),
            Vec3::new(x0, 0.5, 0.5),
        ]);
        let fi = mesh.add_face(vec![base_v, base_v + 1, base_v + 2, base_v + 3], 0, None);
        mesh.faces[fi].mat_id = mid;
        mesh.faces[fi].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    // Material #9 (front quad covering center) uses a blue PNG on a white material;
    // because unused_32m was not decoded and shared_1k counted only once (4 MiB), #9 must decode!
    let front_mid = mesh.add_material(Material {
        color: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.9,
        double_sided: true,
        base_color_tex: Some(Texture {
            name: "blue_front".into(),
            mime: "image/png",
            data: Arc::from(blue_2x2.clone()),
            sampler: [9728, 9728, 33071, 33071],
        }),
        ..Default::default()
    });
    let bv = mesh.verts.len();
    mesh.verts.extend_from_slice(&[
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(-1.0, 0.0, 1.0),
    ]);
    let fi = mesh.add_face(vec![bv, bv + 1, bv + 2, bv + 3], 0, None);
    mesh.faces[fi].mat_id = front_mid;
    mesh.faces[fi].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    let cam = Camera {
        eye: [0.0, -3.0, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: 128,
        height: 128,
        ortho_height: Some(2.4),
        fov_y_degrees: None,
    };
    let img = decode_png(
        &render_camera_png_bytes_with_quality(&mesh, &cam, RenderQuality::Studio)
            .expect("render shared+unused textures"),
    )
    .expect("decode");
    let c = (64 * img.width + 64) * 4;
    assert!(
        i32::from(img.rgba[c + 2]) > i32::from(img.rgba[c]) + 80,
        "shared dedup + on-demand skip must leave budget for blue_front texture, got {:?}",
        &img.rgba[c..c + 4]
    );

    // 2. Scene total texture budget cap (32 MiB): 8 *distinct* 1024x1024 PNGs fill the 32 MiB cap,
    //    so a 9th distinct PNG on a red-material front quad must be safely skipped (retaining red).
    let mut over_budget = PolyMesh::new();
    for i in 0..8u8 {
        let unique_png = make_solid_gray_png(1024, 1024, 100 + i);
        let mid = over_budget.add_material(Material {
            color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.9,
            double_sided: true,
            base_color_tex: Some(Texture {
                name: format!("u_{i}"),
                mime: "image/png",
                data: Arc::from(unique_png),
                sampler: [0; 4],
            }),
            ..Default::default()
        });
        let bv = over_budget.verts.len();
        over_budget.verts.extend_from_slice(&[
            Vec3::new(-0.5, 1.0, -0.5),
            Vec3::new(0.5, 1.0, -0.5),
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::new(-0.5, 1.0, 0.5),
        ]);
        let f = over_budget.add_face(vec![bv, bv + 1, bv + 2, bv + 3], 0, None);
        over_budget.faces[f].mat_id = mid;
        over_budget.faces[f].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    let ninth_mid = over_budget.add_material(Material {
        color: [0.95, 0.1, 0.1, 1.0],
        roughness: 0.9,
        double_sided: true,
        base_color_tex: Some(Texture {
            name: "over_budget_blue".into(),
            mime: "image/png",
            data: Arc::from(blue_2x2),
            sampler: [9728, 9728, 33071, 33071],
        }),
        ..Default::default()
    });
    let bv = over_budget.verts.len();
    over_budget.verts.extend_from_slice(&[
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(-1.0, 0.0, 1.0),
    ]);
    let f = over_budget.add_face(vec![bv, bv + 1, bv + 2, bv + 3], 0, None);
    over_budget.faces[f].mat_id = ninth_mid;
    over_budget.faces[f].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    let ob_img = decode_png(
        &render_camera_png_bytes_with_quality(&over_budget, &cam, RenderQuality::Studio)
            .expect("render over-budget scene"),
    )
    .expect("decode over-budget");
    let c = (64 * ob_img.width + 64) * 4;
    assert!(
        i32::from(ob_img.rgba[c]) > i32::from(ob_img.rgba[c + 2]) + 80,
        "9th unique texture beyond 32 MiB scene budget must be skipped (keeping red mat.color), got {:?}",
        &ob_img.rgba[c..c + 4]
    );
}

#[test]
fn png_security_hardening_idat_chunks_huffman_and_adler_boundary() {
    let raw_1x1 = [0u8, 12, 34, 56, 255];
    let valid_z = zlib_stored(&raw_1x1);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;

    // 1. Empty IDAT chunks interspersed with valid contiguous IDATs decode cleanly,
    //    while excessive chunk floods (> 65536 empty IDATs) are rejected.
    let mut with_empty = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut with_empty, b"IHDR", &ihdr);
    push_chunk(&mut with_empty, b"IDAT", &[]);
    push_chunk(&mut with_empty, b"IDAT", &valid_z[..4]);
    push_chunk(&mut with_empty, b"IDAT", &[]);
    push_chunk(&mut with_empty, b"IDAT", &valid_z[4..]);
    push_chunk(&mut with_empty, b"IEND", &[]);
    assert_eq!(decode_png(&with_empty).expect("valid split IDAT").rgba, [12, 34, 56, 255]);

    let mut flood = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut flood, b"IHDR", &ihdr);
    for _ in 0..66_000 {
        push_chunk(&mut flood, b"IDAT", &[]);
    }
    push_chunk(&mut flood, b"IDAT", &valid_z);
    push_chunk(&mut flood, b"IEND", &[]);
    assert!(decode_png(&flood).is_err(), "empty IDAT flood must be rejected");

    // 2. Adler-32 boundary: bytes inserted BEFORE Adler-32 must fail; trailing bytes AFTER must pass.
    let mut z_inserted = valid_z[..valid_z.len() - 4].to_vec();
    z_inserted.extend_from_slice(&[0, 0]);
    z_inserted.extend_from_slice(&valid_z[valid_z.len() - 4..]);
    let mut png_inserted = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut png_inserted, b"IHDR", &ihdr);
    push_chunk(&mut png_inserted, b"IDAT", &z_inserted);
    push_chunk(&mut png_inserted, b"IEND", &[]);
    assert!(
        decode_png(&png_inserted).is_err(),
        "zeros inserted before Adler-32 trailer must be rejected"
    );

    let mut z_trailing = valid_z.clone();
    z_trailing.extend_from_slice(&[0, 0, 0, 0]);
    let mut png_trailing = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut png_trailing, b"IHDR", &ihdr);
    push_chunk(&mut png_trailing, b"IDAT", &z_trailing);
    push_chunk(&mut png_trailing, b"IEND", &[]);
    assert_eq!(
        decode_png(&png_trailing)
            .expect("trailing padding after Adler-32 must be accepted")
            .rgba,
        [12, 34, 56, 255]
    );

    // 3. PNG chunk phase validation: duplicate PLTE, post-IDAT PLTE, non-contiguous IDAT, unknown critical chunk.
    let mut idx_ihdr = ihdr;
    idx_ihdr[9] = 3;
    let idx_z = zlib_stored(&[0u8, 0]);

    let mut dup_plte = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut dup_plte, b"IHDR", &idx_ihdr);
    push_chunk(&mut dup_plte, b"PLTE", &[255, 0, 0]);
    push_chunk(&mut dup_plte, b"PLTE", &[0, 255, 0]);
    push_chunk(&mut dup_plte, b"IDAT", &idx_z);
    push_chunk(&mut dup_plte, b"IEND", &[]);
    assert!(decode_png(&dup_plte).is_err(), "duplicate PLTE must fail");

    let mut post_plte = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut post_plte, b"IHDR", &ihdr);
    push_chunk(&mut post_plte, b"IDAT", &valid_z);
    push_chunk(&mut post_plte, b"PLTE", &[255, 0, 0]);
    push_chunk(&mut post_plte, b"IEND", &[]);
    assert!(decode_png(&post_plte).is_err(), "PLTE after IDAT must fail");

    let mut non_contig = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut non_contig, b"IHDR", &ihdr);
    push_chunk(&mut non_contig, b"IDAT", &valid_z[..4]);
    push_chunk(&mut non_contig, b"tEXt", b"k\0v");
    push_chunk(&mut non_contig, b"IDAT", &valid_z[4..]);
    push_chunk(&mut non_contig, b"IEND", &[]);
    assert!(decode_png(&non_contig).is_err(), "non-contiguous IDAT must fail");

    let mut unknown_crit = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut unknown_crit, b"IHDR", &ihdr);
    push_chunk(&mut unknown_crit, b"XBAD", &[1, 2, 3]);
    push_chunk(&mut unknown_crit, b"IDAT", &valid_z);
    push_chunk(&mut unknown_crit, b"IEND", &[]);
    assert!(decode_png(&unknown_crit).is_err(), "unknown critical chunk must fail");

    let mut benign_anc = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut benign_anc, b"IHDR", &ihdr);
    push_chunk(&mut benign_anc, b"tEXt", b"k\0v");
    push_chunk(&mut benign_anc, b"IDAT", &valid_z);
    push_chunk(&mut benign_anc, b"IEND", &[]);
    assert_eq!(decode_png(&benign_anc).expect("ancillary chunk ok").rgba, [12, 34, 56, 255]);

    // 4. Undersubscribed dynamic Huffman code-length & literal/length tables must be rejected.
    //    Case A: undersubscribed code-length tree (only 1 code-length symbol '0' with length 1 -> left=1).
    let mut z_under_cl = vec![0x78u8, 0x9C];
    let mut bb = 0u64;
    let mut bc = 0u32;
    let mut pb = |v: u32, n: u32| {
        bb |= u64::from(v) << bc;
        bc += n;
        while bc >= 8 {
            z_under_cl.push((bb & 0xFF) as u8);
            bb >>= 8;
            bc -= 8;
        }
    };
    pb(1, 1); // BFINAL
    pb(2, 2); // BTYPE = dynamic
    pb(0, 5); // HLIT = 257
    pb(0, 5); // HDIST = 1
    pb(0, 4); // HCLEN = 4 -> CL_ORDER[0..4] = [16, 17, 18, 0]
    pb(0, 3); // len(16)=0
    pb(0, 3); // len(17)=0
    pb(0, 3); // len(18)=0
    pb(1, 3); // len(0)=1 -> undersubscribed code-length tree!
    pb(0, 8);
    if bc > 0 {
        z_under_cl.push((bb & 0xFF) as u8);
    }
    z_under_cl.extend_from_slice(&adler32(&raw_1x1).to_be_bytes());
    let mut png_under_cl = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut png_under_cl, b"IHDR", &ihdr);
    push_chunk(&mut png_under_cl, b"IDAT", &z_under_cl);
    push_chunk(&mut png_under_cl, b"IEND", &[]);
    assert!(
        decode_png(&png_under_cl).is_err(),
        "undersubscribed code-length Huffman tree must be rejected"
    );

    //    Case B: complete code-length tree {0, 2, 18} -> {len 1, len 2, len 2},
    //    emitting undersubscribed literal tree with only 2 symbols (0 and 256) of length 2 (sum = 0.5 < 1).
    let mut z_under_lit = vec![0x78u8, 0x9C];
    let mut bb2 = 0u64;
    let mut bc2 = 0u32;
    let mut pb2 = |v: u32, n: u32| {
        bb2 |= u64::from(v) << bc2;
        bc2 += n;
        while bc2 >= 8 {
            z_under_lit.push((bb2 & 0xFF) as u8);
            bb2 >>= 8;
            bc2 -= 8;
        }
    };
    let rev = |v: u32, n: u32| v.reverse_bits() >> (32 - n);
    pb2(1, 1); // BFINAL
    pb2(2, 2); // BTYPE = dynamic
    pb2(0, 5); // HLIT = 257
    pb2(0, 5); // HDIST = 1
    pb2(13, 4); // HCLEN = 17 (covers sym 2 at index 16)
    let cl_order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14];
    for &s in &cl_order {
        let l = match s {
            0 => 1,
            2 | 18 => 2,
            _ => 0,
        };
        pb2(l, 3);
    }
    // Canonical CL codes: 0 -> '0' (1b), 2 -> '10' (2b), 18 -> '11' (2b)
    pb2(rev(0b10, 2), 2); // lit 0 -> len 2
    pb2(rev(0b11, 2), 2);
    pb2(138 - 11, 7); // lit 1..=138 -> 0 (138 zeros)
    pb2(rev(0b11, 2), 2);
    pb2(117 - 11, 7); // lit 139..=255 -> 0 (117 zeros)
    pb2(rev(0b10, 2), 2); // lit 256 -> len 2
    pb2(0, 1); // dist 0 -> len 0
    pb2(rev(0b01, 2), 2); // EOB 256
    if bc2 > 0 {
        z_under_lit.push((bb2 & 0xFF) as u8);
    }
    z_under_lit.extend_from_slice(&adler32(&[]).to_be_bytes());
    let mut png_under_lit = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut png_under_lit, b"IHDR", &ihdr);
    push_chunk(&mut png_under_lit, b"IDAT", &z_under_lit);
    push_chunk(&mut png_under_lit, b"IEND", &[]);
    assert!(
        decode_png(&png_under_lit).is_err(),
        "undersubscribed literal/length Huffman tree must be rejected"
    );

    //    Case C: complete CL & complete LitLen, but undersubscribed Dist (2 dist symbols of length 2 -> left=2) -> Err.
    //    Case D: complete CL & complete LitLen, legal single-symbol Dist (1 dist symbol of length 1 -> left=1) -> Ok.
    let build_dist_case = |dist_lens: &[u32]| -> Vec<u8> {
        let mut z = vec![0x78u8, 0x9C];
        let mut b = 0u64;
        let mut n = 0u32;
        let mut put = |v: u32, c: u32| {
            b |= u64::from(v) << n;
            n += c;
            while n >= 8 {
                z.push((b & 0xFF) as u8);
                b >>= 8;
                n -= 8;
            }
        };
        // Payload: 5 bytes [0, 12, 34, 56, 255] -> 6 lit symbols {0, 12, 34, 56, 255, 256}:
        // lengths: sym 0=2, sym 12=2, sym 34=3, sym 56=3, sym 255=3, sym 256=3 (2/4 + 4/8 = 1.0 exact!).
        // CL alphabet used: {0, 1, 2, 3, 18} -> lengths: 0=2, 1=3, 2=3, 3=2, 18=2 (3/4 + 2/8 = 1.0 exact!).
        // Canonical CL codes:
        //   len 2: 0 -> 00, 3 -> 01, 18 -> 10
        //   len 3: 1 -> 110, 2 -> 111
        put(1, 1); // BFINAL
        put(2, 2); // BTYPE = dynamic
        put(0, 5); // HLIT = 257
        put((dist_lens.len() - 1) as u32, 5); // HDIST
        put(15, 4); // HCLEN = 19
        let cl_ord = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        for &s in &cl_ord {
            let l = match s {
                0 | 3 | 18 => 2,
                1 | 2 => 3,
                _ => 0,
            };
            put(l, 3);
        }
        let cl = |put: &mut dyn FnMut(u32, u32), sym: u32| match sym {
            0 => put(rev(0b00, 2), 2),
            3 => put(rev(0b01, 2), 2),
            18 => put(rev(0b10, 2), 2),
            1 => put(rev(0b110, 3), 3),
            2 => put(rev(0b111, 3), 3),
            _ => {}
        };
        cl(&mut put, 2); // 0 -> len 2
        cl(&mut put, 18);
        put(11 - 11, 7); // 1..=11 -> 0 (11)
        cl(&mut put, 2); // 12 -> len 2
        cl(&mut put, 18);
        put(21 - 11, 7); // 13..=33 -> 0 (21)
        cl(&mut put, 3); // 34 -> len 3
        cl(&mut put, 18);
        put(21 - 11, 7); // 35..=55 -> 0 (21)
        cl(&mut put, 3); // 56 -> len 3
        cl(&mut put, 18);
        put(138 - 11, 7); // 57..=194 -> 0 (138)
        cl(&mut put, 18);
        put(60 - 11, 7); // 195..=254 -> 0 (60)
        cl(&mut put, 3); // 255 -> len 3
        cl(&mut put, 3); // 256 -> len 3
        for &dl in dist_lens {
            cl(&mut put, dl);
        }
        // Canonical Lit codes: 0->00, 12->01, 34->100, 56->101, 255->110, 256->111
        for &byte in &raw_1x1 {
            match byte {
                0 => put(rev(0b00, 2), 2),
                12 => put(rev(0b01, 2), 2),
                34 => put(rev(0b100, 3), 3),
                56 => put(rev(0b101, 3), 3),
                255 => put(rev(0b110, 3), 3),
                _ => {}
            }
        }
        put(rev(0b111, 3), 3); // EOB 256
        if n > 0 {
            z.push((b & 0xFF) as u8);
        }
        z.extend_from_slice(&adler32(&raw_1x1).to_be_bytes());
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &z);
        push_chunk(&mut png, b"IEND", &[]);
        png
    };
    assert!(
        decode_png(&build_dist_case(&[2, 2])).is_err(),
        "undersubscribed distance Huffman tree must be rejected"
    );
    assert_eq!(
        decode_png(&build_dist_case(&[1]))
            .expect("RFC 1951 single-symbol 1-bit distance tree must be accepted")
            .rgba,
        [12, 34, 56, 255]
    );
}

#[test]
fn non_finite_vertices_and_nan_materials_and_huge_emissive_are_handled_safely() {
    // 1. Non-finite vertex coordinates must return Err cleanly (never panic in SSAO or projection).
    let mut nan_box = make_box(1.0, 1.0, 1.0, 0);
    nan_box.verts[0].x = f64::NAN;
    assert!(render_view_png_bytes(&nan_box, 128, "front").is_err());
    assert!(render_view_png_bytes_with_quality(
        &nan_box,
        128,
        "front",
        PreviewOptions::default(),
        RenderQuality::Studio,
    )
    .is_err());
    let cam = Camera {
        eye: [0.0, -3.0, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: 128,
        height: 128,
        ortho_height: Some(2.4),
        fov_y_degrees: None,
    };
    assert!(render_camera_png_bytes_with_quality(&nan_box, &cam, RenderQuality::Studio).is_err());

    let mut inf_box = make_box(1.0, 1.0, 1.0, 0);
    inf_box.verts[0].z = f64::INFINITY;
    assert!(render_view_png_bytes_with_quality(
        &inf_box,
        128,
        "iso",
        PreviewOptions::default(),
        RenderQuality::Studio,
    )
    .is_err());

    // 1b. Extreme camera ortho_height / fov_y_degrees (both 1e-40 and 1e-13) and huge meshes
    //     whose projected vertices exceed TriCoverage's snap limit must return Err in both Fast
    //     and Studio modes instead of silently producing a blank background PNG.
    let unit_box = make_box(1.0, 1.0, 1.0, 0);
    for bad_cam in [
        Camera {
            eye: [0.0, -3.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 128,
            height: 128,
            ortho_height: Some(1e-40),
            fov_y_degrees: None,
        },
        Camera {
            eye: [0.0, -3.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 64,
            height: 64,
            ortho_height: Some(1e-13),
            fov_y_degrees: None,
        },
        Camera {
            eye: [0.0, -3.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 64,
            height: 64,
            ortho_height: None,
            fov_y_degrees: Some(1e-13),
        },
    ] {
        assert!(
            render_camera_png_bytes_with_quality(&unit_box, &bad_cam, RenderQuality::Fast)
                .is_err(),
            "Fast mode must reject extreme camera {bad_cam:?}"
        );
        assert!(
            render_camera_png_bytes_with_quality(&unit_box, &bad_cam, RenderQuality::Studio)
                .is_err(),
            "Studio mode must reject extreme camera {bad_cam:?}"
        );
    }

    let huge_box = make_box(1e15, 1e15, 1e15, 0);
    for normal_cam in [
        Camera {
            eye: [0.0, -3.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 64,
            height: 64,
            ortho_height: Some(2.0),
            fov_y_degrees: None,
        },
        Camera {
            eye: [0.0, -3.0, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 64,
            height: 64,
            ortho_height: None,
            fov_y_degrees: Some(45.0),
        },
    ] {
        assert!(
            render_camera_png_bytes_with_quality(&huge_box, &normal_cam, RenderQuality::Fast)
                .is_err(),
            "Fast mode must reject projected vertices beyond rasterizer snap limit"
        );
        assert!(
            render_camera_png_bytes_with_quality(&huge_box, &normal_cam, RenderQuality::Studio)
                .is_err(),
            "Studio mode must reject projected vertices beyond rasterizer snap limit"
        );
    }

    // 2. NaN metallic/roughness/ior must fall back to finite defaults and render visibly (not black NaN).
    let mut nan_mat_box = make_box(1.2, 1.2, 1.2, 0);
    let mid = nan_mat_box.add_material(Material {
        color: [0.85, 0.2, 0.2, 1.0],
        metallic: f32::NAN,
        roughness: f32::NAN,
        ior: f32::NAN,
        ..Default::default()
    });
    for f in &mut nan_mat_box.faces {
        f.mat_id = mid;
    }
    let nan_mat_img = decode_png(
        &render_view_png_bytes_with_quality(
            &nan_mat_box,
            128,
            "front",
            PreviewOptions::default(),
            RenderQuality::Studio,
        )
        .expect("render NaN material"),
    )
    .expect("decode NaN material");
    let c = (64 * nan_mat_img.width + 64) * 4;
    assert!(
        i32::from(nan_mat_img.rgba[c]) > i32::from(nan_mat_img.rgba[c + 2]) + 60,
        "NaN metallic/roughness must fall back cleanly and preserve red shading, got {:?}",
        &nan_mat_img.rgba[c..c + 4]
    );

    // 3. Extreme emissive strength (1e20) must saturate red to 255 instead of overflowing ACES to 0.
    let mut hot_box = make_box(1.2, 1.2, 1.2, 0);
    let hmid = hot_box.add_material(Material {
        color: [0.05, 0.05, 0.05, 1.0],
        emissive: [1.0, 0.0, 0.0],
        emissive_strength: 1e20,
        ..Default::default()
    });
    for f in &mut hot_box.faces {
        f.mat_id = hmid;
    }
    let hot_img = decode_png(
        &render_view_png_bytes_with_quality(
            &hot_box,
            128,
            "front",
            PreviewOptions::default(),
            RenderQuality::Studio,
        )
        .expect("render huge emissive"),
    )
    .expect("decode huge emissive");
    let c = (64 * hot_img.width + 64) * 4;
    assert!(
        hot_img.rgba[c] >= 250 && hot_img.rgba[c + 2] < 80,
        "1e20 red emissive must saturate to bright red (not NaN/0), got {:?}",
        &hot_img.rgba[c..c + 4]
    );
}

#[test]
fn studio_texture_v_axis_is_not_flipped_top_red_bottom_blue() {
    // Top-down 4x4 PNG: top half (y = 0..2) is red, bottom half (y = 2..4) is blue.
    let mut stripe_px = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4 {
        let px = if y < 2 {
            [245, 20, 20, 255]
        } else {
            [20, 20, 245, 255]
        };
        for _x in 0..4 {
            stripe_px.extend_from_slice(&px);
        }
    }
    let stripe_png = make_test_png(4, 4, 6, 0, &stripe_px, None, None);

    let cam = Camera {
        eye: [0.0, -3.0, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: 160,
        height: 160,
        ortho_height: Some(2.4),
        fov_y_degrees: None,
    };

    let build_quad = |v_max: f32, sampler: [u16; 4]| {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 1.0),
        ];
        let fi = mesh.add_face(vec![0, 1, 2, 3], 0, None);
        // Sculta V-up UVs: bottom edge (z = -1) has v = 0, top edge (z = +1) has v = v_max.
        mesh.faces[fi].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, v_max], [0.0, v_max]];
        let mid = mesh.add_material(Material {
            color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.9,
            double_sided: true,
            base_color_tex: Some(Texture {
                name: "v_stripe".into(),
                mime: "image/png",
                data: Arc::from(stripe_png.clone()),
                sampler,
            }),
            ..Default::default()
        });
        mesh.faces[fi].mat_id = mid;
        mesh
    };

    let assert_top_red_bottom_blue = |mesh: &PolyMesh, label: &str| {
        let img = decode_png(
            &render_camera_png_bytes_with_quality(mesh, &cam, RenderQuality::Studio)
                .expect("render vertical stripe quad"),
        )
        .expect("decode vertical stripe quad");
        // In the rendered image (y = 0 at top), the quad spans roughly y = 13..147.
        // Top half (y = 48, z > 0, v > 0.5) must be red; bottom half (y = 112, z < 0, v < 0.5) blue.
        let top_i = (48 * img.width + 80) * 4;
        let bot_i = (112 * img.width + 80) * 4;
        assert!(
            i32::from(img.rgba[top_i]) > i32::from(img.rgba[top_i + 2]) + 80,
            "{label}: expected top half red (V-up top -> PNG top), got {:?}",
            &img.rgba[top_i..top_i + 4]
        );
        assert!(
            i32::from(img.rgba[bot_i + 2]) > i32::from(img.rgba[bot_i]) + 80,
            "{label}: expected bottom half blue (V-up bottom -> PNG bottom), got {:?}",
            &img.rgba[bot_i..bot_i + 4]
        );
    };

    // 1. Both NEAREST + CLAMP_TO_EDGE and LINEAR + REPEAT preserve top-red / bottom-blue.
    let nearest_quad = build_quad(1.0, [9728, 9728, 33071, 33071]);
    assert_top_red_bottom_blue(&nearest_quad, "nearest+clamp");

    let linear_quad = build_quad(1.0, [9729, 9729, 10497, 10497]);
    assert_top_red_bottom_blue(&linear_quad, "linear+repeat");

    // 2. GLB export -> GLB import round-trip stays consistent with Studio sampling.
    let glb = sculta_core::export::write_glb_bytes(&nearest_quad, true).expect("export glb");
    let imported = sculta_core::import::read_glb_bytes(&glb).expect("import glb");
    assert_top_red_bottom_blue(&imported, "glb-roundtrip");

    // 3. Vertical REPEAT wrap over v in [0, 2] yields 4 alternating bands top->bottom: red, blue, red, blue.
    let repeat_quad = build_quad(2.0, [9728, 9728, 10497, 10497]);
    let rep_img = decode_png(
        &render_camera_png_bytes_with_quality(&repeat_quad, &cam, RenderQuality::Studio)
            .expect("render vertical repeat"),
    )
    .expect("decode vertical repeat");
    // Quad spans ~133px vertically (y = 14..146); 4 bands of ~33px centered at y = 30, 63, 97, 130.
    for (y, expect_red, band) in [
        (30usize, true, "top red band (v~1.75)"),
        (63usize, false, "upper-mid blue band (v~1.25)"),
        (97usize, true, "lower-mid red band (v~0.75)"),
        (130usize, false, "bottom blue band (v~0.25)"),
    ] {
        let idx = (y * rep_img.width + 80) * 4;
        let r = i32::from(rep_img.rgba[idx]);
        let b = i32::from(rep_img.rgba[idx + 2]);
        if expect_red {
            assert!(
                r > b + 60,
                "{band}: expected red at y={y}, got {:?}",
                &rep_img.rgba[idx..idx + 4]
            );
        } else {
            assert!(
                b > r + 60,
                "{band}: expected blue at y={y}, got {:?}",
                &rep_img.rgba[idx..idx + 4]
            );
        }
    }

    // 4. Non-finite UVs (NaN / +Inf / -Inf) must stay safely clamped without panicking.
    let mut non_finite_quad = build_quad(1.0, [9729, 9729, 33071, 33071]);
    non_finite_quad.faces[0].uvs = vec![
        [f32::NAN, f32::NAN],
        [f32::INFINITY, f32::NEG_INFINITY],
        [f32::NEG_INFINITY, f32::INFINITY],
        [0.5, f32::NAN],
    ];
    let nf_png = render_camera_png_bytes_with_quality(&non_finite_quad, &cam, RenderQuality::Studio)
        .expect("render non-finite UVs");
    let nf_img = decode_png(&nf_png).expect("decode non-finite UV render");
    assert_eq!((nf_img.width, nf_img.height), (160, 160));
}
