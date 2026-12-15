use sculta_core::curves::make_extrude_2d_with_holes;
use sculta_core::spatial::section_z;
use sculta_core::svg_import::{
    export_section_svg, import_svg_bytes, import_svg_bytes_with_options, parse_path,
};
use sculta_core::vector2d::{extrude_contours, CurveOptions, FillRule};
use sculta_core::{MeshInvariants, PolyMesh, Scene};

fn solid(m: &PolyMesh) -> MeshInvariants {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let inv = scene.set_part("solid", m.clone()).expect("strict solid");
    assert!(
        inv.watertight && inv.consistent_winding && inv.signed_volume > 0.,
        "{inv:?}"
    );
    assert_eq!(
        (
            inv.non_manifold_edges,
            inv.non_manifold_verts,
            inv.boundary_edges,
            inv.degenerate_faces
        ),
        (0, 0, 0, 0)
    );
    inv
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} vs {b}");
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> Vec<(f64, f64)> {
    vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
}

#[test]
fn winding_transitions_and_intersections() {
    let outer = rect(0., 0., 10., 10.);
    let mut inner = rect(2., 2., 6., 6.);
    let mut hole = rect(3., 3., 4., 4.);
    let rings = vec![inner.clone(), outer.clone(), rect(1., 1., 8., 8.)];
    let full =
        extrude_contours(rings.clone(), FillRule::NonZero, 0., 1., 1).expect("extrude contours");
    close(solid(&full).volume, 100.);
    let layered = extrude_contours(rings, FillRule::EvenOdd, 0., 1., 1).expect("extrude contours");
    close(solid(&layered).volume, 72.);
    inner.reverse();
    hole.reverse();
    // +1, +2, +1, 0, +1. Only the 4x4 hole and its central island change fill.
    let rings = vec![
        hole,
        rect(1., 1., 8., 8.),
        inner,
        outer,
        rect(4., 4., 2., 2.),
    ];
    let m = extrude_contours(rings, FillRule::NonZero, 0., 1., 1).expect("extrude contours");
    close(solid(&m).volume, 88.);
    let err = import_svg_bytes(br#"<svg><path d="M0 0L10 10H0L10 0Z"/></svg>"#, 1., 1)
        .expect_err("bow tie");
    assert!(
        err.contains("self-intersection") && err.contains("edge"),
        "{err}"
    );
}

#[test]
fn svg_nested_islands_section_roundtrip() {
    let bytes = br#"<?xml version="1.0"?>
    <svg viewBox='-10 -10 20 20' width='40' height='40'>
      <!-- ignored > -->
      <defs><path d="invalid"/></defs>
      <g style='fill-rule: evenodd'><g data-ignore='> test'>
        <path d="M-9-9h18v18h-18z M-7 -7H7V7H-7Z M-5 -5H5V5H-5Z M-3 -3H3V3H-3Z"/>
      </g></g>
    </svg>"#;
    let mesh = import_svg_bytes(bytes, 2., 9).expect("import svg bytes");
    let inv = solid(&mesh);
    assert_eq!(inv.components, 2);
    assert_eq!(inv.bbox_min, [2., 2., 0.]);
    close(inv.volume, 8. * (324. - 196. + 100. - 36.));
    let section = section_z(&mesh, 1.);
    assert_eq!(section.loops, 4);
    let svg = export_section_svg(&mesh, 1.).expect("export section svg");
    assert_eq!(svg.matches('Z').count(), 4);
    let back = import_svg_bytes(svg.as_bytes(), 1., 2).expect("import svg bytes");
    let inv2 = solid(&back);
    close(inv2.volume, section.area);
    assert_eq!(inv2.components, inv.components);
    assert!(export_section_svg(&mesh, 3.).is_err());
}

#[test]
fn svg_arcs_rotation_shapes_and_y_axis() {
    let svg = br#"<svg width='100' height='100'>
        <g transform="translate(20 10)"><g transform="rotate(90 5 5)">
        <path d="M0 5A5 2 0 0110 5a5 2 0 01-10 0z"/>
        </g></g></svg>"#;
    let mesh = import_svg_bytes_with_options(
        svg,
        1.,
        CurveOptions {
            chord_tolerance: Some(0.001),
            ..Default::default()
        },
        1,
    )
    .expect("import svg bytes");
    let inv = solid(&mesh);
    close(inv.bbox_min[0], 23.);
    close(inv.bbox_max[1], 90.);
    assert!((inv.volume - std::f64::consts::PI * 10.).abs() < 0.01);
    let primitives = br#"<svg viewBox="0 0 100 50">
    <rect width='10' height='8' rx='2'/>
    <g transform='matrix(1 0 0 1 20 0) scale(2)'><circle r='2' cy='4'/></g>
    <ellipse cx='40' cy='8' rx='5' ry='3'/>
    <polygon transform='skewX(5)' points='50,0 60,0 55,8'/>
    <polyline transform='skewY(5)' points='70,0 80,0 75,8'/>
    <rect width='80' height='50' fill='none'/>
    </svg>"#;
    let mesh = import_svg_bytes(primitives, 1., 1).expect("import svg bytes");
    let inv = solid(&mesh);
    assert_eq!(inv.components, 5);
    assert!((inv.volume - (144. + 35. * std::f64::consts::PI)).abs() < 0.5);
}

#[test]
fn path_repetition_reflection_and_errors() {
    let curves = CurveOptions::default();
    let a = parse_path(
        "M0 0 C0 2 1 3 2 3 S4 2 4 0 Q5 -2 6 0 T8 0 L8 -4 0 -4 Z",
        curves,
    )
    .expect("parse path");
    let b = parse_path(
        "m0 0 c0 2 1 3 2 3 s2 -1 2 -3 q1 -2 2 0 t2 0 l0 -4 -8 0 z",
        curves,
    )
    .expect("parse path");
    let c = parse_path(
        "M0 0 C0 2 1 3 2 3 3 3 4 2 4 0 Q5 -2 6 0 7 2 8 0 L8 -4 0 -4 Z",
        curves,
    )
    .expect("parse path");
    assert_eq!(a, b);
    assert_eq!(a, c);
    solid(&extrude_contours(a, FillRule::NonZero, 0., 1., 1).expect("extrude contours"));
    for bad in [
        "L0 0",
        "M0 0Z 2",
        "M1 1 A2 2 0 3 0 1 1",
        "M1 1q2",
        "M1e309 0",
        "M0 0R1",
    ] {
        assert!(parse_path(bad, curves).is_err(), "{bad}");
    }
    for bad in [
        "<svg><g></svg>",
        "<!DOCTYPE svg><svg/>",
        "<svg><path d='broken/>",
        "<svg><g transform='rotate(2 2)'/></svg>",
    ] {
        assert!(import_svg_bytes(bad.as_bytes(), 1., 1).is_err());
    }
}

#[test]
fn plate_hole_limit_and_budget() {
    let outer = rect(0., 0., 65., 33.);
    let mut holes: Vec<_> = (0..512)
        .map(|i| rect(1. + 2. * (i % 32) as f64, 1. + 2. * (i / 32) as f64, 1., 1.))
        .collect();
    let m =
        make_extrude_2d_with_holes(&outer, &holes, 0., 1., 1).expect("make extrude 2d with holes");
    let inv = solid(&m);
    assert_eq!(inv.genus, 512);
    close(inv.volume, 65. * 33. - 512.);
    holes.push(rect(0., 0., 1., 1.));
    assert!(make_extrude_2d_with_holes(&outer, &holes, 0., 1., 1).is_err());
    let points = vec![(0., 0.); 70_000];
    assert!(make_extrude_2d_with_holes(&points, &[], 0., 1., 1)
        .expect_err("oversize")
        .contains("budget"));
}

use sculta_core::font::{TextOptions, TextStyle, TrueTypeFont};
use sculta_core::primitives::{make_text_3d, make_text_3d_with_options};

#[test]
fn vector_ascii_all_printable_and_pixel_compatibility() {
    for ch in '!'..='~' {
        let m = make_text_3d_with_options(&ch.to_string(), 1., 0.2, TextOptions::default(), 1)
            .map_err(|e| format!("{ch}: {e}"))
            .expect("make text 3d");
        let inv = solid(&m);
        assert_eq!(inv.tags.get("text"), Some(&inv.faces), "{ch}");
        if let Some((_, holes)) = [('O', 1), ('B', 2), ('8', 2), ('g', 1)]
            .iter()
            .find(|&&(c, _)| c == ch)
        {
            assert_eq!(inv.genus, *holes, "wrong number of holes in {ch}");
            assert_eq!(inv.components, 1);
        }
    }
    let word = make_text_3d_with_options("O B8g", 1., 0.1, TextOptions::default(), 1)
        .expect("make text 3d");
    assert_eq!(solid(&word).components, 4);
    assert_eq!(section_z(&word, 0.05).loops, 10);
    let old = make_text_3d("Ab-12", 1., 0.2, 2).expect("make text 3d");
    let pixel = make_text_3d_with_options(
        "Ab-12",
        1.,
        0.2,
        TextOptions {
            style: TextStyle::Pixel,
            ..Default::default()
        },
        2,
    )
    .expect("make text 3d");
    assert_eq!(pixel.verts, old.verts);
    assert_eq!(solid(&old).faces, solid(&pixel).faces);
    assert!(make_text_3d("A!", 1., 0.1, 1).is_err());
    assert!(make_text_3d_with_options("回", 1., 0.1, TextOptions::default(), 1).is_err());
}

// Minimal synthetic font. One clockwise square frame, a composite 回 made of
// two scaled frames, and a curve whose four on-curve points are all implicit.
fn fixture(long: bool, recursive: bool) -> Vec<u8> {
    fn words(values: &[i16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_be_bytes()).collect()
    }
    let mut glyf = words(&[2, 0, 0, 800, 800, 3, 7, 0]);
    glyf.extend([9, 7]); // on-curve, repeat seven more times
    glyf.extend(words(&[
        0, 0, 800, 0, -700, 600, 0, -600, 0, 800, 0, -800, 100, 0, 600, 0,
    ]));
    let second = glyf.len();
    glyf.extend(words(&[
        -1,
        0,
        0,
        800,
        800,
        35,
        if recursive { 2 } else { 1 },
        0,
        0,
        11,
        1,
        200,
        200,
        8192,
    ]));
    let third = glyf.len();
    glyf.extend(words(&[1, 0, 0, 200, 200, 3, 0]));
    glyf.extend([0x30, 0x32, 0x34, 0x22, 200, 200, 200]); // short deltas
    glyf.push(0);
    let mut loca = Vec::new();
    for offset in [0, 0, second, third, glyf.len()] {
        if long {
            loca.extend((offset as u32).to_be_bytes());
        } else {
            loca.extend(((offset / 2) as u16).to_be_bytes());
        }
    }
    let mut cmap = words(&[0, 2, 3, 1, 0, 20, 3, 10, 0, 70]);
    // Format 4 with a range offset + delta for 'A' and direct deltas for 'O' and 回.
    let hui = '回' as i16;
    cmap.extend(words(&[
        4,
        50,
        0,
        8,
        8,
        2,
        0,
        65,
        79,
        hui,
        -1,
        0,
        65,
        79,
        hui,
        -1,
        -1,
        3 - 79,
        2 - hui,
        1,
        8,
        0,
        0,
        0,
        2,
    ]));
    // Format 12 with one supplementary-plane CJK character.
    cmap.extend(words(&[12, 0, 0, 28, 0, 0, 0, 1, 0x2, 0, 0x2, 0, 0, 2]));
    let mut head = vec![0; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[51] = u8::from(long);
    let mut hhea = vec![0; 36];
    hhea[35] = 2;
    let tables = [
        (b"head", head),
        (b"maxp", words(&[1, 0, 4])),
        (b"loca", loca),
        (b"glyf", glyf),
        (b"cmap", cmap),
        (b"hhea", hhea),
        (b"hmtx", words(&[500, 0, 1000, 0, 0, 0])),
    ];
    let mut bytes = words(&[1, 0, tables.len() as i16, 0, 0, 0]);
    let mut offset = bytes.len() + 16 * tables.len();
    for (name, data) in &tables {
        bytes.extend_from_slice(*name);
        bytes.extend([0; 4]);
        bytes.extend((offset as u32).to_be_bytes());
        bytes.extend((data.len() as u32).to_be_bytes());
        offset += data.len();
    }
    for (_, data) in tables {
        bytes.extend(data);
    }
    bytes
}

#[test]
fn truetype_composite_cjk_and_implied_quadratics() {
    for long in [false, true] {
        let bytes = fixture(long, false);
        let font = TrueTypeFont::from_bytes(&bytes).expect("TrueTypeFont");
        assert_eq!(font.units_per_em(), 1000);
        assert_eq!(font.glyph_index('A').expect("glyph index"), 1);
        assert_eq!(font.glyph_index('回').expect("glyph index"), 2);
        assert_eq!(font.glyph_index('\u{20000}').expect("glyph index"), 2);
        assert!(font.glyph_index('B').is_err());
        let opts = TextOptions {
            style: TextStyle::TrueType(&font),
            ..Default::default()
        };
        let mesh =
            make_text_3d_with_options("回\u{20000}", 1., 0.25, opts, 1).expect("make text 3d");
        let inv = solid(&mesh);
        assert_eq!(inv.components, 4);
        close(inv.size[0], 1.8);
        close(inv.volume, 2. * (0.64 - 0.36) * (1. + 0.25) * 0.25);
        let curve = make_text_3d_with_options("O", 1., 0.25, opts, 1).expect("make text 3d");
        let inv = solid(&curve);
        assert!(inv.verts > 16);
        close(inv.size[1], 0.2);
    }
}

#[test]
fn truetype_truncation_corrupt_offsets_and_cycles() {
    let mut bytes = fixture(true, false);
    for n in 0..bytes.len() {
        assert!(
            TrueTypeFont::from_bytes(&bytes[..n]).is_err(),
            "truncated at {n}"
        );
    }
    bytes[20..24].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(TrueTypeFont::from_bytes(&bytes).is_err());
    let cycle = fixture(false, true);
    let font = TrueTypeFont::from_bytes(&cycle).expect("TrueTypeFont");
    assert!(font
        .glyph('回', CurveOptions::default())
        .expect_err("cycle")
        .contains("cycle"));
}

/// Package one or more standalone TTF fixtures into a synthetic `.ttc` TrueType Collection
/// (version 1.0 or 2.0) with table record offsets relocated relative to file start.
fn ttc_fixture(major_version: u16, members: &[&[u8]]) -> Vec<u8> {
    let dsig_tail = if major_version == 2 { 12usize } else { 0usize };
    let header_len = 12 + members.len() * 4 + dsig_tail;
    let mut out = Vec::new();
    out.extend_from_slice(b"ttcf");
    out.extend_from_slice(&major_version.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&(members.len() as u32).to_be_bytes());
    let mut dir_offsets = Vec::with_capacity(members.len());
    let mut cursor = header_len;
    for m in members {
        dir_offsets.push(cursor as u32);
        cursor += m.len();
    }
    for off in &dir_offsets {
        out.extend_from_slice(&off.to_be_bytes());
    }
    if major_version == 2 {
        out.extend_from_slice(&[0u8; 12]);
    }
    assert_eq!(out.len(), header_len);
    for (&base_off, &m) in dir_offsets.iter().zip(members) {
        let mut relocated = m.to_vec();
        let num_tables = u16::from_be_bytes([relocated[4], relocated[5]]) as usize;
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            let old_off = u32::from_be_bytes([
                relocated[rec + 8],
                relocated[rec + 9],
                relocated[rec + 10],
                relocated[rec + 11],
            ]);
            let new_off = old_off + base_off;
            relocated[rec + 8..rec + 12].copy_from_slice(&new_off.to_be_bytes());
        }
        out.extend_from_slice(&relocated);
    }
    out
}

#[test]
fn truetype_collection_v1_v2_and_index_selection() {
    let font0 = fixture(false, false);
    let mut font1 = fixture(true, false);
    // Distinguish face 1 by setting head.unitsPerEm = 2000.
    let head_off = u32::from_be_bytes([font1[20], font1[21], font1[22], font1[23]]) as usize;
    font1[head_off + 18..head_off + 20].copy_from_slice(&2000u16.to_be_bytes());

    for major in [1u16, 2u16] {
        let ttc = ttc_fixture(major, &[&font0, &font1]);
        let f0 = TrueTypeFont::from_bytes(&ttc).expect("TTC face 0");
        assert_eq!(f0.units_per_em(), 1000);
        let f1 = TrueTypeFont::from_bytes_index(&ttc, 1).expect("TTC face 1");
        assert_eq!(f1.units_per_em(), 2000);
        assert!(TrueTypeFont::from_bytes_index(&ttc, 2).is_err());
        assert!(TrueTypeFont::from_bytes_index(&ttc, usize::MAX).is_err());

        for f in [&f0, &f1] {
            let opts = TextOptions {
                style: TextStyle::TrueType(f),
                ..Default::default()
            };
            let mesh = make_text_3d_with_options("回\u{20000}", 1., 0.25, opts, 1)
                .expect("extrude TTC CJK text");
            let inv = solid(&mesh);
            assert_eq!(inv.components, 4);
        }
    }

    // Standalone .ttf rejects non-zero font_index.
    assert!(TrueTypeFont::from_bytes_index(&font0, 1).is_err());
}

#[test]
fn truetype_collection_malformed_and_truncated_rejected() {
    let font0 = fixture(true, false);
    let ttc = ttc_fixture(2, &[&font0]);

    // Every prefix truncation of a valid v2 TTC must fail cleanly.
    for n in 0..ttc.len() {
        assert!(
            TrueTypeFont::from_bytes(&ttc[..n]).is_err(),
            "truncated TTC at {n}"
        );
    }

    // numFonts = 0, > MAX_TTC_FONTS, and u32::MAX (overflow guard).
    for bad_count in [0u32, 1025, 0x4000_0000, u32::MAX] {
        let mut bad = ttc.clone();
        bad[8..12].copy_from_slice(&bad_count.to_be_bytes());
        assert!(
            TrueTypeFont::from_bytes(&bad).is_err(),
            "accepted bad numFonts={bad_count}"
        );
    }

    // Unsupported TTC versions.
    for (maj, min) in [(0u16, 0u16), (1, 1), (2, 1), (3, 0)] {
        let mut bad = ttc.clone();
        bad[4..6].copy_from_slice(&maj.to_be_bytes());
        bad[6..8].copy_from_slice(&min.to_be_bytes());
        assert!(
            TrueTypeFont::from_bytes(&bad).is_err(),
            "accepted bad version {maj}.{min}"
        );
    }

    // Offset inside TTC header, at EOF, or u32::MAX.
    for bad_off in [0u32, 8, 12, ttc.len() as u32, u32::MAX] {
        let mut bad = ttc.clone();
        bad[12..16].copy_from_slice(&bad_off.to_be_bytes());
        assert!(
            TrueTypeFont::from_bytes(&bad).is_err(),
            "accepted bad dir offset {bad_off}"
        );
    }

    // Non-TrueType member tag (CFF 'OTTO').
    {
        let mut bad = ttc.clone();
        let dir_off = u32::from_be_bytes([bad[12], bad[13], bad[14], bad[15]]) as usize;
        bad[dir_off..dir_off + 4].copy_from_slice(b"OTTO");
        assert!(TrueTypeFont::from_bytes(&bad).is_err());
    }

    // Empty or truncated SFNT table directory inside TTC.
    for bad_tables in [0u16, 500, u16::MAX] {
        let mut bad = ttc.clone();
        let dir_off = u32::from_be_bytes([bad[12], bad[13], bad[14], bad[15]]) as usize;
        bad[dir_off + 4..dir_off + 6].copy_from_slice(&bad_tables.to_be_bytes());
        assert!(
            TrueTypeFont::from_bytes(&bad).is_err(),
            "accepted bad numTables={bad_tables}"
        );
    }

    // Corrupt table record offset inside TTC member.
    {
        let mut bad = ttc.clone();
        let dir_off = u32::from_be_bytes([bad[12], bad[13], bad[14], bad[15]]) as usize;
        bad[dir_off + 20..dir_off + 24].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(TrueTypeFont::from_bytes(&bad).is_err());
    }

    // Table count exceeding MAX_SFNT_TABLES (256), even when file is padded large enough.
    {
        let mut big = font0.clone();
        big.resize(12 + 257 * 16 + 64, 0);
        big[4..6].copy_from_slice(&257u16.to_be_bytes());
        assert!(
            TrueTypeFont::from_bytes(&big).is_err(),
            "accepted numTables=257 exceeding upper limit"
        );
    }

    // Table record overlapping standalone SFNT header or table directory must be rejected.
    {
        let num_tables = u16::from_be_bytes([font0[4], font0[5]]) as usize;
        let dir_end = (12 + num_tables * 16) as u32;
        for overlap_off in [0u32, 4, 12, dir_end - 4] {
            let mut bad = font0.clone();
            bad[20..24].copy_from_slice(&overlap_off.to_be_bytes());
            assert!(
                TrueTypeFont::from_bytes(&bad).is_err(),
                "accepted TTF table overlapping SFNT header/directory at {overlap_off}"
            );
        }
    }

    // Table record inside TTC overlapping TTC header or SFNT directory must be rejected.
    {
        let dir_off = u32::from_be_bytes([ttc[12], ttc[13], ttc[14], ttc[15]]);
        let num_tables = u16::from_be_bytes([ttc[dir_off as usize + 4], ttc[dir_off as usize + 5]]) as u32;
        let dir_end = dir_off + 12 + num_tables * 16;
        for overlap_off in [0u32, 12, dir_off, dir_off + 12, dir_end - 4] {
            let mut bad = ttc.clone();
            let rec_off_pos = dir_off as usize + 20;
            bad[rec_off_pos..rec_off_pos + 4].copy_from_slice(&overlap_off.to_be_bytes());
            assert!(
                TrueTypeFont::from_bytes(&bad).is_err(),
                "accepted TTC table overlapping header/directory at {overlap_off}"
            );
        }
        // Table starting before font 1's SFNT directory and extending into it must be rejected.
        let ttc2 = ttc_fixture(2, &[&font0, &font0]);
        let dir1_off = u32::from_be_bytes([ttc2[16], ttc2[17], ttc2[18], ttc2[19]]);
        let mut bad_span = ttc2.clone();
        let rec_pos = dir1_off as usize + 12;
        // Point table 0 of face 1 to start 8 bytes before dir1_off with length 32 (crosses into dir1).
        bad_span[rec_pos + 8..rec_pos + 12].copy_from_slice(&(dir1_off - 8).to_be_bytes());
        bad_span[rec_pos + 12..rec_pos + 16].copy_from_slice(&32u32.to_be_bytes());
        assert!(
            TrueTypeFont::from_bytes_index(&bad_span, 1).is_err(),
            "accepted TTC table spanning across SFNT directory"
        );

        // Extending face 0's `head` length to overlap another table in face 0 must be rejected.
        {
            let mut bad_intra = font0.clone();
            // Table 0 (`head`) has len 54 and is immediately followed by table 1 (`maxp`); grow len to 60.
            bad_intra[24..28].copy_from_slice(&60u32.to_be_bytes());
            assert!(
                TrueTypeFont::from_bytes(&bad_intra).is_err(),
                "accepted intra-face overlapping table records"
            );
        }

        // Extending face 0's `head` length so it reaches into face 1's SFNT directory must be rejected.
        {
            let mut bad_cross = ttc2;
            let dir0_off = u32::from_be_bytes([bad_cross[12], bad_cross[13], bad_cross[14], bad_cross[15]]);
            let head_off = u32::from_be_bytes([
                bad_cross[dir0_off as usize + 20],
                bad_cross[dir0_off as usize + 21],
                bad_cross[dir0_off as usize + 22],
                bad_cross[dir0_off as usize + 23],
            ]);
            let big_len = (dir1_off - head_off) + 16;
            bad_cross[dir0_off as usize + 24..dir0_off as usize + 28]
                .copy_from_slice(&big_len.to_be_bytes());
            assert!(
                TrueTypeFont::from_bytes(&bad_cross).is_err(),
                "accepted face 0 table overlapping face 1 SFNT directory"
            );
        }

        // Legitimate cross-face table sharing in a TTC (both faces pointing to identical shared table
        // byte ranges while each face has its own non-overlapping directory) must succeed.
        {
            let num_tables = u16::from_be_bytes([font0[4], font0[5]]) as usize;
            let dir_size = 12 + num_tables * 16;
            let header_len = 12 + 2 * 4 + 12; // v2 TTC with 2 faces
            let dir0 = header_len;
            let dir1 = dir0 + dir_size;
            let data_base = dir1 + dir_size;
            let mut shared = Vec::new();
            shared.extend_from_slice(b"ttcf");
            shared.extend_from_slice(&2u16.to_be_bytes());
            shared.extend_from_slice(&0u16.to_be_bytes());
            shared.extend_from_slice(&2u32.to_be_bytes());
            shared.extend_from_slice(&(dir0 as u32).to_be_bytes());
            shared.extend_from_slice(&(dir1 as u32).to_be_bytes());
            shared.extend_from_slice(&[0u8; 12]);
            let mut reloc_dir = font0[..dir_size].to_vec();
            for i in 0..num_tables {
                let rec = 12 + i * 16;
                let old_off = u32::from_be_bytes([
                    reloc_dir[rec + 8],
                    reloc_dir[rec + 9],
                    reloc_dir[rec + 10],
                    reloc_dir[rec + 11],
                ]) as usize;
                let new_off = (old_off - dir_size + data_base) as u32;
                reloc_dir[rec + 8..rec + 12].copy_from_slice(&new_off.to_be_bytes());
            }
            shared.extend_from_slice(&reloc_dir);
            shared.extend_from_slice(&reloc_dir);
            shared.extend_from_slice(&font0[dir_size..]);
            for idx in [0usize, 1] {
                let f = TrueTypeFont::from_bytes_index(&shared, idx)
                    .expect("shared-table TTC face should parse");
                assert_eq!(f.glyph_index('回').expect("glyph"), 2);
            }
        }
    }
}

#[test]
fn truetype_collection_optional_macos_cjk_system_font() {
    let path = std::path::Path::new("/System/Library/Fonts/STHeiti Medium.ttc");
    let Ok(bytes) = std::fs::read(path) else {
        return;
    };
    let font = TrueTypeFont::from_bytes(&bytes).expect("parse macOS STHeiti Medium.ttc");
    assert!(font.glyph_index('中').is_ok());
    let opts = TextOptions {
        style: TextStyle::TrueType(&font),
        ..Default::default()
    };
    let mesh = make_text_3d_with_options("中", 10.0, 2.0, opts, 1).expect("extrude CJK glyph");
    let inv = solid(&mesh);
    assert!(inv.volume > 0.0);
}

#[test]
fn adaptive_curves_and_collinear_cleanup() {
    let coarse = CurveOptions {
        curve_segs: 3,
        ..Default::default()
    };
    let fine = CurveOptions {
        chord_tolerance: Some(0.0005),
        ..Default::default()
    };
    let curve = "M0 0 Q1 2 2 0 C3 -1 4 -1 5 0 L5 -2H0Z";
    let rough = parse_path(curve, coarse).expect("coarse");
    let precise = parse_path(curve, fine).expect("fine");
    assert!(precise[0].len() > rough[0].len());
    for segment in precise[0].windows(2).take_while(|p| p[1].0 <= 2.) {
        // Q(0 0, 1 2, 2 0) is y = x(2-x). Its worst chord error is at the midpoint.
        let x = (segment[0].0 + segment[1].0) * 0.5;
        let y = (segment[0].1 + segment[1].1) * 0.5;
        assert!((x * (2. - x) - y).abs() < 0.001);
    }
    let m = extrude_contours(precise, FillRule::NonZero, 0., 0.5, 1).expect("curved profile");
    solid(&m);
    let svg = br#"<svg><path d="M0 0 1e-13 0 1 0 1 0 2 0 2 2 0 2 0 0z"/></svg>"#;
    let square = import_svg_bytes(svg, 2., 1).expect("cleaned polygon");
    let inv = solid(&square);
    assert_eq!(inv.verts, 8);
    close(inv.volume, 8.);
    let tiny = CurveOptions {
        chord_tolerance: Some(1e-20),
        ..Default::default()
    };
    assert!(parse_path("M1 0A1 1 0 1 0 0 1Z", tiny).is_err());
}

#[test]
fn svg_nonzero_reflections_and_nested_circular_arcs() {
    let svg = br#"<svg viewBox="0 0 30 20" width="60" height="40">
        <g transform="translate(10 10) scale(-1 1)" fill-rule="evenodd">
          <path d="M9 0a9 9 0 1 1 -18 0a9 9 0 1 1 18 0Z
                   M6 0a6 6 0 1 1 -12 0a6 6 0 1 1 12 0Z
                   M3 0a3 3 0 1 1 -6 0a3 3 0 1 1 6 0Z"/>
        </g>
        <path fill-rule="nonzero" d="M21 0h8v8h-8zM22 1h6v6h-6z"/>
    </svg>"#;
    let m = import_svg_bytes(svg, 1., 1).expect("reflected rings and square");
    let inv = solid(&m);
    assert_eq!(inv.components, 3);
    assert_eq!(section_z(&m, 0.5).loops, 4);
    let expected = 4. * (54. * 24. * (std::f64::consts::TAU / 48.).sin() + 64.);
    close(inv.volume, expected);
    let svg = export_section_svg(&m, 1.).expect("top plane follows half-open section rule");
    let back = import_svg_bytes(svg.as_bytes(), 1., 1).expect("round trip");
    close(solid(&back).volume, expected);
}

#[test]
fn svg_arc_axis_rotation_large_arc_and_radius_correction() {
    // Ellipse major axis rotated to Y. A 270 degree sector has three times
    // the area of its complementary 90 degree sector with the same endpoints.
    let mut areas = Vec::new();
    for flags in ["0 1", "1 0"] {
        let path = format!("M0 4 A4 2 90 {flags} -2 0 L0 0Z");
        let contours = parse_path(&path, CurveOptions::default()).expect("quarter ellipse");
        let m = extrude_contours(contours, FillRule::NonZero, 0., 1., 1).expect("sector");
        areas.push(solid(&m).volume);
    }
    close(areas[1], 3. * areas[0]);
    // Both 1-unit radii must expand to 4 to span the 8-unit diameter.
    let contours = parse_path(
        "M-4 0 A1 1 0 0 1 4 0 A1 1 0 0 1 -4 0Z",
        CurveOptions::default(),
    )
    .expect("adjusted radius");
    let m = extrude_contours(contours, FillRule::NonZero, 0., 1., 1).expect("disk");
    let inv = solid(&m);
    close(inv.size[0], 8.);
    close(inv.size[1], 8.);
}
