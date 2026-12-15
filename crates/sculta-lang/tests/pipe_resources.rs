//! `Sculta-Pipe` resource inputs: `text3d(style=, font=)`, `import_svg()` / `load("x.svg")` and
//! `mat(texture=, emissive_texture=)`. Every file read goes through the scene import sandbox
//! (`--no-fs`, `--root` folders, per-file byte limits), and in-memory assets work without disk.
use sculta_core::scene::{MAX_FONT_BYTES, MAX_SVG_BYTES, MAX_TEXTURE_BYTES};
use sculta_core::Scene;
use sculta_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use std::path::PathBuf;

const PNG_1X1: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0,
    0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 0, 3, 1,
    1, 0, 201, 254, 146, 239, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

const SVG_RECT: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50"><rect x="0" y="0" width="100" height="50"/></svg>"#;

fn strict() -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s
}

/// A fresh, empty folder under the system temp directory with a `root/` and an `outside/` child.
fn sandbox(tag: &str) -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!("sculta_pipe_res_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).expect("create root");
    std::fs::create_dir_all(&outside).expect("create outside");
    (root, outside)
}

fn quoted(p: &std::path::Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn size(s: &Scene, part: &str) -> [f64; 3] {
    let bb = s.get_part(part).expect("part exists").aabb();
    [bb.max.x - bb.min.x, bb.max.y - bb.min.y, bb.max.z - bb.min.z]
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

// Minimal synthetic TrueType font (same layout as sculta-core's vector_text_svg fixture):
// 'A' is a square frame, 'O' a curve, 回 a composite of two scaled frames.
fn ttf_fixture() -> Vec<u8> {
    fn words(values: &[i16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_be_bytes()).collect()
    }
    let mut glyf = words(&[2, 0, 0, 800, 800, 3, 7, 0]);
    glyf.extend([9, 7]);
    glyf.extend(words(&[
        0, 0, 800, 0, -700, 600, 0, -600, 0, 800, 0, -800, 100, 0, 600, 0,
    ]));
    let second = glyf.len();
    glyf.extend(words(&[-1, 0, 0, 800, 800, 35, 1, 0, 0, 11, 1, 200, 200, 8192]));
    let third = glyf.len();
    glyf.extend(words(&[1, 0, 0, 200, 200, 3, 0]));
    glyf.extend([0x30, 0x32, 0x34, 0x22, 200, 200, 200]);
    glyf.push(0);
    let mut loca = Vec::new();
    for offset in [0, 0, second, third, glyf.len()] {
        loca.extend(((offset / 2) as u16).to_be_bytes());
    }
    let mut cmap = words(&[0, 2, 3, 1, 0, 20, 3, 10, 0, 70]);
    let hui = '回' as i16;
    cmap.extend(words(&[
        4, 50, 0, 8, 8, 2, 0, 65, 79, hui, -1, 0, 65, 79, hui, -1, -1, 3 - 79, 2 - hui, 1, 8, 0, 0,
        0, 2,
    ]));
    cmap.extend(words(&[12, 0, 0, 28, 0, 0, 0, 1, 0x2, 0, 0x2, 0, 0, 2]));
    let mut head = vec![0; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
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
fn text3d_defaults_to_vector_and_keeps_pixel_style() {
    let mut s = strict();
    // The vector ASCII font has punctuation and lower case the 5x7 pixel font lacks.
    let obs = eval_script(&mut s, Dialect::Pipe, "v = text3d(\"Hi!\", height=1, depth=0.2)").unwrap();
    assert!(obs.ok, "{}", obs.text);
    close(size(&s, "v")[2], 0.2);
    let err = eval_script(&mut s, Dialect::Pipe, "p = text3d(\"Hi!\", style=\"pixel\")").unwrap_err();
    assert!(err.contains("unsupported character"), "{err}");
    let obs = eval_script(&mut s, Dialect::Pipe, "p = text3d(\"AB-12\", height=0.7, depth=0.1, style=\"pixel\")").unwrap();
    assert!(obs.ok, "{}", obs.text);
    // Same geometry as the legacy pixel entry point.
    let legacy = sculta_core::primitives::make_text_3d("AB-12", 0.7, 0.1, 1).unwrap().aabb();
    close(size(&s, "p")[1], legacy.max.y - legacy.min.y);
    close(size(&s, "p")[0], legacy.max.x - legacy.min.x);
    let explicit = eval_script(&mut s, Dialect::Pipe, "e = text3d(\"Hi!\", height=1, depth=0.2, style=\"VECTOR\", curve_tol=0.01)");
    assert!(explicit.is_ok(), "{explicit:?}");
    for bad in [
        "b = text3d(\"A\", style=\"comic\")",
        "b = text3d(\"A\", curve_tol=0)",
        "b = text3d(\"A\", style=\"pixel\", font=\"x.ttf\")",
    ] {
        assert!(eval_script(&mut s, Dialect::Pipe, bad).is_err(), "{bad}");
    }
}

#[test]
fn text3d_truetype_font_from_asset_and_root_folder() {
    let font = ttf_fixture();
    // In-memory asset: works with the filesystem disabled (WASM / --no-fs).
    let mut s = strict();
    s.allow_fs_import = false;
    s.insert_asset("fonts/demo.ttf", font.clone());
    let obs = eval_script(&mut s, Dialect::Pipe, "t = text3d(\"回A\", height=1, depth=0.25, font=\"fonts/demo.ttf\")").unwrap();
    assert!(obs.ok, "{}", obs.text);
    close(size(&s, "t")[2], 0.25);
    let err = eval_script(&mut s, Dialect::Pipe, "u = text3d(\"B\", font=\"fonts/demo.ttf\")").unwrap_err();
    assert!(err.contains("unsupported character 'B' in TTF"), "{err}");

    // From disk inside an allowed root.
    let (root, _) = sandbox("ttf");
    let path = root.join("demo.ttf");
    std::fs::write(&path, &font).unwrap();
    let mut s = strict();
    s.set_fs_import_roots(vec![root.clone()]);
    let obs = eval_script(&mut s, Dialect::Pipe, &format!("t = text3d(\"O\", height=1, depth=0.25, font=\"{}\")", quoted(&path))).unwrap();
    assert!(obs.ok, "{}", obs.text);

    // Not a TrueType font.
    std::fs::write(root.join("bad.ttf"), b"not a font").unwrap();
    let err = eval_script(&mut s, Dialect::Pipe, &format!("t = text3d(\"A\", font=\"{}\")", quoted(&root.join("bad.ttf")))).unwrap_err();
    assert!(err.contains("TrueType"), "{err}");
}

#[test]
fn resources_refuse_no_fs_traversal_and_outside_roots() {
    let (root, outside) = sandbox("escape");
    std::fs::write(outside.join("x.ttf"), ttf_fixture()).unwrap();
    std::fs::write(outside.join("x.svg"), SVG_RECT).unwrap();
    std::fs::write(outside.join("x.png"), PNG_1X1).unwrap();
    let traversal = |f: &str| quoted(&root.join("..").join("outside").join(f));
    let scripts = |f: &dyn Fn(&str) -> String| {
        [
            format!("t = text3d(\"A\", font=\"{}\")", f("x.ttf")),
            format!("t = import_svg(\"{}\", depth=1)", f("x.svg")),
            format!("t = load(\"{}\", depth=1)", f("x.svg")),
            format!("t = box(1,1,1) | mat(\"m\", texture=\"{}\")", f("x.png")),
            format!("t = box(1,1,1) | mat(\"m\", emissive_texture=\"{}\")", f("x.png")),
        ]
    };

    // `..` and absolute paths are resolved before the root check.
    let mut s = strict();
    s.set_fs_import_roots(vec![root.clone()]);
    for script in scripts(&traversal).iter().chain(scripts(&|f: &str| quoted(&outside.join(f))).iter()) {
        let err = eval_script(&mut s, Dialect::Pipe, script).unwrap_err();
        assert!(err.contains("outside the allowed --root"), "{script}: {err}");
    }
    // Symlink inside the root that points outside it.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.join("x.svg"), root.join("link.svg")).unwrap();
        let err = eval_script(&mut s, Dialect::Pipe, &format!("t = import_svg(\"{}\")", quoted(&root.join("link.svg")))).unwrap_err();
        assert!(err.contains("outside the allowed --root"), "{err}");
    }
    assert!(s.get_part("t").is_err());

    // --no-fs refuses every path, even ones that exist and would be inside a root.
    let mut s = strict();
    s.allow_fs_import = false;
    for script in scripts(&|f: &str| quoted(&outside.join(f))) {
        let err = eval_script(&mut s, Dialect::Pipe, &script).unwrap_err();
        assert!(err.contains("filesystem import disabled in sandboxed mode"), "{script}: {err}");
    }
}

#[test]
fn resources_refuse_oversized_files_and_assets() {
    let (root, _) = sandbox("big");
    let big_svg = root.join("big.svg");
    std::fs::write(&big_svg, vec![b' '; MAX_SVG_BYTES + 1]).unwrap();
    let mut s = strict();
    s.set_fs_import_roots(vec![root.clone()]);
    let err = eval_script(&mut s, Dialect::Pipe, &format!("t = import_svg(\"{}\")", quoted(&big_svg))).unwrap_err();
    assert!(err.contains("byte limit"), "{err}");

    let mut s = strict();
    s.insert_asset("big.png", vec![0; MAX_TEXTURE_BYTES + 1]);
    s.insert_asset("big.ttf", vec![0; MAX_FONT_BYTES + 1]);
    let err = eval_script(&mut s, Dialect::Pipe, "t = box(1,1,1) | mat(\"m\", texture=\"big.png\")").unwrap_err();
    assert!(err.contains("byte limit"), "{err}");
    let err = eval_script(&mut s, Dialect::Pipe, "t = text3d(\"A\", font=\"big.ttf\")").unwrap_err();
    assert!(err.contains("byte limit"), "{err}");

    // The helper itself: exact limit passes, one byte over fails, directories are refused.
    std::fs::write(root.join("ten.bin"), [7u8; 10]).unwrap();
    let path = quoted(&root.join("ten.bin"));
    assert_eq!(s.read_resource_bytes(&path, 10).unwrap().len(), 10);
    assert!(s.read_resource_bytes(&path, 9).unwrap_err().contains("byte limit"));
    assert!(s.read_resource_bytes(&quoted(&root), 1 << 20).unwrap_err().contains("not a regular file"));
    assert!(s.read_resource_bytes("", 10).is_err());
}

#[test]
fn import_svg_and_load_svg_fit_center_and_place() {
    let mut s = strict();
    s.allow_fs_import = false;
    s.insert_asset("logo.svg", SVG_RECT.as_bytes().to_vec());
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = import_svg(\"logo.svg\", depth=2)\n\
         b = import_svg(\"logo.svg\", depth=0.5, width=10)\n\
         c = load(\"logo.svg\", depth=0.5, height=1)\n\
         d = import_svg(\"logo.svg\", 0.3, scale=0.1, center=false)\n\
         e = import_svg(path=\"logo.svg\", width=4, height=4, at=(1, 2, 3))\n\
         f = load(\"logo.svg\", 0.4)",
    )
    .unwrap();
    assert!(obs.ok, "{}", obs.text);
    let sz = size(&s, "a");
    close(sz[0], 100.0);
    close(sz[1], 50.0);
    close(sz[2], 2.0);
    let bb = s.get_part("a").unwrap().aabb();
    close(bb.min.x, -50.0);
    close(bb.min.z, 0.0);
    let sz = size(&s, "b");
    close(sz[0], 10.0);
    close(sz[1], 5.0);
    close(sz[2], 0.5);
    let sz = size(&s, "c");
    close(sz[0], 2.0);
    close(sz[1], 1.0);
    let bb = s.get_part("d").unwrap().aabb();
    close(bb.max.x - bb.min.x, 10.0);
    close(bb.min.x, 0.0);
    close(bb.max.z, 0.3);
    let bb = s.get_part("e").unwrap().aabb();
    close(bb.max.x - bb.min.x, 4.0);
    close(bb.max.y - bb.min.y, 4.0);
    close((bb.min.x + bb.max.x) * 0.5, 1.0);
    close((bb.min.y + bb.max.y) * 0.5, 2.0);
    close(bb.min.z, 3.0);
    close(size(&s, "f")[2], 0.4);

    for bad in [
        "x = import_svg(\"logo.svg\", scale=2, width=3)",
        "x = import_svg(\"logo.svg\", scale=-1)",
        "x = import_svg(\"logo.svg\", depth=0)",
        "x = load(\"logo.svg\", yup=true)",
        "x = load(\"part.glb\", depth=2)",
        "x = import_svg(\"missing.svg\")",
    ] {
        assert!(eval_script(&mut s, Dialect::Pipe, bad).is_err(), "{bad}");
    }
}

#[test]
fn import_svg_from_disk_inside_root() {
    let (root, _) = sandbox("svgdisk");
    let path = root.join("LOGO.SVG");
    std::fs::write(&path, SVG_RECT).unwrap();
    let mut s = strict();
    s.set_fs_import_roots(vec![root]);
    let obs = eval_script(&mut s, Dialect::Pipe, &format!("l = load(\"{}\", depth=1, width=20)", quoted(&path))).unwrap();
    assert!(obs.ok, "{}", obs.text);
    close(size(&s, "l")[0], 20.0);
}

#[test]
fn mat_texture_binds_png_and_exports_to_glb() {
    let mut s = strict();
    s.allow_fs_import = false;
    s.insert_asset("albedo.png", PNG_1X1.to_vec());
    s.insert_asset("glow.png", PNG_1X1.to_vec());
    s.insert_asset("fake.png", b"GIF89a....".to_vec());
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "c = box(1,1,1) | mat(\"skin\", texture=\"albedo.png\", emissive_texture=\"glow.png\") | unwrap()\n\
         d = box(1,1,1) | mat(\"alias\", base_color_texture=\"albedo.png\")",
    )
    .unwrap();
    assert!(obs.ok, "{}", obs.text);
    let c = s.get_part("c").unwrap();
    let m = c.materials.iter().find(|m| m.name == "skin").unwrap();
    let base = m.base_color_tex.as_ref().unwrap();
    assert_eq!(base.mime, "image/png");
    assert_eq!(&*base.data, PNG_1X1);
    assert_eq!(base.name, "albedo");
    assert!(m.emissive_tex.is_some());
    let d = s.get_part("d").unwrap();
    assert!(d.materials.iter().any(|m| m.name == "alias" && m.base_color_tex.is_some()));

    let mesh = s.merged_mesh(Some("c")).unwrap();
    let glb = s.export_mesh_bytes(&mesh, "glb").unwrap();
    let text = String::from_utf8_lossy(&glb);
    assert!(text.contains("baseColorTexture"), "GLB lacks baseColorTexture");
    assert!(text.contains("emissiveTexture"), "GLB lacks emissiveTexture");
    assert!(text.contains("image/png"));

    for bad in [
        "x = box(1,1,1) | mat(\"m\", texture=\"fake.png\")",
        "x = box(1,1,1) | mat(\"m\", texture=\"albedo.png\", base_color_texture=\"albedo.png\")",
        "x = box(1,1,1) | mat(\"m\", texture=\"none.png\")",
        "x = box(1,1,1) | mat(\"m\", texture=3)",
    ] {
        let err = eval_script(&mut s, Dialect::Pipe, bad).unwrap_err();
        assert!(!err.is_empty(), "{bad}");
    }
    assert!(s.get_part("x").is_err());
}

#[test]
fn spec_documents_resources_and_load_scene() {
    for needle in ["font=", "style=vector|pixel", "texture=", "load_scene", "import_svg"] {
        assert!(SPEC_PIPE.contains(needle), "SPEC_PIPE lacks {needle}");
    }
    let topic = spec_topic("remesh").unwrap();
    for needle in ["load_scene(", "load_solid(", "import_svg(", "font=", "texture=", "--no-fs", "--root"] {
        assert!(topic.contains(needle), "remesh topic lacks {needle}");
    }
}
