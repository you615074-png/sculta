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
    for needle in ["font=", "style=\"pixel\"", "texture=", "load_scene", "import_svg"] {
        assert!(SPEC_PIPE.contains(needle), "SPEC_PIPE lacks {needle}");
    }
    let topic = spec_topic("remesh").unwrap();
    for needle in ["load_scene(", "load_solid(", "import_svg(", "font=", "texture=", "--no-fs", "--fs-root", "--root", "SCULTA_MCP_ROOT"] {
        assert!(topic.contains(needle), "remesh topic lacks {needle}");
    }
}

// ---------------------------------------------------------------------------------------------
// Security review follow-ups (FIFO open, check/open race, texture budget, PNG integrity,
// extreme SVG scaling and smaller input checks).
// ---------------------------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

/// A valid 8-bit RGB PNG of `w` x `h` filled with `fill`, using stored (uncompressed) deflate
/// blocks so the encoded size is predictable.
fn png_rgb(w: u32, h: u32, fill: u8) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend((data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend(crc32(&body).to_be_bytes());
    }
    let mut raw = Vec::with_capacity((h * (w * 3 + 1)) as usize);
    for _ in 0..h {
        raw.push(0);
        raw.extend(std::iter::repeat_n(fill, (w * 3) as usize));
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let len = block.len() as u16;
        z.extend(len.to_le_bytes());
        z.extend((!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    z.extend(((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Run `f` on another thread and fail the test if it does not return within `secs`.
fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(secs))
        .expect("resource read blocked instead of returning")
}

#[cfg(unix)]
#[test]
fn fifo_without_writer_is_refused_without_blocking() {
    let (root, _) = sandbox("fifo");
    let fifo = root.join("pipe.svg");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("run mkfifo");
    assert!(status.success());
    let path = quoted(&fifo);
    for rooted in [false, true] {
        let (root, path) = (root.clone(), path.clone());
        let errs = within(10, move || {
            let mut s = strict();
            if rooted {
                s.set_fs_import_roots(vec![root]);
            }
            let direct = s.read_resource_bytes(&path, 1024).map(|b| b.len());
            let svg = eval_script(&mut s, Dialect::Pipe, &format!("t = import_svg(\"{path}\")"));
            let font = eval_script(&mut s, Dialect::Pipe, &format!("t = text3d(\"A\", font=\"{path}\")"));
            let tex = eval_script(&mut s, Dialect::Pipe, &format!("t = box(1,1,1) | mat(\"m\", texture=\"{path}\")"));
            [direct.err(), svg.err(), font.err(), tex.err()]
        });
        for err in errs {
            let err = err.expect("FIFO must be refused");
            assert!(err.contains("not a regular file"), "rooted={rooted}: {err}");
        }
    }
}

#[cfg(unix)]
#[test]
fn ancestor_swapped_between_check_and_open_never_reads_outside_root() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let (root, outside) = sandbox("swap");
    let real = root.join("real");
    std::fs::create_dir_all(&real).expect("mkdir real");
    std::fs::write(real.join("x.bin"), b"inside").expect("write inside");
    std::fs::write(outside.join("x.bin"), b"OUTSIDE").expect("write outside");
    let link = root.join("link");
    std::os::unix::fs::symlink(&outside, &link).expect("symlink");
    let sw = root.join("sw");
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let swapper = {
        let (stop, real, link, sw) = (std::sync::Arc::clone(&stop), real, link, sw.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let _ = std::fs::rename(&real, &sw);
                let _ = std::fs::rename(&sw, &real);
                let _ = std::fs::rename(&link, &sw);
                let _ = std::fs::rename(&sw, &link);
            }
        })
    };
    let mut s = strict();
    s.set_fs_import_roots(vec![root]);
    let path = quoted(&sw.join("x.bin"));
    let start = std::time::Instant::now();
    let mut leaked = None;
    while start.elapsed() < std::time::Duration::from_secs(1) {
        if let Ok(bytes) = s.read_resource_bytes(&path, 64) {
            if &*bytes != b"inside" {
                leaked = Some(bytes.into_owned());
                break;
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    swapper.join().expect("swapper");
    // How often the race window lines up varies; what matters is that nothing outside leaked.
    assert_eq!(leaked, None, "read a file outside the root through a swapped ancestor");
}

#[test]
fn repeated_texture_bindings_share_one_allocation() {
    let mut s = strict();
    s.allow_fs_import = false;
    s.insert_asset("a.png", PNG_1X1.to_vec());
    s.insert_asset("b.png", PNG_1X1.to_vec());
    let script: String = (0..12)
        .map(|i| format!("p{i} = box(1,1,1) | mat(\"m{i}\", texture=\"a.png\", emissive_texture=\"{}\")\n", if i % 2 == 0 { "a.png" } else { "b.png" }))
        .collect();
    eval_script(&mut s, Dialect::Pipe, &script).expect("bind textures");
    // A later evaluation reuses the images already retained by the scene.
    eval_script(&mut s, Dialect::Pipe, "q = box(1,1,1) | mat(\"q\", texture=\"b.png\")").expect("rebind");
    let mut ptrs = std::collections::BTreeSet::new();
    for name in s.part_names() {
        for m in &s.get_part(&name).expect("part").materials {
            for t in [&m.base_color_tex, &m.emissive_tex].into_iter().flatten() {
                ptrs.insert(t.data.as_ptr() as usize);
            }
        }
    }
    assert_eq!(ptrs.len(), 1, "identical PNGs must share one Arc, got {}", ptrs.len());
}

#[test]
fn distinct_textures_over_the_scene_budget_are_refused() {
    use sculta_core::scene::MAX_SCENE_TEXTURE_BYTES;
    // 4096 x 1150 RGB stored PNGs are ~14.1 MiB each: four fit in 64 MiB, a fifth does not.
    let mut s = strict();
    s.allow_fs_import = false;
    let mut size = 0;
    for i in 0..5u8 {
        let png = png_rgb(4096, 1150, i);
        assert!(png.len() <= MAX_TEXTURE_BYTES);
        size = png.len();
        s.insert_asset(format!("t{i}.png"), png);
    }
    assert!(4 * size <= MAX_SCENE_TEXTURE_BYTES && 5 * size > MAX_SCENE_TEXTURE_BYTES);
    eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1,1,1) | mat(\"a\", texture=\"t0.png\", emissive_texture=\"t1.png\")\n\
         b = box(1,1,1) | mat(\"b\", texture=\"t2.png\")\n\
         _c = box(1,1,1) | mat(\"c\", texture=\"t0.png\")",
    )
    .expect("three distinct textures fit");
    // Budget spans evaluations: the scene already retains three images.
    eval_script(&mut s, Dialect::Pipe, "d = box(1,1,1) | mat(\"d\", texture=\"t3.png\")").expect("fourth fits");
    let err = eval_script(&mut s, Dialect::Pipe, "e = box(1,1,1) | mat(\"e\", emissive_texture=\"t4.png\")").unwrap_err();
    assert!(err.contains("scene texture budget"), "{err}");
    assert!(s.get_part("e").is_err());
    // Rebinding an image the scene already holds is free.
    eval_script(&mut s, Dialect::Pipe, "f = box(1,1,1) | mat(\"f\", texture=\"t3.png\")").expect("reuse");
}

#[test]
fn truncated_or_corrupt_png_textures_are_refused() {
    let mut s = strict();
    s.allow_fs_import = false;
    s.insert_asset("sig.png", PNG_1X1[..8].to_vec());
    s.insert_asset("cut.png", PNG_1X1[..PNG_1X1.len() - 12].to_vec());
    let mut bad_crc = PNG_1X1.to_vec();
    bad_crc[30] ^= 0xFF;
    s.insert_asset("crc.png", bad_crc);
    for key in ["sig.png", "cut.png", "crc.png"] {
        for slot in ["texture", "base_color_texture", "emissive_texture"] {
            let err = eval_script(&mut s, Dialect::Pipe, &format!("x = box(1,1,1) | mat(\"m\", {slot}=\"{key}\")")).unwrap_err();
            assert!(err.contains("not a valid 8-bit PNG"), "{slot}={key}: {err}");
        }
    }
    assert!(s.get_part("x").is_err());
}

#[test]
fn extreme_svg_scaling_is_refused_in_both_modes() {
    for strict_mode in [true, false] {
        let mut s = Scene::new();
        s.strict_manifold = strict_mode;
        s.allow_fs_import = false;
        s.insert_asset("logo.svg", SVG_RECT.as_bytes().to_vec());
        for args in ["scale=1e308", "height=1e308", "width=1e200", "scale=1e-300", "width=1e-320", "width=1e13"] {
            for call in ["import_svg", "load"] {
                let script = format!("x = {call}(\"logo.svg\", depth=1, {args})");
                let err = eval_script(&mut s, Dialect::Pipe, &script).unwrap_err();
                assert!(err.contains("SVG"), "strict={strict_mode} {script}: {err}");
                assert!(s.get_part("x").is_err(), "strict={strict_mode} {script} kept a part");
            }
        }
        eval_script(&mut s, Dialect::Pipe, "ok = import_svg(\"logo.svg\", depth=1e5, width=1e6)").expect("large but finite fit");
    }
}

#[test]
fn review_small_input_checks() {
    let mut s = strict();
    s.allow_fs_import = false;
    s.insert_asset("glow.png", PNG_1X1.to_vec());
    // Non-finite after narrowing to f32.
    let err = eval_script(&mut s, Dialect::Pipe, "x = box(1,1,1) | mat(\"m\", texture=\"glow.png\", emissive=(1,1,1), emissive_strength=1e100)").unwrap_err();
    assert!(err.contains("emissive_strength"), "{err}");
    // Empty and NUL keys are refused even when such an asset was attached.
    s.insert_asset("", PNG_1X1.to_vec());
    s.insert_asset("a\0b", PNG_1X1.to_vec());
    assert!(s.read_resource_bytes("", 1 << 20).is_err());
    assert!(s.read_resource_bytes("a\0b", 1 << 20).is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "x = box(1,1,1) | mat(\"m\", texture=\"\")").is_err());
    // A boolean center= is only the SVG centering flag; other primitives keep the point check.
    assert!(eval_script(&mut s, Dialect::Pipe, "x = box(1,1,1, center=false)").is_err());
    // The cap + 1 read bound must not overflow.
    let (root, _) = sandbox("cap");
    std::fs::write(root.join("f.bin"), b"abc").expect("write");
    let s = Scene::new();
    assert_eq!(&*s.read_resource_bytes(&quoted(&root.join("f.bin")), usize::MAX).expect("read"), b"abc");
}

/// Five distinct ~14.1 MiB PNG assets: any four fit the 64 MiB scene budget, five do not.
fn budget_scene() -> Scene {
    let mut s = strict();
    s.allow_fs_import = false;
    for i in 0..5u8 {
        s.insert_asset(format!("t{i}.png"), png_rgb(4096, 1150, i));
    }
    s
}

#[test]
fn texture_budget_counts_undo_history_and_checkpoints() {
    let mut s = budget_scene();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1,1,1) | mat(\"a\", texture=\"t0.png\", emissive_texture=\"t1.png\")\n\
         b = box(1,1,1) | mat(\"b\", texture=\"t2.png\")\n\
         checkpoint(\"k\")",
    )
    .expect("three images");
    // Deleting the parts leaves their images in the undo stack and the checkpoint.
    eval_script(&mut s, Dialect::Pipe, "del(\"a\")\ndel(\"b\")").expect("delete");
    assert!(s.get_part("a").is_err() && s.get_part("b").is_err());
    eval_script(&mut s, Dialect::Pipe, "c = box(1,1,1) | mat(\"c\", texture=\"t3.png\")").expect("fourth fits");
    let err = eval_script(&mut s, Dialect::Pipe, "d = box(1,1,1) | mat(\"d\", texture=\"t4.png\")").unwrap_err();
    assert!(err.contains("scene texture budget"), "{err}");
    // Images held by history are reused, not counted twice.
    eval_script(&mut s, Dialect::Pipe, "e = box(1,1,1) | mat(\"e\", texture=\"t0.png\")").expect("reuse from history");
    // t0..t2 in history, t3 on `c`, and `e` shares t0's allocation: still four images.
    assert_eq!(s.retained_textures().len(), 4);
}

#[test]
fn texture_budget_refreshes_after_undo_or_rollback_in_the_same_eval() {
    for restore in ["undo()", "rollback(\"k\")"] {
        let mut s = budget_scene();
        eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1)\ncheckpoint(\"k\")").expect("base");
        // Four images held only by script variables, then the scene is restored: the variables
        // and this evaluation's texture pool are dropped, so a fifth image fits again.
        let script = format!(
            "_x = box(1,1,1) | mat(\"x\", texture=\"t0.png\", emissive_texture=\"t1.png\")\n\
             _y = box(1,1,1) | mat(\"y\", texture=\"t2.png\", emissive_texture=\"t3.png\")\n\
             {restore}\n\
             z = box(1,1,1) | mat(\"z\", texture=\"t4.png\")"
        );
        eval_script(&mut s, Dialect::Pipe, &script).unwrap_or_else(|e| panic!("{restore}: {e}"));
        assert_eq!(s.retained_textures().len(), 1, "{restore}");
        // Without a restore the same five images exceed the budget within one evaluation.
        let mut s = budget_scene();
        let err = eval_script(
            &mut s,
            Dialect::Pipe,
            "_x = box(1,1,1) | mat(\"x\", texture=\"t0.png\", emissive_texture=\"t1.png\")\n\
             _y = box(1,1,1) | mat(\"y\", texture=\"t2.png\", emissive_texture=\"t3.png\")\n\
             z = box(1,1,1) | mat(\"z\", texture=\"t4.png\")",
        )
        .unwrap_err();
        assert!(err.contains("scene texture budget"), "{err}");
    }
}
