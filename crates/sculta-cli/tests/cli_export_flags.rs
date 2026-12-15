//! `--pivot` / `--smooth` export defaults on `sculta eval`.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn run_sculta(args: &[&str], stdin_data: &str) -> (i32, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta binary");
    // On a usage error sculta exits before it reads the script, and the write then meets a closed pipe.
    if let Err(e) = child.stdin.as_mut().expect("test setup").write_all(stdin_data.as_bytes()) {
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
    }
    let out = child.wait_with_output().expect("test setup");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn tmp_glb(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sculta_cli_flags_{tag}_{}.glb", std::process::id()))
}

fn glb_json(path: &PathBuf) -> serde_json::Value {
    let glb = std::fs::read(path).expect("test setup");
    let _ = std::fs::remove_file(path);
    let len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + len]).expect("test setup")
}

#[test]
fn pivot_flag_sets_the_default_and_scripts_can_override_it() {
    let out = tmp_glb("base");
    let (code, err) = run_sculta(
        &["eval", "--strict", "--scene", "--pivot", "base", "--smooth", "35", "--out", out.to_str().unwrap(), "-"],
        "crate = box(2, 2, 1) | move(0, 0, 3)\n",
    );
    assert_eq!(code, 0, "{err}");
    let json = glb_json(&out);
    assert_eq!(json["nodes"][0]["translation"], serde_json::json!([0.0, 2.5, 0.0]));
    assert_eq!(json["nodes"][0]["extras"]["sculta"]["pivot"], "base");
    assert_eq!(json["asset"]["extras"]["sculta_version"], env!("CARGO_PKG_VERSION"));

    let out = tmp_glb("override");
    let (code, err) = run_sculta(
        &["eval", "--scene", "--pivot", "base", "--out", out.to_str().unwrap(), "-"],
        "pivot(\"origin\")\ncrate = box(2, 2, 1) | move(0, 0, 3)\n",
    );
    assert_eq!(code, 0, "{err}");
    assert!(glb_json(&out)["nodes"][0].get("translation").is_none(), "script pivot(\"origin\") wins over --pivot");
}

#[test]
fn invalid_export_flag_values_exit_2() {
    for args in [
        &["eval", "--pivot", "sideways", "-"][..],
        &["eval", "--pivot"][..],
        &["eval", "--smooth", "-5", "-"][..],
        &["eval", "--smooth", "soft", "-"][..],
    ] {
        let (code, err) = run_sculta(args, "a = box(1, 1, 1)\n");
        assert_eq!(code, 2, "{args:?} should be a usage error: {err}");
    }
}

#[test]
fn issue_393_eval_accepts_repeated_and_comma_separated_out_flags() {
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let out_glb = dir.join(format!("sculta_multi_out_{pid}.glb"));
    let out_stl = dir.join(format!("sculta_multi_out_{pid}.stl"));
    let out_obj = dir.join(format!("sculta_multi_out_{pid}.obj"));
    let comma_arg = format!("{},{},{}", out_glb.display(), out_stl.display(), out_obj.display());

    // Repeated --out
    let (code, err) = run_sculta(
        &[
            "eval",
            "--strict",
            "--out",
            out_glb.to_str().unwrap(),
            "--out",
            out_stl.to_str().unwrap(),
            "--out",
            out_obj.to_str().unwrap(),
            "-",
        ],
        "b = box(1, 1, 1)\n",
    );
    assert_eq!(code, 0, "{err}");
    assert!(out_glb.exists() && out_stl.exists() && out_obj.exists());
    for p in [&out_glb, &out_stl, &out_obj] {
        let _ = std::fs::remove_file(p);
    }

    // Comma-separated --out
    let (code, err) = run_sculta(&["eval", "--strict", "--out", &comma_arg, "-"], "b = box(1, 1, 1)\n");
    assert_eq!(code, 0, "{err}");
    assert!(out_glb.exists() && out_stl.exists() && out_obj.exists());
    for p in [&out_glb, &out_stl, &out_obj] {
        let _ = std::fs::remove_file(p);
    }

    // Empty entry in --out list exits with code 2.
    let (code, _) = run_sculta(&["eval", "--out", "a.glb,", "-"], "b = box(1, 1, 1)\n");
    assert_eq!(code, 2);
}

#[test]
fn json_output_says_when_only_the_last_part_was_written() {
    let export_json = |cmd: &str, extra: &[&str], tag: &str| {
        let out = tmp_glb(tag);
        let mut args = vec![cmd, "--json", "--out", out.to_str().unwrap()];
        args.extend_from_slice(extra);
        args.push("-");
        let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sculta binary");
        child
            .stdin
            .as_mut()
            .expect("test setup")
            .write_all(b"a = box(1,1,1)\nb = box(1,1,1, at=(3,0,0))\n")
            .expect("test setup");
        let res = child.wait_with_output().expect("test setup");
        let _ = std::fs::remove_file(&out);
        assert_eq!(res.status.code(), Some(0));
        let json: serde_json::Value = serde_json::from_slice(&res.stdout).expect("one JSON object");
        json
    };
    for cmd in ["eval", "lint"] {
        let json = export_json(cmd, &[], "last_part");
        let warnings = json["warnings"].as_array().expect("warnings array");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].as_str().unwrap().contains("only the last part ('b')"));
        let scene = export_json(cmd, &["--scene"], "whole_scene");
        assert!(scene["warnings"].is_null() || scene["warnings"] == serde_json::json!([]));
    }
}

#[test]
fn unsupported_later_format_preserves_existing_output() {
    let saved = tmp_glb("preserved");
    let bad = saved.with_extension("fbx");
    std::fs::write(&saved, b"previous export").expect("write fixture");
    for mode in ["--strict", "--scene"] {
        let paths = format!("{},{}", saved.display(), bad.display());
        let (code, err) = run_sculta(&["eval", mode, "-o", &paths], "p = box(1,1,1)\n");
        assert_eq!(code, 1, "{err}");
        assert!(err.contains(&bad.display().to_string()) && err.contains("export .glb"), "{err}");
        assert_eq!(std::fs::read(&saved).expect("read fixture"), b"previous export");
        assert!(!bad.exists());
    }
    std::fs::remove_file(saved).expect("remove fixture");
}

#[test]
fn eval_supports_camera_flag_with_fast_and_studio_quality() {
    let dir = std::env::temp_dir().join(format!("sculta_eval_camera_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test dir");

    let cam_path = dir.join("cam.json");
    std::fs::write(
        &cam_path,
        r#"{
            "eye": [3.0, -4.0, 2.4],
            "target": [0.0, 0.0, 0.5],
            "up": [0.0, 0.0, 1.0],
            "width": 160,
            "height": 96,
            "fov_y_degrees": 42.0
        }"#,
    )
    .expect("write camera json");

    let script = r#"
        floor = box(4, 4, 0.2, z0=0) | mat("floor", color=(0.8, 0.8, 0.8), roughness=0.9)
        ball = sphere(0.65, at=(0, 0, 0.85)) | smooth(60) | mat("gold", color=(0.92, 0.78, 0.45), metallic=1.0, roughness=0.1)
    "#;
    let cam = cam_path.to_str().unwrap();

    // 1. `sculta eval --camera --render` matches `sculta render --camera --out` in both fast and studio modes.
    for quality in ["fast", "studio"] {
        let eval_png = dir.join(format!("eval_{quality}.png"));
        let eval_glb = dir.join(format!("eval_{quality}.glb"));
        let render_png = dir.join(format!("render_{quality}.png"));

        let (code, err) = run_sculta(
            &[
                "eval",
                "--scene",
                "--camera",
                cam,
                "--quality",
                quality,
                "--out",
                eval_glb.to_str().unwrap(),
                "--render",
                eval_png.to_str().unwrap(),
                "-",
            ],
            script,
        );
        assert_eq!(code, 0, "eval {quality}: {err}");
        assert!(eval_glb.exists(), "GLB export should succeed alongside --camera --render");

        let (code_r, err_r) = run_sculta(
            &[
                "render",
                "--scene",
                "--camera",
                cam,
                "--quality",
                quality,
                "--out",
                render_png.to_str().unwrap(),
                "-",
            ],
            script,
        );
        assert_eq!(code_r, 0, "render {quality}: {err_r}");

        let eval_bytes = std::fs::read(&eval_png).expect("read eval png");
        let render_bytes = std::fs::read(&render_png).expect("read render png");
        assert_eq!(&eval_bytes[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&eval_bytes[16..20], &160u32.to_be_bytes());
        assert_eq!(&eval_bytes[20..24], &96u32.to_be_bytes());
        assert_eq!(eval_bytes, render_bytes, "eval --camera must match render --camera ({quality})");
    }

    let fast_bytes = std::fs::read(dir.join("eval_fast.png")).unwrap();
    let studio_bytes = std::fs::read(dir.join("eval_studio.png")).unwrap();
    assert_ne!(fast_bytes, studio_bytes, "studio quality must differ from fast quality");

    // 2. `sculta eval --camera --out preview.png` also works when PNG is passed via --out.
    let out_png = dir.join("eval_out.png");
    let (code, err) = run_sculta(
        &[
            "eval",
            "--scene",
            "--camera",
            cam,
            "--quality",
            "studio",
            "--out",
            out_png.to_str().unwrap(),
            "-",
        ],
        script,
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(std::fs::read(&out_png).unwrap(), studio_bytes);

    // 3. Usage errors: missing file, or combining --camera with --size/--view, exit 2.
    let unused_png = dir.join("unused.png");
    let unused = unused_png.to_str().unwrap();
    for args in [
        &["eval", "--camera", "--render", unused, "-"][..],
        &["eval", "--camera", cam, "--size", "128", "--render", unused, "-"][..],
        &["eval", "--camera", cam, "--view", "iso", "--render", unused, "-"][..],
    ] {
        let (code, err) = run_sculta(args, script);
        assert_eq!(code, 2, "{args:?} should exit 2: {err}");
        assert!(!unused_png.exists());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn camera_file_limit_non_regular_malformed_and_extreme_projection_preserve_existing_outputs() {
    let dir = std::env::temp_dir().join(format!("sculta_camera_hardening_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test dir");

    let script = "p = box(1, 1, 1)\n";
    let prev_glb = dir.join("prev.glb");
    let prev_svg = dir.join("prev.svg");
    let prev_png = dir.join("prev.png");
    let glb_sentinel = b"PREVIOUS_GLB_CONTENT";
    let svg_sentinel = b"<svg>PREVIOUS_SVG_CONTENT</svg>";
    let png_sentinel = b"PREVIOUS_PNG_CONTENT";
    std::fs::write(&prev_glb, glb_sentinel).expect("write glb sentinel");
    std::fs::write(&prev_svg, svg_sentinel).expect("write svg sentinel");
    std::fs::write(&prev_png, png_sentinel).expect("write png sentinel");

    // 1. Oversized (> 64 KiB) valid JSON camera file must be rejected without touching outputs.
    let huge_cam = dir.join("oversized.json");
    let mut padded = vec![b' '; 65 * 1024];
    padded.extend_from_slice(
        br#"{"eye":[0,-3,0],"target":[0,0,0],"up":[0,0,1],"width":64,"height":64,"ortho_height":2}"#,
    );
    std::fs::write(&huge_cam, &padded).expect("write oversized camera");

    // 2. Malformed JSON camera file.
    let malformed_cam = dir.join("malformed.json");
    std::fs::write(&malformed_cam, "{").expect("write malformed camera");

    // 3. Extreme near-zero ortho_height and fov_y_degrees (1e-13).
    let tiny_ortho_cam = dir.join("tiny_ortho.json");
    std::fs::write(
        &tiny_ortho_cam,
        r#"{"eye":[0,-3,0],"target":[0,0,0],"up":[0,0,1],"width":64,"height":64,"ortho_height":1e-13}"#,
    )
    .expect("write tiny ortho camera");
    let tiny_fov_cam = dir.join("tiny_fov.json");
    std::fs::write(
        &tiny_fov_cam,
        r#"{"eye":[0,-3,0],"target":[0,0,0],"up":[0,0,1],"width":64,"height":64,"fov_y_degrees":1e-13}"#,
    )
    .expect("write tiny fov camera");

    // 4. Non-regular path (directory) and missing path.
    let dir_cam = dir.join("cam_dir");
    std::fs::create_dir_all(&dir_cam).expect("create dir camera");
    let missing_cam = dir.join("missing.json");

    for (label, cam_file) in [
        ("oversized", &huge_cam),
        ("malformed", &malformed_cam),
        ("tiny_ortho", &tiny_ortho_cam),
        ("tiny_fov", &tiny_fov_cam),
        ("directory", &dir_cam),
        ("missing", &missing_cam),
    ] {
        let cam_str = cam_file.to_str().unwrap();

        // Explicit --camera must still be validated before replacing GLB-only or SVG-only outputs.
        let (code_glb, err_glb) = run_sculta(
            &["eval", "--camera", cam_str, "--out", prev_glb.to_str().unwrap(), "-"],
            script,
        );
        assert_eq!(code_glb, 1, "eval glb-only {label} should exit 1: {err_glb}");
        assert_eq!(
            std::fs::read(&prev_glb).unwrap(),
            glb_sentinel,
            "eval glb-only {label} must preserve existing GLB"
        );

        let (code_svg, err_svg) = run_sculta(
            &["eval", "--camera", cam_str, "--draw", prev_svg.to_str().unwrap(), "-"],
            script,
        );
        assert_eq!(code_svg, 1, "eval svg-only {label} should exit 1: {err_svg}");
        assert_eq!(
            std::fs::read(&prev_svg).unwrap(),
            svg_sentinel,
            "eval svg-only {label} must preserve existing SVG"
        );

        for quality in ["fast", "studio"] {
            // `eval --out prev.glb --render prev.png --camera <bad>` must fail BEFORE replacing prev.glb or prev.png.
            let (code, err) = run_sculta(
                &[
                    "eval",
                    "--out",
                    prev_glb.to_str().unwrap(),
                    "--render",
                    prev_png.to_str().unwrap(),
                    "--camera",
                    cam_str,
                    "--quality",
                    quality,
                    "-",
                ],
                script,
            );
            assert_eq!(code, 1, "eval {label} {quality} should exit 1: {err}");
            assert_eq!(
                std::fs::read(&prev_glb).unwrap(),
                glb_sentinel,
                "eval {label} {quality} must preserve existing GLB"
            );
            assert_eq!(
                std::fs::read(&prev_png).unwrap(),
                png_sentinel,
                "eval {label} {quality} must preserve existing PNG"
            );

            // `render --out prev.png --camera <bad>` must also fail and preserve prev.png.
            let (code_r, err_r) = run_sculta(
                &[
                    "render",
                    "--out",
                    prev_png.to_str().unwrap(),
                    "--camera",
                    cam_str,
                    "--quality",
                    quality,
                    "-",
                ],
                script,
            );
            assert_eq!(code_r, 1, "render {label} {quality} should exit 1: {err_r}");
            assert_eq!(
                std::fs::read(&prev_png).unwrap(),
                png_sentinel,
                "render {label} {quality} must preserve existing PNG"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
