use sculta_core::render::{render_camera_png_bytes_with_quality, Camera, RenderQuality};
use sculta_core::{Scene, SceneError};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

/// Maximum accepted `--camera` JSON file size (64 KiB).
pub const MAX_CAMERA_FILE_BYTES: usize = 64 * 1024;

/// Open, bound-check, parse, and validate a `--camera` JSON file without reading unbounded data.
pub fn load(path: &Path) -> Result<Camera, SceneError> {
    // Reject non-regular files (such as FIFOs or device nodes) before open() can block.
    let pre_meta = fs::metadata(path)
        .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", path.display())))?;
    if !pre_meta.is_file() {
        return Err(SceneError::OpFailed(format!(
            "camera {}: expected a regular file",
            path.display()
        )));
    }
    if pre_meta.len() > MAX_CAMERA_FILE_BYTES as u64 {
        return Err(SceneError::OpFailed(format!(
            "camera {}: file size {} exceeds {MAX_CAMERA_FILE_BYTES}-byte limit",
            path.display(),
            pre_meta.len()
        )));
    }
    let file = File::open(path)
        .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| SceneError::OpFailed(format!("stat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(SceneError::OpFailed(format!(
            "camera {}: expected a regular file",
            path.display()
        )));
    }
    if meta.len() > MAX_CAMERA_FILE_BYTES as u64 {
        return Err(SceneError::OpFailed(format!(
            "camera {}: file size {} exceeds {MAX_CAMERA_FILE_BYTES}-byte limit",
            path.display(),
            meta.len()
        )));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_CAMERA_FILE_BYTES));
    file.take(MAX_CAMERA_FILE_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", path.display())))?;
    if buf.len() > MAX_CAMERA_FILE_BYTES {
        return Err(SceneError::OpFailed(format!(
            "camera {}: file exceeds {MAX_CAMERA_FILE_BYTES}-byte limit",
            path.display()
        )));
    }
    let camera: Camera = serde_json::from_slice(&buf)
        .map_err(|e| SceneError::OpFailed(format!("camera {}: {e}", path.display())))?;
    camera
        .validate()
        .map_err(|e| SceneError::OpFailed(format!("camera {}: {e}", path.display())))?;
    Ok(camera)
}

pub fn render(
    scene: &Scene,
    all: bool,
    camera: &Camera,
    png: &Path,
    quality: RenderQuality,
) -> Result<(), SceneError> {
    let mesh = if all {
        scene.merged_scene_mesh()?
    } else {
        scene.merged_mesh(None)?
    };
    let image = render_camera_png_bytes_with_quality(&mesh, camera, quality)
        .map_err(SceneError::OpFailed)?;
    fs::write(png, image).map_err(|e| SceneError::OpFailed(format!("write {}: {e}", png.display())))
}
