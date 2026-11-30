//! Image attachment loading, magic-byte validation, and OpenAI multimodal user-message builder.

use std::path::Path;

use anyhow::{Context, bail};
use base64::Engine as _;
use serde_json::{Value, json};

pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_IMAGES_PER_MESSAGE: usize = 6;
const TOOL_IMAGE_MARKER: &str = "\n__ENTROPY_IMAGE_DATA_URL__:";

/// A validated image attachment ready to encode into an OpenAI multimodal `image_url` part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageAttachment {
    pub name: String,
    pub mime: String,
    pub base64: String,
    pub size_bytes: usize,
    pub path: Option<String>,
}

impl ImageAttachment {
    /// Loads and validates an image file from disk (PNG, JPEG, WebP, or GIF, up to 10 MiB).
    pub fn from_path(path: &Path) -> anyhow::Result<Self> {
        let meta = std::fs::metadata(path)
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        if !meta.is_file() {
            bail!("{} is not a regular file", path.display());
        }
        if meta.len() as usize > MAX_IMAGE_BYTES {
            bail!(
                "{} is too large ({:.1} MiB; max {} MiB)",
                path.display(),
                (meta.len() as f64) / (1024.0 * 1024.0),
                MAX_IMAGE_BYTES / (1024 * 1024)
            );
        }
        let bytes = std::fs::read(path)
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        let mime = detect_mime(&bytes)
            .ok_or_else(|| anyhow::anyhow!("unsupported image format (expected PNG, JPEG, WebP, or GIF): {}", path.display()))?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        let canonical = std::fs::canonicalize(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .display()
            .to_string();
        Ok(Self {
            name,
            mime: mime.to_string(),
            base64: base64::engine::general_purpose::STANDARD.encode(&bytes),
            size_bytes: bytes.len(),
            path: Some(canonical),
        })
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.base64)
    }
}

/// Detects supported image MIME types from magic bytes.
pub fn detect_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        Some("image/png")
    } else if bytes.len() >= 3 && bytes[..3] == [0xFF, 0xD8, 0xFF] {
        Some("image/jpeg")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        Some("image/gif")
    } else {
        None
    }
}

/// Builds an OpenAI-format user message: plain string when text-only, or multimodal content array
/// with `image_url` data URIs when images are attached.
pub fn build_user_message(text: &str, images: &[ImageAttachment], meta_note: Option<&str>) -> Value {
    if images.is_empty() {
        return json!({ "role": "user", "content": text });
    }
    let mut parts: Vec<Value> = Vec::with_capacity(images.len() + 2);
    if !text.is_empty() {
        parts.push(json!({ "type": "text", "text": text }));
    }
    if let Some(note) = meta_note.filter(|s| !s.is_empty()) {
        parts.push(json!({
            "type": "text",
            "text": note,
            "entropy_meta": true,
        }));
    }
    for img in images {
        parts.push(json!({
            "type": "image_url",
            "image_url": { "url": img.data_url() },
            "entropy_image_name": img.name,
        }));
    }
    json!({ "role": "user", "content": parts })
}

/// Encodes an image file read by `read` into a string transport envelope that [`build_tool_message`]
/// expands into a canonical multimodal `role: "tool"` message across all wire adapters.
pub fn encode_tool_image_result(shown: &str, mime: &str, size_bytes: usize, base64: &str) -> String {
    format!("[Image: {shown} ({mime}, {size_bytes} bytes)]{TOOL_IMAGE_MARKER}data:{mime};base64,{base64}")
}

/// Builds a canonical `role: "tool"` message: plain string for normal text outputs, or a multimodal
/// `[text, image_url]` content array when `raw_result` carries an image read from the workspace.
pub fn build_tool_message(call_id: &str, raw_result: &str) -> Value {
    if let Some((header, data_url)) = raw_result.split_once(TOOL_IMAGE_MARKER)
        && data_url.starts_with("data:image/")
    {
        let name = header
            .strip_prefix("[Image: ")
            .and_then(|rest| rest.split(" (").next())
            .unwrap_or("image");
        return json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": [
                { "type": "text", "text": header },
                {
                    "type": "image_url",
                    "image_url": { "url": data_url },
                    "entropy_image_name": name,
                }
            ]
        });
    }
    json!({
        "role": "tool",
        "tool_call_id": call_id,
        "content": raw_result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_png_and_builds_multimodal_user_message() {
        let dir = std::env::temp_dir().join(format!("entropy-img-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tiny.png");
        std::fs::write(&path, [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0]).unwrap();

        let att = ImageAttachment::from_path(&path).unwrap();
        assert_eq!(att.mime, "image/png");
        assert_eq!(att.name, "tiny.png");

        let msg = build_user_message("check this", &[att], Some("[Attached: tiny.png]"));
        let parts = msg["content"].as_array().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[1]["entropy_meta"], true);
        assert!(parts[2]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));

        let cleaned = crate::context::for_model(&msg);
        assert!(cleaned["content"][1].get("entropy_meta").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
