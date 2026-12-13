//! Image attachment loading, magic-byte validation, and OpenAI multimodal user-message builder.

use std::io::Read as _;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, bail};
use base64::Engine as _;
use serde_json::{Value, json};

pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_IMAGES_PER_MESSAGE: usize = 6;

fn tool_image_marker() -> &'static str {
    static MARKER: OnceLock<String> = OnceLock::new();
    MARKER.get_or_init(|| {
        let mut bytes = [0u8; 16];
        if getrandom::fill(&mut bytes).is_err() {
            // Mix non-zero runtime entropy if the OS CSPRNG ever fails so the marker is never all-zero.
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let pid = u64::from(std::process::id());
            let addr = (&bytes as *const [u8; 16] as usize) as u64;
            let lo = (nanos as u64) ^ pid.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let hi = ((nanos >> 64) as u64) ^ addr.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            bytes[..8].copy_from_slice(&lo.to_le_bytes());
            bytes[8..].copy_from_slice(&hi.to_le_bytes());
        }
        format!("\n__ENTROPY_IMAGE_{}__:", hex::encode(bytes))
    })
}

fn tool_display_marker() -> &'static str {
    static MARKER: OnceLock<String> = OnceLock::new();
    MARKER.get_or_init(|| {
        let mut bytes = [0u8; 16];
        if getrandom::fill(&mut bytes).is_err() {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let pid = u64::from(std::process::id());
            let addr = (&bytes as *const [u8; 16] as usize) as u64;
            let lo = (nanos as u64) ^ pid.wrapping_mul(0x94D0_49BB_1331_11EB);
            let hi = ((nanos >> 64) as u64) ^ addr.wrapping_mul(0x517C_C1B7_2722_0A95);
            bytes[..8].copy_from_slice(&lo.to_le_bytes());
            bytes[8..].copy_from_slice(&hi.to_le_bytes());
        }
        format!("\n__ENTROPY_DISPLAY_{}__:", hex::encode(bytes))
    })
}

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
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(libc::O_NONBLOCK);
        }
        let file = opts
            .open(path)
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        let meta = file
            .metadata()
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        if !meta.is_file() {
            bail!("{} is not a regular file", path.display());
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd as _;
            let fd = file.as_raw_fd();
            // SAFETY: `fd` is an open descriptor owned by `file`.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags >= 0 && (flags & libc::O_NONBLOCK) != 0 {
                // SAFETY: clearing `O_NONBLOCK` after confirming `file` is a regular file.
                unsafe {
                    let _ = libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK);
                }
            }
        }
        if meta.len() > MAX_IMAGE_BYTES as u64 {
            bail!(
                "{} is too large ({:.1} MiB; max {} MiB)",
                path.display(),
                (meta.len() as f64) / (1024.0 * 1024.0),
                MAX_IMAGE_BYTES / (1024 * 1024)
            );
        }
        let mut bytes = Vec::with_capacity(meta.len().min(MAX_IMAGE_BYTES as u64) as usize);
        file.take(MAX_IMAGE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        if bytes.len() > MAX_IMAGE_BYTES {
            bail!(
                "{} is too large (max {} MiB)",
                path.display(),
                MAX_IMAGE_BYTES / (1024 * 1024)
            );
        }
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

    /// Validates and encodes raw image bytes in memory (PNG, JPEG, WebP, or GIF, up to 10 MiB).
    pub fn from_bytes(name: impl Into<String>, bytes: &[u8]) -> anyhow::Result<Self> {
        let name = name.into();
        if bytes.len() > MAX_IMAGE_BYTES {
            bail!(
                "{name} is too large ({:.1} MiB; max {} MiB)",
                (bytes.len() as f64) / (1024.0 * 1024.0),
                MAX_IMAGE_BYTES / (1024 * 1024)
            );
        }
        let mime = detect_mime(bytes).ok_or_else(|| {
            anyhow::anyhow!("unsupported image format (expected PNG, JPEG, WebP, or GIF): {name}")
        })?;
        Ok(Self {
            name,
            mime: mime.to_string(),
            base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            size_bytes: bytes.len(),
            path: None,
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

/// Returns `true` when `raw_result` carries an encoded multimodal image envelope produced by
/// [`encode_tool_image_result`] (so text offloaders never splice truncation markers into base64).
pub(crate) fn is_encoded_tool_image(raw_result: &str) -> bool {
    let marker = tool_image_marker();
    raw_result
        .split_once(marker)
        .is_some_and(|(_, data_url)| data_url.starts_with("data:image/"))
}

/// Returns the human-readable portion of an encoded tool envelope for UI/observer display:
/// strips raw base64 image payloads and unwraps UI-only display envelopes (e.g. exact-match diffs).
pub(crate) fn redact_tool_image_for_display(raw_result: &str) -> &str {
    let img_marker = tool_image_marker();
    if let Some((header, data_url)) = raw_result.split_once(img_marker)
        && data_url.starts_with("data:image/")
    {
        return header;
    }
    let disp_marker = tool_display_marker();
    if let Some((_, display)) = raw_result.split_once(disp_marker) {
        return display;
    }
    raw_result
}

/// Encodes a tool result that carries a compact `llm_text` (sent to the model) alongside a richer
/// `display_text` (rendered in TUI bubbles/transcripts and stripped on the wire).
pub(crate) fn encode_tool_with_display(llm_text: &str, display_text: &str) -> String {
    let marker = tool_display_marker();
    format!("{llm_text}{marker}{display_text}")
}

/// Splits an optional UI-only display envelope into `(llm_text, Some(display_text))`, or
/// `(raw_result, None)` when no display envelope is attached.
pub(crate) fn split_tool_display(raw_result: &str) -> (&str, Option<&str>) {
    let marker = tool_display_marker();
    match raw_result.split_once(marker) {
        Some((llm, display)) => (llm, Some(display)),
        None => (raw_result, None),
    }
}

/// Encodes an image file read by `read` into a string transport envelope that [`build_tool_message`]
/// expands into a canonical multimodal `role: "tool"` message across all wire adapters.
pub fn encode_tool_image_result(shown: &str, mime: &str, size_bytes: usize, base64: &str) -> String {
    let marker = tool_image_marker();
    format!("[Image: {shown} ({mime}, {size_bytes} bytes)]{marker}data:{mime};base64,{base64}")
}

/// Appends diagnostic or steering notes (e.g. `PostTool` hook output, `post_edit_check`, or
/// doom-loop nudges) to a raw tool result without corrupting encoded image or display envelopes.
pub fn append_tool_result_note(raw_result: &mut String, note: &str) {
    if note.is_empty() {
        return;
    }
    let img_marker = tool_image_marker();
    if let Some(idx) = raw_result.find(img_marker) {
        raw_result.insert_str(idx, note);
        return;
    }
    let disp_marker = tool_display_marker();
    if let Some(idx) = raw_result.find(disp_marker) {
        // Append the note to both the compact LLM payload and the richer UI display payload.
        raw_result.push_str(note);
        raw_result.insert_str(idx, note);
        return;
    }
    raw_result.push_str(note);
}

/// Builds a canonical `role: "tool"` message: plain string for normal text outputs, a multimodal
/// `[text, image_url]` content array for workspace images, or a message with compact `content`
/// plus UI-only `entropy_display` (stripped before sending to any model) when a display envelope
/// is attached.
pub fn build_tool_message(call_id: &str, raw_result: &str) -> Value {
    let img_marker = tool_image_marker();
    if let Some((header, data_url)) = raw_result.split_once(img_marker)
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
    if let Some((llm_text, Some(display_text))) = Some(split_tool_display(raw_result)) {
        return json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": llm_text,
            "entropy_display": display_text,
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

    #[cfg(unix)]
    #[test]
    fn from_path_rejects_fifo_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;

        let dir = std::env::temp_dir().join(format!("entropy-img-fifo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fifo = dir.join("pipe.png");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `cpath` is a valid NUL-terminated path in our temporary test directory.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);

        let err = ImageAttachment::from_path(&fifo).unwrap_err();
        assert!(err.to_string().contains("not a regular file"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
