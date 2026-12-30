//! Image attachment loading, magic-byte validation, automatic resizing, and OpenAI multimodal user-message builder.

use std::io::{Cursor, Read as _};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, bail};
use base64::Engine as _;
use image::ImageDecoder as _;
use serde_json::{Value, json};

pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
/// Maximum raw image input bytes read from disk/clipboard when automatic resizing is enabled
/// (large Retina/5K screenshots are downscaled before enforcing [`MAX_IMAGE_BYTES`] on the output).
pub const MAX_RAW_IMAGE_INPUT_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_IMAGES_PER_MESSAGE: usize = 6;
/// Default maximum long-edge pixel dimension for automatic image downscaling before sending to
/// vision models. Set `image_auto_resize = false` or `image_max_dimension = 0` in config to turn off.
pub const DEFAULT_IMAGE_MAX_DIMENSION: u32 = 2_048;
pub const MIN_IMAGE_MAX_DIMENSION: u32 = 256;
pub const MAX_IMAGE_MAX_DIMENSION: u32 = 16_384;
const MAX_DECODE_IMAGE_EDGE: u32 = 32_768;
const MAX_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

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

/// Result of validating and optionally auto-resizing raw image bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedImage {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub dimensions: Option<(u32, u32)>,
    pub resized_from: Option<(u32, u32)>,
}

/// Validates raw image bytes and, when `max_dimension` is `Some(max_dim)`, downscales images
/// whose long edge exceeds `max_dim` (or whose raw size exceeds [`MAX_IMAGE_BYTES`]) while
/// preserving aspect ratio. Images already within `max_dim` and [`MAX_IMAGE_BYTES`] are returned
/// untouched with zero re-encoding loss.
pub fn maybe_resize_image_bytes(
    name: &str,
    bytes: &[u8],
    max_dimension: Option<u32>,
) -> anyhow::Result<ProcessedImage> {
    let input_cap = if max_dimension.is_some() {
        MAX_RAW_IMAGE_INPUT_BYTES
    } else {
        MAX_IMAGE_BYTES
    };
    if bytes.len() > input_cap {
        bail!(
            "{name} is too large ({:.1} MiB; max {} MiB)",
            (bytes.len() as f64) / (1024.0 * 1024.0),
            input_cap / (1024 * 1024)
        );
    }
    let mime = detect_mime(bytes).ok_or_else(|| {
        anyhow::anyhow!("unsupported image format (expected PNG, JPEG, WebP, or GIF): {name}")
    })?;

    let Some(raw_max_dim) = max_dimension else {
        return Ok(ProcessedImage {
            bytes: bytes.to_vec(),
            mime,
            dimensions: None,
            resized_from: None,
        });
    };
    let max_dim = raw_max_dim.clamp(MIN_IMAGE_MAX_DIMENSION, MAX_IMAGE_MAX_DIMENSION);
    let fmt = match mime {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" => image::ImageFormat::Jpeg,
        "image/webp" => image::ImageFormat::WebP,
        "image/gif" => image::ImageFormat::Gif,
        _ => {
            return Ok(ProcessedImage {
                bytes: bytes.to_vec(),
                mime,
                dimensions: None,
                resized_from: None,
            });
        }
    };

    let mut dim_reader = image::ImageReader::with_format(Cursor::new(bytes), fmt);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODE_IMAGE_EDGE);
    limits.max_image_height = Some(MAX_DECODE_IMAGE_EDGE);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    dim_reader.limits(limits.clone());

    let (orig_w, orig_h) = match dim_reader.into_dimensions() {
        Ok(dims) => dims,
        Err(_) if bytes.len() <= MAX_IMAGE_BYTES => {
            // Preserve compatibility with minimal/exotic headers already within the size cap.
            return Ok(ProcessedImage {
                bytes: bytes.to_vec(),
                mime,
                dimensions: None,
                resized_from: None,
            });
        }
        Err(e) => {
            bail!(
                "{name} exceeds {} MiB and could not be decoded for resizing: {e}",
                MAX_IMAGE_BYTES / (1024 * 1024)
            );
        }
    };

    let needs_resize = orig_w.max(orig_h) > max_dim;
    if !needs_resize && bytes.len() <= MAX_IMAGE_BYTES {
        return Ok(ProcessedImage {
            bytes: bytes.to_vec(),
            mime,
            dimensions: Some((orig_w, orig_h)),
            resized_from: None,
        });
    }

    let mut decode_reader = image::ImageReader::with_format(Cursor::new(bytes), fmt);
    decode_reader.limits(limits);
    let decode_res = decode_reader.into_decoder().and_then(|mut decoder| {
        let orientation = decoder
            .orientation()
            .unwrap_or(image::metadata::Orientation::NoTransforms);
        let mut img = image::DynamicImage::from_decoder(decoder)?;
        img.apply_orientation(orientation);
        Ok(img)
    });
    let decoded = match decode_res {
        Ok(img) => img,
        Err(_) if bytes.len() <= MAX_IMAGE_BYTES => {
            // Preserve compatibility with valid images already under the byte cap when decode
            // hits memory/codec limits (consistent with `into_dimensions()` above).
            return Ok(ProcessedImage {
                bytes: bytes.to_vec(),
                mime,
                dimensions: Some((orig_w, orig_h)),
                resized_from: None,
            });
        }
        Err(e) => {
            bail!("couldn't decode image {name} for resizing: {e}");
        }
    };
    let (orig_w, orig_h) = (decoded.width(), decoded.height());

    let resized = if needs_resize {
        decoded.resize(max_dim, max_dim, image::imageops::FilterType::Lanczos3)
    } else {
        decoded
    };
    let (new_w, new_h) = (resized.width(), resized.height());

    let encode_jpeg = |img: &image::DynamicImage, quality: u8| -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        let rgb = img.to_rgb8();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
        enc.encode_image(&rgb)
            .with_context(|| format!("couldn't encode resized JPEG for {name}"))?;
        Ok(out)
    };
    let encode_png = |img: &image::DynamicImage| -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
            .with_context(|| format!("couldn't encode resized PNG for {name}"))?;
        Ok(out)
    };

    let (out_bytes, out_mime) = if fmt == image::ImageFormat::Jpeg {
        let mut buf = encode_jpeg(&resized, 88)?;
        if buf.len() > MAX_IMAGE_BYTES {
            buf = encode_jpeg(&resized, 75)?;
        }
        (buf, "image/jpeg")
    } else {
        let png_buf = encode_png(&resized)?;
        if png_buf.len() <= MAX_IMAGE_BYTES {
            (png_buf, "image/png")
        } else {
            let mut jpg_buf = encode_jpeg(&resized, 85)?;
            if jpg_buf.len() > MAX_IMAGE_BYTES {
                jpg_buf = encode_jpeg(&resized, 75)?;
            }
            (jpg_buf, "image/jpeg")
        }
    };

    if out_bytes.len() > MAX_IMAGE_BYTES {
        bail!(
            "{name} is still too large after resizing to {new_w}×{new_h} ({:.1} MiB; max {} MiB)",
            (out_bytes.len() as f64) / (1024.0 * 1024.0),
            MAX_IMAGE_BYTES / (1024 * 1024)
        );
    }

    Ok(ProcessedImage {
        bytes: out_bytes,
        mime: out_mime,
        dimensions: Some((new_w, new_h)),
        resized_from: (new_w != orig_w || new_h != orig_h).then_some((orig_w, orig_h)),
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
    pub dimensions: Option<(u32, u32)>,
    pub resized_from: Option<(u32, u32)>,
}

impl ImageAttachment {
    /// Loads and validates an image file from disk (PNG, JPEG, WebP, or GIF), automatically
    /// downscaling to [`DEFAULT_IMAGE_MAX_DIMENSION`] (2048px long edge) when larger.
    pub fn from_path(path: &Path) -> anyhow::Result<Self> {
        Self::from_path_with_max_dim(path, Some(DEFAULT_IMAGE_MAX_DIMENSION))
    }

    /// Loads and validates an image file from disk, optionally downscaling images whose long edge
    /// exceeds `max_dimension` (`None` disables resizing).
    pub fn from_path_with_max_dim(
        path: &Path,
        max_dimension: Option<u32>,
    ) -> anyhow::Result<Self> {
        let input_cap = if max_dimension.is_some() {
            MAX_RAW_IMAGE_INPUT_BYTES
        } else {
            MAX_IMAGE_BYTES
        };
        let file = crate::fs_util::open_regular_file_nonblocking(path, false).map_err(|e| {
            if e.kind() == std::io::ErrorKind::InvalidInput {
                anyhow::anyhow!("{} is {e}", path.display())
            } else {
                anyhow::Error::new(e)
                    .context(format!("couldn't read image {}", path.display()))
            }
        })?;
        let meta = file
            .metadata()
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        if meta.len() > input_cap as u64 {
            bail!(
                "{} is too large ({:.1} MiB; max {} MiB)",
                path.display(),
                (meta.len() as f64) / (1024.0 * 1024.0),
                input_cap / (1024 * 1024)
            );
        }
        let mut bytes = Vec::with_capacity(meta.len().min(input_cap as u64) as usize);
        file.take(input_cap as u64 + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("couldn't read image {}", path.display()))?;
        if bytes.len() > input_cap {
            bail!(
                "{} is too large (max {} MiB)",
                path.display(),
                input_cap / (1024 * 1024)
            );
        }
        let display_name = path.display().to_string();
        let processed = maybe_resize_image_bytes(&display_name, &bytes, max_dimension)?;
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
            mime: processed.mime.to_string(),
            base64: base64::engine::general_purpose::STANDARD.encode(&processed.bytes),
            size_bytes: processed.bytes.len(),
            path: Some(canonical),
            dimensions: processed.dimensions,
            resized_from: processed.resized_from,
        })
    }

    /// Validates and encodes raw image bytes in memory (PNG, JPEG, WebP, or GIF), automatically
    /// downscaling to [`DEFAULT_IMAGE_MAX_DIMENSION`] (2048px long edge) when larger.
    pub fn from_bytes(name: impl Into<String>, bytes: &[u8]) -> anyhow::Result<Self> {
        Self::from_bytes_with_max_dim(name, bytes, Some(DEFAULT_IMAGE_MAX_DIMENSION))
    }

    /// Validates and encodes raw image bytes in memory, optionally downscaling images whose long
    /// edge exceeds `max_dimension` (`None` disables resizing).
    pub fn from_bytes_with_max_dim(
        name: impl Into<String>,
        bytes: &[u8],
        max_dimension: Option<u32>,
    ) -> anyhow::Result<Self> {
        let name = name.into();
        let processed = maybe_resize_image_bytes(&name, bytes, max_dimension)?;
        Ok(Self {
            name,
            mime: processed.mime.to_string(),
            base64: base64::engine::general_purpose::STANDARD.encode(&processed.bytes),
            size_bytes: processed.bytes.len(),
            path: None,
            dimensions: processed.dimensions,
            resized_from: processed.resized_from,
        })
    }

    /// Human-readable size and optional resize detail for UI notices.
    pub fn summary_detail(&self) -> String {
        let kb = self.size_bytes.div_ceil(1024);
        match (self.resized_from, self.dimensions) {
            (Some((ow, oh)), Some((nw, nh))) => format!("{kb} KB, resized {ow}×{oh} → {nw}×{nh}"),
            _ => format!("{kb} KB"),
        }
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

/// Returns the model-visible text portion of a raw tool result (before any image or UI display
/// envelope), i.e. what a `post-tool` `rewrite` hook receives.
pub fn tool_result_text(raw_result: &str) -> &str {
    if let Some((header, _)) = raw_result.split_once(tool_image_marker()) {
        return header;
    }
    split_tool_display(raw_result).0
}

/// Replaces the model-visible text of a raw tool result with `text` (from a `post-tool`
/// `rewrite` hook). An encoded image payload is preserved after the new text; a UI display
/// envelope is dropped so the TUI shows the same rewritten (e.g. redacted) text as the model.
pub fn replace_tool_result_text(raw_result: &mut String, text: &str) {
    let img_marker = tool_image_marker();
    if let Some(idx) = raw_result.find(img_marker) {
        raw_result.replace_range(..idx, text);
        return;
    }
    *raw_result = text.to_string();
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
        // Notes appended by `append_tool_result_note` (e.g. the `[ctx: … (59%) …]` meter) land
        // after the header line, so only parse the first line.
        let name = header
            .lines()
            .next()
            .unwrap_or("")
            .strip_prefix("[Image: ")
            // File names may contain ` (`, e.g. `Screenshot (2).png`, so split at the last one.
            .map(|rest| rest.rsplit_once(" (").map_or(rest, |(name, _)| name))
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
    fn replace_tool_result_text_keeps_images_and_drops_display_envelope() {
        let mut raw = encode_tool_image_result("a.png", "image/png", 4, "AAAA");
        assert_eq!(
            tool_result_text(&raw),
            "[Image: a.png (image/png, 4 bytes)]"
        );
        replace_tool_result_text(&mut raw, "[redacted header]");
        let msg = build_tool_message("c", &raw);
        assert_eq!(msg["content"][0]["text"], "[redacted header]");
        assert!(
            msg["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png")
        );

        let mut plain = format!("secret llm text{}secret display", tool_display_marker());
        assert_eq!(tool_result_text(&plain), "secret llm text");
        replace_tool_result_text(&mut plain, "clean");
        let msg = build_tool_message("c", &plain);
        assert_eq!(msg["content"], "clean");
        assert!(msg.get("entropy_display").is_none());
    }

    #[test]
    fn tool_image_name_ignores_notes_appended_before_the_image_marker() {
        let mut raw = encode_tool_image_result("Screenshot (2).png", "image/png", 1234, "AAAA");
        append_tool_result_note(&mut raw, "\n[ctx: 14.2k/24.0k (59%) · 42s]");
        let msg = build_tool_message("call_1", &raw);
        assert_eq!(msg["content"][1]["entropy_image_name"], "Screenshot (2).png");
        assert!(msg["content"][0]["text"].as_str().unwrap().contains("[ctx: 14.2k"));
    }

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

    #[test]
    fn auto_resizes_oversized_png_to_2048_long_edge_and_can_be_disabled() {
        let img = image::RgbaImage::from_fn(3_000, 1_500, |x, y| {
            image::Rgba([(x % 256) as u8, (y % 256) as u8, 128, 255])
        });
        let mut raw_png = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut raw_png), image::ImageFormat::Png)
            .unwrap();

        // Default (2048px long edge) downscales preserving 2:1 aspect ratio -> 2048x1024.
        let resized = ImageAttachment::from_bytes("screen.png", &raw_png).unwrap();
        assert_eq!(resized.mime, "image/png");
        assert_eq!(resized.dimensions, Some((2_048, 1_024)));
        assert_eq!(resized.resized_from, Some((3_000, 1_500)));
        assert!(resized.summary_detail().contains("3000×1500 → 2048×1024"));

        // Disabled (`None`) keeps exact original bytes unmodified.
        let untouched = ImageAttachment::from_bytes_with_max_dim("screen.png", &raw_png, None).unwrap();
        assert_eq!(untouched.size_bytes, raw_png.len());
        assert_eq!(untouched.resized_from, None);

        // Already-small image stays completely untouched (zero re-encoding).
        let small = image::RgbaImage::from_pixel(64, 32, image::Rgba([10, 20, 30, 255]));
        let mut small_png = Vec::new();
        image::DynamicImage::ImageRgba8(small)
            .write_to(&mut Cursor::new(&mut small_png), image::ImageFormat::Png)
            .unwrap();
        let kept = ImageAttachment::from_bytes("small.png", &small_png).unwrap();
        assert_eq!(kept.size_bytes, small_png.len());
        assert_eq!(kept.dimensions, Some((64, 32)));
        assert_eq!(kept.resized_from, None);
    }

    #[test]
    fn auto_resize_applies_exif_orientation_before_resizing() {
        // Encode a landscape 3000x1500 JPEG and inject a minimal APP1 EXIF segment with
        // Orientation = 6 (90 deg CW -> upright portrait 1500x3000).
        let img = image::RgbImage::from_pixel(3_000, 1_500, image::Rgb([40, 120, 200]));
        let mut raw_jpg = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut raw_jpg, 60);
        enc.encode_image(&img).unwrap();
        assert_eq!(&raw_jpg[..2], &[0xFF, 0xD8]);

        // Minimal little-endian TIFF header + IFD0 with 1 entry (Orientation tag 0x0112 = 6).
        let mut exif_payload: Vec<u8> = Vec::new();
        exif_payload.extend_from_slice(b"Exif\0\0");
        exif_payload.extend_from_slice(b"II"); // little-endian
        exif_payload.extend_from_slice(&42u16.to_le_bytes());
        exif_payload.extend_from_slice(&8u32.to_le_bytes()); // offset to IFD0
        exif_payload.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
        exif_payload.extend_from_slice(&0x0112u16.to_le_bytes()); // tag: Orientation
        exif_payload.extend_from_slice(&3u16.to_le_bytes()); // type: SHORT
        exif_payload.extend_from_slice(&1u32.to_le_bytes()); // count: 1
        exif_payload.extend_from_slice(&6u16.to_le_bytes()); // value: 6 (Rotate 90 CW)
        exif_payload.extend_from_slice(&0u16.to_le_bytes()); // padding
        exif_payload.extend_from_slice(&0u32.to_le_bytes()); // next IFD offset

        let app1_len = (exif_payload.len() + 2) as u16;
        let mut oriented_jpg = Vec::with_capacity(raw_jpg.len() + exif_payload.len() + 4);
        oriented_jpg.extend_from_slice(&raw_jpg[..2]);
        oriented_jpg.extend_from_slice(&[0xFF, 0xE1]);
        oriented_jpg.extend_from_slice(&app1_len.to_be_bytes());
        oriented_jpg.extend_from_slice(&exif_payload);
        oriented_jpg.extend_from_slice(&raw_jpg[2..]);

        let resized = ImageAttachment::from_bytes("portrait.jpg", &oriented_jpg).unwrap();
        assert_eq!(resized.mime, "image/jpeg");
        assert_eq!(resized.resized_from, Some((1_500, 3_000)));
        assert_eq!(resized.dimensions, Some((1_024, 2_048)));
    }
}
