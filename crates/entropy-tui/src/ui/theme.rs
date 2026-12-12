//! Adaptive TUI color palette supporting dark truecolor, light truecolor, ANSI-16, and `NO_COLOR`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use ratatui::style::Color;

/// Semantic palette used across all Entropy TUI views, overlays, and syntax highlighting.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub accent: Color,
    pub accent_alt: Color,
    pub branch: Color,
    pub muted: Color,
    pub border_subtle: Color,
    pub border_focus: Color,
    pub ok: Color,
    pub warn: Color,
    pub err: Color,
    pub code_fg: Color,
    /// Primary readable foreground on default terminal canvas (`Color::Reset` adapts to light/dark).
    pub text_fg: Color,
    /// Foreground inside elevated dark/light cards and modals.
    pub surface_fg: Color,
    pub user_fg: Color,
    pub user_bg: Color,
    pub user_border: Color,
    pub surface_bg: Color,
    pub tool_border: Color,
    pub sel_bg: Color,
    pub key_bg: Color,
    pub code_bg: Color,
    pub diff_add_bg: Color,
    pub diff_del_bg: Color,
    pub err_bg: Color,
    pub badge_fg: Color,
    // Syntax highlight tokens
    pub syn_plain: Color,
    pub syn_kw: Color,
    pub syn_type: Color,
    pub syn_str: Color,
    pub syn_num: Color,
    pub syn_comment: Color,
    pub syn_macro: Color,
    pub syn_del: Color,
}

impl Theme {
    pub const fn dark_truecolor() -> Self {
        Self {
            accent: Color::Rgb(86, 196, 190),
            accent_alt: Color::Rgb(126, 174, 242),
            branch: Color::Rgb(179, 146, 240),
            muted: Color::Rgb(136, 146, 162),
            border_subtle: Color::Rgb(62, 70, 84),
            border_focus: Color::Rgb(86, 142, 158),
            ok: Color::Rgb(102, 198, 144),
            warn: Color::Rgb(226, 178, 84),
            err: Color::Rgb(235, 118, 112),
            code_fg: Color::Rgb(240, 208, 140),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(228, 233, 242),
            user_fg: Color::Rgb(234, 244, 248),
            user_bg: Color::Rgb(22, 42, 52),
            user_border: Color::Rgb(64, 152, 168),
            surface_bg: Color::Rgb(24, 28, 36),
            tool_border: Color::Rgb(58, 68, 84),
            sel_bg: Color::Rgb(30, 52, 66),
            key_bg: Color::Rgb(34, 40, 52),
            code_bg: Color::Rgb(17, 20, 26),
            diff_add_bg: Color::Rgb(20, 46, 32),
            diff_del_bg: Color::Rgb(56, 23, 27),
            err_bg: Color::Rgb(46, 21, 24),
            badge_fg: Color::Rgb(14, 18, 24),
            syn_plain: Color::Rgb(218, 224, 234),
            syn_kw: Color::Rgb(198, 134, 245),
            syn_type: Color::Rgb(110, 206, 214),
            syn_str: Color::Rgb(146, 214, 152),
            syn_num: Color::Rgb(242, 184, 114),
            syn_comment: Color::Rgb(110, 120, 136),
            syn_macro: Color::Rgb(122, 178, 255),
            syn_del: Color::Rgb(240, 113, 103),
        }
    }

    pub const fn light_truecolor() -> Self {
        Self {
            accent: Color::Rgb(15, 118, 110),
            accent_alt: Color::Rgb(29, 78, 216),
            branch: Color::Rgb(109, 40, 217),
            muted: Color::Rgb(100, 116, 139),
            border_subtle: Color::Rgb(203, 213, 225),
            border_focus: Color::Rgb(15, 118, 110),
            ok: Color::Rgb(21, 128, 61),
            warn: Color::Rgb(161, 98, 7),
            err: Color::Rgb(185, 28, 28),
            code_fg: Color::Rgb(146, 64, 14),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(30, 41, 59),
            user_fg: Color::Rgb(15, 23, 42),
            user_bg: Color::Rgb(232, 244, 248),
            user_border: Color::Rgb(15, 118, 110),
            surface_bg: Color::Rgb(244, 246, 250),
            tool_border: Color::Rgb(186, 198, 214),
            sel_bg: Color::Rgb(219, 234, 254),
            key_bg: Color::Rgb(226, 232, 240),
            code_bg: Color::Rgb(236, 240, 246),
            diff_add_bg: Color::Rgb(220, 252, 231),
            diff_del_bg: Color::Rgb(254, 226, 226),
            err_bg: Color::Rgb(254, 226, 226),
            badge_fg: Color::Rgb(255, 255, 255),
            syn_plain: Color::Rgb(30, 41, 59),
            syn_kw: Color::Rgb(126, 34, 206),
            syn_type: Color::Rgb(14, 116, 144),
            syn_str: Color::Rgb(21, 128, 61),
            syn_num: Color::Rgb(180, 83, 9),
            syn_comment: Color::Rgb(100, 116, 139),
            syn_macro: Color::Rgb(29, 78, 216),
            syn_del: Color::Rgb(185, 28, 28),
        }
    }

    pub const fn ansi16() -> Self {
        Self {
            accent: Color::Cyan,
            accent_alt: Color::Blue,
            branch: Color::Magenta,
            muted: Color::DarkGray,
            border_subtle: Color::DarkGray,
            border_focus: Color::Cyan,
            ok: Color::Green,
            warn: Color::Yellow,
            err: Color::Red,
            code_fg: Color::Yellow,
            text_fg: Color::Reset,
            surface_fg: Color::Reset,
            user_fg: Color::Reset,
            user_bg: Color::Reset,
            user_border: Color::Cyan,
            surface_bg: Color::Reset,
            tool_border: Color::DarkGray,
            sel_bg: Color::DarkGray,
            key_bg: Color::Reset,
            code_bg: Color::Reset,
            diff_add_bg: Color::Reset,
            diff_del_bg: Color::Reset,
            err_bg: Color::Reset,
            badge_fg: Color::Black,
            syn_plain: Color::Reset,
            syn_kw: Color::Magenta,
            syn_type: Color::Cyan,
            syn_str: Color::Green,
            syn_num: Color::Yellow,
            syn_comment: Color::DarkGray,
            syn_macro: Color::Blue,
            syn_del: Color::Red,
        }
    }

    pub const fn no_color_palette() -> Self {
        Self {
            accent: Color::Reset,
            accent_alt: Color::Reset,
            branch: Color::Reset,
            muted: Color::Reset,
            border_subtle: Color::Reset,
            border_focus: Color::Reset,
            ok: Color::Reset,
            warn: Color::Reset,
            err: Color::Reset,
            code_fg: Color::Reset,
            text_fg: Color::Reset,
            surface_fg: Color::Reset,
            user_fg: Color::Reset,
            user_bg: Color::Reset,
            user_border: Color::Reset,
            surface_bg: Color::Reset,
            tool_border: Color::Reset,
            sel_bg: Color::Reset,
            key_bg: Color::Reset,
            code_bg: Color::Reset,
            diff_add_bg: Color::Reset,
            diff_del_bg: Color::Reset,
            err_bg: Color::Reset,
            badge_fg: Color::Reset,
            syn_plain: Color::Reset,
            syn_kw: Color::Reset,
            syn_type: Color::Reset,
            syn_str: Color::Reset,
            syn_num: Color::Reset,
            syn_comment: Color::Reset,
            syn_macro: Color::Reset,
            syn_del: Color::Reset,
        }
    }
}

fn detect_theme_with_name() -> (&'static str, Theme) {
    if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return ("mono", Theme::no_color_palette());
    }
    if let Ok(explicit) = std::env::var("ENTROPY_THEME") {
        match explicit.trim().to_ascii_lowercase().as_str() {
            "none" | "no-color" | "nocolor" | "mono" => return ("mono", Theme::no_color_palette()),
            "ansi" | "16" | "basic" => return ("ansi", Theme::ansi16()),
            "light" => return ("light", Theme::light_truecolor()),
            "dark" => return ("dark", Theme::dark_truecolor()),
            _ => {}
        }
    }
    let truecolor = std::env::var("COLORTERM")
        .ok()
        .is_some_and(|v| {
            let l = v.to_ascii_lowercase();
            l.contains("truecolor") || l.contains("24bit")
        })
        || std::env::var("TERM").ok().is_some_and(|t| {
            let l = t.to_ascii_lowercase();
            l.contains("direct")
                || l.contains("ghostty")
                || l.contains("kitty")
                || l.contains("alacritty")
                || l.contains("wezterm")
        })
        || std::env::var("TERM_PROGRAM").ok().is_some_and(|tp| {
            matches!(
                tp.as_str(),
                "iTerm.app" | "WezTerm" | "ghostty" | "vscode" | "Hyper" | "rio" | "WarpTerminal"
            )
        });
    if !truecolor && !cfg!(test) {
        return ("ansi", Theme::ansi16());
    }
    if is_light_terminal_env() {
        ("light", Theme::light_truecolor())
    } else {
        ("dark", Theme::dark_truecolor())
    }
}

/// Detects the active theme once from `NO_COLOR`, `ENTROPY_THEME`, `COLORFGBG`, `COLORTERM`, and `TERM`.
#[allow(dead_code)]
pub fn detect_theme() -> Theme {
    detect_theme_with_name().1
}

fn is_light_terminal_env() -> bool {
    // Standard rxvt/iTerm2/macOS/Konsole `COLORFGBG="fg;bg"` convention: bg >= 7 (typically 7 or 15) is light.
    if let Ok(cfgbg) = std::env::var("COLORFGBG")
        && let Some(bg_str) = cfgbg.rsplit(';').next()
        && let Ok(bg) = bg_str.trim().parse::<u8>()
    {
        return matches!(bg, 7 | 15);
    }
    false
}

static THEME_STORE: OnceLock<RwLock<(&'static str, Theme)>> = OnceLock::new();
static THEME_GEN: AtomicU64 = AtomicU64::new(1);

fn theme_store() -> &'static RwLock<(&'static str, Theme)> {
    THEME_STORE.get_or_init(|| RwLock::new(detect_theme_with_name()))
}

/// Returns the active [`Theme`] (cheap copy, supports live runtime switching via `/theme`).
pub fn theme() -> Theme {
    theme_store()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .1
}

/// Returns the active theme preset name (`"dark"`, `"light"`, `"ansi"`, or `"mono"`).
pub fn active_theme_name() -> &'static str {
    theme_store()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .0
}

/// Monotonic counter incremented whenever `/theme` changes the palette (invalidates cached transcript lines).
pub fn theme_generation() -> u64 {
    THEME_GEN.load(Ordering::Relaxed)
}

/// Switches the active TUI theme at runtime (`dark`, `light`, `ansi`, `mono`, or `auto`).
pub fn set_theme_by_name(name: &str) -> Result<&'static str, String> {
    let next = match name.trim().to_ascii_lowercase().as_str() {
        "dark" => ("dark", Theme::dark_truecolor()),
        "light" => ("light", Theme::light_truecolor()),
        "ansi" | "16" | "basic" => ("ansi", Theme::ansi16()),
        "mono" | "none" | "no-color" | "nocolor" => ("mono", Theme::no_color_palette()),
        "auto" | "default" => detect_theme_with_name(),
        other => {
            return Err(format!(
                "Unknown theme `{other}`. Use `dark`, `light`, `ansi`, `mono`, or `auto`."
            ));
        }
    };
    let mut guard = theme_store().write().unwrap_or_else(|e| e.into_inner());
    *guard = next;
    THEME_GEN.fetch_add(1, Ordering::Relaxed);
    Ok(next.0)
}
