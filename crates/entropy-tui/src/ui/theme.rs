//! Adaptive TUI color palette supporting curated truecolor themes (`dark`, `tokyo`, `catppuccin`,
//! `gruvbox`, `synthwave`, `nord`, `rose-pine`, `light`), ANSI-16, and `NO_COLOR`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use ratatui::style::Color;

/// Metadata for one selectable TUI theme preset (used by `/theme` picker and autosuggest).
#[derive(Debug, Clone, Copy)]
pub struct ThemePresetInfo {
    pub name: &'static str,
    pub label: &'static str,
    pub tagline: &'static str,
    pub palette: fn() -> Theme,
}

/// Ordered list of built-in selectable themes shown in the interactive `/theme` picker.
pub const THEME_PRESETS: &[ThemePresetInfo] = &[
    ThemePresetInfo {
        name: "dark",
        label: "Entropy Dark",
        tagline: "Default slate & teal truecolor palette",
        palette: Theme::dark_truecolor,
    },
    ThemePresetInfo {
        name: "tokyo",
        label: "Tokyo Night",
        tagline: "Deep indigo night with electric cyan & lavender",
        palette: Theme::tokyo_night,
    },
    ThemePresetInfo {
        name: "catppuccin",
        label: "Catppuccin Mocha",
        tagline: "Warm velvety slate with mauve, sky & peach",
        palette: Theme::catppuccin_mocha,
    },
    ThemePresetInfo {
        name: "gruvbox",
        label: "Gruvbox Dark",
        tagline: "Retro warm charcoal with amber, aqua & terracotta",
        palette: Theme::gruvbox_dark,
    },
    ThemePresetInfo {
        name: "synthwave",
        label: "Synthwave",
        tagline: "Twilight violet with neon cyan & magenta flair",
        palette: Theme::synthwave,
    },
    ThemePresetInfo {
        name: "nord",
        label: "Nord Frost",
        tagline: "Arctic polar slate with glacier frost & aurora tones",
        palette: Theme::nord,
    },
    ThemePresetInfo {
        name: "rose-pine",
        label: "Rosé Pine",
        tagline: "Deep pine dusk with rose, iris, foam & warm gold",
        palette: Theme::rose_pine,
    },
    ThemePresetInfo {
        name: "light",
        label: "Entropy Light",
        tagline: "Crisp daylight palette for light terminals",
        palette: Theme::light_truecolor,
    },
    ThemePresetInfo {
        name: "ansi",
        label: "ANSI 16",
        tagline: "Inherits your terminal's native 16-color scheme",
        palette: Theme::ansi16,
    },
    ThemePresetInfo {
        name: "mono",
        label: "Monochrome",
        tagline: "NO_COLOR-compatible high-clarity typography",
        palette: Theme::no_color_palette,
    },
];

/// Semantic palette used across all Entropy TUI views, overlays, and syntax highlighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    /// Subtle surface tint for tool execution cards (separating tool runs from open prose & thinking).
    pub tool_bg: Color,
    /// Dedicated accent for tool badges / names.
    pub tool_accent: Color,
    /// Quiet rail / header accent for model reasoning (`<think>`) blocks.
    pub think_border: Color,
    /// Soft contemplative foreground for model reasoning prose.
    pub think_fg: Color,
    /// Whisper-quiet surface tint for expanded model reasoning blocks.
    pub think_bg: Color,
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
            tool_border: Color::Rgb(76, 94, 118),
            tool_bg: Color::Rgb(19, 23, 31),
            tool_accent: Color::Rgb(232, 186, 98),
            think_border: Color::Rgb(142, 118, 198),
            think_fg: Color::Rgb(166, 158, 196),
            think_bg: Color::Rgb(23, 21, 34),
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

    pub const fn tokyo_night() -> Self {
        Self {
            accent: Color::Rgb(125, 207, 255),
            accent_alt: Color::Rgb(122, 162, 247),
            branch: Color::Rgb(187, 154, 247),
            muted: Color::Rgb(120, 128, 162),
            border_subtle: Color::Rgb(59, 66, 97),
            border_focus: Color::Rgb(122, 162, 247),
            ok: Color::Rgb(158, 206, 106),
            warn: Color::Rgb(224, 175, 104),
            err: Color::Rgb(247, 118, 142),
            code_fg: Color::Rgb(255, 158, 100),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(192, 202, 245),
            user_fg: Color::Rgb(215, 224, 255),
            user_bg: Color::Rgb(30, 38, 62),
            user_border: Color::Rgb(122, 162, 247),
            surface_bg: Color::Rgb(26, 27, 38),
            tool_border: Color::Rgb(78, 92, 134),
            tool_bg: Color::Rgb(21, 23, 34),
            tool_accent: Color::Rgb(224, 175, 104),
            think_border: Color::Rgb(157, 124, 216),
            think_fg: Color::Rgb(168, 156, 206),
            think_bg: Color::Rgb(27, 24, 42),
            sel_bg: Color::Rgb(40, 52, 87),
            key_bg: Color::Rgb(36, 40, 59),
            code_bg: Color::Rgb(22, 22, 30),
            diff_add_bg: Color::Rgb(28, 48, 36),
            diff_del_bg: Color::Rgb(58, 26, 36),
            err_bg: Color::Rgb(52, 24, 34),
            badge_fg: Color::Rgb(22, 22, 30),
            syn_plain: Color::Rgb(192, 202, 245),
            syn_kw: Color::Rgb(187, 154, 247),
            syn_type: Color::Rgb(42, 195, 222),
            syn_str: Color::Rgb(158, 206, 106),
            syn_num: Color::Rgb(255, 158, 100),
            syn_comment: Color::Rgb(86, 95, 137),
            syn_macro: Color::Rgb(122, 162, 247),
            syn_del: Color::Rgb(247, 118, 142),
        }
    }

    pub const fn catppuccin_mocha() -> Self {
        Self {
            accent: Color::Rgb(148, 226, 213),
            accent_alt: Color::Rgb(137, 180, 250),
            branch: Color::Rgb(203, 166, 247),
            muted: Color::Rgb(147, 153, 178),
            border_subtle: Color::Rgb(69, 71, 90),
            border_focus: Color::Rgb(180, 190, 254),
            ok: Color::Rgb(166, 227, 161),
            warn: Color::Rgb(249, 226, 175),
            err: Color::Rgb(243, 139, 168),
            code_fg: Color::Rgb(250, 179, 135),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(205, 214, 244),
            user_fg: Color::Rgb(220, 228, 250),
            user_bg: Color::Rgb(38, 42, 60),
            user_border: Color::Rgb(148, 226, 213),
            surface_bg: Color::Rgb(30, 30, 46),
            tool_border: Color::Rgb(96, 106, 134),
            tool_bg: Color::Rgb(24, 25, 39),
            tool_accent: Color::Rgb(249, 226, 175),
            think_border: Color::Rgb(186, 148, 236),
            think_fg: Color::Rgb(182, 172, 214),
            think_bg: Color::Rgb(32, 28, 48),
            sel_bg: Color::Rgb(49, 50, 68),
            key_bg: Color::Rgb(43, 44, 62),
            code_bg: Color::Rgb(24, 24, 37),
            diff_add_bg: Color::Rgb(30, 50, 40),
            diff_del_bg: Color::Rgb(60, 30, 42),
            err_bg: Color::Rgb(54, 27, 38),
            badge_fg: Color::Rgb(17, 17, 27),
            syn_plain: Color::Rgb(205, 214, 244),
            syn_kw: Color::Rgb(203, 166, 247),
            syn_type: Color::Rgb(137, 220, 235),
            syn_str: Color::Rgb(166, 227, 161),
            syn_num: Color::Rgb(250, 179, 135),
            syn_comment: Color::Rgb(108, 112, 134),
            syn_macro: Color::Rgb(137, 180, 250),
            syn_del: Color::Rgb(243, 139, 168),
        }
    }

    pub const fn gruvbox_dark() -> Self {
        Self {
            accent: Color::Rgb(142, 192, 124),
            accent_alt: Color::Rgb(131, 165, 152),
            branch: Color::Rgb(211, 134, 155),
            muted: Color::Rgb(168, 153, 132),
            border_subtle: Color::Rgb(80, 73, 69),
            border_focus: Color::Rgb(250, 189, 47),
            ok: Color::Rgb(184, 187, 38),
            warn: Color::Rgb(250, 189, 47),
            err: Color::Rgb(251, 73, 52),
            code_fg: Color::Rgb(254, 128, 25),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(235, 219, 178),
            user_fg: Color::Rgb(251, 241, 199),
            user_bg: Color::Rgb(54, 48, 44),
            user_border: Color::Rgb(215, 153, 33),
            surface_bg: Color::Rgb(40, 40, 40),
            tool_border: Color::Rgb(124, 111, 100),
            tool_bg: Color::Rgb(34, 34, 34),
            tool_accent: Color::Rgb(250, 189, 47),
            think_border: Color::Rgb(192, 124, 146),
            think_fg: Color::Rgb(192, 172, 166),
            think_bg: Color::Rgb(42, 36, 40),
            sel_bg: Color::Rgb(60, 56, 54),
            key_bg: Color::Rgb(50, 48, 47),
            code_bg: Color::Rgb(29, 32, 33),
            diff_add_bg: Color::Rgb(42, 52, 28),
            diff_del_bg: Color::Rgb(64, 30, 28),
            err_bg: Color::Rgb(58, 26, 24),
            badge_fg: Color::Rgb(29, 32, 33),
            syn_plain: Color::Rgb(235, 219, 178),
            syn_kw: Color::Rgb(251, 73, 52),
            syn_type: Color::Rgb(250, 189, 47),
            syn_str: Color::Rgb(184, 187, 38),
            syn_num: Color::Rgb(211, 134, 155),
            syn_comment: Color::Rgb(146, 131, 116),
            syn_macro: Color::Rgb(131, 165, 152),
            syn_del: Color::Rgb(251, 73, 52),
        }
    }

    pub const fn synthwave() -> Self {
        Self {
            accent: Color::Rgb(54, 249, 246),
            accent_alt: Color::Rgb(255, 126, 219),
            branch: Color::Rgb(191, 132, 255),
            muted: Color::Rgb(146, 138, 178),
            border_subtle: Color::Rgb(73, 58, 108),
            border_focus: Color::Rgb(255, 126, 219),
            ok: Color::Rgb(114, 241, 184),
            warn: Color::Rgb(254, 222, 93),
            err: Color::Rgb(254, 68, 80),
            code_fg: Color::Rgb(255, 159, 90),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(236, 228, 255),
            user_fg: Color::Rgb(245, 240, 255),
            user_bg: Color::Rgb(46, 30, 74),
            user_border: Color::Rgb(255, 126, 219),
            surface_bg: Color::Rgb(36, 27, 56),
            tool_border: Color::Rgb(102, 84, 152),
            tool_bg: Color::Rgb(28, 22, 46),
            tool_accent: Color::Rgb(254, 222, 93),
            think_border: Color::Rgb(191, 132, 255),
            think_fg: Color::Rgb(184, 162, 222),
            think_bg: Color::Rgb(38, 24, 58),
            sel_bg: Color::Rgb(62, 42, 98),
            key_bg: Color::Rgb(48, 36, 76),
            code_bg: Color::Rgb(26, 20, 42),
            diff_add_bg: Color::Rgb(22, 54, 48),
            diff_del_bg: Color::Rgb(68, 24, 42),
            err_bg: Color::Rgb(60, 20, 38),
            badge_fg: Color::Rgb(22, 16, 36),
            syn_plain: Color::Rgb(236, 228, 255),
            syn_kw: Color::Rgb(255, 126, 219),
            syn_type: Color::Rgb(54, 249, 246),
            syn_str: Color::Rgb(255, 159, 90),
            syn_num: Color::Rgb(254, 222, 93),
            syn_comment: Color::Rgb(132, 120, 168),
            syn_macro: Color::Rgb(114, 241, 184),
            syn_del: Color::Rgb(254, 68, 80),
        }
    }

    pub const fn nord() -> Self {
        Self {
            accent: Color::Rgb(136, 192, 208),
            accent_alt: Color::Rgb(129, 161, 193),
            branch: Color::Rgb(180, 142, 173),
            muted: Color::Rgb(132, 145, 168),
            border_subtle: Color::Rgb(67, 76, 94),
            border_focus: Color::Rgb(136, 192, 208),
            ok: Color::Rgb(163, 190, 140),
            warn: Color::Rgb(235, 203, 139),
            err: Color::Rgb(191, 97, 106),
            code_fg: Color::Rgb(208, 135, 112),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(229, 233, 240),
            user_fg: Color::Rgb(236, 239, 244),
            user_bg: Color::Rgb(59, 66, 82),
            user_border: Color::Rgb(136, 192, 208),
            surface_bg: Color::Rgb(46, 52, 64),
            tool_border: Color::Rgb(92, 108, 134),
            tool_bg: Color::Rgb(41, 46, 58),
            tool_accent: Color::Rgb(235, 203, 139),
            think_border: Color::Rgb(180, 142, 173),
            think_fg: Color::Rgb(178, 168, 188),
            think_bg: Color::Rgb(48, 48, 62),
            sel_bg: Color::Rgb(67, 76, 94),
            key_bg: Color::Rgb(59, 66, 82),
            code_bg: Color::Rgb(39, 44, 54),
            diff_add_bg: Color::Rgb(44, 62, 52),
            diff_del_bg: Color::Rgb(68, 44, 50),
            err_bg: Color::Rgb(64, 42, 48),
            badge_fg: Color::Rgb(36, 41, 51),
            syn_plain: Color::Rgb(229, 233, 240),
            syn_kw: Color::Rgb(129, 161, 193),
            syn_type: Color::Rgb(143, 188, 187),
            syn_str: Color::Rgb(163, 190, 140),
            syn_num: Color::Rgb(180, 142, 173),
            syn_comment: Color::Rgb(110, 122, 146),
            syn_macro: Color::Rgb(136, 192, 208),
            syn_del: Color::Rgb(191, 97, 106),
        }
    }

    pub const fn rose_pine() -> Self {
        Self {
            accent: Color::Rgb(156, 207, 216),
            accent_alt: Color::Rgb(235, 188, 186),
            branch: Color::Rgb(196, 167, 231),
            muted: Color::Rgb(144, 140, 170),
            border_subtle: Color::Rgb(64, 61, 82),
            border_focus: Color::Rgb(235, 188, 186),
            ok: Color::Rgb(156, 207, 216),
            warn: Color::Rgb(246, 193, 119),
            err: Color::Rgb(235, 111, 146),
            code_fg: Color::Rgb(246, 193, 119),
            text_fg: Color::Reset,
            surface_fg: Color::Rgb(224, 222, 244),
            user_fg: Color::Rgb(235, 233, 250),
            user_bg: Color::Rgb(38, 35, 58),
            user_border: Color::Rgb(235, 188, 186),
            surface_bg: Color::Rgb(31, 29, 46),
            tool_border: Color::Rgb(98, 95, 124),
            tool_bg: Color::Rgb(26, 24, 39),
            tool_accent: Color::Rgb(246, 193, 119),
            think_border: Color::Rgb(196, 167, 231),
            think_fg: Color::Rgb(180, 168, 206),
            think_bg: Color::Rgb(34, 30, 52),
            sel_bg: Color::Rgb(54, 49, 78),
            key_bg: Color::Rgb(42, 39, 63),
            code_bg: Color::Rgb(25, 23, 36),
            diff_add_bg: Color::Rgb(32, 52, 56),
            diff_del_bg: Color::Rgb(64, 34, 48),
            err_bg: Color::Rgb(58, 30, 44),
            badge_fg: Color::Rgb(25, 23, 36),
            syn_plain: Color::Rgb(224, 222, 244),
            syn_kw: Color::Rgb(196, 167, 231),
            syn_type: Color::Rgb(156, 207, 216),
            syn_str: Color::Rgb(246, 193, 119),
            syn_num: Color::Rgb(235, 188, 186),
            syn_comment: Color::Rgb(110, 106, 134),
            syn_macro: Color::Rgb(235, 111, 146),
            syn_del: Color::Rgb(235, 111, 146),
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
            tool_border: Color::Rgb(148, 163, 184),
            tool_bg: Color::Rgb(241, 245, 249),
            tool_accent: Color::Rgb(161, 98, 7),
            think_border: Color::Rgb(124, 58, 237),
            think_fg: Color::Rgb(91, 78, 122),
            think_bg: Color::Rgb(245, 243, 255),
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
            tool_bg: Color::Reset,
            tool_accent: Color::Yellow,
            think_border: Color::Magenta,
            think_fg: Color::DarkGray,
            think_bg: Color::Reset,
            sel_bg: Color::Blue,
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
            tool_bg: Color::Reset,
            tool_accent: Color::Reset,
            think_border: Color::Reset,
            think_fg: Color::Reset,
            think_bg: Color::Reset,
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

fn detect_theme_with_name() -> (Arc<str>, Theme) {
    if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return (Arc::from("mono"), Theme::no_color_palette());
    }
    if let Ok(explicit) = std::env::var("ENTROPY_THEME")
        && let Some((name, pal)) = resolve_named_or_custom_theme(&explicit)
    {
        return (Arc::from(name), pal);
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
        })
        || std::env::var_os("WT_SESSION").is_some_and(|v| !v.is_empty());
    if !truecolor && !cfg!(test) {
        return (Arc::from("ansi"), Theme::ansi16());
    }
    if is_light_terminal_env() {
        (Arc::from("light"), Theme::light_truecolor())
    } else {
        (Arc::from("dark"), Theme::dark_truecolor())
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

static THEME_STORE: OnceLock<RwLock<(Arc<str>, Theme)>> = OnceLock::new();
static THEME_GEN: AtomicU64 = AtomicU64::new(1);
static CUSTOM_THEMES: OnceLock<RwLock<Vec<ThemeEntry>>> = OnceLock::new();

thread_local! {
    /// Zero-lock Copy fast path for per-frame `theme()` palette lookups.
    static LOCAL_THEME_PALETTE: std::cell::Cell<(u64, Theme)> =
        const { std::cell::Cell::new((0, Theme::dark_truecolor())) };
    /// Thread-local cache for the active theme name (supports arbitrary custom theme slugs).
    static LOCAL_THEME_NAME: std::cell::RefCell<(u64, Arc<str>)> =
        std::cell::RefCell::new((0, Arc::from("dark")));
}

fn theme_store() -> &'static RwLock<(Arc<str>, Theme)> {
    THEME_STORE.get_or_init(|| RwLock::new(detect_theme_with_name()))
}

fn custom_themes_store() -> &'static RwLock<Vec<ThemeEntry>> {
    CUSTOM_THEMES.get_or_init(|| {
        let initial = if cfg!(test) {
            Vec::new()
        } else {
            custom_themes_dir()
                .map(|dir| load_custom_themes_from_dir(&dir))
                .unwrap_or_default()
        };
        RwLock::new(initial)
    })
}

/// Linearly blends two RGB colors (`t` in `0.0..=1.0`). Non-RGB colors snap cleanly at the midpoint
/// so ANSI-16 and `NO_COLOR` palettes stay crisp and flicker-free.
#[inline]
pub fn blend_color(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    match (a, b) {
        (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
            let lerp = |x: u8, y: u8| -> u8 {
                (f32::from(x) + (f32::from(y) - f32::from(x)) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            Color::Rgb(lerp(r1, r2), lerp(g1, g2), lerp(b1, b2))
        }
        _ => {
            if t < 0.5 {
                a
            } else {
                b
            }
        }
    }
}

/// Returns the active [`Theme`] (thread-local cached, zero lock contention per frame; supports live runtime switching via `/theme`).
#[inline]
pub fn theme() -> Theme {
    let cur_gen = THEME_GEN.load(Ordering::Acquire);
    LOCAL_THEME_PALETTE.with(|cell| {
        let (cached_gen, cached_theme) = cell.get();
        if cached_gen == cur_gen {
            return cached_theme;
        }
        let guard = theme_store().read().unwrap_or_else(|e| e.into_inner());
        let pal = guard.1;
        drop(guard);
        cell.set((cur_gen, pal));
        pal
    })
}

/// Returns the active theme name (`"dark"`, `"tokyo"`, custom slug, etc.).
#[inline]
pub fn active_theme_name() -> String {
    let cur_gen = THEME_GEN.load(Ordering::Acquire);
    LOCAL_THEME_NAME.with(|cell| {
        {
            let borrowed = cell.borrow();
            if borrowed.0 == cur_gen {
                return borrowed.1.to_string();
            }
        }
        let guard = theme_store().read().unwrap_or_else(|e| e.into_inner());
        let name = Arc::clone(&guard.0);
        drop(guard);
        let out = name.to_string();
        *cell.borrow_mut() = (cur_gen, name);
        out
    })
}

/// Captures the exact active `(name, Theme)` pair so modals and the theme editor can revert
/// reliably even if the active theme is unsaved or later deleted.
pub fn active_theme_snapshot() -> (Arc<str>, Theme) {
    let guard = theme_store().read().unwrap_or_else(|e| e.into_inner());
    (Arc::clone(&guard.0), guard.1)
}

/// Applies an arbitrary `(name, Theme)` live across the entire TUI and bumps `THEME_GEN`.
pub fn apply_live_theme(name: impl Into<Arc<str>>, palette: Theme) {
    let mut guard = theme_store().write().unwrap_or_else(|e| e.into_inner());
    *guard = (name.into(), palette);
    THEME_GEN.fetch_add(1, Ordering::Release);
}

/// Monotonic counter incremented whenever `/theme` or the theme editor changes the palette.
#[inline]
pub fn theme_generation() -> u64 {
    THEME_GEN.load(Ordering::Acquire)
}

fn resolve_named_theme(name: &str) -> Option<(&'static str, Theme)> {
    match name.trim().to_ascii_lowercase().as_str() {
        "dark" => Some(("dark", Theme::dark_truecolor())),
        "tokyo" | "tokyo-night" | "tokyonight" => Some(("tokyo", Theme::tokyo_night())),
        "catppuccin" | "mocha" | "catppuccin-mocha" => {
            Some(("catppuccin", Theme::catppuccin_mocha()))
        }
        "gruvbox" | "gruvbox-dark" => Some(("gruvbox", Theme::gruvbox_dark())),
        "synthwave" | "neon" | "synth" => Some(("synthwave", Theme::synthwave())),
        "nord" | "frost" => Some(("nord", Theme::nord())),
        "rose-pine" | "rosepine" | "rose" => Some(("rose-pine", Theme::rose_pine())),
        "light" => Some(("light", Theme::light_truecolor())),
        "ansi" | "16" | "basic" => Some(("ansi", Theme::ansi16())),
        "mono" | "none" | "no-color" | "nocolor" => Some(("mono", Theme::no_color_palette())),
        _ => None,
    }
}

pub fn is_builtin_theme_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(lower.as_str(), "auto" | "default" | "new" | "create" | "edit")
        || resolve_named_theme(&lower).is_some()
}

fn is_windows_reserved_device_name(slug: &str) -> bool {
    matches!(
        slug,
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

fn resolve_named_or_custom_theme(name: &str) -> Option<(String, Theme)> {
    let normalized = name.trim().to_ascii_lowercase();
    if let Some((canonical, pal)) = resolve_named_theme(&normalized) {
        return Some((canonical.to_string(), pal));
    }
    let guard = custom_themes_store()
        .read()
        .unwrap_or_else(|e| e.into_inner());
    guard
        .iter()
        .find(|entry| entry.name.eq_ignore_ascii_case(&normalized))
        .map(|entry| (entry.name.clone(), entry.palette))
}

/// Switches the active TUI theme at runtime (built-in preset, custom theme slug, or `auto`).
pub fn set_theme_by_name(name: &str) -> Result<String, String> {
    let normalized = name.trim().to_ascii_lowercase();
    let (applied_name, palette): (Arc<str>, Theme) =
        if matches!(normalized.as_str(), "auto" | "default") {
            detect_theme_with_name()
        } else if let Some((found_name, found_pal)) = resolve_named_or_custom_theme(&normalized) {
            (Arc::from(found_name), found_pal)
        } else {
            let names: Vec<String> = all_theme_entries()
                .into_iter()
                .map(|e| format!("`{}`", e.name))
                .collect();
            return Err(format!(
                "Unknown theme `{}`. Available: {}, or `auto` (use `/theme new` to create one).",
                name.trim(),
                names.join(", ")
            ));
        };
    let out = applied_name.to_string();
    apply_live_theme(applied_name, palette);
    Ok(out)
}

/// Unified entry representing either a built-in preset or a user-created custom theme.
#[derive(Debug, Clone)]
pub struct ThemeEntry {
    pub name: String,
    pub label: String,
    pub tagline: String,
    pub base_preset: Option<String>,
    pub palette: Theme,
    pub is_custom: bool,
}

/// Specification written to `~/.config/entropy/themes/<slug>.toml`.
#[derive(Debug, Clone)]
pub struct CustomThemeSpec {
    pub slug: String,
    pub label: String,
    pub tagline: String,
    pub extends: String,
    pub palette: Theme,
}

/// Returns all selectable themes (built-ins followed by sorted user custom themes).
pub fn all_theme_entries() -> Vec<ThemeEntry> {
    let mut entries: Vec<ThemeEntry> = THEME_PRESETS
        .iter()
        .map(|p| ThemeEntry {
            name: p.name.to_string(),
            label: p.label.to_string(),
            tagline: p.tagline.to_string(),
            base_preset: None,
            palette: (p.palette)(),
            is_custom: false,
        })
        .collect();
    let custom = custom_themes_store()
        .read()
        .unwrap_or_else(|e| e.into_inner());
    entries.extend(custom.iter().cloned());
    entries
}

/// Returns the user's custom themes directory (`~/.config/entropy/themes`), matching
/// `EntropyConfig::global_path()` across all platforms.
pub fn custom_themes_dir() -> Option<PathBuf> {
    let base = directories::BaseDirs::new()?;
    Some(base.home_dir().join(".config").join("entropy").join("themes"))
}

/// Reloads custom themes from `~/.config/entropy/themes` into the in-memory registry.
pub fn reload_custom_themes() {
    if cfg!(test) {
        return;
    }
    if let Some(dir) = custom_themes_dir() {
        let loaded = load_custom_themes_from_dir(&dir);
        let mut guard = custom_themes_store()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = loaded;
        THEME_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Validates a custom theme slug (`[a-z0-9][a-z0-9_-]{0,31}`, not colliding with built-ins).
pub fn validate_custom_theme_slug(raw: &str) -> Result<String, String> {
    let slug = raw.trim().to_ascii_lowercase();
    if slug.is_empty() {
        return Err("Theme ID cannot be empty.".into());
    }
    if slug.len() > 32 {
        return Err("Theme ID must be 32 characters or fewer.".into());
    }
    let bytes = slug.as_bytes();
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return Err("Theme ID must start with a letter or digit.".into());
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
    {
        return Err("Theme ID may only contain lowercase letters, digits, `-`, and `_`.".into());
    }
    if is_builtin_theme_name(&slug) {
        return Err(format!("`{slug}` is reserved for a built-in theme; choose a different ID."));
    }
    if is_windows_reserved_device_name(&slug) {
        return Err(format!("`{slug}` is a reserved operating system filename; choose a different ID."));
    }
    Ok(slug)
}

/// Suggests a clean custom theme slug when forking an existing theme.
pub fn suggest_fork_slug(base_name: &str) -> String {
    let clean: String = base_name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '-' || *c == '_')
        .take(22)
        .collect();
    let stem = if clean.is_empty() {
        "custom".to_string()
    } else if clean.ends_with("-custom") {
        clean
    } else {
        format!("{clean}-custom")
    };
    let existing: Vec<String> = all_theme_entries().into_iter().map(|e| e.name).collect();
    if !existing.iter().any(|e| e == &stem) && !is_builtin_theme_name(&stem) {
        return stem;
    }
    for n in 2..=99 {
        let candidate = format!("{stem}-{n}");
        if candidate.len() <= 32 && !existing.iter().any(|e| e == &candidate) {
            return candidate;
        }
    }
    stem
}

/// Saves a custom theme to `~/.config/entropy/themes/<slug>.toml` and updates the live registry.
pub fn save_custom_theme(spec: &CustomThemeSpec) -> Result<ThemeEntry, String> {
    let dir = custom_themes_dir()
        .ok_or_else(|| "Could not locate `~/.config/entropy/themes` directory.".to_string())?;
    let entry = save_custom_theme_in(&dir, spec)?;
    upsert_custom_theme_entry(entry.clone());
    Ok(entry)
}

/// Saves a custom theme file inside `dir` (testable without touching user `$HOME`).
pub fn save_custom_theme_in(dir: &Path, spec: &CustomThemeSpec) -> Result<ThemeEntry, String> {
    let slug = validate_custom_theme_slug(&spec.slug)?;
    let label = if spec.label.trim().is_empty() {
        slug.clone()
    } else {
        spec.label.trim().to_string()
    };
    let tagline = if spec.tagline.trim().is_empty() {
        format!("Custom theme based on {}", spec.extends)
    } else {
        spec.tagline.trim().to_string()
    };
    let normalized_spec = CustomThemeSpec {
        slug: slug.clone(),
        label: label.clone(),
        tagline: tagline.clone(),
        extends: spec.extends.clone(),
        palette: spec.palette,
    };
    let content = serialize_custom_theme_toml(&normalized_spec);
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed creating themes dir `{}`: {e}", dir.display()))?;
    let path = dir.join(format!("{slug}.toml"));
    let tmp = dir.join(format!(".{slug}.toml.tmp.{}", std::process::id()));
    std::fs::write(&tmp, content.as_bytes())
        .map_err(|e| format!("Failed writing theme `{slug}`: {e}"))?;
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Failed saving theme `{}`: {e}", path.display()));
    }
    Ok(ThemeEntry {
        name: slug,
        label,
        tagline,
        base_preset: Some(spec.extends.clone()),
        palette: spec.palette,
        is_custom: true,
    })
}

/// Deletes a custom theme from `~/.config/entropy/themes/<slug>.toml` and removes it from registry.
pub fn delete_custom_theme(slug: &str) -> Result<(), String> {
    let valid = validate_custom_theme_slug(slug)?;
    if let Some(dir) = custom_themes_dir() {
        delete_custom_theme_in(&dir, &valid)?;
    }
    remove_custom_theme_entry(&valid);
    Ok(())
}

/// Deletes a custom theme file inside `dir`.
pub fn delete_custom_theme_in(dir: &Path, slug: &str) -> Result<(), String> {
    let valid = validate_custom_theme_slug(slug)?;
    let path = dir.join(format!("{valid}.toml"));
    if path.exists() {
        std::fs::remove_file(&path)
            .map_err(|e| format!("Failed deleting `{}`: {e}", path.display()))?;
    }
    Ok(())
}

pub fn upsert_custom_theme_entry(entry: ThemeEntry) {
    let mut guard = custom_themes_store()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.iter_mut().find(|e| e.name == entry.name) {
        *existing = entry;
    } else {
        guard.push(entry);
        guard.sort_by(|a, b| a.name.cmp(&b.name));
    }
    THEME_GEN.fetch_add(1, Ordering::Release);
}

pub fn remove_custom_theme_entry(slug: &str) {
    let mut guard = custom_themes_store()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    guard.retain(|e| !e.name.eq_ignore_ascii_case(slug));
    THEME_GEN.fetch_add(1, Ordering::Release);
}

pub fn load_custom_themes_from_dir(dir: &Path) -> Vec<ThemeEntry> {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for item in read_dir.flatten() {
        let path = item.path();
        if path.extension().and_then(|s| s.to_str()) != Some("toml") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(slug) = validate_custom_theme_slug(stem) else {
            continue;
        };
        // Require canonical lowercase filename matching `save_custom_theme_in`/`delete_custom_theme_in`
        // so case-sensitive filesystems never produce duplicate or undeletable zombie entries.
        if stem != slug {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() > 64 * 1024 {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(entry) = parse_custom_theme_toml(&slug, &raw) {
            entries.push(entry);
        }
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries.dedup_by(|a, b| a.name == b.name);
    entries
}

fn escape_toml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn unquote_toml_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => out.push(other),
                    None => break,
                }
            } else {
                out.push(c);
            }
        }
        Some(out)
    } else {
        trimmed
            .strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .map(str::to_string)
    }
}

fn strip_toml_inline_comment(val: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in val.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return val[..idx].trim_end(),
                _ => {}
            }
        }
    }
    val.trim_end()
}

/// Serializes a custom theme to a clean, human-editable TOML file storing only overrides from `extends`.
pub fn serialize_custom_theme_toml(spec: &CustomThemeSpec) -> String {
    let base_name = resolve_named_theme(&spec.extends)
        .map(|(n, _)| n)
        .unwrap_or("dark");
    let base_palette = resolve_named_theme(base_name)
        .map(|(_, p)| p)
        .unwrap_or_else(Theme::dark_truecolor);

    let mut out = String::new();
    out.push_str("# Entropy custom TUI theme\n");
    out.push_str(&format!("label = \"{}\"\n", escape_toml_str(&spec.label)));
    out.push_str(&format!("tagline = \"{}\"\n", escape_toml_str(&spec.tagline)));
    out.push_str(&format!("extends = \"{base_name}\"\n\n"));
    out.push_str("[colors]\n");
    let mut wrote_any = false;
    for meta in THEME_TOKENS {
        let cur = spec.palette.get(meta.token);
        let base = base_palette.get(meta.token);
        if cur != base {
            out.push_str(&format!("{} = \"{}\"\n", meta.key, format_color(cur)));
            wrote_any = true;
        }
    }
    if !wrote_any {
        out.push_str(&format!(
            "accent = \"{}\"\n",
            format_color(spec.palette.accent)
        ));
    }
    out
}

/// Parses a custom theme TOML file (`label`, `tagline`, `extends`, and `[colors]`).
pub fn parse_custom_theme_toml(slug: &str, raw: &str) -> Result<ThemeEntry, String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Root,
        Colors,
        Other,
    }

    let slug = validate_custom_theme_slug(slug)?;
    let mut label = slug.clone();
    let mut tagline = String::new();
    let mut extends = "dark".to_string();
    let mut overrides: Vec<(ThemeToken, Color)> = Vec::new();
    let mut section = Section::Root;

    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let header = strip_toml_inline_comment(line);
        if header.starts_with('[') && header.ends_with(']') {
            let name = header[1..header.len() - 1].trim();
            section = if name.eq_ignore_ascii_case("colors") {
                Section::Colors
            } else {
                Section::Other
            };
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val_raw = strip_toml_inline_comment(v.trim());
        let Some(val) = unquote_toml_str(val_raw) else {
            continue;
        };
        match section {
            Section::Root => match key {
                "label" => {
                    let clean = super::format::sanitize_terminal_text(&val)
                        .trim()
                        .to_string();
                    if !clean.is_empty() {
                        label = clean;
                    }
                }
                "tagline" => {
                    tagline = super::format::sanitize_terminal_text(&val)
                        .trim()
                        .to_string();
                }
                "extends" | "base" => {
                    if let Some((canonical, _)) = resolve_named_theme(&val) {
                        extends = canonical.to_string();
                    }
                }
                _ => {}
            },
            Section::Colors => {
                if let Some(meta) = THEME_TOKENS.iter().find(|m| m.key == key)
                    && let Some(color) = parse_color(&val)
                    && (color != Color::Reset || meta.allows_reset)
                {
                    overrides.push((meta.token, color));
                }
            }
            Section::Other => {}
        }
    }

    let mut palette = resolve_named_theme(&extends)
        .map(|(_, p)| p)
        .unwrap_or_else(Theme::dark_truecolor);
    for (tok, color) in overrides {
        palette.set(tok, color);
    }
    if tagline.is_empty() {
        tagline = format!("Custom theme based on {extends}");
    }
    Ok(ThemeEntry {
        name: slug,
        label,
        tagline,
        base_preset: Some(extends),
        palette,
        is_custom: true,
    })
}

/// Logical category tabs for organizing the 37 semantic theme tokens in the Theme Editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeGroup {
    Core,
    Surfaces,
    Cards,
    Diff,
    Syntax,
}

impl ThemeGroup {
    pub const ALL: &'static [ThemeGroup] = &[
        ThemeGroup::Core,
        ThemeGroup::Surfaces,
        ThemeGroup::Cards,
        ThemeGroup::Diff,
        ThemeGroup::Syntax,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            ThemeGroup::Core => "Core",
            ThemeGroup::Surfaces => "Surfaces",
            ThemeGroup::Cards => "Cards",
            ThemeGroup::Diff => "Diff",
            ThemeGroup::Syntax => "Syntax",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            ThemeGroup::Core => 0,
            ThemeGroup::Surfaces => 1,
            ThemeGroup::Cards => 2,
            ThemeGroup::Diff => 3,
            ThemeGroup::Syntax => 4,
        }
    }

    pub const fn from_index(i: usize) -> Self {
        match i % 5 {
            0 => ThemeGroup::Core,
            1 => ThemeGroup::Surfaces,
            2 => ThemeGroup::Cards,
            3 => ThemeGroup::Diff,
            _ => ThemeGroup::Syntax,
        }
    }
}

/// Indexed handle to each of the 37 semantic color tokens in [`Theme`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeToken {
    Accent,
    AccentAlt,
    Branch,
    Muted,
    BorderSubtle,
    BorderFocus,
    Ok,
    Warn,
    Err,
    BadgeFg,
    TextFg,
    SurfaceFg,
    SurfaceBg,
    UserFg,
    UserBg,
    UserBorder,
    SelBg,
    KeyBg,
    ToolBorder,
    ToolBg,
    ToolAccent,
    ThinkBorder,
    ThinkFg,
    ThinkBg,
    CodeFg,
    CodeBg,
    DiffAddBg,
    DiffDelBg,
    ErrBg,
    SynPlain,
    SynKw,
    SynType,
    SynStr,
    SynNum,
    SynComment,
    SynMacro,
    SynDel,
}

/// Metadata describing one editable token in the Theme Editor.
#[derive(Debug, Clone, Copy)]
pub struct ThemeTokenMeta {
    pub token: ThemeToken,
    pub key: &'static str,
    pub label: &'static str,
    pub group: ThemeGroup,
    /// True when `Color::Reset` (transparent / terminal default) is safe without tripping mono sentinels.
    pub allows_reset: bool,
    /// Paired background (or foreground) token for live WCAG contrast checks.
    pub contrast_against: Option<ThemeToken>,
}

pub const THEME_TOKENS: &[ThemeTokenMeta] = &[
    // Core & Chrome
    ThemeTokenMeta { token: ThemeToken::Accent, key: "accent", label: "Primary Accent", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::AccentAlt, key: "accent_alt", label: "Secondary Accent", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::Branch, key: "branch", label: "Branch & Sub-agent", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::Muted, key: "muted", label: "Muted / Secondary", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::BorderSubtle, key: "border_subtle", label: "Subtle Border", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::BorderFocus, key: "border_focus", label: "Focused Border", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::Ok, key: "ok", label: "Success / Ok", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::Warn, key: "warn", label: "Warning", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::Err, key: "err", label: "Error", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::BadgeFg, key: "badge_fg", label: "Badge Text", group: ThemeGroup::Core, allows_reset: false, contrast_against: Some(ThemeToken::Accent) },
    // Surfaces & User
    ThemeTokenMeta { token: ThemeToken::TextFg, key: "text_fg", label: "Transcript Text", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::SurfaceFg, key: "surface_fg", label: "Modal / Card Text", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::SurfaceBg) },
    ThemeTokenMeta { token: ThemeToken::SurfaceBg, key: "surface_bg", label: "Modal Surface Bg", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::SurfaceFg) },
    ThemeTokenMeta { token: ThemeToken::UserFg, key: "user_fg", label: "User Prompt Text", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::UserBg) },
    ThemeTokenMeta { token: ThemeToken::UserBg, key: "user_bg", label: "User Prompt Bg", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::UserFg) },
    ThemeTokenMeta { token: ThemeToken::UserBorder, key: "user_border", label: "User Prompt Rail", group: ThemeGroup::Surfaces, allows_reset: false, contrast_against: Some(ThemeToken::UserBg) },
    ThemeTokenMeta { token: ThemeToken::SelBg, key: "sel_bg", label: "Selection Bg", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::SurfaceFg) },
    ThemeTokenMeta { token: ThemeToken::KeyBg, key: "key_bg", label: "Keycap Bg", group: ThemeGroup::Surfaces, allows_reset: true, contrast_against: Some(ThemeToken::SurfaceFg) },
    // Cards (Tools & Thinking)
    ThemeTokenMeta { token: ThemeToken::ToolBorder, key: "tool_border", label: "Tool Card Rail", group: ThemeGroup::Cards, allows_reset: false, contrast_against: Some(ThemeToken::ToolBg) },
    ThemeTokenMeta { token: ThemeToken::ToolBg, key: "tool_bg", label: "Tool Card Bg", group: ThemeGroup::Cards, allows_reset: true, contrast_against: Some(ThemeToken::SurfaceFg) },
    ThemeTokenMeta { token: ThemeToken::ToolAccent, key: "tool_accent", label: "Tool Badge Accent", group: ThemeGroup::Cards, allows_reset: false, contrast_against: Some(ThemeToken::ToolBg) },
    ThemeTokenMeta { token: ThemeToken::ThinkBorder, key: "think_border", label: "Thinking Rail", group: ThemeGroup::Cards, allows_reset: false, contrast_against: Some(ThemeToken::ThinkBg) },
    ThemeTokenMeta { token: ThemeToken::ThinkFg, key: "think_fg", label: "Thinking Text", group: ThemeGroup::Cards, allows_reset: false, contrast_against: Some(ThemeToken::ThinkBg) },
    ThemeTokenMeta { token: ThemeToken::ThinkBg, key: "think_bg", label: "Thinking Bg", group: ThemeGroup::Cards, allows_reset: true, contrast_against: Some(ThemeToken::ThinkFg) },
    // Code & Diff
    ThemeTokenMeta { token: ThemeToken::CodeFg, key: "code_fg", label: "Inline Code Text", group: ThemeGroup::Diff, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::CodeBg, key: "code_bg", label: "Code Block Bg", group: ThemeGroup::Diff, allows_reset: true, contrast_against: Some(ThemeToken::SynPlain) },
    ThemeTokenMeta { token: ThemeToken::DiffAddBg, key: "diff_add_bg", label: "Diff Added Bg", group: ThemeGroup::Diff, allows_reset: true, contrast_against: Some(ThemeToken::Ok) },
    ThemeTokenMeta { token: ThemeToken::DiffDelBg, key: "diff_del_bg", label: "Diff Removed Bg", group: ThemeGroup::Diff, allows_reset: true, contrast_against: Some(ThemeToken::Err) },
    ThemeTokenMeta { token: ThemeToken::ErrBg, key: "err_bg", label: "Error Banner Bg", group: ThemeGroup::Diff, allows_reset: true, contrast_against: Some(ThemeToken::Err) },
    // Syntax Highlighting
    ThemeTokenMeta { token: ThemeToken::SynPlain, key: "syn_plain", label: "Plain Code", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynKw, key: "syn_kw", label: "Keywords", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynType, key: "syn_type", label: "Types", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynStr, key: "syn_str", label: "Strings", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynNum, key: "syn_num", label: "Numbers", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynComment, key: "syn_comment", label: "Comments", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynMacro, key: "syn_macro", label: "Macros & Attrs", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
    ThemeTokenMeta { token: ThemeToken::SynDel, key: "syn_del", label: "Deleted / Danger", group: ThemeGroup::Syntax, allows_reset: false, contrast_against: Some(ThemeToken::CodeBg) },
];

pub fn tokens_in_group(group: ThemeGroup) -> impl Iterator<Item = &'static ThemeTokenMeta> {
    THEME_TOKENS.iter().filter(move |m| m.group == group)
}

impl Theme {
    pub const fn get(&self, token: ThemeToken) -> Color {
        match token {
            ThemeToken::Accent => self.accent,
            ThemeToken::AccentAlt => self.accent_alt,
            ThemeToken::Branch => self.branch,
            ThemeToken::Muted => self.muted,
            ThemeToken::BorderSubtle => self.border_subtle,
            ThemeToken::BorderFocus => self.border_focus,
            ThemeToken::Ok => self.ok,
            ThemeToken::Warn => self.warn,
            ThemeToken::Err => self.err,
            ThemeToken::CodeFg => self.code_fg,
            ThemeToken::TextFg => self.text_fg,
            ThemeToken::SurfaceFg => self.surface_fg,
            ThemeToken::UserFg => self.user_fg,
            ThemeToken::UserBg => self.user_bg,
            ThemeToken::UserBorder => self.user_border,
            ThemeToken::SurfaceBg => self.surface_bg,
            ThemeToken::ToolBorder => self.tool_border,
            ThemeToken::ToolBg => self.tool_bg,
            ThemeToken::ToolAccent => self.tool_accent,
            ThemeToken::ThinkBorder => self.think_border,
            ThemeToken::ThinkFg => self.think_fg,
            ThemeToken::ThinkBg => self.think_bg,
            ThemeToken::SelBg => self.sel_bg,
            ThemeToken::KeyBg => self.key_bg,
            ThemeToken::CodeBg => self.code_bg,
            ThemeToken::DiffAddBg => self.diff_add_bg,
            ThemeToken::DiffDelBg => self.diff_del_bg,
            ThemeToken::ErrBg => self.err_bg,
            ThemeToken::BadgeFg => self.badge_fg,
            ThemeToken::SynPlain => self.syn_plain,
            ThemeToken::SynKw => self.syn_kw,
            ThemeToken::SynType => self.syn_type,
            ThemeToken::SynStr => self.syn_str,
            ThemeToken::SynNum => self.syn_num,
            ThemeToken::SynComment => self.syn_comment,
            ThemeToken::SynMacro => self.syn_macro,
            ThemeToken::SynDel => self.syn_del,
        }
    }

    pub fn set(&mut self, token: ThemeToken, color: Color) {
        match token {
            ThemeToken::Accent => self.accent = color,
            ThemeToken::AccentAlt => self.accent_alt = color,
            ThemeToken::Branch => self.branch = color,
            ThemeToken::Muted => self.muted = color,
            ThemeToken::BorderSubtle => self.border_subtle = color,
            ThemeToken::BorderFocus => self.border_focus = color,
            ThemeToken::Ok => self.ok = color,
            ThemeToken::Warn => self.warn = color,
            ThemeToken::Err => self.err = color,
            ThemeToken::CodeFg => self.code_fg = color,
            ThemeToken::TextFg => self.text_fg = color,
            ThemeToken::SurfaceFg => self.surface_fg = color,
            ThemeToken::UserFg => self.user_fg = color,
            ThemeToken::UserBg => self.user_bg = color,
            ThemeToken::UserBorder => self.user_border = color,
            ThemeToken::SurfaceBg => self.surface_bg = color,
            ThemeToken::ToolBorder => self.tool_border = color,
            ThemeToken::ToolBg => self.tool_bg = color,
            ThemeToken::ToolAccent => self.tool_accent = color,
            ThemeToken::ThinkBorder => self.think_border = color,
            ThemeToken::ThinkFg => self.think_fg = color,
            ThemeToken::ThinkBg => self.think_bg = color,
            ThemeToken::SelBg => self.sel_bg = color,
            ThemeToken::KeyBg => self.key_bg = color,
            ThemeToken::CodeBg => self.code_bg = color,
            ThemeToken::DiffAddBg => self.diff_add_bg = color,
            ThemeToken::DiffDelBg => self.diff_del_bg = color,
            ThemeToken::ErrBg => self.err_bg = color,
            ThemeToken::BadgeFg => self.badge_fg = color,
            ThemeToken::SynPlain => self.syn_plain = color,
            ThemeToken::SynKw => self.syn_kw = color,
            ThemeToken::SynType => self.syn_type = color,
            ThemeToken::SynStr => self.syn_str = color,
            ThemeToken::SynNum => self.syn_num = color,
            ThemeToken::SynComment => self.syn_comment = color,
            ThemeToken::SynMacro => self.syn_macro = color,
            ThemeToken::SynDel => self.syn_del = color,
        }
    }
}

pub fn format_color(c: Color) -> String {
    match c {
        Color::Rgb(r, g, b) => format!("#{r:02X}{g:02X}{b:02X}"),
        Color::Reset => "reset".into(),
        Color::Black => "black".into(),
        Color::Red => "red".into(),
        Color::Green => "green".into(),
        Color::Yellow => "yellow".into(),
        Color::Blue => "blue".into(),
        Color::Magenta => "magenta".into(),
        Color::Cyan => "cyan".into(),
        Color::Gray => "gray".into(),
        Color::DarkGray => "darkgray".into(),
        Color::LightRed => "lightred".into(),
        Color::LightGreen => "lightgreen".into(),
        Color::LightYellow => "lightyellow".into(),
        Color::LightBlue => "lightblue".into(),
        Color::LightMagenta => "lightmagenta".into(),
        Color::LightCyan => "lightcyan".into(),
        Color::White => "white".into(),
        Color::Indexed(n) => format!("ansi:{n}"),
    }
}

pub fn parse_color(raw: &str) -> Option<Color> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "reset" | "default" | "transparent" | "none" => return Some(Color::Reset),
        "black" => return Some(Color::Black),
        "red" => return Some(Color::Red),
        "green" => return Some(Color::Green),
        "yellow" => return Some(Color::Yellow),
        "blue" => return Some(Color::Blue),
        "magenta" => return Some(Color::Magenta),
        "cyan" => return Some(Color::Cyan),
        "gray" | "grey" => return Some(Color::Gray),
        "darkgray" | "darkgrey" | "dark_gray" => return Some(Color::DarkGray),
        "lightred" | "light_red" => return Some(Color::LightRed),
        "lightgreen" | "light_green" => return Some(Color::LightGreen),
        "lightyellow" | "light_yellow" => return Some(Color::LightYellow),
        "lightblue" | "light_blue" => return Some(Color::LightBlue),
        "lightmagenta" | "light_magenta" => return Some(Color::LightMagenta),
        "lightcyan" | "light_cyan" => return Some(Color::LightCyan),
        "white" => return Some(Color::White),
        _ => {}
    }
    if let Some(idx) = lower.strip_prefix("ansi:") {
        return idx.parse::<u8>().ok().map(Color::Indexed);
    }
    let hex = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
        return Some(Color::Rgb(r, g, b));
    }
    if hex.len() == 3 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
        let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
        let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
        return Some(Color::Rgb(r, g, b));
    }
    None
}

pub fn color_to_rgb(c: Color) -> Option<(u8, u8, u8)> {
    match c {
        Color::Rgb(r, g, b) => Some((r, g, b)),
        Color::Black => Some((0, 0, 0)),
        Color::Red => Some((205, 49, 49)),
        Color::Green => Some((13, 188, 121)),
        Color::Yellow => Some((229, 229, 16)),
        Color::Blue => Some((36, 114, 200)),
        Color::Magenta => Some((188, 63, 188)),
        Color::Cyan => Some((17, 168, 205)),
        Color::Gray => Some((204, 204, 204)),
        Color::DarkGray => Some((118, 118, 118)),
        Color::LightRed => Some((241, 76, 76)),
        Color::LightGreen => Some((35, 209, 139)),
        Color::LightYellow => Some((245, 245, 67)),
        Color::LightBlue => Some((59, 142, 234)),
        Color::LightMagenta => Some((214, 112, 214)),
        Color::LightCyan => Some((41, 184, 219)),
        Color::White => Some((255, 255, 255)),
        Color::Reset | Color::Indexed(_) => None,
    }
}

/// Converts sRGB `(0..=255)` to `(hue 0..360, sat 0..=100, light 0..=100)`.
pub fn rgb_to_hsl(r: u8, g: u8, b: u8) -> (u16, u8, u8) {
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let l = (max + min) / 2.0;
    let d = max - min;
    if d < 1e-6 {
        return (0, 0, (l * 100.0).round().clamp(0.0, 100.0) as u8);
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min)
    } else {
        d / (max + min)
    };
    let mut h = if (max - rf).abs() < 1e-6 {
        (gf - bf) / d + if gf < bf { 6.0 } else { 0.0 }
    } else if (max - gf).abs() < 1e-6 {
        (bf - rf) / d + 2.0
    } else {
        (rf - gf) / d + 4.0
    };
    h *= 60.0;
    (
        (h.round() as i32).rem_euclid(360) as u16,
        (s * 100.0).round().clamp(0.0, 100.0) as u8,
        (l * 100.0).round().clamp(0.0, 100.0) as u8,
    )
}

/// Converts `(hue 0..360, sat 0..=100, light 0..=100)` back to sRGB `(0..=255)`.
pub fn hsl_to_rgb(h: u16, s: u8, l: u8) -> (u8, u8, u8) {
    let hf = f32::from(h % 360) / 360.0;
    let sf = f32::from(s.min(100)) / 100.0;
    let lf = f32::from(l.min(100)) / 100.0;
    if sf < 1e-6 {
        let v = (lf * 255.0).round().clamp(0.0, 255.0) as u8;
        return (v, v, v);
    }
    let q = if lf < 0.5 {
        lf * (1.0 + sf)
    } else {
        lf + sf - lf * sf
    };
    let p = 2.0 * lf - q;
    let hue_to_rgb = |mut t: f32| -> f32 {
        if t < 0.0 {
            t += 1.0;
        }
        if t > 1.0 {
            t -= 1.0;
        }
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    let to_u8 = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    (
        to_u8(hue_to_rgb(hf + 1.0 / 3.0)),
        to_u8(hue_to_rgb(hf)),
        to_u8(hue_to_rgb(hf - 1.0 / 3.0)),
    )
}

/// Computes WCAG 2.1 contrast ratio (`1.0..=21.0`) between two sRGB colors.
pub fn wcag_contrast_ratio(a: (u8, u8, u8), b: (u8, u8, u8)) -> f32 {
    let lum = |(r, g, b): (u8, u8, u8)| -> f32 {
        let lin = |c: u8| -> f32 {
            let s = f32::from(c) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    };
    let l1 = lum(a);
    let l2 = lum(b);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}
