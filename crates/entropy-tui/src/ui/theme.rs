//! Adaptive TUI color palette supporting curated truecolor themes (`dark`, `tokyo`, `catppuccin`,
//! `gruvbox`, `synthwave`, `nord`, `rose-pine`, `light`), ANSI-16, and `NO_COLOR`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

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

fn detect_theme_with_name() -> (&'static str, Theme) {
    if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return ("mono", Theme::no_color_palette());
    }
    if let Ok(explicit) = std::env::var("ENTROPY_THEME")
        && let Some(resolved) = resolve_named_theme(&explicit)
    {
        return resolved;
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

thread_local! {
    static LOCAL_THEME_CACHE: std::cell::Cell<(u64, &'static str, Theme)> =
        const { std::cell::Cell::new((0, "dark", Theme::dark_truecolor())) };
}

fn theme_store() -> &'static RwLock<(&'static str, Theme)> {
    THEME_STORE.get_or_init(|| RwLock::new(detect_theme_with_name()))
}

#[inline]
fn cached_theme_entry() -> (&'static str, Theme) {
    let cur_gen = THEME_GEN.load(Ordering::Acquire);
    LOCAL_THEME_CACHE.with(|cell| {
        let (cached_gen, cached_name, cached_theme) = cell.get();
        if cached_gen == cur_gen {
            return (cached_name, cached_theme);
        }
        let guard = theme_store().read().unwrap_or_else(|e| e.into_inner());
        let entry = *guard;
        drop(guard);
        cell.set((cur_gen, entry.0, entry.1));
        entry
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
    cached_theme_entry().1
}

/// Returns the active theme preset name (`"dark"`, `"light"`, `"ansi"`, or `"mono"`).
#[inline]
pub fn active_theme_name() -> &'static str {
    cached_theme_entry().0
}

/// Monotonic counter incremented whenever `/theme` changes the palette (invalidates cached transcript lines).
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

/// Switches the active TUI theme at runtime (`dark`, `tokyo`, `catppuccin`, `gruvbox`, `synthwave`,
/// `light`, `ansi`, `mono`, or `auto`).
pub fn set_theme_by_name(name: &str) -> Result<&'static str, String> {
    let normalized = name.trim().to_ascii_lowercase();
    let next = if matches!(normalized.as_str(), "auto" | "default") {
        detect_theme_with_name()
    } else if let Some(found) = resolve_named_theme(&normalized) {
        found
    } else {
        return Err(format!(
            "Unknown theme `{}`. Use `dark`, `tokyo`, `catppuccin`, `gruvbox`, `synthwave`, `nord`, `rose-pine`, `light`, `ansi`, `mono`, or `auto`.",
            name.trim()
        ));
    };
    let mut guard = theme_store().write().unwrap_or_else(|e| e.into_inner());
    *guard = next;
    THEME_GEN.fetch_add(1, Ordering::Release);
    Ok(next.0)
}
