//! User-remappable keybindings (`[keybindings]` in the user `config.toml`).
//!
//! The effective [`Keymap`] overlays the user's chords on the default chords declared in
//! [`NAMED_ACTIONS`]. Key handlers resolve bound actions through it, and every surface that
//! displays a shortcut (`/keys`, the command palette, footer hints, the queued-prompt strip) reads
//! labels from it, so a remap is reflected everywhere.

use std::collections::{BTreeMap, HashMap};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use entropy::KeybindingSpec;

use super::named_actions::{NAMED_ACTIONS, NamedAction, named_action};

/// Modifiers that take part in chord matching (`HYPER` / `META` and lock states are ignored).
const CHORD_MODIFIERS: KeyModifiers = KeyModifiers::CONTROL
    .union(KeyModifiers::ALT)
    .union(KeyModifiers::SHIFT)
    .union(KeyModifiers::SUPER);

/// A single normalized key chord (key code + modifiers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct KeyChord {
    pub code: KeyCode,
    pub mods: KeyModifiers,
}

impl KeyChord {
    fn normalized(code: KeyCode, mods: KeyModifiers) -> Self {
        let mut mods = mods & CHORD_MODIFIERS;
        let code = match code {
            // `Shift+Tab` arrives as `BackTab` (with or without the SHIFT flag).
            KeyCode::BackTab => {
                mods.remove(KeyModifiers::SHIFT);
                KeyCode::BackTab
            }
            KeyCode::Tab if mods.contains(KeyModifiers::SHIFT) => {
                mods.remove(KeyModifiers::SHIFT);
                KeyCode::BackTab
            }
            KeyCode::Char(c) if c.is_ascii_uppercase() => {
                mods.insert(KeyModifiers::SHIFT);
                KeyCode::Char(c.to_ascii_lowercase())
            }
            // Shifted symbols (`?`, `!`, …) already encode Shift in the character itself.
            KeyCode::Char(c) if !c.is_alphabetic() => {
                mods.remove(KeyModifiers::SHIFT);
                KeyCode::Char(c)
            }
            other => other,
        };
        Self { code, mods }
    }

    /// Normalizes a terminal key event for binding lookup.
    pub(crate) fn from_event(key: KeyEvent) -> Self {
        let mut mods = key.modifiers;
        // Windows reports AltGr as Ctrl+Alt: AltGr-composed characters are plain text.
        if cfg!(windows)
            && matches!(key.code, KeyCode::Char(_))
            && mods.contains(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            mods.remove(KeyModifiers::CONTROL | KeyModifiers::ALT);
        }
        Self::normalized(key.code, mods)
    }

    /// Parses a chord written in config syntax, e.g. `ctrl+shift+b`, `alt+a`, `f6`, `?`.
    ///
    /// Modifiers: `ctrl`/`control`, `alt`/`opt`/`option`/`meta`, `shift`, `super`/`cmd`/`command`/`win`.
    /// Display labels such as `Ctrl+↑`, `Opt+P` or `Shift+Tab` parse back to the same chord.
    pub(crate) fn parse(spec: &str) -> Result<Self, String> {
        let spec = spec.trim();
        if spec.is_empty() {
            return Err("empty chord".into());
        }
        // A trailing `+` is the plus key itself (`ctrl++`).
        let (mod_part, key_part) = if spec == "+" {
            ("", "+")
        } else if let Some(prefix) = spec.strip_suffix("++") {
            (prefix, "+")
        } else {
            match spec.rsplit_once('+') {
                Some((_, "")) => {
                    return Err(format!("missing key after `+` in `{spec}`"));
                }
                Some((mods, key)) => (mods, key),
                None => ("", spec),
            }
        };
        let mut mods = KeyModifiers::NONE;
        if !mod_part.is_empty() {
            for raw in mod_part.split('+') {
                let m = raw.trim().to_ascii_lowercase();
                mods |= match m.as_str() {
                    "ctrl" | "control" | "ctl" => KeyModifiers::CONTROL,
                    "alt" | "opt" | "option" | "meta" => KeyModifiers::ALT,
                    "shift" => KeyModifiers::SHIFT,
                    "super" | "cmd" | "command" | "win" => KeyModifiers::SUPER,
                    "" => return Err(format!("empty modifier in `{spec}`")),
                    _ => {
                        return Err(format!(
                            "unknown modifier `{}` (expected ctrl, alt/opt/option, shift, or super/cmd)",
                            raw.trim()
                        ));
                    }
                };
            }
        }
        let code = parse_key_name(key_part.trim())?;
        Ok(Self::normalized(code, mods))
    }

    /// `true` for plain printable characters (no Ctrl/Alt/Super): these only trigger an action
    /// while the composer is empty, so they can still be typed into a message.
    pub(crate) fn is_text_char(self) -> bool {
        matches!(self.code, KeyCode::Char(_))
            && !self
                .mods
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT | KeyModifiers::SUPER)
    }

    /// `true` when the chord needs the kitty keyboard protocol (or `modifyOtherKeys`) to be
    /// distinguishable from another key on legacy terminals (e.g. `Ctrl+Enter`, `Ctrl+Shift+B`).
    pub(crate) fn needs_enhanced_keyboard(self) -> bool {
        let ctrl_or_super = self
            .mods
            .intersects(KeyModifiers::CONTROL | KeyModifiers::SUPER);
        match self.code {
            KeyCode::Enter | KeyCode::Tab | KeyCode::Backspace | KeyCode::Esc => {
                ctrl_or_super || self.mods.contains(KeyModifiers::SHIFT)
            }
            KeyCode::Char(_) => {
                self.mods.contains(KeyModifiers::SUPER)
                    || (self.mods.contains(KeyModifiers::CONTROL)
                        && self.mods.contains(KeyModifiers::SHIFT))
            }
            _ => false,
        }
    }

    /// Human-readable label, e.g. `Ctrl+B`, `Alt+P` (`Opt+P` on macOS), `Shift+Tab`, `F6`.
    pub(crate) fn label(self) -> String {
        let mac = cfg!(target_os = "macos");
        let mut out = String::new();
        if self.mods.contains(KeyModifiers::CONTROL) {
            out.push_str("Ctrl+");
        }
        if self.mods.contains(KeyModifiers::ALT) {
            out.push_str(if mac { "Opt+" } else { "Alt+" });
        }
        if self.mods.contains(KeyModifiers::SHIFT) {
            out.push_str("Shift+");
        }
        if self.mods.contains(KeyModifiers::SUPER) {
            out.push_str(if mac { "Cmd+" } else { "Super+" });
        }
        match self.code {
            KeyCode::Char(' ') => out.push_str("Space"),
            KeyCode::Char(c) => out.extend(c.to_uppercase()),
            KeyCode::F(n) => out.push_str(&format!("F{n}")),
            KeyCode::Enter => out.push_str("Enter"),
            KeyCode::Tab => out.push_str("Tab"),
            KeyCode::BackTab => out.push_str("Shift+Tab"),
            KeyCode::Esc => out.push_str("Esc"),
            KeyCode::Backspace => out.push_str("Backspace"),
            KeyCode::Delete => out.push_str("Del"),
            KeyCode::Insert => out.push_str("Ins"),
            KeyCode::Up => out.push('↑'),
            KeyCode::Down => out.push('↓'),
            KeyCode::Left => out.push('←'),
            KeyCode::Right => out.push('→'),
            KeyCode::Home => out.push_str("Home"),
            KeyCode::End => out.push_str("End"),
            KeyCode::PageUp => out.push_str("PgUp"),
            KeyCode::PageDown => out.push_str("PgDn"),
            other => out.push_str(&format!("{other:?}")),
        }
        out
    }
}

fn parse_key_name(name: &str) -> Result<KeyCode, String> {
    let mut chars = name.chars();
    if let (Some(c), None) = (chars.next(), chars.clone().next()) {
        return Ok(match c {
            '↑' => KeyCode::Up,
            '↓' => KeyCode::Down,
            '←' => KeyCode::Left,
            '→' => KeyCode::Right,
            c if c.is_control() => {
                return Err(format!("unsupported control character in `{name}`"));
            }
            c => KeyCode::Char(c.to_ascii_lowercase()),
        });
    }
    let lower = name.to_ascii_lowercase();
    Ok(match lower.as_str() {
        "enter" | "return" | "cr" => KeyCode::Enter,
        "tab" => KeyCode::Tab,
        "backtab" => KeyCode::BackTab,
        "esc" | "escape" => KeyCode::Esc,
        "space" | "spacebar" => KeyCode::Char(' '),
        "plus" => KeyCode::Char('+'),
        "minus" => KeyCode::Char('-'),
        "backspace" | "bs" => KeyCode::Backspace,
        "delete" | "del" => KeyCode::Delete,
        "insert" | "ins" => KeyCode::Insert,
        "up" => KeyCode::Up,
        "down" => KeyCode::Down,
        "left" => KeyCode::Left,
        "right" => KeyCode::Right,
        "home" => KeyCode::Home,
        "end" => KeyCode::End,
        "pageup" | "pgup" => KeyCode::PageUp,
        "pagedown" | "pgdn" | "pgdown" => KeyCode::PageDown,
        _ => {
            if let Some(n) = lower.strip_prefix('f').and_then(|n| n.parse::<u8>().ok())
                && (1..=24).contains(&n)
            {
                return Ok(KeyCode::F(n));
            }
            return Err(format!(
                "unknown key `{name}` (expected a letter, digit, symbol, enter, tab, esc, space, backspace, delete, insert, up/down/left/right, home/end, pageup/pagedown, or f1–f24)"
            ));
        }
    })
}

/// Default macOS terminals (without "Use Option as Meta") send composed characters instead of
/// `Alt+<letter>`: Opt+P -> `π`, Opt+M -> `µ` (US) or `’` (Nordic layouts), Opt+R -> `®`,
/// Opt+T -> `†`, Opt+B -> `∫`, Opt+F -> `ƒ`, Opt+D -> `∂`. Enabled by default on macOS and opt-in
/// (`macos_option_shortcuts = true`) elsewhere. Deliberately excludes `ç` / `ß`, which are typed
/// directly in prose.
pub(crate) fn macos_option_alias(key: KeyEvent) -> Option<KeyChord> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    let letter = match key.code {
        KeyCode::Char('π' | '∏') => 'p',
        KeyCode::Char('µ' | 'μ' | '’') => 'm',
        KeyCode::Char('®') => 'r',
        KeyCode::Char('†') => 't',
        KeyCode::Char('∫') => 'b',
        KeyCode::Char('ƒ') => 'f',
        KeyCode::Char('∂') => 'd',
        _ => return None,
    };
    Some(KeyChord::normalized(
        KeyCode::Char(letter),
        KeyModifiers::ALT,
    ))
}

/// Chords that are never remappable: `Enter` submits, `Esc` stops / cancels, `Ctrl+C` stops /
/// clears / quits. Binding them could leave a session impossible to submit or interrupt.
fn reserved_reason(chord: KeyChord) -> Option<&'static str> {
    match (chord.code, chord.mods) {
        (KeyCode::Enter, KeyModifiers::NONE) => Some("submits the prompt"),
        (KeyCode::Esc, KeyModifiers::NONE) => Some("stops the turn and cancels popups"),
        (KeyCode::Char('c'), KeyModifiers::CONTROL) => Some("stops, clears, and quits"),
        _ => None,
    }
}

/// Built-in (non-remappable) composer editing keys, used to warn when a binding shadows one.
const INTRINSIC_KEYS: &[(&str, &str)] = &[
    ("ctrl+a", "move to line start"),
    ("ctrl+e", "move to line end"),
    ("ctrl+j", "insert newline"),
    ("ctrl+k", "delete to line end"),
    ("ctrl+u", "delete to line start / scroll up"),
    ("ctrl+d", "delete character / scroll down"),
    ("ctrl+w", "delete previous word"),
    ("ctrl+z", "undo"),
    ("ctrl+y", "redo"),
    ("ctrl+n", "next autocomplete suggestion"),
    ("ctrl+left", "move word left"),
    ("ctrl+right", "move word right"),
    ("ctrl+backspace", "delete previous word"),
    ("ctrl+delete", "delete next word"),
    ("ctrl+home", "scroll to top"),
    ("ctrl+end", "scroll to bottom"),
    ("alt+b", "move word left"),
    ("alt+f", "move word right"),
    ("alt+d", "delete next word"),
    ("alt+left", "move word left"),
    ("alt+right", "move word right"),
    ("alt+backspace", "delete previous word"),
    ("alt+down", "jump to next user message"),
    ("alt+enter", "queue follow-up / insert newline"),
    ("shift+enter", "insert newline"),
    ("shift+up", "scroll up"),
    ("shift+down", "scroll down"),
    ("tab", "accept autocomplete"),
    ("backspace", "delete character"),
    ("delete", "delete character"),
    ("up", "history / cursor up"),
    ("down", "history / cursor down"),
    ("left", "cursor left"),
    ("right", "cursor right"),
    ("home", "line start"),
    ("end", "line end"),
    ("pageup", "scroll up"),
    ("pagedown", "scroll down"),
];

fn intrinsic_description(chord: KeyChord) -> Option<&'static str> {
    INTRINSIC_KEYS
        .iter()
        .find(|(spec, _)| KeyChord::parse(spec).is_ok_and(|c| c == chord))
        .map(|&(_, desc)| desc)
}

/// Effective keybinding map: defaults from [`NAMED_ACTIONS`] overlaid with user `[keybindings]`.
#[derive(Debug, Clone)]
pub(crate) struct Keymap {
    /// The `[keybindings]` table this map was built from (rebuild when the config changes).
    source: BTreeMap<String, KeybindingSpec>,
    /// Effective chords per action, indexed like [`NAMED_ACTIONS`].
    chords: Vec<Vec<KeyChord>>,
    lookup: HashMap<KeyChord, usize>,
    /// Validation and conflict warnings produced while building the map.
    pub warnings: Vec<String>,
}

impl Default for Keymap {
    fn default() -> Self {
        Self::from_config(&BTreeMap::new())
    }
}

fn parse_default_chords(action: &NamedAction) -> Vec<KeyChord> {
    action
        .keys
        .iter()
        .filter_map(|spec| KeyChord::parse(spec).ok())
        .collect()
}

fn labels(chords: &[KeyChord]) -> String {
    if chords.is_empty() {
        return "unbound".into();
    }
    chords
        .iter()
        .map(|c| c.label())
        .collect::<Vec<_>>()
        .join(" / ")
}

fn suggest_action_id(id: &str) -> Option<&'static str> {
    let lower = id.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    if let Some(action) = named_action(&lower) {
        return Some(action.id);
    }
    let mut candidates = NAMED_ACTIONS
        .iter()
        .filter(|a| a.id.starts_with(&lower) || lower.starts_with(a.id) || a.id.contains(&lower));
    if let (Some(only), None) = (candidates.next(), candidates.next()) {
        return Some(only.id);
    }
    // Fall back to the closest id within a small typo distance.
    NAMED_ACTIONS
        .iter()
        .map(|a| (edit_distance(&lower, a.id), a.id))
        .filter(|&(dist, _)| dist <= 2)
        .min_by_key(|&(dist, _)| dist)
        .map(|(_, id)| id)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

impl Keymap {
    /// Builds the effective keymap from the user `[keybindings]` table.
    pub(crate) fn from_config(source: &BTreeMap<String, KeybindingSpec>) -> Self {
        let defaults: Vec<Vec<KeyChord>> = NAMED_ACTIONS.iter().map(parse_default_chords).collect();
        let mut chords = defaults.clone();
        let mut customized = vec![false; NAMED_ACTIONS.len()];
        let mut warnings = Vec::new();

        for (id, spec) in source {
            let Some(idx) = NAMED_ACTIONS.iter().position(|a| a.id == id.as_str()) else {
                let hint = suggest_action_id(id)
                    .map(|s| format!(" — did you mean `{s}`?"))
                    .unwrap_or_else(|| " (see `/keys` or the `/palette` action ids)".into());
                warnings.push(format!(
                    "Unknown keybinding action `{id}` in `[keybindings]`{hint}"
                ));
                continue;
            };
            let default_label = labels(&defaults[idx]);
            let entries = match spec.chords() {
                Ok(entries) => entries,
                Err(err) => {
                    warnings.push(format!(
                        "Invalid `[keybindings] {id}`: {err}; keeping default ({default_label})."
                    ));
                    continue;
                }
            };
            let unbind = entries
                .iter()
                .all(|e| e.trim().is_empty() || e.trim().eq_ignore_ascii_case("none"));
            if unbind {
                chords[idx].clear();
                customized[idx] = true;
                continue;
            }
            let mut parsed = Vec::new();
            let mut error = None;
            for raw in entries {
                let raw = raw.trim();
                if raw.is_empty() || raw.eq_ignore_ascii_case("none") {
                    continue;
                }
                match KeyChord::parse(raw) {
                    Ok(chord) => {
                        if let Some(reason) = reserved_reason(chord) {
                            error = Some(format!(
                                "`{raw}` is reserved ({} {reason}) and can't be rebound",
                                chord.label()
                            ));
                            break;
                        }
                        if !parsed.contains(&chord) {
                            parsed.push(chord);
                        }
                    }
                    Err(err) => {
                        error = Some(format!("`{raw}`: {err}"));
                        break;
                    }
                }
            }
            if let Some(err) = error {
                warnings.push(format!(
                    "Invalid `[keybindings] {id}` {err}; keeping default ({default_label})."
                ));
                continue;
            }
            chords[idx] = parsed;
            customized[idx] = true;
        }

        // Resolve chord ownership: user-configured actions first (table order), then defaults.
        let mut lookup: HashMap<KeyChord, usize> = HashMap::new();
        for pass_customized in [true, false] {
            for idx in 0..NAMED_ACTIONS.len() {
                if customized[idx] != pass_customized {
                    continue;
                }
                let action = &NAMED_ACTIONS[idx];
                chords[idx].retain(|&chord| match lookup.get(&chord) {
                    None => {
                        lookup.insert(chord, idx);
                        true
                    }
                    Some(&owner) => {
                        let owner_id = NAMED_ACTIONS[owner].id;
                        let label = chord.label();
                        if pass_customized {
                            warnings.push(format!(
                                "Keybinding conflict: {label} is bound to both `{owner_id}` and `{}` in `[keybindings]`; using `{owner_id}`.",
                                action.id
                            ));
                        } else {
                            warnings.push(format!(
                                "Keybinding {label} now runs `{owner_id}`, replacing its default action `{}` (bind `{}` explicitly, or set it to `[]`, to silence this).",
                                action.id, action.id
                            ));
                        }
                        false
                    }
                });
            }
        }

        // Warn when a user chord shadows a built-in editing key or is a plain typed character.
        for idx in 0..NAMED_ACTIONS.len() {
            if !customized[idx] {
                continue;
            }
            let action = &NAMED_ACTIONS[idx];
            for &chord in &chords[idx] {
                if defaults[idx].contains(&chord) {
                    continue;
                }
                if let Some(desc) = intrinsic_description(chord) {
                    warnings.push(format!(
                        "Keybinding {} for `{}` shadows the built-in editing key ({desc}); the binding takes precedence.",
                        chord.label(),
                        action.id
                    ));
                } else if chord.is_text_char() {
                    warnings.push(format!(
                        "Keybinding {} for `{}` is a plain character: it only triggers while the composer is empty, so messages can't start with it.",
                        chord.label(),
                        action.id
                    ));
                }
            }
        }

        Self {
            source: source.clone(),
            chords,
            lookup,
            warnings,
        }
    }

    /// `true` when this map was built from exactly this `[keybindings]` table.
    pub(crate) fn is_built_from(&self, source: &BTreeMap<String, KeybindingSpec>) -> bool {
        &self.source == source
    }

    fn index(id: &str) -> Option<usize> {
        NAMED_ACTIONS.iter().position(|a| a.id == id)
    }

    /// Effective chords bound to `id` (empty when unbound or unknown).
    pub(crate) fn chords(&self, id: &str) -> &[KeyChord] {
        Self::index(id).map_or(&[], |idx| self.chords[idx].as_slice())
    }

    /// Full display for `id`: non-remappable keys (e.g. `Esc×2`) plus effective chords joined
    /// with ` / ` (empty when the action has no keys at all).
    pub(crate) fn label(&self, id: &str) -> String {
        let fixed = named_action(id).map_or(&[][..], |a| a.fixed_keys);
        fixed
            .iter()
            .map(|s| (*s).to_string())
            .chain(self.chords(id).iter().map(|c| c.label()))
            .collect::<Vec<_>>()
            .join(" / ")
    }

    /// Single most portable chord label for compact hints (prefers chords that also work on
    /// legacy terminals, e.g. `Ctrl+X` over `Ctrl+Enter`); `None` when unbound.
    pub(crate) fn hint(&self, id: &str) -> Option<String> {
        let chords = self.chords(id);
        chords
            .iter()
            .find(|c| !c.needs_enhanced_keyboard())
            .or_else(|| chords.first())
            .map(|c| c.label())
    }

    /// Resolves a key event to its bound action. With `macos_option_chars`, composed Option
    /// characters (`π`, `µ`, …) resolve like their `Alt+<letter>` chord when that chord is bound.
    pub(crate) fn lookup(
        &self,
        key: KeyEvent,
        macos_option_chars: bool,
    ) -> Option<&'static NamedAction> {
        let chord = KeyChord::from_event(key);
        if let Some(&idx) = self.lookup.get(&chord) {
            return Some(&NAMED_ACTIONS[idx]);
        }
        // Legacy terminals report `Alt+P` with Caps Lock on (or `Alt+Shift+P`) as an uppercase
        // `Char('P')`, which normalizes to `alt+shift+p`. When nothing is bound to that shifted
        // chord, resolve it like the unshifted one, as the pre-keymap Alt shortcuts did. Limited
        // to plain Alt chords so `Ctrl+Shift+<letter>` stays distinct from `Ctrl+<letter>`.
        if let KeyCode::Char(c) = key.code
            && c.is_ascii_uppercase()
            && chord.mods.contains(KeyModifiers::ALT)
            && !chord
                .mods
                .intersects(KeyModifiers::CONTROL | KeyModifiers::SUPER)
        {
            let unshifted = KeyChord {
                code: chord.code,
                mods: chord.mods - KeyModifiers::SHIFT,
            };
            if let Some(&idx) = self.lookup.get(&unshifted) {
                return Some(&NAMED_ACTIONS[idx]);
            }
        }
        if macos_option_chars && let Some(alias) = macos_option_alias(key) {
            return self.lookup.get(&alias).map(|&idx| &NAMED_ACTIONS[idx]);
        }
        None
    }

    /// Like [`Self::lookup`] but ignores plain-character chords; used where typed characters
    /// belong to an input (overlay filters, approval prompts) or before overlays are dispatched.
    pub(crate) fn lookup_modified(
        &self,
        key: KeyEvent,
        macos_option_chars: bool,
    ) -> Option<&'static NamedAction> {
        if KeyChord::from_event(key).is_text_char() && macos_option_alias(key).is_none() {
            return None;
        }
        self.lookup(key, macos_option_chars)
    }

    /// `true` when `key` (ignoring plain-character chords) triggers action `id`.
    pub(crate) fn is_bound(&self, key: KeyEvent, id: &str, macos_option_chars: bool) -> bool {
        self.lookup_modified(key, macos_option_chars)
            .is_some_and(|a| a.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chord(spec: &str) -> KeyChord {
        KeyChord::parse(spec).unwrap()
    }

    fn key(code: KeyCode, mods: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, mods)
    }

    fn bindings(json: serde_json::Value) -> BTreeMap<String, KeybindingSpec> {
        serde_json::from_value(json).unwrap()
    }

    fn keymap(json: serde_json::Value) -> Keymap {
        Keymap::from_config(&bindings(json))
    }

    #[test]
    fn parses_modifiers_aliases_and_key_names() {
        assert_eq!(
            chord("ctrl+shift+b"),
            KeyChord::normalized(
                KeyCode::Char('b'),
                KeyModifiers::CONTROL | KeyModifiers::SHIFT
            )
        );
        assert_eq!(chord("Opt+A"), chord("alt+a"));
        assert_eq!(chord("option+a"), chord("alt+a"));
        assert_eq!(
            chord("cmd+k"),
            KeyChord::normalized(KeyCode::Char('k'), KeyModifiers::SUPER)
        );
        assert_eq!(chord("F6").code, KeyCode::F(6));
        assert_eq!(chord("f12").code, KeyCode::F(12));
        assert_eq!(chord("shift+tab").code, KeyCode::BackTab);
        assert_eq!(chord("shift+tab").mods, KeyModifiers::NONE);
        assert_eq!(
            chord("ctrl+enter"),
            KeyChord::normalized(KeyCode::Enter, KeyModifiers::CONTROL)
        );
        assert_eq!(chord("ctrl+↑"), chord("ctrl+up"));
        assert_eq!(chord("pgdn").code, KeyCode::PageDown);
        assert_eq!(chord("space").code, KeyCode::Char(' '));
        assert_eq!(chord("ctrl++").code, KeyCode::Char('+'));
        assert_eq!(chord("?").code, KeyCode::Char('?'));
        assert_eq!(chord("5").code, KeyCode::Char('5'));
    }

    #[test]
    fn rejects_invalid_chords_with_clear_messages() {
        assert!(KeyChord::parse("").unwrap_err().contains("empty"));
        assert!(
            KeyChord::parse("ctrl+")
                .unwrap_err()
                .contains("missing key")
        );
        assert!(
            KeyChord::parse("hyper+a")
                .unwrap_err()
                .contains("unknown modifier `hyper`")
        );
        assert!(
            KeyChord::parse("ctrl+banana")
                .unwrap_err()
                .contains("unknown key `banana`")
        );
        assert!(KeyChord::parse("f25").unwrap_err().contains("unknown key"));
        assert!(KeyChord::parse("ctrl++a").is_err());
    }

    #[test]
    fn labels_round_trip_through_the_parser() {
        for spec in [
            "ctrl+b",
            "alt+p",
            "shift+tab",
            "ctrl+up",
            "alt+up",
            "f6",
            "?",
            "ctrl+enter",
            "ctrl+shift+b",
            "super+k",
            "space",
            "pageup",
            "ctrl+alt+delete",
        ] {
            let c = chord(spec);
            assert_eq!(
                KeyChord::parse(&c.label()).unwrap(),
                c,
                "{spec} -> {}",
                c.label()
            );
        }
        assert_eq!(chord("ctrl+b").label(), "Ctrl+B");
        assert_eq!(chord("shift+tab").label(), "Shift+Tab");
        assert_eq!(chord("ctrl+up").label(), "Ctrl+↑");
    }

    #[test]
    fn normalizes_terminal_events() {
        // Uppercase letters imply Shift; shifted symbols drop the redundant flag.
        assert_eq!(
            KeyChord::from_event(key(
                KeyCode::Char('B'),
                KeyModifiers::CONTROL | KeyModifiers::SHIFT
            )),
            chord("ctrl+shift+b")
        );
        assert_eq!(
            KeyChord::from_event(key(KeyCode::Char('B'), KeyModifiers::CONTROL)),
            chord("ctrl+shift+b")
        );
        assert_eq!(
            KeyChord::from_event(key(KeyCode::Char('?'), KeyModifiers::SHIFT)),
            chord("?")
        );
        assert_eq!(
            KeyChord::from_event(key(KeyCode::BackTab, KeyModifiers::SHIFT)),
            chord("shift+tab")
        );
    }

    #[test]
    fn default_bindings_parse_and_never_conflict() {
        for action in NAMED_ACTIONS {
            for spec in action.keys {
                assert!(
                    KeyChord::parse(spec).is_ok(),
                    "`{}` default `{spec}` must parse",
                    action.id
                );
            }
        }
        let map = Keymap::default();
        assert!(map.warnings.is_empty(), "{:?}", map.warnings);
        assert_eq!(map.label("open_commands_view"), "Ctrl+B / F6");
        assert_eq!(map.label("open_rewind"), "Esc×2");
        assert_eq!(map.label("open_theme_picker"), "");
        assert_eq!(map.hint("send_now").as_deref(), Some("Ctrl+X"));
        let ctrl_b = key(KeyCode::Char('b'), KeyModifiers::CONTROL);
        assert_eq!(
            map.lookup(ctrl_b, false).map(|a| a.id),
            Some("open_commands_view")
        );
        assert_eq!(
            map.lookup(key(KeyCode::Char('p'), KeyModifiers::CONTROL), false)
                .map(|a| a.id),
            Some("open_command_palette")
        );
    }

    #[test]
    fn user_bindings_replace_defaults_and_unbind() {
        let source = serde_json::json!({
            "open_commands_view": ["ctrl+shift+b", "f6"],
            "open_subagents": "alt+a",
            "toggle_sidebar": [],
            "open_sessions": "none",
        });
        let map = keymap(source.clone());
        assert!(map.warnings.is_empty(), "{:?}", map.warnings);
        let ctrl_b = key(KeyCode::Char('b'), KeyModifiers::CONTROL);
        assert!(map.lookup(ctrl_b, false).is_none());
        let ctrl_shift_b = key(
            KeyCode::Char('B'),
            KeyModifiers::CONTROL | KeyModifiers::SHIFT,
        );
        assert_eq!(
            map.lookup(ctrl_shift_b, false).map(|a| a.id),
            Some("open_commands_view")
        );
        assert!(
            map.lookup(key(KeyCode::Char('a'), KeyModifiers::CONTROL), false)
                .is_none()
        );
        assert_eq!(
            map.lookup(key(KeyCode::Char('a'), KeyModifiers::ALT), false)
                .map(|a| a.id),
            Some("open_subagents")
        );
        assert!(
            map.lookup(key(KeyCode::F(7), KeyModifiers::NONE), false)
                .is_none()
        );
        assert_eq!(map.label("open_commands_view"), "Ctrl+Shift+B / F6");
        assert_eq!(map.label("toggle_sidebar"), "");
        assert_eq!(map.hint("open_commands_view").as_deref(), Some("F6"));
        assert!(map.hint("open_sessions").is_none());
        assert!(map.is_built_from(&bindings(source)));
        assert!(!map.is_built_from(&BTreeMap::new()));
    }

    #[test]
    fn invalid_entries_warn_and_keep_the_default() {
        let map = keymap(serde_json::json!({
            "open_commands_view": ["ctrl+banana"],
            "open_subagents": 5,
            "toggle_thinking": "enter",
            "open_comands_view": "f6",
            "open_commands": "f6",
        }));
        assert_eq!(map.label("open_commands_view"), "Ctrl+B / F6");
        assert_eq!(map.label("open_subagents"), "Ctrl+A");
        assert_eq!(map.label("toggle_thinking"), "Ctrl+T");
        let all = map.warnings.join("\n");
        assert!(
            all.contains("unknown key `banana`") && all.contains("keeping default (Ctrl+B / F6)"),
            "{all}"
        );
        assert!(
            all.contains("open_subagents") && all.contains("integer"),
            "{all}"
        );
        assert!(all.contains("reserved"), "{all}");
        assert!(
            all.contains("Unknown keybinding action `open_comands_view`"),
            "{all}"
        );
        assert!(
            all.contains("Unknown keybinding action `open_commands`"),
            "{all}"
        );
        assert_eq!(
            all.matches("did you mean `open_commands_view`").count(),
            2,
            "{all}"
        );
    }

    #[test]
    fn detects_conflicts_and_intrinsic_shadowing() {
        // Taking over another action's default chord: the user binding wins, with a warning.
        let map = keymap(serde_json::json!({ "open_sessions": "ctrl+b" }));
        let ctrl_b = key(KeyCode::Char('b'), KeyModifiers::CONTROL);
        assert_eq!(
            map.lookup(ctrl_b, false).map(|a| a.id),
            Some("open_sessions")
        );
        assert_eq!(map.label("open_commands_view"), "F6");
        assert!(
            map.warnings
                .iter()
                .any(|w| w.contains("replacing its default action `open_commands_view`"))
        );

        // Two user bindings on the same chord: the first in table order wins.
        let map =
            keymap(serde_json::json!({ "toggle_thinking": "f10", "toggle_plan_mode": "f10" }));
        let f10 = key(KeyCode::F(10), KeyModifiers::NONE);
        assert_eq!(
            map.lookup(f10, false).map(|a| a.id),
            Some("toggle_plan_mode")
        );
        assert!(map.warnings.iter().any(|w| w.contains("bound to both")));

        // Shadowing an editing key or binding a plain character warns.
        let map = keymap(serde_json::json!({ "open_sessions": "ctrl+k", "open_threads": "t" }));
        assert!(
            map.warnings
                .iter()
                .any(|w| w.contains("shadows the built-in editing key"))
        );
        assert!(map.warnings.iter().any(|w| w.contains("plain character")));
    }

    #[test]
    fn uppercase_alt_letters_fall_back_to_the_unshifted_binding() {
        let map = Keymap::default();
        // Caps Lock on a legacy terminal: `Char('P')` + ALT, no SHIFT flag.
        let caps_alt_p = key(KeyCode::Char('P'), KeyModifiers::ALT);
        assert_eq!(
            map.lookup(caps_alt_p, false).map(|a| a.id),
            Some("open_provider_picker")
        );
        assert!(map.is_bound(caps_alt_p, "open_provider_picker", false));
        // Alt+Shift+P with nothing bound to the shifted chord.
        let alt_shift_p = key(KeyCode::Char('P'), KeyModifiers::ALT | KeyModifiers::SHIFT);
        assert_eq!(
            map.lookup(alt_shift_p, false).map(|a| a.id),
            Some("open_provider_picker")
        );
        for (ch, id) in [
            ('M', "open_model_picker"),
            ('R', "open_reasoning_picker"),
            ('C', "open_commands_view"),
        ] {
            let found = map
                .lookup(key(KeyCode::Char(ch), KeyModifiers::ALT), false)
                .map(|a| a.id);
            let expected = map
                .lookup(
                    key(KeyCode::Char(ch.to_ascii_lowercase()), KeyModifiers::ALT),
                    false,
                )
                .map(|a| a.id);
            assert!(expected.is_some(), "alt+{ch} unbound ({id}?)");
            assert_eq!(found, expected, "alt+{ch}");
        }
        // An explicit binding on the shifted chord wins over the fallback.
        let map = keymap(serde_json::json!({ "open_model_picker": "alt+shift+p" }));
        assert_eq!(
            map.lookup(alt_shift_p, false).map(|a| a.id),
            Some("open_model_picker")
        );
        assert_eq!(
            map.lookup(key(KeyCode::Char('p'), KeyModifiers::ALT), false)
                .map(|a| a.id),
            Some("open_provider_picker")
        );
        // Ctrl+Shift+<letter> stays distinct from Ctrl+<letter>, and plain uppercase is text.
        let map = Keymap::default();
        assert!(
            map.lookup(
                key(
                    KeyCode::Char('T'),
                    KeyModifiers::CONTROL | KeyModifiers::SHIFT
                ),
                false
            )
            .is_none()
        );
        assert!(
            map.lookup(key(KeyCode::Char('P'), KeyModifiers::NONE), false)
                .is_none()
        );
    }

    #[test]
    fn macos_option_characters_follow_the_alt_binding() {
        let map = Keymap::default();
        let pi = key(KeyCode::Char('π'), KeyModifiers::NONE);
        assert_eq!(
            map.lookup(pi, true).map(|a| a.id),
            Some("open_provider_picker")
        );
        assert!(map.lookup(pi, false).is_none());
        let nordic = key(KeyCode::Char('’'), KeyModifiers::ALT);
        assert_eq!(
            map.lookup(nordic, true).map(|a| a.id),
            Some("open_model_picker")
        );
        for ch in ['ç', 'ß'] {
            assert!(
                map.lookup(key(KeyCode::Char(ch), KeyModifiers::NONE), true)
                    .is_none()
            );
        }
        // Remapping the Alt chord away also releases the composed character.
        let map = keymap(serde_json::json!({ "open_provider_picker": "f2" }));
        assert!(map.lookup(pi, true).is_none());
        assert!(
            map.lookup_modified(key(KeyCode::Char('?'), KeyModifiers::NONE), false)
                .is_none()
        );
        assert_eq!(
            Keymap::default()
                .lookup(key(KeyCode::Char('?'), KeyModifiers::NONE), false)
                .map(|a| a.id),
            Some("open_shortcuts")
        );
    }
}

#[cfg(test)]
mod schema_tests {
    use super::NAMED_ACTIONS;

    #[test]
    fn config_schema_lists_every_keybinding_action_id() {
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../../../../docs/config.schema.json")).unwrap();
        let ids: Vec<&str> = schema["properties"]["keybindings"]["propertyNames"]["enum"]
            .as_array()
            .expect("keybindings.propertyNames.enum")
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let mut expected: Vec<&str> = NAMED_ACTIONS.iter().map(|a| a.id).collect();
        let mut actual = ids.clone();
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(
            actual, expected,
            "docs/config.schema.json keybinding ids out of sync"
        );
    }
}
