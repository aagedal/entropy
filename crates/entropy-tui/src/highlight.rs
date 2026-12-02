//! Zero-dependency lightweight syntax highlighter for fenced code blocks in the TUI.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;

const CODE_BG: Color = Color::Rgb(17, 20, 26);
const CODE_PLAIN: Color = Color::Rgb(218, 224, 234);
const CODE_KW: Color = Color::Rgb(198, 134, 245);      // Soft violet for keywords
const CODE_TYPE: Color = Color::Rgb(110, 206, 214);    // Cyan for types/builtins
const CODE_STR: Color = Color::Rgb(146, 214, 152);     // Soft green for strings
const CODE_NUM: Color = Color::Rgb(242, 184, 114);     // Amber for numbers/booleans
const CODE_COMMENT: Color = Color::Rgb(110, 120, 136); // Dim slate for comments
const CODE_MACRO: Color = Color::Rgb(122, 178, 255);   // Sky blue for macros/keys/attrs
const CODE_DEL: Color = Color::Rgb(240, 113, 103);     // Red for diff -

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Rust,
    Python,
    JsTs,
    Json,
    Toml,
    Shell,
    Sql,
    Diff,
    Generic,
}

pub fn detect_lang(label: &str) -> Lang {
    let trimmed = label.trim();
    if trimmed.eq_ignore_ascii_case("rs") || trimmed.eq_ignore_ascii_case("rust") {
        Lang::Rust
    } else if trimmed.eq_ignore_ascii_case("py") || trimmed.eq_ignore_ascii_case("python") {
        Lang::Python
    } else if trimmed.eq_ignore_ascii_case("js")
        || trimmed.eq_ignore_ascii_case("jsx")
        || trimmed.eq_ignore_ascii_case("ts")
        || trimmed.eq_ignore_ascii_case("tsx")
        || trimmed.eq_ignore_ascii_case("javascript")
        || trimmed.eq_ignore_ascii_case("typescript")
    {
        Lang::JsTs
    } else if trimmed.eq_ignore_ascii_case("json") || trimmed.eq_ignore_ascii_case("jsonc") {
        Lang::Json
    } else if trimmed.eq_ignore_ascii_case("toml") {
        Lang::Toml
    } else if trimmed.eq_ignore_ascii_case("sh")
        || trimmed.eq_ignore_ascii_case("bash")
        || trimmed.eq_ignore_ascii_case("zsh")
        || trimmed.eq_ignore_ascii_case("shell")
    {
        Lang::Shell
    } else if trimmed.eq_ignore_ascii_case("sql") {
        Lang::Sql
    } else if trimmed.eq_ignore_ascii_case("diff") || trimmed.eq_ignore_ascii_case("patch") {
        Lang::Diff
    } else {
        Lang::Generic
    }
}

#[inline]
fn push_span(spans: &mut Vec<Span<'static>>, text: &str, style: Style) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = spans.last_mut()
        && last.style == style
    {
        last.content.to_mut().push_str(text);
    } else {
        spans.push(Span::styled(text.to_string(), style));
    }
}

/// Highlights a single sanitized line of code for `lang_label`.
#[cfg(test)]
pub fn highlight_line(lang_label: &str, line: &str) -> Vec<Span<'static>> {
    highlight_line_with_lang(detect_lang(lang_label), line)
}

/// Highlights a single sanitized line of code for an already-detected [`Lang`].
pub fn highlight_line_with_lang(lang: Lang, line: &str) -> Vec<Span<'static>> {
    let plain = Style::default().fg(CODE_PLAIN).bg(CODE_BG);

    if lang == Lang::Diff {
        let style = if line.starts_with('+') && !line.starts_with("+++") {
            Style::default().fg(CODE_STR).bg(CODE_BG)
        } else if line.starts_with('-') && !line.starts_with("---") {
            Style::default().fg(CODE_DEL).bg(CODE_BG)
        } else if line.starts_with("@@") {
            Style::default().fg(CODE_TYPE).bg(CODE_BG)
        } else {
            Style::default().fg(CODE_COMMENT).bg(CODE_BG)
        };
        return vec![Span::styled(line.to_string(), style)];
    }

    if lang == Lang::Toml {
        let trimmed = line.trim_start();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            return vec![Span::styled(
                line.to_string(),
                Style::default()
                    .fg(CODE_MACRO)
                    .bg(CODE_BG)
                    .add_modifier(Modifier::BOLD),
            )];
        }
    }

    let bytes = line.as_bytes();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        // Line comments (`//`, `#`, `--`).
        if (matches!(lang, Lang::Rust | Lang::JsTs | Lang::Json | Lang::Generic)
            && line[i..].starts_with("//"))
            || (matches!(lang, Lang::Python | Lang::Toml | Lang::Shell | Lang::Generic)
                && bytes[i] == b'#'
                && !(lang == Lang::Rust && line[i..].starts_with("#[")))
            || (lang == Lang::Sql && line[i..].starts_with("--"))
        {
            push_span(
                &mut spans,
                &line[i..],
                Style::default()
                    .fg(CODE_COMMENT)
                    .bg(CODE_BG)
                    .add_modifier(Modifier::ITALIC),
            );
            break;
        }

        // Rust attributes (`#[...]`) or Python decorators (`@foo`).
        if (lang == Lang::Rust && line[i..].starts_with("#["))
            || (lang == Lang::Python && bytes[i] == b'@')
        {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b' ' {
                i += 1;
                if lang == Lang::Rust && bytes[i - 1] == b']' {
                    break;
                }
            }
            push_span(
                &mut spans,
                &line[start..i],
                Style::default().fg(CODE_MACRO).bg(CODE_BG),
            );
            continue;
        }

        // Quoted strings (`"..."`, `'...'`, `` `...` ``).
        if matches!(bytes[i], b'"' | b'\'' | b'`') {
            // Avoid treating Rust lifetimes like `'a` as unterminated strings.
            if lang == Lang::Rust && bytes[i] == b'\'' {
                let rest = &line[i + 1..];
                if let Some(first) = rest.chars().next()
                    && (first.is_ascii_alphabetic() || first == '_')
                    && !rest[first.len_utf8()..].starts_with('\'')
                {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    push_span(
                        &mut spans,
                        &line[start..i],
                        Style::default().fg(CODE_MACRO).bg(CODE_BG),
                    );
                    continue;
                }
            }

            let quote = bytes[i];
            let start = i;
            i += 1;
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == quote {
                    break;
                }
            }
            let token = &line[start..i];
            let style = if lang == Lang::Json && line[i..].trim_start().starts_with(':') {
                Style::default().fg(CODE_MACRO).bg(CODE_BG)
            } else {
                Style::default().fg(CODE_STR).bg(CODE_BG)
            };
            push_span(&mut spans, token, style);
            continue;
        }

        // Numbers.
        if bytes[i].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.'))
            {
                i += 1;
            }
            push_span(
                &mut spans,
                &line[start..i],
                Style::default().fg(CODE_NUM).bg(CODE_BG),
            );
            continue;
        }

        // Identifiers / keywords / macros / types.
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            // Include trailing `!` for Rust macros like `println!`.
            if lang == Lang::Rust && i < bytes.len() && bytes[i] == b'!' {
                i += 1;
                push_span(
                    &mut spans,
                    &line[start..i],
                    Style::default().fg(CODE_MACRO).bg(CODE_BG),
                );
                continue;
            }
            let word = &line[start..i];
            let style = classify_word(lang, word, &line[i..]);
            push_span(&mut spans, word, style);
            continue;
        }

        // Coalesce consecutive plain punctuation/whitespace/non-ASCII bytes into one slice.
        let start = i;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'"' | b'\'' | b'`' | b'#' | b'@' | b'/' | b'-')
            {
                if i > start {
                    break;
                }
                i += 1;
                break;
            }
            if b.is_ascii() {
                i += 1;
            } else {
                let ch = line[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        push_span(&mut spans, &line[start..i], plain);
    }

    spans
}

fn classify_word(lang: Lang, word: &str, trailing: &str) -> Style {
    if matches!(word, "true" | "false" | "null" | "None" | "Some" | "Ok" | "Err") {
        return Style::default().fg(CODE_NUM).bg(CODE_BG);
    }
    if lang == Lang::Toml && trailing.trim_start().starts_with('=') {
        return Style::default().fg(CODE_MACRO).bg(CODE_BG);
    }
    let is_kw = match lang {
        Lang::Rust => matches!(
            word,
            "fn" | "let" | "mut" | "pub" | "struct" | "enum" | "impl" | "trait" | "use" | "mod"
                | "match" | "if" | "else" | "for" | "while" | "loop" | "return" | "async"
                | "await" | "move" | "where" | "type" | "const" | "static" | "ref" | "self"
                | "Self" | "crate" | "super" | "in" | "as" | "break" | "continue"
        ),
        Lang::Python => matches!(
            word,
            "def" | "class" | "import" | "from" | "as" | "if" | "elif" | "else" | "for" | "while"
                | "return" | "yield" | "async" | "await" | "with" | "try" | "except" | "finally"
                | "raise" | "pass" | "break" | "continue" | "in" | "and" | "or" | "not" | "is"
                | "lambda" | "self"
        ),
        Lang::JsTs => matches!(
            word,
            "function" | "const" | "let" | "var" | "return" | "if" | "else" | "for" | "while"
                | "switch" | "case" | "break" | "continue" | "import" | "export" | "from"
                | "default" | "async" | "await" | "class" | "extends" | "new" | "try" | "catch"
                | "throw" | "type" | "interface" | "enum" | "readonly" | "public" | "private"
                | "this"
        ),
        Lang::Shell => matches!(
            word,
            "if" | "then" | "else" | "elif" | "fi" | "for" | "in" | "do" | "done" | "while"
                | "case" | "esac" | "export" | "local" | "return" | "exit" | "echo" | "cd"
                | "cargo" | "git"
        ),
        Lang::Sql => [
            "SELECT", "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "ON", "GROUP",
            "ORDER", "BY", "LIMIT", "INSERT", "INTO", "VALUES", "UPDATE", "SET",
            "DELETE", "CREATE", "TABLE", "AND", "OR", "NOT", "AS", "DISTINCT",
        ]
        .iter()
        .any(|kw| word.eq_ignore_ascii_case(kw)),
        Lang::Generic => matches!(
            word,
            "fn" | "def" | "function" | "let" | "const" | "var" | "if" | "else" | "for" | "while"
                | "return" | "import" | "export" | "class" | "struct" | "async" | "await"
        ),
        Lang::Json | Lang::Toml | Lang::Diff => false,
    };
    if is_kw {
        return Style::default().fg(CODE_KW).bg(CODE_BG);
    }
    if word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        || matches!(
            word,
            "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize"
                | "f32" | "f64" | "bool" | "str" | "char" | "string" | "number" | "boolean"
        )
    {
        return Style::default().fg(CODE_TYPE).bg(CODE_BG);
    }
    Style::default().fg(CODE_PLAIN).bg(CODE_BG)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_rust_keywords_strings_and_comments() {
        let spans = highlight_line("rust", "let msg = \"hi\"; // note");
        assert!(spans.iter().any(|s| s.content == "let" && s.style.fg == Some(CODE_KW)));
        assert!(spans.iter().any(|s| s.content == "\"hi\"" && s.style.fg == Some(CODE_STR)));
        assert!(spans.iter().any(|s| s.content == "// note" && s.style.fg == Some(CODE_COMMENT)));
    }
}
