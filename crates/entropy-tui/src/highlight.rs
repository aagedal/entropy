//! Zero-dependency lightweight syntax highlighter for fenced code blocks in the TUI.

use ratatui::style::{Modifier, Style};
use ratatui::text::Span;

use crate::ui::theme;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    Rust,
    Python,
    JsTs,
    Go,
    CCpp,
    Java,
    Swift,
    Ruby,
    Json,
    Toml,
    Yaml,
    HtmlCss,
    Dockerfile,
    Shell,
    Sql,
    Diff,
    #[default]
    Generic,
}

pub fn detect_lang(label: &str) -> Lang {
    // Parse only the leading language token from Markdown fence info strings like
    // ```rust,no_run or ```ts title="app.ts".
    let trimmed = label
        .trim()
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '{' | ';' | ':'))
        .next()
        .unwrap_or("");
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
    } else if trimmed.eq_ignore_ascii_case("go") || trimmed.eq_ignore_ascii_case("golang") {
        Lang::Go
    } else if trimmed.eq_ignore_ascii_case("c")
        || trimmed.eq_ignore_ascii_case("h")
        || trimmed.eq_ignore_ascii_case("cpp")
        || trimmed.eq_ignore_ascii_case("cxx")
        || trimmed.eq_ignore_ascii_case("cc")
        || trimmed.eq_ignore_ascii_case("hpp")
        || trimmed.eq_ignore_ascii_case("c++")
    {
        Lang::CCpp
    } else if trimmed.eq_ignore_ascii_case("java") || trimmed.eq_ignore_ascii_case("kotlin") || trimmed.eq_ignore_ascii_case("kt") {
        Lang::Java
    } else if trimmed.eq_ignore_ascii_case("swift") {
        Lang::Swift
    } else if trimmed.eq_ignore_ascii_case("rb") || trimmed.eq_ignore_ascii_case("ruby") {
        Lang::Ruby
    } else if trimmed.eq_ignore_ascii_case("json") || trimmed.eq_ignore_ascii_case("jsonc") {
        Lang::Json
    } else if trimmed.eq_ignore_ascii_case("toml") {
        Lang::Toml
    } else if trimmed.eq_ignore_ascii_case("yaml") || trimmed.eq_ignore_ascii_case("yml") {
        Lang::Yaml
    } else if trimmed.eq_ignore_ascii_case("html")
        || trimmed.eq_ignore_ascii_case("xml")
        || trimmed.eq_ignore_ascii_case("css")
        || trimmed.eq_ignore_ascii_case("scss")
    {
        Lang::HtmlCss
    } else if trimmed.eq_ignore_ascii_case("dockerfile") || trimmed.eq_ignore_ascii_case("docker") {
        Lang::Dockerfile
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
#[cfg(test)]
pub fn highlight_line_with_lang(lang: Lang, line: &str) -> Vec<Span<'static>> {
    let mut in_block_comment = false;
    highlight_line_stateful(lang, line, &mut in_block_comment)
}

/// Highlights a single sanitized line of code while carrying multi-line `/* ... */` block-comment
/// state across lines of a fenced code block.
pub fn highlight_line_stateful(
    lang: Lang,
    line: &str,
    in_block_comment: &mut bool,
) -> Vec<Span<'static>> {
    let t = theme();
    let plain = Style::default().fg(t.syn_plain).bg(t.code_bg);
    let comment_style = Style::default()
        .fg(t.syn_comment)
        .bg(t.code_bg)
        .add_modifier(Modifier::ITALIC);
    let supports_c_block_comment = matches!(
        lang,
        Lang::Rust | Lang::JsTs | Lang::Go | Lang::CCpp | Lang::Java | Lang::Swift | Lang::HtmlCss | Lang::Sql
    );

    if lang == Lang::Diff {
        let style = if line.starts_with('+') && !line.starts_with("+++") {
            Style::default().fg(t.syn_str).bg(t.code_bg)
        } else if line.starts_with('-') && !line.starts_with("---") {
            Style::default().fg(t.syn_del).bg(t.code_bg)
        } else if line.starts_with("@@") {
            Style::default().fg(t.syn_type).bg(t.code_bg)
        } else {
            Style::default().fg(t.syn_comment).bg(t.code_bg)
        };
        return vec![Span::styled(line.to_string(), style)];
    }

    if lang == Lang::Toml {
        let trimmed = line.trim_start();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            return vec![Span::styled(
                line.to_string(),
                Style::default()
                    .fg(t.syn_macro)
                    .bg(t.code_bg)
                    .add_modifier(Modifier::BOLD),
            )];
        }
    }

    if lang == Lang::HtmlCss {
        return highlight_html_css_line(line, t, plain, in_block_comment);
    }

    let bytes = line.as_bytes();
    let mut spans: Vec<Span<'static>> = Vec::with_capacity(8);
    let mut i = 0usize;
    let uses_slash_line_comment = matches!(
        lang,
        Lang::Rust | Lang::JsTs | Lang::Go | Lang::CCpp | Lang::Java | Lang::Swift | Lang::Json | Lang::Generic
    );
    let uses_hash_comment = matches!(
        lang,
        Lang::Python | Lang::Toml | Lang::Yaml | Lang::Shell | Lang::Ruby | Lang::Dockerfile | Lang::Generic
    );
    let uses_hash_special = uses_hash_comment || matches!(lang, Lang::Rust | Lang::CCpp);
    let uses_at_special = matches!(lang, Lang::Python | Lang::Java | Lang::Swift);

    while i < bytes.len() {
        // Active multi-line `/* ... */` block comment continuation MUST run before line comments
        // so `// ... */` inside a block comment terminates the block cleanly.
        if *in_block_comment && supports_c_block_comment {
            if let Some(rel_end) = line[i..].find("*/") {
                let end = i + rel_end + 2;
                push_span(&mut spans, &line[i..end], comment_style);
                i = end;
                *in_block_comment = false;
                continue;
            }
            push_span(&mut spans, &line[i..], comment_style);
            break;
        }

        // Line comments (`//`, `#`, `--`).
        if (matches!(
            lang,
            Lang::Rust | Lang::JsTs | Lang::Go | Lang::CCpp | Lang::Java | Lang::Swift | Lang::Json | Lang::Generic
        ) && line[i..].starts_with("//"))
            || (matches!(
                lang,
                Lang::Python | Lang::Toml | Lang::Yaml | Lang::Shell | Lang::Ruby | Lang::Dockerfile | Lang::Generic
            ) && bytes[i] == b'#')
            || (lang == Lang::Sql && line[i..].starts_with("--"))
        {
            push_span(
                &mut spans,
                &line[i..],
                Style::default()
                    .fg(t.syn_comment)
                    .bg(t.code_bg)
                    .add_modifier(Modifier::ITALIC),
            );
            break;
        }

        // Start of single-line or multi-line `/* ... */` block comment.
        if supports_c_block_comment && line[i..].starts_with("/*") {
            if let Some(rel_end) = line[i + 2..].find("*/") {
                let end = i + 2 + rel_end + 2;
                push_span(&mut spans, &line[i..end], comment_style);
                i = end;
                continue;
            }
            push_span(&mut spans, &line[i..], comment_style);
            *in_block_comment = true;
            break;
        }

        // Rust attributes (`#[...]` / `#![...]`), C/C++ preprocessor (`#include`), or Python/Java/Swift decorators (`@foo`).
        if lang == Lang::Rust && (line[i..].starts_with("#[") || line[i..].starts_with("#![")) {
            let start = i;
            let mut depth = 0usize;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if b == b'[' {
                    depth += 1;
                } else if b == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                }
            }
            push_span(
                &mut spans,
                &line[start..i],
                Style::default().fg(t.syn_macro).bg(t.code_bg),
            );
            continue;
        }
        if (lang == Lang::CCpp && bytes[i] == b'#')
            || (matches!(lang, Lang::Python | Lang::Java | Lang::Swift) && bytes[i] == b'@')
        {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b' ' {
                i += 1;
            }
            push_span(
                &mut spans,
                &line[start..i],
                Style::default().fg(t.syn_macro).bg(t.code_bg),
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
                        Style::default().fg(t.syn_macro).bg(t.code_bg),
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
                Style::default().fg(t.syn_macro).bg(t.code_bg)
            } else {
                Style::default().fg(t.syn_str).bg(t.code_bg)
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
                Style::default().fg(t.syn_num).bg(t.code_bg),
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
                    Style::default().fg(t.syn_macro).bg(t.code_bg),
                );
                continue;
            }
            let word = &line[start..i];
            let style = classify_word(t, lang, word, &line[i..]);
            push_span(&mut spans, word, style);
            continue;
        }

        // Coalesce consecutive plain punctuation/whitespace/non-ASCII bytes into one slice.
        let start = i;
        while i < bytes.len() {
            let b = bytes[i];
            let is_stop = b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'"' | b'\'' | b'`')
                || (b == b'#' && uses_hash_special)
                || (b == b'@' && uses_at_special)
                || (b == b'/'
                    && i + 1 < bytes.len()
                    && ((uses_slash_line_comment && bytes[i + 1] == b'/')
                        || (supports_c_block_comment && bytes[i + 1] == b'*')))
                || (b == b'-' && lang == Lang::Sql && i + 1 < bytes.len() && bytes[i + 1] == b'-');
            if is_stop {
                if i > start {
                    break;
                }
                i += 1;
                break;
            }
            if b < 0x80 {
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

fn classify_word(t: crate::ui::theme::Theme, lang: Lang, word: &str, trailing: &str) -> Style {
    if matches!(word, "true" | "false" | "null" | "nil" | "None" | "Some" | "Ok" | "Err") {
        return Style::default().fg(t.syn_num).bg(t.code_bg);
    }
    if (lang == Lang::Toml && trailing.trim_start().starts_with('='))
        || (lang == Lang::Yaml && trailing.starts_with(':'))
    {
        return Style::default().fg(t.syn_macro).bg(t.code_bg);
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
        Lang::Go => matches!(
            word,
            "package" | "import" | "func" | "var" | "const" | "type" | "struct" | "interface"
                | "map" | "chan" | "go" | "defer" | "select" | "case" | "default" | "if" | "else"
                | "for" | "range" | "switch" | "return" | "break" | "continue" | "fallthrough"
        ),
        Lang::CCpp => matches!(
            word,
            "int" | "long" | "short" | "char" | "void" | "float" | "double" | "unsigned"
                | "signed" | "const" | "static" | "extern" | "struct" | "union" | "enum" | "class"
                | "namespace" | "template" | "typename" | "public" | "private" | "protected"
                | "virtual" | "override" | "auto" | "if" | "else" | "for" | "while" | "do"
                | "switch" | "case" | "break" | "continue" | "return" | "sizeof" | "typedef"
                | "using" | "new" | "delete" | "nullptr"
        ),
        Lang::Java => matches!(
            word,
            "package" | "import" | "public" | "private" | "protected" | "class" | "interface"
                | "enum" | "record" | "extends" | "implements" | "static" | "final" | "void"
                | "new" | "return" | "if" | "else" | "for" | "while" | "switch" | "case" | "try"
                | "catch" | "finally" | "throw" | "throws" | "this" | "super" | "fun" | "val"
                | "var" | "when" | "object" | "data" | "sealed"
        ),
        Lang::Swift => matches!(
            word,
            "import" | "func" | "let" | "var" | "struct" | "class" | "enum" | "protocol"
                | "extension" | "actor" | "async" | "await" | "throws" | "try" | "catch" | "guard"
                | "if" | "else" | "for" | "in" | "while" | "switch" | "case" | "return" | "self"
                | "Self" | "public" | "private" | "internal" | "static" | "init" | "where"
        ),
        Lang::Ruby => matches!(
            word,
            "def" | "end" | "class" | "module" | "if" | "elsif" | "else" | "unless" | "while"
                | "until" | "for" | "in" | "do" | "begin" | "rescue" | "ensure" | "return"
                | "yield" | "require" | "include" | "self"
        ),
        Lang::Dockerfile => matches!(
            word,
            "FROM" | "RUN" | "CMD" | "ENTRYPOINT" | "COPY" | "ADD" | "WORKDIR" | "ENV" | "ARG"
                | "EXPOSE" | "USER" | "VOLUME" | "LABEL" | "HEALTHCHECK" | "AS"
        ),
        Lang::Shell => matches!(
            word,
            "if" | "then" | "else" | "elif" | "fi" | "for" | "in" | "do" | "done" | "while"
                | "case" | "esac" | "export" | "local" | "return" | "exit" | "echo" | "cd"
                | "cargo" | "git"
        ),
        Lang::Sql => {
            if word.len() <= 10 && word.is_ascii() {
                let mut upper = [0u8; 10];
                for (dst, &b) in upper.iter_mut().zip(word.as_bytes()) {
                    *dst = b.to_ascii_uppercase();
                }
                matches!(
                    &upper[..word.len()],
                    b"SELECT"
                        | b"FROM"
                        | b"WHERE"
                        | b"JOIN"
                        | b"LEFT"
                        | b"RIGHT"
                        | b"INNER"
                        | b"ON"
                        | b"GROUP"
                        | b"ORDER"
                        | b"BY"
                        | b"LIMIT"
                        | b"INSERT"
                        | b"INTO"
                        | b"VALUES"
                        | b"UPDATE"
                        | b"SET"
                        | b"DELETE"
                        | b"CREATE"
                        | b"TABLE"
                        | b"AND"
                        | b"OR"
                        | b"NOT"
                        | b"AS"
                        | b"DISTINCT"
                )
            } else {
                false
            }
        }
        Lang::Generic => matches!(
            word,
            "fn" | "def" | "function" | "let" | "const" | "var" | "if" | "else" | "for" | "while"
                | "return" | "import" | "export" | "class" | "struct" | "async" | "await"
        ),
        Lang::Json | Lang::Toml | Lang::Yaml | Lang::HtmlCss | Lang::Diff => false,
    };
    if is_kw {
        return Style::default().fg(t.syn_kw).bg(t.code_bg);
    }
    let is_pascal_type = !matches!(lang, Lang::Shell | Lang::Generic | Lang::Yaml | Lang::Dockerfile)
        && word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && word.chars().any(|c| c.is_ascii_lowercase());
    if is_pascal_type
        || matches!(
            word,
            "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize"
                | "f32" | "f64" | "bool" | "str" | "char" | "string" | "number" | "boolean"
                | "error" | "byte" | "rune"
        )
    {
        return Style::default().fg(t.syn_type).bg(t.code_bg);
    }
    Style::default().fg(t.syn_plain).bg(t.code_bg)
}

fn highlight_html_css_line(
    line: &str,
    t: crate::ui::theme::Theme,
    plain: Style,
    in_block_comment: &mut bool,
) -> Vec<Span<'static>> {
    let bytes = line.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0usize;
    let kw_style = Style::default().fg(t.syn_kw).bg(t.code_bg);
    let type_style = Style::default().fg(t.syn_type).bg(t.code_bg);
    let str_style = Style::default().fg(t.syn_str).bg(t.code_bg);
    let num_style = Style::default().fg(t.syn_num).bg(t.code_bg);
    let macro_style = Style::default().fg(t.syn_macro).bg(t.code_bg);
    let comment_style = Style::default()
        .fg(t.syn_comment)
        .bg(t.code_bg)
        .add_modifier(Modifier::ITALIC);

    while i < bytes.len() {
        // Active multi-line CSS `/* ... */` block comment continuation.
        if *in_block_comment {
            if let Some(rel_end) = line[i..].find("*/") {
                let end = i + rel_end + 2;
                push_span(&mut spans, &line[i..end], comment_style);
                i = end;
                *in_block_comment = false;
                continue;
            }
            push_span(&mut spans, &line[i..], comment_style);
            break;
        }
        // HTML `<!-- ... -->` or CSS `/* ... */` comments (supporting multi-line CSS block comments).
        if line[i..].starts_with("<!--") {
            let end = line[i + 4..].find("-->").map_or(bytes.len(), |r| i + 4 + r + 3);
            push_span(&mut spans, &line[i..end], comment_style);
            i = end;
            continue;
        }
        if line[i..].starts_with("/*") {
            if let Some(rel_end) = line[i + 2..].find("*/") {
                let end = i + 2 + rel_end + 2;
                push_span(&mut spans, &line[i..end], comment_style);
                i = end;
                continue;
            }
            push_span(&mut spans, &line[i..], comment_style);
            *in_block_comment = true;
            break;
        }
        // Quoted strings.
        if matches!(bytes[i], b'"' | b'\'') {
            let q = bytes[i];
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            push_span(&mut spans, &line[start..i], str_style);
            continue;
        }
        // HTML tag names (`<div`, `</div`, `<!DOCTYPE`).
        if bytes[i] == b'<' {
            push_span(&mut spans, "<", plain);
            i += 1;
            if i < bytes.len() && matches!(bytes[i], b'/' | b'!') {
                push_span(&mut spans, &line[i..i + 1], plain);
                i += 1;
            }
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'_' | b':'))
            {
                i += 1;
            }
            if i > start {
                push_span(&mut spans, &line[start..i], kw_style);
            }
            continue;
        }
        // CSS `@media` / `@keyframes` / `@import`.
        if bytes[i] == b'@' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
                i += 1;
            }
            push_span(&mut spans, &line[start..i], macro_style);
            continue;
        }
        // CSS `#hex` colors / id selectors.
        if bytes[i] == b'#' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'_')) {
                i += 1;
            }
            push_span(&mut spans, &line[start..i], num_style);
            continue;
        }
        // CSS property name (`color:`) or HTML attribute (`class=`).
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'-' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'_')) {
                i += 1;
            }
            let next_non_ws = line[i..].trim_start().as_bytes().first().copied();
            let style = if matches!(next_non_ws, Some(b':' | b'=')) {
                type_style
            } else {
                plain
            };
            push_span(&mut spans, &line[start..i], style);
            continue;
        }
        // Numbers & CSS units (`16px`, `1.5rem`, `100%`).
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'.' | b'%'))
            {
                i += 1;
            }
            push_span(&mut spans, &line[start..i], num_style);
            continue;
        }
        let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
        push_span(&mut spans, &line[i..i + ch_len], plain);
        i += ch_len;
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_rust_keywords_strings_and_comments() {
        let t = theme();
        let spans = highlight_line("rust", "let msg = \"hi\"; // note");
        assert!(spans.iter().any(|s| s.content == "let" && s.style.fg == Some(t.syn_kw)));
        assert!(spans.iter().any(|s| s.content == "\"hi\"" && s.style.fg == Some(t.syn_str)));
        assert!(spans.iter().any(|s| s.content == "// note" && s.style.fg == Some(t.syn_comment)));

        // Rust attributes containing spaces stay highlighted as a single macro/attribute span.
        let attr = highlight_line("rust", "#[derive(Debug, Clone)]");
        assert!(
            attr.iter()
                .any(|s| s.content == "#[derive(Debug, Clone)]" && s.style.fg == Some(t.syn_macro)),
            "expected full attribute span: {attr:?}"
        );

        // HTML/CSS highlighting covers tags, attributes, strings, colors, and properties.
        let html = highlight_line("html", "<div class=\"card\">hi</div>");
        assert!(html.iter().any(|s| s.content == "div" && s.style.fg == Some(t.syn_kw)));
        assert!(html.iter().any(|s| s.content == "class" && s.style.fg == Some(t.syn_type)));
        assert!(html.iter().any(|s| s.content == "\"card\"" && s.style.fg == Some(t.syn_str)));

        let css = highlight_line("css", "color: #ff8800; /* accent */");
        assert!(css.iter().any(|s| s.content == "color" && s.style.fg == Some(t.syn_type)));
        assert!(css.iter().any(|s| s.content == "#ff8800" && s.style.fg == Some(t.syn_num)));
        assert!(css.iter().any(|s| s.content == "/* accent */" && s.style.fg == Some(t.syn_comment)));
    }
}
