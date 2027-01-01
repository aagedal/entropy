//! Deterministic (no-LLM) detection of memory notes that *update* an existing
//! `.entropy/MEMORY.md` bullet instead of adding a new fact.
//!
//! Inspired by Odysseus' `same_fact`/`updates` rules: a proposed note supersedes an existing
//! bullet when it restates the same subject with a changed value ("default branch is main" →
//! "default branch is dev"), or when it carries an explicit update cue ("now", "moved to",
//! "renamed", "no longer", "instead of") that points at the old bullet.
//!
//! The rules are intentionally conservative: when in doubt (no clear subject, several
//! candidate lines, values of different kinds) nothing matches and the note is appended as
//! before. A match never applies on its own — callers only use it to *offer* a replacement
//! that the user still has to approve.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// An existing `MEMORY.md` bullet that a proposed note would replace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReplacement {
    /// 1-based line number in `MEMORY.md`.
    pub line: usize,
    /// The old bullet text (without the list marker, whitespace-collapsed).
    pub old: String,
}

/// Returns the single existing bullet in `existing` (raw `MEMORY.md` content) that `note`
/// supersedes, or `None` when there is no confident, unambiguous match.
///
/// Exact (case-insensitive) duplicates never count as a supersession.
pub fn find_superseded_line(existing: &str, note: &str) -> Option<MemoryReplacement> {
    let note = bullet_body(note).unwrap_or_else(|| collapse_ws(note));
    if note.is_empty() {
        return None;
    }
    let bullets: Vec<(usize, String)> = existing
        .lines()
        .enumerate()
        .filter_map(|(i, line)| {
            let t = line.trim();
            let body = ["- ", "* ", "• "]
                .iter()
                .find_map(|m| t.strip_prefix(m))
                .map(collapse_ws)?;
            (!body.is_empty()).then_some((i + 1, body))
        })
        .collect();
    if bullets.iter().any(|(_, b)| b.eq_ignore_ascii_case(&note)) {
        return None;
    }
    let new = Note::parse(&note);
    let mut hits = bullets
        .iter()
        .filter(|(_, body)| supersedes(&new, &Note::parse(body)));
    let (line, old) = hits.next()?;
    if hits.next().is_some() {
        // Ambiguous: prefer appending over replacing the wrong line.
        return None;
    }
    Some(MemoryReplacement {
        line: *line,
        old: old.clone(),
    })
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn bullet_body(s: &str) -> Option<String> {
    let t = s.trim();
    ["- ", "* ", "• "]
        .iter()
        .find_map(|m| t.strip_prefix(m))
        .map(collapse_ws)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Tok {
    text: String,
    code: bool,
}

impl Tok {
    fn is(&self, word: &str) -> bool {
        !self.code && self.text == word
    }
}

/// Lowercases and splits a note into tokens; each `` `code span` `` becomes a single token.
/// A trailing `:` on a word becomes its own `:` token.
fn tokenize(s: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut rest = s;
    while !rest.is_empty() {
        let (plain, code, tail) = match rest.find('`') {
            Some(start) => match rest[start + 1..].find('`') {
                Some(len) => (
                    &rest[..start],
                    Some(&rest[start + 1..start + 1 + len]),
                    &rest[start + 2 + len..],
                ),
                None => (rest, None, ""),
            },
            None => (rest, None, ""),
        };
        for raw in plain.split_whitespace() {
            let lower = raw.to_lowercase();
            let colon = lower.ends_with(':') && lower.len() > 1;
            let word = lower
                .trim_start_matches(['"', '\'', '(', '['])
                .trim_end_matches(['.', ',', ';', ':', '!', '?', '"', '\'', ')', ']']);
            if !word.is_empty() {
                out.push(Tok {
                    text: word.to_string(),
                    code: false,
                });
            } else if lower == "=" {
                out.push(Tok {
                    text: "=".into(),
                    code: false,
                });
            }
            if colon || lower == ":" {
                out.push(Tok {
                    text: ":".into(),
                    code: false,
                });
            }
        }
        if let Some(code) = code {
            let code = collapse_ws(code).to_lowercase();
            if !code.is_empty() {
                out.push(Tok {
                    text: code,
                    code: true,
                });
            }
        }
        rest = tail;
    }
    out
}

const STOPWORDS: &[&str] = &[
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "with",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "this",
    "that",
    "these",
    "those",
    "we",
    "our",
    "you",
    "your",
    "i",
    "my",
    "its",
    "their",
    "as",
    "into",
    "via",
    "then",
    "than",
    "so",
    "but",
    "do",
    "does",
    "did",
    "should",
    "must",
    "can",
    "will",
    "when",
    "all",
    "any",
    "each",
    "every",
    "use",
    "uses",
    "used",
    "using",
    "always",
    "currently",
    ":",
    "=",
];

const CUE_WORDS: &[&str] = &[
    "now", "no", "not", "longer", "instead", "moved", "renamed", "switched", "migrated", "replaced",
];

/// Nouns whose facts usually hold exactly one value at a time.
const SINGLE_VALUE_NOUNS: &[&str] = &[
    "branch",
    "version",
    "port",
    "command",
    "cmd",
    "runner",
    "formatter",
    "linter",
    "manager",
    "toolchain",
    "edition",
    "msrv",
    "url",
    "endpoint",
    "host",
    "path",
    "dir",
    "directory",
    "folder",
    "location",
    "root",
    "entrypoint",
    "name",
    "model",
    "default",
    "license",
    "owner",
    "maintainer",
    "language",
    "database",
    "db",
    "provider",
    "binary",
    "shell",
    "editor",
    "timeout",
    "prefix",
    "indentation",
    "indent",
    "width",
    "registry",
    "remote",
];

const FILLER_SUBJECT: &[&str] = &["project", "repo", "repository", "workspace", "codebase"];
const BAD_SUBJECT: &[&str] = &[
    "it", "that", "there", "they", "which", "what", "this", "he", "she",
];

/// `(words, canonical pivot, strong)`. Strong pivots state a single-valued relation on their
/// own; weak ones need a [`SINGLE_VALUE_NOUNS`] subject. Longer pivots are tried first.
const PIVOTS: &[(&[&str], &str, bool)] = &[
    (&["is", "run", "with"], "run with", true),
    (&["are", "run", "with"], "run with", true),
    (&["is", "set", "to"], "set to", true),
    (&["are", "set", "to"], "set to", true),
    (&["is", "located", "in"], "live in", true),
    (&["is", "located", "at"], "live in", true),
    (&["are", "located", "in"], "live in", true),
    (&["run", "with"], "run with", true),
    (&["runs", "with"], "run with", true),
    (&["run", "via"], "run with", true),
    (&["runs", "via"], "run with", true),
    (&["defaults", "to"], "set to", true),
    (&["default", "to"], "set to", true),
    (&["lives", "in"], "live in", true),
    (&["live", "in"], "live in", true),
    (&["moved", "to"], "live in", true),
    (&["is", "called"], "called", true),
    (&["is", "named"], "called", true),
    (&["are", "called"], "called", true),
    (&["isn't"], "is-neg", false),
    (&["aren't"], "is-neg", false),
    (&["is"], "is", false),
    (&["are"], "is", false),
    (&[":"], ":", false),
    (&["="], ":", false),
    (&["uses"], "use", false),
    (&["use"], "use", false),
];

const SLOT_PREPOSITIONS: &[&str] = &["in", "at", "under", "on", "from", "for", "inside"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct Fact {
    subject: Vec<String>,
    pivot: String,
    value: Vec<String>,
    negated: bool,
    code_value: bool,
}

#[derive(Debug)]
struct Note {
    toks: Vec<Tok>,
    fact: Option<Fact>,
}

fn singular(word: &str) -> String {
    let w = word.strip_suffix("'s").unwrap_or(word);
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") && w.chars().all(char::is_alphabetic) {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}

/// Whether a token is command/path/number-like rather than a plain word. A code span holding a
/// single plain word (`` `dev` ``) still counts as a word.
fn looks_code(tok: &Tok) -> bool {
    (tok.code && tok.text.contains(' '))
        || tok
            .text
            .chars()
            .any(|c| c.is_ascii_digit() || "/._-@~".contains(c))
}

impl Note {
    fn parse(text: &str) -> Self {
        let toks = tokenize(text);
        let fact = parse_fact(&toks);
        Self { toks, fact }
    }

    fn content_words(&self) -> BTreeSet<String> {
        self.toks
            .iter()
            .filter(|t| {
                t.code
                    || !(STOPWORDS.contains(&t.text.as_str())
                        || CUE_WORDS.contains(&t.text.as_str()))
            })
            .map(|t| {
                if t.code {
                    t.text.clone()
                } else {
                    singular(&t.text)
                }
            })
            .collect()
    }

    fn contains_seq(&self, seq: &[Tok]) -> bool {
        !seq.is_empty() && self.toks.windows(seq.len()).any(|w| w == seq)
    }

    fn has(&self, words: &[&str]) -> Option<usize> {
        self.toks
            .windows(words.len())
            .position(|w| w.iter().zip(words).all(|(t, word)| t.is(word)))
    }
}

fn parse_fact(toks: &[Tok]) -> Option<Fact> {
    let (pos, words, canonical, strong) = (1..toks.len()).find_map(|i| {
        PIVOTS.iter().find_map(|(words, canonical, strong)| {
            let end = i + words.len();
            (end <= toks.len() && toks[i..end].iter().zip(words.iter()).all(|(t, w)| t.is(w)))
                .then_some((i, words.len(), *canonical, *strong))
        })
    })?;

    let mut subject: Vec<String> = toks[..pos]
        .iter()
        .filter(|t| {
            t.code
                || !matches!(
                    t.text.as_str(),
                    "the"
                        | "a"
                        | "an"
                        | "our"
                        | "this"
                        | "its"
                        | "my"
                        | "your"
                        | "their"
                        | "now"
                        | "currently"
                )
        })
        .map(|t| {
            if t.code {
                t.text.clone()
            } else {
                singular(&t.text)
            }
        })
        .collect();
    let without_filler: Vec<String> = subject
        .iter()
        .filter(|w| !FILLER_SUBJECT.contains(&w.as_str()))
        .cloned()
        .collect();
    if !without_filler.is_empty() {
        subject = without_filler;
    }
    if subject.is_empty()
        || subject.len() > 5
        || subject.iter().any(|w| BAD_SUBJECT.contains(&w.as_str()))
    {
        return None;
    }

    let mut pivot = canonical.trim_end_matches("-neg").to_string();
    let mut negated = canonical.ends_with("-neg");
    let mut rest = &toks[pos + words..];
    if rest.first().is_some_and(|t| t.is("not") || t.is("never")) {
        negated = true;
        rest = &rest[1..];
    } else if rest.len() >= 2 && rest[0].is("no") && rest[1].is("longer") {
        negated = true;
        rest = &rest[2..];
    }
    if pivot == "is"
        && let Some(prep) = rest
            .first()
            .filter(|t| SLOT_PREPOSITIONS.iter().any(|p| t.is(p)))
    {
        pivot = format!("is {}", prep.text);
        rest = &rest[1..];
    }
    let value_toks: Vec<&Tok> = rest
        .iter()
        .filter(|t| !(t.is("now") || t.is("currently")))
        .skip_while(|t| t.is("a") || t.is("an") || t.is("the"))
        .collect();
    if value_toks.is_empty() || value_toks.len() > 8 {
        return None;
    }
    let strong = strong
        || subject
            .iter()
            .any(|w| SINGLE_VALUE_NOUNS.contains(&w.as_str()));
    if !strong {
        return None;
    }
    Some(Fact {
        subject,
        pivot,
        code_value: value_toks.iter().any(|t| looks_code(t)),
        value: value_toks.iter().map(|t| t.text.clone()).collect(),
        negated,
    })
}

fn supersedes(new: &Note, old: &Note) -> bool {
    if let (Some(n), Some(o)) = (&new.fact, &old.fact)
        && n.subject == o.subject
        && n.pivot == o.pivot
    {
        // Same key: the value decides, cue words are irrelevant.
        return if n.negated != o.negated {
            // "X is Y" ↔ "X is not Y". "X is not Y" vs "X is Z" can both hold.
            n.value == o.value
        } else {
            n.value != o.value && n.code_value == o.code_value
        };
    }
    cue_update(new, old)
}

/// Words after `idx` that name the thing being replaced: a code span, or up to three
/// consecutive non-stopword words.
fn phrase_after(toks: &[Tok], idx: usize) -> Vec<Tok> {
    let rest = toks.get(idx..).unwrap_or_default();
    if let Some(first) = rest.first()
        && first.code
    {
        return vec![first.clone()];
    }
    rest.iter()
        .take_while(|t| {
            !t.code
                && !STOPWORDS.contains(&t.text.as_str())
                && !CUE_WORDS.contains(&t.text.as_str())
        })
        .take(3)
        .cloned()
        .collect()
}

fn phrase_before(toks: &[Tok], idx: usize) -> Vec<Tok> {
    let mut end = idx;
    if end > 0 && (toks[end - 1].is("was") || toks[end - 1].is("were") || toks[end - 1].is("been"))
    {
        end -= 1;
    }
    match end.checked_sub(1).map(|i| &toks[i]) {
        Some(t) if t.code || !STOPWORDS.contains(&t.text.as_str()) => vec![t.clone()],
        _ => Vec::new(),
    }
}

fn specific(phrase: &[Tok]) -> bool {
    phrase
        .iter()
        .any(|t| t.code || looks_code(t) || t.text.chars().count() >= 3)
}

/// The phrase an update cue points back at ("instead of X", "no longer X", "renamed X to",
/// "X was renamed", "from X"), if any.
fn cue_reference(new: &Note) -> Option<Vec<Tok>> {
    let toks = &new.toks;
    let phrase = if let Some(i) = new.has(&["instead", "of"]) {
        phrase_after(toks, i + 2)
    } else if let Some(i) = new.has(&["no", "longer"]) {
        phrase_after(toks, i + 2)
    } else if let Some(i) = new.has(&["renamed"]).or_else(|| new.has(&["replaced"])) {
        match toks.get(i + 1) {
            Some(t) if t.is("from") => phrase_after(toks, i + 2),
            Some(t) if t.is("to") || t.is("by") || t.is("with") => phrase_before(toks, i),
            Some(_) => phrase_after(toks, i + 1),
            None => phrase_before(toks, i),
        }
    } else if let Some(i) = new.has(&["from"]) {
        phrase_after(toks, i + 1)
    } else {
        Vec::new()
    };
    specific(&phrase).then_some(phrase)
}

fn cue_update(new: &Note, old: &Note) -> bool {
    let has_cue = new.has(&["now"]).is_some()
        || new.has(&["no", "longer"]).is_some()
        || new.has(&["instead", "of"]).is_some()
        || new.has(&["moved"]).is_some()
        || new.has(&["switched"]).is_some()
        || new.has(&["migrated"]).is_some()
        || new.has(&["renamed"]).is_some()
        || new.has(&["replaced"]).is_some();
    if !has_cue {
        return false;
    }
    if let Some(phrase) = cue_reference(new) {
        // The cue names what changed; the old bullet must mention it.
        return old.contains_seq(&phrase);
    }
    let (n, o) = (new.content_words(), old.content_words());
    if n == o {
        return false;
    }
    let shared = n.intersection(&o).count();
    let differing_all_code = n.symmetric_difference(&o).all(|w| {
        looks_code(&Tok {
            text: w.clone(),
            code: w.contains(' '),
        })
    });
    let ratio_ok = shared * 2 >= n.len().max(o.len());
    ratio_ok && (shared >= 3 || (shared >= 2 && differing_all_code))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(lines: &[&str]) -> String {
        let mut s = String::from("# Project Memory\n\n");
        for l in lines {
            s.push_str("- ");
            s.push_str(l);
            s.push('\n');
        }
        s
    }

    fn hit(existing: &[&str], note: &str) -> Option<(usize, String)> {
        find_superseded_line(&memory(existing), note).map(|r| (r.line, r.old))
    }

    #[test]
    fn same_key_changed_value_is_a_replacement() {
        assert_eq!(
            hit(
                &["Keep prompts short", "Tests run with `cargo test`"],
                "Tests run with `cargo nextest`"
            ),
            Some((4, "Tests run with `cargo test`".into()))
        );
        assert_eq!(
            hit(&["Default branch is main"], "Default branch is dev"),
            Some((3, "Default branch is main".into()))
        );
        assert_eq!(
            hit(
                &["The default branch is main"],
                "- default branch is now `dev`"
            )
            .map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(
                &["The project's default branch is main"],
                "Default branch is now dev"
            )
            .map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(&["Dev server port: 3000"], "Dev server port: 8080").map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(&["Docs live in `docs/`"], "Docs moved to `site/docs`").map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(
                &["Default branch is master"],
                "Default branch is not master"
            )
            .map(|h| h.0),
            Some(3)
        );
    }

    #[test]
    fn update_cues_point_at_the_old_line() {
        assert_eq!(
            hit(
                &["Prefer small commits", "Run tests with `cargo test`"],
                "Use `cargo nextest` instead of `cargo test`"
            )
            .map(|h| h.0),
            Some(4)
        );
        assert_eq!(
            hit(
                &["CI runs clippy on every push", "Keep docs short"],
                "CI no longer runs clippy"
            )
            .map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(
                &["Config loader is `config.rs`", "Use tabs"],
                "`config.rs` was renamed to `settings.rs`"
            )
            .map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(
                &["Release notes go in NOTES.md"],
                "Release notes moved from NOTES.md to CHANGELOG.md"
            )
            .map(|h| h.0),
            Some(3)
        );
        assert_eq!(
            hit(
                &["Integration tests run in the `ci-linux` job on GitHub"],
                "Integration tests now run in the `ci-nix` job on GitHub"
            )
            .map(|h| h.0),
            Some(3)
        );
    }

    #[test]
    fn exact_duplicates_are_not_replacements() {
        assert_eq!(
            hit(&["Default branch is main"], "default branch is main"),
            None
        );
        assert_eq!(
            hit(&["Default branch is main"], "Default branch is now main"),
            None
        );
    }

    #[test]
    fn multi_valued_or_unrelated_facts_do_not_match() {
        // Multi-valued subjects.
        assert_eq!(hit(&["Project uses tokio"], "Project uses serde"), None);
        assert_eq!(hit(&["The API is async"], "The API is stable"), None);
        // Different slots / value kinds.
        assert_eq!(
            hit(
                &["Config file is TOML"],
                "Config file is at `~/.config/entropy`"
            ),
            None
        );
        assert_eq!(
            hit(&["Build dir is `target/`"], "Build dir is gitignored"),
            None
        );
        assert_eq!(
            hit(
                &["Dev server port is 3000"],
                "Dev server port is configurable"
            ),
            None
        );
        // Different subjects.
        assert_eq!(
            hit(
                &["Tests run with `cargo test`"],
                "Lints run with `cargo clippy`"
            ),
            None
        );
        assert_eq!(
            hit(&["Default branch is main"], "Release branch is dev"),
            None
        );
        // Negation that does not contradict.
        assert_eq!(
            hit(&["Default branch is main"], "Default branch is not master"),
            None
        );
        // No pivot, no cue.
        assert_eq!(
            hit(
                &["Run clippy before committing"],
                "Run tests before committing"
            ),
            None
        );
        // Pronoun subjects are too vague.
        assert_eq!(hit(&["It is fast"], "It is slow"), None);
    }

    #[test]
    fn weak_cues_need_strong_overlap_or_a_matching_reference() {
        assert_eq!(
            hit(&["Tests run in CircleCI"], "Tests now run in parallel"),
            None
        );
        assert_eq!(
            hit(&["Keep the prompt short"], "We now ship nightly builds"),
            None
        );
        // The referenced phrase is absent from the old line.
        assert_eq!(
            hit(&["Install deps with pnpm"], "Use bun instead of yarn"),
            None
        );
    }

    #[test]
    fn ambiguous_matches_are_skipped() {
        assert_eq!(
            hit(
                &["Format with `cargo test` in CI", "Run `cargo test` locally"],
                "Use `cargo nextest` instead of `cargo test`"
            ),
            None
        );
    }

    #[test]
    fn only_bullets_are_candidates() {
        let existing = "# Default branch is main\n\nDefault branch is main\n";
        assert_eq!(
            find_superseded_line(existing, "Default branch is dev"),
            None
        );
    }
}
