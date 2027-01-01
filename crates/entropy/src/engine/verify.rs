//! Lean detection of unverified "tests/build pass" claims in a final assistant reply.
//!
//! Outside persistent mode the engine only nudges when the reply *claims* a passing check that
//! the turn's own tool history does not support: files changed after the last `bash` run, the
//! last `bash` run failed, or a command the user literally asked to run was never run. Nothing is
//! added to the always-on prompt; the nudge is one short user message at most once per turn.

use std::sync::LazyLock;

use regex::Regex;

/// Phrases that assert a check passed. Matched case-insensitively on word boundaries.
static CLAIM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?ix)
        \b(?:
            (?:all\s+|the\s+)?(?:unit\s+|integration\s+)?tests?(?:\s+suite)?\s+(?:now\s+|all\s+|still\s+)?
                (?:pass(?:es|ed)?|(?:are|is)\s+(?:now\s+)?(?:passing|green))\b
          | (?:all\s+)?\d+\s+tests?\s+pass(?:es|ed)?\b
          | (?:the\s+)?(?:build|project|crate|code)\s+(?:now\s+)?
                (?:builds?\s+(?:successfully|cleanly)|compiles?\s+(?:successfully|cleanly)
                  |succeed(?:s|ed)|pass(?:es|ed)|is\s+(?:green|passing))\b
          | builds?\s+(?:successfully|cleanly)\b
          | compiles?\s+(?:successfully|cleanly|without\s+(?:errors|warnings))\b
          | `?(?:cargo|npm|pnpm|yarn|bun|go|make|just)\s+(?:run\s+)?(?:test|build|check|clippy)[^`\n]{0,40}`?\s+
                (?:now\s+)?(?:pass(?:es|ed)?|succeed(?:s|ed)|is\s+clean|(?:runs|ran)\s+clean(?:ly)?)\b
          | `?pytest[^`\n]{0,40}`?\s+(?:now\s+)?(?:pass(?:es|ed)?|succeed(?:s|ed))\b
        )",
    )
    .expect("valid claim regex")
});

/// Words in the same clause, just before a claim, that make it conditional, negated, or a plan
/// rather than an assertion ("make sure tests pass", "not all tests pass", "once the build succeeds").
static HEDGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:not|no|never|n't|if|once|until|unless|when|whether|ensure|ensuring|make\s+sure|verify|verifying|check|checking|confirm|should|would|could|will|might|may|must|expect|expected|hopefully|to\s+see|so\s+that|before|after)\b|n't\b",
    )
    .expect("valid hedge regex")
});

/// How far back (in bytes, within the same clause) to look for hedging words.
const HEDGE_WINDOW: usize = 48;

/// Returns `true` when `reply` asserts that tests or the build pass.
///
/// Conservative: fenced code blocks, quoted lines, and hedged/negated/conditional mentions never
/// count, so plans ("I'll make sure tests pass") and reports of failure do not trigger a nudge.
pub(crate) fn claims_checks_pass(reply: &str) -> bool {
    let text = strip_fenced_code(reply);
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('>') {
            continue;
        }
        for m in CLAIM_RE.find_iter(line) {
            let clause_start = line[..m.start()]
                .rfind(['.', '!', '?', ';', ':', ','])
                .map_or(0, |i| i + 1);
            let mut window_start = m.start().saturating_sub(HEDGE_WINDOW).max(clause_start);
            while !line.is_char_boundary(window_start) {
                window_start += 1;
            }
            let prefix = &line[window_start..m.start()];
            let tail = &line[m.end()..];
            let negated_after = tail.trim_start().to_ascii_lowercase().starts_with("except")
                || tail.trim_start().starts_with('?');
            if !HEDGE_RE.is_match(prefix) && !negated_after {
                return true;
            }
        }
    }
    false
}

fn strip_fenced_code(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

static DIRECTIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:re-?run|run|execute)\b\s*(?:(?:the|all|our|my|full|unit|test|tests|suite|checks?)\s+)*(?:(?:using|with|via)\s+)?:?\s*`([^`\n]{2,200})`")
        .expect("valid directive regex")
});

static NEGATED_DIRECTIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:do\s*n[o']t|don'?t|never|without|avoid|no\s+need\s+to|instead\s+of|not|if|example|e\.g\.|such\s+as)\b")
        .expect("valid negated directive regex")
});

/// Runner words a requested command must start with (after env/`cd` prefixes are ignored) to be
/// treated as a verification request; "run `ls`" is an ordinary instruction, not a check.
const RUNNERS: &[&str] = &[
    "cargo",
    "npm",
    "pnpm",
    "yarn",
    "bun",
    "deno",
    "npx",
    "go",
    "make",
    "just",
    "pytest",
    "python",
    "python3",
    "tox",
    "uv",
    "mvn",
    "gradle",
    "./gradlew",
    "dotnet",
    "swift",
    "zig",
    "ctest",
    "mix",
    "bundle",
    "rake",
    "rspec",
    "jest",
    "vitest",
    "tsc",
    "ruff",
    "mypy",
    "eslint",
];

/// Backticked verification commands the user literally asked to run ("run `cargo test -p x`").
///
/// Negated, conditional, or example uses in the same sentence name nothing. Commands are returned
/// verbatim (trimmed); matching against executed commands is literal substring containment.
pub(crate) fn requested_verification_commands(user_text: &str) -> Vec<String> {
    let text = strip_fenced_code(user_text);
    let mut out: Vec<String> = Vec::new();
    for caps in DIRECTIVE_RE.captures_iter(&text) {
        let (Some(whole), Some(cmd)) = (caps.get(0), caps.get(1)) else {
            continue;
        };
        let sentence_start = text[..whole.start()]
            .rfind(['.', '!', '?', '\n'])
            .map_or(0, |i| i + 1);
        if NEGATED_DIRECTIVE_RE.is_match(&text[sentence_start..whole.start()]) {
            continue;
        }
        let cmd = cmd.as_str().trim();
        let first = cmd.split_whitespace().next().unwrap_or("");
        if !RUNNERS.contains(&first) {
            continue;
        }
        if !out.iter().any(|c| c == cmd) {
            out.push(cmd.to_string());
        }
        if out.len() >= 8 {
            break;
        }
    }
    out
}

/// Why a claimed pass is unsupported by this turn's tool history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnverifiedClaim {
    /// Files were modified after the last `bash` run (or no `bash` ran after editing).
    EditedAfterCheck,
    /// The most recent `bash` run ended with a non-zero exit status.
    LastCheckFailed,
    /// The user asked to run this exact command and it never ran this turn.
    RequestedCommandNotRun(String),
}

impl UnverifiedClaim {
    pub(crate) fn nudge(&self) -> String {
        let why = match self {
            Self::EditedAfterCheck => {
                "files were modified after the last command you ran".to_string()
            }
            Self::LastCheckFailed => "the last command you ran exited with a failure".to_string(),
            Self::RequestedCommandNotRun(cmd) => {
                format!("the requested `{cmd}` was never run")
            }
        };
        format!(
            "Your reply says checks pass, but {why}. Run the relevant check now and report its actual result (or correct the claim)."
        )
    }
}

/// Decides whether a final reply's pass claim needs one verification nudge.
pub(crate) fn unverified_claim(
    reply: &str,
    mutated_since_last_bash: bool,
    last_bash_failed: bool,
    requested: &[String],
    bash_commands_run: &[String],
) -> Option<UnverifiedClaim> {
    if !claims_checks_pass(reply) {
        return None;
    }
    if let Some(cmd) = requested.iter().find(|cmd| {
        !bash_commands_run
            .iter()
            .any(|ran| ran.contains(cmd.as_str()))
    }) {
        return Some(UnverifiedClaim::RequestedCommandNotRun(cmd.clone()));
    }
    if mutated_since_last_bash {
        return Some(UnverifiedClaim::EditedAfterCheck);
    }
    if last_bash_failed {
        return Some(UnverifiedClaim::LastCheckFailed);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_plain_pass_claims() {
        for s in [
            "All tests pass.",
            "Done — the tests now pass and clippy is happy.",
            "Fixed the bug; tests passed.",
            "The build succeeds and all 42 tests pass.",
            "It builds successfully.",
            "`cargo test` passes.",
            "cargo test -p entropy passes now",
            "The test suite is green.",
            "Everything compiles cleanly.",
        ] {
            assert!(claims_checks_pass(s), "expected claim: {s}");
        }
    }

    #[test]
    fn ignores_hedged_negated_planned_or_quoted_mentions() {
        for s in [
            "I'll make sure tests pass before finishing.",
            "Not all tests pass yet: two fail in parser.rs.",
            "Once the build succeeds, run the migration.",
            "Let me verify the tests pass.",
            "You should check that tests pass on CI.",
            "If tests pass, merge it.",
            "Do the tests pass?",
            "> tests pass",
            "```\ntest result: ok. tests pass\n```",
            "The tests fail with a linker error.",
            "I couldn't run the tests, so I can't confirm the build succeeds.",
            "Two tests fail; the others pass.",
        ] {
            assert!(!claims_checks_pass(s), "unexpected claim: {s}");
        }
    }

    #[test]
    fn extracts_literal_requested_commands() {
        assert_eq!(
            requested_verification_commands("Fix it and run `cargo test -p entropy` afterwards."),
            vec!["cargo test -p entropy".to_string()]
        );
        assert_eq!(
            requested_verification_commands("Please run the tests with `npm test`, then report."),
            vec!["npm test".to_string()]
        );
        assert!(requested_verification_commands("Don't run `cargo test`, it is slow.").is_empty());
        assert!(requested_verification_commands("Run `ls -la` and tell me.").is_empty());
        assert!(requested_verification_commands("If it fails, run `cargo test`.").is_empty());
        assert!(requested_verification_commands("What does `cargo test` do?").is_empty());
    }

    #[test]
    fn unverified_claim_requires_a_claim_and_a_gap() {
        let req = vec!["cargo test -p entropy".to_string()];
        assert_eq!(
            unverified_claim("Tests pass.", false, false, &[], &[]),
            None
        );
        assert_eq!(
            unverified_claim("Tests pass.", true, false, &[], &[]),
            Some(UnverifiedClaim::EditedAfterCheck)
        );
        assert_eq!(
            unverified_claim("Tests pass.", false, true, &[], &[]),
            Some(UnverifiedClaim::LastCheckFailed)
        );
        assert_eq!(
            unverified_claim("Tests pass.", false, false, &req, &["cargo build".into()]),
            Some(UnverifiedClaim::RequestedCommandNotRun(
                "cargo test -p entropy".into()
            ))
        );
        assert_eq!(
            unverified_claim(
                "Tests pass.",
                false,
                false,
                &req,
                &["cd crates && cargo test -p entropy -- --nocapture".into()]
            ),
            None
        );
        // No claim: never nudges even when every gap is present.
        assert_eq!(
            unverified_claim("I edited foo.rs.", true, true, &req, &[]),
            None
        );
        assert!(UnverifiedClaim::EditedAfterCheck.nudge().len() < 200);
    }
}
