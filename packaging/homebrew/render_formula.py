#!/usr/bin/env python3
"""Generates a multi-platform Homebrew formula (`entropy.rb`) from release SHA256SUMS.txt."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED_TARGETS = (
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-gnu",
)


def parse_checksums(text: str) -> dict[str, str]:
    """Parses `<sha256>  <filename>` lines into `{filename: sha256}`."""
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed checksum line: {raw_line!r}")
        digest = parts[0].lower()
        filename = parts[1].strip().lstrip("*")
        while filename.startswith("./"):
            filename = filename[2:]
        if not filename:
            raise ValueError(f"Missing filename in checksum line: {raw_line!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid SHA256 digest {digest!r} for {filename}")
        if filename in out and out[filename] != digest:
            raise ValueError(f"Conflicting SHA256 digests for {filename}")
        out[filename] = digest
    return out


def render_formula(tag: str, repo: str, checksums: dict[str, str]) -> str:
    """Renders a Homebrew `Entropy` formula targeting macOS (arm64/x64) and Linux (arm64/x64)."""
    clean_tag = tag.strip()
    if not re.fullmatch(r"[vV]?[0-9A-Za-z._+-]+", clean_tag):
        raise ValueError(f"Invalid release tag: {tag!r}")
    version = clean_tag[1:] if clean_tag[:1] in ("v", "V") else clean_tag
    if not version or not version[0].isdigit():
        raise ValueError(f"Invalid release tag version: {tag!r}")
    clean_repo = repo.strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", clean_repo):
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")

    def sha_for(target: str) -> str:
        archive = f"entropy-{clean_tag}-{target}.tar.gz"
        if archive not in checksums:
            raise KeyError(f"Missing checksum for {archive}")
        return checksums[archive]

    base = f"https://github.com/{clean_repo}/releases/download/{clean_tag}"
    arm_mac = sha_for("aarch64-apple-darwin")
    x64_mac = sha_for("x86_64-apple-darwin")
    arm_linux = sha_for("aarch64-unknown-linux-gnu")
    x64_linux = sha_for("x86_64-unknown-linux-gnu")

    return f'''class Entropy < Formula
  desc "Lean, local-model-first coding agent harness and terminal UI"
  homepage "https://github.com/{clean_repo}"
  version "{version}"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "{base}/entropy-{clean_tag}-aarch64-apple-darwin.tar.gz"
      sha256 "{arm_mac}"
    else
      url "{base}/entropy-{clean_tag}-x86_64-apple-darwin.tar.gz"
      sha256 "{x64_mac}"
    end
  end

  on_linux do
    if Hardware::CPU.arm? && Hardware::CPU.is_64_bit?
      url "{base}/entropy-{clean_tag}-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "{arm_linux}"
    elsif Hardware::CPU.intel? && Hardware::CPU.is_64_bit?
      url "{base}/entropy-{clean_tag}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "{x64_linux}"
    end
  end

  def install
    bin.install "entropy"
  end

  def post_install
    quiet_system "#{{bin}}/entropy", "--version"
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/entropy --version")
  end
end
'''


def run_self_test() -> int:
    sample = "\n".join(
        f"{str(i + 1) * 64}  entropy-v0.4.0-{target}.tar.gz"
        for i, target in enumerate(REQUIRED_TARGETS)
    )
    parsed = parse_checksums(sample)
    assert len(parsed) == 4
    formula = render_formula("v0.4.0", "aagedal/entropy", parsed)
    assert 'class Entropy < Formula' in formula
    assert 'version "0.4.0"' in formula
    assert 'entropy-v0.4.0-aarch64-apple-darwin.tar.gz' in formula
    assert 'entropy-v0.4.0-x86_64-apple-darwin.tar.gz' in formula
    assert 'entropy-v0.4.0-aarch64-unknown-linux-gnu.tar.gz' in formula
    assert 'entropy-v0.4.0-x86_64-unknown-linux-gnu.tar.gz' in formula
    assert 'sha256 "' + ("1" * 64) + '"' in formula
    assert 'sha256 "' + ("4" * 64) + '"' in formula
    assert 'quiet_system "#{bin}/entropy", "--version"' in formula
    assert 'assert_match version.to_s, shell_output("#{bin}/entropy --version")' in formula
    assert "elsif Hardware::CPU.intel? && Hardware::CPU.is_64_bit?" in formula

    # `./` prefix from `sha256sum ./file` is normalized cleanly.
    prefixed = f"{'a' * 64}  *./entropy-v0.4.0-aarch64-apple-darwin.tar.gz\n"
    assert parse_checksums(prefixed) == {"entropy-v0.4.0-aarch64-apple-darwin.tar.gz": "a" * 64}

    # Conflicting duplicate checksums and invalid tags/repos fail loudly.
    for bad_input in (
        f"{'a' * 64}  foo.tar.gz\n{'b' * 64}  foo.tar.gz\n",
    ):
        try:
            parse_checksums(bad_input)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for conflicting duplicate checksum")

    for bad_tag, bad_repo in (
        ("vv0.4.0", "aagedal/entropy"),
        ('v0.4.0"#{evil}', "aagedal/entropy"),
        ("v0.4.0", "aagedal/entropy#bad"),
    ):
        try:
            render_formula(bad_tag, bad_repo, parsed)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {(bad_tag, bad_repo)!r}")

    print("render_formula self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Homebrew formula for Entropy releases")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test")
    parser.add_argument("--tag", help="Release tag (e.g. v0.4.0)")
    parser.add_argument("--repo", default="aagedal/entropy", help="GitHub owner/repo")
    parser.add_argument("--checksums", type=Path, help="Path to SHA256SUMS.txt")
    parser.add_argument("--output", type=Path, help="Output path for entropy.rb")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.tag or not args.checksums:
        parser.error("--tag and --checksums are required unless --self-test is set")

    checksums = parse_checksums(args.checksums.read_text(encoding="utf-8"))
    formula = render_formula(args.tag, args.repo, checksums)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formula, encoding="utf-8")
    else:
        sys.stdout.write(formula)
    return 0


if __name__ == "__main__":
    sys.exit(main())
