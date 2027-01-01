use super::*;

#[test]
fn parses_sandbox_modes() {
    assert_eq!(SandboxMode::parse("off"), Some(SandboxMode::Off));
    assert_eq!(SandboxMode::parse("workspace"), Some(SandboxMode::Workspace));
    assert_eq!(SandboxMode::parse("workspace-net"), Some(SandboxMode::WorkspaceNet));
    assert!(SandboxMode::Workspace.is_enabled());
    assert!(!SandboxMode::Workspace.allows_network());
    assert!(SandboxMode::WorkspaceNet.allows_network());
}

#[cfg(unix)]
#[test]
fn builds_seatbelt_profile_confining_writes_and_hiding_credentials() {
    let ws = Path::new("/Users/dev/project");
    let home = Path::new("/Users/dev");
    let tmp = Path::new("/var/folders/tmp");

    let offline = build_macos_seatbelt_profile(ws, Some(home), tmp, false);
    assert!(offline.contains("(deny default)"));
    assert!(offline.contains("(subpath \"/Users/dev/project\")"));
    assert!(offline.contains("(deny file-read* (subpath \"/Users/dev/.ssh\")"));
    assert!(offline.contains("(deny file-read* (subpath \"/Users/dev/.aws\")"));
    assert!(!offline.contains("(allow network*)"));

    let online = build_macos_seatbelt_profile(ws, Some(home), tmp, true);
    assert!(!online.contains("(allow network*)"), "WorkspaceNet must not emit blanket network*:\n{online}");
    assert!(online.contains("(allow network-outbound (remote ip))"), "{online}");
    assert!(online.contains("(allow network-inbound (local ip))"), "{online}");
    assert!(online.contains("(allow network-bind (local ip))"), "{online}");
    assert!(online.contains("(allow network-outbound (remote unix-socket"), "{online}");
}

#[test]
fn builds_bwrap_args_with_ro_root_rw_workspace_and_network_toggle() {
    let ws = Path::new("/home/dev/project");
    let offline = build_linux_bwrap_args(ws, None, "/bin/sh", "cargo test", false);
    assert!(offline.contains(&"--ro-bind".to_string()));
    assert!(offline.contains(&"--bind".to_string()));
    assert!(offline.contains(&"--unshare-net".to_string()));
    assert_eq!(offline.last().map(String::as_str), Some("cargo test"));

    let online = build_linux_bwrap_args(ws, None, "/bin/sh", "cargo test", true);
    assert!(!online.contains(&"--unshare-net".to_string()));
}

#[test]
fn bwrap_masks_both_credential_dirs_and_files() {
    let dir = std::env::temp_dir().join(format!("entropy-bwrap-mask-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ssh = dir.join(".ssh");
    let netrc = dir.join(".netrc");
    let git_creds = dir.join(".git-credentials");
    std::fs::create_dir_all(&ssh).unwrap();
    std::fs::write(&netrc, "machine example.com password secret\n").unwrap();
    std::fs::write(&git_creds, "https://user:token@github.com\n").unwrap();

    let ws = dir.join("project");
    let args = build_linux_bwrap_args(&ws, Some(&dir), "/bin/sh", "ls", false);

    // Directory `.ssh` is masked with `--tmpfs`.
    let ssh_pos = args.iter().position(|a| a == &ssh.display().to_string()).unwrap();
    assert_eq!(args[ssh_pos - 1], "--tmpfs");

    // Regular files `.netrc` and `.git-credentials` are masked with `--ro-bind /dev/null <path>`.
    for file in [&netrc, &git_creds] {
        let pos = args.iter().position(|a| a == &file.display().to_string()).unwrap();
        assert_eq!(args[pos - 1], "/dev/null");
        assert_eq!(args[pos - 2], "--ro-bind");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn extra_writable_paths_allow_caches_but_reject_sensitive_credential_dirs() {
    let dir = std::env::temp_dir().join(format!("entropy-sb-extras-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cargo_cache = dir.join(".cargo");
    let ssh_dir = dir.join(".ssh");
    let ws = dir.join("project");
    std::fs::create_dir_all(&cargo_cache).unwrap();
    std::fs::create_dir_all(&ssh_dir).unwrap();
    std::fs::create_dir_all(&ws).unwrap();

    let extras = vec![cargo_cache.clone(), ssh_dir.clone(), PathBuf::from("/"), dir.join(".config")];

    let sbpl = build_macos_seatbelt_profile_with_extras(&ws, Some(&dir), &dir, false, &extras);
    let canon_cargo = std::fs::canonicalize(&cargo_cache).unwrap();
    assert!(sbpl.contains(&format!("(subpath \"{}\")", canon_cargo.display())), "{sbpl}");
    // `.ssh`, `/`, and `.config` (ancestor of `.config/gh`) must never appear in `(allow file-write* ...)`.
    let allow_write_block = sbpl
        .split("(allow file-write*")
        .nth(1)
        .unwrap()
        .split("(deny file-read*")
        .next()
        .unwrap();
    assert!(!allow_write_block.contains(".ssh"), "sensitive dir leaked into write rules:\n{allow_write_block}");
    assert!(!allow_write_block.contains(".config"), "sensitive ancestor leaked into write rules:\n{allow_write_block}");
    assert!(!allow_write_block.contains("(subpath \"/\")"), "root leaked into write rules:\n{allow_write_block}");
    // Seatbelt must also emit `(deny file-write* ...)` AFTER `(allow file-write* ...)`.
    assert!(sbpl.contains("(deny file-write* (subpath \"") && sbpl.contains(".ssh"), "{sbpl}");

    #[cfg(unix)]
    {
        let link_to_ssh = dir.join("cache-link");
        std::os::unix::fs::symlink(&ssh_dir, &link_to_ssh).unwrap();
        let sbpl_link = build_macos_seatbelt_profile_with_extras(
            &ws,
            Some(&dir),
            &dir,
            false,
            std::slice::from_ref(&link_to_ssh),
        );
        let write_sec_link = sbpl_link
            .split("(allow file-write*")
            .nth(1)
            .unwrap()
            .split("(deny file-read*")
            .next()
            .unwrap();
        assert!(!write_sec_link.contains("cache-link"), "symlink to .ssh leaked into write rules:\n{write_sec_link}");
    }

    let bwrap = build_linux_bwrap_args_with_extras(&ws, Some(&dir), "/bin/sh", "cargo test", false, &extras);
    assert!(bwrap.contains(&"--unshare-pid".to_string()));
    assert!(bwrap.contains(&"--unshare-ipc".to_string()));
    assert!(bwrap.contains(&"--unshare-uts".to_string()));
    assert!(bwrap.contains(&"--new-session".to_string()));
    let cargo_str = canon_cargo.display().to_string();
    assert!(bwrap.windows(3).any(|w| w == ["--bind", cargo_str.as_str(), cargo_str.as_str()]), "{bwrap:?}");
    let ssh_str = ssh_dir.display().to_string();
    assert!(!bwrap.windows(3).any(|w| w == ["--bind", ssh_str.as_str(), ssh_str.as_str()]), "{bwrap:?}");
    // Credential masks must appear AFTER workspace `--bind` so even `ws == home` cannot unmask them.
    let canon_ws = std::fs::canonicalize(&ws).unwrap().display().to_string();
    let ws_bind_pos = bwrap.iter().position(|a| a == &canon_ws).unwrap();
    let ssh_mask_pos = bwrap.iter().rposition(|a| a == &ssh_str).unwrap();
    assert!(ssh_mask_pos > ws_bind_pos, "bwrap credential mask must follow workspace bind: {bwrap:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn landlock_policy_allows_workspace_and_caches_while_excluding_sensitive_credentials() {
    let dir = std::env::temp_dir().join(format!("entropy-landlock-pol-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ws = dir.join("project");
    let cargo_cache = dir.join(".cargo");
    let ssh_dir = dir.join(".ssh");
    let aws_dir = dir.join(".aws");
    let gh_dir = dir.join(".config/gh");
    let git_cfg_dir = dir.join(".config/git");
    let tmp = dir.join("tmp");
    for d in [&ws, &cargo_cache, &ssh_dir, &aws_dir, &gh_dir, &git_cfg_dir, &tmp] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(dir.join(".netrc"), "secret").unwrap();
    std::fs::write(dir.join(".bashrc"), "export PATH=$PATH").unwrap();

    let extras = vec![cargo_cache.clone(), ssh_dir.clone(), PathBuf::from("/"), dir.join(".config")];
    let pol = build_linux_landlock_policy(&ws, Some(&dir), &tmp, false, &extras);

    assert!(pol.block_tcp_network);
    let canon_ws = std::fs::canonicalize(&ws).unwrap();
    let canon_cargo = std::fs::canonicalize(&cargo_cache).unwrap();
    let canon_git_cfg = std::fs::canonicalize(&git_cfg_dir).unwrap();
    let canon_bashrc = std::fs::canonicalize(dir.join(".bashrc")).unwrap();

    assert!(pol.read_write_paths.contains(&canon_ws), "{pol:?}");
    assert!(pol.read_write_paths.contains(&canon_cargo), "{pol:?}");
    assert!(pol.read_only_paths.contains(&canon_git_cfg), "non-sensitive ~/.config/git should stay readable: {pol:?}");
    assert!(pol.read_only_paths.contains(&canon_bashrc), "non-sensitive ~/.bashrc should stay readable: {pol:?}");

    // Neither `/` nor `$HOME` nor any sensitive credential dir/file may appear in ANY allow-list.
    let canon_home = std::fs::canonicalize(&dir).unwrap();
    let canon_config = std::fs::canonicalize(dir.join(".config")).unwrap();
    for p in pol.read_only_paths.iter().chain(pol.read_write_paths.iter()) {
        let s = p.display().to_string();
        assert_ne!(p, &PathBuf::from("/"), "root `/` must never be allowed in Landlock");
        assert_ne!(p, &canon_home, "$HOME must never be allowed wholesale in Landlock");
        assert_ne!(p, &canon_config, "~/.config must never be allowed wholesale in Landlock");
        assert!(!s.contains(".ssh"), "sensitive .ssh leaked into Landlock policy: {s}");
        assert!(!s.contains(".aws"), "sensitive .aws leaked into Landlock policy: {s}");
        assert!(!s.contains(".netrc"), "sensitive .netrc leaked into Landlock policy: {s}");
        assert!(!s.ends_with("/gh") && !s.contains("/.config/gh"), "sensitive .config/gh leaked: {s}");
    }

    // Even if the user opens `$HOME` directly as the workspace, sensitive dirs stay excluded.
    let home_ws_pol = build_linux_landlock_policy(&dir, Some(&dir), &tmp, true, &[]);
    assert!(!home_ws_pol.block_tcp_network);
    assert!(!home_ws_pol.read_write_paths.contains(&canon_home));
    assert!(home_ws_pol.read_write_paths.iter().all(|p| !p.display().to_string().contains(".ssh")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_landlock_enforces_workspace_write_and_credential_isolation() {
    let Some(abi) = landlock::probe_abi_version() else {
        // Skip gracefully on pre-5.13 kernels where Landlock is disabled.
        return;
    };
    // Place the synthetic `$HOME` outside `/tmp` (which Landlock always allows read-write)
    // so writes to `outside/` and reads of `.ssh/` are genuinely restricted by the ruleset.
    let base_dir = std::env::current_dir()
        .map(|d| d.join("target"))
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir = base_dir.join(format!("entropy-ll-exec-{}", std::process::id()));
    let resolved_dir = resolve_best_effort(&dir);
    if resolved_dir.starts_with("/tmp") || resolved_dir.starts_with("/var/tmp") {
        return;
    }
    struct CleanupGuard(PathBuf);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _cleanup = CleanupGuard(dir.clone());

    let ws = dir.join("workspace");
    let outside = dir.join("outside");
    let ssh = dir.join(".ssh");
    let tmp = std::env::temp_dir();
    for d in [&ws, &outside, &ssh] {
        std::fs::create_dir_all(d).unwrap();
    }
    let secret_file = ssh.join("id_test");
    std::fs::write(&secret_file, "TOP_SECRET_KEY").unwrap();

    let policy = build_linux_landlock_policy(&ws, Some(&dir), &tmp, true, &[]);
    let run_under_landlock = |shell_cmd: &str| {
        let prepared = landlock::PreparedLandlock::from_policy(&policy, abi);
        let mut cmd = std::process::Command::new("/bin/sh");
        cmd.args(["-c", shell_cmd]).current_dir(&ws);
        use std::os::unix::process::CommandExt as _;
        unsafe {
            cmd.pre_exec(move || prepared.apply_in_child());
        }
        cmd.output().expect("spawn landlock child")
    };

    // 1. Writing inside workspace succeeds.
    let ok_ws = run_under_landlock("echo hello > ok.txt && cat ok.txt");
    assert!(ok_ws.status.success(), "workspace write failed: {}", String::from_utf8_lossy(&ok_ws.stderr));
    assert_eq!(String::from_utf8_lossy(&ok_ws.stdout).trim(), "hello");

    // 2. Writing outside workspace (into read-only sibling dir) is blocked.
    let denied_write = run_under_landlock(&format!("echo bad > {}/escape.txt", outside.display()));
    assert!(!denied_write.status.success(), "write outside workspace should be denied by Landlock");
    assert!(!outside.join("escape.txt").exists());

    // 3. Reading sensitive ~/.ssh/id_test is blocked.
    let denied_read = run_under_landlock(&format!("cat {}", secret_file.display()));
    assert!(!denied_read.status.success(), "reading ~/.ssh should be denied by Landlock");
    assert!(!String::from_utf8_lossy(&denied_read.stdout).contains("TOP_SECRET_KEY"));

    // 4. Reading parent process environment via `/proc/$PPID/environ` is blocked.
    let denied_ppid = run_under_landlock(&format!("cat /proc/{}/environ", std::process::id()));
    assert!(
        !denied_ppid.status.success(),
        "reading /proc/$PPID/environ should be denied by Landlock"
    );
}

#[cfg(unix)]
#[test]
fn landlock_home_enumeration_ignores_self_symlink_loops() {
    let dir = std::env::temp_dir().join(format!("entropy-ll-loop-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".config/gh")).unwrap();
    std::fs::create_dir_all(dir.join("notes")).unwrap();
    // Self-referential symlink inside `$HOME` must not recurse infinitely or leak `$HOME`.
    std::os::unix::fs::symlink(&dir, dir.join("loop_home")).unwrap();

    let ws = dir.join("notes");
    let tmp = std::env::temp_dir();
    let policy = build_linux_landlock_policy(&ws, Some(&dir), &tmp, true, &[]);
    let canon_dir = resolve_best_effort(&dir);
    assert!(
        !policy.read_only_paths.contains(&canon_dir),
        "symlink to $HOME must not leak $HOME into read_only_paths"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn sandbox_hides_entropy_config_rejects_unsafe_tmpdir_and_masks_run() {
    let dir = std::env::temp_dir().join(format!("entropy-sb-hardening-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ws = dir.join("project");
    let entropy_cfg = dir.join(".config/entropy");
    let cargo_dir = dir.join(".cargo");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&entropy_cfg).unwrap();
    std::fs::create_dir_all(&cargo_dir).unwrap();
    std::fs::write(entropy_cfg.join("config.toml"), "api_key = \"sk-secret\"\n").unwrap();
    std::fs::write(cargo_dir.join("credentials.toml"), "token = \"crates-secret\"\n").unwrap();
    std::fs::create_dir_all(cargo_dir.join("registry")).unwrap();

    // Seatbelt: hides `.config/entropy`, rejects unsafe `TMPDIR=/` or `$HOME`, no blanket mach-lookup.
    let sbpl = build_macos_seatbelt_profile(&ws, Some(&dir), Path::new("/"), false);
    assert!(sbpl.contains(".config/entropy"), "{sbpl}");
    assert!(!sbpl.contains("(allow mach-lookup)\n"), "blanket mach-lookup must be replaced");
    assert!(!sbpl.contains("(allow network-outbound (local unix))"), "blanket unix sockets must be scoped");
    let write_block = sbpl.split("(allow file-write*").nth(1).unwrap().split("(deny file-read*").next().unwrap();
    assert!(!write_block.contains("(subpath \"/\")"), "unsafe TMPDIR=/ leaked into write rules");

    // Bubblewrap: masks `/run` and isolates IPC/UTS/caps.
    let bwrap = build_linux_bwrap_args(&ws, Some(&dir), "/bin/sh", "ls", false);
    assert!(bwrap.windows(2).any(|w| w == ["--tmpfs", "/run"]));
    assert!(bwrap.contains(&"--unshare-ipc".to_string()));
    assert!(bwrap.windows(2).any(|w| w == ["--cap-drop", "ALL"]));

    // Landlock: excludes `.config/entropy`, `/run`, `/proc`, unsafe `TMPDIR=$HOME`, and `.cargo/credentials.toml`.
    let ll = build_linux_landlock_policy(&ws, Some(&dir), &dir, false, std::slice::from_ref(&cargo_dir));
    let canon_home = resolve_best_effort(&dir);
    for p in ll.read_only_paths.iter().chain(ll.read_write_paths.iter()) {
        let s = p.display().to_string();
        assert_ne!(p, &PathBuf::from("/run"));
        assert_ne!(p, &PathBuf::from("/proc"));
        assert_ne!(p, &canon_home);
        assert!(!s.contains(".config/entropy"), "leaked .config/entropy: {s}");
        assert!(!s.contains("credentials.toml"), "leaked .cargo/credentials.toml: {s}");
    }
    assert!(is_sensitive_sandbox_env_var("ANTHROPIC_API_KEY"));
    assert!(is_sensitive_sandbox_env_var("AWS_SECRET_ACCESS_KEY"));
    assert!(is_sensitive_sandbox_env_var("GH_TOKEN"));
    assert!(is_sensitive_sandbox_env_var("CARGO_REGISTRY_TOKEN"));
    assert!(!is_sensitive_sandbox_env_var("PATH"));
    assert!(!is_sensitive_sandbox_env_var("CARGO_HOME"));
    assert!(!is_sensitive_sandbox_env_var("HOME"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn seatbelt_scopes_unix_sockets_and_scrubs_tmux() {
    let ws = Path::new("/Users/dev/project");
    let home = Path::new("/Users/dev");
    let dedicated_tmp = Path::new("/var/folders/entropy-sb-dedicated");

    for allow_net in [false, true] {
        let sbpl = build_macos_seatbelt_profile(ws, Some(home), dedicated_tmp, allow_net);
        assert!(!sbpl.contains("(allow network*)"), "{sbpl}");
        assert!(
            sbpl.contains("(allow network-outbound (remote unix-socket (require-any"),
            "remote unix-socket must wrap subpaths in require-any:\n{sbpl}"
        );
        assert!(
            sbpl.contains("(allow network-inbound (local unix-socket (require-any"),
            "local unix-socket inbound must wrap subpaths in require-any:\n{sbpl}"
        );
        assert!(
            sbpl.contains("(allow network-bind (local unix-socket (require-any"),
            "local unix-socket bind must wrap subpaths in require-any:\n{sbpl}"
        );
        let sock_section = sbpl
            .split("(allow network-outbound (remote unix-socket")
            .nth(1)
            .expect("expected scoped unix-socket section");
        assert!(
            !sock_section.contains("(subpath \"/tmp\")"),
            "blanket /tmp leaked into unix_sock_subpaths:\n{sock_section}"
        );
        assert!(
            !sock_section.contains("(subpath \"/private/tmp\")"),
            "blanket /private/tmp leaked into unix_sock_subpaths:\n{sock_section}"
        );
        assert!(
            sock_section.contains("(subpath \"/var/folders/entropy-sb-dedicated\")"),
            "dedicated temp_dir missing from unix_sock_subpaths:\n{sock_section}"
        );

        // Passing `/tmp` or `/private/tmp` directly must also NOT expose it in unix_sock_subpaths.
        let sbpl_shared_tmp = build_macos_seatbelt_profile(ws, Some(home), Path::new("/private/tmp"), allow_net);
        let sock_shared = sbpl_shared_tmp
            .split("(allow network-outbound (remote unix-socket")
            .nth(1)
            .expect("expected scoped unix-socket section");
        assert!(
            !sock_shared.contains("(subpath \"/private/tmp\")"),
            "shared /private/tmp must not appear in unix_sock_subpaths:\n{sock_shared}"
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let mut cmd = std::process::Command::new("/bin/sh");
        scrub_sandbox_ipc_env(&mut cmd, &[]);
        let removed: Vec<&std::ffi::OsStr> = cmd
            .get_envs()
            .filter_map(|(k, v)| v.is_none().then_some(k))
            .collect();
        assert!(removed.contains(&std::ffi::OsStr::new("TMUX")), "{removed:?}");
        assert!(removed.contains(&std::ffi::OsStr::new("SSH_AUTH_SOCK")), "{removed:?}");
    }
}

#[cfg(unix)]
#[test]
fn landlock_rejects_external_rw_symlinks_and_cache_credential_dir_symlinks() {
    let dir = std::env::temp_dir().join(format!("entropy-ll-sym-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cargo_dir = dir.join(".cargo");
    let dedicated_tmp = dir.join("sb-tmp");
    std::fs::create_dir_all(&cargo_dir).unwrap();
    std::fs::create_dir_all(&dedicated_tmp).unwrap();
    std::fs::write(cargo_dir.join("credentials.toml"), "token = \"secret\"\n").unwrap();

    // Symlink inside `$HOME` pointing outside to `/etc` and symlink pointing to `~/.cargo`.
    let link_etc = dir.join("etc_link");
    let link_cargo = dir.join("cargo_link");
    std::os::unix::fs::symlink("/etc", &link_etc).unwrap();
    std::os::unix::fs::symlink(&cargo_dir, &link_cargo).unwrap();

    // Opening `$HOME` as workspace populates `read_write_paths` via `collect_nonsensitive_home_entries`.
    let policy = build_linux_landlock_policy(&dir, Some(&dir), &dedicated_tmp, false, &[]);
    let canon_etc = resolve_best_effort(Path::new("/etc"));
    let canon_cargo = resolve_best_effort(&cargo_dir);
    let canon_tmp = resolve_best_effort(&dedicated_tmp);

    assert!(
        !policy.read_write_paths.contains(&canon_etc)
            && !policy.read_write_paths.contains(&PathBuf::from("/etc")),
        "external symlink ~/etc_link -> /etc must not elevate /etc into read_write_paths: {:?}",
        policy.read_write_paths
    );
    assert!(
        !policy.read_only_paths.contains(&canon_cargo)
            && !policy.read_write_paths.contains(&canon_cargo),
        "symlink ~/cargo_link -> ~/.cargo (with credentials.toml) must not leak ~/.cargo: {policy:?}"
    );
    assert!(
        policy.read_write_paths.contains(&canon_tmp),
        "dedicated temp dir should be writable: {:?}",
        policy.read_write_paths
    );
    assert!(
        !policy.read_write_paths.contains(&PathBuf::from("/tmp"))
            && !policy.read_write_paths.contains(&PathBuf::from("/var/tmp")),
        "blanket /tmp and /var/tmp should not be exposed in Landlock read_write_paths: {:?}",
        policy.read_write_paths
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn macos_seatbelt_scopes_process_info_to_same_sandbox() {
    let profile = build_macos_seatbelt_profile(
        Path::new("/tmp/entropy-sb-proc-test"),
        Some(Path::new("/Users/tester")),
        Path::new("/tmp/entropy-sb-proc-tmp"),
        false,
    );
    assert!(
        !profile.contains("(allow process*)"),
        "seatbelt profile must not emit blanket `(allow process*)`: {profile}"
    );
    assert!(profile.contains("(allow process-fork)"));
    assert!(profile.contains("(allow process-exec*)"));
    assert!(profile.contains("(allow process-info* (target same-sandbox))"));
}

#[cfg(unix)]
#[test]
fn landlock_policy_omits_blanket_dev_and_blocks_external_system_symlinks() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sb-landlock-dev-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let home = base.join("home");
    let ws = base.join("ws");
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&tmp).unwrap();
    let _ = std::os::unix::fs::symlink("/proc", home.join("proc_link"));
    let _ = std::os::unix::fs::symlink("/run", home.join("run_link"));
    let _ = std::os::unix::fs::symlink("/tmp", home.join("tmp_link"));
    let _ = std::os::unix::fs::symlink("/dev", home.join("dev_link"));

    let policy = build_linux_landlock_policy(&ws, Some(&home), &tmp, false, &[]);
    assert!(
        !policy.read_only_paths.contains(&PathBuf::from("/dev")),
        "blanket /dev must not be in Landlock read_only_paths: {:?}",
        policy.read_only_paths
    );
    assert!(
        !policy.read_only_paths.contains(&PathBuf::from("/dev/pts"))
            && !policy.read_only_paths.contains(&PathBuf::from("/dev/shm")),
        "/dev/pts and /dev/shm must not be exposed: {:?}",
        policy.read_only_paths
    );
    for forbidden in ["/proc", "/run", "/tmp", "/private/tmp", "/dev"] {
        assert!(
            !policy.read_only_paths.contains(&PathBuf::from(forbidden)),
            "external symlink target {forbidden} must be excluded: {:?}",
            policy.read_only_paths
        );
    }
    assert!(policy.read_only_paths.contains(&PathBuf::from("/dev/urandom")));
    assert!(policy.read_only_paths.contains(&PathBuf::from("/dev/random")));
    for fd_link in ["/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/fd"] {
        assert!(
            !policy.read_only_paths.contains(&PathBuf::from(fd_link)),
            "fd symlink {fd_link} must not be added as a Landlock path_beneath rule"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn macos_seatbelt_allows_mdnsresponder_socket_only_when_network_enabled() {
    let ws = Path::new("/Users/dev/project");
    let home = Path::new("/Users/dev");
    let tmp = Path::new("/var/folders/entropy-sb-dns");

    let offline = build_macos_seatbelt_profile(ws, Some(home), tmp, false);
    assert!(
        !offline.contains("/private/var/run/mDNSResponder"),
        "offline seatbelt profile must not allow mDNSResponder:\n{offline}"
    );

    let online = build_macos_seatbelt_profile(ws, Some(home), tmp, true);
    let outbound_section = online
        .split("(allow network-outbound (remote unix-socket")
        .nth(1)
        .and_then(|s| s.split("(allow network-inbound").next())
        .expect("expected outbound unix-socket section");
    assert!(
        outbound_section.contains("(path-literal \"/private/var/run/mDNSResponder\")"),
        "online seatbelt profile must allow outbound mDNSResponder socket:\n{outbound_section}"
    );
    let inbound_section = online
        .split("(allow network-inbound (local unix-socket")
        .nth(1)
        .expect("expected inbound unix-socket section");
    assert!(
        !inbound_section.contains("/private/var/run/mDNSResponder"),
        "mDNSResponder must not be allowed for inbound/bind:\n{inbound_section}"
    );
}

#[cfg(unix)]
#[test]
fn resolved_resolv_conf_under_exposes_non_systemd_run_symlink_file_only() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sb-resolv-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let run_dir = base.join("run");
    let nm_dir = run_dir.join("NetworkManager");
    let systemd_dir = run_dir.join("systemd").join("resolve");
    let etc_dir = base.join("etc");
    std::fs::create_dir_all(&nm_dir).unwrap();
    std::fs::create_dir_all(&systemd_dir).unwrap();
    std::fs::create_dir_all(&etc_dir).unwrap();

    let nm_resolv = nm_dir.join("resolv.conf");
    std::fs::write(&nm_resolv, "nameserver 1.1.1.1\n").unwrap();
    let etc_nm = etc_dir.join("resolv-nm.conf");
    std::os::unix::fs::symlink(&nm_resolv, &etc_nm).unwrap();

    let canon_run = std::fs::canonicalize(&run_dir).unwrap();
    let resolved = resolved_resolv_conf_under(&etc_nm, &canon_run);
    assert_eq!(resolved, Some(std::fs::canonicalize(&nm_resolv).unwrap()));

    // Symlink into systemd/resolve is already covered by the systemd bind and returns None.
    let sd_resolv = systemd_dir.join("stub-resolv.conf");
    std::fs::write(&sd_resolv, "nameserver 127.0.0.53\n").unwrap();
    let etc_sd = etc_dir.join("resolv-sd.conf");
    std::os::unix::fs::symlink(&sd_resolv, &etc_sd).unwrap();
    assert_eq!(resolved_resolv_conf_under(&etc_sd, &canon_run), None);

    // Symlink to a directory must NOT be returned.
    let etc_dir_link = etc_dir.join("resolv-dir.conf");
    std::os::unix::fs::symlink(&nm_dir, &etc_dir_link).unwrap();
    assert_eq!(resolved_resolv_conf_under(&etc_dir_link, &canon_run), None);

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn seatbelt_and_landlock_block_dev_tty_access() {
    let ws = Path::new("/Users/dev/project");
    let home = Path::new("/Users/dev");
    let tmp = Path::new("/var/folders/entropy-sb-tty");

    let sbpl = build_macos_seatbelt_profile(ws, Some(home), tmp, false);
    let ioctl_line = sbpl
        .lines()
        .find(|l| l.contains("file-ioctl"))
        .expect("expected file-ioctl rule");
    assert!(
        !ioctl_line.contains("/dev/tty"),
        "Seatbelt file-ioctl must not allow /dev/tty: {ioctl_line}"
    );
    let allow_write_block = sbpl
        .split("(allow file-write*")
        .nth(1)
        .unwrap()
        .split("(deny file-read*")
        .next()
        .unwrap();
    assert!(
        !allow_write_block.contains("/dev/tty"),
        "Seatbelt file-write* must not allow /dev/tty:\n{allow_write_block}"
    );
    assert!(
        sbpl.contains("(deny file-read* (literal \"/dev/tty\"))"),
        "Seatbelt must deny /dev/tty reads:\n{sbpl}"
    );

    let ll = build_linux_landlock_policy(ws, Some(home), tmp, false, &[]);
    assert!(
        !ll.read_write_paths.contains(&PathBuf::from("/dev/tty")),
        "Landlock read_write_paths must not allow /dev/tty: {:?}",
        ll.read_write_paths
    );
    assert!(
        !ll.read_only_paths.contains(&PathBuf::from("/dev/tty")),
        "Landlock read_only_paths must not allow /dev/tty: {:?}",
        ll.read_only_paths
    );
}

#[test]
fn bwrap_masks_var_tmp_with_tmpfs() {
    let ws = Path::new("/home/dev/project");
    let args = build_linux_bwrap_args(ws, None, "/bin/sh", "true", false);
    assert!(
        args.windows(2).any(|w| w == ["--tmpfs", "/var/tmp"]),
        "bwrap must mask /var/tmp with --tmpfs: {args:?}"
    );
}

#[cfg(unix)]
#[test]
fn is_sensitive_path_rejects_system_directories_but_allows_dedicated_temp_subdirs() {
    let home = Path::new("/Users/dev");
    for blocked in [
        "/",
        "/etc",
        "/etc/passwd",
        "/usr",
        "/usr/bin",
        "/var",
        "/run",
        "/run/docker.sock",
        "/tmp",
        "/var/tmp",
        "/private/tmp",
        "/private/var/tmp",
        "/dev",
        "/dev/tty",
        "/proc",
        "/proc/1/environ",
        "/sys",
        "/System",
        "/System/Library",
        "/Library",
        "/Library/Preferences",
        "/boot",
        "/sbin",
        "/bin",
        "/lib",
        "/lib64",
    ] {
        assert!(
            is_sensitive_path(Path::new(blocked), Some(home)),
            "expected system path `{blocked}` to be rejected as sensitive"
        );
        assert!(
            is_sensitive_path(Path::new(blocked), None),
            "expected system path `{blocked}` to be rejected even when home_dir is None"
        );
    }

    // Dedicated subdirectories under `/tmp` and `/var/folders` remain valid for session temp / test workspaces.
    for allowed in [
        "/tmp/entropy-sb-test-workspace",
        "/var/folders/ab/cd/T/entropy-sb-1234",
        "/Users/dev/project",
        "/Users/dev/.cargo",
    ] {
        assert!(
            !is_sensitive_path(Path::new(allowed), Some(home)),
            "expected legitimate subpath `{allowed}` to be allowed"
        );
    }
}

#[test]
fn scrubs_ipc_gui_all_tokens_and_credential_uris() {
    for sensitive in [
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "XDG_RUNTIME_DIR",
        "STY",
        "KITTY_LISTEN_ON",
        "WEZTERM_UNIX_SOCKET",
        "NVIM",
        "NVIM_LISTEN_ADDRESS",
        "SWAYSOCK",
        "I3SOCK",
        "HYPRLAND_INSTANCE_SIGNATURE",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CUSTOM_APP_TOKEN",
        "LINEAR_TOKEN",
        "MONGODB_URI",
        "AMQP_URI",
        "SENTRY_DSN",
        "DATABASE_URL",
        "REDIS_URL",
        "POSTGRES_URL",
        "MYSQL_URL",
        "AMQP_URL",
        "BROKER_URL",
        "MONGODB_URL",
    ] {
        assert!(
            is_sensitive_sandbox_env_var(sensitive),
            "expected `{sensitive}` to be classified as sensitive"
        );
    }

    for benign in ["PATH", "HOME", "CARGO_HOME", "RUSTUP_HOME", "USER", "TERM", "LANG"] {
        assert!(
            !is_sensitive_sandbox_env_var(benign),
            "expected `{benign}` to remain allowed"
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let mut cmd = std::process::Command::new("/bin/sh");
        scrub_sandbox_ipc_env(&mut cmd, &[]);
        let removed: Vec<&std::ffi::OsStr> = cmd
            .get_envs()
            .filter_map(|(k, v)| v.is_none().then_some(k))
            .collect();
        for var in [
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XAUTHORITY",
            "XDG_RUNTIME_DIR",
            "STY",
            "KITTY_LISTEN_ON",
            "WEZTERM_UNIX_SOCKET",
            "NVIM",
            "NVIM_LISTEN_ADDRESS",
            "SWAYSOCK",
            "I3SOCK",
            "HYPRLAND_INSTANCE_SIGNATURE",
        ] {
            assert!(
                removed.contains(&std::ffi::OsStr::new(var)),
                "expected `{var}` to be explicitly removed in scrub_sandbox_ipc_env: {removed:?}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn sensitive_targets_resolves_custom_credential_env_overrides_outside_workspace() {
    let home = Path::new("/Users/dev");
    let ws = Path::new("/Users/dev/project");

    let env_map = std::collections::HashMap::from([
        ("XDG_CONFIG_HOME", "/opt/xdg-cfg"),
        ("XDG_DATA_HOME", "/opt/xdg-data"),
        ("CARGO_HOME", "/opt/custom-cargo"),
        ("GNUPGHOME", "/opt/custom-gnupg"),
        ("DOCKER_CONFIG", "/opt/custom-docker"),
        ("AWS_SHARED_CREDENTIALS_FILE", "/opt/secrets/aws-creds"),
        ("AWS_CONFIG_FILE", "/opt/secrets/aws-config"),
        (
            "KUBECONFIG",
            "/opt/k8s/prod.yaml:/opt/k8s/staging.yaml:/Users/dev/project/in-ws-kube.yaml",
        ),
    ]);

    let targets = sensitive_targets_with_env(Some(home), Some(ws), |k| {
        env_map.get(k).map(|v| (*v).to_string())
    });

    for expected in [
        "/opt/xdg-cfg/entropy",
        "/opt/xdg-cfg/gh",
        "/opt/xdg-cfg/gcloud",
        "/opt/xdg-data/agentsuperviser/keys",
        "/opt/custom-cargo/credentials",
        "/opt/custom-cargo/credentials.toml",
        "/opt/custom-gnupg",
        "/opt/custom-docker",
        "/opt/secrets/aws-creds",
        "/opt/secrets/aws-config",
        "/opt/k8s/prod.yaml",
        "/opt/k8s/staging.yaml",
    ] {
        assert!(
            targets.contains(&PathBuf::from(expected)),
            "expected custom credential override `{expected}` in sensitive_targets: {targets:?}"
        );
    }

    for default_target in [
        "/Users/dev/.local/share/agentsuperviser/keys",
        "/Users/dev/Library/Application Support/me.aagedal.AgentSuperviser/keys",
    ] {
        assert!(
            targets.contains(&PathBuf::from(default_target)),
            "expected Agent Superviser key dir `{default_target}` in sensitive_targets: {targets:?}"
        );
    }

    // Paths pointing inside the workspace must NOT be masked.
    assert!(
        !targets.contains(&PathBuf::from("/Users/dev/project/in-ws-kube.yaml")),
        "workspace-local KUBECONFIG entry should not be masked: {targets:?}"
    );

    // `$CARGO_HOME/credentials*` must be split into cache-credential targets (not general
    // bidirectional sensitive targets) so `$CARGO_HOME` itself can be granted as writable.
    let general = custom_env_sensitive_targets_with_env(Some(home), Some(ws), |k| {
        env_map.get(k).map(|v| (*v).to_string())
    });
    assert!(!general.contains(&PathBuf::from("/opt/custom-cargo/credentials")));
    assert!(!general.contains(&PathBuf::from("/opt/custom-cargo/credentials.toml")));
    let cache_creds = custom_cache_credential_targets_with_env(Some(home), Some(ws), |k| {
        env_map.get(k).map(|v| (*v).to_string())
    });
    assert!(cache_creds.contains(&PathBuf::from("/opt/custom-cargo/credentials")));
    assert!(cache_creds.contains(&PathBuf::from("/opt/custom-cargo/credentials.toml")));

    // Misconfigured env vars pointing at system roots or `$HOME` must not brick the sandbox.
    let bad_env = std::collections::HashMap::from([
        ("GNUPGHOME", "/etc"),
        ("DOCKER_CONFIG", "/"),
        ("AWS_CONFIG_FILE", "/Users/dev"),
    ]);
    let bad_targets = sensitive_targets_with_env(Some(home), Some(ws), |k| {
        bad_env.get(k).map(|v| (*v).to_string())
    });
    assert!(!bad_targets.contains(&PathBuf::from("/etc")));
    assert!(!bad_targets.contains(&PathBuf::from("/")));
    assert!(!bad_targets.contains(&PathBuf::from("/Users/dev")));
}

#[cfg(target_os = "macos")]
#[test]
fn macos_seatbelt_runner_detaches_tty_with_process_group_and_caches_profile() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sb-macos-live-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("ws");
    let extra = base.join("extra-cache");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&extra).unwrap();

    // 1. Verify `detach_controlling_tty_in_child()` does not fail spawn when combined with
    //    `CommandExt::process_group(0)` (matching `process.rs`), and leaves the child without
    //    a controlling TTY.
    {
        use std::os::unix::process::CommandExt as _;
        let mut sh = std::process::Command::new("/bin/sh");
        sh.args([
            "-c",
            "echo detached_ok; (exec 3<>/dev/tty) 2>/dev/null && echo TTY_OPEN || echo TTY_BLOCKED",
        ]);
        sh.process_group(0);
        // SAFETY: `detach_controlling_tty_in_child` only calls async-signal-safe syscalls.
        unsafe {
            sh.pre_exec(|| {
                detach_controlling_tty_in_child();
                Ok(())
            });
        }
        let out = sh.output().expect("child with process_group(0) + pre_exec should spawn");
        assert!(
            out.status.success(),
            "detached child failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("detached_ok"), "unexpected stdout: {stdout}");
        assert!(stdout.contains("TTY_BLOCKED"), "expected /dev/tty detached: {stdout}");
    }

    // 2. Verify `SandboxedShellRunner::build_command` builds cleanly and caches the SBPL
    //    profile, invalidating the cache when `with_extra_writable_paths` adds a path.
    let runner = SandboxedShellRunner::new(&ws, SandboxMode::Workspace);
    let mut cmd = runner
        .build_command("echo sandbox_ok; (exec 3<>/dev/tty) 2>/dev/null && echo TTY_OPEN || echo TTY_BLOCKED")
        .expect("build_command should succeed");
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    let output = cmd.output().expect("sandboxed child should spawn cleanly");
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.contains("sandbox_apply: Operation not permitted") {
        // When not already nested inside an outer macOS Seatbelt sandbox, verify live execution.
        assert!(output.status.success(), "sandboxed command failed: {stderr}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("sandbox_ok"), "unexpected stdout: {stdout}");
        assert!(stdout.contains("TTY_BLOCKED"), "expected /dev/tty to be blocked: {stdout}");
    }

    let tmpdir = runner.ensure_session_temp_dir().unwrap();
    let p1 = runner.seatbelt_profile_for_temp(&tmpdir).unwrap();
    assert!(matches!(p1, std::borrow::Cow::Borrowed(_)));
    let canon_extra = std::fs::canonicalize(&extra).unwrap();
    assert!(!p1.contains(&canon_extra.display().to_string()));

    let runner = runner.with_extra_writable_paths([extra.clone()]);
    let tmpdir2 = runner.ensure_session_temp_dir().unwrap();
    let p2 = runner.seatbelt_profile_for_temp(&tmpdir2).unwrap();
    assert!(
        p2.contains(&canon_extra.display().to_string()),
        "expected invalidated SBPL profile to include newly added extra writable path"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn bwrap_path_rule_collector_masks_hidden_files_inside_write_protected_dirs() {
    let base = std::env::temp_dir().join(format!(
        "entropy-bwrap-nested-hidden-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(base.join("tests/secrets")).unwrap();
    std::fs::write(base.join("tests/unit.rs"), "fn t() {}\n").unwrap();
    std::fs::write(base.join("tests/.env"), "API_KEY=secret\n").unwrap();
    std::fs::write(base.join("tests/secrets/key.pem"), "PEM\n").unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into(), "secrets/".into()],
        vec!["tests/".into()],
    );
    let (hidden, ro) = collect_bwrap_path_rule_targets(&base, None, &rules, 64);
    assert!(
        ro.contains(&base.join("tests")),
        "expected tests/ to be read-only bound: {ro:?}"
    );
    assert!(
        hidden.iter().any(|(p, is_dir)| p == &base.join("tests/.env") && !*is_dir),
        "expected hidden file inside write-protected dir to be masked: {hidden:?}"
    );
    assert!(
        hidden
            .iter()
            .any(|(p, is_dir)| p == &base.join("tests/secrets") && *is_dir),
        "expected hidden dir inside write-protected dir to be masked: {hidden:?}"
    );
    // Children inside write-protected `tests/` should NOT consume extra `--ro-bind` slots.
    assert_eq!(
        ro,
        vec![base.join("tests")],
        "expected only top-level write-protected dir in ro mounts: {ro:?}"
    );

    // Landlock policy must carve workspace entries so hidden paths are omitted and
    // write-protected paths are read-only only.
    std::fs::create_dir_all(base.join("src")).unwrap();
    std::fs::write(base.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let ll = build_linux_landlock_policy_with_rules(&base, None, &tmp, false, &[], &rules);
    let canon_base = resolve_best_effort(&base);
    assert!(
        !ll.read_write_paths.contains(&canon_base)
            && !ll.read_only_paths.contains(&canon_base),
        "expected carved workspace root not to be granted blanket RO/RW under Landlock: {:?}",
        ll
    );
    assert!(
        ll.read_dir_only_paths.contains(&canon_base),
        "expected carved workspace root to get READ_DIR-only rule so ls/git status work: {:?}",
        ll.read_dir_only_paths
    );
    assert!(
        ll.read_write_paths.contains(&canon_base.join("src")),
        "expected non-protected src/ to remain RW: {:?}",
        ll.read_write_paths
    );
    assert!(
        ll.read_only_paths.contains(&canon_base.join("tests/unit.rs")),
        "expected non-hidden file in write-protected dir to be RO: {:?}",
        ll.read_only_paths
    );
    assert!(
        !ll.read_only_paths.contains(&canon_base.join("tests/.env"))
            && !ll.read_write_paths.contains(&canon_base.join("tests/.env")),
        "expected hidden file to be completely excluded from Landlock policy"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn landlock_carves_home_ancestors_and_skips_workspace_symlinks() {
    let base = std::env::temp_dir().join(format!(
        "entropy-ll-home-carve-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let home = base.join("home");
    let sibling = home.join("projects/other");
    let ws = home.join("projects/app");
    let outside = base.join("outside");
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&sibling).unwrap();
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::create_dir_all(ws.join("tests")).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(ws.join(".env"), "SECRET=1\n").unwrap();
    std::fs::write(ws.join("tests/.env"), "SECRET=2\n").unwrap();
    std::fs::write(ws.join("tests/unit.rs"), "fn t() {}\n").unwrap();
    std::fs::write(ws.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    std::fs::write(outside.join("ext.txt"), "external\n").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, ws.join("link_outside")).unwrap();
        std::os::unix::fs::symlink(ws.join(".env"), ws.join("link_env")).unwrap();
        std::os::unix::fs::symlink(ws.join("tests/unit.rs"), ws.join("link_wp")).unwrap();
        std::os::unix::fs::symlink(outside.join("ext.txt"), ws.join("ext.env")).unwrap();
    }

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into(), "ext.env".into()],
        vec!["tests/".into()],
    );
    let ll = build_linux_landlock_policy_with_rules(
        &ws,
        Some(&home),
        &tmp,
        false,
        std::slice::from_ref(&home),
        &rules,
    );
    let canon_ws = resolve_best_effort(&ws);
    let canon_sibling = resolve_best_effort(&sibling);
    let env_path = canon_ws.join(".env");
    let nested_env = canon_ws.join("tests/.env");

    assert!(
        ll.read_only_paths.contains(&canon_sibling),
        "sibling project under $HOME/projects should stay RO: {:?}",
        ll.read_only_paths
    );
    for p in ll.read_only_paths.iter().chain(ll.read_write_paths.iter()) {
        assert!(
            !path_starts_with_fs(&env_path, p),
            "Landlock rule {p:?} leaks hidden workspace .env"
        );
        assert!(
            !path_starts_with_fs(&nested_env, p),
            "Landlock rule {p:?} leaks nested hidden tests/.env"
        );
        #[cfg(unix)]
        {
            assert!(
                p != &canon_ws.join("link_outside")
                    && p != &canon_ws.join("link_env")
                    && p != &canon_ws.join("link_wp"),
                "workspace symlinks must never be added to Landlock rules: {p:?}"
            );
        }
    }

    assert!(
        ll.read_dir_only_paths.contains(&canon_ws),
        "carved workspace root should receive READ_DIR-only access: {:?}",
        ll.read_dir_only_paths
    );
    // Also test ws == $HOME carving nested hidden files inside subdirectories.
    std::fs::create_dir_all(home.join(".ssh")).unwrap();
    std::fs::write(home.join(".ssh/id_rsa"), "KEY\n").unwrap();
    let ll_home =
        build_linux_landlock_policy_with_rules(&home, Some(&home), &tmp, false, &[], &rules);
    let canon_home = resolve_best_effort(&home);
    assert!(
        !ll_home.read_dir_only_paths.contains(&canon_home),
        "sensitive $HOME root must not receive READ_DIR-only access: {:?}",
        ll_home.read_dir_only_paths
    );
    for p in ll_home
        .read_only_paths
        .iter()
        .chain(ll_home.read_write_paths.iter())
    {
        assert!(
            !path_starts_with_fs(&env_path, p),
            "ws==$HOME Landlock rule {p:?} leaks nested .env"
        );
        assert!(
            !path_starts_with_fs(&resolve_best_effort(&home).join(".ssh/id_rsa"), p),
            "ws==$HOME Landlock rule {p:?} leaks .ssh"
        );
    }

    // External hidden symlinks must not be emitted as raw symlink bwrap mount destinations.
    #[cfg(unix)]
    {
        let (hidden, _) = collect_bwrap_path_rule_targets(&ws, None, &rules, 64);
        assert!(
            !hidden.iter().any(|(p, _)| p == &ws.join("ext.env")),
            "external hidden symlink path should not be a raw bwrap mount target: {hidden:?}"
        );
    }

    // Seatbelt ancestor unlink deny should use case-insensitive regex.
    let sbpl = build_macos_seatbelt_profile_inner(
        &ws,
        Some(&home),
        &tmp,
        false,
        &[],
        &[],
        &crate::path_rules::PathBoundaryRules::new(
            vec![],
            vec![".github/workflows/".into()],
        ),
    )
    .unwrap();
    assert!(
        sbpl.contains("(deny file-write-unlink (regex #\"")
            && sbpl.contains("\\.[gG][iI][tT][hH][uU][bB]$"),
        "expected case-insensitive regex unlink deny for .github ancestor: {sbpl}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_landlock_carved_workspace_allows_readdir_while_denying_hidden_and_wp_writes() {
    let Some(abi) = landlock::probe_abi_version() else {
        return;
    };
    let base_dir = std::env::current_dir()
        .map(|d| d.join("target"))
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir = base_dir.join(format!("entropy-ll-carved-{}", std::process::id()));
    let resolved_dir = resolve_best_effort(&dir);
    if resolved_dir.starts_with("/tmp") || resolved_dir.starts_with("/var/tmp") {
        return;
    }
    struct CleanupGuard(PathBuf);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _cleanup = CleanupGuard(dir.clone());

    let home = dir.join("home");
    let ws = home.join("projects/app");
    let tmp = dir.join("tmp");
    std::fs::create_dir_all(home.join(".ssh")).unwrap();
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::create_dir_all(ws.join("tests")).unwrap();
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(home.join(".ssh/id_test"), "SSH_KEY").unwrap();
    std::fs::write(ws.join(".env"), "TOP_SECRET_ENV=1\n").unwrap();
    std::fs::write(ws.join("tests/.env"), "NESTED_SECRET=2\n").unwrap();
    std::fs::write(ws.join("tests/unit.rs"), "fn ok() {}\n").unwrap();
    std::fs::write(ws.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into()],
        vec!["tests/".into()],
    );
    let policy = build_linux_landlock_policy_with_rules(&ws, Some(&home), &tmp, true, &[], &rules);
    let run_under_landlock = |shell_cmd: &str| {
        let prepared = landlock::PreparedLandlock::from_policy(&policy, abi);
        let mut cmd = std::process::Command::new("/bin/sh");
        cmd.args(["-c", shell_cmd]).current_dir(&ws);
        use std::os::unix::process::CommandExt as _;
        unsafe {
            cmd.pre_exec(move || prepared.apply_in_child());
        }
        cmd.output().expect("spawn landlock child")
    };

    // 1. Directory listing on carved workspace root and carved write-protected subdir works.
    let ls_root = run_under_landlock("ls -a .");
    assert!(
        ls_root.status.success(),
        "ls on carved workspace root failed: {}",
        String::from_utf8_lossy(&ls_root.stderr)
    );
    let ls_tests = run_under_landlock("ls tests");
    assert!(
        ls_tests.status.success(),
        "ls on carved tests/ subdir failed: {}",
        String::from_utf8_lossy(&ls_tests.stderr)
    );

    // 2. Hidden files cannot be opened for reading despite READ_DIR on their parent dir.
    let read_env = run_under_landlock("cat .env");
    assert!(
        !read_env.status.success(),
        "reading hidden .env must be denied by Landlock"
    );
    assert!(!String::from_utf8_lossy(&read_env.stdout).contains("TOP_SECRET_ENV"));

    let read_nested_env = run_under_landlock("cat tests/.env");
    assert!(
        !read_nested_env.status.success(),
        "reading nested hidden tests/.env must be denied by Landlock"
    );
    assert!(!String::from_utf8_lossy(&read_nested_env.stdout).contains("NESTED_SECRET"));

    // 3. Write-protected files are readable but not writable.
    let read_wp = run_under_landlock("cat tests/unit.rs");
    assert!(
        read_wp.status.success(),
        "reading write-protected tests/unit.rs failed: {}",
        String::from_utf8_lossy(&read_wp.stderr)
    );
    let write_wp = run_under_landlock("echo bad > tests/unit.rs");
    assert!(
        !write_wp.status.success(),
        "writing to write-protected tests/unit.rs must be denied by Landlock"
    );

    // 4. Non-protected workspace subdirectories remain writable.
    let write_src = run_under_landlock("echo ok > src/new.rs && cat src/new.rs");
    assert!(
        write_src.status.success(),
        "writing inside src/ failed: {}",
        String::from_utf8_lossy(&write_src.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&write_src.stdout).trim(), "ok");
}

#[cfg(target_os = "linux")]
#[test]
fn prepared_landlock_rejects_symlink_rule_targets() {
    let base = std::env::temp_dir().join(format!(
        "entropy-ll-symlink-reject-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let real_dir = base.join("real");
    let link_dir = base.join("link");
    std::fs::create_dir_all(&real_dir).unwrap();
    std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();

    let policy_required = LandlockPolicy {
        read_only_paths: vec![],
        read_dir_only_paths: vec![],
        read_write_paths: vec![link_dir.clone()],
        block_tcp_network: true,
    };
    let err = landlock::PreparedLandlock::from_policy_with_required(
        &policy_required,
        1,
        std::slice::from_ref(&link_dir),
    );
    assert!(
        err.is_err(),
        "required symlink path must be rejected during Landlock preparation"
    );

    let policy_optional = LandlockPolicy {
        read_only_paths: vec![link_dir.clone()],
        read_dir_only_paths: vec![link_dir.clone()],
        read_write_paths: vec![link_dir.clone()],
        block_tcp_network: true,
    };
    let prepared = landlock::PreparedLandlock::from_policy(&policy_optional, 1);
    assert_eq!(
        prepared.rule_count(),
        0,
        "optional symlink paths must not produce Landlock rules"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn bwrap_write_protected_paths_cannot_unmask_sensitive_dirs() {
    let base = std::env::temp_dir().join(format!(
        "entropy-bwrap-wp-sensitive-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let fake_home = base.join("home");
    let ssh_dir = fake_home.join(".ssh");
    let entropy_cfg_dir = fake_home.join(".config").join("entropy");
    let custom_parent = fake_home.join("custom_secrets_parent");
    let custom_secret_dir = custom_parent.join("vault");
    let docs_dir = fake_home.join("docs");
    std::fs::create_dir_all(&ssh_dir).unwrap();
    std::fs::create_dir_all(&entropy_cfg_dir).unwrap();
    std::fs::create_dir_all(&custom_secret_dir).unwrap();
    std::fs::create_dir_all(&docs_dir).unwrap();

    let canon_home = resolve_best_effort(&fake_home);
    let canon_ssh = resolve_best_effort(&ssh_dir);
    let canon_config = resolve_best_effort(&fake_home.join(".config"));
    let canon_entropy_cfg = resolve_best_effort(&entropy_cfg_dir);
    let canon_custom_parent = resolve_best_effort(&custom_parent);
    let canon_custom_secret = resolve_best_effort(&custom_secret_dir);
    let canon_docs = resolve_best_effort(&docs_dir);

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![],
        write_protected_paths: vec![
            ".ssh/".into(),
            ".config/".into(),
            "custom_secrets_parent/".into(),
            "docs/".into(),
        ],
    };
    let sensitive = vec![
        canon_ssh.clone(),
        canon_entropy_cfg.clone(),
        canon_custom_secret.clone(),
    ];
    let args = build_linux_bwrap_args_inner(
        &canon_home,
        Some(&canon_home),
        None,
        "/bin/sh",
        "true",
        false,
        &[],
        &sensitive,
        None,
        &rules,
    );

    let find_pair = |flag: &str, target: &Path| -> Option<usize> {
        let t = target.display().to_string();
        args.windows(2).position(|w| w[0] == flag && w[1] == t)
    };
    let find_ro_bind = |target: &Path| -> Option<usize> {
        let t = target.display().to_string();
        args.windows(3)
            .position(|w| w[0] == "--ro-bind" && w[1] == t && w[2] == t)
    };

    // Direct sensitive dir `.ssh` and standard sensitive ancestor `.config` must never be
    // `--ro-bind` mounted at all, and their sensitive targets must be `--tmpfs` masked.
    assert!(
        find_ro_bind(&canon_ssh).is_none(),
        "sensitive dir `.ssh` must not be --ro-bind mounted: {args:?}"
    );
    assert!(
        find_ro_bind(&canon_config).is_none(),
        "sensitive ancestor `.config` must not be --ro-bind mounted: {args:?}"
    );
    assert!(
        find_pair("--tmpfs", &canon_ssh).is_some(),
        "sensitive dir `.ssh` must be --tmpfs masked: {args:?}"
    );
    assert!(
        find_pair("--tmpfs", &canon_entropy_cfg).is_some(),
        "sensitive `.config/entropy` must be --tmpfs masked: {args:?}"
    );

    // Non-sensitive write-protected `docs` remains `--ro-bind` mounted.
    assert!(
        find_ro_bind(&canon_docs).is_some(),
        "non-sensitive write_protected `docs` should remain --ro-bind: {args:?}"
    );

    // For any custom/env-derived sensitive dir whose ancestor IS `--ro-bind` mounted via
    // `write_protected_paths`, the sensitive `--tmpfs` mount MUST come strictly AFTER the
    // ancestor `--ro-bind` so it masks credentials instead of being unmasked by it.
    let custom_parent_ro_idx = find_ro_bind(&canon_custom_parent)
        .expect("ancestor `custom_secrets_parent` should be --ro-bind for write_protected_paths");
    let custom_secret_tmpfs_idx = find_pair("--tmpfs", &canon_custom_secret)
        .expect("custom sensitive dir must be --tmpfs masked");
    assert!(
        custom_secret_tmpfs_idx > custom_parent_ro_idx,
        "sensitive `--tmpfs` ({custom_secret_tmpfs_idx}) must appear AFTER ancestor `--ro-bind` ({custom_parent_ro_idx}): {args:?}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn seatbelt_path_rule_regexes_preserve_single_backslashes_and_ci_root() {
    let ws = PathBuf::from("/Users/first.last/MyRepo");
    let tmp = PathBuf::from("/tmp");
    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into(), ".env.*".into()],
        vec![".github/workflows/".into(), "Cargo.lock".into()],
    );
    let sbpl = build_macos_seatbelt_profile_inner(
        &ws,
        None,
        &tmp,
        false,
        &[],
        &[],
        &rules,
    )
    .unwrap();
    // Raw SBPL regex literals (`#"..."`) must contain single `\.` escapes (never `\\.`),
    // and the workspace root prefix must match case-insensitively on APFS. Check only regex
    // lines because non-regex `subpath`/`literal` rules on Windows legitimately escape `\` as
    // `\\` (e.g. `C:\\Users\\...\\.ssh`).
    let regex_lines: Vec<&str> = sbpl
        .lines()
        .filter(|line| line.contains("(regex #\""))
        .collect();
    assert!(
        !regex_lines.is_empty(),
        "expected SBPL regex deny rules in:\n{sbpl}"
    );
    for line in &regex_lines {
        assert!(
            !line.contains("\\\\."),
            "raw SBPL regex literal double-escaped dots:\n{line}"
        );
    }
    assert!(
        sbpl.contains("[fF][iI][rR][sS][tT]\\.[lL][aA][sS][tT]/[mM][yY][rR][eE][pP][oO]"),
        "expected case-insensitive dotted workspace root in SBPL:\n{sbpl}"
    );
    assert!(
        sbpl.contains("(deny file-read* file-write* (regex #\"^/")
            && sbpl.contains("\\.[eE][nN][vV]$\"))"),
        "expected `.env` raw regex deny rule in SBPL:\n{sbpl}"
    );
    assert!(
        sbpl.contains("(deny file-write-unlink (regex #\"^/")
            && sbpl.contains("\\.[gG][iI][tT][hH][uU][bB]$\"))"),
        "expected `.github` ancestor unlink guard in SBPL:\n{sbpl}"
    );

    // Wildcard ancestor rules (e.g. `crates/*/secrets/`) must also guard intermediate
    // directories (`crates/[^/]*`) against rename, and sensitive targets must emit
    // APFS-safe case-insensitive regex rules.
    let wild_rules = crate::path_rules::PathBoundaryRules::new(
        vec!["crates/*/secrets/".into()],
        vec![],
    );
    let home = PathBuf::from("/Users/alice");
    let sensitive = vec![home.join(".cargo/credentials.toml")];
    let wild_sbpl = build_macos_seatbelt_profile_inner(
        &ws,
        Some(&home),
        &tmp,
        false,
        &[],
        &sensitive,
        &wild_rules,
    )
    .unwrap();
    assert!(
        wild_sbpl.contains("[cC][rR][aA][tT][eE][sS]/[^/]*$\"))"),
        "expected wildcard ancestor unlink guard in SBPL:\n{wild_sbpl}"
    );
    assert!(
        wild_sbpl.contains("[cC][rR][eE][dD][eE][nN][tT][iI][aA][lL][sS]\\.[tT][oO][mM][lL]"),
        "expected case-insensitive sensitive cache credential regex in SBPL:\n{wild_sbpl}"
    );

    // Rules with `**` before a concrete directory must still emit `file-write-unlink`
    // protection for that descendant directory (preventing directory-rename bypasses).
    let deep_rules = crate::path_rules::PathBoundaryRules::new(
        vec!["**/secrets/key.pem".into()],
        vec![],
    );
    let deep_sbpl = build_macos_seatbelt_profile_inner(
        &ws,
        None,
        &tmp,
        false,
        &[],
        &[],
        &deep_rules,
    )
    .unwrap();
    assert!(
        deep_sbpl.contains("(deny file-write-unlink (regex #\"^/")
            && deep_sbpl.contains("(.*/)?[sS][eE][cC][rR][eE][tT][sS]$\"))"),
        "expected `**/secrets` ancestor unlink guard in SBPL:\n{deep_sbpl}"
    );

    // Paths or rules containing `"` must fall back from `#"..."` raw regex literals to
    // standard escaped SBPL string literals `"..."` because macOS `sandbox-exec` does not
    // unescape `\"` inside `#"..."`.
    let quoted_ws = PathBuf::from("/tmp/ws\"quoted");
    let quoted_sbpl = build_macos_seatbelt_profile_inner(
        &quoted_ws,
        None,
        &tmp,
        false,
        &[],
        &[],
        &rules,
    )
    .unwrap();
    assert!(
        !quoted_sbpl.contains("#\"^/"),
        "regex containing `\"` must not use raw `#\"...\"` literal:\n{quoted_sbpl}"
    );
    assert!(
        quoted_sbpl.contains("(regex \"^/")
            && quoted_sbpl.contains("\\\"[qQ][uU][oO][tT][eE][dD]"),
        "expected escaped standard SBPL regex literal for quoted workspace:\n{quoted_sbpl}"
    );
}

#[cfg(unix)]
#[test]
fn sensitive_targets_resolve_nonexistent_credentials_under_symlinked_cargo_dir() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sandbox-symlink-cargo-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let fake_home = base.join("home");
    let real_cargo = base.join("real-cargo");
    std::fs::create_dir_all(&fake_home).unwrap();
    std::fs::create_dir_all(&real_cargo).unwrap();
    std::os::unix::fs::symlink(&real_cargo, fake_home.join(".cargo")).unwrap();

    let targets = sensitive_targets_with_env(Some(&fake_home), None, |_| None);
    let expected = resolve_best_effort(&real_cargo).join("credentials.toml");
    assert!(
        targets.contains(&expected),
        "expected non-existent credentials.toml under symlinked ~/.cargo to resolve to {} in {targets:?}",
        expected.display()
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn seatbelt_and_bwrap_protect_ancestors_and_external_hidden_symlinks() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sandbox-ancestors-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let fake_home = base.join("home");
    let ws = fake_home.join("repo");
    let tmp = base.join("sb-tmp");
    let vault = fake_home.join("vault");
    std::fs::create_dir_all(ws.join("apps/web")).unwrap();
    std::fs::create_dir_all(ws.join("crates/foo")).unwrap();
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::write(ws.join("apps/web/.env"), "SECRET=1\n").unwrap();
    std::fs::write(ws.join("crates/foo/secret.env"), "SECRET=2\n").unwrap();
    std::fs::write(vault.join("prod.env"), "EXT=1\n").unwrap();
    std::os::unix::fs::symlink(vault.join("prod.env"), ws.join(".env")).unwrap();

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into(), "crates/**/secret.env".into()],
        write_protected_paths: Vec::new(),
    };

    // 1. Seatbelt must deny `file-write-unlink` on existing ancestors (`apps`, `apps/web`,
    //    `crates`, `crates/foo`), deny `.env` under `tmp`, and deny the external symlink target.
    let sbpl = build_macos_seatbelt_profile_inner(
        &ws,
        Some(&fake_home),
        &tmp,
        false,
        &[],
        &[],
        &rules,
    )
    .unwrap();
    let ws_canon = resolve_best_effort(&ws);
    let ws_posix = ws_canon.to_string_lossy().replace('\\', "/");
    for ancestor in ["apps", "apps/web", "crates", "crates/foo"] {
        let expected_re = crate::path_rules::seatbelt_exact_ci_regex(&ws_posix, ancestor);
        assert!(
            sbpl.contains(&expected_re),
            "expected Seatbelt file-write-unlink protection for ancestor `{ancestor}`:\n{sbpl}"
        );
    }
    let ext_canon = resolve_best_effort(&vault.join("prod.env"));
    assert!(
        sbpl.contains(&ext_canon.display().to_string()),
        "expected Seatbelt deny for external hidden symlink target {}:\n{sbpl}",
        ext_canon.display()
    );
    let tmp_canon = resolve_best_effort(&tmp);
    let tmp_env_re = crate::path_rules::seatbelt_regex_for_rule(
        &tmp_canon.to_string_lossy().replace('\\', "/"),
        ".env",
    )
    .unwrap();
    assert!(
        sbpl.contains(&tmp_env_re),
        "expected Seatbelt single-segment `.env` deny under temp_dir:\n{sbpl}"
    );

    // 2. Bubblewrap target collection must include the external target of the hidden symlink,
    //    and Landlock must carve `vault/prod.env` out of `$HOME` read-only paths.
    let (hidden_hits, _) =
        collect_bwrap_path_rule_targets(&ws_canon, Some(&fake_home), &rules, 64);
    assert!(
        hidden_hits.iter().any(|(p, is_dir)| p == &ext_canon && !*is_dir),
        "expected bwrap targets to mask external hidden symlink target {} in {hidden_hits:?}",
        ext_canon.display()
    );

    let ll = build_linux_landlock_policy_with_rules(
        &ws,
        Some(&fake_home),
        &tmp,
        false,
        &[],
        &rules,
    );
    let vault_canon = resolve_best_effort(&vault);
    assert!(
        !ll.read_only_paths.contains(&vault_canon)
            && !ll.read_only_paths.contains(&ext_canon),
        "Landlock must not grant blanket read-only access to vault/prod.env: {:?}",
        ll.read_only_paths
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn sensitive_sandbox_env_var_covers_bare_and_secret_suffixes() {
    for secret in [
        "API_KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PRIVATE_KEY",
        "GITHUB_PAT",
        "STRIPE_KEY",
        "SENTRY_AUTH",
        "SERVICE_BEARER",
        "MY_CREDENTIAL",
    ] {
        assert!(
            is_sensitive_sandbox_env_var(secret),
            "expected `{secret}` to be scrubbed from sandbox env"
        );
    }
    assert!(!is_sensitive_sandbox_env_var("SSH_PUBLIC_KEY"));
    assert!(!is_sensitive_sandbox_env_var("RUST_LOG"));
}

#[test]
fn landlock_carves_workspace_out_of_readonly_system_ancestor() {
    let base = std::env::temp_dir().join(format!(
        "entropy-ll-carve-ancestor-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let fake_opt = base.join("opt");
    let sibling = fake_opt.join("other-tool");
    let ws = fake_opt.join("app");
    std::fs::create_dir_all(&sibling).unwrap();
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::write(ws.join(".env"), "SECRET=1").unwrap();

    let company_dir = fake_opt.join("company");
    std::fs::create_dir_all(&company_dir).unwrap();
    let prod_env = company_dir.join("prod.env");
    let public_cfg = company_dir.join("public.toml");
    std::fs::write(&prod_env, "PROD_SECRET=1").unwrap();
    std::fs::write(&public_cfg, "ok = true").unwrap();

    let fake_opt_canon = resolve_best_effort(&fake_opt);
    let ws_canon = resolve_best_effort(&ws);
    let sibling_canon = resolve_best_effort(&sibling);
    let company_canon = resolve_best_effort(&company_dir);
    let prod_env_canon = resolve_best_effort(&prod_env);
    let public_cfg_canon = resolve_best_effort(&public_cfg);
    let mut ro = Vec::new();
    let mut rdo = Vec::new();
    carve_paths_from_readonly_ancestor(
        &fake_opt_canon,
        &[ws_canon.as_path(), prod_env_canon.as_path()],
        &mut ro,
        &mut rdo,
    );

    assert!(rdo.contains(&fake_opt_canon));
    assert!(rdo.contains(&company_canon));
    assert!(ro.contains(&sibling_canon));
    assert!(ro.contains(&public_cfg_canon));
    assert!(!ro.contains(&fake_opt_canon));
    assert!(!ro.contains(&company_canon));
    assert!(!ro.contains(&ws_canon));
    assert!(!ro.contains(&prod_env_canon));

    // Checked Linux builders succeed cleanly when scan limits are not exceeded.
    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into()],
        write_protected_paths: Vec::new(),
    };
    let bwrap_res = build_linux_bwrap_args_checked(
        &ws,
        None,
        None,
        "/bin/sh",
        "true",
        false,
        &[],
        &[],
        None,
        &rules,
    );
    assert!(bwrap_res.is_ok());
    let ll_res =
        build_linux_landlock_policy_with_rules_checked(&ws, None, &base, false, &[], &rules);
    assert!(ll_res.is_ok());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn bwrap_path_rules_glob_matches_skipped_dirs_and_children() {
    let base = std::env::temp_dir().join(format!(
        "entropy-bwrap-skipdir-glob-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let cache_dir = base.join(".cache");
    let build_dir = base.join("build");
    let nm_dir = base.join("node_modules");
    std::fs::create_dir_all(&cache_dir).unwrap();
    std::fs::create_dir_all(&build_dir).unwrap();
    std::fs::create_dir_all(&nm_dir).unwrap();
    std::fs::write(build_dir.join("secret.txt"), "topsecret").unwrap();
    std::fs::write(nm_dir.join("pkg.js"), "ok").unwrap();

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".*".into(), "build*/secret.txt".into()],
        write_protected_paths: vec!["build*/".into()],
    };
    let (hidden, ro, truncated) =
        collect_bwrap_path_rule_targets_checked(&base, None, &rules, 64);
    assert!(!truncated);
    assert!(
        hidden.iter().any(|(p, is_dir)| p == &cache_dir && *is_dir),
        "expected `.cache` to be hidden by `.*` glob, got: {hidden:?}"
    );
    assert!(
        hidden
            .iter()
            .any(|(p, is_dir)| p == &build_dir.join("secret.txt") && !*is_dir),
        "expected `build/secret.txt` to be hidden by `build*/secret.txt`, got: {hidden:?}"
    );
    assert!(
        ro.contains(&build_dir),
        "expected `build` to be write-protected by `build*/`, got: {ro:?}"
    );
    // Pure wildcard segments like `**` must not defeat `node_modules` skip-dir pruning.
    let star_rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec!["**/secret.key".into()],
        write_protected_paths: Vec::new(),
    };
    assert!(!path_rules_mention_dir(&star_rules, "node_modules"));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn macos_seatbelt_protects_workspace_ancestors_under_extra_writable() {
    let go_root = PathBuf::from("/Users/entropy-test-dev/go");
    let repo = go_root.join("src").join("org").join("repo");
    let tmp = PathBuf::from("/tmp/entropy-seatbelt-ancestor-tmp");

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".github/workflows/".into()],
        write_protected_paths: Vec::new(),
    };
    let profile = build_macos_seatbelt_profile_inner(
        &repo,
        None,
        &tmp,
        false,
        std::slice::from_ref(&go_root),
        &[],
        &rules,
    )
    .unwrap();
    let repo_res = resolve_best_effort(&repo);
    for ancestor in [
        repo_res.as_path(),
        repo_res.parent().unwrap(),
        repo_res.parent().unwrap().parent().unwrap(),
    ] {
        let anc_posix = ancestor.to_string_lossy().replace('\\', "/");
        let expected_re = crate::path_rules::seatbelt_abs_exact_ci_regex(&anc_posix);
        let expected_rule =
            format!("(deny file-write-unlink (regex {}))", sbpl_regex_expr(&expected_re));
        assert!(
            profile.contains(&expected_rule),
            "expected ancestor rename protection {expected_rule} in profile"
        );
    }
}

#[test]
fn landlock_workspace_path_rules_descends_sensitive_parent_dir() {
    let base = std::env::temp_dir().join(format!(
        "entropy-landlock-sensitive-parent-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let home = base.join("home");
    let cfg_gh = home.join(".config").join("gh");
    let cfg_git = home.join(".config").join("git");
    std::fs::create_dir_all(&cfg_gh).unwrap();
    std::fs::create_dir_all(&cfg_git).unwrap();
    std::fs::write(cfg_gh.join("hosts.yml"), "token").unwrap();
    std::fs::write(cfg_git.join("config"), "[user]\n").unwrap();
    std::fs::write(home.join(".env"), "SECRET=1\n").unwrap();

    let home_canon = resolve_best_effort(&home);
    let home_ctx = HomeSensitiveContext::new(&home_canon, Some(&home_canon));
    let path_rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into()],
        write_protected_paths: Vec::new(),
    };
    let mut ro = Vec::new();
    let mut rdir = Vec::new();
    let mut rw = Vec::new();
    collect_workspace_entries_with_path_rules(
        &home_canon,
        &path_rules,
        Some(&home_ctx),
        None,
        &mut ro,
        &mut rdir,
        &mut rw,
    );
    let git_canon = home_canon.join(".config").join("git");
    let gh_canon = home_canon.join(".config").join("gh");
    let cfg_canon = home_canon.join(".config");
    let env_canon = home_canon.join(".env");
    assert!(
        rw.contains(&git_canon),
        "non-sensitive ~/.config/git should remain accessible under home workspace: rw={rw:?}"
    );
    assert!(!rw.contains(&cfg_canon) && !ro.contains(&cfg_canon));
    assert!(!rw.contains(&gh_canon) && !ro.contains(&gh_canon));
    assert!(!rw.contains(&env_canon) && !ro.contains(&env_canon));

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn macos_seatbelt_denies_in_workspace_symlink_targets_for_path_rules() {
    let base = std::env::temp_dir().join(format!(
        "entropy-seatbelt-inws-symlink-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("ws");
    std::fs::create_dir_all(ws.join("config")).unwrap();
    std::fs::create_dir_all(ws.join("locks")).unwrap();
    let secret_target = ws.join("config/dev_secrets.txt");
    let lock_target = ws.join("locks/main.lock");
    std::fs::write(&secret_target, "SECRET=1\n").unwrap();
    std::fs::write(&lock_target, "lockdata\n").unwrap();
    std::os::unix::fs::symlink(&secret_target, ws.join(".env")).unwrap();
    std::os::unix::fs::symlink(&lock_target, ws.join("Cargo.lock")).unwrap();

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into()],
        write_protected_paths: vec!["Cargo.lock".into()],
    };
    let profile = build_macos_seatbelt_profile_inner(
        &ws,
        None,
        &base.join("tmp"),
        false,
        &[],
        &[],
        &rules,
    )
    .unwrap();
    let secret_canon = resolve_best_effort(&secret_target);
    let lock_canon = resolve_best_effort(&lock_target);
    let secret_esc = sbpl_escape(&secret_canon);
    let lock_esc = sbpl_escape(&lock_canon);
    assert!(
        profile.contains(&format!("(deny file-read* file-write* (subpath \"{secret_esc}\")")),
        "expected Seatbelt deny for in-workspace hidden symlink target {secret_esc}:\n{profile}"
    );
    assert!(
        profile.contains(&format!("(deny file-write* (subpath \"{lock_esc}\")")),
        "expected Seatbelt write-deny for in-workspace write-protected symlink target {lock_esc}:\n{profile}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn macos_seatbelt_protects_sensitive_ancestors_inside_writable_roots() {
    let home = PathBuf::from("/Users/entropy-test-home");
    let tmp = PathBuf::from("/tmp/entropy-seatbelt-sens-anc-tmp");
    let sensitive = vec![
        home.join(".config").join("gh"),
        home.join(".config").join("entropy"),
        home.join(".local").join("share").join("keyrings"),
        home.join(".cargo").join("credentials.toml"),
    ];
    // Workspace rooted at `$HOME` must protect intermediate ancestors (`.config`, `.local`,
    // `.local/share`, `.cargo`) from `file-write-unlink` (`mv`).
    let profile = build_macos_seatbelt_profile_inner(
        &home,
        Some(&home),
        &tmp,
        false,
        &[],
        &sensitive,
        &crate::path_rules::PathBoundaryRules::default(),
    )
    .unwrap();
    for anc in [
        home.join(".config"),
        home.join(".local"),
        home.join(".local").join("share"),
        home.join(".cargo"),
    ] {
        let anc_posix = anc.to_string_lossy().replace('\\', "/");
        let re = crate::path_rules::seatbelt_abs_exact_ci_regex(&anc_posix);
        let expected = format!("(deny file-write-unlink (regex {}))", sbpl_regex_expr(&re));
        assert!(
            profile.contains(&expected),
            "expected sensitive ancestor unlink protection {expected} in profile:\n{profile}"
        );
    }
}

#[test]
fn macos_seatbelt_fails_closed_when_path_rules_scan_truncates() {
    let base = std::env::temp_dir().join(format!(
        "entropy-seatbelt-trunc-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    // Exceed the 256 matched-path cap.
    for i in 0..260 {
        std::fs::write(ws.join(format!("secret_{i}.env")), "K=V\n").unwrap();
    }
    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec!["*.env".into()],
        write_protected_paths: vec![],
    };
    let err = build_macos_seatbelt_profile_inner(
        &ws,
        None,
        &base.join("tmp"),
        false,
        &[],
        &[],
        &rules,
    )
    .expect_err("expected macOS Seatbelt profile build to fail closed on scan truncation");
    assert!(
        err.contains("exceeded path_rules scan cap"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn lexical_normalize_and_resolve_best_effort_preserve_consecutive_parent_dirs() {
    assert_eq!(
        lexical_normalize(Path::new("../../.ssh")),
        PathBuf::from("../../.ssh")
    );
    assert_eq!(
        lexical_normalize(Path::new("../../../.ssh")),
        PathBuf::from("../../../.ssh")
    );
    assert_eq!(
        lexical_normalize(Path::new("a/../../.ssh")),
        PathBuf::from("../.ssh")
    );
    assert_eq!(
        resolve_best_effort(Path::new("../../nonexistent-entropy-probe-xyz/.ssh")),
        PathBuf::from("../../nonexistent-entropy-probe-xyz/.ssh")
    );
    assert_eq!(
        resolve_best_effort(Path::new("../../../nonexistent-entropy-probe-xyz/.ssh")),
        PathBuf::from("../../../nonexistent-entropy-probe-xyz/.ssh")
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn background_keepalive_preserves_session_temp_dir_until_released() {
    let ws = std::env::temp_dir().join(format!(
        "entropy-sb-keepalive-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&ws);
    let runner = SandboxedShellRunner::new(&ws, SandboxMode::Workspace);
    let tmpdir = runner.ensure_session_temp_dir().unwrap();
    assert!(tmpdir.is_dir());

    let keepalive = runner
        .background_keepalive()
        .expect("sandbox runner must return keepalive guard");
    drop(runner);
    assert!(
        tmpdir.is_dir(),
        "session_temp_dir must remain alive while background keepalive is held"
    );

    drop(keepalive);
    assert!(
        !tmpdir.exists(),
        "session_temp_dir must be removed once the last keepalive drops"
    );
    let _ = std::fs::remove_dir_all(&ws);
}

#[cfg(unix)]
#[test]
fn linux_bwrap_and_landlock_enforce_globstar_directory_rules() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sb-globstar-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let ws = base.join("ws");
    let tmp = base.join("sb-tmp");
    std::fs::create_dir_all(ws.join("tests")).unwrap();
    std::fs::create_dir_all(ws.join("secrets")).unwrap();
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(ws.join("tests/a.rs"), "fn a() {}\n").unwrap();
    std::fs::write(ws.join(".env"), "SECRET=1\n").unwrap();

    let ws_canon = resolve_best_effort(&ws);
    let tests_canon = ws_canon.join("tests");
    let secrets_canon = ws_canon.join("secrets");

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec!["secrets/**".into(), ".env".into()],
        write_protected_paths: vec!["tests/**".into()],
    };

    // 1. Bubblewrap must mount `--tmpfs <ws>/secrets` and `--ro-bind <ws>/tests <ws>/tests`.
    let args = build_linux_bwrap_args_inner(
        &ws_canon,
        None,
        None,
        "/bin/sh",
        "true",
        false,
        &[],
        &[],
        None,
        &rules,
    );
    let secrets_s = secrets_canon.display().to_string();
    let tests_s = tests_canon.display().to_string();
    assert!(
        args.windows(2).any(|w| w[0] == "--tmpfs" && w[1] == secrets_s),
        "expected `--tmpfs <ws>/secrets` for `secrets/**`: {args:?}"
    );
    assert!(
        args.windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == tests_s && w[2] == tests_s),
        "expected `--ro-bind <ws>/tests <ws>/tests` for `tests/**`: {args:?}"
    );

    // 2. Landlock must exclude empty `<ws>/secrets` and put `<ws>/tests` in read_only_paths.
    let ll = build_linux_landlock_policy_with_rules(&ws_canon, None, &tmp, false, &[], &rules);
    assert!(
        !ll.read_write_paths.contains(&secrets_canon)
            && !ll.read_only_paths.contains(&secrets_canon),
        "empty `<ws>/secrets` must be hidden from Landlock policy: {ll:?}"
    );
    assert!(
        !ll.read_write_paths.contains(&tests_canon) && ll.read_only_paths.contains(&tests_canon),
        "`<ws>/tests` must be read-only in Landlock policy: {ll:?}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn google_application_credentials_path_is_added_to_sensitive_targets() {
    let base = std::env::temp_dir().join(format!(
        "entropy-gcp-creds-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let home = base.join("home");
    let ws = base.join("ws");
    let gcp_key = home.join("keys").join("gcp-sa.json");
    std::fs::create_dir_all(gcp_key.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::write(&gcp_key, "{}").unwrap();

    let gcp_str = gcp_key.to_string_lossy().into_owned();
    let targets = super::paths::sensitive_targets_with_env(Some(&home), Some(&ws), |k| {
        if k == "GOOGLE_APPLICATION_CREDENTIALS" {
            Some(gcp_str.clone())
        } else {
            None
        }
    });
    assert!(
        targets.contains(&gcp_key),
        "expected GOOGLE_APPLICATION_CREDENTIALS target in sensitive targets: {targets:?}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn linux_landlock_carves_home_located_under_system_prefix() {
    let ws = PathBuf::from("/tmp/entropy-landlock-ws-sys-home");
    let home = PathBuf::from("/var/lib/entropy-test-runner-home");
    let tmp = PathBuf::from("/tmp");

    let policy = super::linux::build_linux_landlock_policy_with_rules(
        &ws,
        Some(&home),
        &tmp,
        false,
        &[],
        &crate::path_rules::PathBoundaryRules::default(),
    );

    let var_lib = super::paths::resolve_best_effort(Path::new("/var/lib"));
    assert!(
        !policy.read_only_paths.contains(&var_lib),
        "Landlock must not grant blanket read-only access to `/var/lib` when `$HOME` lives under it: {:?}",
        policy.read_only_paths
    );
    assert!(
        !policy.read_only_paths.contains(&home),
        "Landlock must not grant blanket read-only access to `$HOME` itself: {:?}",
        policy.read_only_paths
    );
}

#[test]
fn sandbox_hardens_bwrap_ancestors_symlink_dirs_protected_links_and_build_vendor_rules() {
    let base = std::env::temp_dir().join(format!(
        "entropy-sandbox-hardening-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("go/src/repo");
    let extra_go = base.join("go");
    let tmp = base.join("tmp");
    std::fs::create_dir_all(ws.join(".github/workflows")).unwrap();
    std::fs::create_dir_all(ws.join("a_releases/v1")).unwrap();
    std::fs::create_dir_all(ws.join("links")).unwrap();
    std::fs::create_dir_all(ws.join("build")).unwrap();
    std::fs::create_dir_all(ws.join("vendor")).unwrap();
    std::fs::create_dir_all(&tmp).unwrap();

    std::fs::write(ws.join(".github/workflows/ci.yml"), "name: ci\n").unwrap();
    std::fs::write(ws.join(".github/ISSUE_TEMPLATE.md"), "template\n").unwrap();
    std::fs::write(ws.join("a_releases/v1/secret.txt"), "SECRET=1\n").unwrap();
    std::fs::write(ws.join("a_releases/v1/config.toml"), "k = 1\n").unwrap();
    std::fs::write(ws.join("real_protected.txt"), "protected\n").unwrap();
    std::fs::write(ws.join("build/.env"), "BUILD_SECRET=1\n").unwrap();
    std::fs::write(ws.join("vendor/.env"), "VENDOR_SECRET=1\n").unwrap();

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(ws.join("a_releases/v1"), ws.join("current")).unwrap();
        std::os::unix::fs::symlink(ws.join("real_protected.txt"), ws.join("links/prot_link"))
            .unwrap();
    }

    let ws_canon = super::paths::resolve_best_effort(&ws);
    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec!["current/secret.txt".into(), "**/.env".into()],
        write_protected_paths: vec![
            ".github/workflows/".into(),
            "current/config.toml".into(),
            "links/prot_link".into(),
        ],
    };

    // 1. Bubblewrap args: skip overlapping `extra_writable`, carve `.github` ancestor `--ro-bind`
    // with writable sibling `.github/ISSUE_TEMPLATE.md`, carve `links/` for symlink protection,
    // mask `build/.env`, `vendor/.env`, and canonical `releases/v1/.env`.
    let bwrap_args = super::linux::build_linux_bwrap_args_checked(
        &ws,
        None,
        Some(&tmp),
        "/bin/sh",
        "true",
        false,
        std::slice::from_ref(&extra_go),
        &[],
        None,
        &rules,
    )
    .expect("bwrap args");
    let extra_go_s = super::paths::resolve_best_effort(&extra_go)
        .display()
        .to_string();
    assert!(
        !bwrap_args
            .windows(3)
            .any(|w| w[0] == "--bind" && w[1] == extra_go_s),
        "bwrap must skip extra_writable overlapping workspace when path_rules are active: {bwrap_args:?}"
    );
    let gh_dir_s = ws_canon.join(".github").display().to_string();
    let gh_sibling_s = ws_canon
        .join(".github/ISSUE_TEMPLATE.md")
        .display()
        .to_string();
    let build_env_s = ws_canon.join("build/.env").display().to_string();
    let vendor_env_s = ws_canon.join("vendor/.env").display().to_string();
    assert!(
        bwrap_args
            .windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == gh_dir_s),
        "bwrap must mount strict ancestor `.github` read-only to prevent rename(2) bypass: {bwrap_args:?}"
    );
    assert!(
        bwrap_args
            .windows(3)
            .any(|w| w[0] == "--bind" && w[1] == gh_sibling_s),
        "bwrap must re-bind non-protected sibling `.github/ISSUE_TEMPLATE.md` writable: {bwrap_args:?}"
    );
    assert!(
        bwrap_args
            .windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == build_env_s),
        "bwrap must mask build/.env under **/.env: {bwrap_args:?}"
    );
    assert!(
        bwrap_args
            .windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == vendor_env_s),
        "bwrap must mask vendor/.env under **/.env: {bwrap_args:?}"
    );

    #[cfg(unix)]
    {
        let rel_secret_s = ws_canon.join("a_releases/v1/secret.txt").display().to_string();
        let rel_cfg_s = ws_canon
            .join("a_releases/v1/config.toml")
            .display()
            .to_string();
        let links_dir_s = ws_canon.join("links").display().to_string();
        assert!(
            bwrap_args
                .windows(3)
                .any(|w| w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == rel_secret_s),
            "bwrap must mask canonical target of symlinked dir rule `current/secret.txt`: {bwrap_args:?}"
        );
        assert!(
            bwrap_args
                .windows(3)
                .any(|w| w[0] == "--ro-bind" && w[1] == rel_cfg_s),
            "bwrap must protect canonical target of symlinked dir rule `current/config.toml`: {bwrap_args:?}"
        );
        assert!(
            bwrap_args
                .windows(3)
                .any(|w| w[0] == "--ro-bind" && w[1] == links_dir_s),
            "bwrap must carve parent dir `links` read-only so symlink `links/prot_link` cannot be unlinked: {bwrap_args:?}"
        );

        // 2. Landlock: `links` must be carved (FS_READ_DIR only, NOT read_write_paths) and
        // `a_releases/v1/config.toml` must be read-only.
        let ll = super::linux::build_linux_landlock_policy_with_rules(
            &ws,
            None,
            &tmp,
            false,
            std::slice::from_ref(&extra_go),
            &rules,
        );
        assert!(
            !ll.read_write_paths.contains(&ws_canon.join("links")),
            "Landlock must not grant read_write_paths to `links` holding protected symlink: {:?}",
            ll.read_write_paths
        );
        assert!(
            ll.read_only_paths
                .contains(&ws_canon.join("a_releases/v1/config.toml")),
            "Landlock must protect canonical `a_releases/v1/config.toml`: {:?}",
            ll.read_only_paths
        );

        // 3. macOS Seatbelt: must deny canonical `a_releases/v1/secret.txt`, `a_releases/v1/config.toml`,
        // and emit `**/.env` denies under `$TMPDIR` (`extra_rule_roots`).
        let sbpl = super::macos::build_macos_seatbelt_profile_inner(
            &ws,
            None,
            &tmp,
            false,
            &[],
            &[],
            &rules,
        )
        .expect("seatbelt profile");
        assert!(
            sbpl.contains(&rel_secret_s),
            "Seatbelt must deny canonical target `a_releases/v1/secret.txt` of symlinked dir rule: {sbpl}"
        );
        assert!(
            sbpl.contains(&rel_cfg_s),
            "Seatbelt must protect canonical target `a_releases/v1/config.toml` of symlinked dir rule: {sbpl}"
        );
        assert!(
            sbpl.contains("/[tT][mM][pP]/(.*/)?\\.[eE][nN][vV]$"),
            "Seatbelt must emit `**/.env` denies under extra_rule_roots ($TMPDIR): {sbpl}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}
