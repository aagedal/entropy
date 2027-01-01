use std::path::{Path, PathBuf};

/// Sensitive user credential paths hidden from sandboxed shell commands.
const SENSITIVE_HOME_RELPATHS: &[&str] = &[
    ".ssh",
    ".aws",
    ".azure",
    ".gnupg",
    ".kube",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    ".vault-token",
    ".config/entropy",
    ".config/gh",
    ".config/gcloud",
    ".docker",
    ".local/share/keyrings",
    "Library/Keychains",
    // Agent Superviser's local API key, which `entropy` reads (unsandboxed) to connect to it.
    ".local/share/agentsuperviser/keys",
    "Library/Application Support/me.aagedal.AgentSuperviser/keys",
];

/// Credential files inside otherwise-writable cache directories (denied in Seatbelt without
/// rejecting `~/.cargo` as an `extra_writable` cache root).
const SENSITIVE_CACHE_CREDENTIAL_RELPATHS: &[&str] = &[
    ".cargo/credentials",
    ".cargo/credentials.toml",
];

/// Expands a configured `sandbox_writable_paths` entry (`~/...`, absolute, or workspace-relative).
pub fn expand_sandbox_path(raw: &str, workspace_root: &Path) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = if let Some(rest) = trimmed.strip_prefix("~/") {
        directories::BaseDirs::new()?.home_dir().join(rest)
    } else {
        let p = PathBuf::from(trimmed);
        if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        }
    };
    Some(std::fs::canonicalize(&path).unwrap_or(path))
}

pub(super) fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    let mut has_root = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => {
                has_root = true;
                out.push(comp.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !has_root {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub(super) fn resolve_best_effort(path: &Path) -> PathBuf {
    resolve_best_effort_depth(path, 0).unwrap_or_else(|| lexical_normalize(path))
}

/// IPC, GUI, and terminal-control environment variables unconditionally stripped from
/// sandboxed child processes.
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const SANDBOX_IPC_ENV_VARS: &[&str] = &[
    "SSH_AUTH_SOCK",
    "DOCKER_HOST",
    "GPG_AGENT_INFO",
    "DBUS_SESSION_BUS_ADDRESS",
    "TMUX",
    "OSC7577_TOKEN",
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
];

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn ends_with_ignore_ascii_case(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len()
        && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn is_sensitive_sandbox_env_var(key: &str) -> bool {
    const EXACT_EXTRA: &[&str] = &[
        "PGPASSWORD",
        "MYSQL_PWD",
        "DATABASE_URL",
        "REDIS_URL",
        "POSTGRES_URL",
        "MYSQL_URL",
        "AMQP_URL",
        "BROKER_URL",
        "MONGODB_URL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AZURE_CLIENT_SECRET",
        "AZURE_STORAGE_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "KUBECONFIG",
        "NPM_CONFIG__AUTHTOKEN",
    ];
    const SUFFIXES: &[&str] = &[
        "_API_KEY",
        "_ACCESS_KEY",
        "_SECRET_KEY",
        "_PRIVATE_KEY",
        "_CLIENT_SECRET",
        "_SECRET",
        "_PASSWORD",
        "_PASSWD",
        "_TOKEN",
        "_URI",
        "_DSN",
    ];
    SANDBOX_IPC_ENV_VARS
        .iter()
        .chain(EXACT_EXTRA.iter())
        .any(|&v| key.eq_ignore_ascii_case(v))
        || crate::secrets::is_secret_env_name(key)
        || SUFFIXES
            .iter()
            .any(|&sfx| ends_with_ignore_ascii_case(key, sfx))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn scrub_sandbox_ipc_env(cmd: &mut std::process::Command, extra_stripped_env: &[String]) {
    for &var in SANDBOX_IPC_ENV_VARS {
        cmd.env_remove(var);
    }
    crate::secrets::strip_provider_env(cmd, extra_stripped_env);
    for (k, _) in std::env::vars_os() {
        if let Some(name) = k.to_str()
            && is_sensitive_sandbox_env_var(name)
        {
            cmd.env_remove(&k);
        }
    }
}

/// Top-level system/shared directories blocked by exact path (subdirectories such as
/// `/tmp/entropy-sb-...` or `/var/folders/...` remain permitted for dedicated temp/workspaces).
const SYSTEM_DENYLIST_EXACT: &[&str] = &[
    "/",
    "/tmp",
    "/private/tmp",
    "/var",
    "/private/var",
    "/var/tmp",
    "/private/var/tmp",
    "/private",
    "/Users",
    "/home",
    "/root",
];

/// System directories blocked both at the root and for all descendants.
const SYSTEM_DENYLIST_PREFIXES: &[&str] = &[
    "/etc",
    "/private/etc",
    "/usr",
    "/run",
    "/var/run",
    "/private/var/run",
    "/dev",
    "/proc",
    "/sys",
    "/System",
    "/Library",
    "/boot",
    "/sbin",
    "/bin",
    "/lib",
    "/lib64",
];

pub(super) fn is_system_denylisted_path(raw: &Path, canon: &Path) -> bool {
    for p in [raw, canon] {
        if p.parent().is_none() {
            return true;
        }
        if SYSTEM_DENYLIST_EXACT
            .iter()
            .any(|exact| path_eq_fs(p, Path::new(exact)))
        {
            return true;
        }
        if SYSTEM_DENYLIST_PREFIXES
            .iter()
            .any(|prefix| path_starts_with_fs(p, Path::new(prefix)))
        {
            return true;
        }
    }
    false
}

pub(super) fn is_shared_system_temp_dir(path: &Path) -> bool {
    let canon = resolve_best_effort(path);
    matches!(
        path.to_str(),
        Some("/tmp" | "/private/tmp" | "/var/tmp" | "/private/var/tmp")
    ) || matches!(
        canon.to_str(),
        Some("/tmp" | "/private/tmp" | "/var/tmp" | "/private/var/tmp")
    )
}

pub(super) fn is_safe_sandbox_temp_dir(temp_dir: &Path, home_dir: Option<&Path>) -> bool {
    let canon = resolve_best_effort(temp_dir);
    !is_system_denylisted_path(temp_dir, &canon) && !is_sensitive_path(temp_dir, home_dir)
}

pub(super) fn resolve_best_effort_depth(path: &Path, depth: usize) -> Option<PathBuf> {
    if depth >= 8 {
        return None;
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }
    // Walk components left-to-right resolving symlinks as each existing prefix is encountered,
    // so `/tmp/link/../.ssh` follows `link` BEFORE applying `..` instead of collapsing lexically.
    let mut resolved = PathBuf::new();
    let mut has_root = false;
    let comps: Vec<std::path::Component<'_>> = path.components().collect();
    for (idx, comp) in comps.iter().enumerate() {
        match comp {
            std::path::Component::Prefix(p) => resolved.push(p.as_os_str()),
            std::path::Component::RootDir => {
                has_root = true;
                resolved.push(comp.as_os_str());
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if matches!(
                    resolved.components().next_back(),
                    Some(std::path::Component::Normal(_))
                ) {
                    resolved.pop();
                } else if !has_root {
                    resolved.push(comp.as_os_str());
                }
            }
            std::path::Component::Normal(name) => {
                resolved.push(name);
                if let Ok(meta) = std::fs::symlink_metadata(&resolved)
                    && meta.file_type().is_symlink()
                    && let Ok(target) = std::fs::read_link(&resolved)
                {
                    let mut next = if target.is_absolute() {
                        target
                    } else {
                        resolved
                            .parent()
                            .unwrap_or_else(|| Path::new("/"))
                            .join(target)
                    };
                    for rest in &comps[idx + 1..] {
                        next.push(rest.as_os_str());
                    }
                    return resolve_best_effort_depth(&next, depth + 1);
                }
            }
        }
    }
    if let Ok(canon) = std::fs::canonicalize(&resolved) {
        return Some(canon);
    }
    Some(lexical_normalize(&resolved))
}

/// Case-normalized equality helper for macOS/Windows case-insensitive filesystems.
pub(super) fn path_eq_fs(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if cfg!(any(target_os = "macos", windows)) {
        let a_low = a.to_string_lossy().to_ascii_lowercase();
        let b_low = b.to_string_lossy().to_ascii_lowercase();
        return Path::new(&a_low) == Path::new(&b_low);
    }
    false
}

/// Case-normalized comparison helper for macOS/Windows case-insensitive filesystems so
/// non-existent paths like `~/.SSH` still match `~/.ssh`.
pub(super) fn path_starts_with_fs(a: &Path, b: &Path) -> bool {
    if a.starts_with(b) {
        return true;
    }
    if cfg!(any(target_os = "macos", windows)) {
        let a_low = a.to_string_lossy().to_ascii_lowercase();
        let b_low = b.to_string_lossy().to_ascii_lowercase();
        return Path::new(&a_low).starts_with(Path::new(&b_low));
    }
    false
}

pub(crate) fn is_sensitive_path(path: &Path, home_dir: Option<&Path>) -> bool {
    // Fail closed if symlink resolution exceeds the depth limit (loop or deep chain).
    let Some(canon_path) = resolve_best_effort_depth(path, 0) else {
        return true;
    };
    // Reject filesystem root (e.g. `/`) and system directories unconditionally.
    if is_system_denylisted_path(path, &canon_path) {
        return true;
    }
    let Some(home) = home_dir else {
        return false;
    };
    let canon_home = resolve_best_effort(home);
    // Reject `$HOME` itself or any ancestor of `$HOME` (e.g. `/Users`, `/home`).
    if path_eq_fs(path, home)
        || path_eq_fs(&canon_path, &canon_home)
        || path_starts_with_fs(&canon_home, &canon_path)
    {
        return true;
    }
    for rel in SENSITIVE_HOME_RELPATHS {
        let target = home.join(rel);
        let canon_target = resolve_best_effort(&target);
        // Reject the sensitive path, anything inside it, AND any ancestor of a nested sensitive
        // path (such as `~/.config` which contains `~/.config/gh` and `~/.config/gcloud`).
        if path_starts_with_fs(path, &target)
            || path_starts_with_fs(&target, path)
            || path_starts_with_fs(&canon_path, &canon_target)
            || path_starts_with_fs(&canon_target, &canon_path)
        {
            return true;
        }
    }
    // Reject exact/subpath matches on cache credential files (e.g. `~/.cargo/credentials.toml`
    // and `$CARGO_HOME/credentials.toml`) without rejecting their parent cache dir (`~/.cargo` /
    // `$CARGO_HOME`), which callers may allow as writable while withholding credential children.
    for rel in SENSITIVE_CACHE_CREDENTIAL_RELPATHS {
        let target = home.join(rel);
        let canon_target = resolve_best_effort(&target);
        if path_starts_with_fs(path, &target) || path_starts_with_fs(&canon_path, &canon_target) {
            return true;
        }
    }
    for target in
        custom_cache_credential_targets_with_env(Some(home), None, |k| std::env::var(k).ok())
    {
        let canon_target = resolve_best_effort(&target);
        if path_starts_with_fs(path, &target) || path_starts_with_fs(&canon_path, &canon_target) {
            return true;
        }
    }
    // Reject custom credential paths redirected via env vars (`GNUPGHOME`, `XDG_CONFIG_HOME`, etc.).
    for target in custom_env_sensitive_targets_with_env(Some(home), None, |k| std::env::var(k).ok()) {
        let canon_target = resolve_best_effort(&target);
        if path_starts_with_fs(path, &target)
            || path_starts_with_fs(&target, path)
            || path_starts_with_fs(&canon_path, &canon_target)
            || path_starts_with_fs(&canon_target, &canon_path)
        {
            return true;
        }
    }
    false
}

/// Validates that a custom environment-redirected target path is safe to deny/mask (not a system
/// root, not `$HOME` or its ancestor, and not overlapping the workspace).
pub(super) fn is_safe_custom_sensitive_target(
    raw: &Path,
    canon: &Path,
    home: Option<&Path>,
    canon_home: Option<&Path>,
    ws_pair: Option<(&Path, &Path)>,
) -> bool {
    for p in [raw, canon] {
        if p.parent().is_none() {
            return false;
        }
        if SYSTEM_DENYLIST_EXACT
            .iter()
            .chain(SYSTEM_DENYLIST_PREFIXES.iter())
            .any(|root| path_eq_fs(p, Path::new(root)))
        {
            return false;
        }
    }
    if let Some(h) = home
        && (path_eq_fs(raw, h)
            || canon_home
                .is_some_and(|ch| path_eq_fs(canon, ch) || path_starts_with_fs(ch, canon)))
    {
        return false;
    }
    if let Some((ws, canon_ws)) = ws_pair
        && (path_starts_with_fs(raw, ws)
            || path_starts_with_fs(canon, canon_ws)
            || path_starts_with_fs(ws, raw)
            || path_starts_with_fs(canon_ws, canon))
    {
        return false;
    }
    true
}

/// Collects validated custom cache credential files redirected via `CARGO_HOME`
/// (`$CARGO_HOME/credentials{,.toml}`), kept one-directional so `$CARGO_HOME` itself can still be
/// explicitly configured in `sandbox_writable_paths` while credentials remain withheld.
pub(super) fn custom_cache_credential_targets_with_env(
    home: Option<&Path>,
    workspace_root: Option<&Path>,
    env_get: impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let canon_home = home.map(resolve_best_effort);
    let canon_ws = workspace_root.map(resolve_best_effort);
    let ws_pair = workspace_root.zip(canon_ws.as_deref());
    if let Some(cargo_home) =
        env_get("CARGO_HOME").and_then(|v| expand_env_override_path(&v, home))
    {
        for sub in ["credentials", "credentials.toml"] {
            let raw = cargo_home.join(sub);
            let canon = resolve_best_effort(&raw);
            if !is_safe_custom_sensitive_target(
                &raw,
                &canon,
                home,
                canon_home.as_deref(),
                ws_pair,
            ) {
                continue;
            }
            if !out.contains(&raw) {
                out.push(raw);
            }
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
    }
    out
}

/// Collects validated custom credential paths redirected via environment variables
/// (`XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `GNUPGHOME`, `DOCKER_CONFIG`, `AWS_*`, `KUBECONFIG`).
pub(super) fn custom_env_sensitive_targets_with_env(
    home: Option<&Path>,
    workspace_root: Option<&Path>,
    env_get: impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };
    let canon_home = home.map(resolve_best_effort);
    let canon_ws = workspace_root.map(resolve_best_effort);
    let ws_pair = workspace_root.zip(canon_ws.as_deref());

    let mut push_custom = |raw: PathBuf| {
        let canon = resolve_best_effort(&raw);
        if !is_safe_custom_sensitive_target(&raw, &canon, home, canon_home.as_deref(), ws_pair) {
            return;
        }
        push_unique(&mut out, raw);
        push_unique(&mut out, canon);
    };

    if let Some(xdg) = env_get("XDG_CONFIG_HOME").and_then(|v| expand_env_override_path(&v, home)) {
        for sub in ["entropy", "gh", "gcloud"] {
            push_custom(xdg.join(sub));
        }
    }
    if let Some(xdg) = env_get("XDG_DATA_HOME").and_then(|v| expand_env_override_path(&v, home)) {
        push_custom(xdg.join("agentsuperviser").join("keys"));
    }
    for var in [
        "GNUPGHOME",
        "DOCKER_CONFIG",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ] {
        if let Some(path) = env_get(var).and_then(|v| expand_env_override_path(&v, home)) {
            push_custom(path);
        }
    }
    if let Some(kubeconfig) = env_get("KUBECONFIG") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for entry in kubeconfig.split(sep) {
            if let Some(path) = expand_env_override_path(entry, home) {
                push_custom(path);
            }
        }
    }

    out
}

fn expand_env_override_path(raw: &str, home: Option<&Path>) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = if let Some(rest) = trimmed.strip_prefix("~/") {
        home?.join(rest)
    } else if trimmed == "~" {
        home?.to_path_buf()
    } else {
        PathBuf::from(trimmed)
    };
    path.is_absolute().then_some(path)
}

pub(super) fn sensitive_targets(home: Option<&Path>, workspace_root: Option<&Path>) -> Vec<PathBuf> {
    sensitive_targets_with_env(home, workspace_root, |k| std::env::var(k).ok())
}

pub(super) fn sensitive_targets_with_env(
    home: Option<&Path>,
    workspace_root: Option<&Path>,
    env_get: impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };

    let canon_home = home.map(resolve_best_effort);
    if let (Some(home), Some(canon_home)) = (home, canon_home.as_ref()) {
        for rel in SENSITIVE_HOME_RELPATHS
            .iter()
            .chain(SENSITIVE_CACHE_CREDENTIAL_RELPATHS.iter())
        {
            let raw = home.join(rel);
            push_unique(&mut out, raw.clone());
            push_unique(&mut out, canon_home.join(rel));
            let resolved = resolve_best_effort(&raw);
            if !is_system_denylisted_path(&raw, &resolved)
                && !path_eq_fs(&resolved, home)
                && !path_eq_fs(&resolved, canon_home)
                && !path_starts_with_fs(canon_home, &resolved)
            {
                push_unique(&mut out, resolved);
            }
        }
    }

    for custom in custom_env_sensitive_targets_with_env(home, workspace_root, &env_get) {
        push_unique(&mut out, custom);
    }
    for custom in custom_cache_credential_targets_with_env(home, workspace_root, &env_get) {
        push_unique(&mut out, custom);
    }

    out
}

/// Precomputed canonical `$HOME` and sensitive credential path table used during Landlock
/// policy enumeration to avoid O(entries * relpaths) filesystem canonicalization loops.
pub(super) struct HomeSensitiveContext {
    home: PathBuf,
    canon_home: PathBuf,
    /// `(raw_target, canon_target, via_canon_home)` for each `SENSITIVE_HOME_RELPATHS`.
    sensitive_home_targets: Vec<(PathBuf, PathBuf, PathBuf)>,
    /// `(raw_target, canon_target, via_canon_home, exists)` for each `SENSITIVE_CACHE_CREDENTIAL_RELPATHS`.
    cache_cred_targets: Vec<(PathBuf, PathBuf, PathBuf, bool)>,
}

impl HomeSensitiveContext {
    pub(super) fn new(home: &Path, workspace_root: Option<&Path>) -> Self {
        let canon_home = resolve_best_effort(home);
        let mut sensitive_home_targets: Vec<(PathBuf, PathBuf, PathBuf)> = SENSITIVE_HOME_RELPATHS
            .iter()
            .map(|rel| {
                let raw = home.join(rel);
                let canon = resolve_best_effort(&raw);
                let via_canon = canon_home.join(rel);
                (raw, canon, via_canon)
            })
            .collect();
        for custom in custom_env_sensitive_targets_with_env(Some(home), workspace_root, |k| {
            std::env::var(k).ok()
        }) {
            let canon = resolve_best_effort(&custom);
            sensitive_home_targets.push((custom.clone(), canon.clone(), canon));
        }
        let mut cache_cred_targets: Vec<(PathBuf, PathBuf, PathBuf, bool)> =
            SENSITIVE_CACHE_CREDENTIAL_RELPATHS
                .iter()
                .map(|rel| {
                    let raw = home.join(rel);
                    let via_canon = canon_home.join(rel);
                    let exists = std::fs::symlink_metadata(&raw).is_ok()
                        || std::fs::symlink_metadata(&via_canon).is_ok();
                    let canon = resolve_best_effort(&raw);
                    (raw, canon, via_canon, exists)
                })
                .collect();
        for custom in
            custom_cache_credential_targets_with_env(Some(home), workspace_root, |k| {
                std::env::var(k).ok()
            })
        {
            let canon = resolve_best_effort(&custom);
            let exists = std::fs::symlink_metadata(&custom).is_ok()
                || std::fs::symlink_metadata(&canon).is_ok();
            cache_cred_targets.push((custom, canon.clone(), canon, exists));
        }
        Self {
            home: home.to_path_buf(),
            canon_home,
            sensitive_home_targets,
            cache_cred_targets,
        }
    }

    pub(super) fn add_extra_sensitive(&mut self, target: PathBuf) {
        let canon = resolve_best_effort(&target);
        self.sensitive_home_targets
            .push((target, canon.clone(), canon));
    }

    pub(super) fn is_sensitive(&self, path: &Path, canon_path: &Path) -> bool {
        if is_system_denylisted_path(path, canon_path) {
            return true;
        }
        if path_eq_fs(path, &self.home)
            || path_eq_fs(canon_path, &self.canon_home)
            || path_starts_with_fs(&self.canon_home, canon_path)
        {
            return true;
        }
        for (target, canon_target, via_canon) in &self.sensitive_home_targets {
            if path_starts_with_fs(path, target)
                || path_starts_with_fs(target, path)
                || path_starts_with_fs(canon_path, canon_target)
                || path_starts_with_fs(canon_target, canon_path)
                || path_starts_with_fs(canon_path, via_canon)
                || path_starts_with_fs(via_canon, canon_path)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn is_cache_credential(&self, path: &Path, canon_path: &Path) -> bool {
        for (target, canon_target, via_canon, _) in &self.cache_cred_targets {
            if path_starts_with_fs(path, target)
                || path_starts_with_fs(canon_path, canon_target)
                || path_starts_with_fs(canon_path, via_canon)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn has_existing_cache_credentials_under(&self, dir: &Path, canon_dir: &Path) -> bool {
        for (target, canon_target, via_canon, exists) in &self.cache_cred_targets {
            if *exists
                && (path_starts_with_fs(target, dir)
                    || path_starts_with_fs(via_canon, canon_dir)
                    || path_starts_with_fs(canon_target, canon_dir))
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` when `path` is a strict ancestor of at least one sensitive target inside
    /// `home` (e.g. `~/.config` for `~/.config/gh`, or `~/.cargo` when `~/.cargo/credentials*`
    /// exists), while not itself being a sensitive target or inside one.
    pub(super) fn is_sensitive_parent_dir(&self, path: &Path, canon_path: &Path) -> bool {
        let mut is_strict_ancestor = false;
        for (target, canon_target, via_canon) in &self.sensitive_home_targets {
            if path_starts_with_fs(path, target)
                || path_starts_with_fs(canon_path, canon_target)
                || path_starts_with_fs(canon_path, via_canon)
            {
                return false;
            }
            if path_starts_with_fs(target, path)
                || path_starts_with_fs(canon_target, canon_path)
                || path_starts_with_fs(via_canon, canon_path)
            {
                is_strict_ancestor = true;
            }
        }
        if is_strict_ancestor {
            return true;
        }
        self.has_existing_cache_credentials_under(path, canon_path)
    }
}

fn is_disallowed_external_symlink_target(resolved: &Path) -> bool {
    const DISALLOWED_PREFIXES: &[&str] = &[
        "/dev",
        "/proc",
        "/run",
        "/tmp",
        "/var/tmp",
        "/private/tmp",
        "/private/var/tmp",
    ];
    DISALLOWED_PREFIXES
        .iter()
        .any(|prefix| path_starts_with_fs(resolved, Path::new(prefix)))
}

pub(super) fn collect_nonsensitive_home_entries(
    dir: &Path,
    ctx: &HomeSensitiveContext,
    out: &mut Vec<PathBuf>,
    allow_external_symlinks: bool,
    carve_workspace: Option<&Path>,
) {
    let root_canon = resolve_best_effort(dir);
    let mut visited = std::collections::HashSet::new();
    let mut seen_out: std::collections::HashSet<PathBuf> = out.iter().cloned().collect();
    collect_nonsensitive_home_entries_inner(
        dir,
        &root_canon,
        &root_canon,
        ctx,
        out,
        &mut seen_out,
        &mut visited,
        0,
        allow_external_symlinks,
        carve_workspace,
    );
}

#[allow(clippy::too_many_arguments)]
fn collect_nonsensitive_home_entries_inner(
    dir: &Path,
    dir_canon: &Path,
    root_dir: &Path,
    ctx: &HomeSensitiveContext,
    out: &mut Vec<PathBuf>,
    seen_out: &mut std::collections::HashSet<PathBuf>,
    visited: &mut std::collections::HashSet<PathBuf>,
    depth: usize,
    allow_external_symlinks: bool,
    carve_workspace: Option<&Path>,
) {
    if depth > 8 || !visited.insert(dir_canon.to_path_buf()) {
        return;
    }
    if let Some(ws) = carve_workspace
        && (dir_canon == ws || path_starts_with_fs(dir_canon, ws))
    {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for child in children {
        let Ok(meta) = std::fs::symlink_metadata(&child) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            // Never recurse through symlinks (prevents symlink loops/escapes out of `$HOME`);
            // reject targets escaping `root_dir` when populating read-write paths, and reject
            // any target that is sensitive, a sensitive parent dir, or holds cache credentials.
            let Some(resolved) = resolve_best_effort_depth(&child, 0) else {
                continue;
            };
            if let Some(ws) = carve_workspace
                && (resolved == ws
                    || path_starts_with_fs(&resolved, ws)
                    || path_starts_with_fs(ws, &resolved))
            {
                continue;
            }
            if !allow_external_symlinks && !path_starts_with_fs(&resolved, root_dir) {
                continue;
            }
            if !ctx.is_sensitive(&child, &resolved)
                && !ctx.is_sensitive(&resolved, &resolved)
                && !is_disallowed_external_symlink_target(&resolved)
                && !ctx.is_cache_credential(&child, &resolved)
                && !ctx.is_cache_credential(&resolved, &resolved)
                && !ctx.is_sensitive_parent_dir(&resolved, &resolved)
                && !ctx.has_existing_cache_credentials_under(&resolved, &resolved)
                && seen_out.insert(resolved.clone())
            {
                out.push(resolved);
            }
            continue;
        }
        // `child` is a direct non-symlink entry inside `dir_canon`, so joining its file name onto
        // `dir_canon` gives its canonical path without an extra `canonicalize` syscall.
        let child_canon = child
            .file_name()
            .map_or_else(|| resolve_best_effort(&child), |name| dir_canon.join(name));
        if let Some(ws) = carve_workspace {
            if child_canon == ws || path_starts_with_fs(&child_canon, ws) {
                continue;
            }
            if meta.file_type().is_dir() && path_starts_with_fs(ws, &child_canon) {
                collect_nonsensitive_home_entries_inner(
                    &child,
                    &child_canon,
                    root_dir,
                    ctx,
                    out,
                    seen_out,
                    visited,
                    depth + 1,
                    allow_external_symlinks,
                    carve_workspace,
                );
                continue;
            }
        }
        if meta.file_type().is_dir() && ctx.is_sensitive_parent_dir(&child, &child_canon) {
            collect_nonsensitive_home_entries_inner(
                &child,
                &child_canon,
                root_dir,
                ctx,
                out,
                seen_out,
                visited,
                depth + 1,
                allow_external_symlinks,
                carve_workspace,
            );
        } else if !ctx.is_sensitive(&child, &child_canon)
            && !ctx.is_cache_credential(&child, &child_canon)
            && seen_out.insert(child_canon.clone())
        {
            out.push(child_canon);
        }
    }
}
