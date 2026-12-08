use crate::checkpoint::discover_repos;
use anyhow::{Context, Result};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

const HOOK_MARKER: &str = "# vaya-pre-push-hook";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrePushMode {
    #[default]
    Off,
    Ask,
    Auto,
}

impl PrePushMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Some(Self::Off),
            "ask" | "prompt" => Some(Self::Ask),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

impl fmt::Display for PrePushMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => write!(f, "off"),
            Self::Ask => write!(f, "ask"),
            Self::Auto => write!(f, "auto"),
        }
    }
}

/// Returns true if any command segment in `cmd` invokes `git ... push`.
/// Ignores occurrences inside arguments of other commands (e.g. `rg "git push"`).
pub fn contains_git_push(cmd: &str) -> bool {
    for line in cmd.lines() {
        for semi in line.split(';') {
            for and_part in semi.split("&&") {
                for or_part in and_part.split("||") {
                    for pipe_part in or_part.split('|') {
                        if segment_is_git_push(pipe_part.trim()) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn segment_is_git_push(segment: &str) -> bool {
    let mut tokens = segment.split_whitespace();

    // Skip leading env assignments (e.g. `GIT_SSH_COMMAND=... git push`)
    let bin = loop {
        let Some(tok) = tokens.next() else {
            return false;
        };
        if tok.contains('=') && !tok.starts_with('-') {
            continue;
        }
        break tok;
    };

    if bin != "git" {
        return false;
    }

    // Skip common git global options before the subcommand
    while let Some(tok) = tokens.next() {
        if matches!(tok, "-C" | "-c" | "--git-dir" | "--work-tree") {
            let _ = tokens.next();
            continue;
        }
        if tok.starts_with('-') {
            continue;
        }
        return tok == "push";
    }

    false
}

/// Reads a single line from `/dev/tty` (falling back to stdin) without blocking the async runtime.
pub async fn prompt_tty(prompt: &str) -> Option<String> {
    let prompt = prompt.to_string();
    tokio::task::spawn_blocking(move || {
        use std::io::{BufRead, BufReader, Write};

        eprint!("\x1b[33m{prompt}\x1b[0m");
        let _ = std::io::stderr().flush();

        let mut line = String::new();
        let res = {
            #[cfg(unix)]
            {
                if let Ok(tty) = std::fs::File::open("/dev/tty") {
                    BufReader::new(tty).read_line(&mut line)
                } else {
                    std::io::stdin().read_line(&mut line)
                }
            }
            #[cfg(not(unix))]
            {
                std::io::stdin().read_line(&mut line)
            }
        };

        res.ok().map(|_| line.trim().to_string())
    })
    .await
    .ok()
    .flatten()
}

/// Installs a `.git/hooks/pre-push` shim into every discovered repo in `cwd`.
pub fn install_pre_push_hooks(cwd: &Path, mode: PrePushMode) -> Result<Vec<PathBuf>> {
    if mode == PrePushMode::Off {
        anyhow::bail!("Specify `ask` or `auto` (use `/hook uninstall` to remove).");
    }

    let repos = discover_repos(cwd);
    if repos.is_empty() {
        anyhow::bail!("No git repositories found in current directory.");
    }

    let vaya_bin = std::env::current_exe()
        .ok()
        .and_then(|p| p.to_str().map(str::to_string))
        .unwrap_or_else(|| "vaya".to_string());

    let script = render_pre_push_script(&vaya_bin, mode);
    let mut installed = Vec::new();

    for repo in repos {
        let hook_path = git_hook_path(&repo)?;
        if hook_path.exists() {
            let existing = std::fs::read_to_string(&hook_path).unwrap_or_default();
            if !existing.contains(HOOK_MARKER) {
                anyhow::bail!(
                    "Refusing to overwrite existing non-vaya hook at {}",
                    hook_path.display()
                );
            }
        }

        if let Some(parent) = hook_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&hook_path, &script)
            .with_context(|| format!("Failed to write {}", hook_path.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&hook_path)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&hook_path, perms)?;
        }

        installed.push(hook_path);
    }

    Ok(installed)
}

/// Removes vaya-managed `pre-push` hooks from every discovered repo in `cwd`.
pub fn uninstall_pre_push_hooks(cwd: &Path) -> Result<Vec<PathBuf>> {
    let repos = discover_repos(cwd);
    if repos.is_empty() {
        anyhow::bail!("No git repositories found in current directory.");
    }

    let mut removed = Vec::new();
    for repo in repos {
        let hook_path = git_hook_path(&repo)?;
        if hook_path.exists() {
            let existing = std::fs::read_to_string(&hook_path).unwrap_or_default();
            if existing.contains(HOOK_MARKER) {
                std::fs::remove_file(&hook_path)
                    .with_context(|| format!("Failed to remove {}", hook_path.display()))?;
                removed.push(hook_path);
            }
        }
    }

    Ok(removed)
}

fn git_hook_path(repo_root: &Path) -> Result<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--git-path", "hooks/pre-push"])
        .output()
        .context("Failed to resolve git hook path")?;

    if !out.status.success() {
        anyhow::bail!("git rev-parse --git-path failed in {}", repo_root.display());
    }

    let rel = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    Ok(if rel.is_absolute() {
        rel
    } else {
        repo_root.join(rel)
    })
}

fn render_pre_push_script(vaya_bin: &str, mode: PrePushMode) -> String {
    let mode_str = mode.to_string();
    format!(
        r#"#!/usr/bin/env sh
{HOOK_MARKER}
# Installed by vaya (/hook install {mode_str})
set -eu

VAYA_BIN="{vaya_bin}"
MODE="{mode_str}"

# Diff commits being pushed if upstream exists, otherwise fall back to HEAD~1..HEAD
if git rev-parse --abbrev-ref --symbolic-full-name @{{u}} >/dev/null 2>&1; then
  RANGE="@{{u}}..HEAD"
elif git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
  RANGE="HEAD~1..HEAD"
else
  RANGE="HEAD"
fi

if [ "$MODE" = "ask" ]; then
  printf "[vaya] Run /review (%s) before git push? [y/N/abort]: " "$RANGE" >/dev/tty
  IFS= read -r ans </dev/tty || ans=""
  case "$ans" in
    y|Y|yes|YES) ;;
    a|A|abort|ABORT) exit 1 ;;
    *) exit 0 ;;
  esac
fi

if "$VAYA_BIN" --review "$RANGE"; then
  exit 0
fi

printf "[vaya] Review reported findings. Continue with git push? [y/N]: " >/dev/tty
IFS= read -r cont </dev/tty || cont=""
case "$cont" in
  y|Y|yes|YES) exit 0 ;;
  *) exit 1 ;;
esac
"#
    )
}

#[cfg(test)]
mod tests {
    use super::contains_git_push;

    #[test]
    fn detects_direct_and_chained_git_push() {
        assert!(contains_git_push("git push"));
        assert!(contains_git_push("git push origin main"));
        assert!(contains_git_push("git -C repo-a --no-pager push --force"));
        assert!(contains_git_push("git add . && git commit -m 'msg' && git push"));
        assert!(contains_git_push("GIT_TRACE=1 git push origin feat"));
        assert!(contains_git_push("cargo test; git push"));
    }

    #[test]
    fn ignores_non_push_commands_and_mentions() {
        assert!(!contains_git_push("git status"));
        assert!(!contains_git_push("git pull origin main"));
        assert!(!contains_git_push("rg \"git push\" src/"));
        assert!(!contains_git_push("echo git push"));
        assert!(!contains_git_push("git commit -m \"prepare git push\""));
    }
}
