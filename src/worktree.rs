use crate::checkpoint::discover_repos;
use anyhow::{Context, Result};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

struct WorktreeState {
    root_dir: PathBuf,
    entries: Vec<(PathBuf, PathBuf)>, // (repo_root, worktree_path)
    original_cwd: PathBuf,
    keep: bool,
}

static ACTIVE_WORKTREE: Mutex<Option<WorktreeState>> = Mutex::new(None);

/// Removes the temporary git worktree(s) when dropped on normal exit or error.
pub struct WorktreeGuard;

impl WorktreeGuard {
    /// Creates detached temporary git worktree(s) at HEAD and chdirs into the isolated root.
    pub fn enter(keep: bool) -> Result<Self> {
        let original_cwd = env::current_dir().context("Failed to read current directory")?;
        let repos = discover_repos(&original_cwd);
        if repos.is_empty() {
            anyhow::bail!(
                "--worktree requires a git repository or a folder containing sibling git repositories"
            );
        }

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let pid = std::process::id();

        let is_single_inside = repos.len() == 1 && original_cwd.starts_with(&repos[0]);

        let (root_dir, target_dir, entries) = if is_single_inside {
            let repo_root = &repos[0];
            let wt_path = env::temp_dir().join(format!("vaya-wt-{pid}-{ts}"));
            add_worktree(repo_root, &wt_path)?;

            let target = match original_cwd.strip_prefix(repo_root) {
                Ok(rel) if !rel.as_os_str().is_empty() && wt_path.join(rel).is_dir() => {
                    wt_path.join(rel)
                }
                _ => wt_path.clone(),
            };
            (wt_path.clone(), target, vec![(repo_root.clone(), wt_path)])
        } else {
            let ws_root = env::temp_dir().join(format!("vaya-ws-{pid}-{ts}"));
            std::fs::create_dir_all(&ws_root).with_context(|| {
                format!("Failed to create workspace dir {}", ws_root.display())
            })?;

            let mut created: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(repos.len());
            for repo_root in &repos {
                let name = repo_root
                    .file_name()
                    .context("Repository path has no directory name")?;
                let wt_path = ws_root.join(name);

                if let Err(err) = add_worktree(repo_root, &wt_path) {
                    remove_entries(&created);
                    let _ = std::fs::remove_dir_all(&ws_root);
                    return Err(err);
                }
                created.push((repo_root.clone(), wt_path));
            }
            (ws_root.clone(), ws_root, created)
        };

        if let Err(err) = env::set_current_dir(&target_dir) {
            remove_entries(&entries);
            let _ = std::fs::remove_dir_all(&root_dir);
            return Err(err)
                .with_context(|| format!("Failed to chdir into worktree {}", target_dir.display()));
        }

        if entries.len() == 1 {
            eprintln!(
                "\x1b[90m[worktree] isolated at {}\x1b[0m",
                root_dir.display()
            );
        } else {
            eprintln!(
                "\x1b[90m[worktree] isolated {} repos at {}\x1b[0m",
                entries.len(),
                root_dir.display()
            );
        }

        let mut slot = ACTIVE_WORKTREE.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(WorktreeState {
            root_dir,
            entries,
            original_cwd,
            keep,
        });

        Ok(Self)
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        cleanup_worktree();
    }
}

/// Restores the original cwd and removes temporary worktree(s) unless `--keep-worktree` was set.
pub fn cleanup_worktree() {
    let state = {
        let mut slot = ACTIVE_WORKTREE.lock().unwrap_or_else(|e| e.into_inner());
        slot.take()
    };

    let Some(state) = state else {
        return;
    };

    let _ = env::set_current_dir(&state.original_cwd);

    if state.keep {
        eprintln!(
            "\x1b[90m[worktree] kept at {}\x1b[0m",
            state.root_dir.display()
        );
        return;
    }

    remove_entries(&state.entries);
    if state.root_dir.exists() {
        let _ = std::fs::remove_dir_all(&state.root_dir);
    }

    eprintln!(
        "\x1b[90m[worktree] removed {}\x1b[0m",
        state.root_dir.display()
    );
}

fn add_worktree(repo_root: &Path, wt_path: &Path) -> Result<()> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["worktree", "add", "--detach"])
        .arg(wt_path)
        .arg("HEAD")
        .output()
        .context("Failed to run `git worktree add`")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!(
            "git worktree add failed in {}: {}",
            repo_root.display(),
            stderr.trim()
        );
    }

    Ok(())
}

fn remove_entries(entries: &[(PathBuf, PathBuf)]) {
    for (repo_root, wt_path) in entries {
        let _ = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .args(["worktree", "remove", "--force"])
            .arg(wt_path)
            .output();
    }
}
