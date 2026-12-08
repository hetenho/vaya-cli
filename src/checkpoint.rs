use anyhow::{Context, Result};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_INDEX_COUNTER: AtomicUsize = AtomicUsize::new(0);

pub struct Checkpoint {
    pub snapshots: Vec<(PathBuf, String)>,
    pub message_len: usize,
}

pub struct CheckpointStack {
    repo_roots: Vec<PathBuf>,
    stack: Vec<Checkpoint>,
}

/// Returns `[repo_root]` if `cwd` is inside a git repo; otherwise scans immediate
/// subdirectories of `cwd` (depth 1) for sibling git repos (including worktrees/submodules).
pub fn discover_repos(cwd: &Path) -> Vec<PathBuf> {
    if let Ok(root) = git_repo_root(cwd) {
        return vec![root];
    }

    let mut repos = Vec::new();
    let Ok(entries) = std::fs::read_dir(cwd) else {
        return repos;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.join(".git").exists() {
            repos.push(path);
        }
    }

    repos.sort();
    repos
}

fn git_repo_root(cwd: &Path) -> Result<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .context("Failed to run git rev-parse")?;

    if !out.status.success() {
        anyhow::bail!("not a git repository");
    }

    Ok(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
}

fn snapshot_tree(repo_root: &Path) -> Result<String> {
    let id = TMP_INDEX_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = env::temp_dir().join(format!(
        "vaya-idx-{}-{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_index);

    let add = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["add", "-A"])
        .output()
        .context("Failed to run git add -A")?;

    if !add.status.success() {
        let _ = std::fs::remove_file(&tmp_index);
        anyhow::bail!(
            "git add -A failed: {}",
            String::from_utf8_lossy(&add.stderr).trim()
        );
    }

    let write = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["write-tree"])
        .output()
        .context("Failed to run git write-tree")?;

    let _ = std::fs::remove_file(&tmp_index);

    if !write.status.success() {
        anyhow::bail!(
            "git write-tree failed: {}",
            String::from_utf8_lossy(&write.stderr).trim()
        );
    }

    Ok(String::from_utf8_lossy(&write.stdout).trim().to_string())
}

fn restore_tree(repo_root: &Path, tree_sha: &str) -> Result<()> {
    let reset = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["read-tree", "--reset", "-u", tree_sha])
        .output()
        .context("Failed to run git read-tree")?;

    if !reset.status.success() {
        anyhow::bail!(
            "git read-tree failed in {}: {}",
            repo_root.display(),
            String::from_utf8_lossy(&reset.stderr).trim()
        );
    }

    let clean = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["clean", "-fd"])
        .output()
        .context("Failed to run git clean")?;

    if !clean.status.success() {
        anyhow::bail!(
            "git clean failed in {}: {}",
            repo_root.display(),
            String::from_utf8_lossy(&clean.stderr).trim()
        );
    }

    Ok(())
}

impl CheckpointStack {
    pub fn new() -> Self {
        let repo_roots = env::current_dir()
            .map(|cwd| discover_repos(&cwd))
            .unwrap_or_default();
        Self {
            repo_roots,
            stack: Vec::new(),
        }
    }

    #[cfg(test)]
    fn for_repos(repo_roots: Vec<PathBuf>) -> Self {
        Self {
            repo_roots,
            stack: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.stack.clear();
    }

    /// Snapshots all discovered repos into Git tree objects without touching `.git/index` or `HEAD`.
    pub fn push(&mut self, message_len: usize) {
        if self.repo_roots.is_empty() {
            return;
        }

        let mut snapshots = Vec::with_capacity(self.repo_roots.len());
        for root in &self.repo_roots {
            match snapshot_tree(root) {
                Ok(tree_sha) => snapshots.push((root.clone(), tree_sha)),
                Err(err) => {
                    eprintln!(
                        "\x1b[33m[checkpoint skipped for {}: {err}]\x1b[0m",
                        root.display()
                    );
                }
            }
        }

        if !snapshots.is_empty() {
            self.stack.push(Checkpoint {
                snapshots,
                message_len,
            });
        }
    }

    /// Restores all snapshotted repos to the most recent checkpoint and returns `message_len`.
    pub fn pop_and_restore(&mut self) -> Result<Option<usize>> {
        if self.repo_roots.is_empty() {
            anyhow::bail!("No git repositories found — checkpoints are unavailable.");
        }

        let Some(cp) = self.stack.pop() else {
            return Ok(None);
        };

        for (root, tree_sha) in &cp.snapshots {
            restore_tree(root, tree_sha)?;
        }
        Ok(Some(cp.message_len))
    }
}

#[cfg(test)]
mod tests {
    use super::CheckpointStack;
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static REPO_COUNTER: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn discovers_and_restores_multiple_sibling_repos() {
        let id = REPO_COUNTER.fetch_add(1, Ordering::Relaxed);
        let parent = std::env::temp_dir().join(format!(
            "vaya-multi-test-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&parent);
        fs::create_dir_all(&parent).unwrap();

        let init_sibling = |name: &str, file: &str, content: &str| {
            let dir = parent.join(name);
            fs::create_dir_all(&dir).unwrap();
            for args in [
                &["init"][..],
                &["config", "user.email", "test@vaya.local"],
                &["config", "user.name", "Vaya Test"],
            ] {
                assert!(Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(args)
                    .output()
                    .unwrap()
                    .status
                    .success());
            }
            fs::write(dir.join(file), content).unwrap();
            assert!(Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(["add", "-A"])
                .output()
                .unwrap()
                .status
                .success());
            assert!(Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(["commit", "-m", "init"])
                .output()
                .unwrap()
                .status
                .success());
            dir
        };

        let repo_a = init_sibling("repo-a", "a.txt", "a-v1\n");
        let repo_b = init_sibling("repo-b", "b.txt", "b-v1\n");
        fs::create_dir_all(parent.join("not-a-repo")).unwrap();

        let discovered = super::discover_repos(&parent);
        assert_eq!(discovered, vec![repo_a.clone(), repo_b.clone()]);

        let mut cp = CheckpointStack::for_repos(discovered);
        cp.push(4);

        // Mutate both sibling repos in one turn
        fs::write(repo_a.join("a.txt"), "a-v2\n").unwrap();
        fs::write(repo_b.join("b.txt"), "b-v2\n").unwrap();
        fs::write(repo_b.join("new.txt"), "temp\n").unwrap();

        assert_eq!(cp.pop_and_restore().unwrap(), Some(4));
        assert_eq!(fs::read_to_string(repo_a.join("a.txt")).unwrap(), "a-v1\n");
        assert_eq!(fs::read_to_string(repo_b.join("b.txt")).unwrap(), "b-v1\n");
        assert!(!repo_b.join("new.txt").exists());

        let _ = fs::remove_dir_all(&parent);
    }
}
