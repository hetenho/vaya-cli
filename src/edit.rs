use anyhow::{Context, Result};
use std::fs;
use std::path::Path;

pub fn run_edit(path: &str, old_str: &str, new_str: &str) -> Result<String> {
    let target = Path::new(path);

    if old_str.is_empty() {
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("Failed to create directory {}", parent.display()))?;
            }
        }
        fs::write(target, new_str)
            .with_context(|| format!("Failed to write {}", target.display()))?;
        return Ok(format!("Created {} ({} bytes)", path, new_str.len()));
    }

    let content = fs::read_to_string(target)
        .with_context(|| format!("Failed to read {}", target.display()))?;

    let count = content.matches(old_str).count();
    if count == 0 {
        anyhow::bail!("old_str not found in {path}");
    }
    if count > 1 {
        anyhow::bail!("old_str matched {count} times in {path}; provide more surrounding context");
    }

    let updated = content.replacen(old_str, new_str, 1);
    fs::write(target, &updated)
        .with_context(|| format!("Failed to write {}", target.display()))?;

    Ok(format!("Updated {path}"))
}

#[cfg(test)]
mod tests {
    use super::run_edit;
    use std::fs;

    #[test]
    fn creates_and_updates_file_uniquely() {
        let dir = std::env::temp_dir().join(format!("vaya-edit-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let file = dir.join("nested/demo.txt");
        let path_str = file.to_str().unwrap();

        assert!(run_edit(path_str, "", "alpha\nbeta\n").is_ok());
        assert_eq!(fs::read_to_string(&file).unwrap(), "alpha\nbeta\n");

        assert!(run_edit(path_str, "beta", "gamma").is_ok());
        assert_eq!(fs::read_to_string(&file).unwrap(), "alpha\ngamma\n");

        assert!(run_edit(path_str, "missing", "x").is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
