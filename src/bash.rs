use anyhow::{Context, Result};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

/// Strips ANSI CSI (`\x1b[...m`) and OSC escape sequences from terminal output.
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek() {
                Some('[') => {
                    chars.next();
                    // Skip CSI sequence until final byte in 0x40..=0x7E
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    // Skip OSC sequence until BEL or ST (`\x1b\\`)
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub fn collapse_repeated_lines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev: Option<&str> = None;
    let mut repeat_count: usize = 0;

    let flush_repeats = |out: &mut String, count: &mut usize| {
        if *count > 0 {
            out.push_str(&format!("  [... repeated {} more time(s)]\n", *count));
            *count = 0;
        }
    };

    for line in input.lines() {
        if prev == Some(line) {
            repeat_count += 1;
        } else {
            flush_repeats(&mut out, &mut repeat_count);
            out.push_str(line);
            out.push('\n');
            prev = Some(line);
        }
    }
    flush_repeats(&mut out, &mut repeat_count);
    out
}

/// Strips ANSI codes, collapses consecutive duplicate lines, and keeps head+tail if long.
pub fn clean_and_truncate(raw: &str, head: usize, tail: usize) -> String {
    let cleaned = collapse_repeated_lines(&strip_ansi(raw));
    let lines: Vec<&str> = cleaned.lines().collect();

    if lines.len() <= head + tail {
        return cleaned;
    }

    let omitted = lines.len() - head - tail;
    let mut out = String::new();
    for line in &lines[..head] {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&format!("... [{omitted} lines omitted] ...\n"));
    for line in &lines[lines.len() - tail..] {
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Heuristic check for obviously read-only shell commands (used by `--confirm`).
pub fn is_read_only_command(cmd: &str) -> bool {
    if cmd.contains('>') || cmd.contains("&&") || cmd.contains("||") || cmd.contains(';') {
        return false;
    }
    let first = cmd.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "ls" | "cat" | "head" | "tail" | "wc" | "rg" | "grep" | "find" | "fd" | "pwd" | "which" | "tree"
    ) || (first == "git"
        && matches!(
            cmd.split_whitespace().nth(1).unwrap_or(""),
            "status" | "diff" | "log" | "show" | "branch" | "rev-parse"
        ))
}

pub async fn run_bash(command: &str, timeout_secs: u64) -> Result<(String, i32)> {
    let child = Command::new("bash")
        .arg("-c")
        .arg(command)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("Failed to spawn bash")?;

    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output())
        .await
        .map_err(|_| anyhow::anyhow!("Command timed out after {timeout_secs}s"))?
        .context("Failed waiting for bash command")?;

    let code = output.status.code().unwrap_or(-1);
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&stderr);
    }

    let cleaned = clean_and_truncate(&combined, 20, 60);
    Ok((cleaned, code))
}

#[cfg(test)]
mod tests {
    use super::{clean_and_truncate, collapse_repeated_lines, is_read_only_command, strip_ansi};

    #[test]
    fn strips_csi_and_osc_ansi_sequences() {
        let colored = "\x1b[32mPASS\x1b[0m \x1b[1;31mFAIL\x1b[0m";
        assert_eq!(strip_ansi(colored), "PASS FAIL");

        let osc_bel = "\x1b]0;Window Title\x07normal text";
        assert_eq!(strip_ansi(osc_bel), "normal text");

        let osc_st = "\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\";
        assert_eq!(strip_ansi(osc_st), "link");

        assert_eq!(strip_ansi("plain text 123"), "plain text 123");
    }

    #[test]
    fn clean_and_truncate_keeps_short_output_intact() {
        let raw = "\x1b[33mwarn\x1b[0m\nline2\nline3\n";
        assert_eq!(clean_and_truncate(raw, 2, 2), "warn\nline2\nline3\n");
    }

    #[test]
    fn clean_and_truncate_keeps_head_and_tail_with_omission_marker() {
        let raw: String = (1..=10)
            .map(|i| format!("\x1b[90mline {i}\x1b[0m\n"))
            .collect();

        let out = clean_and_truncate(&raw, 2, 3);
        assert_eq!(
            out,
            "line 1\nline 2\n... [5 lines omitted] ...\nline 8\nline 9\nline 10\n"
        );
    }

    #[test]
    fn collapses_consecutive_duplicate_lines() {
        let input = "warn: unused var\nwarn: unused var\nwarn: unused var\nok\nok\n";
        assert_eq!(
            collapse_repeated_lines(input),
            "warn: unused var\n  [... repeated 2 more time(s)]\nok\n  [... repeated 1 more time(s)]\n"
        );
    }

    #[test]
    fn preserves_non_consecutive_duplicate_lines() {
        let input = "a\nb\na\n";
        assert_eq!(collapse_repeated_lines(input), "a\nb\na\n");
    }

    #[test]
    fn clean_and_truncate_deduplicates_before_truncating() {
        let mut raw = String::from("header\n");
        for _ in 0..50 {
            raw.push_str("\x1b[33mwarning: spam\x1b[0m\n");
        }
        raw.push_str("footer\n");

        // After deduplication this is only 4 lines, so head=2, tail=2 keeps everything
        assert_eq!(
            clean_and_truncate(&raw, 2, 2),
            "header\nwarning: spam\n  [... repeated 49 more time(s)]\nfooter\n"
        );
    }

    #[test]
    fn read_only_heuristic() {
        assert!(is_read_only_command("git status"));
        assert!(is_read_only_command("rg foo src/"));
        assert!(!is_read_only_command("git push"));
        assert!(!is_read_only_command("ls > out.txt"));
        assert!(!is_read_only_command("rm -rf tmp"));
    }
}
