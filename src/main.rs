mod api;
mod bash;
mod checkpoint;
mod context;
mod edit;
mod hooks;
mod worktree;

use anyhow::{Context, Result};
use api::{ContentBlock, LlmClient, Message, MessageRequest, Pricing, Provider, Role, SystemBlock};
use clap::Parser;
use std::io::{self, Write};
use std::path::Path;

const DEFAULT_SYSTEM_PROMPT: &str = "\
You are vaya, a minimal coding agent. Be maximally concise. \
Use `bash` and `edit` directly without narrating routine steps. \
Report only essential findings, diffs, or next actions.";

const MAX_REVIEW_DIFF_BYTES: usize = 64 * 1024;

const REVIEW_SYSTEM_PROMPT: &str = "\
You are a strict code reviewer. Review the git diff for real bugs, logic errors, \
regressions, and security issues only. Ignore formatting and style nits. \
Format each finding as: `[P0|P1|P2] <file>:<line> — <concise issue and fix>`. \
Be maximally terse. If there are no real issues, output only: `LGTM`.";

const REVIEW_DIFF_EXCLUDES: &[&str] = &[
    ":(exclude)Cargo.lock",
    ":(exclude)package-lock.json",
    ":(exclude)pnpm-lock.yaml",
    ":(exclude)yarn.lock",
    ":(exclude)poetry.lock",
    ":(exclude)uv.lock",
];

#[derive(Parser, Debug)]
#[command(name = "vaya", about = "Minimal, token-efficient coding agent harness")]
struct Cli {
    /// Optional one-shot prompt (if omitted, starts interactive REPL)
    prompt: Option<String>,

    /// Primary model name
    #[arg(short, long, env = "VAYA_MODEL", default_value = "claude-sonnet-4-5")]
    model: String,

    /// Cheaper/faster model for /compact (defaults to --model)
    #[arg(long, env = "VAYA_FAST_MODEL")]
    fast_model: Option<String>,

    /// Dedicated model for /review (defaults to --model)
    #[arg(long, env = "VAYA_REVIEW_MODEL")]
    review_model: Option<String>,

    /// API provider: anthropic or openai
    #[arg(long, env = "VAYA_PROVIDER", default_value = "anthropic")]
    provider: String,

    /// Custom API base URL (useful for local OpenAI-compatible servers)
    #[arg(long, env = "VAYA_BASE_URL")]
    base_url: Option<String>,

    /// API key (falls back to ANTHROPIC_API_KEY or OPENAI_API_KEY)
    #[arg(long, env = "VAYA_API_KEY")]
    api_key: Option<String>,

    /// Prompt before executing mutating bash commands or file edits
    #[arg(long)]
    confirm: bool,

    /// Run inside temporary detached git worktree(s)
    #[arg(long)]
    worktree: bool,

    /// Keep temporary worktree(s) on exit (use with --worktree)
    #[arg(long)]
    keep_worktree: bool,

    /// Run a fresh-context code review on git diff (optional ref/range) and exit
    #[arg(long, num_args = 0..=1, default_missing_value = "")]
    review: Option<String>,

    /// Maximum agent tool-loop steps per user turn
    #[arg(long, default_value_t = 25)]
    max_turns: usize,
}

struct AgentConfig {
    client: LlmClient,
    model: String,
    fast_model: String,
    review_model: String,
    pricing: Pricing,
    system_prompt: String,
    confirm: bool,
    pre_push_hook: hooks::PrePushMode,
    max_turns: usize,
}

fn messages_with_cache_breakpoint(messages: &[Message]) -> Vec<Message> {
    let mut out = messages.to_vec();

    for msg in &mut out {
        for block in &mut msg.content {
            match block {
                ContentBlock::Text { cache_control, .. }
                | ContentBlock::ToolUse { cache_control, .. }
                | ContentBlock::ToolResult { cache_control, .. } => {
                    *cache_control = None;
                }
            }
        }
    }

    if let Some(last_user) = out.iter_mut().rev().find(|m| matches!(m.role, Role::User)) {
        if let Some(last_block) = last_user.content.last_mut() {
            match last_block {
                ContentBlock::Text { cache_control, .. }
                | ContentBlock::ToolResult { cache_control, .. } => {
                    *cache_control = Some(api::CacheControl::ephemeral());
                }
                ContentBlock::ToolUse { .. } => {}
            }
        }
    }

    out
}

fn git_diff_repo(repo_root: &Path, target: &str) -> Result<String> {
    let mut cmd = std::process::Command::new("git");
    cmd.arg("-C").arg(repo_root).args(["diff", "-U1"]);
    if target.is_empty() {
        cmd.arg("HEAD");
    } else {
        cmd.args(target.split_whitespace());
    }
    cmd.arg("--").arg(".").args(REVIEW_DIFF_EXCLUDES);

    let out = cmd.output().context("Failed to run `git diff`")?;
    if !out.status.success() {
        if target.is_empty() {
            let fallback = std::process::Command::new("git")
                .arg("-C")
                .arg(repo_root)
                .args(["diff", "-U1", "--", "."])
                .args(REVIEW_DIFF_EXCLUDES)
                .output()
                .context("Failed to run `git diff`")?;
            if fallback.status.success() {
                return Ok(String::from_utf8_lossy(&fallback.stdout).into_owned());
            }
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        anyhow::bail!(
            "git diff failed in {}: {}",
            repo_root.display(),
            stderr.trim()
        );
    }

    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn collect_review_diff(target: &str) -> Result<String> {
    let cwd = std::env::current_dir().context("Failed to read current directory")?;
    let repos = checkpoint::discover_repos(&cwd);
    if repos.is_empty() {
        anyhow::bail!("No git repositories found in current directory.");
    }

    let multi = repos.len() > 1;
    let mut combined = String::new();

    for repo in &repos {
        let diff = git_diff_repo(repo, target)?;
        if diff.trim().is_empty() {
            continue;
        }
        if multi {
            let name = repo
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| repo.display().to_string());
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(&format!("=== {name} ===\n"));
        }
        combined.push_str(&diff);
    }

    if combined.len() > MAX_REVIEW_DIFF_BYTES {
        let mut end = MAX_REVIEW_DIFF_BYTES;
        while !combined.is_char_boundary(end) {
            end -= 1;
        }
        combined.truncate(end);
        combined.push_str("\n\n... [diff truncated]\n");
    }

    Ok(combined)
}

async fn run_review(cfg: &AgentConfig, target: &str) -> Result<(String, api::Usage)> {
    let diff = collect_review_diff(target)?;
    if diff.trim().is_empty() {
        eprintln!("\x1b[90m[review] no changes to review\x1b[0m");
        return Ok(("LGTM".to_string(), api::Usage::default()));
    }

    let scope = if target.is_empty() { "HEAD" } else { target };
    eprintln!(
        "\x1b[90m[review] diff {scope} ({} bytes, model={}, fresh context)\x1b[0m",
        diff.len(),
        cfg.review_model
    );

    let req = MessageRequest {
        model: cfg.review_model.clone(),
        max_tokens: 1024,
        system: vec![SystemBlock::cached(REVIEW_SYSTEM_PROMPT.to_string())],
        messages: vec![Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: diff,
                cache_control: None,
            }],
        }],
        tools: Vec::new(),
        stream: true,
    };

    let mut review_text = String::new();
    let resp = cfg
        .client
        .stream_message(&req, |chunk| {
            review_text.push_str(chunk);
            print!("{chunk}");
            let _ = io::stdout().flush();
        })
        .await?;

    println!();
    Ok((review_text, resp.usage))
}

async fn run_pre_push_hook(cfg: &AgentConfig, total_cost_usd: &mut f64) -> bool {
    let should_review = match cfg.pre_push_hook {
        hooks::PrePushMode::Off => return true,
        hooks::PrePushMode::Auto => true,
        hooks::PrePushMode::Ask => {
            let reply = hooks::prompt_tty(
                "[hook: pre-push] Run /review before git push? [y/N/abort]: ",
            )
            .await
            .unwrap_or_default();

            match reply.to_ascii_lowercase().as_str() {
                "y" | "yes" => true,
                "a" | "abort" => return false,
                _ => return true,
            }
        }
    };

    if should_review {
        match run_review(cfg, "").await {
            Ok((text, usage)) => {
                let cost = Pricing::for_model(&cfg.review_model).cost_usd(&usage);
                *total_cost_usd += cost;

                if text.trim().eq_ignore_ascii_case("lgtm") {
                    eprintln!("\x1b[90m[hook: pre-push] LGTM — proceeding with push\x1b[0m");
                    return true;
                }

                let reply = hooks::prompt_tty(
                    "[hook: pre-push] Review reported findings. Continue with git push? [y/N]: ",
                )
                .await
                .unwrap_or_default();

                matches!(reply.to_ascii_lowercase().as_str(), "y" | "yes")
            }
            Err(err) => {
                eprintln!("\x1b[31m[hook: pre-push review error] {err}\x1b[0m");
                let reply = hooks::prompt_tty(
                    "[hook: pre-push] Review failed. Continue with git push anyway? [y/N]: ",
                )
                .await
                .unwrap_or_default();

                matches!(reply.to_ascii_lowercase().as_str(), "y" | "yes")
            }
        }
    } else {
        true
    }
}

async fn run_compact(
    cfg: &AgentConfig,
    messages: &mut Vec<Message>,
    total_cost_usd: &mut f64,
) -> Result<()> {
    if messages.is_empty() {
        eprintln!("\x1b[90m[compact] conversation is empty\x1b[0m");
        return Ok(());
    }

    context::prune_old_tool_history(messages, 4);

    let mut transcript = String::new();
    for m in messages.iter() {
        let role = match m.role {
            Role::User => "USER",
            Role::Assistant => "ASSISTANT",
        };
        for block in &m.content {
            match block {
                ContentBlock::Text { text, .. } => {
                    transcript.push_str(&format!("{role}: {text}\n"));
                }
                ContentBlock::ToolUse { name, input, .. } => {
                    transcript.push_str(&format!("{role} [tool:{name}]: {input}\n"));
                }
                ContentBlock::ToolResult { content, .. } => {
                    transcript.push_str(&format!("TOOL_RESULT: {content}\n"));
                }
            }
        }
    }

    let req = MessageRequest {
        model: cfg.fast_model.clone(),
        max_tokens: 1024,
        system: vec![SystemBlock::cached(
            "Summarize this coding session concisely: files touched, decisions made, current state, and open tasks. Be terse."
                .to_string(),
        )],
        messages: vec![Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: transcript,
                cache_control: None,
            }],
        }],
        tools: Vec::new(),
        stream: true,
    };

    eprintln!("\x1b[90m[compact] summarizing with {}...\x1b[0m", cfg.fast_model);
    let mut summary = String::new();
    let resp = cfg
        .client
        .stream_message(&req, |chunk| {
            summary.push_str(chunk);
        })
        .await?;

    let cost = Pricing::for_model(&cfg.fast_model).cost_usd(&resp.usage);
    *total_cost_usd += cost;

    messages.clear();
    messages.push(Message {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: format!("[Compacted session summary]\n{}", summary.trim()),
            cache_control: None,
        }],
    });
    messages.push(Message {
        role: Role::Assistant,
        content: vec![ContentBlock::Text {
            text: "Understood. Ready to continue.".to_string(),
            cache_control: None,
        }],
    });

    eprintln!(
        "\x1b[90m[compact] done (in={} out={} ${:.4})\x1b[0m",
        resp.usage.input_tokens, resp.usage.output_tokens, cost
    );
    Ok(())
}

async fn run_agent_turn(
    cfg: &AgentConfig,
    messages: &mut Vec<Message>,
    total_cost_usd: &mut f64,
) -> Result<()> {
    let tools = api::minimal_tools();

    for _step in 0..cfg.max_turns {
        if messages.len() >= 12 && messages.len() % 12 == 0 {
            let n = context::prune_old_tool_history(messages, 6);
            if n > 0 {
                eprintln!("\x1b[90m[prune] compacted {n} old tool block(s)\x1b[0m");
            }
        }

        let req = MessageRequest {
            model: cfg.model.clone(),
            max_tokens: 4096,
            system: vec![SystemBlock::cached(cfg.system_prompt.clone())],
            messages: messages_with_cache_breakpoint(messages),
            tools: tools.clone(),
            stream: true,
        };

        let mut printed_any = false;
        let resp = cfg
            .client
            .stream_message(&req, |chunk| {
                printed_any = true;
                print!("{chunk}");
                let _ = io::stdout().flush();
            })
            .await?;

        if printed_any {
            println!();
        }

        let cost = cfg.pricing.cost_usd(&resp.usage);
        *total_cost_usd += cost;
        eprintln!(
            "\x1b[90m[usage] in={} out={} cache_r={} (${:.4} | total ${:.4})\x1b[0m",
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            resp.usage.cache_read_input_tokens,
            cost,
            *total_cost_usd
        );

        let tool_uses: Vec<(String, String, serde_json::Value)> = resp
            .content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => Some((id.clone(), name.clone(), input.clone())),
                _ => None,
            })
            .collect();

        messages.push(Message {
            role: Role::Assistant,
            content: resp.content,
        });

        if tool_uses.is_empty() {
            return Ok(());
        }

        let mut tool_results = Vec::with_capacity(tool_uses.len());
        for (id, name, input) in tool_uses {
            match name.as_str() {
                "bash" => {
                    let cmd = input["command"].as_str().unwrap_or("");
                    eprintln!("\x1b[36m$ {cmd}\x1b[0m");

                    if cfg.confirm && !bash::is_read_only_command(cmd) {
                        let reply = hooks::prompt_tty("[confirm] Run bash command? [y/N]: ")
                            .await
                            .unwrap_or_default();
                        if !matches!(reply.to_ascii_lowercase().as_str(), "y" | "yes") {
                            tool_results.push(ContentBlock::ToolResult {
                                tool_use_id: id,
                                content: "User declined to run bash command.".to_string(),
                                is_error: Some(true),
                                cache_control: None,
                            });
                            continue;
                        }
                    }

                    if hooks::contains_git_push(cmd)
                        && !run_pre_push_hook(cfg, total_cost_usd).await
                    {
                        eprintln!("\x1b[33m[hook: pre-push] aborted\x1b[0m");
                        tool_results.push(ContentBlock::ToolResult {
                            tool_use_id: id,
                            content: "User aborted git push via pre-push hook.".to_string(),
                            is_error: Some(true),
                            cache_control: None,
                        });
                        continue;
                    }

                    match bash::run_bash(cmd, 120).await {
                        Ok((out, code)) => {
                            let body = if out.trim().is_empty() {
                                format!("[exit {code}]")
                            } else {
                                format!("{out}\n[exit {code}]")
                            };
                            tool_results.push(ContentBlock::ToolResult {
                                tool_use_id: id,
                                content: body,
                                is_error: if code == 0 { None } else { Some(true) },
                                cache_control: None,
                            });
                        }
                        Err(err) => {
                            tool_results.push(ContentBlock::ToolResult {
                                tool_use_id: id,
                                content: format!("Error: {err}"),
                                is_error: Some(true),
                                cache_control: None,
                            });
                        }
                    }
                }
                "edit" => {
                    let path = input["path"].as_str().unwrap_or("");
                    let old_str = input["old_str"].as_str().unwrap_or("");
                    let new_str = input["new_str"].as_str().unwrap_or("");
                    eprintln!("\x1b[36m[edit] {path}\x1b[0m");

                    if cfg.confirm {
                        let reply = hooks::prompt_tty(&format!("[confirm] Edit {path}? [y/N]: "))
                            .await
                            .unwrap_or_default();
                        if !matches!(reply.to_ascii_lowercase().as_str(), "y" | "yes") {
                            tool_results.push(ContentBlock::ToolResult {
                                tool_use_id: id,
                                content: "User declined file edit.".to_string(),
                                is_error: Some(true),
                                cache_control: None,
                            });
                            continue;
                        }
                    }

                    match edit::run_edit(path, old_str, new_str) {
                        Ok(msg) => tool_results.push(ContentBlock::ToolResult {
                            tool_use_id: id,
                            content: msg,
                            is_error: None,
                            cache_control: None,
                        }),
                        Err(err) => tool_results.push(ContentBlock::ToolResult {
                            tool_use_id: id,
                            content: format!("Error: {err}"),
                            is_error: Some(true),
                            cache_control: None,
                        }),
                    }
                }
                other => {
                    tool_results.push(ContentBlock::ToolResult {
                        tool_use_id: id,
                        content: format!("Unknown tool `{other}`"),
                        is_error: Some(true),
                        cache_control: None,
                    });
                }
            }
        }

        messages.push(Message {
            role: Role::User,
            content: tool_results,
        });
    }

    eprintln!("\x1b[33m[vaya] reached max_turns ({})\x1b[0m", cfg.max_turns);
    Ok(())
}

fn print_help() {
    eprintln!(
        "\x1b[90mCommands:
  /review [ref]                     Fresh-context git diff review
  /hook [pre-push [ask|auto|off]]   Agent-side pre-push review hook
  /hook install [ask|auto]          Install .git/hooks/pre-push shim
  /hook uninstall                   Remove vaya .git/hooks/pre-push shim
  /undo                             Restore repo(s) and history to last turn
  /compact                          Summarize history using fast model
  /confirm [on|off]                 Toggle confirmation prompts
  /model <name>                     Switch primary model
  /clear                            Reset conversation
  /exit                             Quit\x1b[0m"
    );
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            worktree::cleanup_worktree();
            std::process::exit(130);
        }
    });

    let _wt_guard = if cli.worktree {
        Some(worktree::WorktreeGuard::enter(cli.keep_worktree)?)
    } else {
        None
    };

    let provider = Provider::parse(&cli.provider)?;
    let api_key = cli
        .api_key
        .clone()
        .or_else(|| match provider {
            Provider::Anthropic => std::env::var("ANTHROPIC_API_KEY").ok(),
            Provider::OpenAi => std::env::var("OPENAI_API_KEY").ok(),
        })
        .unwrap_or_default();

    if provider == Provider::Anthropic && api_key.is_empty() {
        anyhow::bail!("Missing API key: set ANTHROPIC_API_KEY or pass --api-key");
    }

    let cwd = std::env::current_dir().context("Failed to read current directory")?;
    let mut system_prompt = DEFAULT_SYSTEM_PROMPT.to_string();
    if let Some(agents) = context::load_agents_md(&cwd) {
        system_prompt.push_str("\n\n# AGENTS.md\n");
        system_prompt.push_str(&agents);
    }

    let fast_model = cli.fast_model.clone().unwrap_or_else(|| cli.model.clone());
    let review_model = cli.review_model.clone().unwrap_or_else(|| cli.model.clone());

    let mut cfg = AgentConfig {
        client: LlmClient::new(provider, cli.base_url.clone(), api_key),
        pricing: Pricing::for_model(&cli.model),
        model: cli.model.clone(),
        fast_model,
        review_model,
        system_prompt,
        confirm: cli.confirm,
        pre_push_hook: hooks::PrePushMode::Off,
        max_turns: cli.max_turns,
    };

    if let Some(ref target) = cli.review {
        let (text, usage) = run_review(&cfg, target).await?;
        let cost = Pricing::for_model(&cfg.review_model).cost_usd(&usage);
        if usage.input_tokens > 0 || usage.output_tokens > 0 {
            eprintln!(
                "\x1b[90m[review] in={} out={} (${:.4})\x1b[0m",
                usage.input_tokens, usage.output_tokens, cost
            );
        }
        if !text.trim().eq_ignore_ascii_case("lgtm") {
            std::process::exit(1);
        }
        return Ok(());
    }

    let mut messages: Vec<Message> = Vec::new();
    let mut checkpoints = checkpoint::CheckpointStack::new();
    let mut total_cost_usd = 0.0_f64;

    if let Some(prompt) = cli.prompt {
        checkpoints.push(messages.len());
        messages.push(Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: prompt,
                cache_control: None,
            }],
        });
        run_agent_turn(&cfg, &mut messages, &mut total_cost_usd).await?;
        return Ok(());
    }

    eprintln!(
        "\x1b[90mvaya ({}) — /help for commands, /exit to quit\x1b[0m",
        cfg.model
    );

    let stdin = io::stdin();
    let mut input = String::new();

    loop {
        eprint!("\x1b[1mvaya>\x1b[0m ");
        let _ = io::stderr().flush();
        input.clear();
        if stdin.read_line(&mut input)? == 0 {
            break;
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        if matches!(trimmed, "/exit" | "/quit") {
            break;
        }
        if trimmed == "/help" {
            print_help();
            continue;
        }
        if trimmed == "/clear" {
            messages.clear();
            checkpoints.clear();
            eprintln!("\x1b[90m[cleared]\x1b[0m");
            continue;
        }
        if trimmed == "/undo" {
            match checkpoints.pop_and_restore() {
                Ok(Some(len)) => {
                    messages.truncate(len);
                    eprintln!("\x1b[90m[undo] restored working tree and history\x1b[0m");
                }
                Ok(None) => eprintln!("\x1b[90m[undo] nothing to undo\x1b[0m"),
                Err(err) => eprintln!("\x1b[31m[undo error] {err}\x1b[0m"),
            }
            continue;
        }
        if trimmed == "/compact" {
            if let Err(err) = run_compact(&cfg, &mut messages, &mut total_cost_usd).await {
                eprintln!("\x1b[31m[compact error] {err}\x1b[0m");
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/confirm") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                match rest.trim() {
                    "" => cfg.confirm = !cfg.confirm,
                    "on" | "true" | "1" => cfg.confirm = true,
                    "off" | "false" | "0" => cfg.confirm = false,
                    _ => eprintln!("\x1b[90mUsage: /confirm [on|off]\x1b[0m"),
                }
                eprintln!("\x1b[90m[confirm] {}\x1b[0m", if cfg.confirm { "on" } else { "off" });
                continue;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("/model") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                let m = rest.trim();
                if m.is_empty() {
                    eprintln!(
                        "\x1b[90m[model] primary={} fast={} review={}\x1b[0m",
                        cfg.model, cfg.fast_model, cfg.review_model
                    );
                } else {
                    cfg.model = m.to_string();
                    cfg.pricing = Pricing::for_model(&cfg.model);
                    eprintln!("\x1b[90m[model] switched to {}\x1b[0m", cfg.model);
                }
                continue;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("/review") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                match run_review(&cfg, rest.trim()).await {
                    Ok((_text, usage)) => {
                        let cost = Pricing::for_model(&cfg.review_model).cost_usd(&usage);
                        total_cost_usd += cost;
                        if usage.input_tokens > 0 || usage.output_tokens > 0 {
                            eprintln!(
                                "\x1b[90m[review] in={} out={} (${:.4})\x1b[0m",
                                usage.input_tokens, usage.output_tokens, cost
                            );
                        }
                    }
                    Err(err) => {
                        eprintln!("\x1b[31m[review error] {err}\x1b[0m");
                    }
                }
                continue;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("/hook") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                match parts.as_slice() {
                    [] | ["pre-push"] => {
                        eprintln!("\x1b[90m[hook] pre-push: {}\x1b[0m", cfg.pre_push_hook);
                    }
                    ["pre-push", mode] => match hooks::PrePushMode::parse(mode) {
                        Some(m) => {
                            cfg.pre_push_hook = m;
                            eprintln!("\x1b[90m[hook] pre-push: {}\x1b[0m", cfg.pre_push_hook);
                        }
                        None => {
                            eprintln!("\x1b[90mUsage: /hook pre-push [ask|auto|off]\x1b[0m");
                        }
                    },
                    ["install"] | ["install", "ask"] => {
                        let cwd = std::env::current_dir()?;
                        match hooks::install_pre_push_hooks(&cwd, hooks::PrePushMode::Ask) {
                            Ok(paths) => {
                                for p in paths {
                                    eprintln!("\x1b[90m[hook] installed (ask): {}\x1b[0m", p.display());
                                }
                            }
                            Err(err) => eprintln!("\x1b[31m[hook error] {err}\x1b[0m"),
                        }
                    }
                    ["install", "auto"] => {
                        let cwd = std::env::current_dir()?;
                        match hooks::install_pre_push_hooks(&cwd, hooks::PrePushMode::Auto) {
                            Ok(paths) => {
                                for p in paths {
                                    eprintln!("\x1b[90m[hook] installed (auto): {}\x1b[0m", p.display());
                                }
                            }
                            Err(err) => eprintln!("\x1b[31m[hook error] {err}\x1b[0m"),
                        }
                    }
                    ["uninstall"] => {
                        let cwd = std::env::current_dir()?;
                        match hooks::uninstall_pre_push_hooks(&cwd) {
                            Ok(paths) if paths.is_empty() => {
                                eprintln!("\x1b[90m[hook] no vaya pre-push hooks found\x1b[0m");
                            }
                            Ok(paths) => {
                                for p in paths {
                                    eprintln!("\x1b[90m[hook] removed: {}\x1b[0m", p.display());
                                }
                            }
                            Err(err) => eprintln!("\x1b[31m[hook error] {err}\x1b[0m"),
                        }
                    }
                    _ => {
                        eprintln!(
                            "\x1b[90mUsage: /hook [pre-push [ask|auto|off] | install [ask|auto] | uninstall]\x1b[0m"
                        );
                    }
                }
                continue;
            }
        }

        checkpoints.push(messages.len());
        messages.push(Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: trimmed.to_string(),
                cache_control: None,
            }],
        });

        if let Err(err) = run_agent_turn(&cfg, &mut messages, &mut total_cost_usd).await {
            eprintln!("\x1b[31m[error] {err}\x1b[0m");
        }
    }

    Ok(())
}
