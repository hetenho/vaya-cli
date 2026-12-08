use crate::api::{ContentBlock, Message};
use std::path::Path;

pub fn load_agents_md(cwd: &Path) -> Option<String> {
    let path = cwd.join("AGENTS.md");
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Collapses `ToolResult` bodies and `edit` `old_str`/`new_str` payloads older than
/// `keep_recent_msgs` into 1-line stubs. Returns the number of blocks pruned.
pub fn prune_old_tool_history(messages: &mut [Message], keep_recent_msgs: usize) -> usize {
    if messages.len() <= keep_recent_msgs {
        return 0;
    }

    let cutoff = messages.len() - keep_recent_msgs;
    let mut pruned = 0;

    for msg in &mut messages[..cutoff] {
        for block in &mut msg.content {
            match block {
                ContentBlock::ToolResult { content, .. } => {
                    if content.len() > 200 && !content.starts_with("[pruned:") {
                        let lines = content.lines().count();
                        let bytes = content.len();
                        *content = format!("[pruned: {lines} lines, {bytes} bytes]");
                        pruned += 1;
                    }
                }
                ContentBlock::ToolUse { name, input, .. } if name == "edit" => {
                    if let Some(obj) = input.as_object_mut() {
                        let mut changed = false;
                        for key in ["old_str", "new_str"] {
                            if let Some(val) = obj.get(key).and_then(|v| v.as_str()) {
                                if val.len() > 120 {
                                    obj.insert(
                                        key.to_string(),
                                        serde_json::Value::String(format!(
                                            "[pruned: {} bytes]",
                                            val.len()
                                        )),
                                    );
                                    changed = true;
                                }
                            }
                        }
                        if changed {
                            pruned += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pruned
}

#[cfg(test)]
mod tests {
    use super::prune_old_tool_history;
    use crate::api::{ContentBlock, Message, Role};
    use serde_json::json;

    fn text_msg(role: Role, text: &str) -> Message {
        Message {
            role,
            content: vec![ContentBlock::Text {
                text: text.to_string(),
                cache_control: None,
            }],
        }
    }

    #[test]
    fn prunes_old_tool_results_and_edit_payloads_while_keeping_recent() {
        let big_output = "x".repeat(250);
        let big_code = "let v = 1;\n".repeat(20);

        let mut messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "call_1".to_string(),
                    name: "edit".to_string(),
                    input: json!({
                        "path": "src/main.rs",
                        "old_str": big_code,
                        "new_str": "short"
                    }),
                    cache_control: None,
                }],
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::ToolResult {
                        tool_use_id: "call_1".to_string(),
                        content: big_output.clone(),
                        is_error: None,
                        cache_control: None,
                    },
                    ContentBlock::ToolResult {
                        tool_use_id: "call_2".to_string(),
                        content: "ok".to_string(),
                        is_error: None,
                        cache_control: None,
                    },
                ],
            },
            text_msg(Role::Assistant, "Done."),
            Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "call_3".to_string(),
                    content: big_output.clone(),
                    is_error: None,
                    cache_control: None,
                }],
            },
        ];

        let pruned = prune_old_tool_history(&mut messages, 2);
        assert_eq!(pruned, 2);

        if let ContentBlock::ToolUse { input, .. } = &messages[0].content[0] {
            assert!(input["old_str"].as_str().unwrap().starts_with("[pruned:"));
            assert_eq!(input["new_str"], "short");
            assert_eq!(input["path"], "src/main.rs");
        } else {
            panic!("expected ToolUse");
        }

        if let ContentBlock::ToolResult { content, .. } = &messages[1].content[0] {
            assert!(content.starts_with("[pruned: 1 lines, 250 bytes]"));
        } else {
            panic!("expected ToolResult");
        }
        if let ContentBlock::ToolResult { content, .. } = &messages[1].content[1] {
            assert_eq!(content, "ok");
        } else {
            panic!("expected ToolResult");
        }

        if let ContentBlock::ToolResult { content, .. } = &messages[3].content[0] {
            assert_eq!(content, &big_output);
        } else {
            panic!("expected ToolResult");
        }

        assert_eq!(prune_old_tool_history(&mut messages, 2), 0);
    }

    #[test]
    fn noop_when_history_shorter_than_keep_window() {
        let mut messages = vec![text_msg(Role::User, "hello")];
        assert_eq!(prune_old_tool_history(&mut messages, 4), 0);
    }
}
