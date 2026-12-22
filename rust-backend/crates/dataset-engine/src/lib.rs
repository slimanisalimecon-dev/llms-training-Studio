use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub row_count: usize,
    pub duplicate_count: usize,
    pub invalid_lines: usize,
    pub missing_fields: usize,
    pub estimated_tokens: usize,
    pub valid: bool,
    pub notes: Vec<String>,
}

/// Validates JSONL instruction, chat, or preference pair datasets before Unsloth training.
pub fn validate_jsonl(raw: &str) -> ValidationSummary {
    let mut seen = HashSet::new();
    let mut row_count = 0usize;
    let mut duplicate_count = 0usize;
    let mut invalid_lines = 0usize;
    let mut missing_fields = 0usize;
    let mut notes = Vec::new();

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(val) => {
                let normalized = serde_json::to_string(&val).unwrap_or_default();
                if !seen.insert(normalized) {
                    duplicate_count += 1;
                }
                match val.as_object() {
                    Some(map) => {
                        let has_alpaca = map.contains_key("instruction") && map.contains_key("output");
                        let has_chat = map.contains_key("messages");
                        let has_dpo = map.contains_key("prompt")
                            && map.contains_key("chosen")
                            && map.contains_key("rejected");
                        let has_text = map.contains_key("text");
                        if !(has_alpaca || has_chat || has_dpo || has_text) {
                            missing_fields += 1;
                            notes.push(format!(
                                "Line {} missing expected keys (instruction/output, messages, prompt/chosen/rejected, or text)",
                                idx + 1
                            ));
                        }
                        row_count += 1;
                    }
                    None => {
                        invalid_lines += 1;
                        notes.push(format!("Line {} is not a JSON object", idx + 1));
                    }
                }
            }
            Err(err) => {
                invalid_lines += 1;
                notes.push(format!("Line {} invalid JSON: {}", idx + 1, err));
            }
        }
    }

    let estimated_tokens = raw.len() / 4;
    let valid = row_count > 0 && invalid_lines == 0 && missing_fields == 0;
    if valid && notes.is_empty() {
        notes.push("All JSONL records validated cleanly for Unsloth training.".to_string());
    }

    ValidationSummary {
        row_count,
        duplicate_count,
        invalid_lines,
        missing_fields,
        estimated_tokens,
        valid,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_clean_alpaca_jsonl() {
        let input = r#"{"instruction":"Define GDP","input":"","output":"Total value of final goods and services."}
{"instruction":"Define CPI","input":"","output":"Consumer Price Index measuring inflation."}"#;
        let summary = validate_jsonl(input);
        assert!(summary.valid);
        assert_eq!(summary.row_count, 2);
        assert_eq!(summary.duplicate_count, 0);
        assert_eq!(summary.invalid_lines, 0);
    }

    #[test]
    fn flags_malformed_and_duplicate_rows() {
        let input = r#"{"instruction":"A","output":"B"}
{"instruction":"A","output":"B"}
{not valid json}
{"foo":"bar"}"#;
        let summary = validate_jsonl(input);
        assert!(!summary.valid);
        assert_eq!(summary.row_count, 3);
        assert_eq!(summary.duplicate_count, 1);
        assert_eq!(summary.invalid_lines, 1);
        assert_eq!(summary.missing_fields, 1);
    }
}
