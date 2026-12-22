use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LifecycleState {
    Draft,
    Validating,
    Ready,
    Queued,
    GeneratingNotebook,
    WaitingForCompute,
    Running,
    Checkpointing,
    Evaluating,
    Completed,
    Failed,
    Cancelled,
}

impl LifecycleState {
    pub fn can_transition_to(self, next: LifecycleState, has_verified_artifact: bool) -> Result<(), &'static str> {
        if self == next {
            return Ok(());
        }
        let allowed = match self {
            LifecycleState::Draft => matches!(next, LifecycleState::Validating | LifecycleState::Cancelled),
            LifecycleState::Validating => matches!(next, LifecycleState::Ready | LifecycleState::Failed | LifecycleState::Cancelled),
            LifecycleState::Ready => matches!(next, LifecycleState::Queued | LifecycleState::GeneratingNotebook | LifecycleState::Cancelled),
            LifecycleState::Queued => matches!(next, LifecycleState::GeneratingNotebook | LifecycleState::WaitingForCompute | LifecycleState::Cancelled),
            LifecycleState::GeneratingNotebook => matches!(next, LifecycleState::WaitingForCompute | LifecycleState::Failed | LifecycleState::Cancelled),
            LifecycleState::WaitingForCompute => matches!(next, LifecycleState::Running | LifecycleState::Evaluating | LifecycleState::Failed | LifecycleState::Cancelled),
            LifecycleState::Running => matches!(next, LifecycleState::Checkpointing | LifecycleState::Evaluating | LifecycleState::Failed | LifecycleState::Cancelled),
            LifecycleState::Checkpointing => matches!(next, LifecycleState::Running | LifecycleState::Evaluating | LifecycleState::Failed | LifecycleState::Cancelled),
            LifecycleState::Evaluating => matches!(next, LifecycleState::Completed | LifecycleState::Failed | LifecycleState::Cancelled),
            LifecycleState::Completed => false,
            LifecycleState::Failed => matches!(next, LifecycleState::Draft | LifecycleState::Queued),
            LifecycleState::Cancelled => matches!(next, LifecycleState::Draft),
        };
        if !allowed {
            return Err("Invalid training job lifecycle transition.");
        }
        if next == LifecycleState::Completed && !has_verified_artifact {
            return Err("Cannot mark COMPLETED without a verified training artifact.");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_verified_artifact_before_completion() {
        assert!(LifecycleState::GeneratingNotebook
            .can_transition_to(LifecycleState::Completed, true)
            .is_err());
        assert!(LifecycleState::Evaluating
            .can_transition_to(LifecycleState::Completed, false)
            .is_err());
        assert!(LifecycleState::Evaluating
            .can_transition_to(LifecycleState::Completed, true)
            .is_ok());
    }
}
