use crate::*;
use std::collections::{HashMap, HashSet};

/// Function arguments retain their JSON wire encoding until checked by the text codec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}
/// Assistant-only fields are carried by the role that owns them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant {
        thinking: Option<String>,
        tool_calls: Vec<FunctionCall>,
    },
    Tool {
        tool_call_id: String,
    },
}
/// One text message in chronological order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn {
    pub role: Role,
    pub content: String,
}

/// Resolve each tool reply once and reject reused call IDs across the entire history.
pub fn replies(turns: &[ChatTurn]) -> Result<HashMap<String, String>, CoreError> {
    let mut used = HashSet::new();
    let mut names = HashMap::new();
    for turn in turns {
        match &turn.role {
            Role::Assistant { tool_calls, .. } => {
                if tool_calls.len() > limits::HTTP_TOOL_COUNT_MAX as usize {
                    return Err(CoreError::InvalidChat);
                }
                for call in tool_calls {
                    if call.id.trim().is_empty()
                        || call.name.trim().is_empty()
                        || names.insert(call.id.clone(), call.name.clone()).is_some()
                    {
                        return Err(CoreError::InvalidChat);
                    }
                }
            }
            Role::Tool { tool_call_id } => {
                if !names.contains_key(tool_call_id) || !used.insert(tool_call_id) {
                    return Err(CoreError::InvalidChat);
                }
            }
            Role::User | Role::System => {}
        }
    }
    assert!(used.len() <= names.len());
    assert!(used.len() <= turns.len());
    Ok(names)
}
/// Stable, redacted error retained until reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrorEnvelope {
    pub code: &'static str,
    pub message: &'static str,
}
/// Failure carries its own diagnostic, so a successful phase cannot have a stale error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPhase {
    Idle,
    Prefilling,
    Decoding,
    Paused,
    Failed(ErrorEnvelope),
    Closed,
}
/// Logical session. The lane owner must drain GPU work before close or reset.
#[derive(Debug)]
pub struct SessionState {
    pub id: SessionId,
    pub model_id: ModelId,
    pub created_at: Timestamp,
    phase: SessionPhase,
    context_tokens: Tokens,
    max_context_tokens: Tokens,
    turns: Vec<ChatTurn>,
}
impl SessionState {
    /// Allocate an empty session. Context includes any mounted prefix.
    pub fn new(model_id: ModelId, max: Tokens, source: &impl IdSource) -> Result<Self, CoreError> {
        if max.0 == 0 {
            return Err(CoreError::Context);
        }
        let session = Self {
            id: SessionId::generate(source),
            model_id,
            created_at: Timestamp::from_ms(source.unix_ms())?,
            phase: SessionPhase::Idle,
            context_tokens: Tokens(0),
            max_context_tokens: max,
            turns: vec![],
        };
        assert!(session.turns.is_empty());
        assert!(session.context_tokens.0 < max.0);
        Ok(session)
    }
    fn invariant(&self) {
        assert!(self.max_context_tokens.0 > 0);
        assert!(self.context_tokens <= self.max_context_tokens);
        if matches!(self.phase, SessionPhase::Idle | SessionPhase::Closed) {
            assert_eq!(self.context_tokens.0, 0);
            assert!(self.turns.is_empty());
        }
    }
    /// Inspect progress without exposing mutable state.
    #[must_use]
    pub fn progress(&self) -> (SessionPhase, Tokens, Tokens) {
        self.invariant();
        (self.phase, self.context_tokens, self.max_context_tokens)
    }
    /// Current ordered conversation.
    #[must_use]
    pub fn turns(&self) -> &[ChatTurn] {
        self.invariant();
        &self.turns
    }
    /// Apply one permitted transition. Errors leave the session unchanged.
    pub fn transition(&mut self, next: SessionPhase) -> Result<(), CoreError> {
        use SessionPhase::*;
        self.invariant();
        match (self.phase, next) {
            (Closed, _) => return Err(CoreError::InvalidSession),
            (_, Closed) | (Paused | Failed(_), Idle) => {
                self.context_tokens = Tokens(0);
                self.turns.clear()
            }
            (Idle | Paused, Prefilling)
            | (Prefilling, Decoding)
            | (Decoding, Paused)
            | (Prefilling | Decoding, Failed(_)) => {}
            _ => return Err(CoreError::InvalidSession),
        }
        self.phase = next;
        self.invariant();
        Ok(())
    }
    /// Commit materialized KV only after the corresponding batch completes.
    pub fn advance(&mut self, add: Tokens) -> Result<(), CoreError> {
        self.invariant();
        if !matches!(
            self.phase,
            SessionPhase::Prefilling | SessionPhase::Decoding
        ) {
            return Err(CoreError::InvalidSession);
        }
        let n = self
            .context_tokens
            .0
            .checked_add(add.0)
            .ok_or(CoreError::Context)?;
        if n > self.max_context_tokens.0 {
            return Err(CoreError::Context);
        }
        self.context_tokens = Tokens(n);
        self.invariant();
        Ok(())
    }
    /// Record one validated turn on a live lane.
    pub fn record(&mut self, turn: ChatTurn) -> Result<(), CoreError> {
        self.invariant();
        if !matches!(
            self.phase,
            SessionPhase::Prefilling | SessionPhase::Decoding
        ) {
            return Err(CoreError::InvalidSession);
        }
        self.turns.push(turn);
        if let Err(err) = replies(&self.turns) {
            self.turns.pop();
            return Err(err);
        }
        self.invariant();
        Ok(())
    }
}
