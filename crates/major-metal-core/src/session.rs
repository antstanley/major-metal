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
    known_calls: HashMap<String, String>,
    replied_calls: HashSet<String>,
}
impl SessionState {
    /// Allocate an empty session. Context includes any mounted prefix.
    pub fn new(model_id: ModelId, max: Tokens, source: &impl IdSource) -> Result<Self, CoreError> {
        if max.0 == 0 {
            return Err(CoreError::Context);
        }
        // Sample the clock once and validate before UUIDv7 construction so
        // out-of-range timestamps return Err(InvalidTime) instead of panicking.
        let ms = source.unix_ms();
        let created_at = Timestamp::from_ms(ms)?;
        let id = SessionId::generate_at(ms, source);
        let session = Self {
            id,
            model_id,
            created_at,
            phase: SessionPhase::Idle,
            context_tokens: Tokens(0),
            max_context_tokens: max,
            turns: vec![],
            known_calls: HashMap::new(),
            replied_calls: HashSet::new(),
        };
        assert!(session.turns.is_empty());
        assert!(session.context_tokens.0 < max.0);
        Ok(session)
    }
    fn invariant(&self) {
        assert!(self.max_context_tokens.0 > 0);
        assert!(self.context_tokens <= self.max_context_tokens);
        assert!(self.replied_calls.len() <= self.known_calls.len());
        if matches!(self.phase, SessionPhase::Idle | SessionPhase::Closed) {
            assert_eq!(self.context_tokens.0, 0);
            assert!(self.turns.is_empty());
            assert!(self.known_calls.is_empty());
            assert!(self.replied_calls.is_empty());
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
                self.turns.clear();
                self.known_calls.clear();
                self.replied_calls.clear();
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
    /// Record one validated turn on a live lane in O(tool_calls) time.
    pub fn record(&mut self, turn: ChatTurn) -> Result<(), CoreError> {
        self.invariant();
        if !matches!(
            self.phase,
            SessionPhase::Prefilling | SessionPhase::Decoding
        ) {
            return Err(CoreError::InvalidSession);
        }
        match &turn.role {
            Role::Assistant { tool_calls, .. } => {
                if tool_calls.len() > limits::HTTP_TOOL_COUNT_MAX as usize {
                    return Err(CoreError::InvalidChat);
                }
                let mut batch = HashSet::with_capacity(tool_calls.len());
                for call in tool_calls {
                    if call.id.trim().is_empty()
                        || call.name.trim().is_empty()
                        || self.known_calls.contains_key(&call.id)
                        || !batch.insert(call.id.as_str())
                    {
                        return Err(CoreError::InvalidChat);
                    }
                }
                for call in tool_calls {
                    let prev = self.known_calls.insert(call.id.clone(), call.name.clone());
                    assert!(prev.is_none());
                }
            }
            Role::Tool { tool_call_id } => {
                if !self.known_calls.contains_key(tool_call_id)
                    || self.replied_calls.contains(tool_call_id)
                {
                    return Err(CoreError::InvalidChat);
                }
                let inserted = self.replied_calls.insert(tool_call_id.clone());
                assert!(inserted);
            }
            Role::User | Role::System => {}
        }
        self.turns.push(turn);
        self.invariant();
        Ok(())
    }
}
