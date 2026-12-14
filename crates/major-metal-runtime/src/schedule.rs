use major_metal_core::{LayerSlot, limits::*};
/// Sharing applies to sparse selection only. Each execution has its own KV rows.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SparseLeaderMode {
    #[default]
    Full8,
    Basin4,
    CrossPass4,
}
impl SparseLeaderMode {
    /// Map a global slot to an earlier scoring leader, or itself.
    pub fn leader(self, slot: LayerSlot) -> Option<LayerSlot> {
        if u32::from(slot.0) >= GLOBAL_SLOTS {
            return None;
        }
        let source = match self {
            Self::Full8 => slot.0,
            Self::Basin4 => [0, 1, 2, 4, 4, 4, 4, 4][usize::from(slot.0)],
            Self::CrossPass4 => [0, 1, 1, 4, 4, 5, 4, 5][usize::from(slot.0)],
        };
        assert!(source < 8);
        assert!(slot.0 < 8);
        Some(LayerSlot(source))
    }
}
/// Distinct physical weights can share a pass, never a KV slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layer {
    pub physical: u8,
    pub pass: u8,
    pub execution: u8,
    pub slot: LayerSlot,
    pub global: bool,
}
/// Physical layer, loop pass and cache ownership in forward order.
#[must_use]
pub fn schedule() -> [Layer; EXECUTIONS as usize] {
    const GLOBAL_ORDER: [u8; 8] = [0, 1, 2, 4, 5, 6, 7, 3];
    let mut sliding = 0;
    let mut global = 0;
    let layers = std::array::from_fn(|i| {
        let (physical, pass) = match i {
            0..6 => (i, 1),
            6..42 => (6 + (i - 6) % 12, 1 + (i - 6) / 12),
            _ => (i - 24, 1),
        };
        let full = physical % 6 == 5;
        let slot = if full {
            let slot = GLOBAL_ORDER[global];
            global += 1;
            slot
        } else {
            sliding += 1;
            sliding - 1
        };
        assert!(physical < LAYERS as usize);
        assert!(pass <= 3);
        Layer {
            physical: u8::try_from(physical).unwrap_or_default(),
            pass: u8::try_from(pass).unwrap_or_default(),
            execution: u8::try_from(i).unwrap_or_default(),
            slot: LayerSlot(slot),
            global: full,
        }
    });
    assert_eq!(global, GLOBAL_SLOTS as usize);
    assert_eq!(u32::from(sliding), SWA_SLOTS);
    layers
}
