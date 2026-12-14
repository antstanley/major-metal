use crate::http::{Failure, Http};
use major_metal_core::{limits::*, ports::MemoryPressureState as Pressure};
use std::{
    collections::VecDeque,
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};

pub const HOST_HTTP_BYTES: u64 = 320 * MIB;
const REQUEST_BYTES: u64 = HOST_HTTP_BYTES - 64 * MIB;
pub const POLL: Duration = Duration::from_millis(100);
const QUEUE_INTERVALS: u64 = HTTP_QUEUE_TIMEOUT_MS / 100 + 1;
struct Inner {
    state: Pressure,
    closed: bool,
    active: u8,
    serial: u64,
    queue: VecDeque<u64>,
    used: u64,
}
pub struct Gate {
    inner: Mutex<Inner>,
    changed: Condvar,
    pub limit: u8,
}
pub struct Lease<'a> {
    gate: &'a Gate,
    charge: u64,
    active: bool,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut s = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert!(s.used >= self.charge);
        assert!(s.active >= u8::from(self.active));
        s.used -= self.charge;
        s.active -= u8::from(self.active);
        self.gate.changed.notify_all();
    }
}
impl Gate {
    pub fn new(limit: u8) -> Self {
        assert!(limit > 0);
        assert!(limit <= BATCH_LANES_MAX);
        Self {
            limit,
            inner: Mutex::new(Inner {
                state: Pressure::Critical,
                closed: true,
                active: 0,
                serial: 0,
                queue: VecDeque::new(),
                used: 0,
            }),
            changed: Condvar::new(),
        }
    }
    pub fn update(&self, state: Pressure, rechecked: bool) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let first = g.serial == 0;
        if first {
            g.serial = 1
        }
        g.state = state;
        match state {
            Pressure::Critical => {
                g.closed = true;
                g.queue.clear()
            }
            Pressure::Warning => {
                if first {
                    g.closed = !rechecked
                }
            }
            Pressure::Normal => g.closed = !rechecked,
        }
        self.changed.notify_all();
    }
    pub fn snapshot(&self) -> (u8, usize, Pressure, bool) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert!(g.active <= self.limit);
        assert!(g.queue.len() <= HTTP_QUEUE_DEPTH_MAX as usize);
        (g.active, g.queue.len(), g.state, g.closed)
    }
    pub fn lease(&self) -> Lease<'_> {
        Lease {
            gate: self,
            charge: 0,
            active: false,
        }
    }
}
impl Lease<'_> {
    /// Reserve before allocating a body, parser workspace or output.
    pub fn charge(&mut self, n: u64) -> Http<()> {
        let mut g = self.gate.inner.lock().map_err(|_| Failure::Internal)?;
        if g.closed && !self.active {
            return Err(Failure::Pressure);
        }
        if n > REQUEST_BYTES - g.used {
            return Err(Failure::Capacity);
        }
        self.charge += n;
        g.used += n;
        assert!(g.used <= REQUEST_BYTES);
        assert!(g.used >= self.charge);
        Ok(())
    }
    pub fn admit(&mut self, mut connected: impl FnMut() -> bool) -> Http<()> {
        let mut g = self.gate.inner.lock().map_err(|_| Failure::Internal)?;
        if g.closed {
            return Err(Failure::Pressure);
        }
        if g.queue.len() >= HTTP_QUEUE_DEPTH_MAX as usize {
            return Err(Failure::Queue);
        }
        let id = g.serial;
        g.serial = g.serial.checked_add(1).ok_or(Failure::Internal)?;
        g.queue.push_back(id);
        let timeout = Duration::from_millis(HTTP_QUEUE_TIMEOUT_MS);
        let start = Instant::now();
        for _ in 0..QUEUE_INTERVALS * 2 {
            if g.closed || !g.queue.contains(&id) {
                g.queue.retain(|x| *x != id);
                return Err(Failure::Pressure);
            }
            if start.elapsed() >= timeout {
                break;
            }
            if g.active < self.gate.limit && g.queue.front() == Some(&id) {
                g.queue.pop_front();
                g.active += 1;
                self.active = true;
                assert!(g.active <= self.gate.limit);
                assert!(g.active > 0);
                return Ok(());
            }
            let duration = POLL.min(timeout.saturating_sub(start.elapsed()));
            let (guard, _) = self
                .gate
                .changed
                .wait_timeout(g, duration)
                .map_err(|_| Failure::Internal)?;
            drop(guard);
            let live = connected();
            g = self.gate.inner.lock().map_err(|_| Failure::Internal)?;
            if !live {
                break;
            }
        }
        g.queue.retain(|x| *x != id);
        self.gate.changed.notify_all();
        Err(Failure::Queue)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn latch_and_reservations() {
        let g = Gate::new(1);
        g.update(Pressure::Warning, true);
        let mut lease = g.lease();
        lease.charge(REQUEST_BYTES).unwrap();
        assert!(g.lease().charge(1).is_err());
        lease.admit(|| true).unwrap();
        g.update(Pressure::Critical, true);
        g.update(Pressure::Warning, true);
        assert!(g.snapshot().3);
        assert_eq!(g.snapshot().0, 1);
        drop(lease);
        assert_eq!(g.snapshot().0, 0);
        g.update(Pressure::Normal, false);
        assert!(g.snapshot().3);
        g.update(Pressure::Normal, true);
        assert!(g.lease().charge(REQUEST_BYTES).is_ok());
    }
}
