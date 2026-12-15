use crate::http::{Failure, Http};
use major_metal_core::{limits::*, ports::MemoryPressureState as Pressure};
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

pub const HOST_HTTP_BYTES: u64 = 320 * MIB;
const REQUEST_BYTES: u64 = HOST_HTTP_BYTES - 64 * MIB;
pub const POLL: Duration = Duration::from_millis(100);
/// Upper bound on condvar wakeups per admit call so pathological wake storms cannot spin forever.
const MAX_ADMIT_WAKEUPS: u64 = 1_000_000;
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
pub struct Lease {
    gate: Arc<Gate>,
    charge: u64,
    active: bool,
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert!(s.used >= self.charge);
        assert!(s.active >= u8::from(self.active));
        s.used -= self.charge;
        s.active -= u8::from(self.active);
        if self.active {
            self.gate.changed.notify_all();
        }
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
    pub fn check_ready(&self) -> Http<()> {
        let g = self.inner.lock().map_err(|_| Failure::Internal)?;
        if g.closed {
            return Err(Failure::Pressure);
        }
        if g.queue.len() >= HTTP_QUEUE_DEPTH_MAX as usize {
            return Err(Failure::Queue);
        }
        Ok(())
    }
    pub fn snapshot(&self) -> (u8, usize, Pressure, bool) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert!(g.active <= self.limit);
        assert!(g.queue.len() <= HTTP_QUEUE_DEPTH_MAX as usize);
        (g.active, g.queue.len(), g.state, g.closed)
    }
    pub fn lease(self: &Arc<Self>) -> Lease {
        Lease {
            gate: Arc::clone(self),
            charge: 0,
            active: false,
        }
    }
}
impl Lease {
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
    /// Release temporary body or parse reservations once their backing buffers are dropped.
    pub fn release(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        let mut g = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert!(self.charge >= n);
        assert!(g.used >= n);
        self.charge -= n;
        g.used -= n;
        assert!(g.used >= self.charge);
    }
    pub fn admit(&mut self, mut connected: impl FnMut() -> bool) -> Http<()> {
        assert!(!self.active);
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
        let mut last_check = start;
        let mut disconnected = false;
        for _ in 0..MAX_ADMIT_WAKEUPS {
            if g.closed || !g.queue.contains(&id) {
                g.queue.retain(|x| *x != id);
                return Err(Failure::Pressure);
            }
            let elapsed = start.elapsed();
            if elapsed >= timeout {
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
            let wait_for = POLL
                .saturating_sub(last_check.elapsed())
                .min(timeout.saturating_sub(elapsed));
            let (guard, wait_res) = self
                .gate
                .changed
                .wait_timeout(g, wait_for)
                .map_err(|_| Failure::Internal)?;
            if wait_res.timed_out() || last_check.elapsed() >= POLL {
                drop(guard);
                let live = connected();
                last_check = Instant::now();
                g = self.gate.inner.lock().map_err(|_| Failure::Internal)?;
                if !live {
                    disconnected = true;
                    break;
                }
            } else {
                g = guard;
            }
        }
        g.queue.retain(|x| *x != id);
        self.gate.changed.notify_all();
        if disconnected {
            Err(Failure::Disconnected)
        } else {
            Err(Failure::Queue)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    #[test]
    fn latch_and_reservations() {
        let g = Arc::new(Gate::new(1));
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
    #[test]
    fn release_refunds_temporary_charges() {
        let g = Arc::new(Gate::new(1));
        g.update(Pressure::Normal, true);
        let mut a = g.lease();
        a.charge(REQUEST_BYTES).unwrap();
        assert_eq!(g.lease().charge(1), Err(Failure::Capacity));
        a.release(REQUEST_BYTES / 2);
        let mut b = g.lease();
        b.charge(REQUEST_BYTES / 2).unwrap();
        assert_eq!(g.lease().charge(1), Err(Failure::Capacity));
        a.release(REQUEST_BYTES / 2);
        b.release(REQUEST_BYTES / 2);
        assert!(g.lease().charge(REQUEST_BYTES).is_ok());
    }
    #[test]
    fn rejected_lease_drops_and_spurious_wakeups_do_not_evict_waiter() {
        let g = Arc::new(Gate::new(1));
        g.update(Pressure::Normal, true);
        let mut holder = g.lease();
        holder.admit(|| true).unwrap();
        let checks = Arc::new(AtomicUsize::new(0));
        let g_wait = g.clone();
        let checks_wait = checks.clone();
        let waiter = std::thread::spawn(move || {
            let mut lease = g_wait.lease();
            lease.admit(|| {
                checks_wait.fetch_add(1, Ordering::Relaxed);
                true
            })
        });
        for _ in 0..50 {
            if g.snapshot().1 == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(g.snapshot().1, 1);
        // 700 rejected lease drops + 700 unrelated condvar wakeups must not evict the waiter.
        for _ in 0..700 {
            let mut rejected = g.lease();
            let _ = rejected.charge(1);
            drop(rejected);
            g.changed.notify_all();
        }
        assert_eq!(g.snapshot().1, 1);
        drop(holder);
        assert_eq!(waiter.join().unwrap(), Ok(()));
        assert!(checks.load(Ordering::Relaxed) <= 10);
    }
    #[test]
    fn disconnected_client_returns_disconnected_and_leaves_queue() {
        let g = Arc::new(Gate::new(1));
        g.update(Pressure::Normal, true);
        let mut holder = g.lease();
        holder.admit(|| true).unwrap();
        let g_wait = g.clone();
        let waiter = std::thread::spawn(move || {
            let mut lease = g_wait.lease();
            lease.admit(|| false)
        });
        assert_eq!(waiter.join().unwrap(), Err(Failure::Disconnected));
        assert_eq!(g.snapshot().1, 0);
        drop(holder);
    }
}
