use block2::RcBlock;
use dispatch2::{
    _dispatch_source_type_memorypressure, DispatchObject, DispatchQueue, DispatchRetained,
    DispatchSource,
};
use major_metal_core::{
    CoreError,
    ports::{MemoryPressureObserver, MemoryPressureState as State},
};
use std::{
    io::Write,
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};
const NORMAL: usize = 1;
const WARN: usize = 2;
const CRITICAL: usize = 4;
const REGISTRATION_TIMEOUT_SECONDS: u64 = 10;
fn state(data: usize) -> State {
    if data & CRITICAL != 0 {
        State::Critical
    } else if data & WARN != 0 {
        State::Warning
    } else if data == NORMAL {
        State::Normal
    } else {
        State::Critical
    }
}
fn current() -> State {
    let level = super::sysctl::number(c"kern.memorystatus_vm_pressure_level");
    match level {
        Ok(1) => State::Normal,
        Ok(2) => State::Warning,
        _ => State::Critical,
    }
}
type Source = Arc<DispatchRetained<DispatchSource>>;
/// One registration per owner. The registration handler runs on the same serial
/// queue before the event handler. Dropping the owner cancels future delivery.
#[derive(Default)]
pub struct Pressure {
    source: Mutex<Option<Source>>,
}
impl Drop for Pressure {
    fn drop(&mut self) {
        if let Some(s) = self
            .source
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            s.cancel()
        }
    }
}
impl MemoryPressureObserver for Pressure {
    fn current_state(&self) -> State {
        current()
    }
    fn subscribe(&self, callback: Box<dyn Fn(State) + Send + Sync>) -> Result<(), CoreError> {
        let mut guard = self.source.lock().map_err(|_| CoreError::Pressure)?;
        if guard.is_some() {
            return Err(CoreError::Pressure);
        }
        let q = DispatchQueue::new("dev.major-metal.pressure", None);
        let mask = NORMAL | WARN | CRITICAL;
        let kind = (&raw const _dispatch_source_type_memorypressure).cast_mut();
        assert!(!kind.is_null());
        assert!(mask & CRITICAL != 0);
        // SAFETY: libdispatch owns the process-static source type. A memory pressure
        // source takes handle zero and only the three documented notification bits.
        let source = Arc::new(unsafe { DispatchSource::new(kind, 0, mask, Some(&q)) });
        let weak = Arc::downgrade(&source);
        let on_event = Arc::new(callback);
        let first = on_event.clone();
        let (tx, rx) = mpsc::sync_channel(1);
        let registration = RcBlock::new(move || {
            first(current());
            // A closed receiver means subscription timed out and the source was cancelled.
            // Ignore stderr write errors because panicking across a GCD FFI block aborts.
            if tx.send(()).is_err() {
                let _ = writeln!(std::io::stderr(), "pressure registration timed out");
            }
        });
        let event = RcBlock::new(move || {
            if let Some(s) = weak.upgrade() {
                on_event(state(s.data()))
            }
        });
        // SAFETY: GCD copies both heap blocks before returning. All captures are
        // owned, Send + Sync and kept alive independently of the subscribing thread.
        unsafe {
            source.set_registration_handler_with_block(RcBlock::as_ptr(&registration));
            source.set_event_handler_with_block(RcBlock::as_ptr(&event));
        }
        source.activate();
        *guard = Some(source.clone());
        drop(guard);
        if rx
            .recv_timeout(Duration::from_secs(REGISTRATION_TIMEOUT_SECONDS))
            .is_err()
        {
            source.cancel();
            // Clear the timed-out source if still installed so subsequent subscribe() calls
            // can retry instead of remaining permanently locked out.
            if let Ok(mut guard) = self.source.lock()
                && guard.as_ref().is_some_and(|s| Arc::ptr_eq(s, &source))
            {
                *guard = None;
            }
            return Err(CoreError::Pressure);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    #[test]
    fn strongest_notification_wins() {
        assert_eq!(state(NORMAL | WARN), State::Warning);
        assert_eq!(state(WARN | CRITICAL), State::Critical);
        assert_eq!(state(NORMAL), State::Normal);
    }
    #[test]
    #[ignore = "requires macOS pressure notifications and sysctl"]
    fn register() {
        let observer = Pressure::default();
        let (tx, rx) = mpsc::channel();
        observer
            .subscribe(Box::new(move |s| {
                if tx.send(s).is_err() {
                    eprintln!("pressure test receiver closed")
                }
            }))
            .unwrap();
        assert!(rx.try_recv().is_ok());
        assert!(observer.subscribe(Box::new(|_| {})).is_err());
    }
}
