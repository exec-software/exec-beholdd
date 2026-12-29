// Copyright (C) 2008 - 2026 Execute Software.  All rights reserved.
// SPDX-License-Identifier: MIT

//! Shared, checked admission accounting for HAG-owned allocations.
//!
//! A reservation represents a charge against a budget, not a physical allocation.
//! Allocation owners must retain it until the charged storage has actually been
//! released, including any deferred retirement after device work completes.

#[cfg(feature = "alloc")]
use alloc::sync::Arc;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

/// An allocation could not be admitted without exceeding an accounting boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    /// The requested charge would exceed the configured hard limit.
    LimitExceeded {
        /// Maximum number of admitted bytes.
        limit_bytes: u64,
        /// Admitted bytes observed when the request was refused.
        current_bytes: u64,
        /// Additional bytes requested by the caller.
        requested_bytes: u64,
    },
    /// The charge cannot be represented by the shared accounting counter.
    AccountingOverflow {
        /// Admitted bytes observed when the request was refused.
        current_bytes: u64,
        /// Additional bytes requested by the caller.
        requested_bytes: u64,
    },
}

impl fmt::Display for BudgetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded {
                limit_bytes,
                current_bytes,
                requested_bytes,
            } => write!(
                formatter,
                "HAG memory budget refused {requested_bytes} bytes: {current_bytes} bytes already reserved against a {limit_bytes}-byte limit"
            ),
            Self::AccountingOverflow {
                current_bytes,
                requested_bytes,
            } => write!(
                formatter,
                "HAG memory accounting overflow: {current_bytes} reserved bytes plus {requested_bytes} requested bytes exceeds u64::MAX"
            ),
        }
    }
}

// `core` has no `Error` trait on this toolchain, so the impl is the one thing
// here that needs the host. Everything above it is `core` plus `alloc`, which
// is what lets this accounting compile into the Anomalous kernel and into a
// freestanding vessel -- see ADR 0179. A caller on a hosted target still gets
// the impl and loses nothing.
#[cfg(feature = "std")]
impl std::error::Error for BudgetError {}

/// The accounting itself: a limit and a counter, and nothing else.
///
/// Separated from [`MemoryBudget`] so that the charging rules can be used where
/// there is no allocator. The Anomalous kernel has no heap at all -- no
/// `global_allocator`, no `alloc`, fixed-capacity tables throughout -- so an
/// `Arc` cannot cross into it, and a budget it cannot hold is a budget it
/// cannot enforce. ADR 0179 in exec-anomalous records why that matters: the
/// kernel owns physical memory and needs to lend it to a device under an
/// accounted limit, which is precisely this.
///
/// [`new`](Self::new) and [`unlimited`](Self::unlimited) are `const`, so a
/// counter can be a `static` with no initialisation code to run. That is what
/// makes it usable before a kernel has anything resembling a runtime.
///
/// Sharing is by reference rather than by handle. A caller with an allocator
/// should prefer [`MemoryBudget`], which is this type behind an `Arc` and has
/// the friendlier ownership story.
#[derive(Debug)]
pub struct BudgetCounter {
    limit_bytes: Option<u64>,
    current_bytes: AtomicU64,
}

impl BudgetCounter {
    /// A counter whose outstanding charges cannot exceed `limit_bytes`.
    pub const fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes: Some(limit_bytes),
            current_bytes: AtomicU64::new(0),
        }
    }

    /// A counter with no configured limit, but with checked accounting.
    pub const fn unlimited() -> Self {
        Self {
            limit_bytes: None,
            current_bytes: AtomicU64::new(0),
        }
    }

    /// Charge `bytes` against the counter, or refuse and change nothing.
    ///
    /// The caller owns the charge from here and must release it exactly once.
    /// Prefer [`reserve`](Self::reserve), which does that on drop; this is for
    /// callers whose release is genuinely not scope-bound, such as a charge
    /// retired by a device completion interrupt.
    pub fn charge(&self, bytes: u64) -> Result<(), BudgetError> {
        let mut current_bytes = self.current_bytes.load(Ordering::Acquire);
        loop {
            let next_bytes =
                current_bytes
                    .checked_add(bytes)
                    .ok_or(BudgetError::AccountingOverflow {
                        current_bytes,
                        requested_bytes: bytes,
                    })?;
            if let Some(limit_bytes) = self.limit_bytes {
                if next_bytes > limit_bytes {
                    return Err(BudgetError::LimitExceeded {
                        limit_bytes,
                        current_bytes,
                        requested_bytes: bytes,
                    });
                }
            }
            match self.current_bytes.compare_exchange_weak(
                current_bytes,
                next_bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(observed_bytes) => current_bytes = observed_bytes,
            }
        }
    }

    /// Release a charge taken by [`charge`](Self::charge).
    ///
    /// Releasing more than is outstanding is a caller error and trips a
    /// `debug_assert`. It is not checked in release builds: the counter would
    /// have to saturate or wrap, and both choices hide the bug while making the
    /// accounting lie. The owner of a charge is the only one who may release
    /// it, which is what the reservation types exist to enforce.
    pub fn release(&self, bytes: u64) {
        if bytes != 0 {
            let previous_bytes = self.current_bytes.fetch_sub(bytes, Ordering::AcqRel);
            debug_assert!(previous_bytes >= bytes);
        }
    }

    /// Charge `bytes` until the returned borrow is dropped.
    ///
    /// The scope-bound form, and the one to reach for where there is no
    /// allocator: the borrow keeps the counter alive by lifetime rather than by
    /// reference count, so this costs nothing and allocates nothing.
    pub fn reserve(&self, bytes: u64) -> Result<BorrowedReservation<'_>, BudgetError> {
        self.charge(bytes)?;
        Ok(BorrowedReservation {
            counter: self,
            bytes,
        })
    }

    /// The current outstanding charge, as a point-in-time observation.
    pub fn current_bytes(&self) -> u64 {
        self.current_bytes.load(Ordering::Acquire)
    }

    /// The largest additional charge that fits at the observed instant.
    pub fn remaining(&self) -> u64 {
        self.limit_bytes.unwrap_or(u64::MAX) - self.current_bytes()
    }

    /// The configured hard limit, or `None` when there is none.
    pub const fn limit_bytes(&self) -> Option<u64> {
        self.limit_bytes
    }
}

/// Ownership of a charge against a borrowed [`BudgetCounter`].
///
/// The allocator-free counterpart of [`Reservation`]. It cannot outlive the
/// counter it charges, which is enforced by the lifetime rather than by a
/// reference count.
#[must_use = "retain the reservation until the charged allocation has been released"]
#[derive(Debug)]
pub struct BorrowedReservation<'counter> {
    counter: &'counter BudgetCounter,
    bytes: u64,
}

impl BorrowedReservation<'_> {
    /// Number of bytes owned by this reservation.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for BorrowedReservation<'_> {
    fn drop(&mut self) {
        self.counter.release(self.bytes);
    }
}

/// A shared hard limit for outstanding allocation reservations.
///
/// Clones share both the limit and the accounting counter. A zero-byte limit is a
/// real zero budget; use [`Self::unlimited`] to omit the configured limit. Admission
/// remains overflow-checked even for unlimited budgets.
///
/// The counter tracks ownership only. It does not synchronize host or device access
/// to the storage charged against it.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    state: Arc<BudgetCounter>,
}

#[cfg(feature = "alloc")]
impl MemoryBudget {
    /// Create a budget whose outstanding reservations cannot exceed `limit_bytes`.
    pub fn new(limit_bytes: u64) -> Self {
        Self::with_limit(Some(limit_bytes))
    }

    /// Create a budget without a configured limit, but with checked accounting.
    pub fn unlimited() -> Self {
        Self::with_limit(None)
    }

    fn with_limit(limit_bytes: Option<u64>) -> Self {
        let counter = match limit_bytes {
            Some(limit_bytes) => BudgetCounter::new(limit_bytes),
            None => BudgetCounter::unlimited(),
        };
        Self {
            state: Arc::new(counter),
        }
    }

    /// Atomically reserve additional bytes until the returned owner is dropped.
    ///
    /// Failure leaves accounting unchanged. Reserving zero bytes always succeeds,
    /// including against a zero or exhausted budget. Callers must charge the actual
    /// allocation size, including alignment or other allocator overhead, and keep the
    /// reservation alive until that allocation has physically been released.
    pub fn reserve(&self, bytes: u64) -> Result<Reservation, BudgetError> {
        self.state.charge(bytes)?;
        Ok(Reservation {
            state: Arc::clone(&self.state),
            bytes,
        })
    }

    /// Return the current outstanding charge as a point-in-time observation.
    pub fn current_bytes(&self) -> u64 {
        self.state.current_bytes()
    }

    /// Return the maximum additional charge that fits at the observed instant.
    ///
    /// Without a configured limit this is `u64::MAX - current_bytes`, because
    /// accounting must remain representable. Another thread can reserve or release
    /// bytes immediately after this observation; only [`Self::reserve`] admits work.
    pub fn remaining(&self) -> u64 {
        self.state.remaining()
    }

    /// Return the configured hard limit, or `None` for an unlimited budget.
    pub fn limit_bytes(&self) -> Option<u64> {
        self.state.limit_bytes()
    }
}

/// Unique ownership of a charge against a [`MemoryBudget`].
///
/// Moving this value transfers ownership; it cannot be cloned or manually released.
/// Dropping it returns the charge exactly once. Keep it until physical allocation
/// cleanup completes, rather than merely until a public buffer handle is dropped.
#[cfg(feature = "alloc")]
#[must_use = "retain the reservation until the charged allocation has been released"]
#[derive(Debug)]
pub struct Reservation {
    state: Arc<BudgetCounter>,
    bytes: u64,
}

#[cfg(feature = "alloc")]
impl Reservation {
    /// Number of bytes owned by this reservation.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(feature = "alloc")]
impl Drop for Reservation {
    fn drop(&mut self) {
        self.state.release(self.bytes);
    }
}

/// Tests for the allocator-free counter, which is the configuration the
/// Anomalous kernel uses. Deliberately separate from the `MemoryBudget` tests
/// below: those cover the same accounting reached through an `Arc`, and a core
/// consumer gets none of it, so proving the counter through the wrapper would
/// have left the kernel's path untested.
#[cfg(test)]
mod counter_tests {
    use super::{BudgetCounter, BudgetError};

    /// The kernel declares its budget before anything runs, so `new` must be
    /// usable in a `static`. If this stops compiling the port is broken.
    static STATIC_BUDGET: BudgetCounter = BudgetCounter::new(4096);

    #[test]
    fn a_counter_can_be_a_static() {
        assert_eq!(STATIC_BUDGET.limit_bytes(), Some(4096));
        assert_eq!(STATIC_BUDGET.current_bytes(), 0);
    }

    #[test]
    fn charging_and_releasing_balance() {
        let counter = BudgetCounter::new(1024);
        counter.charge(256).expect("256 fits in 1024");
        assert_eq!(counter.current_bytes(), 256);
        assert_eq!(counter.remaining(), 768);
        counter.release(256);
        assert_eq!(counter.current_bytes(), 0);
    }

    #[test]
    fn a_refused_charge_changes_nothing() {
        let counter = BudgetCounter::new(100);
        counter.charge(90).expect("90 fits in 100");
        let refusal = counter.charge(20).expect_err("20 more does not fit");
        assert_eq!(
            refusal,
            BudgetError::LimitExceeded {
                limit_bytes: 100,
                current_bytes: 90,
                requested_bytes: 20,
            }
        );
        // The point of the assertion: a refusal must not have charged.
        assert_eq!(counter.current_bytes(), 90);
    }

    #[test]
    fn a_borrowed_reservation_releases_on_drop() {
        let counter = BudgetCounter::new(512);
        {
            let held = counter.reserve(128).expect("128 fits in 512");
            assert_eq!(held.bytes(), 128);
            assert_eq!(counter.current_bytes(), 128);
        }
        assert_eq!(counter.current_bytes(), 0);
    }

    #[test]
    fn an_unlimited_counter_still_checks_overflow() {
        let counter = BudgetCounter::unlimited();
        counter.charge(u64::MAX).expect("the first charge fits");
        let refusal = counter.charge(1).expect_err("one more overflows");
        assert_eq!(
            refusal,
            BudgetError::AccountingOverflow {
                current_bytes: u64::MAX,
                requested_bytes: 1,
            }
        );
        counter.release(u64::MAX);
    }

    #[test]
    fn a_zero_charge_always_succeeds() {
        let counter = BudgetCounter::new(0);
        counter.charge(0).expect("zero fits in a zero budget");
        assert_eq!(counter.current_bytes(), 0);
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::{BudgetError, MemoryBudget, Reservation};
    use std::sync::{Arc, Barrier};
    use std::thread;
    // The contention test needs threads, so it needs the host. The accounting
    // it exercises does not.

    #[test]
    fn budget_and_reservations_can_cross_threads() {
        fn require_send_sync<T: Send + Sync>() {}
        require_send_sync::<MemoryBudget>();
        require_send_sync::<Reservation>();
    }

    #[test]
    fn zero_is_a_real_budget_and_zero_reservations_are_valid() {
        let budget = MemoryBudget::new(0);
        assert_eq!(budget.limit_bytes(), Some(0));
        let reservation = budget.reserve(0).unwrap();
        assert_eq!(reservation.bytes(), 0);
        assert_eq!(budget.current_bytes(), 0);
        assert_eq!(budget.remaining(), 0);
        assert_eq!(
            budget.reserve(1).unwrap_err(),
            BudgetError::LimitExceeded {
                limit_bytes: 0,
                current_bytes: 0,
                requested_bytes: 1,
            }
        );
        drop(reservation);
        assert_eq!(budget.current_bytes(), 0);
    }

    #[test]
    fn clones_share_charges_and_dropping_returns_each_charge_once() {
        let budget = MemoryBudget::new(10);
        let cloned = budget.clone();
        let first = budget.reserve(4).unwrap();
        let second = cloned.reserve(6).unwrap();
        assert_eq!(first.bytes(), 4);
        assert_eq!(second.bytes(), 6);
        assert_eq!(budget.current_bytes(), 10);
        assert_eq!(cloned.remaining(), 0);
        let zero = cloned.reserve(0).unwrap();
        assert!(budget.reserve(1).is_err());
        assert_eq!(budget.current_bytes(), 10);
        drop(first);
        assert_eq!(cloned.current_bytes(), 6);
        assert_eq!(budget.remaining(), 4);
        drop(zero);
        assert_eq!(budget.current_bytes(), 6);
        drop(second);
        assert_eq!(cloned.current_bytes(), 0);
        assert_eq!(budget.remaining(), 10);
    }

    #[test]
    fn unlimited_accounting_still_refuses_overflow() {
        let budget = MemoryBudget::unlimited();
        assert_eq!(budget.limit_bytes(), None);
        assert_eq!(budget.remaining(), u64::MAX);
        let all = budget.reserve(u64::MAX).unwrap();
        assert_eq!(budget.current_bytes(), u64::MAX);
        assert_eq!(budget.remaining(), 0);
        let zero = budget.reserve(0).unwrap();
        assert_eq!(
            budget.reserve(1).unwrap_err(),
            BudgetError::AccountingOverflow {
                current_bytes: u64::MAX,
                requested_bytes: 1,
            }
        );
        assert_eq!(budget.current_bytes(), u64::MAX);
        drop(zero);
        drop(all);
        assert_eq!(budget.current_bytes(), 0);
        assert_eq!(budget.remaining(), u64::MAX);
    }

    #[test]
    fn maximum_configured_budget_cannot_wrap_either() {
        let budget = MemoryBudget::new(u64::MAX);
        let reserved = budget.reserve(u64::MAX - 1).unwrap();
        assert!(matches!(
            budget.reserve(2),
            Err(BudgetError::AccountingOverflow { .. })
        ));
        assert_eq!(budget.current_bytes(), u64::MAX - 1);
        assert_eq!(budget.remaining(), 1);
        drop(reserved);
        assert_eq!(budget.current_bytes(), 0);
    }

    #[test]
    fn failed_allocation_releases_its_local_reservation() {
        fn attempt_allocation(budget: &MemoryBudget) -> Result<(), &'static str> {
            let _reservation = budget.reserve(7).map_err(|_| "budget rejected")?;
            Err("allocation failed")
        }

        let budget = MemoryBudget::new(10);
        let existing = budget.reserve(3).unwrap();
        assert_eq!(attempt_allocation(&budget), Err("allocation failed"));
        assert_eq!(budget.current_bytes(), 3);
        assert_eq!(budget.remaining(), 7);
        drop(existing);
        assert_eq!(budget.current_bytes(), 0);
    }

    #[test]
    fn reservation_keeps_accounting_alive_without_original_budget() {
        let budget = MemoryBudget::new(8);
        let observer = budget.clone();
        let reservation = budget.reserve(8).unwrap();
        drop(budget);
        assert_eq!(observer.current_bytes(), 8);
        thread::spawn(move || drop(reservation)).join().unwrap();
        assert_eq!(observer.current_bytes(), 0);
    }

    #[test]
    fn concurrent_admission_does_not_exceed_the_limit() {
        const WORKERS: usize = 8;
        let budget = MemoryBudget::new(3);
        let start = Arc::new(Barrier::new(WORKERS + 1));
        let admitted = Arc::new(Barrier::new(WORKERS + 1));
        let release = Arc::new(Barrier::new(WORKERS + 1));
        let mut workers = Vec::new();
        for _ in 0..WORKERS {
            let worker_budget = budget.clone();
            let worker_start = Arc::clone(&start);
            let worker_admitted = Arc::clone(&admitted);
            let worker_release = Arc::clone(&release);
            workers.push(thread::spawn(move || {
                worker_start.wait();
                let reservation = worker_budget.reserve(1);
                let succeeded = reservation.is_ok();
                worker_admitted.wait();
                worker_release.wait();
                drop(reservation);
                succeeded
            }));
        }
        start.wait();
        admitted.wait();
        let admitted_bytes = budget.current_bytes();
        let remaining_bytes = budget.remaining();
        release.wait();
        let successful = workers
            .into_iter()
            .map(|worker| usize::from(worker.join().unwrap()))
            .sum::<usize>();
        assert_eq!(admitted_bytes, 3);
        assert_eq!(remaining_bytes, 0);
        assert_eq!(successful, 3);
        assert_eq!(budget.current_bytes(), 0);
        let all = budget.reserve(3).unwrap();
        drop(all);
        assert_eq!(budget.remaining(), 3);
    }

    #[test]
    fn refusal_errors_are_actionable() {
        let limited = MemoryBudget::new(2).reserve(3).unwrap_err();
        assert!(limited.to_string().contains("3 bytes"));
        assert!(limited.to_string().contains("2-byte limit"));
        let budget = MemoryBudget::unlimited();
        let _reservation = budget.reserve(u64::MAX).unwrap();
        let overflow = budget.reserve(1).unwrap_err();
        assert!(overflow.to_string().contains("accounting overflow"));
        assert!(overflow.to_string().contains("u64::MAX"));
    }
}
