//! Counts the bytes that a test holds: per thread, since tests run side by side,
//! and in the whole process, for a test that has a process of its own.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};

struct Counting;

#[global_allocator]
static COUNTING: Counting = Counting;

thread_local! {
    /// Bytes held now, and most so far.
    static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

static ALL: AtomicIsize = AtomicIsize::new(0);
static MOST: AtomicIsize = AtomicIsize::new(0);

fn count(change: isize) {
    let now = ALL.fetch_add(change, SeqCst) + change;
    MOST.fetch_max(now, SeqCst);
    // Threads may free memory after their counters are gone.
    let _ = HELD.try_with(|held| {
        let (now, most) = held.get();
        let now = now + change;
        held.set((now, most.max(now)));
    });
}

// SAFETY: every call goes to the system's allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(block, layout) }
    }
}

/// Most bytes this thread holds while `run` works, beyond those before.
pub fn peak(run: impl FnOnce()) -> usize {
    let (before, _) = HELD.get();
    HELD.set((before, before));
    run();
    let (_, most) = HELD.get();
    (most - before) as usize
}

/// Most bytes all threads hold together while `run` works, beyond those before.
/// Only means something if no other test runs in the process.
pub fn peak_of_all(run: impl FnOnce()) -> usize {
    let before = ALL.load(SeqCst);
    MOST.store(before, SeqCst);
    run();
    (MOST.load(SeqCst) - before) as usize
}
