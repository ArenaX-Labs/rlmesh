//! What reading a contract's bounds takes in memory at its peak, against what it keeps.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use serde_json::json;

struct Peak;

static NOW: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static PEAK: Peak = Peak;

// SAFETY: every call forwards to the system allocator with the caller's own arguments.
unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MOST.fetch_max(
            NOW.fetch_add(layout.size(), Relaxed) + layout.size(),
            Relaxed,
        );
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn reading_bounds_peaks_near_what_it_keeps() {
    for dtype in [
        "uint8", "bool", "int16", "int64", "float16", "float32", "float64",
    ] {
        let values = if dtype == "bool" {
            json!([false, true, false])
        } else {
            json!([0, 1, 0])
        };
        let high = if dtype == "bool" {
            json!(true)
        } else {
            json!(1)
        };
        let contract = json!({
            "id": "Peak-v0", "render_mode": "", "num_envs": 1, "autoreset_mode": 3,
            "metadata": null, "action_space": null,
            "observation_space": {
                "kind": "box", "shape": [512, 1024, 3], "dtype": dtype,
                "details": {"low": {"shape": [3], "values": values}, "high": high},
            },
        });
        let before = NOW.load(Relaxed);
        MOST.store(before, Relaxed);
        let read = rlmesh::lockstep::map::contract_from_json(&contract).expect("a contract");
        let kept = NOW.load(Relaxed) - before;
        let most = MOST.load(Relaxed) - before;
        assert!(kept > 2 * 512 * 1024 * 3, "{dtype}: kept {kept}");
        assert!(
            most < 2 * kept,
            "{dtype}: {most} bytes at the peak, {kept} kept"
        );
        drop(read);
    }
}
