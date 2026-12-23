use super::*;
use crate::value::handle::into_handle;
use rlmesh::spaces::{Discrete, DiscreteOptions, Space};
use rlmesh::{Env, InfoDict};
use std::ptr::{null, null_mut};
use std::sync::{Mutex, atomic::AtomicUsize};
#[derive(Default)]
struct Probe {
    predicts: AtomicUsize,
    ends: AtomicUsize,
    closes: AtomicUsize,
    frees: AtomicUsize,
    states_freed: AtomicUsize,
    seeds: Mutex<Vec<i64>>,
    fail: AtomicBool,
}
struct Held {
    probe: *const Probe,
    index: u64,
}
unsafe extern "C" fn free_state(v: *mut c_void) {
    let v = unsafe { Box::from_raw(v.cast::<Held>()) };
    unsafe { &*v.probe }
        .states_freed
        .fetch_add(1, Ordering::Relaxed);
}
unsafe extern "C" fn predict(
    ud: *mut c_void,
    obs: *const RLMeshValue,
    ctx: *const RLMeshPredictContext,
    out: *mut *mut RLMeshValue,
) -> i32 {
    let p = unsafe { &*ud.cast::<Probe>() };
    p.predicts.fetch_add(1, Ordering::Relaxed);
    if p.fail.load(Ordering::Relaxed) {
        unsafe {
            *out = into_handle(Value::Int(0));
            crate::model::rlmesh_callback_set_error_class(8, c"bad observation".as_ptr());
        }
        return RLMeshStatus::Type as i32;
    }
    if let Some(c) = unsafe { ctx.as_ref() } {
        assert_eq!(c.struct_size, std::mem::size_of::<RLMeshPredictContext>());
        assert!(c.has_episode_seed && c.has_predict_seed);
        assert_eq!(
            c.predict_seed,
            rlmesh::predict_seed(c.episode_seed, c.predict_index)
        );
        p.seeds.lock().unwrap().push(c.episode_seed);
        let mut ptr = null_mut();
        if !unsafe { rlmesh_episode_state_get(c.state, c"held".as_ptr(), &mut ptr) } {
            assert_eq!(c.predict_index, 0);
            ptr = Box::into_raw(Box::new(Held { probe: p, index: 0 })).cast();
            assert_eq!(
                unsafe {
                    rlmesh_episode_state_set(c.state, c"held".as_ptr(), ptr, Some(free_state))
                },
                RLMeshStatus::Ok
            );
            assert_eq!(
                unsafe { rlmesh_episode_state_set(c.state, c"null".as_ptr(), null_mut(), None) },
                RLMeshStatus::Ok
            );
        }
        let held = unsafe { &mut *ptr.cast::<Held>() };
        assert_eq!(held.index, c.predict_index);
        held.index += 1;
        let mut null_value = ptr;
        assert!(unsafe { rlmesh_episode_state_get(c.state, c"null".as_ptr(), &mut null_value) });
        assert!(null_value.is_null());
        assert_eq!(unsafe { rlmesh_episode_state_len(c.state) }, 2);
    }
    assert_eq!(
        unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(obs)
        }
        .ok()
        .unwrap()
        .as_int()
        .unwrap(),
        0
    );
    unsafe {
        *out = into_handle(Value::Int(0));
    }
    0
}
unsafe extern "C" fn end(ud: *mut c_void, _id: *const c_char) -> i32 {
    unsafe { &*ud.cast::<Probe>() }
        .ends
        .fetch_add(1, Ordering::Relaxed);
    0
}
unsafe extern "C" fn close(ud: *mut c_void) -> i32 {
    unsafe { &*ud.cast::<Probe>() }
        .closes
        .fetch_add(1, Ordering::Relaxed);
    0
}
unsafe extern "C" fn free(ud: *mut c_void) {
    unsafe { &*ud.cast::<Probe>() }
        .frees
        .fetch_add(1, Ordering::Relaxed);
}
fn vt(context: bool) -> RLMeshModelVtable {
    RLMeshModelVtable {
        struct_size: std::mem::size_of::<RLMeshModelVtable>(),
        predict: Some(predict),
        predict_chunk: None,
        predict_batch: None,
        predict_chunk_batch: None,
        preprocess: None,
        preprocess_batch: None,
        on_episode_end: Some(end),
        close: Some(close),
        load: None,
        loaded_native_chunk: None,
        free_user_data: Some(free),
        context_corners: u32::from(context),
        _reserved0: 0,
        spec: RLMeshSpecArg {
            kind: 3,
            spec: null(),
        },
        allow_fusion: true,
        has_native_chunk: false,
        _reserved1: [0; 2],
        native_chunk: 0,
        workflow_edition: null(),
        load_keys: null(),
        load_keys_len: 0,
        reset_options: None,
        loaded_execution_horizon: None,
    }
}
struct Tiny {
    space: Space,
    steps: u32,
}
impl Tiny {
    fn new() -> Self {
        Self {
            space: Discrete::new(4, DiscreteOptions::default()).unwrap().into(),
            steps: 0,
        }
    }
}
impl Env for Tiny {
    fn observation_space(&self) -> Space {
        self.space.clone()
    }
    fn action_space(&self) -> Space {
        self.space.clone()
    }
    fn reset(
        &mut self,
        _seed: Option<i64>,
        _opts: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        self.steps = 0;
        Ok((Value::Int(0), Metadata::new()))
    }
    fn step(
        &mut self,
        _action: Option<Value>,
    ) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        self.steps += 1;
        Ok((Value::Int(0), 1.0, self.steps == 2, false, Metadata::new()))
    }
}
#[test]
fn facade_runs_c_policy_contexts_and_owns_episode_state() {
    let p = Probe::default();
    let mut m = null_mut();
    assert_eq!(
        unsafe {
            rlmesh_model_new(
                &vt(true),
                std::ptr::from_ref(&p).cast_mut().cast(),
                null(),
                &mut m,
            )
        },
        RLMeshStatus::Ok
    );
    let mut env = Tiny::new();
    let Ok(model) = unsafe { &*m }.local("run") else {
        panic!("a local model")
    };
    let result = model
        .run(
            &mut env,
            rlmesh::RunOptions {
                seeds: Some(vec![7, 8]),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(result.num_episodes(), 2);
    assert_eq!(p.predicts.load(Ordering::Relaxed), 4);
    assert_eq!(p.ends.load(Ordering::Relaxed), 2);
    assert_eq!(p.states_freed.load(Ordering::Relaxed), 2);
    assert_eq!(*p.seeds.lock().unwrap(), vec![7, 7, 8, 8]);
    assert_eq!(rlmesh_model_close(m), RLMeshStatus::Ok);
    assert_eq!(p.frees.load(Ordering::Relaxed), 0);
    unsafe {
        rlmesh_model_free(m);
    }
    assert_eq!(p.closes.load(Ordering::Relaxed), 1);
    assert_eq!(p.frees.load(Ordering::Relaxed), 1);
}
#[test]
fn a_callback_error_keeps_its_class_and_a_slot_gets_a_context_by_default() {
    let p = Probe::default();
    let mut m = null_mut();
    assert_eq!(
        unsafe {
            rlmesh_model_new(
                &vt(false),
                std::ptr::from_ref(&p).cast_mut().cast(),
                null(),
                &mut m,
            )
        },
        RLMeshStatus::Ok
    );
    let mut env = Tiny::new();
    let seeded = || rlmesh::RunOptions {
        seeds: Some(vec![3]),
        ..Default::default()
    };
    let Ok(model) = unsafe { &*m }.local("run") else {
        panic!("a local model")
    };
    model.run(&mut env, seeded()).unwrap();
    assert!(!p.seeds.lock().unwrap().is_empty());
    p.fail.store(true, Ordering::Relaxed);
    let error = model.run(&mut env, seeded()).unwrap_err();
    assert_eq!(error.class(), rlmesh::ErrorClass::TypeError);
    assert!(error.to_string().contains("bad observation"));
    unsafe {
        rlmesh_model_free(m);
    }
}
