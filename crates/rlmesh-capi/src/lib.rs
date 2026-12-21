//! Experimental C ABI for RLMesh — a thin `extern "C"` projection of the core
//! model/environment runtime. Errors travel by value to the caller's return
//! thread (the thread-local last-error slot is the final hop only).

mod abi;
mod adapters;
mod binding_api;
mod build;
mod cancel;
mod clock;
mod codec;
mod contract;
mod describe;
mod describe_api;
mod env_api;
mod env_factory;
mod env_server;
mod ffi;
mod model;
mod model_api;
mod recorder;
mod remote_api;
mod run_api;
mod run_hooks;
mod run_read;
mod run_results;
mod space_experimental;
mod space_handle;
mod spaces;
mod value;
mod variant;
mod view;

#[cfg(test)]
mod tests {
    #[test]
    fn old_wrapper_exports_are_removed() {
        let c = include_str!("../include/rlmesh.h");
        let cpp = include_str!("../../../cpp/include/rlmesh.hpp");
        for text in [c, cpp] {
            assert!(!text.contains("rlmesh_ext_legacy_"));
            assert!(!text.contains("RLMeshExtLegacy"));
        }
        assert!(!cpp.contains("RLMESH_TRY"));
        assert!(!cpp.contains("class ValueRef"));
    }
}
