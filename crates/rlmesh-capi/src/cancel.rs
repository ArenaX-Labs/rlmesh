#![allow(unsafe_code)]
use crate::abi::status::{RLMeshStatus, guard};
use crate::border::{Handle, Out};
pub struct RLMeshExtCancelToken(pub(crate) rlmesh::ext::CancelToken);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_cancel_token_new(
    out: Out<*mut RLMeshExtCancelToken>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        out.give(RLMeshExtCancelToken(rlmesh::ext::CancelToken::new()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_cancel_token_clone(
    token: Handle<RLMeshExtCancelToken>,
    out: Out<*mut RLMeshExtCancelToken>,
) -> RLMeshStatus {
    guard(|| {
        out.clear()?;
        let token = token.require("cancel token")?;
        out.give(RLMeshExtCancelToken(token.0.clone()))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_ext_cancel_token_cancel(
    token: Handle<RLMeshExtCancelToken>,
) -> RLMeshStatus {
    guard(|| {
        let token = token.require("cancel token")?;
        token.0.cancel();
        Ok(())
    })
}
crate::abi::free!(rlmesh_ext_cancel_token_free, RLMeshExtCancelToken);
