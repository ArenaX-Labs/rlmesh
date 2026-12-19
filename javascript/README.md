# rlmesh

RLMesh real-time sessions (protocol v2) for Node and the browser.

> Experimental: the API may change in any 0.x release.

The 0.2 releases do not publish this package to npm. Build it from source as
[the Node binding](https://github.com/ArenaX-Labs/rlmesh/blob/main/javascript/docs/node.md#building-and-testing)
describes.

- **Node 22+ and Electron** run a session host, robots and controllers in-process
  over a native addon, built with `mise run build:javascript:native`.
- **Browsers** join a session through `rlmesh-gateway` with `connect()`, over
  the session core compiled to wasm.

Docs: [the Node binding](https://github.com/ArenaX-Labs/rlmesh/blob/main/javascript/docs/node.md)
and [the browser binding](https://github.com/ArenaX-Labs/rlmesh/blob/main/javascript/docs/browser.md).
