# rlmesh

RLMesh robots in JavaScript.

> Experimental: the API may change in any 0.x release.

The 0.2 releases do not publish this package to npm. Build it from source as
[the Node binding](https://github.com/ArenaX-Labs/rlmesh/blob/main/javascript/docs/node.md#build-and-test)
describes.

- **In Node 22+ and Electron**, put a robot on a session with `Robot`, over a native
  addon built with `mise run build:javascript:native`.
- **In a page**, watch a robot and take it over with `connect()`, through
  `rlmesh-gateway`.
- **Models run in Python.**

Docs: [robots in Node](https://github.com/ArenaX-Labs/rlmesh/blob/main/javascript/docs/node.md)
and [robots in a page](https://github.com/ArenaX-Labs/rlmesh/blob/main/javascript/docs/browser.md).
