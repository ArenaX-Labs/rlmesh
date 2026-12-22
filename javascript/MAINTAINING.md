# Maintaining the JavaScript binding

## Where things are

| Path                 | What it is                                                                                                                  |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `src/`               | The package. `node.ts` and `browser.ts` are what each side exports                                                          |
| `native/`            | The Node addon (`rlmesh-node`), over the public `rlmesh` crate for environments and models, and `rlmesh-session` for robots |
| `wasm/`              | The page's core (`rlmesh-wasm`), over `rlmesh-protocol` alone                                                               |
| `src/managed/`       | `rlmesh/managed`. `mise run generate:javascript` writes `gen/` from the platform's public API                               |
| `docs/`, `README.md` | For users. Every program in them is a file in `examples/javascript`, and a test compares the two                            |

`src/addon.ts` holds the types of everything the addon gives. The addon calls the program's functions through
`toNativeCallback` in `src/callbacks.ts`. That never throws: it gives the addon a value, or an error's name and
message, and `run` keeps the error itself to throw it again.

A page has three background workers, one for each connection to the gateway. `src/messages.ts` is what they and the
page say to each other, `src/control-worker.ts` holds the leases and sends the commands, and `src/stream-worker.ts`
reads the parts.

`mise run generate:javascript` regenerates `src/managed/gen` from
`https://api.rlmesh.dev/openapi.yaml` (or a contract file given as its
argument), keeping only the public paths and fields and the first sentence of
each description. It fails, changing nothing, when wording about how the
platform runs evaluations would reach the generated code.

## Build and test

```sh
mise run build:javascript          # the package, with the wasm that pages need
mise run build:javascript:native   # the addon, into javascript/dist
mise run test:javascript           # wasm, size, type and unit checks
mise run test:javascript:native    # what Node does, against Python too, and the examples (needs `mise run setup:python`)
mise run test:javascript:e2e       # the page's client under Node, against a real gateway and Node robots
mise run test:javascript:demo      # the demo's pages in Firefox, with a person's clicks and a frozen page. Fails without Firefox
mise run demo:web                  # the pages, for a look
```

CI runs `test:javascript` and `test:javascript:native` on pull requests that change the binding or its examples.
It does not run them for a change to the shared Rust alone.

The package loads the addon in `RLMESH_NATIVE` if that is set, else `dist/rlmesh.{platform}-{arch}.node`, else
the package `@rlmesh/{platform}-{arch}`. It refuses an addon of another version.

`setup:javascript` installs the tools in `javascript/mise.toml`, the wasm32 Rust target and the npm
dependencies of the package and its examples. The wasm-bindgen tool must be the version that `Cargo.toml` pins.
The wasm may weigh 112 KiB gzipped. `check:sans-io` keeps clocks, threads and IO out of `rlmesh-protocol`, which
the wasm is built from.
