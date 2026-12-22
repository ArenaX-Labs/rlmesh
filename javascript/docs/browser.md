# Robots in a page

Status: unreleased. The browser client needs `rlmesh-gateway`, which is behind the
`gateway` cargo feature. CI builds and tests the gateway, not this client. Build both
from source to try them. The API may change.

A page watches a robot, and takes it over from the model that drives it. This one
shows the camera, a slider for each joint and an emergency stop:

```ts
// Watch a robot and take its arm: the camera, one slider per joint, and an emergency stop.
import { connect, type Lease } from "rlmesh";

const ARM = "arm7/arm";
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const session = await connect(undefined, { priority: "operator" });
let lease: Lease | undefined;

const joints = session.parts.get(ARM)!.command!.fields[0]!.length;
const sliders = Array.from({ length: joints }, () => {
  const slider = Object.assign(document.createElement("input"), {
    type: "range",
    min: "-1.5",
    max: "1.5",
    step: "0.01",
  });
  slider.oninput = () =>
    lease?.drive(
      sliders.map((s) => s.valueAsNumber),
      { hz: 100 },
    );
  $("joints").append(slider);
  return slider;
});

$("take").onclick = async () => {
  if (lease?.active) return lease.release();
  $<HTMLButtonElement>("take").disabled = true;
  try {
    lease = await session.lease(ARM);
  } catch (e) {
    $("status").textContent = String(e);
    return;
  } finally {
    $<HTMLButtonElement>("take").disabled = false;
  }
  lease.drive(
    sliders.map((s) => s.valueAsNumber),
    { hz: 100 },
  );
  show();
  $("status").textContent += `, given up: ${(await lease.ended).reason}`;
  show();
};
$("stop").onclick = () =>
  session.estop("the page").catch((e) => ($("status").textContent = `NOT STOPPED: ${e.message}`));

function show() {
  $("take").textContent = lease?.active ? "Give it back" : "Take the arm";
  $("status").textContent =
    `${session.connected ? session.mode : "reconnecting"}, held by ${session.parts.get(ARM)?.holder ?? "nobody"}`;
}
session.onChange(show);
show();

void (async () => {
  const canvas = $<HTMLCanvasElement>("camera");
  for await (const { image } of session.subscribe("arm7/scene/cam")) {
    if (!image) continue;
    canvas.width = image.width;
    canvas.height = image.height;
    canvas.getContext("2d")!.drawImage(image, 0, 0);
    image.close();
  }
})();

// The sliders follow the arm until you hold it.
for await (const { data } of session.subscribe(ARM, { maxQueue: 1 })) {
  if (!lease?.active) sliders.forEach((s, i) => (s.valueAsNumber = data[i]!));
}
```

`index.html`:

```html
<!doctype html>
<meta charset="utf-8" />
<title>arm7</title>
<style>
  body {
    font: 16px system-ui;
    max-width: 640px;
    margin: 2rem auto;
  }
  canvas,
  input {
    width: 100%;
  }
</style>
<canvas id="camera"></canvas>
<p id="status">connecting</p>
<div id="joints"></div>
<button id="take">Take the arm</button>
<button id="stop">Emergency stop</button>
<script type="module" src="main.js"></script>
```

Build and open it with `mise run demo:web`, which runs an example robot and prints
the page's link. The page's token is in the link, and `connect()` finds it. From
another origin, or in Node, pass both: `connect(url, { token })`.

## Read a part

`session.parts` is a `Map` from path, such as `arm7/arm`, to a part: its `kind`,
`hz`, `fields`, how it is commanded, and who holds it. `subscribe(path)` reads its samples:

```ts
for await (const sample of session.subscribe("arm7/arm")) plot(sample.data);
```

| Sample                | Meaning                                                                                        |
| --------------------- | ---------------------------------------------------------------------------------------------- |
| `data`                | Every field's numbers, one after another, or an image's bytes. Yours to keep                   |
| `image`               | A camera's image as an `ImageBitmap`, in browsers. Call `close()` on it when you have drawn it |
| `text`                | A text part's string                                                                           |
| `capturedAt`, `ageMs` | When the robot took it, and its age on arrival, on this machine's clock                        |
| `mode`                | With `{ applied: true }`: what the robot does with its commands                                |

`{ applied: true }` reads the commands the robot plays in place of its sensors.
A reader that falls behind loses the oldest samples, counted in `dropped`. It
keeps 1 camera image, or 1024 other samples, and `maxQueue` changes that. For a gauge
of a fast part, use `maxQueue: 1`.

Leaving the loop, `close()` or an aborted `signal` ends a subscription. So does the
robot leaving. The loop throws when the session fails or ends.

## Take a part

`lease(path)` takes command of one part, and `drive(values, { hz })` repeats a
command until the next one, 10 to 1000 times a second. The robot stops the part
when commands stop.

- A connection takes parts at its `priority`: `model` by default. `operator` takes a
  part from a model, and needs a gateway started with `--max-priority operator`.
  `observer` takes nothing.
- `lease.ended` settles when the lease ends, with a `cause`: `released`, `taken`,
  `disconnected` or `closed`.
- `release()` gives the part back.

`arm()`, `disarm()`, `rearm(robot)` and `estop(reason)` do what they do for
[a robot](node.md#arm-and-stop), for the whole session. An e-stop from a page
is cleared by a robot on the machine that hosts the session.

## When something goes away

`onChange(listener)` calls you when the mode, the parts, who holds them, or the
connection changes.

| Event                         | What happens                                                                                                                                      |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| The connection drops          | `connected` is false, and the client connects again by itself. Subscriptions go on. Leases end, and the robot stops those parts                   |
| Another robot joins or leaves | The page keeps the parts it holds and goes on driving them. A part driven by velocity or torque is told to be safe until the next command arrives |
| A robot leaves                | Its parts go. Their subscriptions and leases end                                                                                                  |
| The session ends              | `closed` settles with `ENDED`, and open loops throw it                                                                                            |
| A background Worker crashes   | `closed` settles with `WORKER`, and open loops throw it. Load the page again                                                                      |

Refusals and failures are a [`SessionError`](node.md#errors) with a `code`. This client adds
`DISCONNECTED`, `ENDED`, `CLOSED`, `TOKEN`, `LEASE_HELD`, `LEASE_ENDED` and `WORKER`.

## How it connects

A page has no raw TCP or UDP, so it reaches a session through `rlmesh-gateway`. It
opens three WebSockets, each in a Worker of its own: `/control` for leases,
commands and heartbeats, `/state` for most parts, and `/bulk` for cameras. A camera
can then delay only itself.

- **The gateway is not an authority.** Each page is a participant of its own. The
  session's host grants its leases, and the robot checks its commands.
- **The page sends its own heartbeats**, every 50 ms. When they stop, the host ends the
  page's leases after 250 ms by default.
- **A command is timed.** Each one carries its values twice, one period apart, on
  the session's clock, and is void after both. One late message does not stop the
  robot.
- **The session's rules run in wasm.** `javascript/wasm` compiles
  `rlmesh-protocol`: the wire, the clock, the lease rules and the rules for dropping
  stale samples.

## Security model

`rlmesh-gateway` exposes a robot session to web pages, so it is locked down
by default (`crates/rlmesh-session/src/gateway/security.rs`):

- **Bind:** `127.0.0.1` by default. A non-loopback `--bind` refuses to
  start without TLS (a token would cross the network in the clear) unless
  `--insecure-http` says so. A browser on another machine runs a gateway
  of its own, on its own loopback, rather than
  reaching the robot's.
- **Token:** every socket needs one: there is no tokenless loopback, and
  the gateway refuses to start with no token to accept. The client offers
  the WebSocket subprotocols `rlmesh.v2, rlmesh.token.<token>`; the gateway
  selects `rlmesh.v2`, never echoes or logs the token, and keeps only
  hashes of tokens. A subprotocol rather than a `?token=` query: URLs end
  up in access logs, proxy logs, tracing spans and resource-timing entries,
  the `Sec-WebSocket-Protocol` header normally does not. A token is one of:
  - **this machine's page token**, from `RLMESH_GATEWAY_TOKEN` or
    `--token-file` (never a command-line value: argv is world-readable),
    RFC 7230 token characters, at least 16 long. Whoever starts the
    gateway mints it and opens the page as `http://127.0.0.1:P/#t=…`: the
    fragment never reaches a server or its logs, and `connect()` moves it
    to `sessionStorage` and out of the URL. Its browsers attach with the
    gateway's own credential (the session address's key: device `local`
    on the robot's machine, or this machine's pairing), at
    `--max-priority` at most;
  - **a paired browser token**: `rlmesh pair HOST --browser [--name NAME]`
    on the machine whose gateway serves the browser pairs it with the
    robot's rlmeshd as machines pair: it shows a code, the
    owner types `rlmesh pair approve CODE [--max CLASS]` on the robot, and
    rlmeshd enrolls a device of `kind = "browser"` (default cap `model`,
    or `observer`), with its own `parts` and `verbs` (`rlmesh devices
allow`). This machine keeps the device's key and the token's hash in
    `~/.config/rlmesh/browsers.toml` (`--browsers`), which the gateway
    reads at every upgrade, and the command prints the page URL with the
    token once. The gateway attaches that browser under the device's key,
    so the host applies its cap, parts and verbs, and `rlmesh devices
revoke` detaches exactly that browser.
- **Origin:** an allowlist, by default the origins the gateway serves its
  own page from, computed from the bind address and port, never from the
  request's `Host` (so DNS rebinding, `evil.example` resolving to
  127.0.0.1, does not pass). `--allow-origin` adds origins and `'*'` allows
  any. A request without an `Origin` is not a browser page (Node's
  `WebSocket` sends none); the token still applies to it.
- **What a connection may do:** at most `--max-message-bytes` per inbound
  message and frame (64 KiB) and `--max-subscriptions` per data connection
  (32; duplicates ignored). Its participant attaches at most at
  `--max-priority` (`model` by default) and its token's device's cap.
  Heartbeats and chunks must name the connection's own
  participant, and only `GrantLease`, `ReleaseLease`, `Arm`, `Rearm`, `Disarm`
  and `Estop` are forwarded (declaring parts, bindings or acknowledgements is
  refused).
- **Refusals carry their reason.** A browser cannot read the status of a
  refused WebSocket upgrade, so the gateway completes a refused upgrade and
  closes it at once, before any route sees it: `4401` for the token, `4403`
  for the origin. A participant the host refuses closes its socket the same
  way: `4401` for a key it doesn't know (`UNAUTHENTICATED`: a revoked
  token), `4403` above the device's cap (`NOT_AUTHORIZED`). `connect()`
  rejects at once with `TOKEN` or `FORBIDDEN`, and the socket does not retry.
- **TLS:** `--tls-cert` and `--tls-key` serve https and wss with rustls (the
  aws-lc-rs provider) on the same port; handshakes run off the accept loop with a
  10 s timeout. Pages are served with COOP, COEP and CORP.

## Running it

Both `rlmesh` binaries in a browser pairing need the feature: the one that
runs `pair --browser`, and the robot's rlmeshd, which refuses a browser
pairing without it.

```sh
cargo build --release -p rlmesh-cli --features gateway
```

The demo and the tests build what they need:

```sh
mise run demo:web     # the example robot and the gateway; open the http://127.0.0.1:18080/#t=… it prints
mise run test:javascript      # wasm tests under Node, the .wasm checks, strict tsc, unit tests
mise run test:javascript:e2e  # the client under Node, against real robots and a real gateway
mise run check:sans-io
```

The tools (wasm-bindgen 0.2.129, which must equal the crate pin, and
binaryen's wasm-opt) are scoped in `javascript/mise.toml` with their own
tool lock, like the C# tools: `setup:javascript` installs them, the wasm32 Rust target
and the npm dev dependencies, and no other check needs them.

The sans-IO crate (`rlmesh-protocol`: the wire, the spec and the state
machines) carries its own `clippy.toml` that bans `Instant::now`,
`SystemTime::now`, `thread::spawn` and `thread::sleep` (clippy does not merge
config files, so it repeats the workspace settings). `check:sans-io` builds it for wasm32-unknown-unknown,
runs clippy with those bans denied, and refuses an IO dependency (tokio, mio,
socket2, zenoh, tonic, hyper, async-std, getrandom, wasm-bindgen, js-sys,
web-sys, libc) on the wasm target.
