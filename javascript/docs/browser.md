# Robots in a page

Status: unreleased. The page's client needs `rlmesh-gateway`, which is behind the `gateway` cargo
feature. CI builds and tests the gateway, not this client. Build both from source to try them. The API
may change.

A page watches a robot, and takes it over from the model that drives it. This one shows a camera and
gauges for the joints:

```ts
// Shows a robot's camera and its joints.
import { connect } from "rlmesh";
import { deskArm } from "../../desk-arm/desk-arm.ts";
import { find } from "../find.ts";

const status = find("#status", HTMLOutputElement);
const gauges = document.querySelectorAll("meter");

const session = await connect({ priority: "observer" });
const { camera, joints } = await session.robot(deskArm);

camera.show(find("#camera", HTMLCanvasElement));

joints.watch(({ pos }) => {
  for (const [joint, angle] of pos.entries()) gauges.item(joint).value = angle;
});

session.onChange(() => {
  status.value = session.ended?.message ?? (session.connected ? session.mode : "Reconnecting");
});
```

And this one lets a person take the arm:

```ts
// Lets a person take a robot's arm: a slider for each joint, and an emergency stop.
import { connect } from "rlmesh";
import { deskArm } from "../../desk-arm/desk-arm.ts";
import { find } from "../find.ts";

const status = find("#status", HTMLOutputElement);
const problem = find("#problem", HTMLParagraphElement);
const panel = find("#joints", HTMLFieldSetElement);
const sliders = panel.querySelectorAll("input");
const takeButton = find("#take", HTMLButtonElement);
const stopButton = find("#stop", HTMLButtonElement);

const session = await connect({ priority: "operator" });
const { camera, joints } = await session.robot(deskArm);

camera.show(find("#camera", HTMLCanvasElement));
joints.watch(followArm);
session.onChange(render);

panel.oninput = drive;
takeButton.onclick = () => takeOrGiveBack().catch(report);
stopButton.onclick = () => session.estop("from the page").catch(report);

function render() {
  const holder = joints.yours ? "you" : (joints.holder ?? "nobody");
  status.value =
    session.ended?.message ??
    (session.connected ? `${session.mode}, held by ${holder}` : "Reconnecting");
  takeButton.textContent = joints.yours ? "Give it back" : "Take the arm";
  panel.disabled = !joints.yours;
}

async function takeOrGiveBack() {
  problem.textContent = "";
  if (joints.yours) return joints.release();
  await joints.take();
  drive();
}

function drive() {
  joints.drive(Array.from(sliders, (slider) => slider.valueAsNumber));
}

/** The sliders show where the arm is, until they are what moves it. */
function followArm({ pos }: { pos: Float64Array }) {
  if (joints.yours) return;
  for (const [joint, angle] of pos.entries()) sliders.item(joint).valueAsNumber = angle;
}

function report(error: Error) {
  problem.textContent = error.message;
}
```

[The demo](../../examples/javascript/web/README.md) has their HTML and CSS, and a version in React. Start
it with `mise run demo:web`, which prints a link to each page. The page's token is in the link, and
`connect()` finds it. From another origin, or in Node, pass both: `connect({ url, token })`.

## Find the parts

`session.robot(deskArm)` gives the parts of a robot by the names in its description. It waits for the
robot to join, for as long as `connect`'s `timeoutMs`. It rejects when the robot in the session is not as
described, and says where they differ.

A page that does not know its robot reads `session.parts`, a `Map` from path, such as `desk-arm/joints`, to
the same parts. Each has its `info`: `kind`, `hz`, `names`, `fields`, and how it is commanded.

A part lasts as long as the session. When its robot leaves, `present` is false. When the robot comes back,
everything that watches it goes on.

## Read a part

| Call                       | Gives                                                                                         |
| -------------------------- | --------------------------------------------------------------------------------------------- |
| `camera.show(canvas)`      | The newest image on a canvas, at the camera's size. Returns how to stop                       |
| `part.watch(show)`         | The newest value, at most once for each frame that the screen shows. Returns how to stop      |
| `part.samples({ signal })` | Every sample in order, for `for await`. Each has its `value`, `seq`, `capturedAt` and `ageMs` |

A joint set's value is an object by field, such as `{ pos }`. A gripper's is a number, and a camera's has a
`bitmap`, ready to draw, and the image's `bytes`. The bitmap is yours until the next image.

`{ played: true }` reads the commands that the robot plays, in place of what it senses. The sample's `mode`
then says what it does with them.

A loop over `samples()` that falls behind loses the oldest, counted in `dropped`. It keeps 1 camera image,
or 1024 other samples, and `maxQueue` changes that. The loop ends when you leave it, or `signal` aborts. It
throws when the session fails or ends.

## Take a part

| On a part              | Meaning                                                                          |
| ---------------------- | -------------------------------------------------------------------------------- |
| `take()`               | Take command of it. Rejects when somebody of the same or a higher class has it   |
| `yours`, `holder`      | Whether you have it, and the name of who does                                    |
| `drive(value, { hz })` | Repeat this command until the next one, 10 to 1000 times a second. Default: 100  |
| `release()`            | Give it back                                                                     |
| `lost`                 | Why it is no longer yours, when you did not release it: a `cause` and a `reason` |

The robot makes the part safe when commands stop.

A connection takes parts at its `priority`: `model` by default. `operator` takes a part from a model, and
needs a gateway started with `--max-priority operator`. `observer` takes nothing.

`session.arm()`, `disarm()`, `rearm(robot)` and `estop(reason)` do what they do for
[a robot](node.md#arm-and-stop), for the whole session. An e-stop from a page is cleared by a robot on the
machine that hosts the session.

## Render what changes

`session.onChange(render)` calls `render` at once, and again whenever something changes that a page can
read: `mode`, `connected`, `ended`, the parts, who holds them, and which are yours. It returns how to stop.

In React, one hook covers it:

```ts
import { useSyncExternalStore } from "react";
import type { Session } from "rlmesh";

/** Renders the component again whenever the session, or a part in it, changes. */
export function useSession(session: Session) {
  useSyncExternalStore(session.onChange, () => session.changes);
}
```

| Event                         | What happens                                                                                                                       |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| The connection drops          | `connected` is false, and the client connects again by itself. Readers go on. Your parts are `lost`, and the robot makes them safe |
| Another robot joins or leaves | You keep your parts and go on driving them. A part driven by velocity or torque is told to be safe until the next command arrives  |
| A robot leaves                | Its parts are not `present`, and those of yours are `lost`                                                                         |
| The session ends              | `ended` says why, with the code `ENDED`, and open loops throw it                                                                   |
| A background Worker crashes   | `ended` has the code `WORKER`, and open loops throw it. Load the page again                                                        |

Refusals and failures are an [`RLMeshError`](node.md#errors) with a `code`. In a page they can also be
`DISCONNECTED`, `ENDED`, `TOKEN`, `WORKER`, and `NOT_YOURS`, for driving a part you do not have.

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

## Pair a browser

Both `rlmesh` binaries in a browser pairing need the `gateway` feature: the one that runs
`pair --browser`, and the robot's rlmeshd, which refuses a browser pairing without it.

```sh
cargo build --release -p rlmesh-cli --features gateway
```
