# The gateway

`rlmesh-gateway` lets web pages into a robot session. It is behind the `gateway` cargo feature.

## Security model

It is locked down by default (`crates/rlmesh-session/src/gateway/security.rs`):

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
