# Threat model: real-time sessions on a LAN

What RLMesh's real-time sessions (`rlmesh.realtime`, protocol `rlmesh-realtime-v1`) defend on a home or lab network, and what they don't. **Today** marks behaviour of the current tree, and **0.2** what has to change before the 0.2.0 release. Keep this page in step with the code.

## What is worth protecting

- **Motion.** Who may move a robot: leases, action chunks, arm and disarm, e-stop and its clear.
- **Data.** Camera frames, joint states and recordings.
- **Keys.** The host's identity (`host.key` in its state directory), each device's key, and `local.key`.

## Who is on the network

| Party                        | Holds                                                                                     | Can do                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ---------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Anyone on the LAN            | nothing                                                                                   | See Zenoh traffic and its metadata (key expressions, participant names, timing). Read any part that is only MAC'd, not sealed (`rlmesh host` seals every part beyond loopback unless `--no-seal`; a host inside a process, such as an `EnvServer`, a served model or `rlmesh.realtime.Host`, only MACs). Flood or jam the link. It can't attach: the IK handshake admits only keys in `devices.toml` (plus `local`). Control traffic is encrypted. A liveliness token alone keeps no session: one started for a token stops within 10 s unless an admitted device attaches, and `rlmesh host` hosts at most `--max-sessions` (default 8). It does read the host's signed broadcasts (below). It can also declare a liveliness token under a participant's name, and while that token lives the real participant's process is refused as "already in this session". **0.2:** the name check moves to the host, which knows who attached. |
| A stolen board (ESP32)       | the address its sketch was built with, which carries `local`'s key, and Wi-Fi credentials | Everything `local` can, including the `safety` class: a board joins by the address `rlmesh host` prints, and that address ends in `local`'s key. No entry in `devices.toml` caps it, and `rlmesh devices revoke` can't remove it. Fix: stop `rlmesh host`, delete `local.key` from its state directory so the next start makes a new one, and flash every other board with the new address.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| A paired laptop              | its device key in `~/.config/rlmesh/hosts/`                                               | Attach at `operator` by default: arm, disarm, lease up to `operator`, read every part. A stolen laptop is an operator until it is revoked or its pairing expires (180 days).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `local`                      | `local.key`, or an embedded host's address (`…#key`)                                      | Everything, including the `safety` class. Keep the state directory 0600, and never paste an address with its key into a shared channel.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Another process of this user | an embedded loopback host's key file (`hosts/<ip>-<port>.key`, 0600)                      | Join, by its address alone, any loopback session or env server a process of the same user on this machine runs (an `EnvServer`, a served model), as `local`: step, reset and close its envs, call its models, take leases and send `safety` messages there. That user's processes could already read the hosting process's memory. Other users can't: the file is 0600 in a 0700 directory, and a join refuses a key file it doesn't own or that others can read. A launched host (`RLMESH_HOST_IDENTITY`) and one bound beyond loopback leave no file.                                                                                                                                                                                                                                                                                                                                                                                 |
| Any member                   | its session keys                                                                          | Send an e-stop. Refusing one is never safer, so every member may stop every robot.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

## Served simulated envs and models: the pair channel

An `EnvServer` is no session host. It answers two keys, the handshake and its request key, under
the same address, key, link gate and IK handshake as a session, and admits only `local` (every
holder of its address). Its control messages are always encrypted. The driver's requests and the
env's answers are protected at the level the server offers: `integrity` (nobody can alter or
forge them, but anyone on the network can read them, so treat observations and actions as
visible to the LAN) or `encrypted` (nobody on the network can read them either). By default a
server listening on loopback offers `integrity` and one listening on any other address,
`0.0.0.0` included, offers `encrypted`. Encryption
measured at about twice the cost of integrity-only for payloads of a megabyte and more. A server
takes its level from `ServeOptions(protection=...)` (Rust `ServeOptions::protection`),
`python -m rlmesh.serve --protection`, or else `RLMESH_PAIR_PROTECTION`. A driver refuses a
server offering less than its minimum, naming both levels: `ConnectOptions::min_protection` in
Rust, else `RLMESH_PAIR_MIN_PROTECTION`, else `integrity`.

The handshake runs one crypto suite, chosen per connection. Each side has an allow-list: a server
takes `ServeOptions::suites` in Rust, `python -m rlmesh.serve --suites`, or else
`RLMESH_PAIR_SUITES`; a driver takes `ConnectOptions::suites` in Rust, or else
`RLMESH_PAIR_SUITES`. Unset, both allow `classical` (`Noise_IK_25519_ChaChaPoly_BLAKE2s`) only.
The driver sends its choice and its whole list, and both are bound into the handshake, so a
change on the network fails the handshake. The server accepts only the best suite, by a fixed
ranking, that both lists hold, and states its own list inside the authenticated reply, where the
driver checks the choice again. An attacker can make a connection fail; it cannot make two peers
settle on a weaker suite than both allow. A server's refusal names its list in the clear, which
tells anyone who reaches the handshake key which suites it allows. Requiring a post-quantum key
exchange means a list with no classical suite, on either side; a peer that cannot meet it is
refused by name. Such a key exchange protects only what is encrypted, so a side whose list is all
post-quantum and whose payloads are `integrity` refuses to start unless
`RLMESH_PAIR_ALLOW_PQ_INTEGRITY=1` (Rust `post_quantum_integrity`) says otherwise. No suite here
authenticates against a quantum attacker: every suite authenticates with X25519 keys. Each
connection's suite and level are in the `pair connection opened` log line on both sides, on the
driver's connection and in the server's list of connections.
The experimental suite `x25519-mlkem768-hfs-experimental` exists only in a build with the Rust
feature `x25519-mlkem768-experimental`. The published Python wheel is built without it, so
`classical` is the only suite it has, and naming the experimental one there fails with "is not in
this build". Python has no argument for suites, so a wheel built with the feature takes them from
the environment. To require the experimental suite, set
`RLMESH_PAIR_SUITES=x25519-mlkem768-hfs-experimental` for both sides, `RLMESH_PAIR_PROTECTION=encrypted`
for the server and `RLMESH_PAIR_MIN_PROTECTION=encrypted` for the driver.
It serves one driver at a time. A driver dials under a fresh random name unless its caller gives
an id, and another driver is refused as busy. A driver that gives the id of the live connection
takes it over: the id is a name, not a credential, so any holder of the address that gives it can
do so. A run's env in the caller's process is a direct call and opens nothing.

A served model is a pair server too, with the same keys, gate and protection settings. It serves
many drivers at once, each on a connection of its own with its own keys. Its requests and answers
take the same default, so a model served on loopback with `integrity` sends observations and
actions only over this machine, and one served `integrity` on another address exposes them to
the LAN.
A model never joins an env's session, so no session key is ever sent to it.

## Streams: a MAC is not authenticated per sender

A part's stream key `k_stream` is shared by its publisher and every reader. In `mac` mode (what was called `sign`) a sample is MAC'd under that key, so **any reader of a part can forge its samples and its `_applied` entries**. Sealing encrypts too, but the forgery problem stays: treat a part's readers as able to write its stream, and give a part's `parts` globs only to devices you trust with it. A chunk's key `k_cmd` is the lease holder's and its robot's alone, so commands are not forgeable by other readers. Per-publisher signatures are future work.

## Host broadcasts are signed, not sealed

`host/state` (the authority: roster, leases, mode and why) and `host/health` (each participant's link timing, edge queue and refused chunks, and its observer counters) are signed by the host, so no one can forge them, but anyone on the LAN can read them. Heartbeats and observer reports are sealed to the host; the host relays what observers need in `host/health`. Treat a session's membership and health as visible to the LAN.

## Robots fail safe on their own

An edge holds or goes safe when its lease lapses, its queue runs dry or it loses the host. This needs no message from the network, so cutting a link stops motion rather than freezing the last command. An e-stop latches on the robot, and a reboot keeps the latch (an ESP32 keeps it in NVS).

## Recordings are plaintext on disk

The host records every session, cameras included, into its recordings directory, decrypted and with the permissions your umask gives. Sealing protects the network, not the disk: keep the recordings directory as private as the data in it.

## Out of scope

- A compromised host machine or `local` account.
- Physical access beyond taking a board: JTAG, flash readout of other secrets.
- Radio-level denial of service.
- The supply chain of the toolchains and crates.
- Confidentiality of anything sent in `mac` mode.
