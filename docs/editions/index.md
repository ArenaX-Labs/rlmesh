# Workflow Editions

A workflow edition is a participant's own defaults, named `YYYY.MM`: the values it would otherwise hardcode, such as the episode step bound it asks a driver to apply, the reset option that carries the trial ordinal, and how its lanes are served. It works like Rust's `edition` or Home Manager's `home.stateVersion`: an author writes down the edition they wrote against and leaves it until they choose to move it.

Editions answer a different question than the wire. The protocol generation (`rlmesh-realtime-v1`) and the session wire revision decide whether two builds can talk at all (see [compatibility](https://rlmesh.dev/docs/releases/compatibility/)). An edition decides a participant's defaults once they do.

## Declaring an Edition

Declare the edition on the environment or model type:

```python
import rlmesh


class MyEnv(rlmesh.EnvFactory):
    # What rlmesh.current_workflow_edition() printed on the build you
    # authored against. Leave it here until you deliberately move it.
    edition = "2026.12"

    def make(self): ...
```

| Language  | Where the declaration goes                                                                                           |
| --------- | -------------------------------------------------------------------------------------------------------------------- |
| Python    | `edition` on an `EnvFactory` or `Model` subclass                                                                     |
| Rust      | `fn edition()` on `EnvFactory` or `Policy`                                                                           |
| C and C++ | `workflow_edition` in the factory attributes, the model vtable or the serve options; C and C++ keep that name in 0.2 |

The older Python and Rust name, `workflow_edition`, is still accepted. Setting both to different editions is an error that names both. The describe label and the handshake carry the resolved edition under `workflow_edition`, because other software reads it by that name.

An edition is local. A participant never reads another participant's edition to decide what to do, and never refuses a peer for its edition (see [applying defaults](#applying-defaults)). A blank value declares nothing. The declaration is validated when the participant runs, serves or is described, and every language resolves it the same way.

A participant that declares nothing runs at the oldest edition its build knows, never the newest. Adding an edition therefore never moves an undeclared participant; it stays where it was until its author declares the new one. `rlmesh.current_workflow_edition()` names the newest edition, the one to write in new source. When the oldest and newest differ, an undeclared participant is told once which edition it runs at and which one to declare.

`rlmesh describe` stamps the resolved edition into the image's describe label at build time, so an image always carries one. Nothing at deploy time changes it: no environment variable or flag overrides an edition.

## What an Edition Page Contains

Each edition has one page in this section. It lists only the defaults that edition sets, each backed by a value or switch in the code and a test that pins it. How the library behaves otherwise belongs in the reference and specification documents, not on an edition page.

## Applying Defaults

A participant never reads another participant's edition to decide what to do. It reads the values the other participant publishes. An edition decides only what a participant publishes, and what it does itself, when its author did not say.

An env publishes its `driver_defaults`: what a driver assumes for this env when the run does not say otherwise. The env fills them from its declared edition, and sends them with its handshake and in its describe envelope. The describe label states them for the env's default serving shape. A running env's handshake states them for the shape it is served in, and a driver uses the handshake.

| Field                       | What the driver does with it                                                                                                                                                                                         |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `default_max_episode_steps` | When the run sets no bound: truncates an episode at this many steps if the driver issues the env's resets, and fails the run at this many steps if the env issues its own, since the driver cannot truncate it then. |
| `trial_index_option_key`    | Sends the trial ordinal under this reset option, when the env declares that option.                                                                                                                                  |
| `driver_resets`             | Issues the env's resets when `true`. The env leaves them to itself when `false`.                                                                                                                                     |
| `success_info_keys`         | Reads an episode's outcome from the first of these `info` keys that holds a bool or a number.                                                                                                                        |

A driver applies what the env publishes. An env built before these values were published sends none, and a driver applies the 2026.12 values to it, deciding `driver_resets` from the env's autoreset mode. Those are the values every such env used, and they stay the fallback when later editions are added.

All four are always present and never null. An edition that wants no effective step bound publishes a large one. These four fields are permanent. A later edition may add an optional field, but it may not drop one of these or change its type, because every build from the release that introduced them requires them.

An edition name a participant does not know is never a reason to refuse it: the name travels as information. Published values that do not parse are a reason. A driver refuses an env whose `driver_defaults` is not an object, or has a missing or malformed field, naming it. A participant still refuses its own declaration of an edition its build does not know, when it serves or is described.

Everything else an edition decides stays with the participant that declares it.

`rlmesh check-image` warns about an image whose edition the target does not know, older or newer. A runtime that reads published driver defaults runs it on those values. A runtime from before they were published refuses an edition it does not know.

## Adding a Default

Before you add a default to an edition, decide who applies it.

| Who applies it                                              | What it needs                                                         |
| ----------------------------------------------------------- | --------------------------------------------------------------------- |
| The other side, on this participant's behalf                | A field in what this participant publishes, such as `driver_defaults` |
| The other side, as behaviour this participant needs from it | A capability declared at the handshake                                |
| This participant itself                                     | Nothing on the wire: it reads its own edition                         |

## When a New Edition Is Created

Only when a default actually changes. A new feature, field or capability is not an edition, and neither is a bug fix: an implementation that deviates from its edition's page has a bug. A new edition sets its own value for every per-edition switch, such as the lane default, and its page lists what it changes.

## Lifecycle: Provisional, Then Sealed

An edition is **provisional** until the first stable release that ships it **seals** it: its spec document becomes immutable (enforced by checksum), and any later change to a default is a new edition. Sealed editions stay known to every later release of their line.

```mermaid
stateDiagram-v2
    [*] --> Provisional
    Provisional --> Sealed: first stable release
    Sealed --> Sealed: spec immutable, known through its release line
```

A released edition is never removed. A participant that declares no edition runs at the oldest one its build knows, so removing that edition would change what every undeclared participant runs at. The one exception is the 0.1 edition: 0.2 drops `2026.06` because it replaces the 0.1 gRPC protocol with realtime sessions; see [upgrading from 0.1](https://rlmesh.dev/docs/start/upgrading/). `[workflow.dropped_editions]` in `rlmesh.toml` records it with that reason, and the record stays so its spec checksum is still verified.

## Enforcement

`rlmesh.toml` records the current edition and each edition's `status` (`provisional` or `sealed`) and `spec` path; a sealed edition also records `sealed_in` and `spec_sha256`. `scripts/check_rlmesh_policy.py` checks that the `Edition` enum in `crates/rlmesh-proto` knows exactly the recorded, undropped editions and runs at the current one, verifies sealed spec checksums, pins sealed records against the last `v*` release tag, and rejects provisional editions in a stable release. Checksums use BOM-free UTF-8, LF line endings and exactly one trailing newline.

## Editions

- [2026.12](2026.12.md) (provisional; seals at 0.2.0). The 0.2 prereleases called it `2026.10`.
- [2026.06](2026.06.md) (sealed at 0.1.0; dropped in 0.2); [post-release errata](2026.06-errata.md)
