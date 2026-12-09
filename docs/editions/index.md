# Workflow editions

A workflow edition is a participant's own defaults, named `YYYY.MM`. They are the values it would otherwise hardcode. Examples are the episode step bound it asks a driver to apply, the reset option that carries the trial ordinal, and how its lanes are served.

You write down the edition you wrote against and leave it until you choose to move it. Rust's `edition` and Home Manager's `home.stateVersion` work the same way.

Editions answer a different question than the wire. The protocol generation and the session wire revision decide whether two builds can talk at all. See [compatibility](https://rlmesh.dev/docs/releases/compatibility/). An edition decides a participant's defaults once they do.

## Declaring an edition

Declare the edition on the environment or model type:

```python
import rlmesh


class MyEnv(rlmesh.EnvFactory):
    # What rlmesh.current_workflow_edition() printed on the build you
    # authored against. Leave it here until you deliberately move it.
    edition = "2026.12"

    def make(self): ...
```

| Language | Where the declaration goes                                           |
| -------- | -------------------------------------------------------------------- |
| Python   | `edition` on an `EnvFactory` or `Model` subclass                     |
| Rust     | `fn edition()` on `EnvFactory` or `Policy`                           |
| C        | `workflow_edition` in the factory attributes or the model vtable     |
| C++      | The static `workflow_edition()` method on the factory or policy type |

In Python and Rust, `workflow_edition` is another name for `edition`. Both names work, and neither is deprecated. One class that sets both to different editions is an error that names both values. Python raises it when the class is defined. Rust raises it when the factory or policy runs, serves or is described. C and C++ use only `workflow_edition`.

The describe label and the handshake carry the resolved edition under `workflow_edition`, because other software reads it by that name.

In Python, a plain environment and a policy that `Model(policy)` wraps declare an edition the same way, with an attribute on their type. On a type that is not an `EnvFactory` or `Model`, `edition` counts only when it has the `YYYY.MM` shape, because the type may use that name for something else. `workflow_edition` counts on any type. In Rust and C, a plain environment declares nothing, and `Model::new` reads the wrapped policy's declaration.

A subclass's declaration wins over its base's, under either name.

A blank value declares nothing. A participant checks its declaration when it runs, serves or is described. Every language resolves it the same way.

An edition is local. A participant built on 0.2 or later never refuses a peer for its edition. See [applying defaults](#applying-defaults).

A participant that declares nothing runs at the oldest edition its build knows, never the newest. Adding an edition never moves an undeclared participant. It stays where it was until you declare the new one. `rlmesh.current_workflow_edition()` names the newest edition, the one to write in new source. When the oldest and newest differ, an undeclared participant is told once which edition it runs at and which one to declare.

`rlmesh describe` stamps the resolved edition into the image's describe label at build time, so an image always carries one. Nothing at deploy time changes it. No environment variable or flag overrides an edition.

## What an edition page contains

Each edition has one page in this section. It lists only the defaults that edition sets. Each one is a value or switch in the code, and a test pins it. How the library behaves otherwise belongs in the reference, not on an edition page.

## Applying defaults

A participant never reads another participant's edition to decide what to do. It reads the values the other participant publishes. An edition decides only what a participant publishes, and what it does itself, when its author did not say.

An environment publishes its `driver_defaults`. They say what a driver assumes for the environment when the run does not say otherwise. The environment fills them from its declared edition. It sends them with its handshake and in its describe envelope. The describe label states them for the environment's default serving shape. A running environment's handshake states them for the shape it is served in, and a driver uses the handshake.

| Field                       | What the driver does with it                                                                                                                                                                                                       |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `default_max_episode_steps` | If the run sets no bound and the driver issues the environment's resets, it truncates an episode at this many steps. If the environment issues its own resets, the driver cannot truncate, so it fails the run at this many steps. |
| `trial_index_option_key`    | Sends the trial ordinal under this reset option, when the environment declares that option.                                                                                                                                        |
| `driver_resets`             | Issues the environment's resets when `true`. The environment leaves them to itself when `false`.                                                                                                                                   |
| `success_info_keys`         | Reads an episode's outcome from the first of these `info` keys that holds a bool or a number.                                                                                                                                      |

A driver applies what the environment publishes. An environment built before these values were published sends none. A driver applies the 2026.12 values to it, and decides `driver_resets` from the environment's autoreset mode. Those are the values every such environment used, and they stay the fallback when later editions are added.

All four fields are always present and never null. An edition that wants no effective step bound publishes a large one. These four fields are permanent. A later edition may add an optional field. It may not drop one of these or change its type, because every build from the release that introduced them requires them.

An edition name a participant does not know is never a reason to refuse it. The name travels as information. Published values that do not parse are a reason. A driver refuses an environment whose `driver_defaults` is not an object, or has a missing or malformed field, and names the field. A participant does refuse its own declaration of an edition its build does not know, when it serves or is described.

Everything else an edition decides stays with the participant that declares it.

`rlmesh check-image` warns about an image whose edition the target does not know, older or newer. A runtime that reads published driver defaults runs the image on those values. A runtime from before they were published refuses an edition it does not know.

## Adding a default

Before you add a default to an edition, decide who applies it.

| Who applies it                                              | What it needs                                                         |
| ----------------------------------------------------------- | --------------------------------------------------------------------- |
| The other side, on this participant's behalf                | A field in what this participant publishes, such as `driver_defaults` |
| The other side, as behaviour this participant needs from it | A capability declared at the handshake                                |
| This participant itself                                     | Nothing on the wire. It reads its own edition.                        |

## When a new edition is created

A new edition is created only when a default changes. A new feature, field or capability is not an edition, and neither is a bug fix. An implementation that deviates from its edition's page has a bug. A new edition sets its own value for every per-edition switch, such as the lane default, and its page lists what it changes.

## Lifecycle: provisional, then sealed

An edition is **provisional** until the first stable release that ships it **seals** it. A sealed edition's page cannot change, and a checksum enforces that. Any later change to a default is a new edition. Sealed editions stay known to every later release of their line.

```mermaid
stateDiagram-v2
    [*] --> Provisional
    Provisional --> Sealed: first stable release
    Sealed --> Sealed: page immutable, known through its release line
```

A released edition is never removed. A participant that declares no edition runs at the oldest one its build knows, so removing that edition would change what every undeclared participant runs at. The one exception is the 0.1 edition. 0.2 drops `2026.06` because it replaces the 0.1 gRPC protocol with realtime sessions. See [upgrading from 0.1](https://rlmesh.dev/docs/start/upgrading/). `[workflow.dropped_editions]` in `rlmesh.toml` records it with that reason. The record stays so the checksum of its page is still verified.

## Enforcement

`rlmesh.toml` records the current edition and, for each edition, its `status` (`provisional` or `sealed`) and its `spec` path. A sealed edition also records `sealed_in` and `spec_sha256`.

`scripts/check_rlmesh_policy.py` checks that:

- the `Edition` enum in `crates/rlmesh-proto` knows exactly the recorded editions that are not dropped, and runs at the current one
- each sealed page matches its checksum
- sealed records match the last `v*` release tag
- a stable release has no provisional edition

Checksums use BOM-free UTF-8, LF line endings and exactly one trailing newline.

## Editions

| Edition               | Status                                                                                |
| --------------------- | ------------------------------------------------------------------------------------- |
| [2026.12](2026.12.md) | Provisional. 0.2.0 seals it.                                                          |
| [2026.06](2026.06.md) | Sealed at 0.1.0 and dropped in 0.2. See its [post-release errata](2026.06-errata.md). |
