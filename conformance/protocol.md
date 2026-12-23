# The conformance program protocol

A conformance program is a plain dispatcher: the driver (`conformance/driver`) sends it operations, it performs each through its binding's public API, and it replies with what it saw. This page is the whole contract. The reference implementation of every definition here is `conformance/driver/reference.py`; a program's author reads this page, not the driver.

## Transport

- The driver listens on a loopback TCP port and starts the program with `--connect 127.0.0.1:<port>`. The program connects and the conversation is JSON Lines over that socket: one request per line from the driver, exactly one reply per line from the program. The program never uses stdout or stderr for the protocol; the library prints to stdout.
- A request: `{"id": 3, "op": "env.serve", "args": {...}}`.
- A reply is one of:
  - `{"id": 3, "ok": {...}}`
  - `{"id": 3, "error": {"class": "ValueError", "text": "..."}}`: the binding raised. `class` follows the naming rule (the Python class name of the error).
  - `{"id": 3, "unsupported": "<reason>"}`: the program does not implement the operation, or this binding cannot do it. An unknown `op` gets this reply. It never counts as a pass.
- Each scenario runs in a fresh program process. `exit` ends it: the program replies `{"ok": {}}`, closes the socket and exits 0.
- Every wait the driver makes has a deadline: 30 s to connect, 60 s per reply, 30 s for a process to exit. Missing one is a `timeout`, which no binding file can accept.

## Operations

`hello` → `{"binding": "<name>", "ops": [<op names it implements>]}`.

`env.serve {script, address, lanes, vector, close_on_shutdown, tags, options}` builds the scripted env from `script` and serves it in the background with the binding's env server.

- `address` is a session address such as `":0/env"`.
- `lanes` is the number of scripted envs given to one server (1 for a single env); lane `k` uses seed `script.seed + k`.
- `vector: true` builds one vector env of `lanes` lanes instead, in the binding's batched layout.
- `tags`, when set, is the env tags in the JSON form the adapters read and write (`EnvTags.to_dict()` in Python).
- `options`, when set, is `{"close_timeout_seconds": <float>}`, passed as the server's serve options.
- Reply: `{"server": <id>, "address": "<dialable address>"}`.

`server.wait {server, timeout}` → `{"stopped": bool}`. `server.shutdown {server}` → `{}`. `server.contract {server}` → `{"num_envs": int, "id": str}` from the server's own env contract.

`env.report {server}` → `{"lanes": [lane report, ...]}`. A lane report is what that env's callbacks saw:

- `resets`: one entry per reset call, `{"seed": int|null, "options": <value>|null, "trial_index": int|null}`; `trial_index` is read with the binding's trial-index helper.
- `actions`: the digest (below) of each action the env received, in order.
- `closes`: how many times close ran.

`factory.describe {factory}` → `{"describe": <value>}`, the binding's public description of the scripted factory.

`space.inspect {space, seed, value}` builds the space and answers `{"kind": str, "dtype": str, "shape": [int], "details": {...}, "contains": bool, "sample": <value>, "rebuilt": {"kind": str, "dtype": str, "shape": [int], "details": {...}}}`:

- `kind`, `dtype` and `shape` are the space's own, as its binding names them.
- `details` holds what only some kinds have: for a Box `{"bounds_kind": str, "low": <value>, "high": <value>}`, for a Discrete `{"n": int, "start": int}`, for a Dict `{"keys": [str], "children": int, "items": int, "spaces": int}` (its keys in order, then the lengths of its values, its items and its spaces), and `{}` for every other kind.
- `contains` says whether `value` belongs to the space.
- `sample` is the space's sample after seeding it with `seed`.
- `rebuilt` is `kind`, `dtype`, `shape` and `details` read from the space the binding rebuilds from the space's own spec. The driver compares it with the fields above.

`exit` → `{}`, and the program ends.

### Blocking serves

A serve call that blocks runs as a process mode, not a request: `<program> --serve <args file> --report <report file>`.

- **Args.** The args file holds `{"script": ..., "address": ...}` for an env, or `{"factory": <factory script>, "address": ..., "make_kwargs": <value>}` for a factory.
- **Environment.** The driver sets `RLMESH_READY_FILE`, which the library writes when the server is ready, and `RLMESH_HOST_IDENTITY`, so the driver can compute the keyed address. The program only calls the binding's blocking serve.
- **Stopping.** The driver signals the process (`SIGTERM` or `SIGINT`).
- **Report.** When the serve call returns, the program writes `{"outcome": {"ok": {}} | {"error": {...}}, "report": {"lanes": [...]}}` to the report file and exits 0. A factory's report adds `"prepares": int` and `"makes": [<make kwargs>]`.
- **Unsupported.** A program that cannot serve what the args describe writes `{"outcome": {"unsupported": "<reason>"}}` and exits 0 without becoming ready; any other exit before ready is a crash.

Each scenario runs in its own process. Rust's `EnvFactory` declares tags, tag parameters, reset options, edition and variants as associated functions with no `self`, so a program may keep the factory script process-global.

Reserved for later scopes and implemented by no program yet: `client.*`, `model.serve`.

## Scripts

An env script:

```json
{
  "seed": 7,
  "observation_space": <space>,
  "action_space": <space>,
  "steps": [{"reward": <float>, "terminated": false, "truncated": false, "info": <value>}],
  "reset_info": <value>,
  "observations": [<value>, ...] | null,
  "fail": {"phase": "reset" | "step", "at": 1, "recoverable": false, "text": "..."} | null,
  "render": {"mode": "rgb_array", "frame": <space>} | null,
  "metadata": <value> | null,
  "id": "<str>" | null
}
```

- **Episodes.** `steps[t-1]` gives reward, flags and info for step `t`; the counter restarts at every reset. A step past the end of `steps` raises an environment error with text `"script ended"`.
- **Observations.** At reset (step word 0) and at step `t` (step word `t`), the observation is `generate(observation_space, lane seed, step word, "$")`. When `observations` is set, entry `w` replaces the generated value for step word `w`; this is the path for edge values such as NaN, the infinities and the extremes of a dtype.
- **Failures.** `fail` raises the binding's environment error at the `at`-th call of `phase`, counting from 1 since the server started. With `recoverable` it raises the recoverable one. It raises once. The client's error may end with where the env raised, as ` (envs.py:31 in _drive)`, by the file's name alone.
- **Frames.** `render` declares the render mode. A render returns `generate(frame, lane seed, 2^32 + t, "$")` at step `t`.
- **Declarations.** `metadata` is the env's metadata and `id` its declared id, each when set.

A factory script is `{"env": <env script>, "edition": str|null, "variants": [<id>]|null, "params": {<name>: {"type": "int"|"str"|..., "choices": [...]}}|null, "tags": <env tags JSON>|null}`.

- `make` builds the env from `env`; lane `k` of what the factory makes uses `seed + k`.
- `variants` are variant ids with no params.

The scripted env also declares the reset option it reads, `trial_index`, under the binding's reset-options metadata key.

## Spaces

A space is one JSON object with one key:

- `{"discrete": {"n": 5, "start": -2}}`
- `{"box": {"dtype": "float32", "shape": [2, 3], "low": <bound>, "high": <bound>}}`, where a bound is a number, `"inf"` or `"-inf"`, the same for every element.
- `{"multi_binary": {"shape": [4]}}`
- `{"multi_discrete": {"nvec": [3, 4]}}`
- `{"text": {"min_length": 1, "max_length": 8, "charset": "abc"}}`
- `{"dict": {"<key>": <space>, ...}}`
- `{"tuple": [<space>, ...]}`

A program builds the space with its binding's own public constructors.

## Values

Values in scripts, reports and replies use tagged JSON:

- null, booleans, strings and lists are themselves; a JSON integer is an integer.
- A float is `{"$float": "<text>"}`. The text is a shortest round-trip decimal, or `nan`, `inf` or `-inf`.
- Bytes are `{"$bytes": "<base64>"}`; a tuple is `{"$tuple": [...]}`.
- An array is `{"$array": {"dtype": "<dtype>", "shape": [...], "data": "<base64 of little-endian elements in C order>"}}`.
- Any other object is a dict with string keys; a key starting with `$` is reserved.

## The generator

Every program implements this. Arithmetic is on unsigned 64-bit integers, wrapping.

```
mix(x):   z = x + 0x9E3779B97F4A7C15
          z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
          z = (z ^ (z >> 27)) * 0x94D049BB133111EB
          return z ^ (z >> 31)
fnv(s):   h = 0xCBF29CE484222325; for each UTF-8 byte b of s: h = (h ^ b) * 0x100000001B3
key(seed, word, path) = mix(mix(seed) ^ mix(word) ^ fnv(path))
w(i)      = mix(key + i)               # the i-th word of a leaf, i from 0
```

`generate(space, seed, word, path)` returns a value inside `space`:

- **discrete**: `start + w(0) mod n`.
- **multi_discrete**: element `i` is `w(i) mod nvec[i]`.
- **multi_binary**: element `i` is `w(i) & 1`, in the space's dtype (uint8 in Python and Rust).
- **box**, element `i` in C order, with its bounds `lo`, `hi`:
  - `bool`: `w(i) & 1`.
  - Integer dtypes: an infinite bound is the dtype's own limit; then `lo + w(i) mod (hi - lo + 1)`. When `hi - lo + 1` is `2^64` (a full 64-bit range), it is `w(i)` read as the dtype's bit pattern.
  - Float dtypes, both bounds finite: `u = (w(i) >> 11) * 2^-53` and `x = lo * (1 - u) + hi * u` in f64, then rounded to the dtype and clamped to `[lo, hi]`.
  - Float dtypes, both bounds infinite: the low bits of `w(i)` at the dtype's width, as a bit pattern. If its exponent is all ones, the top exponent bit is cleared, so the value is finite.
  - A float Box with one finite and one infinite bound is not generated (the scenario is refused before any binding runs).
- **text**: length `L = min_length + w(0) mod (max_length - min_length + 1)`. Character `j` (from 0) is `charset[w(j + 1) mod len(charset)]`, counted in Unicode code points.
- **dict**: each key `k`, in sorted order of its UTF-8 bytes, gets `generate(child, seed, word, path + "." + k)`.
- **tuple**: child `j` gets `generate(child, seed, word, path + "[" + j + "]")`.

## The digest

The digest of a value is computed on the native value the env received, read against the env's action space, so it fails when the binding changes a value on its way in.

- **Leaves.** Each leaf has a path (as in the generator), a kind code and a word sequence:
  - Integer: code 1, one word, its two's-complement 64-bit value.
  - Bool: code 2, one word, 0 or 1.
  - Float: code 3, one word, the f64 bit pattern.
  - Text: code 4, one word per UTF-8 byte.
  - Bytes: code 5, one word per byte.
  - Array: code `16 + dtype index`, then the shape dims (each as a word), then one word per element in C order. Signed integers are sign-extended. Unsigned and bool are zero-extended. Floats are the bit pattern at the dtype's width, zero-extended.

  - MultiBinary: code 6, then the shape dims, then one word per element, 0 or 1, whatever the binding's element type.
  - MultiDiscrete: code 7, then the shape dims, then one word per element, its two's-complement 64-bit value.

  A Discrete value is an integer leaf. A Box value is an array leaf, so its dtype is part of the digest.

- **Dtype index**: bool 0, int8 1, int16 2, int32 3, int64 4, uint8 5, uint16 6, uint32 7, uint64 8, float16 9, float32 10, float64 11.
- **Leaf digest**: `mix(fnv(path) ^ mix(code) ^ mix(n) ^ S)`, where `n` is the number of words and `S = sum over i of (i + 1) * mix(word_i)`, both wrapping.
- **Value digest**: `mix(sum of its leaf digests)`. A dict's children are at `path.k`, a tuple's or list's at `path[j]`, and the root is `$`. Written as 16 lowercase hex digits.
