# Watch a robot in a page and take it over

A robot in a web page, through `rlmesh-gateway`, with the `rlmesh` npm package
(`javascript`). See [robots in a page](../../../javascript/docs/browser.md) for how it
works and the gateway's security model.

```sh
mise run demo:web     # builds the wasm, the package and this page, then runs the robot and the gateway
# open the http://127.0.0.1:18080/#t=… it prints: the page's token rides in the fragment
```

`run.sh` starts two processes (logs in `~/.cache/rlmesh-web/`):

- **The example robot** (`crates/rlmesh-session/examples/web_robot`): a session
  host, the robot `arm7` (`rlmesh_session::edge::Robot`) and a model policy, in one
  process. `arm7/arm` is 7 joints (`pos` and `vel`) at 1 kHz with position
  commands (`safe: stop`, held 100 ms); `arm7/gripper` is 100 Hz; and
  `arm7/scene/cam` is a 640x480 camera at 20 Hz, JPEG q85 (`CAM=raw` sends raw
  RGB). The policy holds the arm at the model class and sways it; it takes
  the arm back whenever it is free.
- **The gateway**, serving `examples/javascript/web/dist`. `run.sh` mints the
  page's token and hands it to the gateway in its environment.

The page:

- draws the camera, and shows the joints on sliders;
- **Take the arm** takes `arm7/arm` from the policy and drives it to the sliders,
  100 times a second. **Give it back** hands it to the policy;
- **Emergency stop** stops the robot. Only the robot can clear it, so start the demo
  again to go on.

Environment knobs: `ROBOT_BASE` (the host's TCP port, default 17600),
`HTTP_PORT` (18080), `CAM=jpeg|raw`, `POLICY=on|off`, `DURATION`
(seconds) and `SKIP_BUILD=1`.
