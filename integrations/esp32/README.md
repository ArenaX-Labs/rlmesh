# RLMesh for ESP32

Make an ESP32 a robot that a policy on your PC drives over Wi-Fi. This is a
whole sketch, less the Wi-Fi and the motor driver, for two motors driven by
speed:

```cpp
#include <RLMesh.h>

rlmesh::Robot robot;
auto wheels = robot.add("wheels", rlmesh::Joints<2>{
                                      .names = {"left", "right"},
                                      .hz = 50,
                                      .command = rlmesh::Command::Velocity,
                                  });

void setup() {
  drive({0, 0});  // Before anything that can wait.
  joinWiFi();
  robot.begin("192.168.1.20:7447#secret.hostkey", "cart-1");
}

void loop() {
  robot.poll();
  if (auto speed = wheels.due()) {  // 50 times a second, zero when nothing drives them
    drive(*speed);
    wheels.publish(readSpeeds());
  }
}
```

**Get these four right before you connect a motor:**

1. **Never block `loop()`.** A motor keeps the last command your sketch wrote.
   `due()` gives zero when nothing drives a wheel, but only when your sketch
   asks. While `loop()` waits on a sensor, on Wi-Fi or on a print, the last
   speed stands.
2. **Give a velocity or torque motor a stop of its own:** a motor driver that
   stops when commands stop arriving, or a hardware watchdog. The library can't
   stop a motor for a sketch that hangs. `Wheels` turns on the ESP32's loop
   watchdog, which resets a sketch that hangs, but the wheels turn until it does.
3. **Stop the motor on the first line of `setup()`, and give each motor pin a
   pull-down resistor.** Between reset and that line a pin can float or be pulled
   high. After a crash the last command can stand until that line too.
4. **Wire an e-stop that cuts the motor's power** where a runaway could hurt
   someone. `robot.estop()` is software.

Two examples are ready to flash. `PanTilt` points two hobby servos, and
`Wheels` drives two DC motors by speed.

ESP32 support is experimental. This version compiles on Linux against stand-in
Arduino headers, and its network code runs there against a real session host. It
has not been compiled with the Arduino core or run on a board yet.

It is one Arduino library, with RLMesh's device runtime and a private copy of
[zenoh-pico](https://github.com/eclipse-zenoh/zenoh-pico).

## Board quickstart

1. Install Espressif's **esp32** Arduino core 3.3.12 and build the library
   ZIP for your chip. The 0.2 alpha publishes no prebuilt board library, so
   it is built from this repository: `mise run setup:esp32`, then
   `mise run build:esp32` writes, under `target/esp32/dist/`, `RLMesh-esp32.zip` (classic ESP32 /
   WROOM-32), `RLMesh-esp32s3.zip` and `RLMesh-esp32c6.zip` (see
   [Building and verifying from source](#building-and-verifying-from-source) for the toolchains it
   needs). In Arduino IDE, choose **Sketch → Include Library → Add .ZIP
   Library**. Replace an older RLMesh installation when changing chips.
2. Start `rlmesh host` on your PC. It prints the address boards join by,
   `{host}:{port}#{secret}.{host key}`.
3. Open **File → Examples → RLMesh → PanTilt**. Set the Wi-Fi credentials,
   `kAddress` to the address the host printed and `kName` to this board's
   robot name, select your board and **Minimal SPIFFS** partition scheme, and
   upload. Connect pan to GPIO 18 and tilt to GPIO 19, adjusting pins for your
   board. Power the servos separately from the board's 3.3 V supply, with
   common ground.
4. The board joins the host's session after every reboot. On the PC,
   `model.run(address, clock=rlmesh.Clock.wall())` drives one mount, at the
   session's address with `/` and the mount's name after it. Start a run for
   each mount. `PanTilt` applies its targets at 50 Hz.

[Real-time sessions](https://rlmesh.dev/docs/robots/realtime/) walks through the whole setup: the host, two pan-tilt mounts, a camera and one policy driving both.

Each mount is flashed with its own robot name (`gimbal-3`, `gimbal-4`, …):
1–128 bytes of `[A-Za-z0-9._-]`. The address carries the key of the host's own
device, `local`, so a board that has it can do everything on that host: keep
the sketch's source as private as the host's state directory. See the
[threat model](../../docs/threat-model.md).

## Flash layout

Each example includes `partitions.csv` for 4 MB flash: two **1,966,080-byte**
app slots, 128 KiB SPIFFS, NVS, OTA metadata, and a core-dump partition.
The spare app slot is retained; this library adds no OTA updater. Select
**Minimal SPIFFS** so Arduino's size check agrees with the bundled layout.
Keep `partitions.csv` when copying an example into another sketch folder.
`build:esp32` prints measured sizes and explains a partition overflow.

## The sketch

`robot.add()` describes a part and returns its handle. Add every part before
`robot.begin()`.

| Part        | What it is                                                  | A value of it                      |
| ----------- | ----------------------------------------------------------- | ---------------------------------- |
| `Gripper`   | One position from 0, closed, to 1, open                     | `float`                            |
| `Joints<N>` | N joints by name, commanded by position, velocity or torque | `std::array<float, N>`             |
| `Custom<T>` | A kind of your own, such as `light/led`                     | `T`, a `float` or an array of them |

| Field     | What it does                                                      | Default                                                                      |
| --------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `hz`      | How often `due()` gives a value                                   | Required                                                                     |
| `command` | How the part is commanded. Without one it only publishes.         | None                                                                         |
| `safe`    | What it does when nothing drives it: `Safe::Hold` or `Safe::Stop` | A position holds, a velocity or torque stops. A `Custom` part names its own. |
| `limits`  | Each joint's lowest and highest command, for every joint or none  | None                                                                         |
| `start`   | Where a position goes before its first command                    | 0                                                                            |

Set `limits` to what the hardware can really do, and any scale in the sketch,
such as `kTopSpeed` in `Wheels`, to match. A servo moves to its `start` at
power-up, also when the board boots e-stopped, so cut its power if it must not
move.

A handle has three calls:

- `due()` gives the value to write now, `hz` times a second, and nothing in
  between. Always write it. When nothing drives the part, a velocity or a torque
  is zero and a position is the last one. That holds while the board is away from
  its host, after an e-stop, and on the first tick after it joins again.
- `publish(value)` sends what the part measures. Without a sensor, publish what
  you wrote.
- `stopped()` says whether the last `due()` was no command. A position part
  with `Safe::Stop` cuts its power there.

`robot.log(Serial)`, before `begin()`, prints a line when the robot joins, when
it loses its host or is refused and why, and when it is e-stopped. `begin()`
returns false for an address, a name or a part it can't use, and the log says
which.

`robot.begin(address, name, robotJson, heartbeatMs)` takes a map written by
hand, for parts these types can't describe, such as a command group.
`robot.part()`, `robot.tick()`, `robot.publish()` and `robot.handoverDone()`
then address its parts by index.

### Add an e-stop button

Wire a normally closed button between a pin and ground, so a cut wire stops the
robot too. Set the pin to `INPUT_PULLUP` in `setup()`, and check it in `loop()`:

```cpp
if (digitalRead(kStopPin) == HIGH) robot.estop();
```

The stop stays latched across a reboot. Call `robot.clearEstop()` only from
something a person does at the board, with the button released. Then disarm and
arm the session, once the board is back in it. If the log then says the session
is still e-stopped, clear it again. An e-stop from the PC latches the board in the same way.

### Stack and network

The library runs on Arduino's loop task and sets that task's stack to 12 KB
in place of the default 8 KB, to leave room for the handshake. A sketch needs no setting for this. `SET_LOOP_TASK_STACK_SIZE` in a
sketch replaces the library's value, so keep it at 12 KB or more, and add what
the sketch's own `loop()` needs below `robot.poll()`. Call `robot.begin()` and
`robot.poll()` from the loop task, or from a task with a stack at least as big.

The board dials the host at its address, authenticating it by the host key
the address carries. The host's one TCP port (7447 by default) must be
reachable: the board opens a connection per traffic class to it. When replies
stop for five seconds the board closes its links and joins again, backing off
to one attempt every 30 seconds for as long as it runs: a host restart or a
Wi-Fi drop never needs a reset. A host that moves to a new address needs the
board flashed with it.

## Keep the loop on time

Commands that arrive while the loop is away from `robot.poll()` wait, and a
chunk that waits past its life is lost. Three settings decide how long the
loop is away.

**Give `Serial` a transmit buffer.** Arduino-ESP32 gives `Serial` none by
default: a print waits for the port, 87 microseconds a character at 115200
baud, and the loop waits with it. A status report of 900 characters holds the
loop for about 75 ms, longer than a chunk lives at 30 Hz with four actions.
If your sketch prints more than a line now and then, set a buffer before
`Serial.begin()`:

```cpp
Serial.setTxBufferSize(2048);
Serial.begin(115200);
```

**Turn Wi-Fi power save off.** In power save (ESP-IDF's modem sleep) a
board's frames wait for the access point's next beacon, about 100 ms. Call
`WiFi.setSleep(false)` after `WiFi.mode(WIFI_STA)`, before joining.
Arduino-ESP32 3.x keeps the setting and applies it again each time the
station starts. It is on by default when nothing sets it, ESP-IDF needs it on
while Bluetooth runs beside Wi-Fi, and anything else that calls
`esp_wifi_set_ps` turns it back on. The library changes no radio setting.

**Choose the network tasks' core, if you need to.** The transport's tasks
(sends, and the datagram socket's reads) and zenoh-pico's run
on whichever core the scheduler picks. That is the default, `-1`. Build the
library with `RLMESH_TASK_CORE=0 mise run build:esp32` (or `1`) to pin them
all to one core instead; any other value is refused. Core 0 is where Wi-Fi
and lwIP run, and every send runs lwIP inline in the sending task.

## UDP for the realtime parts

`rlmesh host` offers its datagram path in the handshake by default
(`--board-data udp`). The board then takes its parts' action chunks, and
sends their states and `_applied` entries, over UDP to the host's port
number (UDP 7447 by default). That port must be reachable from the board
for the faster path: open it in the host's firewall. When it is not, the
host moves the board to TCP, as below. Everything else stays on TCP. A lost Wi-Fi frame then costs that one message instead of
stalling the stream behind it. Datagrams are sealed and replay-checked as the
session's messages are, and the board probes the host about once a second so
the host follows it to a new address.

The host decides when the path is broken: with the board's heartbeats
arriving, one end sent datagrams for two seconds (at least three) and the
other opened none. It then moves the board's realtime parts back to TCP, and
onto UDP again, without a new attach, once the board's probes arrive and its
retry time has come (5 s, doubling up to 2 minutes while the path keeps
breaking). `rlmesh host --board-data udp-only` never moves a board back: a
setting for measuring the path, where loss is simply loss.

`robot.useDatagram(false)`, after `begin()` and before the first `poll()`,
keeps a board on TCP whatever the host offers; the default follows the host.
Restart the host with `--board-data tcp` to put every board back on TCP:
they switch as they re-attach, with no reflash. A board built from a library
before this path takes no part in it and stays on TCP.

## Diagnostics

`robot.printStats(Serial)` prints the counters behind the link and the loop.
They count from the start, except where the table says otherwise.

| Line                 | What it tells you                                                                                                         |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `robot`              | Whether it is joined, how many times it has joined, the session's mode, and commands taken                                |
| `loop`               | The longest time between two `poll()` calls since the last print. Near a chunk's life, the sketch's own work is too slow. |
| `send queue`         | Samples a newer one replaced, and ones dropped, because the link is slower than the board publishes                       |
| `refused`, `dropped` | Commands the board refused, and messages it could not use, by reason                                                      |
| `part`               | Samples sent of those published, and how its commands arrived since it joined                                             |
| `path`               | Whether commands and samples ride UDP or TCP, with the datagrams lost, and the moves between the two                      |

The host counts the same from its side, in `rlmesh host`'s health log and
Python's `Host.health()`.

## Building and verifying from source

```sh
mise run setup:esp32
mise run build:esp32
mise run test:esp32:host
```

`setup:esp32` installs pinned Arduino CLI, the Arduino core, Espressif's Rust
fork, and nightly Cargo. `build:zenoh-pico` fetches zenoh-pico 1.10.1, the
version of the host's Zenoh, into `target/zenoh-pico`; the build patches it
(`transport/patch_zenoh_pico.py`) and stops on any other version. The C6 uses upstream Rust; classic ESP32 and S3 use
Espressif's Xtensa targets. Without the fork, local builds explicitly skip
Xtensa; the `Boards` workflow sets `RLMESH_ESP32_REQUIRE_XTENSA=1` to fail instead.
Other chips are unsupported; the C3 lacks the atomics the runtime needs.

Pass `ARDUINO_CLI=/path/to/arduino-cli` to use another Arduino CLI, and
`ESP_EXPORT=/path/to/export-esp.sh` for a nonstandard toolchain installation.
The task stages archives in `src/<chip>/`, compiles the examples without
transport flags, and writes installable ZIPs in `target/esp32/dist/`.
It checks that private transport symbols are local and firmware `memcpy`
comes from ESP-IDF's IRAM or ROM, and `test/check_stack.py` holds the firmware's
stack frames and deepest call chains to stated budgets. ZIPs include
zenoh-pico's license and notice.

`test:esp32:host` compiles the same C transport on Linux. A real loopback
session host and controller send two distinct action targets; the board loop
asserts their values, applies them, and publishes them back for the controller
to verify. It also checks joining, heartbeat echoes, and transport failures.
No hardware is needed.
