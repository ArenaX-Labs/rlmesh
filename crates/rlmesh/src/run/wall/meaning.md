The run reads this table before it takes a robot. A number means the same to the model and the
robot only when every aspect of it does.

| Rule       | Both state it, equal                                                                             | Both state it, different                                            | One states it                                                             | Neither |
| ---------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------- |
| **proven** | runs                                                                                             | converted when the spec allows it, else refused with what to change | refused, with the spec's line to write or what the robot must declare     | refused |
| if stated  | runs                                                                                             | refused, with the mapping to write as scale and offset              | the spec alone: refused, as when they differ. The robot alone: runs       | runs    |
| fixed      | the part's kind gives it one meaning, and the session converts to it                             |                                                                     |                                                                           |         |
| ordered    | runs, put in the robot's order when the spec's differs. A name the kind does not know is refused |                                                                     | the kind always does: said before the run takes the robot, with the order |         |
| said       | nothing can check it: said before the run takes the robot, with what to do                       |                                                                     |                                                                           |         |
| (empty)    | the number has none                                                                              |                                                                     |                                                                           |         |

- Before any lease the run puts values through the finished conversion and compares what arrives with
  what the spec says it means. A scale, an offset, an `invert`, a range and a threshold count
  together, so a spec that says one thing twice is refused with the line that says it once.
- A unit is converted when the spec allows `convert_units`, and a gripper's direction when it allows
  `flip_gripper`. A gripper's range, a joint order and a rotation's encoding always convert. A frame
  and a reference never do.
- A value with a unit needs no range, and none is mapped: a robot's limits never change what it is
  told.
- A unit is on the robot's side of the spec's own scale and offset, single or listed: after them for
  a command, before them for a reading. What 1.0 from the model comes to, and 0 when there is an
  offset, is said before the lease for each command. A position or a step of more than one turn or
  more than 10 m for 1.0 is refused.
- A robot that names none of its joints has nothing to compare an order with, so that is said.
- A model's action is one float vector, so a model that commands a switch is refused. A text has no
  number.
- The rate of a command comes from the clock's `tick_hz`, else from the spec's timing, and never
  from the robot. Two that differ are refused unless the spec allows `change_rate`.

| Part                                           | unit       | zero  | sign       | range      | frame      | reference  | order      | encoding   | point | rate       | step |
| ---------------------------------------------- | ---------- | ----- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ----- | ---------- | ---- |
| camera image (read)                            |            |       |            | fixed      |            |            |            | fixed      | said  | fixed      |      |
| depth depth (read)                             | said       |       |            |            |            |            |            |            |       |            |      |
| joints pos (read)                              | **proven** | said  | said       | fixed      |            |            | **proven** |            |       | fixed      |      |
| joints vel, effort (read)                      | **proven** |       | said       | fixed      |            |            | **proven** |            |       | fixed      |      |
| hand pos, vel, effort (read)                   | said       |       |            |            |            |            |            |            |       |            |      |
| wrench force, torque (read)                    | **proven** | said  | said       | fixed      | **proven** |            | ordered    |            | fixed | fixed      |      |
| imu orientation (read)                         | **proven** | fixed | fixed      | fixed      | **proven** |            | fixed      | **proven** |       | fixed      |      |
| imu ang_vel (read)                             | **proven** |       | fixed      | fixed      | **proven** |            | ordered    |            |       | fixed      |      |
| imu gravity (read)                             |            |       | fixed      | if stated  | **proven** |            | fixed      | **proven** |       | fixed      |      |
| imu lin_acc (read)                             | said       |       |            |            |            |            |            |            |       |            |      |
| pose pos (read)                                | **proven** | fixed | fixed      | fixed      | **proven** |            | ordered    |            | said  | fixed      |      |
| pose rot (read)                                | **proven** | fixed | fixed      | fixed      | **proven** |            | fixed      | **proven** | said  | fixed      |      |
| gripper pos (read)                             | fixed      | fixed | **proven** | **proven** |            |            |            |            |       | fixed      |      |
| switch on (read)                               | said       |       |            |            |            |            |            |            |       |            |      |
| value value (read)                             | said       |       |            |            |            |            |            |            |       |            |      |
| velocity linear (read)                         | said       |       |            |            |            |            |            |            |       |            |      |
| velocity angular (read)                        | **proven** |       | fixed      | fixed      | **proven** |            | ordered    |            |       | fixed      |      |
| tactile values (read)                          | said       |       |            |            |            |            |            |            |       |            |      |
| text text (read)                               |            |       |            |            |            |            |            |            |       |            |      |
| reward reward (read)                           | said       |       |            |            |            |            |            |            |       |            |      |
| success success (read)                         | said       |       |            |            |            |            |            |            |       |            |      |
| a kind of its own (read)                       | said       |       |            |            |            |            |            |            |       |            |      |
| joints pos (commanded, position)               | **proven** | said  | said       | fixed      |            |            | **proven** |            |       | **proven** |      |
| joints vel (commanded, velocity)               | **proven** |       | said       | fixed      |            |            | **proven** |            |       | **proven** |      |
| joints effort (commanded, torque)              | **proven** |       | said       | fixed      |            |            | **proven** |            |       | **proven** |      |
| hand pos (commanded, position)                 | **proven** | said  | said       | fixed      |            |            | **proven** |            |       | **proven** |      |
| hand vel (commanded, velocity)                 | **proven** |       | said       | fixed      |            |            | **proven** |            |       | **proven** |      |
| hand effort (commanded, torque)                | **proven** |       | said       | fixed      |            |            | **proven** |            |       | **proven** |      |
| wrench force, torque (commanded, wrench)       | **proven** |       | said       | fixed      | **proven** |            | ordered    |            | fixed | **proven** |      |
| pose pos (commanded, absolute)                 | **proven** | fixed | fixed      | fixed      | **proven** |            | ordered    |            | said  | **proven** |      |
| pose rot (commanded, absolute)                 | **proven** | fixed | fixed      | fixed      | **proven** |            | fixed      | **proven** | said  | **proven** |      |
| pose pos (commanded, delta)                    | **proven** |       | fixed      | fixed      | **proven** | **proven** | ordered    |            | said  | **proven** | said |
| pose rot (commanded, delta)                    | **proven** |       | fixed      | fixed      | **proven** | **proven** | fixed      | **proven** | said  | **proven** | said |
| gripper pos (commanded, position)              | fixed      | fixed | **proven** | **proven** |            |            |            |            |       | **proven** |      |
| switch on (commanded, set)                     |            |       |            |            |            |            |            |            |       |            |      |
| value value (commanded, set)                   | said       |       |            | if stated  |            |            |            |            |       | **proven** |      |
| velocity linear, angular (commanded, velocity) | **proven** |       | fixed      | fixed      | **proven** |            | ordered    |            |       | **proven** |      |
| a kind of its own (commanded)                  | said       |       |            | if stated  | **proven** |            |            |            |       | **proven** |      |

What is said, and what the user can do:

| Nothing checks                                                      | What to do                                                                                                                        |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| where the camera looks from and through which lens                  | compare one of its frames with a frame the model was trained on                                                                   |
| what the model's own function takes it to mean                      | check that function against the part's declaration                                                                                |
| where each joint's zero is                                          | move one joint at a time to a known pose and compare it with the training robot's, and put a difference into the spec's offset    |
| which way each joint turns                                          | command one small move per joint, and put a reversed one into the spec's scale as -1                                              |
| where the sensor's zero is                                          | read it with nothing touching the arm, and tare it in the robot's driver                                                          |
| whether a force is what the arm feels or what it applies            | push on the arm along one axis, and put a reversed sign into the spec's scale as -1                                               |
| that the model means the same point of the arm                      | measure from the training robot's point to this one, and move the poses by it in the robot's driver                               |
| that each action of a chunk is one step, added to the one before it | if the model measures a chunk from the pose it began at, have it take the differences first, or the robot goes many times too far |
| what one of its values is, because a spec has no word for it        | command a small value and measure what the part does                                                                              |
