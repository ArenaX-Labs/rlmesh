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
