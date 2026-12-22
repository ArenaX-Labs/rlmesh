The run reads this table before it takes a robot. A number means the same to the model and the
robot only when every aspect of it does.

| Rule       | Both state it, equal                                                       | Both state it, different                                            | One states it                                                                                                                    | Neither |
| ---------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------- |
| **proven** | runs                                                                       | converted when the spec allows it, else refused with what to change | refused, with the spec's line to write or what the robot must declare                                                            | refused |
| if stated  | runs                                                                       | mapped                                                              | the spec alone: runs when it is centred on zero and the unit is stated, else refused with how to write it. The robot alone: runs | runs    |
| fixed      | the part's kind gives it one meaning, and the session converts to it       |                                                                     |                                                                                                                                  |         |
| said       | nothing can check it: said before the run takes the robot, with what to do |                                                                     |                                                                                                                                  |         |
| (empty)    | the number has none                                                        |                                                                     |                                                                                                                                  |         |

- A unit is converted when the spec allows `convert_units`, and a gripper's direction when it allows
  `flip_gripper`. A gripper's range, a joint order and a rotation's encoding always convert. A frame
  and a reference never do.
- A robot that names none of its joints has nothing to compare an order with, so that is said.
- A model's action is one float vector, so a model that commands a switch is refused. A text has no
  number.
- The rate of a command comes from the clock's `tick_hz`, else from the spec's timing, and never
  from the robot.
