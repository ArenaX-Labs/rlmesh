# Watch a robot in a page, and drive it

A simulated robot arm, and three pages that show it. Everything is JavaScript, but for the gateway that a
page needs to reach a robot.

```sh
mise run demo:web
```

It builds the package, the addon, the gateway and the pages, starts them, and prints a link to each page.
Ctrl-C ends it. Set `PORT` to use another port than 18080.

| Page                       | What it does                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------ |
| [`watch`](watch/main.ts)   | Shows the camera and the joints                                                      |
| [`teleop`](teleop/main.ts) | Lets a person take the arm, move each joint with a slider, give it back, and stop it |
| [`react`](react/main.tsx)  | The same in React                                                                    |

[`start.ts`](start.ts) starts the session, [the arm](../desk-arm/robot.ts) and the gateway. The pages and the
arm share [one description](../desk-arm/desk-arm.ts) of the robot.

Only a robot can clear an emergency stop. This arm does not, so start the demo again to go on.

[Robots in a page](../../../javascript/docs/browser.md) explains the calls, and how the gateway keeps
strangers out.
