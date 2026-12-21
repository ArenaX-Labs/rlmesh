// A robot arm on the local session: publish its joints and play the commands that reach it.
import { Robot } from 'rlmesh';

const stop = new AbortController();
process.once('SIGINT', () => stop.abort());

// Stands in for the hardware: joints that go where they are told.
let joints = new Float32Array(6);
let opening = 1;

await using robot = await Robot.connect('arm7', {
  arm: { kind: 'joints', count: 6, fields: ['pos', 'vel'], hz: 200, command: 'position', safe: 'hold' },
  gripper: { kind: 'gripper', hz: 200, command: 'position', safe: 'hold' },
});
await robot.arm();
console.log('arm7 is up');

await robot.control(
  {
    arm: { command: (target) => { joints = target; }, safe: () => console.log('the arm holds') },
    gripper: { command: (target) => { opening = target; }, safe: () => console.log('the gripper holds') },
  },
  {
    tick: () => {
      robot.publish('arm', { pos: joints, vel: new Float32Array(6) });
      robot.publish('gripper', opening);
    },
    signal: stop.signal,
  },
);
