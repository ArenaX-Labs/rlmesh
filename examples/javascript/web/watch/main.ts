// Shows a robot's camera and its joints.
import { connect } from 'rlmesh';
import { deskArm } from '../../desk-arm/desk-arm.ts';
import { find } from '../find.ts';

const status = find('#status', HTMLOutputElement);
const gauges = document.querySelectorAll('meter');

const session = await connect({ priority: 'observer' });
const { camera, joints } = await session.robot(deskArm);

camera.show(find('#camera', HTMLCanvasElement));

joints.watch(({ pos }) => {
  for (const [joint, angle] of pos.entries()) gauges.item(joint).value = angle;
});

session.onChange(() => {
  status.value = session.ended?.message ?? (session.connected ? session.mode : 'Reconnecting');
});
