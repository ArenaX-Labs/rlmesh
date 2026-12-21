// Watch a robot and take its arm: the camera, one slider per joint, and an emergency stop.
import { connect, type Lease } from 'rlmesh';

const ARM = 'arm7/arm';
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const session = await connect(undefined, { priority: 'operator' });
let lease: Lease | undefined;

const joints = session.parts.get(ARM)!.command!.fields[0]!.length;
const sliders = Array.from({ length: joints }, () => {
  const slider = Object.assign(document.createElement('input'), { type: 'range', min: '-1.5', max: '1.5', step: '0.01' });
  slider.oninput = () => lease?.drive(sliders.map((s) => s.valueAsNumber), { hz: 100 });
  $('joints').append(slider);
  return slider;
});

$('take').onclick = async () => {
  if (lease?.active) return lease.release();
  $<HTMLButtonElement>('take').disabled = true;
  try {
    lease = await session.lease(ARM);
  } catch (e) {
    $('status').textContent = String(e);
    return;
  } finally {
    $<HTMLButtonElement>('take').disabled = false;
  }
  lease.drive(sliders.map((s) => s.valueAsNumber), { hz: 100 });
  show();
  $('status').textContent += `, given up: ${(await lease.ended).reason}`;
  show();
};
$('stop').onclick = () => session.estop('the page').catch((e) => ($('status').textContent = `NOT STOPPED: ${e.message}`));

function show() {
  $('take').textContent = lease?.active ? 'Give it back' : 'Take the arm';
  $('status').textContent = `${session.connected ? session.mode : 'reconnecting'}, held by ${session.parts.get(ARM)?.holder ?? 'nobody'}`;
}
session.onChange(show);
show();

void (async () => {
  const canvas = $<HTMLCanvasElement>('camera');
  for await (const { image } of session.subscribe('arm7/scene/cam')) {
    if (!image) continue;
    canvas.width = image.width;
    canvas.height = image.height;
    canvas.getContext('2d')!.drawImage(image, 0, 0);
    image.close();
  }
})();

// The sliders follow the arm until you hold it.
for await (const { data } of session.subscribe(ARM, { maxQueue: 1 })) {
  if (!lease?.active) sliders.forEach((s, i) => (s.valueAsNumber = data[i]!));
}
