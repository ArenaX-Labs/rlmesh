// Lets a person take a robot's arm: a slider for each joint, and an emergency stop.
import { connect } from "rlmesh";
import { deskArm } from "../../desk-arm/desk-arm.ts";
import { find } from "../find.ts";

const status = find("#status", HTMLOutputElement);
const problem = find("#problem", HTMLParagraphElement);
const panel = find("#joints", HTMLFieldSetElement);
const sliders = panel.querySelectorAll("input");
const takeButton = find("#take", HTMLButtonElement);
const stopButton = find("#stop", HTMLButtonElement);

const session = await connect({ priority: "operator" });
const { camera, joints } = await session.robot(deskArm);

camera.show(find("#camera", HTMLCanvasElement));
joints.watch(followArm);
session.onChange(render);

panel.oninput = drive;
takeButton.onclick = () => takeOrGiveBack().catch(report);
stopButton.onclick = () => session.estop("from the page").catch(report);

function render() {
  const holder = joints.yours ? "you" : (joints.holder ?? "nobody");
  status.value =
    session.ended?.message ??
    (session.connected ? `${session.mode}, held by ${holder}` : "Reconnecting");
  takeButton.textContent = joints.yours ? "Give it back" : "Take the arm";
  panel.disabled = !joints.yours;
}

async function takeOrGiveBack() {
  problem.textContent = "";
  if (joints.yours) return joints.release();
  await joints.take();
  drive();
}

function drive() {
  joints.drive(Array.from(sliders, (slider) => slider.valueAsNumber));
}

/** The sliders show where the arm is, until they are what moves it. */
function followArm({ pos }: { pos: Float64Array }) {
  if (joints.yours) return;
  for (const [joint, angle] of pos.entries()) sliders.item(joint).valueAsNumber = angle;
}

function report(error: Error) {
  problem.textContent = error.message;
}
