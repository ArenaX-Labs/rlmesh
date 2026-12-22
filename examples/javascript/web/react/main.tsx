// The teleop page in React: a camera, a slider for each joint, and an emergency stop.
import { useState } from "react";
import { createRoot } from "react-dom/client";
import { connect } from "rlmesh";
import { deskArm } from "../../desk-arm/desk-arm.ts";
import { Camera } from "./camera.tsx";
import { JointSliders } from "./joint-sliders.tsx";
import { useSession } from "./use-session.ts";

const session = await connect({ priority: "operator" });
const { camera, joints } = await session.robot(deskArm);

createRoot(document.body).render(<Teleop />);

function Teleop() {
  useSession(session);
  const [problem, setProblem] = useState("");
  const report = (error: Error) => setProblem(error.message);

  const takeOrGiveBack = () => {
    setProblem("");
    if (joints.yours) joints.release();
    else joints.take().catch(report);
  };
  const holder = joints.yours ? "you" : (joints.holder ?? "nobody");
  const status =
    session.ended?.message ??
    (session.connected ? `${session.mode}, held by ${holder}` : "Reconnecting");
  const stop = () => session.estop("from the page").catch(report);

  return (
    <>
      <header>
        <h1>Desk arm</h1>
        <output>{status}</output>
      </header>
      <Camera part={camera} />
      <JointSliders part={joints} names={deskArm.parts.joints.names} />
      <footer>
        <button onClick={takeOrGiveBack}>{joints.yours ? "Give it back" : "Take the arm"}</button>
        <button id="stop" onClick={stop}>
          Emergency stop
        </button>
      </footer>
      <p role="alert">{problem}</p>
    </>
  );
}
