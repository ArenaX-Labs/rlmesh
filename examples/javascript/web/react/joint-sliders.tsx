import { useEffect, useState } from "react";
import type { RemotePart } from "rlmesh";
import type { deskArm } from "../../desk-arm/desk-arm.ts";

type Joints = RemotePart<typeof deskArm.parts.joints>;

/** A slider for each joint. They show where the arm is, until it is yours and they move it. */
export function JointSliders({ part, names }: { part: Joints; names: readonly string[] }) {
  const [angles, setAngles] = useState(names.map(() => 0));

  useEffect(
    () =>
      part.watch(({ pos }) => {
        if (!part.yours) setAngles([...pos]);
      }),
    [part],
  );

  const move = (joint: number, angle: number) => {
    const next = angles.with(joint, angle);
    setAngles(next);
    part.drive(next);
  };

  return (
    <fieldset id="joints" disabled={!part.yours}>
      {names.map((name, joint) => (
        <label key={name}>
          {name}
          <input
            type="range"
            min={-1.5}
            max={1.5}
            step={0.01}
            value={angles[joint]}
            onChange={(event) => move(joint, event.target.valueAsNumber)}
          />
        </label>
      ))}
    </fieldset>
  );
}
