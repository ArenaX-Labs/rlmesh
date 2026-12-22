import { snakeCase } from "./snake-case.js";

/** A role of your own. It matches only another `x/` role with the same name. */
type Own = `x/${string}`;
type FixedStateRole =
  | "proprio/eef_pos"
  | "proprio/eef_wrench"
  | "proprio/base_ang_vel"
  | "command/base_vel";
type RotationStateRole = "proprio/eef_rot" | "proprio/base_rot";
type FreeStateRole = "proprio/joint_pos" | "proprio/joint_vel" | "proprio/gripper" | Own;
type FixedActionRole = "action/eef_pos" | "action/delta_eef_pos";
type RotationActionRole = "action/eef_rot" | "action/delta_eef_rot";
type FreeActionRole = "action/joint_pos" | "action/joint_vel" | "action/gripper" | Own;

export type NamedImageRole = "image/primary" | "image/secondary" | "image/wrist";
export type NamedTextRole = "text/instruction";

/** What a value means. A role with a size of its own, such as a position, never needs a `dim`. */
export type ImageRole = NamedImageRole | Own;
export type TextRole = NamedTextRole | Own;
export type StateRole = FixedStateRole | RotationStateRole | FreeStateRole;
export type ActionRole = FixedActionRole | RotationActionRole | FreeActionRole;

/** How many numbers a role has, where that never changes. */
const ROLE_SIZES = {
  "proprio/eef_pos": 3,
  "proprio/eef_wrench": 6,
  "proprio/base_ang_vel": 3,
  "command/base_vel": 3,
  "action/eef_pos": 3,
  "action/delta_eef_pos": 3,
} as const;
const ROTATION_SIZES = {
  quat_xyzw: 4,
  quat_wxyz: 4,
  axis_angle: 3,
  rot6d: 6,
  rot6d_rowmajor: 6,
  euler_xyz: 3,
  gravity_xyz: 3,
} as const;
type RoleSizes = typeof ROLE_SIZES;
type RotationSizes = typeof ROTATION_SIZES;
export type Rotation = keyof RotationSizes;

export type Range = readonly [low: number, high: number];

export interface ImageOptions {
  layout?: "hwc" | "chw";
  upsideDown?: boolean;
  part?: string;
}
export interface StateOptions {
  range?: Range;
  frame?: "world" | "robot_base" | "tool";
  provenance?: "sensed" | "estimated" | "privileged";
  /** The body part it belongs to, such as `left_arm`. */
  part?: string;
  /** One name for each number, in order. */
  labels?: readonly string[];
  /** Which way a larger gripper value goes. */
  polarity?: "open" | "close";
  /** The size of one unit in SI: `0.0174533` for degrees, `0.05` for steps of 5 cm. */
  unit?: number;
}
interface ActionOptions extends Omit<StateOptions, "provenance"> {
  /** What a delta is added to: the measured pose, or the last one commanded. */
  reference?: "current" | "target";
  /** On or off, as a gripper may be. */
  binary?: boolean;
  threshold?: number;
  scale?: number;
  offset?: number;
  axisScale?: readonly number[];
  axisOffset?: readonly number[];
  invert?: boolean;
  clip?: boolean;
  /** `fill` is used when the model has no such action. */
  optional?: boolean;
  fill?: number;
}

/** A role whose size comes from its space, and one that has to say its size. */
type SizedBySpace<Fixed, Turned, Free> =
  | { role: Fixed }
  | { role: Turned; encoding: Rotation }
  | { role: Free };
type SizedByDim<Fixed, Turned, Free> =
  | { role: Fixed }
  | { role: Turned; encoding: Rotation }
  | { role: Free; dim: number };

/** One of several values that share an array, in order. One with no role is a gap of `dim` numbers. */
export type StatePart =
  | (SizedByDim<FixedStateRole, RotationStateRole, FreeStateRole> & StateOptions)
  | { dim: number; role?: undefined };
export type ActionPart = SizedByDim<FixedActionRole, RotationActionRole, FreeActionRole> &
  ActionOptions;

/** What a box means: one value under a role, or several `parts` one after another. */
export type BoxMeaning =
  | { role?: undefined; parts?: undefined }
  | ({ role: ImageRole; parts?: undefined } & ImageOptions)
  | (SizedBySpace<FixedStateRole, RotationStateRole, FreeStateRole> &
      StateOptions & { parts?: undefined })
  | (SizedBySpace<FixedActionRole, RotationActionRole, FreeActionRole> &
      ActionOptions & { parts?: undefined })
  | { parts: readonly StatePart[]; role?: undefined }
  | {
      parts: readonly ActionPart[];
      /** Bounds for the whole action. */ clip?: Range;
      role?: undefined;
    };

/** The size of a part, where its description fixes it. */
export type SizeOf<P> = P extends { role: infer R extends keyof RoleSizes }
  ? RoleSizes[R]
  : P extends { encoding: infer E extends Rotation }
    ? RotationSizes[E]
    : P extends { dim: infer D extends number }
      ? D
      : number;

export function sizeOf(part: StatePart | ActionPart): number {
  if (part.role !== undefined && part.role in ROLE_SIZES)
    return ROLE_SIZES[part.role as keyof RoleSizes];
  if ("encoding" in part) return ROTATION_SIZES[part.encoding];
  return (part as { dim: number }).dim;
}

/** An action's parts in order, as tags and specs hold them. */
export function actionJson(parts: readonly ActionPart[], clip?: Range): object {
  return { components: parts.map((part) => ({ ...snakeCase(part), dim: sizeOf(part) })), clip };
}
