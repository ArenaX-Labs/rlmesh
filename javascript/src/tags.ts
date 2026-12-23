import { type ActionPart, type Range, actionJson, sizeOf } from "./roles.js";
import { snakeCase } from "./snake-case.js";
import { zeros } from "./arrays.js";
import { type Box, type Space, arrange, elementsOf, isLeaf, spaceJson } from "./spaces.js";

/**
 * An action space on its way to the addon and back. An action with roles travels as one array, which is
 * how models in every language know it, whatever shape the program gave it.
 */
export interface ActionForm {
  /** The space that the other side sees. */
  readonly json: object;
  /** Its parts by role. None when no part has one. */
  readonly tags?: object;
  /** The action as the program's space has it, from what travelled. */
  toProgram(action: any): any;
  /** Checks an action of the program, and makes it what travels. */
  toWire(action: unknown, path: string): unknown;
}

/** The boxes of an action, in order. None when something else is in it. */
function boxesOf(space: Space): Box[] | undefined {
  if (isLeaf(space)) return space.type === "box" ? [space] : undefined;
  const children = Object.values(space).map(boxesOf);
  return children.includes(undefined) ? undefined : children.flatMap((boxes) => boxes!);
}

const hasRole = (space: Space): boolean =>
  isLeaf(space)
    ? space.type === "box"
      ? Boolean(space.meaning.role ?? space.meaning.parts)
      : space.role !== undefined
    : Object.values(space).some(hasRole);

const partsOf = ({ meaning, shape }: Box): readonly ActionPart[] =>
  (meaning.parts as readonly ActionPart[] | undefined) ?? [
    { ...meaning, dim: elementsOf(shape) } as ActionPart,
  ];

export function actionForm(space: Space): ActionForm {
  if (!hasRole(space)) return plainForm(space);
  const boxes = boxesOf(space);
  if (!boxes?.every(hasRole))
    throw new TypeError(
      "part of the action has a role: every part of it needs one, and has to be a box",
    );
  if (!isLeaf(space)) return joinedForm(space, boxes);
  const { clip, parts } = boxes[0]!.meaning as { clip?: Range; parts?: unknown };
  return plainForm(space, actionJson(partsOf(boxes[0]!), parts ? clip : undefined));
}

/** An action that travels as the program has it. */
const plainForm = (space: Space, tags?: object): ActionForm => ({
  json: spaceJson(space),
  tags,
  toProgram: (action) => action,
  toWire: (action, path) => arrange(space, action, path),
});

/** An action of several boxes, which travels as one array that joins them. */
function joinedForm(space: Space, boxes: Box[]): ActionForm {
  const dtypes = [...new Set(boxes.map((box) => box.dtype))];
  const [dtype] = dtypes;
  if (dtype === undefined || dtypes.length > 1)
    throw new TypeError(
      `the parts of an action share one dtype, and these have ${dtypes.join(" and ")}`,
    );
  const total = boxes.reduce((sum, box) => sum + elementsOf(box.shape), 0);
  const repeated = (bound: "low" | "high") =>
    boxes.flatMap((box) => Array<number>(elementsOf(box.shape)).fill(box[bound]));
  return {
    json: {
      kind: "box",
      shape: [total],
      dtype,
      details: { bounds_kind: "elementwise", low: repeated("low"), high: repeated("high") },
    },
    tags: actionJson(boxes.flatMap(partsOf)),
    toProgram(action: Float32Array) {
      let start = 0;
      const split = (child: Space): unknown => {
        if (isLeaf(child)) return action.slice(start, (start += elementsOf((child as Box).shape)));
        const entries = Object.entries(child).map(([name, one]) => [name, split(one)] as const);
        return Array.isArray(child) ? entries.map(([, one]) => one) : Object.fromEntries(entries);
      };
      return split(space);
    },
    toWire(action, path) {
      const joined = zeros(dtype, total) as Float32Array;
      let start = 0;
      const join = (child: Space, value: any) => {
        if (!isLeaf(child))
          return Object.entries(child).forEach(([name, one]) => join(one, value[name]));
        joined.set(value, start);
        start += value.length;
      };
      join(space, arrange(space, action, path));
      return joined;
    },
  };
}

function observationTags(space: Space): object | undefined {
  if (!isLeaf(space)) {
    const tags = Object.entries(space).map(
      ([name, child]) => [name, observationTags(child)] as const,
    );
    if (tags.every(([, tag]) => tag === undefined)) return undefined;
    return Array.isArray(space)
      ? tags.map(([, tag]) => tag ?? {})
      : Object.fromEntries(tags.filter(([, tag]) => tag !== undefined));
  }
  if (space.type === "text") return space.role && { type: "text", role: space.role };
  if (space.type === "discrete") return space.role && { type: "state", role: space.role };
  const { meaning, shape } = space;
  if (meaning.parts)
    return {
      type: "split",
      fields: meaning.parts.map((part) => ({ ...snakeCase(part), dim: sizeOf(part) })),
    };
  if (!meaning.role) return undefined;
  // A role of the program's own does not say its kind. Three axes make it an image.
  const isImage =
    meaning.role.startsWith("image/") || (meaning.role.startsWith("x/") && shape.length === 3);
  return { type: isImage ? "image" : "state", ...snakeCase(meaning) };
}

/** What an environment's values mean, as its contract carries it. None when no space says. */
export function tagsJson(observationSpace: Space, action: ActionForm): string | undefined {
  const observation = observationTags(observationSpace);
  if (!observation && !action.tags) return undefined;
  if (!action.tags)
    throw new TypeError(
      "the observation has roles, so the action needs them too: give each part of it a role",
    );
  return JSON.stringify({ observation: observation ?? {}, action: action.tags });
}
