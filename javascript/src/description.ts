import type { Part } from "./parts.js";
import type { PartInfo } from "./types.js";

/** How a part in a session differs from its description, as one sentence. None when it is as described. */
export function differenceFrom(part: Part, info: PartInfo): string | undefined {
  const facts: [what: string, found: unknown, described: unknown][] = [
    ["kind", info.kind, part.kind],
    ["fields", info.fields.map((field) => field.name), describedFields(part)],
  ];
  if ("names" in part) facts.push(["joints", info.names, part.names]);
  if ("count" in part) facts.push(["number of joints", info.fields[0]?.length, part.count]);
  if ("width" in part) {
    const [height, width] = info.fields[0]?.shape ?? [];
    facts.push(["image size", [width, height], [part.width, part.height]]);
  }
  if ("hz" in part) facts.push(["rate", info.hz, part.hz]);
  facts.push([
    "command",
    info.command?.mode ?? "none",
    ("command" in part && part.command) || "none",
  ]);

  const wrong = facts.find(
    ([, found, described]) =>
      described !== undefined && JSON.stringify(found) !== JSON.stringify(described),
  );
  if (!wrong) return undefined;
  const [what, found, described] = wrong;
  return `${info.path} has the ${what} ${JSON.stringify(found)}, and ${JSON.stringify(described)} in its description`;
}

/** The names of a part's fields, where its description says. */
function describedFields(part: Part): string[] | undefined {
  if ("fields" in part && part.fields)
    return Array.isArray(part.fields) ? [...part.fields] : Object.keys(part.fields);
  return part.kind === "joints" || part.kind === "hand" ? ["pos", "vel"] : undefined;
}
