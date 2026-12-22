/**
 * What went wrong. A wrong argument is a `RangeError` or a `TypeError` instead.
 *
 * | Code | Meaning |
 * |---|---|
 * | `UNREACHABLE`, `TIMEOUT` | Nothing is at that address, or it did not answer in time |
 * | `ENVIRONMENT`, `MODEL` | The code at the other address threw |
 * | `INCOMPATIBLE` | The other side is another server than the address names, or of another version |
 * | `ADAPTER` | The environment has no value with a role that the model's spec needs |
 * | `INTERRUPTED` | Ctrl-C ended the program |
 * | `LEASE_BUSY`, `GROUP_BUSY` | An equal or higher class commands the part, or another part of its group |
 * | `NOT_READY` | The robot cannot be commanded yet, or stopped on its own and needs `rearm()` |
 * | `ESTOP_LATCHED` | The session is in an emergency stop |
 * | `FORBIDDEN`, `NOT_BOUND` | This connection may not do that |
 * | `NOT_YOURS` | You do not have this part |
 * | `UNSAFE` | A `safe` kept throwing, a function never returned, or a robot did not confirm an e-stop, so a part may still be moving |
 * | `NAME_TAKEN` | Another process joined under this robot's name |
 * | `DISCONNECTED`, `ENDED`, `CLOSED` | The connection dropped, the session is over, or you closed it |
 * | `TOKEN` | The gateway refused the token |
 * | `WORKER`, `ADDON` | A background Worker crashed, or there is no native addon for this machine |
 * | `FAILED` | Anything else |
 */
export type ErrorCode = (typeof CODES)[number];

const CODES = [
  "ADAPTER",
  "ADDON",
  "CLOSED",
  "DISCONNECTED",
  "ENDED",
  "ENVIRONMENT",
  "ESTOP_LATCHED",
  "FAILED",
  "FORBIDDEN",
  "GROUP_BUSY",
  "INCOMPATIBLE",
  "INTERRUPTED",
  "LEASE_BUSY",
  "MODEL",
  "NAME_TAKEN",
  "NOT_BOUND",
  "NOT_READY",
  "NOT_YOURS",
  "TIMEOUT",
  "TOKEN",
  "UNREACHABLE",
  "UNSAFE",
  "WORKER",
] as const;

/** The code that a session's host or the addon gave, or `FAILED` for one that says nothing to a program. */
export const errorCode = (given: string | undefined): ErrorCode =>
  CODES.find((code) => code === given) ?? "FAILED";

export class RLMeshError extends Error {
  override name = "RLMeshError";
  constructor(
    readonly code: ErrorCode,
    message: string,
  ) {
    super(message);
  }
}
