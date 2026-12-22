/**
 * What went wrong. A wrong argument is a `RangeError` or a `TypeError` instead.
 *
 * | Code | Meaning |
 * |---|---|
 * | `UNREACHABLE`, `TIMEOUT` | Nothing is at that address, or it did not answer in time |
 * | `ENVIRONMENT`, `MODEL` | The code at the other address threw |
 * | `ADAPTER` | The environment has no value with a role that the model's spec needs |
 * | `INTERRUPTED` | Ctrl-C ended the program |
 * | `LEASE_BUSY`, `GROUP_BUSY` | An equal or higher class commands the part, or another part of its group |
 * | `NOT_READY` | The robot cannot be commanded yet, or stopped on its own and needs `rearm()` |
 * | `ESTOP_LATCHED` | The session is in an emergency stop |
 * | `FORBIDDEN`, `NOT_BOUND` | This connection may not do that |
 * | `NOT_YOURS` | You do not have this part |
 * | `UNSAFE` | A `safe` kept throwing, or a `command` never returned, so a part may still be moving |
 * | `NAME_TAKEN` | Another process joined under this robot's name |
 * | `DISCONNECTED`, `ENDED`, `CLOSED` | The connection dropped, the session is over, or you closed it |
 * | `TOKEN` | The gateway refused the token |
 * | `WORKER`, `ADDON` | A background Worker crashed, or there is no native addon for this machine |
 * | `FAILED` | Anything else |
 *
 * The others are refusals of a session's host, by its own names.
 */
export type ErrorCode =
  | "ESTOP_LATCHED"
  | "FORBIDDEN"
  | "GROUP_BUSY"
  | "INCOMPATIBLE"
  | "INVALID_REQUEST"
  | "INVALID_TRANSITION"
  | "LEASE_BUSY"
  | "NOT_ATTACHED"
  | "NOT_BOUND"
  | "NOT_READY"
  | "STALE_EPOCH"
  | "STALE_TOKEN"
  | "BUSY"
  | "EXPIRED"
  | "NOT_AUTHORIZED"
  | "NOT_PRESENT"
  | "UNAUTHENTICATED"
  | "UNKNOWN_PATH"
  | "UNSUPPORTED"
  | "ADAPTER"
  | "ADDON"
  | "CLOSED"
  | "DISCONNECTED"
  | "ENDED"
  | "ENVIRONMENT"
  | "INTERRUPTED"
  | "MODEL"
  | "NAME_TAKEN"
  | "NOT_YOURS"
  | "FAILED"
  | "TIMEOUT"
  | "TOKEN"
  | "UNREACHABLE"
  | "UNSAFE"
  | "WORKER";

export class RLMeshError extends Error {
  override name = "RLMeshError";
  constructor(
    readonly code: ErrorCode,
    message: string,
  ) {
    super(message);
  }
}
