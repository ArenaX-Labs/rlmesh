/**
 * Why a session refused or ended something. The host's own refusals:
 *
 * | Code | Meaning |
 * |---|---|
 * | `LEASE_BUSY`, `GROUP_BUSY` | An equal or higher class commands the part, or another part of its group |
 * | `NOT_READY` | The robot cannot be commanded yet, or stopped on its own and needs `rearm()` |
 * | `ESTOP_LATCHED` | The session is in an emergency stop |
 * | `FORBIDDEN`, `NOT_BOUND` | This connection may not do that |
 *
 * And this side's: `TIMEOUT`, `DISCONNECTED` (the connection dropped), `ENDED` (the session is over),
 * `CLOSED` (you closed it), `UNSAFE` (a `safe` handler kept throwing, so a part may still be moving),
 * `NAME_TAKEN` (another process joined under this robot's name, so this one is out of the session), `TOKEN` (the gateway refused the token), `LEASE_HELD` and `LEASE_ENDED`
 * (your own lease), `WORKER` (a background Worker crashed), `ADDON` (no native addon for this machine)
 * and `SESSION` for the rest.
 */
export type ErrorCode =
  | 'ESTOP_LATCHED' | 'FORBIDDEN' | 'GROUP_BUSY' | 'INCOMPATIBLE' | 'INVALID_REQUEST' | 'INVALID_TRANSITION'
  | 'LEASE_BUSY' | 'NOT_ATTACHED' | 'NOT_BOUND' | 'NOT_READY' | 'STALE_EPOCH' | 'STALE_TOKEN'
  | 'BUSY' | 'EXPIRED' | 'NOT_AUTHORIZED' | 'NOT_PRESENT' | 'UNAUTHENTICATED' | 'UNKNOWN_PATH' | 'UNSUPPORTED'
  | 'ADAPTER' | 'ADDON' | 'CLOSED' | 'DISCONNECTED' | 'ENDED' | 'ENVIRONMENT' | 'INTERRUPTED' | 'LEASE_ENDED' | 'LEASE_HELD' | 'MODEL' | 'NAME_TAKEN' | 'FAILED' | 'TIMEOUT' | 'TOKEN' | 'UNREACHABLE' | 'UNSAFE' | 'WORKER';

export class RLMeshError extends Error {
  override name = 'RLMeshError';
  constructor(readonly code: ErrorCode, message: string) {
    super(message);
  }
}
