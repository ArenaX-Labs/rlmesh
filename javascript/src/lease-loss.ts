import type { LeaseEnd } from "./types.js";

/** What each of the host's words for the end of a lease means. `$` is who ended it. */
const LOSSES: Record<string, [cause: LeaseEnd, reason: string]> = {
  PREEMPTED: ["taken", "$ took it"],
  VOIDED_BY_DISARM: ["disarmed", "$ disarmed the session"],
  VOIDED_BY_EPOCH: ["disarmed", "the session was armed again"],
  VOIDED_BY_ESTOP: ["estop", "$ stopped the session"],
  VOIDED_BY_SAFE: ["safe", "the robot stopped by itself"],
  ROBOT_LOST: ["left", "$ is gone"],
  PART_REMOVED: ["left", "$ left the session"],
  HEARTBEAT_LAPSE: ["lapsed", "this connection was silent for too long"],
};

/** Why a lease is gone, for a person, from what the host said: `PREEMPTED by web-2: a detail`. */
export function explainLoss(said: string): { cause: LeaseEnd; reason: string } {
  const [, word = "", by = "somebody", detail] =
    /^(\w+)(?: by ([^\s:]+))?(?:: (.*))?/.exec(said) ?? [];
  const [cause, reason] = LOSSES[word.toUpperCase()] ?? ["ended", `the host ended it (${said})`];
  return { cause, reason: reason.replace("$", by) + (detail ? `: ${detail}` : "") };
}
