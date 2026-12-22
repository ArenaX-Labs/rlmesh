import { useSyncExternalStore } from 'react';
import type { Session } from 'rlmesh';

/** Renders the component again whenever the session, or a part in it, changes. */
export function useSession(session: Session) {
  useSyncExternalStore(session.onChange, () => session.changes);
}
