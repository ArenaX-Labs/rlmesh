use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rlmesh::realtime::LockstepStats;
use rlmesh_session::sdk;

use super::errors::session_err;
use super::{block_on, limit};

pub(super) fn health_dict<'py>(
    py: Python<'py>,
    participant: &rlmesh_session::Participant,
    wait: bool,
    timeout_s: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let wait_for = limit(timeout_s)?;
    let health = block_on(py, async {
        let health = if wait {
            participant.next_health(wait_for).await
        } else {
            participant.health(wait_for).await
        };
        health.map_err(session_err)
    })?;
    let d = PyDict::new(py);
    d.set_item("epoch", health.epoch.0)?;
    d.set_item("host_ns", health.host_ns)?;
    let links = PyDict::new(py);
    for link in sdk::health_links(participant, &health) {
        let l = PyDict::new(py);
        l.set_item("heartbeats", link.heartbeats)?;
        l.set_item("rtt_ms", link.rtt_ms)?;
        l.set_item("jitter_ms", link.jitter_ms)?;
        l.set_item("heartbeat_gap_max_ms", link.heartbeat_gap_max_ms)?;
        l.set_item("last_heartbeat_age_ms", link.last_heartbeat_age_ms)?;
        l.set_item("offset_ms", link.offset_ms.map(|(offset, _)| offset))?;
        l.set_item("offset_error_ms", link.offset_ms.map(|(_, error)| error))?;
        l.set_item("health", link.health)?;
        l.set_item("last_chunk_accepted", link.last_chunk_accepted)?;
        l.set_item("last_chunk_applied", link.last_chunk_applied)?;
        l.set_item("queue_depth", link.queue_depth)?;
        let rejected_by = PyDict::new(py);
        for (reason, n) in &link.rejected_by {
            rejected_by.set_item(reason, n)?;
        }
        l.set_item(
            "rejected",
            link.rejected_by.iter().map(|(_, n)| n).sum::<u64>(),
        )?;
        l.set_item("rejected_by", rejected_by)?;
        let clock_refused = PyList::empty(py);
        for r in &link.clock_refused {
            let refused = PyDict::new(py);
            refused.set_item("part", &r.part)?;
            refused.set_item("participant", &r.participant)?;
            refused.set_item("error_ms", r.error_ms)?;
            refused.set_item("bound_ms", r.bound_ms)?;
            clock_refused.append(refused)?;
        }
        l.set_item("clock_refused", clock_refused)?;
        let published = PyDict::new(py);
        for (part, sent, coalesced) in &link.published {
            let p = PyDict::new(py);
            p.set_item("published", sent)?;
            p.set_item("coalesced", coalesced)?;
            published.set_item(part, p)?;
        }
        l.set_item("published", published)?;
        let run = link
            .run
            .as_ref()
            .map(|run| {
                let r = PyDict::new(py);
                r.set_item("starts", run.starts)?;
                r.set_item("completions", run.completions)?;
                let skipped = PyDict::new(py);
                for (reason, n) in &run.skipped {
                    skipped.set_item(reason, n)?;
                }
                r.set_item("skipped", skipped)?;
                r.set_item("chunks_sent", run.chunks_sent)?;
                r.set_item("pending_ms", run.pending_ms)?;
                r.set_item("latency_p50_ms", run.latency_p50_ms)?;
                r.set_item("latency_p99_ms", run.latency_p99_ms)?;
                r.set_item("drifting", run.drifting)?;
                PyResult::Ok(r)
            })
            .transpose()?;
        l.set_item("run", run)?;
        let seen = PyDict::new(py);
        for (part, seq) in &link.last_seq_seen {
            seen.set_item(part, seq)?;
        }
        l.set_item("last_seq_seen", seen)?;
        links.set_item(link.participant, l)?;
    }
    d.set_item("links", links)?;
    Ok(d)
}

pub(super) fn held_list<'py>(
    py: Python<'py>,
    state: Option<&rlmesh_session::wire::AuthoritySnapshot>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    let Some(state) = state else {
        return Ok(list);
    };
    for held in &state.held {
        let d = PyDict::new(py);
        d.set_item("robot", held.robot.as_str())?;
        d.set_item("reason", sdk::reason_name(held.reason.code))?;
        d.set_item("detail", &held.reason.detail)?;
        d.set_item("at_ns", held.reason.at_ns)?;
        d.set_item("message", state.held_refusal(&held.robot))?;
        list.append(d)?;
    }
    Ok(list)
}

pub(super) fn lockstep_stats<'py>(
    py: Python<'py>,
    stats: &LockstepStats,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("clock", "lockstep")?;
    d.set_item("starts", stats.starts)?;
    d.set_item("chunks_sent", stats.chunks_sent)?;
    let episodes = PyList::empty(py);
    for episode in &stats.episodes {
        let e = PyDict::new(py);
        e.set_item("return", episode.reward)?;
        e.set_item("steps", episode.steps)?;
        e.set_item("terminated", episode.terminated)?;
        e.set_item("truncated", episode.truncated)?;
        episodes.append(e)?;
    }
    d.set_item("episodes", episodes)?;
    Ok(d)
}
