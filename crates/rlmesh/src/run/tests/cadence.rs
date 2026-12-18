use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::binding::model::ModelObservation;
use crate::binding::{CadenceDecl, Replan, replan_cadence};

/// A model served elsewhere: it reports `reports` and counts how often it is asked.
struct Server {
    reports: Option<u32>,
    asked: AtomicUsize,
}

#[async_trait::async_trait]
impl crate::model::ModelHandler for Server {
    async fn predict(&mut self, _: ModelObservation) -> Result<Vec<rlmesh_spaces::SpaceValue>> {
        unreachable!("only asked for its cadence")
    }

    async fn reported_execution_horizon(&mut self) -> Result<Option<u32>> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        Ok(self.reports)
    }
}

fn declares(loaded: Option<i128>, timing: Option<i128>, chunk: Option<u32>) -> CadenceDecl {
    CadenceDecl {
        execution_horizon: loaded,
        timing_execution: timing,
        native_chunk: chunk,
    }
}

/// A case: who names the cadence, what the model declares, what a server reports (`None`: not
/// served), the cadence or the refusal, and whether the server was asked.
type Row = (
    &'static str,
    Replan,
    CadenceDecl,
    Option<Option<u32>>,
    std::result::Result<u32, &'static str>,
    bool,
);

#[test]
fn the_caller_names_the_cadence_else_the_model_its_server_first_then_its_declarations() {
    let nothing = CadenceDecl::default();
    let local = declares(Some(3), Some(2), Some(8));
    let timed = declares(None, Some(2), Some(8));
    let rows: [Row; 13] = [
        (
            "clock sets it",
            Replan::Ticks(4),
            local,
            Some(Some(6)),
            Ok(4),
            false,
        ),
        (
            "clock sets it in time",
            Replan::Clock,
            local,
            Some(Some(6)),
            Ok(1),
            false,
        ),
        (
            "clock sets more than the chunk",
            Replan::Ticks(16),
            local,
            None,
            Err("replan_every=16 ticks exceeds the model's chunk of 8"),
            false,
        ),
        (
            "clock sets it, nothing declared",
            Replan::Ticks(5),
            nothing,
            None,
            Ok(5),
            false,
        ),
        (
            "clock follows a local model",
            Replan::Model,
            local,
            None,
            Ok(3),
            false,
        ),
        (
            "clock follows a local model's spec",
            Replan::Model,
            timed,
            None,
            Ok(2),
            false,
        ),
        (
            "clock follows a local model past its chunk",
            Replan::Model,
            declares(Some(16), None, Some(8)),
            None,
            Err("execution_horizon=16 exceeds the model's declared native_chunk=8"),
            false,
        ),
        (
            "clock follows a local model with a bad spec",
            Replan::Model,
            declares(None, Some(0), None),
            None,
            Err("timing.execution must be >= 1, got 0"),
            false,
        ),
        (
            "clock follows a served model",
            Replan::Model,
            nothing,
            Some(Some(6)),
            Ok(6),
            true,
        ),
        (
            "clock follows a served model over its local declarations",
            Replan::Model,
            local,
            Some(Some(6)),
            Ok(6),
            true,
        ),
        (
            "clock follows a served model reporting none",
            Replan::Model,
            timed,
            Some(None),
            Ok(2),
            true,
        ),
        (
            "served model reports none, nothing declared",
            Replan::Model,
            nothing,
            Some(None),
            Ok(1),
            true,
        ),
        (
            "nothing declared",
            Replan::Model,
            nothing,
            None,
            Ok(1),
            false,
        ),
    ];
    for (row, replan, declared, served, expected, probed) in rows {
        let mut server = served.map(|reports| Server {
            reports,
            asked: AtomicUsize::new(0),
        });
        let handler = server
            .as_mut()
            .map(|server| server as &mut dyn crate::model::ModelHandler);
        let got = crate::drive::block_on_library(replan_cadence(replan, declared, handler));
        match (got, expected) {
            (Ok(got), Ok(want)) => assert_eq!(got, want, "{row}"),
            (Err(error), Err(text)) => {
                assert_eq!(error.class(), ErrorClass::ValueError, "{row}");
                assert!(error.to_string().contains(text), "{row}: {error}");
            }
            (got, _) => panic!("{row}: {got:?}"),
        }
        let asked = server.map_or(0, |server| server.asked.load(Ordering::Relaxed));
        assert_eq!(
            asked,
            usize::from(probed),
            "{row}: the server was asked {asked} times"
        );
    }
}

#[test]
fn a_model_that_declares_no_cadence_leaves_it_to_the_env_chunk() {
    use crate::binding::{declared_cadence, default_cadence};
    let nothing = CadenceDecl::default();
    let open = crate::drive::block_on_library(declared_cadence(Replan::Model, nothing, None));
    assert_eq!(open.unwrap(), None);
    let named = CadenceDecl {
        execution_horizon: Some(1),
        ..CadenceDecl::default()
    };
    let one = crate::drive::block_on_library(declared_cadence(Replan::Model, named, None));
    assert_eq!(
        one.unwrap(),
        Some(1),
        "declaring 1 is not declaring nothing"
    );
    assert_eq!(default_cadence(None, 16), 16);
    assert_eq!(default_cadence(None, 1), 1);
    assert_eq!(default_cadence(Some(32), 16), 32);
}
