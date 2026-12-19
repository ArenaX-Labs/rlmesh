use super::*;

struct TrialRow {
    name: &'static str,
    declared: &'static [&'static str],
    base: Option<u64>,
    sent: bool,
    ordinals: &'static [u64],
}

#[tokio::test]
async fn every_reset_mints_a_trial_ordinal_and_only_a_declaring_env_receives_it() {
    let rows = [
        TrialRow {
            name: "declared from a base",
            declared: &["trial_index"],
            base: Some(100),
            sent: true,
            ordinals: &[100, 101, 102],
        },
        TrialRow {
            name: "declared from zero",
            declared: &["trial_index"],
            base: None,
            sent: true,
            ordinals: &[0, 1, 2],
        },
        TrialRow {
            name: "declared another option",
            declared: &["something_else"],
            base: Some(7),
            sent: false,
            ordinals: &[7, 8],
        },
    ];
    for row in rows {
        let env = TestEnv::default();
        let hooks = Arc::new(RecordingHooks::default());
        let mut spec = trial_spec(row.ordinals.len() as u64, row.declared);
        spec.trial_index_base = row.base;

        let report = new_driver(spec, env.clone(), TestModel::default(), hooks.clone())
            .run()
            .await
            .unwrap();

        let minted: Vec<Option<u64>> = row.ordinals.iter().copied().map(Some).collect();
        let options = env.reset_options.lock().unwrap().clone();
        if row.sent {
            assert_eq!(
                options.iter().map(recorded_trial).collect::<Vec<_>>(),
                minted
                    .iter()
                    .map(|ordinal| ordinal.map(|ordinal| ordinal as i64))
                    .collect::<Vec<_>>(),
                "{}",
                row.name
            );
        } else {
            assert!(options.iter().all(Option::is_none), "{}", row.name);
        }
        assert_eq!(
            report
                .episodes
                .iter()
                .map(|episode| episode.trial_index)
                .collect::<Vec<_>>(),
            minted,
            "{}",
            row.name
        );
        assert_eq!(
            *hooks.started_trials.lock().unwrap(),
            minted,
            "{}",
            row.name
        );
        assert_eq!(
            *hooks.completed_trials.lock().unwrap(),
            minted,
            "{}",
            row.name
        );
    }
}

#[test]
fn a_multi_lane_reset_sends_the_trial_ordinals_as_a_list_in_lane_order() {
    let mut spec = trial_spec(1, &["trial_index"]);
    declare_reset_options(&mut spec, &["trial_index"]);

    let options = rlmesh::binding::runtime::reset_options_for(
        &spec.env_contract,
        rlmesh::binding::runtime::TRIAL_INDEX_OPTION,
        &[41, 42],
    )
    .expect("a declaring env receives options");

    use rlmesh_spaces::MetaValue::{Int, List};
    assert_eq!(
        options.get("trial_index"),
        Some(&List(vec![Int(41), Int(42)]))
    );
}
