use super::*;

fn parsed(text: &str) -> Address {
    Address::participant(text).unwrap()
}

#[test]
fn a_route_names_its_drivers_stably_and_two_in_one_process_apart() {
    let address = parsed("127.0.0.1:7000/eval/cartpole");
    let first = SlotGuard::take(&address);
    let second = SlotGuard::take(&address);
    assert_ne!(first.name, second.name);
    assert!(first.name.as_str().starts_with("driver-"), "{}", first.name);
    assert!(first.name.as_str().ends_with("-1"), "{}", first.name);
    let first_name = first.name.clone();
    drop(first);
    let again = SlotGuard::take(&address);
    assert_eq!(again.name, first_name, "a freed slot is taken again");
    let other = SlotGuard::take(&parsed("127.0.0.1:7000/eval/pendulum"));
    assert_ne!(
        other.name.as_str().split('-').nth(1),
        again.name.as_str().split('-').nth(1)
    );
}

#[test]
fn a_reserved_session_binds_once_and_only_its_env_is_in_process() {
    let session = reserve_in_process();
    let address = parsed(&format!("{session}/env"));
    assert!(take_reserved(&address).is_some());
    assert!(take_reserved(&address).is_none());
    assert!(in_process_slot(&format!("{session}/env")).is_none());
}

#[test]
fn the_switches_read_their_variables() {
    assert!(!flag("RLMESH_TEST_UNSET_SWITCH"));
}
