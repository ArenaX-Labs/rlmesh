use super::*;

#[derive(Default)]
struct Gated {
    events: std::sync::Mutex<Vec<&'static str>>,
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
    panics: bool,
}

impl Gated {
    fn note(&self, event: &'static str) {
        self.events.lock().unwrap().push(event);
    }
}

#[async_trait]
impl LockstepHandler for Gated {
    async fn handle(&self, _request: Request) -> Result<LockstepReply, GymError> {
        self.note("call");
        Ok(LockstepReply::default())
    }

    fn plays(&self) -> bool {
        true
    }

    async fn play(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
        cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        for _ in 0..play.count {
            if cancel.is_cancelled() {
                break;
            }
            self.note("tick");
            self.entered.notify_one();
            self.release.notified().await;
            assert!(!self.panics, "the env broke inside its tick");
            self.note("ticked");
            out.send(LockstepTicks::default())?;
        }
        Ok(LockstepTicks::default())
    }
}

struct Discard;

impl TickOut for Discard {
    fn send(&mut self, _ticks: LockstepTicks) -> Result<(), GymError> {
        Ok(())
    }
}

#[tokio::test]
async fn a_direct_play_given_up_mid_tick_finishes_that_tick_before_the_next_call() {
    let gated = Arc::new(Gated::default());
    let handler: Arc<dyn LockstepHandler> = gated.clone();
    let link = DirectLink::new(Arc::downgrade(&handler));
    let play = LockstepPlay {
        count: 4,
        ..LockstepPlay::default()
    };
    let mut discard = Discard;
    tokio::select! {
        _ = link.play(play, &mut discard) => panic!("the play waits on its first tick"),
        () = gated.entered.notified() => {}
    }
    let reset = link.call(Request::Reset(LockstepReset::default()), None);
    tokio::pin!(reset);
    tokio::select! {
        biased;
        _ = &mut reset => panic!("the reset ran inside the play's tick"),
        () = tokio::task::yield_now() => {}
    }
    gated.release.notify_one();
    reset.await.unwrap();
    assert_eq!(*gated.events.lock().unwrap(), ["tick", "ticked", "call"]);
}

#[tokio::test]
async fn a_measured_decode_survives_an_unmeasured_wire_and_adds_to_a_measured_one() {
    let handled = || async {
        Ok(LockstepReply {
            timing: Some(rlmesh_session::wire::EndpointTiming {
                decode_ns: Some(1_234),
                ..Default::default()
            }),
            ..LockstepReply::default()
        })
    };
    let arrived = std::time::Instant::now();
    let alone = timed(handled(), arrived, Duration::ZERO).await.unwrap();
    assert_eq!(alone.timing.unwrap().decode_ns, Some(1_234));
    let summed = timed(handled(), arrived, Duration::from_nanos(66))
        .await
        .unwrap();
    assert_eq!(summed.timing.unwrap().decode_ns, Some(1_300));
}

#[tokio::test]
async fn replies_that_end_early_name_the_server_going_away() {
    let robot = ParticipantId::new("env").unwrap();
    let started = tokio::time::Instant::now();
    let gone = unanswered(&robot, started, Duration::from_secs(600));
    assert!(
        matches!(&gone, GymError::Closed(why) if why.contains("'env' went away")),
        "{gone:?}"
    );
    let late = unanswered(&robot, started, Duration::from_millis(50));
    assert!(matches!(late, GymError::Timeout(_)), "{late:?}");
}

#[test]
fn dropping_a_zenoh_link_takes_no_wakeup_of_another_future() {
    use crate::lockstep::testing::{LinkedHost, timer_survives};
    use rlmesh_session::wire::{PriorityClass, Role};

    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (host, driver, link) = runtime.block_on(async {
        let host = LinkedHost::start().await;
        let driver = host
            .attach("driver", Role::Controller, PriorityClass::Model)
            .await;
        let session = crate::lockstep::session::lockstep_session(driver.transport(), &host.address)
            .await
            .unwrap();
        let robot = ParticipantId::new("robot").unwrap();
        let link = ZenohLink::new(
            session,
            host.keys().lockstep(&robot),
            driver.sealer(),
            robot,
            LeaseToken(0),
        );
        (host, driver, link)
    });
    let dropped = timer_survives(async move { drop(link) });
    assert!(dropped, "a dropped link's session took a pending wakeup");
    drop((driver, host));
}

/// Starts a play of `lanes` on `link` and gives it up while its first tick runs.
async fn abandon(gated: &Gated, link: &DirectLink, lanes: Vec<u32>) {
    let play = LockstepPlay {
        lanes,
        count: 4,
        ..LockstepPlay::default()
    };
    let mut discard = Discard;
    tokio::select! {
        _ = link.play(play, &mut discard) => panic!("the play waits on its first tick"),
        () = gated.entered.notified() => {}
    }
}

fn reset(lanes: Vec<u32>) -> Request {
    Request::Reset(LockstepReset {
        lanes,
        ..LockstepReset::default()
    })
}

/// Whether `call` is still waiting once everything else that can run has.
async fn waits<F: std::future::Future>(call: std::pin::Pin<&mut F>) -> bool {
    tokio::select! {
        biased;
        _ = call => false,
        () = tokio::task::yield_now() => true,
    }
}

#[tokio::test]
async fn every_later_caller_waits_for_an_abandoned_tick_and_an_unrelated_lane_does_not() {
    let gated = Arc::new(Gated::default());
    let handler: Arc<dyn LockstepHandler> = gated.clone();
    let first = DirectLink::new(Arc::downgrade(&handler));
    abandon(&gated, &first, vec![0]).await;

    let cancelled = first.call(reset(vec![0]), None);
    tokio::pin!(cancelled);
    assert!(waits(cancelled.as_mut()).await);
    drop(cancelled);

    let relet = DirectLink::new(Arc::downgrade(&handler));
    let again = relet.call(reset(vec![0]), None);
    tokio::pin!(again);
    assert!(
        waits(again.as_mut()).await,
        "a fresh link after the first waiter gave up still waits for the tick"
    );
    relet
        .call(reset(vec![1]), None)
        .await
        .expect("lane 1 shares nothing with the abandoned play");
    assert_eq!(*gated.events.lock().unwrap(), ["tick", "call"]);

    gated.release.notify_one();
    again.await.unwrap();
    assert_eq!(
        *gated.events.lock().unwrap(),
        ["tick", "call", "ticked", "call"]
    );
}

#[tokio::test]
async fn a_panic_in_an_abandoned_tick_fails_every_later_call_on_its_lanes() {
    let gated = Arc::new(Gated {
        panics: true,
        ..Gated::default()
    });
    let handler: Arc<dyn LockstepHandler> = gated.clone();
    let link = DirectLink::new(Arc::downgrade(&handler));
    abandon(&gated, &link, Vec::new()).await;
    gated.release.notify_one();
    for _ in 0..2 {
        let fresh = DirectLink::new(Arc::downgrade(&handler));
        let refused = fresh.call(reset(vec![0]), None).await.unwrap_err();
        assert!(refused.to_string().contains("panicked"), "{refused}");
    }
    assert_eq!(*gated.events.lock().unwrap(), ["tick"]);
}

/// A handler that takes plans and plays nothing, as an env does while a recorder tees it.
struct PlansOnly;

#[async_trait]
impl LockstepHandler for PlansOnly {
    async fn handle(&self, _request: Request) -> Result<LockstepReply, GymError> {
        Ok(LockstepReply::default())
    }

    fn plans(&self) -> bool {
        true
    }
}

#[test]
fn a_direct_link_states_plans_apart_from_plays() {
    let handler: Arc<dyn LockstepHandler> = Arc::new(PlansOnly);
    let link = DirectLink::new(Arc::downgrade(&handler));
    assert!(!link.plays());
    assert!(
        link.plans(),
        "a chunking env still gets its plans one tick per request"
    );
}
