use std::sync::mpsc::{Receiver, Sender, channel};

use super::*;

/// An env that counts its steps, says when one starts and holds it until it is let go.
struct Held {
    steps: Arc<AtomicUsize>,
    entered: Sender<()>,
    gate: Receiver<()>,
    at: i64,
}

impl Env for Held {
    fn observation_space(&self) -> Space {
        Discrete::new(100, DiscreteOptions::default())
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn reset(&mut self, seed: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        self.at = seed.unwrap_or(0);
        Ok((Value::Int(self.at), InfoDict::new()))
    }
    fn step(&mut self, _: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.steps.fetch_add(1, Ordering::SeqCst);
        self.entered.send(()).unwrap();
        self.gate.recv().unwrap();
        self.at += 1;
        Ok((Value::Int(self.at), 1.0, false, false, InfoDict::new()))
    }
}

struct Holding {
    server: EnvServer,
    steps: Arc<AtomicUsize>,
    entered: Receiver<()>,
    gate: Sender<()>,
}

fn held() -> Holding {
    let steps = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered) = channel();
    let (gate, gate_rx) = channel();
    let env = Held {
        steps: steps.clone(),
        entered: entered_tx,
        gate: gate_rx,
        at: 0,
    };
    let server = EnvServer::new(env, quick()).unwrap();
    server.start().unwrap();
    Holding {
        server,
        steps,
        entered,
        gate,
    }
}

impl Holding {
    /// `remote` refuses a step without sending it, and a reset, whose answer is not the lost
    /// step's, makes it usable again.
    fn refuses_until_a_reset(&self, remote: &mut RemoteEnv) {
        let ran = self.steps.load(Ordering::SeqCst);
        for _ in 0..2 {
            let err = step(remote, 1).unwrap_err();
            assert_eq!(err.class(), ErrorClass::RuntimeError, "{err}");
            assert_eq!(
                err.to_string(),
                "RemoteEnv needs a reset before it can step: it has not reset the env on this \
                 connection, its last reset did not succeed, or its last step may have run \
                 without its answer arriving"
            );
        }
        assert_eq!(remote.render(None).unwrap(), None);
        assert_eq!(reset(remote, Some(40)).0, Value::Int(40));
        self.gate.send(()).unwrap();
        assert_eq!(step(remote, 1).unwrap().0, Value::Int(41));
        self.entered.recv().unwrap();
        assert_eq!(self.steps.load(Ordering::SeqCst), ran + 1);
    }
}

#[test]
fn a_step_that_timed_out_is_not_followed_by_another_until_a_reset() {
    let held = held();
    let options = RemoteEnvOptions::default()
        .address(held.server.address())
        .request_timeout(Duration::from_millis(250));
    let mut remote = RemoteEnv::new(options).unwrap();
    reset(&mut remote, None);
    let err = step(&mut remote, 1).unwrap_err();
    assert_eq!(err.class(), ErrorClass::TimeoutError);
    assert_eq!(
        err.to_string(),
        "operation timed out after 250ms waiting for the env's answer. The step may have run, so \
         reset the env before the next step"
    );
    held.entered.recv().unwrap();
    held.gate.send(()).unwrap();
    held.refuses_until_a_reset(&mut remote);
    remote.close().unwrap();
    held.server.shutdown().unwrap();
}

#[test]
fn a_step_cancelled_while_it_runs_is_not_followed_by_another_until_a_reset() {
    let held = held();
    let mut remote = dial(held.server.address()).unwrap();
    reset(&mut remote, None);
    let cancel = remote.cancel_handle();
    let err = std::thread::scope(|scope| {
        let stepping = scope.spawn(|| step(&mut remote, 1).unwrap_err());
        held.entered.recv().unwrap();
        cancel.cancel();
        stepping.join().unwrap()
    });
    assert_eq!(err, Error::Cancelled);
    held.gate.send(()).unwrap();
    held.refuses_until_a_reset(&mut remote);
    remote.close().unwrap();
    held.server.shutdown().unwrap();
}

#[test]
fn a_new_client_resets_the_env_before_its_first_step() {
    let held = held();
    for _ in 0..2 {
        let mut remote = dial(held.server.address()).unwrap();
        held.refuses_until_a_reset(&mut remote);
        remote.close().unwrap();
    }
    held.server.shutdown().unwrap();
}

/// Relays TCP connections to `to` until the runtime it returns is dropped.
fn relay(at: std::net::SocketAddr, to: std::net::SocketAddr) -> tokio::runtime::Runtime {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind(at))
        .expect("the relay's port");
    runtime.spawn(async move {
        while let Ok((mut from, _)) = listener.accept().await {
            tokio::spawn(async move {
                if let Ok(mut to) = tokio::net::TcpStream::connect(to).await {
                    let _ = tokio::io::copy_bidirectional(&mut from, &mut to).await;
                }
            });
        }
    });
    runtime
}

#[test]
fn a_connection_lost_in_the_middle_of_a_step_leaves_the_env_to_a_reset() {
    let held = held();
    let (host, rest) = held.server.address().split_once('#').unwrap();
    let at = std::net::TcpListener::bind(("127.0.0.1", 0))
        .unwrap()
        .local_addr()
        .unwrap();
    let to = host.parse().unwrap();
    let address = format!("{at}#{rest}");
    let link = relay(at, to);
    let mut remote = dial(&address).unwrap();
    reset(&mut remote, None);
    let err = std::thread::scope(|scope| {
        let stepping = scope.spawn(|| step(&mut remote, 1).unwrap_err());
        held.entered.recv().unwrap();
        link.shutdown_background();
        stepping.join().unwrap()
    });
    assert_eq!(err.class(), ErrorClass::ConnectionError, "{err}");
    assert!(
        err.to_string().ends_with(
            ". The step may have run, so reset the env before the next step, on a new connection \
             if this one is lost"
        ),
        "{err}"
    );
    held.gate.send(()).unwrap();

    let _link = relay(at, to);
    // The server holds the env for the lost client until it notices the loss too.
    let mut again = loop {
        if let Ok(again) = dial(&address) {
            break again;
        }
    };
    held.refuses_until_a_reset(&mut again);
    again.close().unwrap();
    held.server.shutdown().unwrap();
}
