#![allow(clippy::unwrap_used)]

mod common;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use common::echo::{joined, observation};
use common::echo_contract;
use rlmesh::binding::model::{ModelHandler, ModelObservation, ResolveOptions};
use rlmesh::lockstep::{ModelBinding, ModelService, ServedModel};
use rlmesh_spaces::SpaceValue;

const CHILD: &str = "RLMESH_TEST_SERVED_MODEL_CHILD";

struct Echo(Duration);

#[rlmesh::binding::async_trait]
impl ModelHandler for Echo {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        tokio::time::sleep(self.0).await;
        observation.decoded_lanes()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn served_model_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let pause = std::env::var("RLMESH_TEST_SERVED_MODEL_PAUSE")
        .ok()
        .and_then(|ms| ms.parse().ok())
        .map(Duration::from_millis)
        .unwrap_or_default();
    let binding = ModelBinding::bind("127.0.0.1:0/model").await.unwrap();
    let address = rlmesh_session::address::Address::participant(&binding.address()).unwrap();
    let port = address.host.and_then(|host| host.port).unwrap();
    println!("PORT {port}");
    let service = Arc::new(ModelService::new(Echo(pause), String::new()));
    binding
        .serve(
            service,
            Duration::from_secs(10),
            tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
}

struct Model {
    child: std::process::Child,
    port: String,
    key: String,
}

impl Model {
    fn start(pause: Duration) -> Self {
        use std::io::BufRead;
        let (identity, key) = rlmesh_session::address::launch_identity().unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "served_model_child", "--nocapture"])
            .env(CHILD, "1")
            .env(
                "RLMESH_TEST_SERVED_MODEL_PAUSE",
                pause.as_millis().to_string(),
            )
            .env(
                rlmesh_session::address::HOST_IDENTITY_VAR,
                identity.as_str(),
            )
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
        let port = loop {
            let line = lines.next().expect("the child serves").unwrap();
            if let Some(port) = line.strip_prefix("PORT ") {
                break port.to_string();
            }
        };
        Self {
            child,
            port,
            key: key.to_string(),
        }
    }

    fn address(&self) -> String {
        format!("127.0.0.1:{}#{}/model", self.port, self.key)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn dialled(address: &str, route: &str) -> ServedModel {
    joined(ServedModel::new(address, Duration::from_secs(20)), route).await
}

async fn round(address: &str) {
    let a = dialled(address, "a").await;
    let mut b = dialled(address, "b").await;
    let mut a = Some(a);
    let mut predict: Pin<Box<dyn Future<Output = _>>> = Box::pin(b.predict(observation("b")));
    let actions = std::future::poll_fn(|cx| {
        let polled = predict.as_mut().poll(cx);
        if polled.is_pending()
            && let Some(a) = a.take()
        {
            std::thread::sleep(Duration::from_millis(50));
            drop(a);
            return Poll::Pending;
        }
        polled
    })
    .await
    .unwrap();
    assert_eq!(actions.len(), 1);
    drop(predict);
    b.on_close().await.unwrap();
}

#[test]
fn dropping_a_driver_never_takes_the_reply_of_another_on_the_same_thread() {
    let model = Model::start(Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    const ROUNDS: usize = 5;
    for n in 0..ROUNDS {
        let (done, finished) = std::sync::mpsc::channel();
        let (handle, address) = (runtime.handle().clone(), model.address());
        std::thread::spawn(move || {
            handle.block_on(round(&address));
            let _ = done.send(());
        });
        assert!(
            finished.recv_timeout(Duration::from_secs(30)).is_ok(),
            "round {n} of {ROUNDS}: the predict's reply was lost while another driver dropped"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_predict_waits_its_own_deadline_and_fails_at_once_when_the_model_is_gone() {
    use rlmesh::ext::ErrorExt;

    let mut model = Model::start(Duration::from_secs(600));
    let silent = ServedModel::new(model.address(), Duration::from_secs(20))
        .with_request_timeout(Duration::from_secs(1));
    let mut silent = joined(silent, "a").await;
    let started = std::time::Instant::now();
    let err = silent.predict(observation("a")).await.unwrap_err();
    let waited = started.elapsed();
    assert!(
        (Duration::from_secs(1)..Duration::from_secs(5)).contains(&waited),
        "{waited:?}: {err}"
    );
    assert!(matches!(err, rlmesh::Error::Timeout(..)), "{err}");
    assert!(err.is_transient(), "{err}");

    let address = model.address();
    let (host, _) = address.rsplit_once('/').unwrap();
    let absent = ServedModel::new(format!("{host}/absent"), Duration::from_secs(2));
    let err = absent
        .route_setup()
        .unwrap()
        .resolve_adapter(
            "a",
            &echo_contract(),
            ResolveOptions {
                execution_horizon: 1,
                ..Default::default()
            },
        )
        .await
        .expect_err("no such model");
    assert!(!err.is_transient(), "{err}");
    let text = err.to_string();
    assert!(
        text.contains("refused a dial for model 'absent'") && text.contains("another server"),
        "{text}"
    );

    let mut driver = dialled(&model.address(), "b").await;
    let predict = tokio::spawn(async move { driver.predict(observation("b")).await });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let killed = std::time::Instant::now();
    model.child.kill().unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(30), predict)
        .await
        .expect("the predict ends once the model is gone")
        .unwrap();
    let ended = killed.elapsed();
    let err = outcome.expect_err("no model answered");
    assert!(
        ended < Duration::from_secs(5),
        "ended {ended:?} after: {err}"
    );
    assert!(err.is_transient(), "{err}");
    assert!(err.to_string().contains("went away"), "{err}");
}

#[test]
fn a_wrong_key_refuses_every_driver_on_the_thread_at_once_and_for_good() {
    use rlmesh::ext::ErrorExt;

    let model = Model::start(Duration::ZERO);
    let (_, wrong) = rlmesh_session::address::launch_identity().unwrap();
    let wrong = wrong.to_string();
    let address = format!("127.0.0.1:{}#{wrong}/model", model.port);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let started = std::time::Instant::now();
    let refused = runtime.block_on(async {
        let joins = (0..3).map(|route| {
            let model = ServedModel::new(address.clone(), Duration::from_secs(600));
            async move {
                model
                    .route_setup()
                    .unwrap()
                    .resolve_adapter(
                        &format!("{route}"),
                        &echo_contract(),
                        ResolveOptions::default(),
                    )
                    .await
                    .map(|_| ())
            }
        });
        tokio::time::timeout(Duration::from_secs(30), futures::future::join_all(joins))
            .await
            .expect("every driver is refused, none waits out its timeout")
    });
    let took = started.elapsed();
    assert!(took < Duration::from_secs(5), "refused in {took:?}");
    let predicted = runtime.block_on(async {
        let mut model = ServedModel::new(address.clone(), Duration::from_secs(600));
        model.predict(observation("0")).await.map(|_| ())
    });
    for outcome in refused.into_iter().chain([predicted]) {
        let err = outcome.expect_err("a wrong key is refused");
        let text = err.to_string();
        assert!(!err.is_transient(), "{text}");
        assert!(text.contains("refused") && text.contains("key"), "{text}");
        assert!(!text.contains(&wrong[..20]), "the error repeats the key");
    }
}
