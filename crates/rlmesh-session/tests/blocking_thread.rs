#![allow(clippy::unwrap_used)]

use std::future::Future;
use std::task::Poll;
use std::time::Duration;

use rlmesh_session::channel::{DialOptions, ListenOptions, connect, handler_fn, listen};
use rlmesh_session::transport::{Transport, TransportConfig, open_local_listener};
use rlmesh_session::wire::{CtlError, CtlStatus, ServerKind};

fn timer_survives(sibling: impl Future<Output = ()> + Send + 'static) -> bool {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let handle = runtime.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            let mut timer = Box::pin(tokio::time::sleep(Duration::from_millis(5)));
            let mut sibling = Some(Box::pin(sibling));
            std::future::poll_fn(|cx| {
                if timer.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(());
                }
                if let Some(mut polled) = sibling.take() {
                    std::thread::sleep(Duration::from_millis(50));
                    let _ = polled.as_mut().poll(cx);
                    std::mem::forget(polled);
                }
                Poll::Pending
            })
            .await;
        });
        let _ = done.send(());
    });
    let survived = finished.recv_timeout(Duration::from_secs(10)).is_ok();
    std::mem::forget(runtime);
    survived
}

#[test]
fn opening_a_transport_takes_no_wakeup_of_another_future() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (host, base) = runtime
        .block_on(open_local_listener([127, 0, 0, 1].into()))
        .unwrap();
    let opened = timer_survives(async move {
        let _ = Transport::open(&TransportConfig::per_class_tcp(base)).await;
    });
    assert!(opened, "a transport's open took a pending wakeup");
    drop(host);
}

#[test]
fn dropping_a_transport_takes_no_wakeup_of_another_future() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (host, base) = runtime
        .block_on(open_local_listener([127, 0, 0, 1].into()))
        .unwrap();
    let client = runtime
        .block_on(Transport::open(&TransportConfig::per_class_tcp(base)))
        .unwrap();
    let dropped = timer_survives(async move { drop(client) });
    assert!(dropped, "a transport's close took a pending wakeup");
    drop(host);
}

#[test]
fn dropping_a_pair_connection_takes_no_wakeup_of_another_future() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (serving, client) = runtime.block_on(async {
        let refusing = handler_fn(|_| async { Err(CtlError::new(CtlStatus::Unsupported, "no")) });
        let options = ListenOptions::default();
        let serving = listen("127.0.0.1:0/eval/env", ServerKind::Env, refusing, options)
            .await
            .unwrap();
        let dial = DialOptions {
            ride: false,
            ..DialOptions::default()
        };
        let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial)
            .await
            .unwrap();
        (serving, client)
    });
    let dropped = timer_survives(async move { drop(client) });
    assert!(dropped, "a dropped connection took a pending wakeup");
    drop(serving);
}
