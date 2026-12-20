//! Reporting client against a scripted in-process Scorekeeper.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use ochewatch::report::ReportStats;
use ochewatch::{Bed, BoardNumber, Reporter, ReporterConfig, Score, Segment, Throw};
use tokio::time::Instant;

/// Answers each POST with the next scripted status (204 once the script runs
/// out, or always `fallback` if set) and records every request it receives.
#[derive(Default)]
struct Mock {
    script: Mutex<VecDeque<(StatusCode, Duration)>>,
    fallback: Option<StatusCode>,
    requests: Mutex<Vec<(Throw, StatusCode)>>,
}

impl Mock {
    fn scripted(script: &[StatusCode]) -> Self {
        Mock {
            script: Mutex::new(script.iter().map(|&s| (s, Duration::ZERO)).collect()),
            ..Default::default()
        }
    }

    fn always(status: StatusCode) -> Self {
        Mock {
            fallback: Some(status),
            ..Default::default()
        }
    }

    /// Sequence numbers of every request, in arrival order.
    fn attempts(&self) -> Vec<u64> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .map(|(t, _)| t.sequence)
            .collect()
    }

    /// Sequence numbers of the requests that were answered with success.
    fn accepted(&self) -> Vec<u64> {
        let requests = self.requests.lock().unwrap();
        requests
            .iter()
            .filter(|(_, status)| status.is_success())
            .map(|(t, _)| t.sequence)
            .collect()
    }
}

async fn handle(State(mock): State<Arc<Mock>>, Json(throw): Json<Throw>) -> StatusCode {
    let (status, delay) = mock.script.lock().unwrap().pop_front().unwrap_or((
        mock.fallback.unwrap_or(StatusCode::NO_CONTENT),
        Duration::ZERO,
    ));
    mock.requests.lock().unwrap().push((throw, status));
    tokio::time::sleep(delay).await;
    status
}

async fn serve(mock: Mock) -> (Arc<Mock>, SocketAddr) {
    let mock = Arc::new(mock);
    let app = Router::new()
        .route("/score/{boardnumber}", post(handle))
        .with_state(mock.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (mock, addr)
}

fn config(addr: SocketAddr) -> ReporterConfig {
    ReporterConfig {
        url: format!("http://{addr}/score/{{boardnumber}}"),
        retry_window: Duration::from_millis(500),
        request_timeout: Duration::from_millis(200),
        ..ReporterConfig::new(BoardNumber(4))
    }
}

fn t20() -> Score {
    Score::new(Segment::new(20).unwrap(), Bed::Treble).unwrap()
}

fn stats(reported: u64, delivered: u64, dropped: u64) -> ReportStats {
    ReportStats {
        reported,
        delivered,
        dropped,
    }
}

#[tokio::test]
async fn delivers_throws_in_order_with_sequence_numbers() {
    let (mock, addr) = serve(Mock::default()).await;
    let reporter = Reporter::start(config(addr)).unwrap();

    let landed = Utc::now();
    let first = reporter.report(t20(), landed);
    reporter.report(Score::new(Segment::BULL, Bed::Bull).unwrap(), landed);
    reporter.report(t20(), landed);

    assert_eq!(reporter.shutdown().await, stats(3, 3, 0));
    assert_eq!(mock.accepted(), [1, 2, 3]);
    let received = mock.requests.lock().unwrap()[0].0.clone();
    assert_eq!(received, first);
    assert_eq!(received.board_number, BoardNumber(4));
    assert_eq!(received.timestamp, landed);
}

#[tokio::test]
async fn retries_server_errors_until_delivered() {
    let (mock, addr) = serve(Mock::scripted(&[
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::TOO_MANY_REQUESTS,
    ]))
    .await;
    // Backoff is 100, 200, 400 ms, so the fourth attempt is at ~700 ms.
    let reporter = Reporter::start(ReporterConfig {
        retry_window: Duration::from_secs(2),
        ..config(addr)
    })
    .unwrap();
    reporter.report(t20(), Utc::now());

    assert_eq!(reporter.shutdown().await, stats(1, 1, 0));
    assert_eq!(mock.attempts(), [1, 1, 1, 1]);
}

#[tokio::test]
async fn later_throws_wait_for_earlier_ones() {
    let (mock, addr) = serve(Mock::scripted(&[
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::SERVICE_UNAVAILABLE,
    ]))
    .await;
    let reporter = Reporter::start(config(addr)).unwrap();
    for _ in 0..3 {
        reporter.report(t20(), Utc::now());
    }

    assert_eq!(reporter.shutdown().await, stats(3, 3, 0));
    assert_eq!(mock.attempts(), [1, 1, 1, 2, 3]);
    assert_eq!(mock.accepted(), [1, 2, 3]);
}

#[tokio::test]
async fn drops_throws_after_retry_window() {
    let (mock, addr) = serve(Mock::always(StatusCode::SERVICE_UNAVAILABLE)).await;
    let reporter = Reporter::start(config(addr)).unwrap();

    let start = Instant::now();
    reporter.report(t20(), Utc::now());
    reporter.report(t20(), Utc::now());
    let result = reporter.shutdown().await;
    let elapsed = start.elapsed();

    assert_eq!(result, stats(2, 0, 2));
    assert!(mock.attempts().len() > 2, "retried: {:?}", mock.attempts());
    // Both windows run concurrently: the second Throw doesn't get a fresh
    // window after waiting behind the first.
    assert!(elapsed >= Duration::from_millis(500), "{elapsed:?}");
    assert!(elapsed < Duration::from_millis(900), "{elapsed:?}");
    assert!(mock.accepted().is_empty());
}

#[tokio::test]
async fn delivery_resumes_after_a_drop() {
    let mut script = vec![StatusCode::SERVICE_UNAVAILABLE; 4];
    script.extend([StatusCode::NO_CONTENT]);
    let (mock, addr) = serve(Mock::scripted(&script)).await;
    let reporter = Reporter::start(ReporterConfig {
        // The first Throw uses up its window on 503s; the second gets the rest.
        retry_window: Duration::from_millis(600),
        ..config(addr)
    })
    .unwrap();
    reporter.report(t20(), Utc::now());
    tokio::time::sleep(Duration::from_millis(700)).await;
    reporter.report(t20(), Utc::now());

    assert_eq!(reporter.shutdown().await, stats(2, 1, 1));
    assert_eq!(mock.accepted(), [2]);
}

#[tokio::test]
async fn rejected_throws_are_not_retried() {
    let (mock, addr) = serve(Mock::scripted(&[StatusCode::BAD_REQUEST])).await;
    let reporter = Reporter::start(config(addr)).unwrap();
    reporter.report(t20(), Utc::now());
    reporter.report(t20(), Utc::now());

    assert_eq!(reporter.shutdown().await, stats(2, 1, 1));
    assert_eq!(mock.attempts(), [1, 2]);
}

#[tokio::test]
async fn slow_scorekeeper_is_retried_after_request_timeout() {
    let mock = Mock::default();
    mock.script
        .lock()
        .unwrap()
        .push_back((StatusCode::NO_CONTENT, Duration::from_millis(400)));
    let (mock, addr) = serve(mock).await;
    let reporter = Reporter::start(ReporterConfig {
        retry_window: Duration::from_secs(2),
        ..config(addr)
    })
    .unwrap();
    reporter.report(t20(), Utc::now());

    assert_eq!(reporter.shutdown().await, stats(1, 1, 0));
    // The retry arrives while the slow first request is still being handled:
    // the Scorekeeper sees the same Throw twice and must de-duplicate.
    assert_eq!(mock.attempts(), [1, 1]);
}

#[tokio::test]
async fn unreachable_scorekeeper_drops_after_window() {
    // Grab a free port, then close it so nothing is listening.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let reporter = Reporter::start(config(addr)).unwrap();
    let start = Instant::now();
    reporter.report(t20(), Utc::now());

    assert_eq!(reporter.shutdown().await, stats(1, 0, 1));
    assert!(start.elapsed() >= Duration::from_millis(500));
}

#[tokio::test]
async fn stats_track_pending_throws() {
    let (_mock, addr) = serve(Mock::always(StatusCode::SERVICE_UNAVAILABLE)).await;
    let reporter = Reporter::start(config(addr)).unwrap();
    reporter.report(t20(), Utc::now());
    reporter.report(t20(), Utc::now());

    let now = reporter.stats();
    assert_eq!(now, stats(2, 0, 0));
    assert_eq!(now.pending(), 2);
    assert_eq!(reporter.shutdown().await.pending(), 0);
}
