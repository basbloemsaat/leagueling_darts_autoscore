//! Test Scorekeeper: receives Throws over HTTP and prints them.
//!
//! Stands in for the league software during development. It checks every
//! Throw against the wire format, reports gaps, duplicates and engine restarts
//! in the sequence numbers, and can simulate a slow or failing Scorekeeper to
//! exercise the reporting client's retries.
//!
//!   POST /score/{boardnumber}   receive a Throw (see docs/scorekeeper-api.md)
//!   GET  /score/{boardnumber}   every Throw received for that Board, as JSON

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use chrono::{Local, Utc};
use clap::Parser;
use ochewatch::{BoardNumber, Throw};

#[derive(Parser)]
#[command(about = "Test Scorekeeper: receives Throws from ochewatch and prints them")]
struct Args {
    /// Address to listen on. Use 0.0.0.0:12345 to accept Throws from other machines.
    #[arg(long, default_value = "127.0.0.1:12345")]
    listen: SocketAddr,

    /// Answer every Nth POST with 503 Service Unavailable, to exercise retries.
    #[arg(long, value_name = "N")]
    fail_every: Option<u64>,

    /// Wait this long before answering each POST, to simulate a slow Scorekeeper.
    #[arg(long, value_name = "MS", default_value_t = 0)]
    delay_ms: u64,
}

#[derive(Default)]
struct BoardLog {
    throws: Vec<Throw>,
    /// Index in `throws` where the current engine run started.
    run_start: usize,
}

struct AppState {
    boards: Mutex<BTreeMap<BoardNumber, BoardLog>>,
    posts: AtomicU64,
    fail_every: Option<u64>,
    delay: Duration,
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let args = Args::parse();
    let state = Arc::new(AppState {
        boards: Mutex::default(),
        posts: AtomicU64::new(0),
        fail_every: args.fail_every.filter(|&n| n > 0),
        delay: Duration::from_millis(args.delay_ms),
    });
    let app = Router::new()
        .route("/score/{boardnumber}", post(receive).get(list))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    println!(
        "test Scorekeeper listening on http://{}/score/{{boardnumber}}",
        listener.local_addr()?
    );
    if let Some(n) = args.fail_every.filter(|&n| n > 0) {
        println!(
            "simulating failure: POST #{n}, #{}, #{}, ... get 503",
            2 * n,
            3 * n
        );
    }
    if args.delay_ms > 0 {
        println!("simulating slowness: {} ms per POST", args.delay_ms);
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
}

async fn receive(
    State(state): State<Arc<AppState>>,
    Path(board): Path<u32>,
    body: Result<Json<Throw>, JsonRejection>,
) -> Response {
    let n = state.posts.fetch_add(1, Ordering::Relaxed) + 1;
    tokio::time::sleep(state.delay).await;
    if state.fail_every.is_some_and(|every| n % every == 0) {
        println!("board {board:<3} POST #{n}: simulated failure, answering 503");
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }

    let throw = match body {
        Ok(Json(throw)) => throw,
        Err(rejection) => {
            println!("board {board:<3} !! rejected: {}", rejection.body_text());
            return rejection.into_response();
        }
    };
    if throw.board_number != BoardNumber(board) {
        let message = format!(
            "board_number {} in body doesn't match {board} in URL",
            throw.board_number
        );
        println!("board {board:<3} !! rejected: {message}");
        return (StatusCode::BAD_REQUEST, message).into_response();
    }

    let mut boards = state.boards.lock().unwrap();
    let log = boards.entry(throw.board_number).or_default();
    let arrival = classify(&log.throws[log.run_start..], &throw);
    print_throw(&throw);
    match arrival {
        Arrival::InOrder => {}
        Arrival::FirstSeenAt(seq) => println!(
            "          (first Throw seen from this Board is #{seq}; earlier ones were sent before we started)"
        ),
        Arrival::Gap { from, to } if from == to => println!("          !! missing #{from}"),
        Arrival::Gap { from, to } => println!("          !! missing #{from}-#{to}"),
        Arrival::Duplicate => {
            println!("          (duplicate of a Throw already received; ignored)");
            return StatusCode::NO_CONTENT.into_response();
        }
        Arrival::Restarted => println!("          !! sequence restarted at #1: engine restarted?"),
        Arrival::Unexpected { last } => {
            println!(
                "          !! out of order: #{} after #{last}",
                throw.sequence
            )
        }
    }
    if arrival == Arrival::Restarted {
        log.run_start = log.throws.len();
    }
    log.throws.push(throw);
    StatusCode::NO_CONTENT.into_response()
}

async fn list(State(state): State<Arc<AppState>>, Path(board): Path<u32>) -> Json<Vec<Throw>> {
    let boards = state.boards.lock().unwrap();
    Json(
        boards
            .get(&BoardNumber(board))
            .map(|log| log.throws.clone())
            .unwrap_or_default(),
    )
}

fn print_throw(throw: &Throw) {
    let latency = Utc::now() - throw.timestamp;
    let score = throw.score;
    println!(
        "board {:<3} #{:<4} {:<5} {:>3}  {:<13} landed {}  ({} ms ago)",
        throw.board_number,
        throw.sequence,
        score.to_string(),
        score.points(),
        score.bed(),
        throw.timestamp.with_timezone(&Local).format("%H:%M:%S%.3f"),
        latency.num_milliseconds(),
    );
}

#[derive(Debug, PartialEq, Eq)]
enum Arrival {
    /// The next sequence number, or #1 from a Board we haven't heard from.
    InOrder,
    /// The first Throw from this Board, but not #1.
    FirstSeenAt(u64),
    /// Throws were skipped (dropped by the engine after failing to deliver).
    Gap { from: u64, to: u64 },
    /// Identical to a Throw already received (a retry after a lost response).
    Duplicate,
    /// Back to #1: the engine restarted.
    Restarted,
    /// A lower sequence number that isn't a duplicate or a restart.
    Unexpected { last: u64 },
}

/// How `throw` relates to the Throws received since the engine last started.
fn classify(run: &[Throw], throw: &Throw) -> Arrival {
    let seq = throw.sequence;
    match run.last().map(|t| t.sequence) {
        None if seq == 1 => Arrival::InOrder,
        None => Arrival::FirstSeenAt(seq),
        Some(last) if seq == last + 1 => Arrival::InOrder,
        Some(last) if seq > last + 1 => Arrival::Gap {
            from: last + 1,
            to: seq - 1,
        },
        Some(_) if run.contains(throw) => Arrival::Duplicate,
        Some(_) if seq == 1 => Arrival::Restarted,
        Some(last) => Arrival::Unexpected { last },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeDelta;
    use ochewatch::{Bed, Score, Segment};

    fn throw(sequence: u64, second: i64) -> Throw {
        Throw {
            board_number: BoardNumber(1),
            sequence,
            timestamp: chrono::DateTime::UNIX_EPOCH + TimeDelta::seconds(second),
            score: Score::new(Segment::new(20).unwrap(), Bed::Treble).unwrap(),
        }
    }

    #[test]
    fn classifies_arrivals() {
        let run = [throw(1, 0), throw(2, 1), throw(3, 2)];
        assert_eq!(classify(&[], &throw(1, 0)), Arrival::InOrder);
        assert_eq!(classify(&[], &throw(9, 0)), Arrival::FirstSeenAt(9));
        assert_eq!(classify(&run, &throw(4, 3)), Arrival::InOrder);
        assert_eq!(
            classify(&run, &throw(5, 3)),
            Arrival::Gap { from: 4, to: 4 }
        );
        assert_eq!(
            classify(&run, &throw(7, 3)),
            Arrival::Gap { from: 4, to: 6 }
        );
        assert_eq!(classify(&run, &throw(3, 2)), Arrival::Duplicate);
        assert_eq!(classify(&run, &throw(1, 0)), Arrival::Duplicate);
        assert_eq!(classify(&run, &throw(1, 60)), Arrival::Restarted);
        assert_eq!(
            classify(&run, &throw(2, 60)),
            Arrival::Unexpected { last: 3 }
        );
    }
}
