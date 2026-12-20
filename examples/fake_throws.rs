//! Sends made-up Throws through the reporting client, for trying it out
//! against the test Scorekeeper (or a real one):
//!
//!   cargo run --bin test-scorekeeper
//!   cargo run --example fake_throws -- --board 3 --count 9

use std::time::Duration;

use chrono::Utc;
use clap::Parser;
use ochewatch::report::DEFAULT_URL;
use ochewatch::{Bed, BoardNumber, Reporter, ReporterConfig, Score, Segment};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 1)]
    board: u32,
    /// Scorekeeper URL; `{boardnumber}` is replaced by the Board number.
    #[arg(long, default_value = DEFAULT_URL)]
    url: String,
    #[arg(long, default_value_t = 9)]
    count: u32,
    /// Time between Throws.
    #[arg(long, value_name = "MS", default_value_t = 1000)]
    interval_ms: u64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ochewatch=debug".into()),
        )
        .init();
    let args = Args::parse();
    let reporter = Reporter::start(ReporterConfig {
        url: args.url,
        ..ReporterConfig::new(BoardNumber(args.board))
    })?;

    let mut rng = Utc::now().timestamp_subsec_nanos() | 1;
    for i in 0..args.count {
        if i > 0 {
            tokio::time::sleep(Duration::from_millis(args.interval_ms)).await;
        }
        let throw = reporter.report(random_score(&mut rng), Utc::now());
        println!("reported #{} {}", throw.sequence, throw.score);
    }

    let stats = reporter.shutdown().await;
    println!(
        "reported {}, delivered {}, dropped {}",
        stats.reported, stats.delivered, stats.dropped
    );
    Ok(())
}

fn random_score(state: &mut u32) -> Score {
    // xorshift32: good enough for fake darts.
    let mut next = |n: u32| {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state % n
    };
    let bed = match next(20) {
        0 => Bed::Outside,
        1 => Bed::OuterBull,
        2 => Bed::Bull,
        3..=5 => Bed::Treble,
        6..=7 => Bed::Double,
        8..=13 => Bed::OuterSingle,
        _ => Bed::InnerSingle,
    };
    let segment = match bed {
        Bed::OuterBull | Bed::Bull => Segment::BULL,
        _ => Segment::new(next(20) as u8 + 1).unwrap(),
    };
    Score::new(segment, bed).unwrap()
}
