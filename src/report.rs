//! Reporting client: pushes each Throw to the Scorekeeper, best-effort.
//!
//! See ADR 0006. Throws are POSTed one at a time, in order. A Throw that can't
//! be delivered is retried for [`ReporterConfig::retry_window`] (counted from
//! when it was reported) and then logged and dropped. Throws behind it wait
//! their turn, and their own windows keep running while they wait, so a
//! Scorekeeper outage never produces a burst of stale Throws once it recovers.
//! A Throw is never retracted or amended.

use std::error::Error as _;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use chrono::{DateTime, Utc};
use reqwest::{StatusCode, Url};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::{debug, error, info, warn};

use crate::score::Score;
use crate::throw::{BoardNumber, Throw};

/// Placeholder in [`ReporterConfig::url`] that is replaced by the Board number.
pub const BOARD_NUMBER_PLACEHOLDER: &str = "{boardnumber}";

/// Default Scorekeeper URL: the test Scorekeeper on the same machine.
pub const DEFAULT_URL: &str = "http://localhost:12345/score/{boardnumber}";

const INITIAL_BACKOFF: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_secs(1);

#[derive(Debug, Clone)]
pub struct ReporterConfig {
    pub board_number: BoardNumber,
    /// Where to POST Throws. `{boardnumber}` is replaced by the Board number.
    pub url: String,
    /// How long after being reported a Throw may still be delivered. After
    /// that it's stale (likely to be credited to the wrong player) and is
    /// dropped.
    pub retry_window: Duration,
    /// Upper bound for a single HTTP request, further capped by what is left
    /// of the retry window.
    pub request_timeout: Duration,
}

impl ReporterConfig {
    pub fn new(board_number: BoardNumber) -> Self {
        ReporterConfig {
            board_number,
            url: DEFAULT_URL.to_owned(),
            retry_window: Duration::from_secs(5),
            request_timeout: Duration::from_secs(2),
        }
    }

    /// The URL with the Board number filled in, if it's a valid `http://` URL.
    pub fn resolved_url(&self) -> Result<Url, ConfigError> {
        let raw = self
            .url
            .replace(BOARD_NUMBER_PLACEHOLDER, &self.board_number.to_string());
        let url = Url::parse(&raw).map_err(|source| ConfigError::InvalidUrl {
            url: raw.clone(),
            source,
        })?;
        if url.scheme() != "http" {
            return Err(ConfigError::UnsupportedScheme(url.scheme().to_owned()));
        }
        Ok(url)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("invalid Scorekeeper URL {url:?}: {source}")]
    InvalidUrl {
        url: String,
        source: url::ParseError,
    },
    #[error("unsupported Scorekeeper URL scheme {0:?}: only http:// is supported")]
    UnsupportedScheme(String),
    #[error("could not create HTTP client: {0}")]
    Client(#[from] reqwest::Error),
}

/// Counts of Throws by what happened to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReportStats {
    pub reported: u64,
    pub delivered: u64,
    pub dropped: u64,
}

impl ReportStats {
    /// Reported, but not yet delivered or dropped.
    pub fn pending(&self) -> u64 {
        self.reported - self.delivered - self.dropped
    }
}

#[derive(Default)]
struct Counters {
    delivered: AtomicU64,
    dropped: AtomicU64,
}

struct Queued {
    throw: Throw,
    deadline: Instant,
}

/// Handle to the background task that delivers Throws for one Board.
///
/// Must be created inside a Tokio runtime.
pub struct Reporter {
    board_number: BoardNumber,
    /// The last sequence number handed out. The lock is held while enqueuing
    /// so Throws enter the queue in sequence order.
    last_sequence: Mutex<u64>,
    queue: mpsc::UnboundedSender<Queued>,
    retry_window: Duration,
    counters: Arc<Counters>,
    worker: JoinHandle<()>,
}

impl Reporter {
    pub fn start(config: ReporterConfig) -> Result<Self, ConfigError> {
        let url = config.resolved_url()?;
        let client = reqwest::Client::builder()
            .user_agent(concat!("ochewatch/", env!("CARGO_PKG_VERSION")))
            .build()?;
        let (queue, rx) = mpsc::unbounded_channel();
        let counters = Arc::new(Counters::default());
        let worker = Worker {
            client,
            url,
            request_timeout: config.request_timeout,
            retry_window: config.retry_window,
            counters: counters.clone(),
        };
        let worker = tokio::spawn(worker.run(rx));
        Ok(Reporter {
            board_number: config.board_number,
            last_sequence: Mutex::new(0),
            queue,
            retry_window: config.retry_window,
            counters,
            worker,
        })
    }

    /// Queues a Throw for delivery and returns it. Never blocks on the network.
    pub fn report(&self, score: Score, landed_at: DateTime<Utc>) -> Throw {
        let mut last = self.last_sequence.lock().unwrap();
        *last += 1;
        let throw = Throw {
            board_number: self.board_number,
            sequence: *last,
            timestamp: landed_at,
            score,
        };
        let queued = Queued {
            throw: throw.clone(),
            deadline: Instant::now() + self.retry_window,
        };
        if self.queue.send(queued).is_err() {
            // Only possible if the worker panicked.
            error!(
                sequence = throw.sequence,
                "reporter is not running; dropped Throw"
            );
            self.counters.dropped.fetch_add(1, Ordering::Relaxed);
        }
        throw
    }

    pub fn stats(&self) -> ReportStats {
        ReportStats {
            reported: *self.last_sequence.lock().unwrap(),
            delivered: self.counters.delivered.load(Ordering::Relaxed),
            dropped: self.counters.dropped.load(Ordering::Relaxed),
        }
    }

    /// Stops accepting Throws and waits until every queued Throw has been
    /// delivered or dropped. This takes at most the retry window.
    pub async fn shutdown(self) -> ReportStats {
        let stats_before = self.stats();
        let Reporter {
            queue,
            worker,
            counters,
            ..
        } = self;
        drop(queue);
        if let Err(e) = worker.await {
            error!("reporter task failed: {e}");
        }
        ReportStats {
            reported: stats_before.reported,
            delivered: counters.delivered.load(Ordering::Relaxed),
            dropped: counters.dropped.load(Ordering::Relaxed),
        }
    }
}

struct Worker {
    client: reqwest::Client,
    url: Url,
    request_timeout: Duration,
    retry_window: Duration,
    counters: Arc<Counters>,
}

impl Worker {
    async fn run(self, mut rx: mpsc::UnboundedReceiver<Queued>) {
        while let Some(queued) = rx.recv().await {
            let counter = if self.deliver(&queued).await {
                &self.counters.delivered
            } else {
                &self.counters.dropped
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Tries to deliver one Throw until it succeeds, is rejected, or its
    /// deadline passes. Returns whether it was delivered.
    async fn deliver(&self, queued: &Queued) -> bool {
        let throw = &queued.throw;
        let sequence = throw.sequence;
        let score = throw.score.to_string();
        let mut backoff = INITIAL_BACKOFF;
        let mut attempts = 0u32;
        let mut last_failure = None;

        loop {
            let now = Instant::now();
            let remaining = queued.deadline.saturating_duration_since(now);
            if remaining.is_zero() {
                let reason = last_failure.unwrap_or_else(|| "waited behind earlier Throws".into());
                warn!(
                    sequence,
                    %score,
                    attempts,
                    "dropped Throw: not delivered within {:?} ({reason})",
                    self.retry_window
                );
                return false;
            }

            attempts += 1;
            let result = self
                .client
                .post(self.url.clone())
                .json(throw)
                .timeout(self.request_timeout.min(remaining))
                .send()
                .await;

            let failure = match result {
                Ok(response) if response.status().is_success() => {
                    if attempts == 1 {
                        debug!(sequence, %score, "delivered Throw");
                    } else {
                        info!(sequence, %score, attempts, "delivered Throw after retrying");
                    }
                    return true;
                }
                Ok(response) if is_retryable(response.status()) => {
                    format!("HTTP {}", response.status())
                }
                Ok(response) => {
                    let status = response.status();
                    let body = response.text().await.unwrap_or_default();
                    error!(
                        sequence,
                        %score,
                        "dropped Throw: Scorekeeper rejected it with HTTP {status}: {}",
                        body.trim()
                    );
                    return false;
                }
                Err(e) => describe(&e),
            };

            debug!(sequence, attempts, "delivery failed, will retry: {failure}");
            last_failure = Some(failure);
            tokio::time::sleep_until((now + backoff).min(queued.deadline)).await;
            backoff = (backoff * 2).min(MAX_BACKOFF);
        }
    }
}

/// Server trouble that may go away. Other 4xx responses mean the Scorekeeper
/// understood the request and refused it, so sending it again won't help.
fn is_retryable(status: StatusCode) -> bool {
    status.is_server_error()
        || status == StatusCode::REQUEST_TIMEOUT
        || status == StatusCode::TOO_MANY_REQUESTS
}

/// reqwest's top-level message omits the cause ("connection refused", ...).
fn describe(e: &reqwest::Error) -> String {
    let mut message = e.to_string();
    let mut source = e.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_in_board_number() {
        let mut config = ReporterConfig::new(BoardNumber(7));
        assert_eq!(
            config.resolved_url().unwrap().as_str(),
            "http://localhost:12345/score/7"
        );
        config.url = "http://league.local/api/boards/{boardnumber}/throws?v=1".into();
        assert_eq!(
            config.resolved_url().unwrap().as_str(),
            "http://league.local/api/boards/7/throws?v=1"
        );
    }

    #[test]
    fn url_without_placeholder_is_used_as_is() {
        let mut config = ReporterConfig::new(BoardNumber(7));
        config.url = "http://10.0.0.5/throws".into();
        assert_eq!(
            config.resolved_url().unwrap().as_str(),
            "http://10.0.0.5/throws"
        );
    }

    #[test]
    fn rejects_bad_urls() {
        let mut config = ReporterConfig::new(BoardNumber(7));
        config.url = "not a url".into();
        assert!(matches!(
            config.resolved_url(),
            Err(ConfigError::InvalidUrl { .. })
        ));
        config.url = "https://league.example/score/{boardnumber}".into();
        assert!(matches!(
            config.resolved_url(),
            Err(ConfigError::UnsupportedScheme(_))
        ));
    }

    #[test]
    fn retryable_statuses() {
        assert!(is_retryable(StatusCode::INTERNAL_SERVER_ERROR));
        assert!(is_retryable(StatusCode::SERVICE_UNAVAILABLE));
        assert!(is_retryable(StatusCode::REQUEST_TIMEOUT));
        assert!(is_retryable(StatusCode::TOO_MANY_REQUESTS));
        assert!(!is_retryable(StatusCode::BAD_REQUEST));
        assert!(!is_retryable(StatusCode::NOT_FOUND));
        assert!(!is_retryable(StatusCode::UNPROCESSABLE_ENTITY));
    }
}
