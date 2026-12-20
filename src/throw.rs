//! A single dart that has landed in the Board, as reported to the Scorekeeper.

use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::score::Score;

/// The stable number that identifies a Board within a venue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BoardNumber(pub u32);

impl fmt::Display for BoardNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A single dart that has landed in the Board, together with its Score.
///
/// This is the body POSTed to the Scorekeeper. See `docs/scorekeeper-api.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Throw {
    pub board_number: BoardNumber,
    /// Per-Board, starts at 1 and goes up by one for every Throw detected,
    /// including Throws that end up being dropped, so the Scorekeeper can
    /// detect gaps and duplicates.
    pub sequence: u64,
    /// When the dart landed.
    pub timestamp: DateTime<Utc>,
    #[serde(flatten)]
    pub score: Score,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::{Bed, Segment};
    use serde_json::json;

    #[test]
    fn wire_format() {
        let throw = Throw {
            board_number: BoardNumber(3),
            sequence: 17,
            timestamp: "2026-12-20T19:31:05.250Z".parse().unwrap(),
            score: Score::new(Segment::new(20).unwrap(), Bed::Treble).unwrap(),
        };
        let value = serde_json::to_value(&throw).unwrap();
        assert_eq!(
            value,
            json!({
                "board_number": 3,
                "sequence": 17,
                "timestamp": "2026-12-20T19:31:05.250Z",
                "segment": 20,
                "bed": "treble",
                "multiplier": 3,
                "points": 60,
            })
        );
        assert_eq!(serde_json::from_value::<Throw>(value).unwrap(), throw);
    }

    #[test]
    fn rejects_inconsistent_score() {
        let value = json!({
            "board_number": 3,
            "sequence": 17,
            "timestamp": "2026-12-20T19:31:05.250Z",
            "segment": 20,
            "bed": "treble",
            "multiplier": 3,
            "points": 20,
        });
        assert!(serde_json::from_value::<Throw>(value).is_err());
    }
}
