//! Where a dart landed, in scoring terms: [`Segment`], [`Bed`], multiplier and points.

use std::fmt;

use serde::{Deserialize, Serialize};

/// One of the twenty numbered wedges of the board (1–20), or the bull (25).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct Segment(u8);

impl Segment {
    pub const BULL: Segment = Segment(25);

    /// A numbered wedge (1–20) or the bull (25).
    pub fn new(value: u8) -> Result<Self, ScoreError> {
        match value {
            1..=20 | 25 => Ok(Segment(value)),
            _ => Err(ScoreError::InvalidSegment(value)),
        }
    }

    pub fn value(self) -> u8 {
        self.0
    }

    pub fn is_bull(self) -> bool {
        self.0 == 25
    }
}

impl TryFrom<u8> for Segment {
    type Error = ScoreError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Segment::new(value)
    }
}

impl From<Segment> for u8 {
    fn from(segment: Segment) -> u8 {
        segment.0
    }
}

impl fmt::Display for Segment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The distinct scoring area a dart lands in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bed {
    Double,
    OuterSingle,
    Treble,
    InnerSingle,
    OuterBull,
    Bull,
    /// In the board but beyond the double ring; scores nothing.
    Outside,
}

impl Bed {
    pub fn multiplier(self) -> u8 {
        match self {
            Bed::Outside => 0,
            Bed::OuterSingle | Bed::InnerSingle | Bed::OuterBull => 1,
            Bed::Double | Bed::Bull => 2,
            Bed::Treble => 3,
        }
    }

    fn is_bull(self) -> bool {
        matches!(self, Bed::OuterBull | Bed::Bull)
    }
}

impl fmt::Display for Bed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Bed::Double => "double",
            Bed::OuterSingle => "outer single",
            Bed::Treble => "treble",
            Bed::InnerSingle => "inner single",
            Bed::OuterBull => "outer bull",
            Bed::Bull => "bull",
            Bed::Outside => "outside",
        })
    }
}

/// Where a Throw landed in scoring terms.
///
/// Only consistent combinations can be built: the bull Beds go with Segment 25,
/// every other Bed with a numbered Segment. For [`Bed::Outside`] the Segment is
/// the wedge the dart is in, beyond the double ring.
///
/// Serialized as `segment`, `bed`, `multiplier` and `points`. The last two are
/// derived; when deserializing they must match the Segment and Bed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "WireScore", into = "WireScore")]
pub struct Score {
    segment: Segment,
    bed: Bed,
}

impl Score {
    pub fn new(segment: Segment, bed: Bed) -> Result<Self, ScoreError> {
        if segment.is_bull() != bed.is_bull() {
            return Err(ScoreError::BedNotInSegment { segment, bed });
        }
        Ok(Score { segment, bed })
    }

    pub fn segment(self) -> Segment {
        self.segment
    }

    pub fn bed(self) -> Bed {
        self.bed
    }

    pub fn multiplier(self) -> u8 {
        self.bed.multiplier()
    }

    pub fn points(self) -> u8 {
        self.segment.value() * self.multiplier()
    }
}

/// Darts shorthand: `T20`, `D16`, `S5`, `25` (outer bull), `BULL`, `OUT`.
impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.segment;
        match self.bed {
            Bed::Double => write!(f, "D{s}"),
            Bed::Treble => write!(f, "T{s}"),
            Bed::OuterSingle | Bed::InnerSingle => write!(f, "S{s}"),
            Bed::OuterBull => write!(f, "25"),
            Bed::Bull => write!(f, "BULL"),
            Bed::Outside => write!(f, "OUT"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScoreError {
    #[error("segment must be 1-20 or 25, got {0}")]
    InvalidSegment(u8),
    #[error("bed {bed:?} is not part of segment {segment}")]
    BedNotInSegment { segment: Segment, bed: Bed },
    #[error("{field} is {got}, but segment {segment} {bed:?} gives {expected}")]
    Inconsistent {
        field: &'static str,
        segment: Segment,
        bed: Bed,
        got: u8,
        expected: u8,
    },
}

#[derive(Serialize, Deserialize)]
struct WireScore {
    segment: Segment,
    bed: Bed,
    multiplier: u8,
    points: u8,
}

impl From<Score> for WireScore {
    fn from(score: Score) -> Self {
        WireScore {
            segment: score.segment,
            bed: score.bed,
            multiplier: score.multiplier(),
            points: score.points(),
        }
    }
}

impl TryFrom<WireScore> for Score {
    type Error = ScoreError;

    fn try_from(wire: WireScore) -> Result<Self, Self::Error> {
        let score = Score::new(wire.segment, wire.bed)?;
        for (field, got, expected) in [
            ("multiplier", wire.multiplier, score.multiplier()),
            ("points", wire.points, score.points()),
        ] {
            if got != expected {
                return Err(ScoreError::Inconsistent {
                    field,
                    segment: score.segment,
                    bed: score.bed,
                    got,
                    expected,
                });
            }
        }
        Ok(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn score(segment: u8, bed: Bed) -> Score {
        Score::new(Segment::new(segment).unwrap(), bed).unwrap()
    }

    #[test]
    fn segments_are_1_to_20_or_25() {
        assert!(Segment::new(0).is_err());
        assert!(Segment::new(1).is_ok());
        assert!(Segment::new(20).is_ok());
        assert!(Segment::new(21).is_err());
        assert!(Segment::new(25).is_ok());
        assert!(Segment::new(50).is_err());
    }

    #[test]
    fn points_follow_bed() {
        assert_eq!(score(20, Bed::Treble).points(), 60);
        assert_eq!(score(16, Bed::Double).points(), 32);
        assert_eq!(score(5, Bed::OuterSingle).points(), 5);
        assert_eq!(score(5, Bed::InnerSingle).points(), 5);
        assert_eq!(score(25, Bed::OuterBull).points(), 25);
        assert_eq!(score(25, Bed::Bull).points(), 50);
        assert_eq!(score(3, Bed::Outside).points(), 0);
    }

    #[test]
    fn bull_beds_only_in_bull_segment() {
        let twenty = Segment::new(20).unwrap();
        assert!(Score::new(twenty, Bed::Bull).is_err());
        assert!(Score::new(twenty, Bed::OuterBull).is_err());
        for bed in [
            Bed::Double,
            Bed::OuterSingle,
            Bed::Treble,
            Bed::InnerSingle,
            Bed::Outside,
        ] {
            assert!(Score::new(Segment::BULL, bed).is_err(), "{bed:?}");
        }
    }

    #[test]
    fn shorthand() {
        assert_eq!(score(20, Bed::Treble).to_string(), "T20");
        assert_eq!(score(16, Bed::Double).to_string(), "D16");
        assert_eq!(score(1, Bed::InnerSingle).to_string(), "S1");
        assert_eq!(score(25, Bed::OuterBull).to_string(), "25");
        assert_eq!(score(25, Bed::Bull).to_string(), "BULL");
        assert_eq!(score(7, Bed::Outside).to_string(), "OUT");
    }

    #[test]
    fn serializes_with_derived_fields() {
        let value = serde_json::to_value(score(19, Bed::OuterSingle)).unwrap();
        assert_eq!(
            value,
            json!({"segment": 19, "bed": "outer_single", "multiplier": 1, "points": 19})
        );
    }

    #[test]
    fn round_trips() {
        let s = score(25, Bed::Bull);
        let back: Score = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
    }

    #[test]
    fn rejects_inconsistent_wire_scores() {
        for bad in [
            json!({"segment": 20, "bed": "treble", "multiplier": 3, "points": 20}),
            json!({"segment": 20, "bed": "treble", "multiplier": 1, "points": 60}),
            json!({"segment": 20, "bed": "bull", "multiplier": 2, "points": 40}),
            json!({"segment": 21, "bed": "double", "multiplier": 2, "points": 42}),
            json!({"segment": 20, "bed": "triple", "multiplier": 3, "points": 60}),
        ] {
            assert!(
                serde_json::from_value::<Score>(bad.clone()).is_err(),
                "{bad}"
            );
        }
    }
}
