//! ochewatch: open-source steel-tip darts autoscoring.
//!
//! See `GLOSSARY.md` for terminology and `docs/adr/` for design decisions.

pub mod report;
pub mod score;
pub mod throw;

pub use report::{Reporter, ReporterConfig};
pub use score::{Bed, Score, Segment};
pub use throw::{BoardNumber, Throw};
