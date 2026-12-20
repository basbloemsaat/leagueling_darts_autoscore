# Throws are pushed best-effort to the Scorekeeper and never amended

Each **Throw** is sent as an HTTP POST to a configurable per-**Board** URL (default `http://localhost:12345/score/{boardnumber}`). Failed calls are retried in order for about 5 seconds, then logged and dropped; each Throw carries a timestamp and a per-Board sequence number so the **Scorekeeper** can detect gaps and duplicates. Once reported, a Throw is never retracted or amended. A score that arrives late is likely credited to the wrong player, which is worse than a visible gap. Corrections live entirely in the Scorekeeper because the league system is homegrown and we can't change it to support a two-way protocol.

## Considered Options

- **Durable queue with indefinite retry**: rejected; stale Throws are actively harmful mid-game.
- **Retractions/corrections from the engine**: rejected for v1; needs Scorekeeper cooperation, and a dart falling out is a rules question. A separate feedback channel for training data may be added later.
