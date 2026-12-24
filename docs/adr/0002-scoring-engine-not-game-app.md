# leagueling darts autoscore reports single Throws; game rules belong to the receiving software

leagueling darts autoscore is a headless service that reports each **Throw** that lands in a **Board**, one at a time, to external software (initially our local league's homegrown system, called over HTTP). It doesn't group throws into visits, count darts, or know anything about legs, busts or checkouts: those are rules, and rules belong to whoever keeps the score. That might be the league software, or a game app we build later as a separate project. Keeping rules out lets one engine serve any game format and keeps the detection problem the only hard problem here.

## Considered Options

- **Engine also closes visits on Takeout**: rejected; visit boundaries are a rule concern, and the receiving software can decide them.
- **Full darts app with game modes**: rejected; game UIs already exist, and building another would pull effort away from accuracy.
