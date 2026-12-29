# A Board is identified by a GUID made when installing

Every **Board** gets a **Board ID**, a random GUID that the installer makes the first time, instead of a number typed into the web interface. It goes with every **Throw** sent to the **Scorekeeper** and into every **Recording**. Nobody has to hand out numbers, two venues can't end up with the same one, and a Board that hasn't been set up yet can't report Throws as if it were Board 1.

It changes only on request when installing again. It's kept in `/etc`, apart from the settings, so the engine can read it but neither the engine nor its web interface can change it: changing it halfway through a match would credit Throws to a Board the Scorekeeper doesn't know. Whoever replaces a Board's computer can pass on the old Board ID.

## Considered Options

- **A Board number, set in the web interface**: we did this, and dropped it. It started at 1 for every Board, so forgetting to set it mixed up two Boards without anyone noticing, and it was only unique within one venue.
- **The computer's own ID, such as `/etc/machine-id` or a MAC address**: rejected; it identifies the computer rather than the Board, so it changes when the computer is replaced.
- **A name for people next to the GUID**: left out for now. The Scorekeeper decides what a Board is called, and shows it to players; the engine only shows the first part of the GUID.

## Consequences

The Scorekeeper has to know which Board ID is which Board, and has to accept text where there used to be a number.
