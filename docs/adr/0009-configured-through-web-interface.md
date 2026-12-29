# Configured entirely through the web interface

A **Board** in a venue has no keyboard or screen, so everything a person needs to do on site is done through the engine's local web interface from a phone or laptop: camera assignment, the **Scorekeeper** URL, the manual **Calibration** fallback, and starting, stopping and downloading **Recordings**. The web interface is therefore not read-only; it is the engine's only on-site control surface. It still contains no game UI (see ADR 0002). The **Board ID** is the exception: it's made when installing, and only shown here (see ADR 0015).

Anyone on the venue network can view status. Changing anything requires a local admin password, set the first time the interface is opened, so a curious player can't redirect scores mid-match. The password exists only on the box and is not an account (see ADR 0004). Settings are stored in a TOML file on the box, written by the web interface, and take effect without a reboot.

Network setup is out of scope: the box is assumed to already be online when leagueling darts autoscore starts.

## Considered Options

- **Hand-edited config file only**: rejected; it needs SSH or a keyboard and screen, which nobody will have at the oche.
- **Wi-Fi hotspot fallback for first-time network setup**: deferred; fiddly to get right, and venue rigs can be put online beforehand.
