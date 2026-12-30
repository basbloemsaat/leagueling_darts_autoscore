# Setting up a Board's computer

How to install leagueling darts autoscore on the computer attached to a Board's cameras, so it starts by itself when the computer is switched on. This works on a NUC or similar x86-64 mini PC, or a Raspberry Pi 5, running a Linux distribution with systemd, such as Debian or Ubuntu.

The computer is assumed to be on the venue network already (see [ADR 0009](adr/0009-configured-through-web-interface.md)). Everything after installation is done from a phone or laptop through leagueling darts autoscore's web interface.

## Cameras

Plug each camera into its own USB port on the computer itself, not into a shared hub. Webcams reserve a fixed share of USB bandwidth when they start, and three of them on one hub can leave the third without enough to start at 720p.

leagueling darts autoscore identifies cameras by the port they're plugged into, so a camera stays in its slot across reboots as long as nobody swaps the cables. Label the cables with their port, so they go back in the same place after the rig has been moved.

## Install

You need [uv](https://docs.astral.sh/uv/) and a copy of the leagueling darts autoscore repository on the computer:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh    # installs uv for your user
git clone https://github.com/basbloemsaat/leagueling_darts_autoscore.git
cd leagueling_darts_autoscore
```

Install leagueling darts autoscore and its service, and start it:

```sh
deploy/install.sh
```

It asks for your password, as it uses `sudo`. It installs leagueling darts autoscore together with its own copy of Python into `/opt/leagueling_darts_autoscore`, with exactly the package versions in `uv.lock`, which are the ones it was tested with. This takes about 450 MB, mostly OpenCV, ONNX Runtime and Python. Everything leagueling darts autoscore runs lives there, so the service doesn't depend on any user's home directory or on the distribution's Python version.

The service runs as a throwaway user of its own, with access to the cameras but not to anyone's files. It starts when the computer boots, and is restarted if it ever crashes.

### The Board ID

The first time, the installer makes a **Board ID**: a GUID such as `3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35`, which goes with every Throw reported to the Scorekeeper. The installer shows it at the end, and it's in the settings in the web interface too, where it can't be changed. Tell whoever looks after the Scorekeeper which Board it belongs to.

Installing again, such as to update, keeps the Board ID. To change it, ask for that:

```sh
deploy/install.sh --new-board-id        # make a new one
deploy/install.sh --board-id 3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35    # use this one
```

The second is for when a computer is replaced: give the new one the Board ID of the old one, also when installing for the first time, and the Scorekeeper won't notice the difference. Never give two Boards the same one. After a change, the Scorekeeper sees a Board it doesn't know yet, and earlier Recordings keep the old Board ID.

If the computer has a firewall, open the web interface's port to the venue network. With ufw:

```sh
sudo ufw allow 12345/tcp
```

## First use

Open `http://<computer>:12345/` from a phone or laptop on the same network, using the computer's IP address (`hostname -I` shows it) or its local name, such as `board3` or `board3.local`. Other domain names are refused, unless they're the computer's own full hostname, so that a website can't pose as leagueling darts autoscore.

1. **Choose the admin password straight away.** Until one is set, whoever opens the interface first gets to choose it.
2. Assign the three **cameras**. They're listed by name and the USB port they're plugged into. Check the live images to see which camera is which.
3. Leave the **camera resolution** at 1280×720, the full resolution of the OV9732 cameras in Autodarts-compatible rigs. Images are used at that resolution everywhere, so a lower one costs precision. Cameras are read 10 times a second: choose a lower resolution only if a camera stays well below 10 fps, which is shown under its image. After changing it, the cameras are calibrated afresh; a Calibration made by hand has to be made again.
4. **Adjust the image** of each camera, with the lighting as it is during play and nobody in front of the board. Webcams keep adjusting exposure, white balance and focus by themselves, which makes the image change when nothing on the board did, and makes the cameras look different from each other. Under each camera, press **Adjust image**, wait until the image looks right, and press **Keep as it is now**. Then correct what's needed: the wires and a dart's point should be sharp, white areas shouldn't be washed out, and white should look the same in every camera. A shorter exposure with more light is better than a longer one, and one close to 100 ms leaves a camera too little time for 10 frames per second. What can be adjusted depends on the camera. Do this before making Recordings: cameras can't be adjusted while recording.
5. Set the **Scorekeeper URL** if the Scorekeeper isn't on this computer. `{boardid}` in the URL is replaced by the [Board ID](#the-board-id).
6. Leave **Start recording automatically** on to collect footage without anyone looking after the Board: recording then starts whenever the computer is switched on. It doesn't start by itself while you're setting up, because cameras can't be changed or adjusted while recording. So when you're done, press **Start recording**, or restart the computer. If you want to change the cameras later, press **Stop recording** first; it then stays off until you start it, or until the next restart. Leave **Compact Recordings** on, too, unless you need every recorded frame.
7. **Calibrate** the cameras: take the darts out of the board, press **Click the 20** under each camera, and click the black Segment 20 or its number in the image. Then check that the green lines follow the board's wires and rings, and that the green **20** is on the 20.

Settings take effect straight away, without a restart.

### Calibration

leagueling darts autoscore finds the board by its colours: the red and green rings, and the black and cream Segments. What colours can't show is which Segment is 20, which is why you click it. That's needed once per camera. From then on, cameras calibrate themselves when they start, after every Takeout, and after the lighting changes or a camera moves; **Calibrate now** does it straight away.

- **The green lines are right, but the green 20 is on another Segment:** press **Click the 20** again. Do this too after mounting a camera differently. A camera that was only nudged doesn't need it.
- **The board isn't found:** make sure there's nobody in front of it, and that the image isn't too dark, washed out or tinted (**Adjust image**). The rings have to look clearly red and green.
- **It still isn't found, or the lines are off:** use **Calibrate by hand** under the camera, and switch **Calibrate the cameras automatically** off in the settings to keep that.

If there's a keypoint model on the computer (see [model.md](model.md#putting-a-model-on-a-board)), it says which Segment is 20 until you've clicked it, and calibrates a camera when the colours can't be made out.

## Day to day

```sh
systemctl status leagueling_darts_autoscore          # is it running?
journalctl -u leagueling_darts_autoscore -f          # follow the log
sudo systemctl restart leagueling_darts_autoscore    # restart it
```

Settings, the admin password, Calibrations, Recordings and the keypoint model, if you put one there, are kept in `/var/lib/leagueling_darts_autoscore`, and the Board ID in `/etc/leagueling_darts_autoscore`. Frames in which nothing on the board changes are mostly left out, so a Board where nobody plays takes only a few MB per Recording; play takes about 4 MB per Throw at 1280×720, and people moving in view of the cameras add to that. With **Compact Recordings** switched off, every frame is kept, which takes about 3.5 GB per hour (see [recording-format.md](recording-format.md#compacting)). After 30 minutes, a new Recording takes over. A Recording stops by itself when less than 1 GB is free; if recording is automatic, it goes on once at least 3 GB is free. Download Recordings from the web interface and delete them there once they're copied off. Recordings that were downloaded completely are marked. To delete many at once, press **Select smaller than**, for those in which nothing happened, or **Select downloaded**, or tick them yourself, and then press **Delete selected**. **Deselect all** clears the selection. You have to be logged in as admin, and every update logs you out.

**Forgotten admin password:** delete the password file and restart. The next person to open the web interface chooses a new one, so open it yourself right away.

```sh
sudo rm /var/lib/leagueling_darts_autoscore/admin-password
sudo systemctl restart leagueling_darts_autoscore
```

## Updating

Restarting stops a Recording in progress (what was recorded so far is kept, and compacted after the restart), so update when nobody is playing:

```sh
cd leagueling_darts_autoscore
git pull
deploy/install.sh
```

A Board that was installed when Boards still had a number gets a Board ID at its next update. The number is no longer used, and `{boardnumber}` in its Scorekeeper URL becomes `{boardid}`.

The web interface used to be on port 8080, and is now on 12345. If the computer has a firewall, open the new port and close the old one:

```sh
sudo ufw allow 12345/tcp
sudo ufw delete allow 8080/tcp
```

The default Scorekeeper URL used to have port 12345, and now has 12344. A Board that still uses that default is switched over by itself. A Scorekeeper on the Board's own computer has to listen on 12344, or any other free port that's in the Scorekeeper URL.

The top of the web interface shows the date and time of the latest commit in the software that's running. After updating, it should be that of `git log -1`.

## Uninstalling

```sh
sudo systemctl disable --now leagueling_darts_autoscore
sudo rm /etc/systemd/system/leagueling_darts_autoscore.service
sudo systemctl daemon-reload
sudo rm -rf /opt/leagueling_darts_autoscore
```

This leaves the settings and Recordings, in `/var/lib/private/leagueling_darts_autoscore`, and the Board ID, in `/etc/leagueling_darts_autoscore`; delete those too to remove everything.
