# LastZAlert

LastZAlert is a Python automation project for **Last Z: Survival Shooter** running on an Android device.

The bot uses ADB, screenshots, OpenCV/OCR and image matching to detect game elements and execute automated workflows.

## Project structure

    LastZAlert/
    ├── lastz_treasure_watcher.py
    ├── project_paths.py
    ├── start.sh
    ├── setup_env.sh
    ├── core/           Shared automation infrastructure
    ├── workflows/      Individual game workflows
    ├── templates/      Image matching templates
    ├── config/         Configuration modules and settings
    ├── runtime/        Local workflow state and preferences
    ├── scripts/        Standalone maintenance utilities
    ├── android_tools/  Android executables and sources
    ├── monitor/        Web interface
    ├── tests/          Regression tests
    ├── debug/          Debug screenshots
    ├── logs/           Application logs
    └── venv/           Local Python environment

The runtime, debug, logs and venv directories
are local to each installation and are not versioned.

Project paths are centralized in project_paths.py.

## Game calendar

Workflow schedules use the game calendar rather than
the local midnight boundary.

The daily reset is at 02:00 UTC, corresponding to
03:00 in winter and 04:00 in summer in Switzerland.

## Requirements

Tested on Ubuntu Linux with Python 3.

Install the required system packages:

    sudo apt update
    sudo apt install -y git python3 python3-full python3-venv android-tools-adb tesseract-ocr

## Installation

Clone the repository:

    git clone https://github.com/Auwia/LastZAlert.git
    cd LastZAlert

Create the environment and install dependencies:

    ./setup_env.sh

Activate the environment:

    source venv/bin/activate

## Optional LZ4 screenshot compression

LastZAlert supports lossless LZ4 compression for RAW Android screenshots.

To build the ARM64 executable locally on Ubuntu:

    sudo apt install -y build-essential gcc-aarch64-linux-gnu binutils-aarch64-linux-gnu
    ./android_tools/build_lz4.sh

The build script downloads the official LZ4 v1.10.0 source code
and compiles a static ARM64 executable.

The generated executable is excluded from Git.

When LastZAlert starts, the launcher checks whether LZ4 is
available on the Android device and installs it automatically
if the locally compiled executable is available.

If LZ4 is unavailable or compression fails, the screenshot
engine falls back to uncompressed RAW screenshots.

The current RAW screenshot decoder supports RGBA8888 frames.

## Android / ADB

Enable Developer options and USB debugging on the Android device.

Connect the phone and verify the connection:

    adb devices

The device must appear with status `device`.

Configure your Android device in `.env`:

    ADB_DEVICE=192.168.0.95:5555

Use the IP address and port assigned to your own Android device.

Wireless ADB can also be used if it is already configured on the Android device.

## AndroidTouchGrab

AndroidTouchGrab blocks physical touchscreen input while
preserving ADB-based control.

It is particularly useful for devices affected by ghost touches
or damaged touchscreens.

Project repository:

https://github.com/Auwia/AndroidTouchGrab

The ARM64 executable and source are located in
android_tools/touch_grab/.

Install the appropriate executable on the Android device before
starting LastZAlert. The launcher expects it at:

    /data/local/tmp/touch_grab

The physical touchscreen can also be enabled or disabled
directly from the web monitor.

## Discord notifications

Discord notifications are optional.

The setup script creates `.env` from `.env.example`.

Configure your webhook only inside `.env`:

    DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...

**Never put a real webhook URL directly in the source code or commit it to Git.**

The `.env` file is ignored by Git.

## Security

The repository includes a pre-commit security hook that checks staged changes for known secret patterns, including Discord webhook URLs and private keys.

The setup script enables it automatically.

## Run LastZAlert

Start the game on the Android device, then:

    ./start.sh

The launcher automatically starts:

- AndroidTouchGrab to block physical touch input while keeping ADB control available
- the LastZAlert web monitor
- the LastZAlert automation bot

This is especially useful when controlling a phone with a damaged or unusable touchscreen.

Stop everything with `Ctrl+C`.

The launcher handles SIGINT and SIGTERM and performs
automatic cleanup of:

- the automation bot;
- the web monitor;
- AndroidTouchGrab.

The physical touchscreen is released during normal shutdown.

A process lock prevents multiple instances of the automation
bot from running simultaneously.

## Screenshot architecture

The automation bot is the only continuous screenshot producer.

    Android device
        |
        | ADB H264 streaming / RAW with optional LZ4
        v
    LastZAlert screenshot engine
        |
        +--> OpenCV / OCR / workflows
        |
        +--> debug/screen_treasure.png
                  |
                  v
              Web monitor

The PNG screenshot is updated atomically.

The web monitor reads the existing PNG file and does not
perform independent ADB screenshot captures.

This reduces redundant Android screen captures, ADB traffic
and CPU usage.

If the bot stops, the monitor displays the last available frame.

## Web monitor

The web monitor is available on port 8000.

    http://localhost:8000

Features include:

- Live screenshot visualization.
- Workflow activation and deactivation.
- Confirmation dialogs for workflow changes.
- Global workflow pause and previous-configuration restore.
- Remote Android touch controls.
- Physical touchscreen blocking and unblocking.
- Workflow configuration.
- Configurable Research image-scan priority.
- Configurable Hero upgrade count.
- Kill Zombie monster and daily limit settings.

The monitor should only be exposed to a trusted local network.

## Performance diagnostics

Performance logging can be enabled by setting:

    DEBUG = True

in `lastz_treasure_watcher.py`.

Screenshot performance logs include:

- ADB acquisition and decompression time.
- Image conversion time.
- PNG encoding and file writing time.
- Total screenshot processing time.
- Transferred screenshot size.

Set `DEBUG = False` for normal operation.

## Updating

Pull the latest version and update dependencies:

    git pull
    source venv/bin/activate
    python -m pip install -r requirements.txt

## License

This project is licensed under the MIT License. See `LICENSE` for details.

LZ4 is a separate third-party project.

- LZ4 command-line utility: GPLv2.
- LZ4 library: BSD 2-Clause License.

See `android_tools/LICENSE.lz4` and
`android_tools/LICENSE.lz4.lib`.

The compiled LZ4 executable is generated locally and is not
distributed in this repository.
