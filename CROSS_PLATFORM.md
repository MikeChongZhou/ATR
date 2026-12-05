# Windows / macOS shared implementation

ATR uses one Python application for its windows, recording pipeline, MP3 encoding,
Whisper workers, settings, and durable summary queue. OS-specific audio discovery,
tray startup, data paths and power notifications live in `atr_platform/`.

## Run from source

Use Python 3.11 with Tkinter. On macOS with Homebrew:

```sh
brew install python@3.11 python-tk@3.11
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python packaging/build_macos.py --helper-only
python main.py
```

Compiling the native helper requires Xcode or Xcode Command Line Tools. System
capture requires macOS 13+. Dependencies may require a newer OS; the currently
validated build environment is Apple Silicon on macOS 26.5. Intel and older macOS
versions need their own builds and validation.

On Windows, existing commands remain valid:

```powershell
python -m pip install -r requirements.txt
python main.py
.\build_exe.ps1
```

## Build a Mac app

```sh
python -m pip install pyinstaller
python packaging/build_macos.py
```

Result: `dist/LocalMeetingRecorder.app`. The helper and app are signed ad hoc for
local testing. This is not a notarized public release. Build on each target OS and
CPU architecture; a Windows EXE cannot be reused on a Mac. The GitHub Actions
workflow runs tests and builds separate packages when pushed.

## Platform behavior

- Windows keeps its existing SoundCard loopback and pycaw activity detection.
- macOS system audio comes from `native/macos/SystemAudio.swift`, using
  ScreenCaptureKit without a virtual audio driver. The helper exports 48000 Hz
  mono float32 PCM through stdout. The Python adapter handles fragmented reads,
  silence, failure diagnostics, stop cancellation and process cleanup.
- Microphone audio uses SoundCard/CoreAudio on Mac. The recording dialog offers
  `auto`, `on`, `off`. Windows defaults to `auto`; Mac defaults to `on`, and Mac
  `auto` also means on because other-app microphone detection is not implemented.
- Windows microphone activity remains available for summary pauses and meeting
  reminders. On Mac these use silence and resource monitoring; no other-app
  microphone occupancy is inferred.
- macOS stores settings, recordings, screenshots, models and logs in
  `~/Library/Application Support/ATR`. Windows retains the existing portable
  program-directory layout. `ATR_DATA_DIR` overrides the data directory on either
  platform for tests or a custom installation. Existing Windows settings are not
  automatically imported into the Mac data directory.
- macOS uses detached tray integration with Tk's native event loop, native wheel
  deltas and context menus, plus workspace sleep/power-off notifications. These
  notifications provide best-effort saving; abrupt power loss still needs the
  existing `.partial` recovery mechanism.
- Mac uses the existing faster-whisper CPU backend. No Metal transcription
  acceleration is claimed by this change.

## Permissions and local summaries

On first use, allow Microphone and Screen & System Audio Recording in macOS
System Settings. The app captures system audio; optional screenshots still use
Pillow. Permission denials appear as recording errors. Restart after granting
screen capture permission. Source runs may attribute permissions to Python or
Terminal; packaged-app permissions must be validated independently.

For managed Mac summaries, install `llama.cpp` (`brew install llama.cpp`) or set an
executable path to a compatible Mac `llama-server`. Standard Homebrew locations
are searched even when launched from Finder. Mac runtime auto-download is not
implemented. Alternatively disable managed server and point the existing
OpenAI-compatible URL at a running local service. Model downloads remain shared.

## Validation

```sh
python -m unittest discover -v
```

Automated tests cover shared behavior and platform selection, microphone modes,
Mac capture pipe framing, permission-error reporting and child-process cleanup.
Synthetic audio helper tests do not require recording permissions.

Before treating a package as release-ready, manually verify on both OSes:

1. Launch, tray menu, close-to-tray, exit, bilingual UI and model downloads.
2. System audio plus microphone, mic off, wired/Bluetooth headphones and device changes.
3. Chinese/English real-time and offline transcription; MP3/TXT output and summary recovery.
4. First-launch permission prompts, permission refusal, sleep and shutdown during recording.
5. An hour-long recording for audio drift, buffering and resource usage.

The initial platform split preserves the shared application in `main.py`; further
extraction of recording and transcription orchestration can happen behind these
interfaces without duplicating the application.

### Initial validation record (2026-11-13)

On this Apple Silicon Mac (macOS 26.5, Python 3.11): all 45 tests passed; the Swift
helper compiled; the `.app` build completed; `codesign --verify --deep --strict`
passed. A source UI smoke test opened the main tab, registered the tray and power
hooks, and exited normally. A separate packaged-app check remained running through
startup without errors. Neither smoke test started audio recording.

Windows execution, real audio capture, first-launch recording permissions, long
recordings, and live Whisper/LLM model inference remain unverified. The workflow is
provided but has not been run on GitHub from this local branch.


### 1.0.8: macOS Settings crash

Native Cocoa tray callbacks now post Python-only queue entries; a Tk-owned timer
runs their UI actions. Calling `root.after` directly from Cocoa could re-enter Tcl
with a NULL Python thread state and abort the process. Power notifications use the
same dispatch path. Regression tests enter the real native menu through Cocoa
NSTimer callbacks and repeatedly select Settings, Offline, Recording, About and
Summary Queue before exiting. These run in a subprocess so a fatal abort fails the
test rather than taking down the suite.

The Mac build now records the application version in Info.plist and creates
`dist/ATR-macOS.zip` with `ditto`, preserving bundle symlinks and executable bits
when the package is uploaded as a GitHub Actions artifact.


### 1.0.9: CoreAudio device buffer compatibility

Mac recording and both offline playback paths now let SoundCard use the device's
native hardware buffer (`blocksize=None`). The software read and transcription
chunk sizes remain independent. Previously the capture worker requested 9600
hardware frames by default, which fails on AudioUnits limited to 512 frames.
Windows retains the existing explicit buffer sizes. A capture-worker regression
uses the reported 15–512 frame hardware limit and verifies that 2400-frame reads
still assemble a complete 24000-frame audio block without losing samples.


Mac CI uses Homebrew's current Python 3.11 and matching Tk package, matching the
local build environment. The runner's cached setup-python 3.11.9 crashed in the
existing multi-window UI tests on macOS 26.7; the microphone-buffer tests passed
before that crash. Windows continues to use setup-python.


### 1.0.10: stable signing and capture permission diagnostics

The local Mac build accepts `--sign-identity` (or `ATR_MAC_SIGN_IDENTITY`) and
`--output-dir`. Use an installed Developer ID or Apple Development identity for
stable TCC identity across updates. For example:

```sh
python packaging/build_macos.py --output-dir dist/macos-1.0.10 \
  --sign-identity "Developer ID Application: Your Name (TEAMID)"
```

The build signs native code and the enclosing app with that identity, verifies
the bundle, and produces a ZIP. This local signing mode does not require Apple's
timestamp service and does not claim notarized public distribution. Signing keys
are never exported. Without an identity the GitHub CI package remains an ad-hoc
test build; replacing a certificate-signed local app with an ad-hoc CI app can
invalidate the user's saved capture authorization again.

An ad-hoc signature's designated requirement is tied to a changing code hash.
System Settings may still show its old permission switch as on after a rebuild,
while TCC denies the current code. After switching to a stable signing identity,
the user must grant the new identity once: quit the old copy, remove its stale
entry, add the current signed app under Screen & System Audio Recording, then
reopen the app. The application never changes TCC or privacy settings itself.

Screenshot capture now checks actual CoreGraphics access before invoking Pillow,
and explains stale authorization instead of showing only a failed screencapture
command. The audio helper also checks access before starting capture and can show
the normal system permission prompt. 54 local tests cover denied access, the
screencapture failure path, audio buffer limits, and native menu navigation.


Manual validation on the user's Mac: after replacing the stale permission entry
with the Developer ID-signed 1.0.10 app, screenshot capture and system-audio
recording both succeeded. JPG screenshots and the finalized MP3 were verified;
the system-audio helper exited after Stop Recording. The same signing identity
also survived a subsequent rebuild of that app. Mac launches and Dock reopen
requests now show the main window through the Tk-owned dispatcher; Windows keeps
its tray-first startup.


### 1.0.11: local file opening and native Quit

Open transcript and Open screenshot folder now share a platform-aware opener:
Windows uses its shell handler and macOS invokes `/usr/bin/open` with one argument
for the complete path. Missing files and launch failures are reported in the UI.
Mac's standard Quit command now queues normal recorder cleanup instead of exiting
Tcl directly. 58 regression tests pass, and the Developer ID-signed 1.0.11 app
was built and opened successfully.

On this Mac, the missing llama.cpp runtime was installed through Homebrew. ATR
resolved `/opt/homebrew/bin/llama-server`, loaded the existing local Qwen model,
and returned a valid response through its managed OpenAI-compatible API path in
an isolated localhost test. The latest existing meeting-summary job also reached
100% completion. The test server was stopped after validation.


### 1.0.12: meeting names, background LLM preparation, optional ASR engines

Recording options detect visible Teams, Zoom, Feishu/Lark, VooV/Tencent Meeting,
and Google Meet windows, offer a choice, and allow edits to the meeting name and
application. The name is frozen when recording starts. MP3, transcript and
screenshot folders share a sanitized `date_time_meeting_app` stem; unknown titles
fall back to `Unnamed meeting`. Window detection retries briefly while the dialog
is open, without overwriting edits. Browser meeting detection uses visible window
(tab) titles, not hidden tabs. macOS may withhold titles without screen permission;
manually entering a title always works. Windows active audio-session PIDs assist
ranking; raw audio never identifies the app or meeting title.

On launch, managed local LLM mode prepares the selected preset in a background
thread. A fresh install uses Qwen3 1.7B Q4_K_M. Existing model/API choices are
preserved. The Recording tab shows progress and Pause / Resume / Retry. Model
partials survive pause/restart, HTTP Range resumes downloads, and completed LFS
models are verified against their pinned revision's SHA256 before publication.
Recording does not wait for setup; summaries wait while setup is active. The
startup preparation checkbox can disable this behavior. macOS can now install an
official checksum-verified llama.cpp runtime automatically, preserving its bin/lib
layout; existing Homebrew or explicitly configured runtimes are reused. Runtime
archive transfers restart after cancellation; large GGUF model transfers resume.

English and Chinese model preset lists now also include the exact benchmarked
Zipformer bilingual small, SenseVoice Small INT8 (2024-07-17), and bilingual
streaming Paraformer INT8. These use sherpa-onnx 2.0.1 on CPU in the existing
spawned worker for both live recording and offline transcription. ATR finalizes
each configured audio window separately; native streaming models therefore do not
yet provide token-by-token partial captions. Each source/job uses a separate
stream. SenseVoice is non-streaming. Whisper-specific beam, prompt, VAD and compute
options do not tune these engines; source capture, RMS filtering and chunk sizes
still apply. Existing Whisper model selections remain unchanged. Only the selected
INT8 files are fetched for SenseVoice/Paraformer; Zipformer uses the upstream
archive and extracts the four required files (its archive contains extra variants).

Validation: 70 tests pass, including settings persistence/offline routing, editable
meeting titles, download pause/resume/checksum, macOS runtime layout and native
Cocoa callbacks. All three ASR backends completed English and Chinese jobs through
the real spawned worker. An isolated first-run test downloaded and SHA256-verified
the 1,282,439,328-byte default GGUF, without changing the user's existing model.


### 1.0.13: opt-in model setup and longer transcription windows

The first launch now asks whether to open System Settings → Summary. The answer
is persisted outside the editable model settings; both Yes and No avoid model or
runtime downloads. Legacy `llm_auto_setup=true` cannot enable startup downloads.
Download/preparation remains available explicitly through settings or Prepare /
Retry. Qwen3.5 0.8B Q4_0 (ggml-org GGUF) is added to summary presets; the existing
Qwen3 0.6B Q8_0 entry is retained without duplication. No selected model is changed.
The current LLM context configuration is unchanged.

Fresh recording presets for both languages and offline transcription now default
to 30-second slices and 2-second overlap. Saved settings remain in force unless
the user resets them. 73 tests pass, including one-time prompt navigation with
no download, legacy startup-option suppression, new defaults and saved-value
preservation.


### 1.0.14: multilingual transcription and optional live translation

Windows and macOS share Spanish / Portuguese / auto-detect Whisper presets,
Offline and live translation panels, and an opt-in live automatic translation
mode. Independent translation uses the configured Summary model/API. Shared
Whisper translation uses the existing ASR worker/model instance for a second
pass over each subsequent audio chunk, targets English only, and requires a
multilingual model. It adds inference time and can delay captions. Switching
backends invalidates stale translations. Source transcription survives
translation errors. Existing model configurations and slice settings are kept.

87 local tests pass, including UI/backend switching, model-instance reuse,
unsupported model validation, incremental translation and stale result handling.
A ten-second Chinese recording smoke test produced original and English text
with one loaded Whisper small instance; this is not an accuracy benchmark.
GitHub Actions builds Windows and macOS artifacts for this shared source batch.
