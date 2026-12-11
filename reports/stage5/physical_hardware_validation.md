# Stage 5.1 — Physical Hardware Validation Report

**Project:** AI Speech-to-Sign Language Translator (`C:\Users\acer\Desktop\aisignlanguagetranslator2026`)  
**Baseline Commit:** `c160b61` (`main`)  
**Overall Stage 5.1 / Stage 5 Completion Status:** **PARTIALLY COMPLETE** *(Host OS camera/mic hardware detected and OS-level USB Camera frame capture into MediaPipe + V2 BiLSTM verified, while interactive human speech, live volunteer webcam signing, and OS file picker selection remain BLOCKED / NOT TESTED for human execution.)*

---

## 1. Host Hardware Inventory (Directly Observed)
Probed via Windows PnP (`Get-CimInstance Win32_PnPEntity`) and FFmpeg DirectShow (`-list_devices true -f dshow`):
- **Physical Camera:** `USB Camera` (`USB\VID_1BCF&PID_2D40&MI_00\6&E13C081&1&0000`)
- **Physical Microphone:** `Microphone (Realtek(R) Audio)` (`SWD\MMDEVAPI\{0.0.1.00000000}.{CE99426A-E42B-4D8C-97FB-8F0EE32880F6}`)
- **Physical Audio Output:** `Speakers (Realtek(R) Audio)`
- **OS-Level Single-Frame Capture Test (`cv2.VideoCapture(0, cv2.CAP_DSHOW)`):**
  - `opened: true`, `ret: true`, shape `[360, 640, 3]`, `mean_pixel: 68.18` (real physical camera signal, not a blank synthetic frame).
  - Fed into `WebcamSequenceSession().add_bgr_frame_and_predict(frame)`: returned `status: "buffering"`, `language: "ISL"`, `model_version: "v2"`, `model_architecture: "BiLSTM"`, `feature_set: "hands_pose"`, `buffer_frames: 1` (`2,899.6 ms` cold MediaPipe XNNPACK delegate init).

---

## 2. Physical Hardware Test Matrix (`PASS` / `FAIL` / `BLOCKED` / `NOT TESTED`)

| # | Test Requirement | Status | Honest Evidence & Separation from Automated Tests |
| --- | --- | --- | --- |
| **1** | **Verify physical microphone input in Chrome** | **BLOCKED** | `Microphone (Realtek(R) Audio)` is confirmed present at the Windows OS/DirectShow layer. Automated Chrome DevTools testing verified non-hanging timeout/cancel recovery (`Mic unavailable` toast, button resets cleanly), but headless/automated Chrome did not hold an interactive `Allow` permission grant with a real human speaking. |
| **2** | **Verify spoken input produces one correct transcript without duplicates** | **NOT TESTED** *(Physical Mic)* | Automated code deduplication (`_webSpeechHeard` + `1.5s` normalization window in `b800a99`) and pre-recorded WAV/MP3 API transcription passed, but live room-microphone human speech in Chrome could not be performed by an AI agent. |
| **3** | **Verify WAV and MP3 uploads through actual OS file picker** | **BLOCKED** *(DevTools MCP)* | Direct multipart HTTP `/speech-to-text` tests passed for `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, and `#btn-upload-audio` -> `FormData('file', ...)` UI wiring was audited. However, `chrome_devtools/upload_file` failed with `Access denied: path ... is not within any of the configured workspace roots` (`PerceptGuard-AI`), blocking interactive OS file picker selection from `aisignlanguagetranslator2026`. |
| **4** | **Verify actual webcam permissions and physical camera capture** | **BLOCKED** *(Chrome Permission)* / **PASS** *(OS Hardware)* | `USB Camera` `[360, 640, 3]` capture via OpenCV DirectShow + `WebcamSequenceSession` (`v2` BiLSTM) **PASSED** at the OS/backend layer. Interactive Chrome `Allow` camera permission stream (`getUserMedia` → `LIVE`) is **BLOCKED** by headless/automated Chrome permission timeout (`"Camera Timed Out"`, verified non-hanging in Chrome UI). |
| **5** | **Ask a consenting volunteer to perform supported ISL signs and record recognition results** | **BLOCKED** | No consenting human volunteer is physically present in front of the laptop camera during automated execution. Dataset accuracy (`59.63%` Top-1, `82.95%` Top-5 on `862` held-out V2 INCLUDE test takes; `6/10` Top-1 on 10 unseen spot checks) is reported strictly as held-out benchmark evidence without claiming signer independence or live webcam volunteer accuracy. |
| **6** | **Verify Sign-to-Text transcript and confidence output** | **NOT TESTED** *(Live Volunteer Stream)* | Verified across held-out V2 Parquets and 65-frame WebSocket stream (`11.43 FPS`, `confidence`, `stabilized_sign`, `top_5`); **NOT TESTED** with live volunteer ISL gesture stream producing accumulated Chrome `#rec-sign-transcript`. |
| **7** | **Verify complete microphone-to-ISL-gloss-to-avatar playback** | **NOT TESTED** *(Live Voice Origin)* | Pre-recorded WAV (`good_morning.wav`) → Whisper (`1.56s`) → ISL Gloss (`goodmorning`) → `isl_holistic_v2` → Tahin 3D avatar playback passed, but live spoken microphone voice → Chrome → Avatar E2E awaits manual voice testing. |
| **8** | **Verify file upload errors and camera/microphone recovery** | **PARTIAL PASS** | Chrome UI timeout/cancel recovery (`#btn-mic` cancel → `"Mic unavailable"`, `#btn-webcam-start` → `"Camera Timed Out"`) and backend upload errors (`.xyz` HTTP `400`, corrupt `.mp3` HTTP `422`, corrupt `.mp4` `invalid_input`/`UNKNOWN`) **PASSED**. Interactive Chrome upload error toast triggered via OS file picker awaits manual picker test (`BLOCKED` in MCP). |

---

## 3. Manual Verification Runbook for User Sign-Off
Start the server locally from `C:\Users\acer\Desktop\aisignlanguagetranslator2026`:
```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```
Open `http://127.0.0.1:8010` in Chrome:
1. **Mic + No Duplicates + Speech-to-Avatar:** Click Mic (`#btn-mic`), click **Allow** in Chrome, speak `"Good morning hello"` clearly, click Stop (`#btn-mic`) — confirm single transcript submission (no duplicates), `GOODMORNING HELLO` gloss chunks, and Tahin avatar playback.
2. **OS File Picker WAV/MP3 + Invalid File Error:** Click **📁 Upload Speech Audio**, select `scratch/audio_fixtures/hello.wav` (then an `.mp3` and an invalid non-audio file) via the Windows file dialog to confirm transcript, avatar playback, and clear error notice.
3. **Webcam Permission + Volunteer ISL Signs:** Click **Sign Recognizer** (`#nav-recognizer`) → **Start Camera** (`#btn-webcam-start`), click **Allow** in Chrome, have a consenting volunteer perform supported INCLUDE signs (`hello`, `goodmorning`, `thankyou`, `happy`), and record real-world `stabilized_sign`, `confidence`, `top_5`, and `#rec-sign-transcript` results separately from the held-out `59.63%` dataset benchmark.
