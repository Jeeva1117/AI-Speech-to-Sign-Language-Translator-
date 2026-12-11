# Stage 5 — Advanced Real-World Validation Reports

Directory containing empirical validation results, latency/FPS/memory measurements, bug fixes, honest blockers, and browser evidence from Stage 5 testing of the AI Speech-to-Sign Language Translator (`main` @ `5a6af88` and follow-up test commit).

## Report Index
1. [backend_frontend_validation.json](./backend_frontend_validation.json) — Test 1: Startup, health, console/network errors, Debug Rig fix
2. [speech_to_text_validation.json](./speech_to_text_validation.json) — Test 2: Short/long/pauses/noise/silence WAV, 5 compressed codecs, mic UI permission/timeout, blockers
3. [translation_validation.json](./translation_validation.json) — Test 3: Short, compound, corpus, WH, negation, long, OOV, and empty Text-to-ISL evaluation
4. [avatar_validation.json](./avatar_validation.json) — Test 4 & Test 6: Tahin 74-bone GLTF rig, Skinning, Debug Rig, OrbitControls, Play/Pause/Resume/Replay/Stop, rapid clicks, 800x600 resize
5. [isl_animation_validation.json](./isl_animation_validation.json) — Test 5: Empirical frame/joint range audit across supported ISL glosses and two-handed BANZSL fingerspelling
6. [sign_to_text_validation.json](./sign_to_text_validation.json) — Test 7: V2 BiLSTM held-out Parquet evaluation (10 unseen takes), WLASL smoke, invalid MP4, 65-frame WS stream, webcam UI timeout
7. [end_to_end_validation.json](./end_to_end_validation.json) — Test 8: Full Speech-to-Sign, Text-to-Sign, and Sign-to-Text E2E latencies, edge cases, and error recovery
8. [performance_report.json](./performance_report.json) — Backend cold import time, CPU memory footprint, Speech/Translation/Sign-to-Text latencies, and WS FPS
9. [final_validation_report.md](./final_validation_report.md) — Executive assessment (`PARTIALLY COMPLETE` due to physical mic/webcam/volunteer hardware blockers)
10. [physical_hardware_validation.md](./physical_hardware_validation.md) — Stage 5.1 physical device inventory, OS USB Camera probe, and honest `PASS`/`BLOCKED`/`NOT TESTED` hardware matrix
