"""
Stage 4 Automated Verification Suite: Realistic 3D ISL Avatar, Fingerspelling & Audio
===================================================================================
Covers:
  - Tahin GLTF skeletal rig, 74 joints, 40 finger joints, skinning attributes
  - Audit check confirming legacy assets/animations/*.glb files are empty placeholders
  - Genuine INCLUDE ISL holistic motion extraction (`isl_holistic_v2`)
  - Two-handed ISL fingerspelling endpoints & API contract
  - Sentence-to-ISL-gloss planning & honest unsupported-word handling
  - Multi-format audio conversion (.wav, .mp3, .webm, .ogg) & clear error responses
  - Frontend Stage 4 UI hooks and Sign-to-Text isolation
"""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.main import app  # noqa: E402
from services.isl_fingerspelling import get_isl_alphabet_metadata, get_isl_fingerspelling_sequence  # noqa: E402
from services.isl_grammar import plan_isl_sequence  # noqa: E402
from services.isl_motion_service import get_isl_motion_sequence, get_isl_word_index  # noqa: E402
from services.speech_service import (  # noqa: E402
    SUPPORTED_AUDIO_EXTENSIONS,
    convert_audio_bytes_to_16k_wav,
    get_audio_support_status,
    get_ffmpeg_executable,
)


class TestStage4AvatarAndSpeech(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.gltf_path = PROJECT_ROOT / "assets" / "tahin_avatar" / "scene.gltf"
        cls.anim_dir = PROJECT_ROOT / "assets" / "animations"
        cls.hello_wav = PROJECT_ROOT / "scratch" / "audio_fixtures" / "hello.wav"

    # ── 1. 3D Avatar Skeleton & Placeholder Audit ─────────────────────────────
    def test_01_tahin_avatar_skeleton_and_fingers(self):
        self.assertTrue(self.gltf_path.exists(), f"Missing Tahin GLTF: {self.gltf_path}")
        gltf = json.loads(self.gltf_path.read_text(encoding="utf-8"))

        skins = gltf.get("skins", [])
        self.assertGreaterEqual(len(skins), 1)
        joints = skins[0].get("joints", [])
        self.assertEqual(len(joints), 74, "Expected 74 skeletal joints in Tahin rig")

        nodes = gltf.get("nodes", [])
        joint_names = {nodes[idx].get("name", "") for idx in joints if idx < len(nodes)}

        # Upper body, clavicles, arms, forearms, wrists, neck, head, eyes
        required_core = [
            "Spine_02", "Spine1_03", "Spine2_04", "Neck_05", "Head_08",
            "LeftShoulder_012", "LeftArm_013", "LeftForeArm_014", "LeftForeArm1_015", "LeftHand_017",
            "RightShoulder_038", "RightArm_039", "RightForeArm_040", "RightForeArm1_041", "RightHand_043",
        ]
        for bone_name in required_core:
            self.assertIn(bone_name, joint_names, f"Missing required skeletal joint: {bone_name}")

        # 40 finger bones (Left/Right x 5 digits x 4 joints)
        for side in ("LeftHand", "RightHand"):
            for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                matched = [n for n in joint_names if n.startswith(f"{side}{digit}")]
                self.assertEqual(len(matched), 4, f"Expected 4 bones for {side}{digit}, found {matched}")

        # Skinning weights on meshes + honest check of 0 embedded animations / morph targets
        skinned_prims = 0
        morph_targets = 0
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                    skinned_prims += 1
                morph_targets += len(prim.get("targets", []))

        self.assertGreaterEqual(skinned_prims, 1)
        self.assertEqual(morph_targets, 0, "Tahin model has 0 morph targets; facial must not claim blendshapes")
        self.assertEqual(len(gltf.get("animations", [])), 0)

    def test_02_legacy_animation_glbs_are_placeholders(self):
        glbs = list(self.anim_dir.glob("*.glb"))
        self.assertGreater(len(glbs), 100)
        sizes = [p.stat().st_size for p in glbs]
        self.assertLessEqual(max(sizes), 256, "Legacy assets/animations/*.glb files are header-only stubs")

    # ── 2. Genuine INCLUDE ISL Holistic Kinematics ────────────────────────────
    def test_03_isl_holistic_v2_motion_schema(self):
        for gloss in ("hello", "goodmorning", "thankyou", "good", "morning"):
            seq = get_isl_motion_sequence(gloss)
            self.assertIsNotNone(seq, f"Missing ISL sequence for '{gloss}'")
            self.assertEqual(seq["status"], "verified_isl_include")
            self.assertEqual(seq["articulation_schema"], "isl_holistic_v2")
            self.assertIn("transition_ms", seq)
            self.assertGreater(len(seq["frames"]), 5)

            mid = seq["frames"][len(seq["frames"]) // 2]
            ret = mid["retargeting"]
            for key in (
                "right_arm", "left_arm",
                "right_fingers", "left_fingers",
                "right_hand_detail", "left_hand_detail",
                "body_posture", "head_and_face",
            ):
                self.assertIn(key, ret, f"Missing '{key}' in retargeting for '{gloss}'")

            self.assertIn("wrist_pitch", ret["right_hand_detail"])
            self.assertIn("mcp_curls", ret["right_hand_detail"])
            self.assertIn("pip_curls", ret["right_hand_detail"])
            self.assertIn("forearm_twist", ret["right_arm"])
            self.assertIn("shoulder_lift", ret["right_arm"])
            self.assertIn("spine_pitch", ret["body_posture"])
            self.assertIn("head_yaw", ret["head_and_face"])

            # Verify HTTP endpoint serves the same schema
            resp = self.client.get(f"/api/isl/sign-motion/{gloss}")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["articulation_schema"], "isl_holistic_v2")

    # ── 3. Two-Handed ISL Fingerspelling ──────────────────────────────────────
    def test_04_two_handed_isl_fingerspelling(self):
        meta = get_isl_alphabet_metadata()
        self.assertEqual(len(meta["letters_supported"]), 26)
        self.assertEqual(len(meta["digits_supported"]), 10)
        self.assertEqual(meta["total_characters"], 36)

        resp_alpha = self.client.get("/api/isl/alphabet")
        self.assertEqual(resp_alpha.status_code, 200)
        self.assertIn("BANZSL", resp_alpha.json()["standard"])

        # Two-handed vowel 'a' must engage BOTH hands in isl_holistic_v2
        seq_a = get_isl_fingerspelling_sequence("a")
        self.assertEqual(seq_a["status"], "verified_isl_fingerspell")
        self.assertTrue(seq_a["requires_both_hands"])
        self.assertGreaterEqual(len(seq_a["frames"]), 10)
        f_mid = seq_a["frames"][len(seq_a["frames"]) // 2]
        self.assertTrue(f_mid["has_left_hand"])
        self.assertTrue(f_mid["has_right_hand"])
        self.assertIn("mcp_curls", f_mid["retargeting"]["left_hand_detail"])

        # Verify direct & fs: endpoints work cleanly
        r1 = self.client.get("/api/isl/fingerspell/e")
        r2 = self.client.get("/api/isl/sign-motion/fs:e")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r1.json()["gloss"], "e")
        self.assertEqual(r2.json()["gloss"], "e")

    # ── 4. Sentence-to-ISL-Gloss & Honest OOV / Unsupported Handling ──────────
    def test_05_isl_sentence_planning_and_unsupported_warnings(self):
        idx = get_isl_word_index()
        plan = plan_isl_sequence("Good morning cricket", idx, fingerspell_oov=True)
        self.assertIn("goodmorning", plan["gloss_tokens"])
        self.assertIn("cricket", plan["unsupported_words"])
        self.assertIn("cricket", plan["fingerspelled_words"])
        self.assertIn("fs:c", plan["play_tokens"])
        self.assertEqual(plan["sign_status"]["goodmorning"], "verified_isl_include")
        self.assertEqual(plan["sign_status"]["cricket"], "unsupported")

        resp = self.client.post(
            "/process-text",
            json={"text": "Good morning cricket", "target_language": "ISL"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["target_language"], "ISL")
        self.assertIn("goodmorning", body["tokens"])
        self.assertIn("cricket", body["unsupported_words"])
        self.assertIn("fs:c", body["play_tokens"])
        self.assertIn("fs:c", body["all_tokens"])
        self.assertTrue(any(u.startswith("/api/isl/fingerspell/") for u in body["urls"]))

    # ── 5. Audio Conversion (.wav, .mp3, .webm, .ogg) & Speech-to-Text ────────
    def test_06_audio_conversion_and_speech_to_text_formats(self):
        status = get_audio_support_status()
        self.assertTrue(status["ffmpeg_available"], "Expected imageio-ffmpeg or system ffmpeg")
        ffmpeg_exe = get_ffmpeg_executable()
        self.assertIsNotNone(ffmpeg_exe)
        self.assertIn(".mp3", status["supported_formats"])
        self.assertIn(".webm", status["supported_formats"])
        self.assertIn(".m4a", status["supported_formats"])

        prov_resp = self.client.get("/api/speech-providers")
        self.assertEqual(prov_resp.status_code, 200)
        self.assertTrue(prov_resp.json()["audio_support"]["ffmpeg_available"])

        if self.hello_wav.exists():
            tmp_dir = Path(r"D:\ISL_Experiments_V2\_tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(tmp_dir)) as td:
                td_path = Path(td)
                for ext, codec_args in [
                    (".mp3", ["-c:a", "libmp3lame", "-q:a", "4"]),
                    (".m4a", ["-c:a", "aac", "-b:a", "96k"]),
                    (".webm", ["-c:a", "libopus"]),
                    (".ogg", ["-c:a", "libvorbis"]),
                ]:
                    out_file = td_path / f"sample{ext}"
                    proc = subprocess.run(
                        [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(self.hello_wav), *codec_args, str(out_file)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(proc.returncode, 0, f"FFmpeg encode failed for {ext}: {proc.stderr}")
                    encoded_bytes = out_file.read_bytes()
                    wav_bytes = convert_audio_bytes_to_16k_wav(encoded_bytes, ext)
                    self.assertTrue(wav_bytes.startswith(b"RIFF"))

                    up_resp = self.client.post(
                        "/speech-to-text?provider=local_whisper",
                        files={"file": (f"sample{ext}", io.BytesIO(encoded_bytes), "application/octet-stream")},
                    )
                    self.assertEqual(up_resp.status_code, 200, f"/speech-to-text failed for {ext}: {up_resp.text}")
                    res_json = up_resp.json()
                    self.assertEqual(res_json["source_format"], ext)
                    self.assertEqual(res_json["status"], "success")
                    self.assertTrue(res_json["text"].strip(), f"Empty transcript for {ext}")

        # Unsupported extension -> HTTP 400
        bad_ext_resp = self.client.post(
            "/speech-to-text",
            files={"file": ("clip.xyz", io.BytesIO(b"not audio"), "application/octet-stream")},
        )
        self.assertEqual(bad_ext_resp.status_code, 400)

        # Corrupt MP3 bytes (>= 44 bytes so it exercises FFmpeg decoding) -> HTTP 422
        corrupt_resp = self.client.post(
            "/speech-to-text",
            files={"file": ("corrupt.mp3", io.BytesIO(b"corrupt_mp3_payload_" * 10), "audio/mpeg")},
        )
        self.assertEqual(corrupt_resp.status_code, 422)

    # ── 6. Frontend UI & Separation Check ─────────────────────────────────────
    def test_07_frontend_stage4_controls_and_isolation(self):
        html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        css = (PROJECT_ROOT / "frontend" / "style.css").read_text(encoding="utf-8")

        for dom_id in ("btn-upload-audio", "audio-file-input", "pb-replay", "unsupported-warning", "recognizer-modal"):
            self.assertIn(dom_id, html)
        for hook in ("_lClavicle", "_rClavicle", "_lForearmTwist", "right_hand_detail", "body_posture", "head_and_face", "/api/isl/fingerspell/", "_handleAudioUpload", "replay()"):
            self.assertIn(hook, js)
        self.assertIn(".unsupported-warning", css)


if __name__ == "__main__":
    unittest.main()
