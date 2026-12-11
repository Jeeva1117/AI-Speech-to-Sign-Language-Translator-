import json
import time
import urllib.request
from pathlib import Path
project = Path.cwd()
source = Path.home() / "Downloads" / "WLASL-Extracted" / "WLASL-master" / "start_kit" / "selected_words.json"
output = project / "dataset" / "WLASL" / "raw_videos"
output.mkdir(parents=True, exist_ok=True)
words = json.loads(source.read_text(encoding="utf-8"))
total = success = failed = 0
for entry in words:
    for item in entry["instances"]:
        url = item["url"]
        video_id = str(item["video_id"])
        total += 1
        if not url.lower().endswith(".mp4"):
            print(f"SKIP (not direct MP4): {entry['gloss']} / {video_id}")
            continue
        target = output / f"{entry['gloss']}_{video_id}.mp4"
        if target.exists():
            print(f"EXISTS: {target.name}")
            continue
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                data = response.read()
            if not data or not response.headers.get("Content-Type", "").lower().startswith("video/"):
                print(f"SKIP (not confirmed video): {entry['gloss']} / {video_id}")
                continue
            target.write_bytes(data)
            success += 1
            print(f"DOWNLOADED: {target.name}")
        except Exception as exc:
            failed += 1
            print(f"FAILED: {entry['gloss']} / {video_id}: {exc}")
        time.sleep(1)
print(f"\nFinished. Checked: {total}, downloaded: {success}, failed: {failed}")
print(f"Folder: {output}")
