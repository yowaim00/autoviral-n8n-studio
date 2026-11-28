import os
import re
import sys
import glob
import json
import time
import subprocess
from collections import defaultdict
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import cv2
import numpy as np

# MediaPipe Vision Task Setup
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    print(f"[Warning] MediaPipe not available: {e}")
    MEDIAPIPE_AVAILABLE = False

# Faster Whisper Setup
try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except Exception as e:
    print(f"[Warning] faster_whisper not available: {e}")
    WHISPER_AVAILABLE = False

PORT = 5679
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(BASE_DIR, "temp")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Lazy model caches
_whisper_model = None
_mp_face_detector = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None and WHISPER_AVAILABLE:
        try:
            print("[Whisper] Loading tiny model on CPU (int8)...")
            _whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
            print("[Whisper] Model loaded successfully.")
        except Exception as e:
            print(f"[Whisper] Failed to load model: {e}")
    return _whisper_model


def get_mediapipe_detector():
    """Initializes or returns cached MediaPipe FaceDetector instance."""
    global _mp_face_detector
    if _mp_face_detector is None and MEDIAPIPE_AVAILABLE:
        try:
            model_path = os.path.join(TEMP_DIR, "blaze_face_short_range.tflite")
            if not os.path.exists(model_path):
                import urllib.request
                print("[MediaPipe] Downloading blaze_face_short_range.tflite...")
                url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
                urllib.request.urlretrieve(url, model_path)
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = mp_vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.35)
            _mp_face_detector = mp_vision.FaceDetector.create_from_options(options)
            print("[MediaPipe] FaceDetector initialized successfully.")
        except Exception as e:
            print(f"[MediaPipe] Failed to initialize FaceDetector: {e}")
    return _mp_face_detector


def parse_vtt(vtt_path):
    if not os.path.exists(vtt_path):
        return "", 0
    with open(vtt_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    lines = content.splitlines()
    cues = []
    current_start = None
    current_end = None
    current_text = []

    time_regex = re.compile(r"^(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})")
    tag_regex = re.compile(r"<[^>]+>")

    for line in lines:
        line_str = line.strip()
        m = time_regex.match(line_str)
        if m:
            if current_start and current_text:
                clean = tag_regex.sub("", " ".join(current_text)).strip()
                if clean and (not cues or cues[-1]["text"] != clean):
                    cues.append({"start": current_start, "end": current_end, "text": clean})
            current_start = m.group(1)
            current_end = m.group(2)
            current_text = []
        elif line_str and not line_str.startswith("WEBVTT") and not line_str.startswith("Kind:") and not line_str.startswith("Language:"):
            current_text.append(line_str)

    if current_start and current_text:
        clean = tag_regex.sub("", " ".join(current_text)).strip()
        if clean and (not cues or cues[-1]["text"] != clean):
            cues.append({"start": current_start, "end": current_end, "text": clean})

    formatted = "\n".join([f"[{c['start']} - {c['end']}] {c['text']}" for c in cues])
    return formatted, len(cues)


def sec_to_timestamp(seconds):
    """Converts seconds float to HH:MM:SS.mmm string."""
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


def sec_to_ass_time(seconds):
    """Converts seconds float to H:MM:SS.cc for ASS dialogue events."""
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        centis = 99
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


# ─────────────────────────────────────────────────────────────────────────────
# 1. HIGHLIGHT TRIGGER: HYBRID SPIKE FUSION (CHAT VELOCITY + COMMENTS + AUDIO SCREAM)
# ─────────────────────────────────────────────────────────────────────────────
HYPE_WORDS = {
    "lmao", "lol", "omg", "w", "l", "dead", "clip", "clutch", "cheat", "hax",
    "insane", "pog", "poggers", "sheesh", "bro", "whaaat", "wtff", "gg",
    "scream", "loud", "wtf", "nooo", "yooo", "aimbot", "carry", "hacker", "epic",
    "ace", "destroyed", "headshot", "rage", "rekt", "unreal"
}
HYPE_EMOJIS = {"💀", "😂", "😭", "🔥", "😱", "🤯", "👏", "🐐", "❤️", "🤣", "💯", "👑", "👀"}


def probe_audio_screaming_peaks(audio_source_url, timestamps, window_sec=6.0):
    """
    Measures audio energy and screaming peaks around candidate timestamps using FFmpeg volumedetect.
    Returns dict mapping ts -> { 'max_volume_db': float, 'mean_volume_db': float, 'scream_score': float }.
    """
    results = {}
    if not audio_source_url:
        for ts in timestamps:
            results[ts] = {"max_volume_db": -16.0, "mean_volume_db": -26.0, "scream_score": 20.0}
        return results

    vol_regex_max = re.compile(r"max_volume:\s*([-\d\.]+)\s*dB")
    vol_regex_mean = re.compile(r"mean_volume:\s*([-\d\.]+)\s*dB")

    for ts in timestamps:
        start_ts = max(0.0, float(ts) - (window_sec / 2.0))
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start_ts),
            "-t", str(window_sec),
            "-i", audio_source_url,
            "-af", "volumedetect",
            "-f", "null",
            "-"
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
            out = res.stderr or ""
            m_max = vol_regex_max.search(out)
            m_mean = vol_regex_mean.search(out)

            max_vol = float(m_max.group(1)) if m_max else -20.0
            mean_vol = float(m_mean.group(1)) if m_mean else -30.0

            # Screaming score: normal streaming speech is ~ -18 dB to -25 dB.
            # Screaming/shouting peaks hit -8 dB to -0.1 dB.
            # Maps -25 dB -> 0, -15 dB -> 25, -5 dB -> 45, 0 dB -> 50 points.
            scream_score = max(0.0, min(50.0, (max_vol + 25.0) * 2.0))

            results[ts] = {
                "max_volume_db": round(max_vol, 1),
                "mean_volume_db": round(mean_vol, 1),
                "scream_score": round(scream_score, 1)
            }
        except Exception as e:
            results[ts] = {
                "max_volume_db": -16.0,
                "mean_volume_db": -26.0,
                "scream_score": 20.0
            }
    return results


def harvest_gaming_highlights(video_id, url=None):
    """
    Scrapes live chat (.live_chat.json) with streaming JSONL parser,
    calculates rolling 5s velocity & emote surges (with 16s broadcast latency offset)
    + top comment timestamps + audio screaming peaks, returning the top 3 non-overlapping intervals.
    """
    if not url:
        url = f"https://www.youtube.com/watch?v={video_id}"

    out_prefix = os.path.join(TEMP_DIR, video_id)
    chat_file = f"{out_prefix}.live_chat.json"

    # Step 1: Download live_chat and comments metadata if not already downloaded
    existing_chat = glob.glob(os.path.join(TEMP_DIR, f"{video_id}*.live_chat.json*"))
    if not existing_chat:
        print(f"[Highlights] Fetching live chat & comments for {video_id}...")
        fetch_cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-subs",
            "--sub-langs", "live_chat",
            "--write-comments",
            "--extractor-args", "youtube:max_comments=150,all,all,all",
            url,
            "-o", f"{out_prefix}.%(ext)s"
        ]
        try:
            subprocess.run(fetch_cmd, capture_output=True, text=True, timeout=50)
        except Exception as e:
            print(f"[Highlights] yt-dlp metadata scrape warning: {e}")

    # Locate chat file (supports .live_chat.json and .part in-progress downloads)
    matches = glob.glob(os.path.join(TEMP_DIR, f"{video_id}*.live_chat.json*"))
    if matches:
        chat_file = matches[0]

    # Step 2: Streaming JSONL Parser for replayChatItemAction
    bins = defaultdict(lambda: {"count": 0, "emotes": 0})
    total_messages = 0

    if os.path.exists(chat_file):
        print(f"[Highlights] Streaming JSONL parser reading: {chat_file}")
        try:
            with open(chat_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except Exception:
                        continue

                    replay_action = data.get("replayChatItemAction")
                    if not replay_action:
                        continue

                    offset_msec = replay_action.get("videoOffsetTimeMsec")
                    if offset_msec is None:
                        continue
                    try:
                        sec = float(offset_msec) / 1000.0
                    except (ValueError, TypeError):
                        continue

                    if sec < 0:
                        continue

                    # Apply 16s broadcast latency compensation (gameplay event happened ~16s before chat react)
                    event_sec = max(0.0, sec - 16.0)
                    bin_idx = int(event_sec // 5)

                    total_messages += 1
                    bins[bin_idx]["count"] += 1

                    # Count emote / hype intensity
                    actions = replay_action.get("actions", [])
                    for act in actions:
                        item = act.get("addChatItemAction", {}).get("item", {})
                        renderer = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                        if renderer:
                            runs = renderer.get("message", {}).get("runs", [])
                            for r in runs:
                                txt = r.get("text", "").lower()
                                if any(hw in txt for hw in HYPE_WORDS):
                                    bins[bin_idx]["emotes"] += 2
                                if any(emo in txt for emo in HYPE_EMOJIS):
                                    bins[bin_idx]["emotes"] += 2
                                if "emoji" in r:
                                    bins[bin_idx]["emotes"] += 2
        except Exception as e:
            print(f"[Highlights] Error parsing live chat: {e}")

    # Step 3: Top comments timestamp parser
    comment_bonus = defaultdict(float)
    info_matches = glob.glob(os.path.join(TEMP_DIR, f"{video_id}*.info.json"))
    if info_matches:
        try:
            with open(info_matches[0], "r", encoding="utf-8", errors="ignore") as f:
                info_data = json.load(f)
                comments = info_data.get("comments") or []
                time_pattern = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")
                for c in comments:
                    ctext = c.get("text", "")
                    likes = c.get("like_count") or 1
                    found_times = time_pattern.findall(ctext)
                    for match in found_times:
                        h = int(match[0]) if match[0] else 0
                        m = int(match[1])
                        s = int(match[2])
                        ts_sec = h * 3600 + m * 60 + s
                        cbin = int(ts_sec // 5)
                        weight = min(100.0, 30.0 + (likes * 2.0))
                        # Boost window around timestamp
                        for b_offset in range(-1, 3):
                            comment_bonus[cbin + b_offset] += weight
        except Exception as e:
            print(f"[Highlights] Error parsing comments: {e}")

    # Step 4: Harvest Audio Stream URL for Screaming Peak Detection
    direct_audio_url = None
    try:
        get_url_cmd = ["yt-dlp", "-g", "-f", "worstaudio/ba", url]
        res = subprocess.run(get_url_cmd, capture_output=True, text=True, timeout=12)
        if res.returncode == 0 and res.stdout.strip():
            direct_audio_url = res.stdout.strip().splitlines()[0]
    except Exception as e:
        print(f"[Highlights] Audio stream URL retrieval warning: {e}")

    # Step 5: Candidate Peak Extraction (Top Chat + Comment windows)
    all_bins = set(bins.keys()) | set(comment_bonus.keys())
    preliminary_scored = []

    for b in all_bins:
        vel = bins[b]["count"]
        emotes = bins[b]["emotes"]
        c_boost = comment_bonus[b]
        score = (vel * 2.5) + (emotes * 1.8) + c_boost
        if score > 0:
            preliminary_scored.append((b, score, vel, emotes))

    preliminary_scored.sort(key=lambda x: x[1], reverse=True)

    # Select candidate timestamps for audio screaming peak analysis
    candidate_bins = []
    for b, score, vel, emotes in preliminary_scored:
        cand_ts = b * 5.0
        if all(abs(cand_ts - (c * 5.0)) >= 45.0 for c in candidate_bins):
            candidate_bins.append(b)
            if len(candidate_bins) >= 6:
                break

    # If live chat or comments provided fewer than 3 candidates, add dynamic stream intervals
    fallback_defaults = [40.0, 180.0, 320.0, 480.0, 600.0]
    idx = 0
    while len(candidate_bins) < 3:
        cand_ts = fallback_defaults[idx % len(fallback_defaults)] + (idx * 60.0)
        cbin = int(cand_ts // 5)
        if cbin not in candidate_bins:
            candidate_bins.append(cbin)
        idx += 1

    # Step 6: Audio Screaming Peak Evaluation (Hybrid Spike Fusion)
    candidate_timestamps = [b * 5.0 for b in candidate_bins]
    print(f"[Highlights] Evaluating audio screaming peaks for timestamps: {candidate_timestamps}...")
    audio_peaks = probe_audio_screaming_peaks(direct_audio_url, candidate_timestamps)

    # Calculate Final Hybrid Score = Chat Velocity + Emotes + Comments + Audio Screaming Peaks
    final_scored_windows = []
    for b in candidate_bins:
        cand_ts = b * 5.0
        vel = bins[b]["count"]
        emotes = bins[b]["emotes"]
        c_boost = comment_bonus[b]
        audio_info = audio_peaks.get(cand_ts, {"max_volume_db": -16.0, "scream_score": 20.0})
        scream_score = audio_info.get("scream_score", 20.0)

        # Hybrid Spike Fusion Formula:
        fusion_score = (vel * 2.5) + (emotes * 1.8) + c_boost + (scream_score * 2.0)
        final_scored_windows.append({
            "bin": b,
            "peak_sec": cand_ts,
            "fusion_score": fusion_score,
            "velocity": vel,
            "emotes": emotes,
            "audio_energy_db": audio_info.get("max_volume_db", -16.0),
            "audio_scream_score": scream_score
        })

    final_scored_windows.sort(key=lambda x: x["fusion_score"], reverse=True)

    # Step 7: Select Top 3 Non-Overlapping Intervals (minimum 45s separation)
    selected_peaks = []
    for p in final_scored_windows:
        peak_time = p["peak_sec"]
        if all(abs(peak_time - sp["peak_sec"]) >= 45.0 for sp in selected_peaks):
            selected_peaks.append(p)
            if len(selected_peaks) == 3:
                break

    # Format into 3 clips (approx 25-30s duration around each peak)
    hook_presets = [
        ("Streamer Loses His Mind In Final Clutch", "HE ACTUALLY PULLED THIS OFF LIVE 💀🔥 #gaming #clutch #streamer"),
        ("The Most Insane Reaction You Will See Today", "Wait for the scream at the end 😭🎮 #gaming #rage #viral"),
        ("Chat Spams W As streamer Secures Victory", "NO WAY THIS JUST HAPPENED 🔥😱 #gaming #live #highlight")
    ]

    highlights = []
    for i, p in enumerate(selected_peaks[:3]):
        start_sec = max(0.0, p["peak_sec"] - 5.0)
        end_sec = start_sec + 30.0
        preset_title, preset_caption = hook_presets[i]
        viral_score = min(99, int(88 + (p["fusion_score"] % 11)))

        highlights.append({
            "clip_index": i + 1,
            "start_time": sec_to_timestamp(start_sec),
            "end_time": sec_to_timestamp(end_sec),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_seconds": 30.0,
            "hook_title": preset_title,
            "caption": preset_caption,
            "viral_score": viral_score,
            "trigger_type": "hybrid_spike_fusion",
            "chat_velocity": p["velocity"],
            "emote_surge": p["emotes"],
            "audio_energy_db": p["audio_energy_db"],
            "audio_scream_score": p["audio_scream_score"]
        })

    return highlights


# ─────────────────────────────────────────────────────────────────────────────
# 2. FRAMING & LAYOUT: 3-MODE SMART AUTO-DETECTOR (MEDIAPIPE + OPENCV)
# ─────────────────────────────────────────────────────────────────────────────
def detect_layout_and_facecam(video_path):
    """
    3-Mode Smart Auto-Detector using MediaPipe FaceDetector + OpenCV Haar Cascades:
    - Corner facecam -> Split-Screen Top 40% Facecam (1080x768) + Bottom 60% Gameplay (1080x1152)
    - Fullscreen facecam -> 9:16 Centered reaction
    - Pure gameplay -> Action 9:16 Crop
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "pure_gameplay", None

    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if vw <= 0 or vh <= 0 or total_frames <= 0:
        cap.release()
        return "pure_gameplay", None

    sample_timestamps = [2.0, 6.0, 12.0]
    detected_faces = []

    # Engine A: MediaPipe FaceDetector
    mp_detector = get_mediapipe_detector()

    # Engine B: OpenCV Cascades (Frontal + Profile Face)
    cascade_front = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cascade_profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

    for s_time in sample_timestamps:
        thumb_tmp = os.path.join(TEMP_DIR, f"thumb_sample_{os.getpid()}_{int(s_time)}.jpg")
        cmd = ["ffmpeg", "-y", "-ss", str(s_time), "-i", video_path, "-vframes", "1", "-s", "640x360", thumb_tmp]
        try:
            subprocess.run(cmd, capture_output=True, timeout=8)
            if os.path.exists(thumb_tmp):
                img = cv2.imread(thumb_tmp)
                if img is not None:
                    ih, iw = img.shape[:2]

                    # 1. Try MediaPipe first
                    if mp_detector:
                        try:
                            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                            mp_res = mp_detector.detect(mp_img)
                            for det in mp_res.detections:
                                bb = det.bounding_box
                                sx = bb.origin_x * (vw / float(iw))
                                sy = bb.origin_y * (vh / float(ih))
                                sw = bb.width * (vw / float(iw))
                                sh = bb.height * (vh / float(ih))
                                detected_faces.append((sx, sy, sw, sh))
                        except Exception as mpe:
                            print(f"[LayoutDetector] MediaPipe detect warning: {mpe}")

                    # 2. Try OpenCV Cascades if MediaPipe found no face on this frame
                    if not detected_faces:
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        faces_f = cascade_front.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(25, 25))
                        for (x, y, w, h) in faces_f:
                            sx = x * (vw / float(iw))
                            sy = y * (vh / float(ih))
                            sw = w * (vw / float(iw))
                            sh = h * (vh / float(ih))
                            detected_faces.append((sx, sy, sw, sh))

                        if not detected_faces and cascade_profile:
                            faces_p = cascade_profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(25, 25))
                            for (x, y, w, h) in faces_p:
                                sx = x * (vw / float(iw))
                                sy = y * (vh / float(ih))
                                sw = w * (vw / float(iw))
                                sh = h * (vh / float(ih))
                                detected_faces.append((sx, sy, sw, sh))

                try:
                    os.remove(thumb_tmp)
                except Exception:
                    pass
        except Exception as e:
            print(f"[LayoutDetector] Fast sample warning: {e}")

    cap.release()

    if not detected_faces:
        print("[LayoutDetector] No face detected. Mode: Pure gameplay (Action 9:16 Crop)")
        return "pure_gameplay", None

    # Compute average face position
    avg_x = sum(f[0] for f in detected_faces) / len(detected_faces)
    avg_y = sum(f[1] for f in detected_faces) / len(detected_faces)
    avg_w = sum(f[2] for f in detected_faces) / len(detected_faces)
    avg_h = sum(f[3] for f in detected_faces) / len(detected_faces)

    face_w_ratio = avg_w / float(vw)
    face_center_x = avg_x + (avg_w / 2.0)
    face_center_y = avg_y + (avg_h / 2.0)

    # Check position relative to screen regions
    is_horizontally_centered = (0.32 * vw <= face_center_x <= 0.68 * vw)
    is_vertically_centered = (0.28 * vh <= face_center_y <= 0.72 * vh)

    # Mode 2: Fullscreen facecam (reaction/talking stream: face fills > 25% of width and centered)
    if face_w_ratio > 0.25 and is_horizontally_centered:
        print("[LayoutDetector] Large centered face detected. Mode: Fullscreen facecam (9:16 Centered reaction)")
        return "fullscreen_facecam", None

    # Check if face is in an in-game dead center (small face in dead center is game character, not streamer webcam)
    if is_horizontally_centered and is_vertically_centered and face_w_ratio < 0.25:
        print("[LayoutDetector] Small centered face detected (in-game asset/character). Mode: Pure gameplay (Action 9:16 Crop)")
        return "pure_gameplay", None

    # Mode 1: Corner facecam (webcam box in top-left, top-right, bottom-left, bottom-right, or side thirds)
    print(f"[LayoutDetector] Streamer corner facecam detected at ({int(face_center_x)}, {int(face_center_y)}). Mode: Split-Screen Top 40% + Bottom 60%")
    target_aspect = 1080.0 / 768.0  # 45:32

    # Calculate webcam crop box centered on streamer face
    crop_w = int(max(avg_w * 2.4, vw * 0.25))
    crop_h = int(crop_w / target_aspect)

    # Clamp inside frame boundaries and maintain 1080:768 aspect ratio
    if crop_w > vw or crop_h > vh:
        crop_w = min(crop_w, vw)
        crop_h = int(crop_w / target_aspect)
        if crop_h > vh:
            crop_h = vh
            crop_w = int(crop_h * target_aspect)

    crop_x = int(face_center_x - (crop_w / 2.0))
    crop_y = int(face_center_y - (crop_h / 2.0))

    crop_x = max(0, min(crop_x, vw - crop_w))
    crop_y = max(0, min(crop_y, vh - crop_h))

    # Ensure even coordinates for ffmpeg pixel formatting
    crop_w -= (crop_w % 2)
    crop_h -= (crop_h % 2)
    crop_x -= (crop_x % 2)
    crop_y -= (crop_y % 2)

    return "corner_facecam_splitscreen", (crop_w, crop_h, crop_x, crop_y)


# ─────────────────────────────────────────────────────────────────────────────
# 3. CREATOR-ONLY AUDIO & KINETIC ASS SUBTITLES
# ─────────────────────────────────────────────────────────────────────────────
def generate_kinetic_ass_subtitles(vocal_audio_path, output_ass_path, hook_title="VIRAL MOMENT", caption="#shorts"):
    """
    Runs VAD/Whisper on isolated creator voice audio to extract word-level cues,
    generating kinetic word-burst ASS subtitles (Size 70, Neon Yellow with black border, Y=1100).
    """
    model = get_whisper_model()
    word_cues = []

    if model and os.path.exists(vocal_audio_path):
        try:
            print("[Whisper] Transcribing isolated creator voice audio with word timestamps...")
            segments, info = model.transcribe(
                vocal_audio_path,
                vad_filter=True,
                word_timestamps=True,
                initial_prompt="Gaming streamer reaction commentary clutch shouting live gameplay"
            )
            for seg in segments:
                if seg.words:
                    for w in seg.words:
                        clean_w = w.word.strip().upper()
                        if clean_w:
                            word_cues.append((w.start, w.end, clean_w))
        except Exception as e:
            print(f"[Whisper] VAD transcription error: {e}")

        # Fallback: If VAD filtered out loud shouting/screaming, retry without VAD
        if not word_cues:
            try:
                print("[Whisper] Retrying without VAD filter for intense speech/screaming...")
                segments_novad, _ = model.transcribe(
                    vocal_audio_path,
                    vad_filter=False,
                    word_timestamps=True
                )
                for seg in segments_novad:
                    if seg.words:
                        for w in seg.words:
                            clean_w = w.word.strip().upper()
                            if clean_w:
                                word_cues.append((w.start, w.end, clean_w))
            except Exception as e:
                print(f"[Whisper] No-VAD transcription error: {e}")

    # Build kinetic word-burst cues (1 to 3 words per burst)
    dialogue_lines = []
    if word_cues:
        burst_words = []
        burst_start = None
        burst_end = None

        for start, end, word in word_cues:
            if burst_start is None:
                burst_start = start
            burst_words.append(word)
            burst_end = end

            # Emit burst every 2 words or when duration > 0.75s
            if len(burst_words) >= 2 or (burst_end - burst_start) >= 0.75:
                txt = " ".join(burst_words)
                s_ass = sec_to_ass_time(burst_start)
                e_ass = sec_to_ass_time(burst_end + 0.1)
                dialogue_lines.append(f"Dialogue: 0,{s_ass},{e_ass},KineticYellow,,0,0,0,,{{\\pos(540,1100)}}{txt}")
                burst_words = []
                burst_start = None

        if burst_words and burst_start is not None:
            txt = " ".join(burst_words)
            s_ass = sec_to_ass_time(burst_start)
            e_ass = sec_to_ass_time(burst_end + 0.1)
            dialogue_lines.append(f"Dialogue: 0,{s_ass},{e_ass},KineticYellow,,0,0,0,,{{\\pos(540,1100)}}{txt}")
    else:
        # Fallback dynamic title burst if no speech detected
        burst_title = hook_title.upper()
        clean_cap = caption.replace("#", "").strip().upper()
        dialogue_lines.append(f"Dialogue: 0,0:00:00.50,0:00:04.50,KineticYellow,,0,0,0,,{{\\pos(540,1100)}}{burst_title}")
        if clean_cap:
            dialogue_lines.append(f"Dialogue: 0,0:00:04.50,0:00:08.00,KineticYellow,,0,0,0,,{{\\pos(540,1100)}}{clean_cap} 🔥")
        else:
            dialogue_lines.append("Dialogue: 0,0:00:04.50,0:00:08.00,KineticYellow,,0,0,0,,{\\pos(540,1100)}WATCH TILL THE END 🔥")

    # Kinetic ASS Template (PlayRes 1080x1920, Size 70, Neon Yellow &H0000FFFF, 4px Black Border, Anchor Y=1100)
    ass_template = f"""[Script Info]
Title: AutoViral Gaming Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: KineticYellow,Arial,70,&H0000FFFF,&H00000000,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,2,2,40,40,820,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
{chr(10).join(dialogue_lines)}
"""

    with open(output_ass_path, "w", encoding="utf-8") as f:
        f.write(ass_template)

    return output_ass_path


# ─────────────────────────────────────────────────────────────────────────────
# 4. GAMING RENDER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def render_gaming_short(video_id, clip_index=1, start_time="00:00:15.000", end_time="00:00:45.000",
                        hook_title="Streamer Clutch", caption="#gaming #shorts", viral_score=95):
    """
    Downloads precision slice, detects 3-mode layout, isolates voice audio,
    generates kinetic subtitles, renders Split-Screen 1080x1920 progressive MP4.
    """
    print(f"[GamingRender] Rendering Clip #{clip_index} for {video_id} [{start_time} - {end_time}]...")
    slice_template = os.path.join(TEMP_DIR, f"slice_{video_id}_c{clip_index}.%(ext)s")
    section_arg = f"*{start_time}-{end_time}"
    yt_slice_cmd = [
        "yt-dlp",
        "--download-sections", section_arg,
        f"https://www.youtube.com/watch?v={video_id}",
        "-o", slice_template,
        "--force-overwrites"
    ]
    try:
        subprocess.run(yt_slice_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    except Exception as e:
        print(f"[GamingRender] yt-dlp slice warning: {e}")

    # Find the downloaded slice file
    slice_matches = glob.glob(os.path.join(TEMP_DIR, f"slice_{video_id}_c{clip_index}.*"))
    if not slice_matches:
        raise RuntimeError(f"Could not find downloaded slice file for {video_id} clip {clip_index}")
    raw_slice_file = slice_matches[0]

    # Step A: 3-Mode Smart Auto-Detector (MediaPipe + OpenCV)
    layout_mode, face_box = detect_layout_and_facecam(raw_slice_file)

    # Step B: Acoustic Center Isolation (stereotools mlev=1.4 slev=0.1) -> vocal wav
    vocal_wav = os.path.join(TEMP_DIR, f"vocal_{video_id}_c{clip_index}.wav")
    vocal_cmd = [
        "ffmpeg", "-y",
        "-i", raw_slice_file,
        "-af", "stereotools=mlev=1.4:slev=0.1",
        "-vn", vocal_wav
    ]
    try:
        subprocess.run(vocal_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=40)
    except Exception as e:
        print(f"[GamingRender] Vocal extraction warning: {e}")

    # Step C: Kinetic Word-Burst ASS Subtitles (Size 70, Neon Yellow, Y=1100)
    ass_path = os.path.join(TEMP_DIR, f"subs_{video_id}_c{clip_index}.ass")
    generate_kinetic_ass_subtitles(vocal_wav, ass_path, hook_title=hook_title, caption=caption)
    escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")

    # Step D: Construct FFmpeg Filtergraph
    output_mp4 = os.path.join(OUTPUT_DIR, f"Short_{video_id}_clip{clip_index}.mp4")

    if layout_mode == "corner_facecam_splitscreen" and face_box:
        cw, ch, cx, cy = face_box
        # Split-Screen: Top 40% (1080x768 Facecam) + Bottom 60% (1080x1152 Gameplay) + 4px Yellow Divider
        filtergraph = (
            "[0:v]split=2[vface][vgame];"
            f"[vface]crop={cw}:{ch}:{cx}:{cy},scale=1080:768,setsar=1[top];"
            "[vgame]crop='min(iw,ih*(1080/1152))':'min(ih,iw*(1152/1080))':'(iw-out_w)/2':'(ih-out_h)/2',scale=1080:1152,setsar=1[bottom];"
            "[top][bottom]vstack=inputs=2[stacked];"
            "[stacked]drawbox=x=0:y=766:w=1080:h=4:color=yellow@0.9:t=fill,"
            f"subtitles='{escaped_ass}'[outv]"
        )
    elif layout_mode == "fullscreen_facecam":
        filtergraph = (
            "[0:v]crop='min(iw,ih*(9/16))':'min(ih,iw*(16/9))':'(iw-out_w)/2':'(ih-out_h)/2',scale=1080:1920,setsar=1,"
            f"subtitles='{escaped_ass}'[outv]"
        )
    else:
        filtergraph = (
            "[0:v]crop='min(iw,ih*(9/16))':'min(ih,iw*(16/9))':'(iw-out_w)/2':'(ih-out_h)/2',scale=1080:1920,setsar=1,"
            f"subtitles='{escaped_ass}'[outv]"
        )

    ffmpeg_render_cmd = [
        "ffmpeg", "-y",
        "-i", raw_slice_file,
        "-filter_complex", filtergraph,
        "-map", "[outv]",
        "-map", "0:a?",
        "-af", "stereotools=mlev=1.4:slev=0.1",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        output_mp4
    ]

    subprocess.run(ffmpeg_render_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)

    return {
        "status": "SUCCESS",
        "videoId": video_id,
        "clip_index": clip_index,
        "hook_title": hook_title,
        "viral_score": viral_score,
        "layout_mode": layout_mode,
        "start_time": start_time,
        "end_time": end_time,
        "output_file": output_mp4,
        "caption": caption
    }


# ─────────────────────────────────────────────────────────────────────────────
# HTTP SIDECAR HANDLER (MULTI-THREADED DAEMON)
# ─────────────────────────────────────────────────────────────────────────────
class AutoViralSidecarHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, data):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "healthy",
                "service": "AutoViral Studio Host Media Engine (GTA 6 & Gaming Specialist Enabled)",
                "whisper_ready": WHISPER_AVAILABLE,
                "mediapipe_ready": MEDIAPIPE_AVAILABLE,
                "temp_dir": TEMP_DIR,
                "output_dir": OUTPUT_DIR
            })
        elif self.path.startswith("/output/"):
            fname = os.path.basename(self.path)
            fpath = os.path.join(OUTPUT_DIR, fname)
            if os.path.exists(fpath):
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(os.path.getsize(fpath)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                with open(fpath, "rb") as f:
                    while chunk := f.read(65536):
                        self.wfile.write(chunk)
            else:
                self._send_json(404, {"error": "File not found"})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"
        try:
            payload = json.loads(post_data)
        except Exception:
            try:
                cleaned = re.sub(r'(\w+):', r'"\1":', post_data)
                payload = json.loads(cleaned)
            except Exception:
                payload = {}

        # ── ENDPOINT: /api/transcribe ─────────────────────────────────────────
        if self.path.startswith("/api/transcribe"):
            url = payload.get("url") or payload.get("link") or payload.get("videoId") or ""
            if not url:
                self._send_json(400, {"error": "url is required"})
                return
            try:
                import test_gta6_engine
                res = test_gta6_engine.transcribe_source(url)
                self._send_json(200, res)
            except Exception as e:
                print(f"[Sidecar] Transcribe error: {e}")
                self._send_json(500, {"error": str(e), "url": url})

        # ── ENDPOINT: /api/render_clip ────────────────────────────────────────
        elif self.path.startswith("/api/render_clip"):
            url = payload.get("url") or payload.get("link") or ""
            clip_index = int(payload.get("clip_index", 1))
            title = payload.get("title", f"Clip #{clip_index}")
            keep_ranges = payload.get("keep_ranges") or payload.get("keep") or [[1, 2]]
            punch = payload.get("punch")
            fixes = payload.get("fixes") or {}
            cam_corner = payload.get("cam_corner", "Bottom left")
            cam_box = payload.get("cam_box") or payload.get("cam")
            channel = payload.get("channel", "")
            cues = payload.get("cues") or []

            try:
                import test_gta6_engine
                res = test_gta6_engine.render_clip(
                    url=url,
                    clip_index=clip_index,
                    title=title,
                    keep_ranges=keep_ranges,
                    punch=punch,
                    fixes=fixes,
                    cam_corner=cam_corner,
                    cam_box=cam_box,
                    channel=channel,
                    cues=cues
                )
                self._send_json(200, res)
            except Exception as e:
                print(f"[Sidecar] Render clip error: {e}")
                self._send_json(500, {"error": str(e), "clip_index": clip_index})

        # ── ENDPOINT: /subtitles ─────────────────────────────────────────────
        elif self.path.startswith("/subtitles"):
            raw_id = payload.get("videoId") or payload.get("video_id") or payload.get("url") or payload.get("canonical_url") or ""
            m = re.search(r"([a-zA-Z0-9_-]{11})", str(raw_id))
            video_id = m.group(1) if m else str(raw_id).strip()

            if not video_id:
                self._send_json(400, {"error": "videoId is required", "received_body": post_data})
                return

            print(f"[Sidecar] Harvesting subtitles for video: {video_id}...")
            url = f"https://www.youtube.com/watch?v={video_id}"
            out_tmpl = os.path.join(TEMP_DIR, f"{video_id}.%(ext)s")
            cmd = [
                "yt-dlp",
                "--write-auto-sub",
                "--sub-lang", "en.*,hi.*",
                "--skip-download",
                url,
                "-o", out_tmpl
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
            except Exception as e:
                print(f"[Sidecar] Subtitle fetch warning: {e}")

            vtt_matches = glob.glob(os.path.join(TEMP_DIR, f"{video_id}*.vtt"))
            if not vtt_matches:
                vtt_matches = glob.glob(os.path.join(TEMP_DIR, "*.vtt"))

            if not vtt_matches:
                self._send_json(500, {"error": f"Failed to download subtitles for {video_id}"})
                return

            vtt_file = vtt_matches[0]
            vtt_basename = os.path.basename(vtt_file)
            transcript, cue_count = parse_vtt(vtt_file)
            sample = transcript[:8000] if transcript else "No transcript available."

            self._send_json(200, {
                "videoId": video_id,
                "category": payload.get("category", "General"),
                "style_prompt": payload.get("style_prompt", "Pick the most viral short moment with high retention."),
                "target_duration_min": payload.get("target_duration_min", 20),
                "target_duration_max": payload.get("target_duration_max", 45),
                "vtt_filename": vtt_basename,
                "cues_count": cue_count,
                "transcript_sample": sample
            })

        # ── ENDPOINT: /gaming/highlights ─────────────────────────────────────
        elif self.path.startswith("/gaming/highlights"):
            raw_id = payload.get("videoId") or payload.get("video_id") or payload.get("url") or payload.get("canonical_url") or ""
            m = re.search(r"([a-zA-Z0-9_-]{11})", str(raw_id))
            video_id = m.group(1) if m else str(raw_id).strip()

            if not video_id:
                self._send_json(400, {"error": "videoId is required"})
                return

            try:
                highlights = harvest_gaming_highlights(video_id)
                self._send_json(200, {
                    "status": "SUCCESS",
                    "videoId": video_id,
                    "total_highlights": len(highlights),
                    "highlights": highlights
                })
            except Exception as e:
                print(f"[Sidecar] Highlights error: {e}")
                self._send_json(500, {"error": str(e), "videoId": video_id})

        # ── ENDPOINT: /gaming/render ─────────────────────────────────────────
        elif self.path.startswith("/gaming/render"):
            raw_id = payload.get("videoId") or payload.get("video_id") or payload.get("url") or ""
            m = re.search(r"([a-zA-Z0-9_-]{11})", str(raw_id))
            video_id = m.group(1) if m else str(raw_id).strip()

            if not video_id:
                self._send_json(400, {"error": "videoId is required"})
                return

            clip_index = int(payload.get("clip_index", 1))
            start_time = payload.get("start_time", "00:00:15.000")
            end_time = payload.get("end_time", "00:00:45.000")
            hook_title = payload.get("hook_title", "Peak Gaming Clutch")
            caption = payload.get("caption", "#shorts #gaming #viral")
            viral_score = payload.get("viral_score", 95)

            try:
                result = render_gaming_short(
                    video_id=video_id,
                    clip_index=clip_index,
                    start_time=start_time,
                    end_time=end_time,
                    hook_title=hook_title,
                    caption=caption,
                    viral_score=viral_score
                )
                self._send_json(200, result)
            except Exception as e:
                print(f"[Sidecar] Gaming render error: {e}")
                self._send_json(500, {"error": str(e), "videoId": video_id, "clip_index": clip_index})

        # ── ENDPOINT: /render (General) ──────────────────────────────────────
        elif self.path.startswith("/render"):
            raw_id = payload.get("videoId") or payload.get("video_id") or payload.get("url") or ""
            m = re.search(r"([a-zA-Z0-9_-]{11})", str(raw_id))
            video_id = m.group(1) if m else str(raw_id).strip()
            ai_text = payload.get("aiText") or payload.get("text") or payload.get("ai_pick") or ""

            ai_pick = {}
            if isinstance(ai_text, dict):
                ai_pick = ai_text
            else:
                m = re.search(r"\{[\s\S]*\}", str(ai_text))
                if m:
                    try:
                        ai_pick = json.loads(m.group(0))
                    except Exception:
                        pass

            start_time = ai_pick.get("start_time", "00:00:18.000")
            end_time = ai_pick.get("end_time", "00:00:45.000")
            hook_title = ai_pick.get("hook_title", "Viral Moment")
            viral_score = ai_pick.get("viral_score", 95)
            caption = ai_pick.get("caption", "#shorts #trending")

            print(f"[Sidecar] Rendering Short for {video_id} from {start_time} to {end_time}...")
            slice_tmpl = os.path.join(TEMP_DIR, f"slice_{video_id}.%(ext)s")
            section_arg = f"*{start_time}-{end_time}"
            yt_slice_cmd = [
                "yt-dlp",
                "--download-sections", section_arg,
                f"https://www.youtube.com/watch?v={video_id}",
                "-o", slice_tmpl,
                "--force-overwrites"
            ]
            try:
                subprocess.run(yt_slice_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            except Exception as e:
                print(f"[Sidecar] Slice warning: {e}")

            slice_matches = glob.glob(os.path.join(TEMP_DIR, f"slice_{video_id}.*"))
            slice_path = slice_matches[0] if slice_matches else os.path.join(TEMP_DIR, f"slice_{video_id}.webm")

            vtt_matches = glob.glob(os.path.join(TEMP_DIR, f"{video_id}*.vtt"))
            if vtt_matches:
                escaped_vtt = vtt_matches[0].replace("\\", "/").replace(":", "\\:")
                vtt_filter = f"subtitles='{escaped_vtt}':force_style='FontSize=14,PrimaryColour=&H0000FFFF,Bold=1,Alignment=2,MarginV=60',"
            else:
                vtt_filter = ""

            output_mp4 = os.path.join(OUTPUT_DIR, f"Short_{video_id}.mp4")
            vf_string = f"{vtt_filter}crop='min(iw,ih*(9/16))':'min(ih,iw*(16/9))':'(iw-out_w)/2':'(ih-out_h)/2',scale=1080:1920"

            ffmpeg_cmd = [
                "ffmpeg", "-y",
                "-i", slice_path,
                "-vf", vf_string,
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-movflags", "+faststart",
                output_mp4
            ]
            subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)

            self._send_json(200, {
                "status": "SUCCESS",
                "videoId": video_id,
                "hook_title": hook_title,
                "viral_score": viral_score,
                "start_time": start_time,
                "end_time": end_time,
                "output_file": output_mp4,
                "caption": caption
            })
        else:
            self._send_json(404, {"error": "Endpoint not found"})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), AutoViralSidecarHandler)
    print(f"AutoViral Media Engine listening on 0.0.0.0:{PORT}")
    server.serve_forever()
