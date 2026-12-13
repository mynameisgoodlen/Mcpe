import asyncio
import json
import math
import os
import re
import subprocess
import time
import wave
from typing import List, Tuple

import edge_tts
import numpy as np
from google import genai

from roblox_engine import RobloxRenderer

os.makedirs("output/scenes", exist_ok=True)

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
TOPIC = os.environ.get("STORY_TOPIC", "").strip()

VOICES = {
    "narrator": ("en-US-AndrewNeural", "+18%", "+10Hz"),
    "mc":       ("en-US-AndrewNeural", "+18%", "+10Hz"),
    "friend":   ("en-US-ChristopherNeural", "+14%", "+6Hz"),
    "man":      ("en-US-SteffanNeural", "+4%", "-10Hz"),
    "guard":    ("en-US-SteffanNeural", "+4%", "-10Hz"),
    "elder":    ("en-US-JennyNeural", "+0%", "-6Hz"),
}


def generate_3d_script(topic: str) -> List[dict]:
    client = genai.Client(api_key=GEMINI_KEY)
    idea_instruction = (
        f'Use this exact concept: "{topic}"'
        if topic
        else 'Invent a brand-new, shocking viral "In This Town..." mystery/thriller concept with a twist ending.'
    )

    prompt = f"""
You are a viral YouTube Shorts director creating 3D blocky R6 Roblox-style "In This Town..." stories (45-55 seconds total).
{idea_instruction}

Write a fast-paced 11-shot story (each shot is 1-2 short punchy sentences, ~3.5-5 seconds each).
Rules:
1. Shot 1 line MUST start with "In this town..."
2. Include a funny relatable beat early, escalating suspense in the middle, and a shocking twist reveal at the end.
3. For dialogue spoken by another character (a guard/stranger or an elder/grandma), set "speaker" to "man" or "elder" so the voice switches dynamically. Use "narrator" for the main character's narration.
4. Choose ONLY from these exact enum values:
   - set: "bedroom", "living_room_door", "street_day", "street_night", "clock_closeup", "bell_tower"
   - camera: "closeup_mc", "medium_mc", "two_shot", "over_shoulder", "wide_street", "door_reveal", "clock_zoom", "low_angle_tower", "slow_zoom_in"
   - role: "mc", "friend", "elder", "guard"
   - action: "idle", "walk", "talk", "shock", "wave", "knock", "sit", "lantern"
   - face: "smile", "angry", "shocked", "worried", "sad", "creepy"
5. Keep character positions sensible (y=0, x between -2.5 and 2.5, z between -4.5 and 2.0; for "bedroom" sit mc at [0, 0.8, -2.2]; for "door_reveal" put guard at [0, 0, -4.8] yaw 0, mc at [-1.6, 0, 0.6] yaw -15, elder at [1.6, 0, 0.6] yaw 15).
6. Return ONLY valid JSON matching this exact schema:
{{
  "shots": [
    {{
      "speaker": "narrator",
      "line": "In this town, nobody is allowed to look in a mirror after midnight.",
      "set": "bedroom",
      "camera": "closeup_mc",
      "door_open": false,
      "speaking_role": "mc",
      "characters": [
        {{"role": "mc", "pos": [0, 0.8, -2.2], "yaw": 0, "action": "sit", "face": "worried"}}
      ]
    }}
  ]
}}
"""
    resp = None
    last_err = None
    for model_name in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                break
            except Exception as e:
                last_err = e
                print(f"Model {model_name} failed (attempt {attempt + 1}): {e}")
                time.sleep(5)
        if resp is not None:
            break
    if resp is None:
        raise last_err
    text = (resp.text or "").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"Gemini did not return valid JSON:\n{text[:500]}")
    data = json.loads(match.group(0))
    shots = data.get("shots", [])
    if not shots:
        raise ValueError("Gemini returned empty shots list.")
    return shots


def get_audio_duration(audio_path: str) -> float:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def format_ass_time(sec: float) -> str:
    cs = int(round(max(sec, 0.0) * 100))
    hrs, rem = divmod(cs, 360000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def build_viral_ass(words: List[Tuple[str, float, float]], fallback_text: str, total_dur: float, ass_path: str) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Viral,DejaVu Sans,78,&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,7,3,2,60,60,460,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    if not words:
        tokens = [w for w in fallback_text.strip().split() if w]
        if not tokens:
            tokens = ["..."]
        step = max(total_dur / len(tokens), 0.15)
        words = [(tok, i * step, (i + 1) * step) for i, tok in enumerate(tokens)]

    chunks: List[List[Tuple[str, float, float]]] = []
    i = 0
    while i < len(words):
        chunk = words[i:i + 3]
        if len(chunk) == 3 and sum(len(w[0]) for w in chunk) > 18:
            chunk = words[i:i + 2]
        chunks.append(chunk)
        i += len(chunk)

    lines = [header]
    for c_idx, chunk in enumerate(chunks):
        next_chunk_start = chunks[c_idx + 1][0][1] if c_idx + 1 < len(chunks) else total_dur
        for w_idx, (_, w_start, w_end) in enumerate(chunk):
            seg_start = w_start
            if w_idx + 1 < len(chunk):
                seg_end = max(chunk[w_idx + 1][1], w_end)
            else:
                seg_end = max(w_end, min(next_chunk_start, w_end + 0.25))
            if seg_end <= seg_start + 0.02:
                seg_end = seg_start + 0.12

            parts = []
            for j, (wtok, _, _) in enumerate(chunk):
                clean = wtok.upper().replace("{", "").replace("}", "")
                if j == w_idx:
                    parts.append(r"{\c&H0000D7FF&}" + clean + r"{\c&H00FFFFFF&}")
                else:
                    parts.append(clean)
            text_line = " ".join(parts)
            lines.append(
                f"Dialogue: 0,{format_ass_time(seg_start)},{format_ass_time(seg_end)},Viral,,0,0,0,,{text_line}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


async def make_voice_and_captions(text: str, speaker: str, mp3_path: str, ass_path: str) -> float:
    voice, rate, pitch = VOICES.get(speaker, VOICES["narrator"])
    try:
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
    except TypeError:
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)

    words: List[Tuple[str, float, float]] = []
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                wtext = (chunk.get("text") or "").strip()
                if wtext:
                    words.append((wtext, start_s, start_s + dur_s))

    dur = max(get_audio_duration(mp3_path), 1.0)
    build_viral_ass(words, text, dur, ass_path)
    return dur


def generate_creepy_music_box(duration: float, wav_path: str, sr: int = 44100) -> None:
    n = int(math.ceil(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)

    out += 0.08 * np.sin(2 * np.pi * 110.0 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.25 * t))
    out += 0.05 * np.sin(2 * np.pi * 164.81 * t) * (0.7 + 0.3 * np.cos(2 * np.pi * 0.2 * t))

    notes = [
        440.00, 523.25, 659.25, 523.25,
        440.00, 523.25, 622.25, 523.25,
        349.23, 440.00, 523.25, 440.00,
        329.63, 415.30, 493.88, 659.25,
    ]
    step_s = 0.38
    idx = 0
    cur_t = 0.0
    while cur_t < duration:
        freq = notes[idx % len(notes)]
        s0 = int(cur_t * sr)
        note_len = min(int(1.2 * sr), n - s0)
        if note_len <= 0:
            break
        nt = np.arange(note_len, dtype=np.float32) / sr
        env = np.exp(-nt * 4.5) * (1.0 - np.exp(-nt * 120.0))
        tone = (
            0.55 * np.sin(2 * np.pi * freq * nt)
            + 0.25 * np.sin(2 * np.pi * freq * 2.0 * nt) * np.exp(-nt * 3.0)
            + 0.12 * np.sin(2 * np.pi * freq * 3.0 * nt) * np.exp(-nt * 6.0)
        ) * env
        out[s0:s0 + note_len] += 0.32 * tone
        cur_t += step_s
        idx += 1

    out = np.clip(out, -0.95, 0.95)
    pcm = (out * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    shots = generate_3d_script(TOPIC)
    renderer = RobloxRenderer(width=720, height=1280)
    segment_files: List[str] = []

    try:
        for idx, shot in enumerate(shots):
            print(f"Rendering 3D Roblox shot {idx + 1}/{len(shots)} [{shot.get('set')}/{shot.get('camera')}]...")
            mp3_path = f"output/scenes/aud_{idx}.mp3"
            ass_path = f"output/scenes/sub_{idx}.ass"
            vid_path = f"output/scenes/vid_{idx}.mp4"
            seg_path = f"output/scenes/seg_{idx}.mp4"

            dur = asyncio.run(make_voice_and_captions(shot["line"], shot.get("speaker", "narrator"), mp3_path, ass_path))
            clip_dur = dur + 0.10

            renderer.render_scene_mp4(shot, clip_dur, vid_path, fps=30)

            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", vid_path, "-i", mp3_path,
                    "-vf", f"ass={ass_path}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", "30",
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                    "-shortest", seg_path,
                ],
                check=True,
            )
            segment_files.append(seg_path)
    finally:
        renderer.release()

    concat_txt = "output/scenes/list.txt"
    with open(concat_txt, "w", encoding="utf-8") as f:
        for seg in segment_files:
            f.write(f"file '{os.path.basename(seg)}'\n")

    raw_short = "output/scenes/raw_short.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-c", "copy", raw_short,
        ],
        check=True,
    )

    total_dur = get_audio_duration(raw_short)
    bgm_wav = "output/scenes/bgm.wav"
    generate_creepy_music_box(total_dur + 0.5, bgm_wav)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", raw_short, "-i", bgm_wav,
            "-filter_complex", "[1:a]volume=0.14[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k",
            "output/final_short.mp4",
        ],
        check=True,
    )
    print(f"Done! Saved {total_dur:.1f}s 3D Roblox Short to output/final_short.mp4")


if __name__ == "__main__":
    main()
