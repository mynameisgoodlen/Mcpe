"""
1-Click Viral 3D Blocky R6 Roblox-Style "In This Town..." YouTube Shorts Generator (v2).
- Script & 3D Camera/Character Direction: Gemini (gemini-3.8-flash -> gemini-4-hydrogen -> gemini-3.5-flash-lite)
- Visuals: Headless 3D R6 Roblox Animation Engine (roblox_engine.py v2 — textured, anti-clipping, zero AI slop)
- Voiceover: Multi-speaker edge-tts (energetic +26Hz narrator matching reference ~190Hz, occasional character voices)
- Captions: 2-3 word ALL-CAPS .ass subtitles with active-word bright yellow highlight
- Background Audio: Procedural eerie minor-key music-box loop mixed at -19 dB
"""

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

# Free-tier Gemini models in quality order (with automatic fallback on 503/429)
GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

# Multi-speaker voice map tuned to match viral Roblox Shorts (~190 Hz energetic narrator)
VOICES = {
    "narrator": ("en-US-AndrewNeural", "+17%", "+26Hz"),
    "mc":       ("en-US-AndrewNeural", "+17%", "+26Hz"),
    "friend":   ("en-US-ChristopherNeural", "+14%", "+14Hz"),
    "man":      ("en-US-SteffanNeural", "+4%", "-10Hz"),
    "guard":    ("en-US-SteffanNeural", "+4%", "-10Hz"),
    "elder":    ("en-US-JennyNeural", "+0%", "-6Hz"),
}


# ---------------------------------------------------------------------------
# 1. GEMINI 3D STORY & SHOT DIRECTOR (VIRAL 6-BEAT TWIST BLUEPRINT)
# ---------------------------------------------------------------------------
def enforce_narrator_ratio(shots: List[dict]) -> List[dict]:
    """Ensures narrator speaks almost the entire video with at most 2 short character-voice beats."""
    if not shots:
        return shots

    # Shot 1 (hook) and final shot (punchline) are always narrator
    shots[0]["speaker"] = "narrator"
    if len(shots) > 1:
        shots[-1]["speaker"] = "narrator"

    # Keep at most 1 "man"/"guard" beat and 1 "elder" beat in the middle/twist
    kept_man = False
    kept_elder = False
    for idx in range(1, len(shots) - 1):
        spk = str(shots[idx].get("speaker", "narrator")).lower().strip()
        if spk in ("man", "guard") and not kept_man:
            shots[idx]["speaker"] = "man"
            kept_man = True
        elif spk == "elder" and not kept_elder:
            shots[idx]["speaker"] = "elder"
            kept_elder = True
        else:
            shots[idx]["speaker"] = "narrator"

    return shots


def generate_3d_script(topic: str) -> List[dict]:
    client = genai.Client(api_key=GEMINI_KEY)
    idea_instruction = (
        f'Use this exact concept: "{topic}"'
        if topic
        else (
            'Invent a brand-new, ultra-clever viral "In This Town..." mystery/thriller rule '
            'with a jaw-dropping plot twist that makes viewers immediately rewatch.'
        )
    )

    prompt = f"""
You are a top viral YouTube Shorts writer & 3D blocky R6 Roblox director making 45-55 second "In This Town..." stories.
{idea_instruction}

STRICT STORY QUALITY RULES:
- BANNED CLICHES: Do NOT write about "playing Roblox at 3 AM", "don't look in mirrors", "don't go outside at night", or generic "don't forget your name".
- Write a tight 11-shot story (each shot is 1-2 short punchy sentences, ~10-16 words per shot).
- Follow this exact 6-beat viral structure:
  * Shot 1 (Hook, speaker="narrator"): MUST start with "In this town, ..." and introduce one hyper-specific, bizarre, creepy town rule.
  * Shots 2-3 (Grounded Kid Anecdote, speaker="narrator"): Tell a funny, relatable moment about a named friend (e.g., Leo or Sam) who tried a dumb shortcut and paid a weird, specific price.
  * Shots 4-5 (Clever Loophole, speaker="narrator"): The narrator faces the rule tonight and invents a smart, sneaky kid loophole to beat it.
  * Shots 6-8 (Midnight Tension & Enforcer Test): The clock nears midnight ("clock_closeup" or "bell_tower"), there is a knock at the door ("living_room_door" / "door_reveal"), and on Shot 7 ONLY, the stranger/enforcer speaks ONE chilling test line with speaker="man". Shots 6 and 8 use speaker="narrator".
  * Shots 9-10 (Jaw-Dropping Twist): On Shot 9 (speaker="narrator"), the loophole seems to work. On Shot 10 ONLY, the grandma/elder whispers ONE devastating line (speaker="elder") that flips the entire meaning of the town's rule upside down (e.g., the rule was actually protecting them, or the loophole just triggered a much worse trap).
  * Shot 11 (Mic-Drop Ending, speaker="narrator"): A 1-sentence chilling realization that recontextualizes Shot 1.

SPEAKER RULE (CRITICAL):
- 9 of the 11 shots MUST have "speaker": "narrator".
- ONLY Shot 7 ("man") and Shot 10 ("elder") should use character voices.

3D ENGINE ENUMS (USE ONLY THESE EXACT VALUES):
- set: "bedroom", "living_room_door", "street_day", "street_night", "clock_closeup", "bell_tower"
- camera: "closeup_mc", "medium_mc", "two_shot", "over_shoulder", "wide_street", "door_reveal", "clock_zoom", "low_angle_tower", "slow_zoom_in"
- role: "mc", "friend", "elder", "guard"
- action: "idle", "walk", "talk", "shock", "wave", "knock", "sit", "lantern"
- face: "smile", "angry", "shocked", "worried", "sad", "creepy"

STAGING RULES:
- Keep characters spaced apart (at least 2.5 units apart on X, y=0 for standing, z between -4.5 and 2.0).
- For "bedroom" when mc is sitting on the bed, use pos [0, 1.65, -2.2], action "sit".
- For "door_reveal", place guard at [0, 0, -4.8] yaw 0, mc at [-2.0, 0, 0.8] yaw -15, elder at [2.0, 0, 0.8] yaw 15.

Return ONLY valid JSON matching this exact schema:
{{
  "shots": [
    {{
      "speaker": "narrator",
      "line": "In this town, every kid has to sell one real memory to the clockmaker on their thirteenth birthday.",
      "set": "bedroom",
      "camera": "closeup_mc",
      "door_open": false,
      "speaking_role": "mc",
      "characters": [
        {{"role": "mc", "pos": [0, 1.65, -2.2], "yaw": 0, "action": "sit", "face": "worried"}}
      ]
    }}
  ]
}}
"""
    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(1, 3):
            try:
                print(f"Generating story with {model_name} (attempt {attempt}/2)...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                text = (resp.text or "").strip()
                match = re.search(r"\{.*\}", text, re.S)
                if not match:
                    raise ValueError(f"{model_name} did not return valid JSON:\n{text[:400]}")
                data = json.loads(match.group(0))
                shots = data.get("shots", [])
                if not shots:
                    raise ValueError(f"{model_name} returned empty shots list.")
                return enforce_narrator_ratio(shots)
            except Exception as exc:
                last_err = exc
                print(f"Warning: {model_name} attempt {attempt} failed: {exc}")
                time.sleep(5)

    raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")


# ---------------------------------------------------------------------------
# 2. AUDIO DURATION, MULTI-VOICE TTS & ACTIVE-WORD YELLOW .ASS CAPTIONS
# ---------------------------------------------------------------------------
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
    """Builds 2-3 word ALL-CAPS captions with active spoken word highlighted in bright yellow."""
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


# ---------------------------------------------------------------------------
# 3. PROCEDURAL EERIE MUSIC-BOX BACKGROUND TRACK (COPYRIGHT-FREE)
# ---------------------------------------------------------------------------
def generate_creepy_music_box(duration: float, wav_path: str, sr: int = 44100) -> None:
    """Synthesizes a haunting minor-key music-box arpeggio + soft suspense drone."""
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


# ---------------------------------------------------------------------------
# 4. MAIN PIPELINE
# ---------------------------------------------------------------------------
def main() -> None:
    shots = generate_3d_script(TOPIC)
    renderer = RobloxRenderer(width=720, height=1280)
    segment_files: List[str] = []

    try:
        for idx, shot in enumerate(shots):
            spk = shot.get("speaker", "narrator")
            print(f"Rendering 3D Roblox shot {idx + 1}/{len(shots)} [{shot.get('set')}/{shot.get('camera')} | speaker={spk}]...")
            mp3_path = f"output/scenes/aud_{idx}.mp3"
            ass_path = f"output/scenes/sub_{idx}.ass"
            vid_path = f"output/scenes/vid_{idx}.mp4"
            seg_path = f"output/scenes/seg_{idx}.mp4"

            dur = asyncio.run(make_voice_and_captions(shot["line"], spk, mp3_path, ass_path))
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