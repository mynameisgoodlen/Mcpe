import os
import json
import time
import urllib.parse
import subprocess
import requests
import asyncio
import edge_tts
from google import genai
from gradio_client import Client, handle_file

os.makedirs("output/scenes", exist_ok=True)

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ.get("HF_TOKEN", "")
TOPIC = os.environ.get("STORY_TOPIC", "").strip()

# 1. GENERATE SCRIPT & CONSISTENT PROMPTS
client = genai.Client(api_key=GEMINI_KEY)

idea_instruction = (
    f'Use this exact concept: "{TOPIC}"'
    if TOPIC
    else 'Invent a brand-new, shocking viral "In This Town..." mystery/thriller concept.'
)

prompt = f"""
You are a viral YouTube Shorts storyteller specializing in 3D Roblox-style "In This Town..." stories.
{idea_instruction}

Write a 45-55 second story broken into 8 short scenes.
Rules:
1. Scene 1 voiceover MUST start with "In this town..."
2. Keep the Main Character's physical appearance (hair, face, clothes) identical in every image_prompt.
3. Return ONLY valid JSON (no markdown fences) matching this exact structure:
{{
  "scenes": [
    {{
      "voiceover": "1-2 punchy suspenseful sentences.",
      "image_prompt": "3D Roblox cinematic game screenshot, vertical 9:16, [exact unchanging character appearance], [action & setting], dramatic lighting, Unreal Engine Roblox render",
      "motion_prompt": "Slow camera zoom in as character looks shocked"
    }}
  ]
}}
"""

resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
raw_json = resp.text.strip().removeprefix("```json").removesuffix("```").strip()
story = json.loads(raw_json)
scenes = story["scenes"]


# 2. VOICEOVER HELPER (EDGE-TTS)
def get_audio_duration(audio_path: str) -> float:
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", audio_path], capture_output=True, text=True, check=True)
    return float(res.stdout.strip()) + 0.15
    
def format_srt_time(seconds: float) -> str:
    ms = int(round(max(seconds, 0.0) * 1000))
    hrs = ms // 3_600_000
    ms %= 3_600_000
    mins = ms // 60_000
    ms %= 60_000
    secs = ms // 1_000
    ms %= 1_000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"

async def make_tts(text, mp3_path, srt_path):
    try:
        communicate = edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+5%", boundary="WordBoundary")
    except TypeError:
        communicate = edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+5%")
    submaker = edge_tts.SubMaker()
    with open(mp3_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                submaker.feed(chunk)
    with open(srt_path, "w", encoding="utf-8") as f:
        srt_content = submaker.get_srt()
        if not srt_content.strip():
            end_time = format_srt_time(max(get_audio_duration(mp3_path), 1.0))
            nl = chr(10)
            srt_content = f"1{nl}00:00:00,000 --> {end_time}{nl}{text.strip()}{nl}"
        f.write(srt_content)


# 3. IMAGE-TO-VIDEO HELPER (HUGGING FACE SPACE WITH FFMPEG FALLBACK)
def animate_image(img_path, motion_prompt, duration, out_mp4):
    if HF_TOKEN:
        try:
            hf_client = Client("Wan-AI/Wan2.2-I2V-A14B", token=HF_TOKEN)
            result = hf_client.predict(
                image=handle_file(img_path),
                prompt=motion_prompt,
                api_name="/predict"
            )
            raw_vid = result[0] if isinstance(result, (list, tuple)) else result
            subprocess.run([
                "ffmpeg", "-y", "-stream_loop", "-1", "-i", raw_vid,
                "-t", str(duration),
                "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4
            ], check=True)
            return
        except Exception as e:
            print(f"HF Video fallback triggered: {e}")

    # Fallback: Smooth 30fps Ken Burns cinematic zoom on the 3D Roblox render
    frames = int(duration * 30)
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-vf", f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,zoompan=z='min(zoom+0.0015,1.15)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30",
        "-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4
    ], check=True)




# 4. PROCESS EACH SCENE
segment_files = []
last_img_time = 0.0
for idx, scene in enumerate(scenes):
    print(f"Building scene {idx+1}/{len(scenes)}...")
    img_path = f"output/scenes/img_{idx}.jpg"
    mp3_path = f"output/scenes/aud_{idx}.mp3"
    srt_path = f"output/scenes/sub_{idx}.srt"
    vid_path = f"output/scenes/vid_{idx}.mp4"
    seg_path = f"output/scenes/seg_{idx}.mp4"

    # A. Generate 3D Image via Pollinations
    encoded = urllib.parse.quote(scene["image_prompt"])
    img_url = f"https://image.pollinations.ai/prompt/{encoded}?width=768&height=1344&model=flux&nologo=true&seed={100+idx}"
    if last_img_time > 0:
        cooldown = 47 - (time.time() - last_img_time)
        if cooldown > 0:
            time.sleep(cooldown)
    last_err = "unknown"
    for attempt in range(1, 7):
        try:
            r = requests.get(img_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=90)
            if r.status_code == 200 and len(r.content) > 5000 and (r.content[:2] == b"\xff\xd8" or r.content[:4] == b"\x89PNG"):
                with open(img_path, "wb") as f:
                    f.write(r.content)
                last_img_time = time.time()
                break
            last_err = f"HTTP {r.status_code}"
            ra = r.headers.get("Retry-After")
            if ra:
                try:
                    wait = int(float(ra)) + 2
                except ValueError:
                    wait = 47 if r.status_code in (402, 429) else 20
            else:
                wait = 47 if r.status_code in (402, 429) else 20
            print(f"Scene {idx+1} attempt {attempt} got HTTP {r.status_code}, waiting {wait}s...")
            time.sleep(wait)
        except Exception as e:
            last_err = str(e)
            print(f"Scene {idx+1} attempt {attempt} failed: {e}, waiting 20s...")
            time.sleep(20)
    else:
        raise RuntimeError(f"Failed to download image for scene {idx+1} after 6 attempts: {last_err}")


    # B. Generate Voiceover + Subtitles
    asyncio.run(make_tts(scene["voiceover"], mp3_path, srt_path))
    dur = get_audio_duration(mp3_path)

    # C. Animate Image
    animate_image(img_path, scene["motion_prompt"], dur, vid_path)

    # D. Merge Video + Audio + Burned-in Bold Captions
    style = "FontName=DejaVu Sans,FontSize=18,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Alignment=2,MarginV=65"
    subprocess.run([
        "ffmpeg", "-y", "-i", vid_path, "-i", mp3_path,
        "-vf", f"subtitles={srt_path}:force_style='{style}'",
        "-c:v", "libx264","-pix_fmt", "yuv420p", "-r", "30",  "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest", seg_path
    ], check=True)
    segment_files.append(seg_path)
    time.sleep(2)

# 5. CONCATENATE ALL SCENES INTO FINAL SHORT
concat_txt = "output/scenes/list.txt"
with open(concat_txt, "w") as f:
    for seg in segment_files:
        f.write(f"file '{os.path.basename(seg)}'\n")

subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
    "-c", "copy", "output/final_short.mp4"
], check=True)
print("Done! Saved to output/final_short.mp4")
