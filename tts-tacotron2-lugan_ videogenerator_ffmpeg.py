import time, os, shutil, subprocess
import numpy as np
import gradio as gr
import soundfile as sf
import torch
from speechbrain.inference.TTS import Tacotron2
from speechbrain.inference.vocoders import HIFIGAN

# 1. --- SYSTEM CONFIG ---
WORKSPACE = '/root/Luganda_TTS/tmp_workspace'
os.makedirs(WORKSPACE, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 2. --- LOAD MODELS ---
print(f"--- Loading Models on {DEVICE} ---")
taco = Tacotron2.from_hparams(source="Sunbird/tts-tacotron2-lug", savedir="pretrained/tts-tacotron2-lug", run_opts={"device": DEVICE})
vocoder = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-ljspeech", savedir="pretrained/tts-hifigan-ljspeech", run_opts={"device": DEVICE})

def _ensure_mel_shape(mel):
    if isinstance(mel, (tuple, list)): mel = mel[0]
    if mel.dim() == 3 and mel.shape[1] != 80 and mel.shape[2] == 80:
        mel = mel.transpose(1, 2)
    return mel

# 3. --- REPAIRED CORE LOGIC ---
def generate_luganda_video(luganda_text, file_list, fade_duration, frame_duration):
    # FIX: Gradio sometimes returns None if nothing is selected
    if not file_list:
        return None, "❌ Error: Please upload at least 2 images."

    # Ensure we have a list of paths
    paths = []
    for f in file_list:
        # Check if f is a string path or a Gradio file object
        path = f if isinstance(f, str) else getattr(f, "name", None)
        if path: paths.append(path)

    if len(paths) < 2:
        return None, "❌ Error: You must select at least 2 images for transitions."

    session_id = int(time.time())
    session_dir = os.path.join(WORKSPACE, f"session_{session_id}")
    os.makedirs(session_dir, exist_ok=True)

    try:
        # A. TTS Generation
        with torch.no_grad():
            mel = _ensure_mel_shape(taco.encode_text(luganda_text))
            wav_tensor = vocoder.decode_batch(mel)[0].squeeze(0)
        audio_path = os.path.join(session_dir, "speech.wav")
        sf.write(audio_path, wav_tensor.detach().cpu().numpy().astype(np.float32), 22050)

        # B. Image to Video Clips (Optimized Zoompan)
        normalized_clips = []
        fps = 25
        total_clip_time = frame_duration + fade_duration
        total_frames = int(total_clip_time * fps)

        for i, img_path in enumerate(paths):
            out_clip = os.path.join(session_dir, f"clip_{i:04d}.mp4")

            # This filter scale-crops to 1280x720 first to prevent 'Error 234'
            vf = (
                f"scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1,"
                f"zoompan=z='min(zoom+0.0015,1.5)':d={total_frames}:"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps},format=yuv420p"
            )

            subprocess.run(["ffmpeg", "-y", "-i", img_path, "-vf", vf, "-t", str(total_clip_time), "-r", str(fps), out_clip], check=True)
            normalized_clips.append(out_clip)

        # C. Transitions (CircleOpen)
        temp_v = os.path.join(session_dir, "v_silent.mp4")
        inputs = []
        for c in normalized_clips: inputs.extend(["-i", c])

        filter_complex = ""
        last_out = "[0:v]"
        current_offset = frame_duration
        for i in range(1, len(normalized_clips)):
            filter_complex += f"{last_out}[{i:d}:v]xfade=transition=circleopen:duration={fade_duration}:offset={current_offset}[v_out{i}];"
            last_out = f"[v_out{i}]"
            current_offset += frame_duration

        subprocess.run(["ffmpeg", "-y"] + inputs + ["-filter_complex", filter_complex.rstrip(';'), "-map", last_out, "-pix_fmt", "yuv420p", temp_v], check=True)

        # D. Final Merge
        final_video = os.path.join(WORKSPACE, f"Luganda_Story_{session_id}.mp4")
        subprocess.run(["ffmpeg", "-y", "-i", temp_v, "-i", audio_path, "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", final_video], check=True)

        return final_video, "✅ Done! Video generated with circle transitions."

    except Exception as e:
        return None, f"❌ System Error: {str(e)}"
    finally:
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir)

# 4. --- REPAIRED UI ---
with gr.Blocks(theme=gr.themes.Default()) as demo:
    gr.Markdown("## 🎬 Luganda TTS Video Builder")

    with gr.Row():
        with gr.Column():
            in_text = gr.Textbox(label="Enter Luganda Text", placeholder="Osiibye otyanno...", lines=3)
            # Use gr.Files (plural) for more stable multiple upload behavior
            in_imgs = gr.Files(label="Upload Images (Portrait or Landscape)", file_types=["image"])
            in_time = gr.Slider(2, 6, value=3, label="Seconds per image")
            in_fade = gr.Slider(0.5, 1.5, value=1.0, label="Transition duration")
            btn = gr.Button("🚀 CREATE VIDEO", variant="primary")

        with gr.Column():
            out_video = gr.Video()
            out_status = gr.Markdown()

    btn.click(generate_luganda_video, [in_text, in_imgs, in_fade, in_time], [out_video, out_status])

if __name__ == "__main__":
    # Launch with queue enabled to handle 3MB+ uploads
    demo.queue().launch(server_name="0.0.0.0", server_port=7862)