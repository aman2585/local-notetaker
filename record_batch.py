import argparse
import datetime
import os
import tempfile
import time
import wave

import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel

CHUNK = 1024
NOTES_DIR = "notes"


def resolve_loopback_device(p):
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_output = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

    if default_output["isLoopbackDevice"]:
        return default_output

    target_name = f"{default_output['name']} [Loopback]"
    for loopback in p.get_loopback_device_info_generator():
        if loopback["name"] == target_name:
            return loopback

    raise RuntimeError(
        f"Could not find a loopback device matching default output "
        f"{default_output['name']!r}"
    )


def open_stream(p, device, sample_format):
    return p.open(
        format=sample_format,
        channels=device["maxInputChannels"],
        rate=int(device["defaultSampleRate"]),
        input=True,
        input_device_index=device["index"],
        frames_per_buffer=CHUNK,
    )


def record_to_wav(wav_path):
    with pyaudio.PyAudio() as p:
        device = resolve_loopback_device(p)

        sample_format = pyaudio.paInt16
        sample_width = 2
        try:
            stream = open_stream(p, device, sample_format)
        except OSError as e:
            print(f"paInt16 rejected by WASAPI ({e}); falling back to paFloat32.")
            sample_format = pyaudio.paFloat32
            sample_width = 4
            stream = open_stream(p, device, sample_format)

        channels = device["maxInputChannels"]
        rate = int(device["defaultSampleRate"])

        print(
            f"Recording from index={device['index']} {device['name']!r} "
            f"@ {rate}Hz, {channels}ch. Press Ctrl+C to stop."
        )

        wf = wave.open(wav_path, "wb")
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)

        try:
            while True:
                data = stream.read(CHUNK, exception_on_overflow=False)
                wf.writeframes(data)
        except KeyboardInterrupt:
            print("\nStopping recording...")
        finally:
            stream.stop_stream()
            stream.close()
            wf.close()


def get_audio_duration(path):
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def format_timestamp(seconds):
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def transcribe(wav_path):
    model = WhisperModel(
        "small.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
    )
    segments, _info = model.transcribe(wav_path, condition_on_previous_text=False)

    lines = []
    for segment in segments:
        lines.append(f"[{format_timestamp(segment.start)}] {segment.text.strip()}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--keep-wav",
        action="store_true",
        help="Retain the recorded WAV instead of deleting it after transcription.",
    )
    args = parser.parse_args()

    os.makedirs(NOTES_DIR, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = os.path.join(tempfile.gettempdir(), f"notetaker_{timestamp}.wav")

    record_to_wav(wav_path)

    duration = get_audio_duration(wav_path)
    print(f"Recorded {duration:.2f}s of audio.")

    transcribe_start = time.perf_counter()
    lines = transcribe(wav_path)
    transcribe_time = time.perf_counter() - transcribe_start
    rtf = transcribe_time / duration if duration > 0 else float("nan")

    transcript_path = os.path.join(NOTES_DIR, f"transcript_{timestamp}.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Transcript written to {transcript_path}")
    print(f"Transcribe time: {transcribe_time:.2f}s")
    print(f"RTF: {rtf:.4f}")

    if args.keep_wav:
        print(f"WAV kept at {wav_path}")
    else:
        os.remove(wav_path)


if __name__ == "__main__":
    main()
