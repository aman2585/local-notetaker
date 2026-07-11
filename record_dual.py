import argparse
import datetime
import os
import tempfile
import threading
import time
import wave

import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel

CHUNK = 1024
NOTES_DIR = "notes"

# Whisper hallucinates fluent text ("you", "Thanks for watching!") into
# near-silent audio. Windows below this RMS never reach the model.
SPEECH_RMS_THRESHOLD = 0.008
SILENCE_WINDOW_SECONDS = 0.5
SPEECH_PAD_SECONDS = 0.3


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


def resolve_mic_device(p):
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    return p.get_device_info_by_index(wasapi_info["defaultInputDevice"])


def open_stream(p, device, sample_format):
    return p.open(
        format=sample_format,
        channels=device["maxInputChannels"],
        rate=int(device["defaultSampleRate"]),
        input=True,
        input_device_index=device["index"],
        frames_per_buffer=CHUNK,
    )


class Recorder:
    """Records one input device to its own WAV file on its own thread.

    Each track keeps its own stream and its own clock; nothing here ever
    combines samples from the two devices.
    """

    def __init__(self, p, device, wav_path, label):
        self.device = device
        self.wav_path = wav_path
        self.label = label
        self.stop_event = threading.Event()
        self.error = None

        sample_format = pyaudio.paInt16
        sample_width = 2
        try:
            self.stream = open_stream(p, device, sample_format)
        except OSError as e:
            print(f"[{label}] paInt16 rejected by WASAPI ({e}); falling back to paFloat32.")
            sample_format = pyaudio.paFloat32
            sample_width = 4
            self.stream = open_stream(p, device, sample_format)

        self.channels = device["maxInputChannels"]
        self.rate = int(device["defaultSampleRate"])

        self.wf = wave.open(wav_path, "wb")
        self.wf.setnchannels(self.channels)
        self.wf.setsampwidth(sample_width)
        self.wf.setframerate(self.rate)

        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        try:
            while not self.stop_event.is_set():
                data = self.stream.read(CHUNK, exception_on_overflow=False)
                self.wf.writeframes(data)
        except Exception as e:
            self.error = e

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.stream.stop_stream()
        self.stream.close()
        self.wf.close()


def format_timestamp(seconds):
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def load_wav(wav_path):
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    mono = samples.reshape(-1, channels).mean(axis=1)
    return raw, mono, rate, channels, sampwidth


def detect_speech_runs(mono, rate):
    """Return (start_frame, end_frame) ranges where windowed RMS clears the
    speech threshold, padded a bit so word edges at the boundary survive."""
    window_len = max(1, int(SILENCE_WINDOW_SECONDS * rate))
    pad_frames = int(SPEECH_PAD_SECONDS * rate)
    num_windows = len(mono) // window_len

    is_speech = [
        np.sqrt(np.mean(mono[i * window_len:(i + 1) * window_len] ** 2)) >= SPEECH_RMS_THRESHOLD
        for i in range(num_windows)
    ]

    runs = []
    run_start = None
    for i, speech in enumerate(is_speech):
        if speech and run_start is None:
            run_start = i
        elif not speech and run_start is not None:
            runs.append((run_start * window_len, i * window_len))
            run_start = None
    if run_start is not None:
        runs.append((run_start * window_len, num_windows * window_len))

    padded = [
        (max(0, start - pad_frames), min(len(mono), end + pad_frames))
        for start, end in runs
    ]

    merged = []
    for start, end in padded:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    return merged


def transcribe_track(model, wav_path, label):
    raw, mono, rate, channels, sampwidth = load_wav(wav_path)
    duration = len(mono) / rate
    frame_size = channels * sampwidth
    runs = detect_speech_runs(mono, rate)

    entries = []
    start_time = time.perf_counter()
    for run_index, (start_frame, end_frame) in enumerate(runs):
        run_wav = os.path.join(tempfile.gettempdir(), f"_gate_{label}_{run_index}.wav")
        with wave.open(run_wav, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sampwidth)
            wf.setframerate(rate)
            wf.writeframes(raw[start_frame * frame_size:end_frame * frame_size])

        run_offset = start_frame / rate
        segments, _info = model.transcribe(run_wav, condition_on_previous_text=False)
        entries.extend(
            (run_offset + segment.start, label, segment.text.strip())
            for segment in segments
        )
        os.remove(run_wav)

    elapsed = time.perf_counter() - start_time
    rtf = elapsed / duration if duration > 0 else float("nan")
    print(
        f"[{label}] duration={duration:.2f}s speech_runs={len(runs)} "
        f"transcribe={elapsed:.2f}s RTF={rtf:.4f}"
    )
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--keep-wav",
        action="store_true",
        help="Retain the recorded WAVs instead of deleting them after transcription.",
    )
    args = parser.parse_args()

    os.makedirs(NOTES_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    them_wav = os.path.join(tempfile.gettempdir(), f"notetaker_them_{timestamp}.wav")
    you_wav = os.path.join(tempfile.gettempdir(), f"notetaker_you_{timestamp}.wav")

    with pyaudio.PyAudio() as p:
        loopback_device = resolve_loopback_device(p)
        mic_device = resolve_mic_device(p)

        them = Recorder(p, loopback_device, them_wav, "Them")
        you = Recorder(p, mic_device, you_wav, "You")

        print(
            f"[Them] index={loopback_device['index']} {loopback_device['name']!r} "
            f"@ {them.rate}Hz {them.channels}ch\n"
            f"[You]  index={mic_device['index']} {mic_device['name']!r} "
            f"@ {you.rate}Hz {you.channels}ch\n"
            "Press Ctrl+C to stop."
        )

        them.start()
        you.start()

        try:
            while True:
                time.sleep(0.2)
                if them.error:
                    raise them.error
                if you.error:
                    raise you.error
        except KeyboardInterrupt:
            print("\nStopping recording...")
        finally:
            them.stop()
            you.stop()

    model = WhisperModel(
        "small.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
    )

    them_entries = transcribe_track(model, them_wav, "Them")
    you_entries = transcribe_track(model, you_wav, "You")

    merged = sorted(them_entries + you_entries, key=lambda entry: entry[0])

    transcript_path = os.path.join(NOTES_DIR, f"transcript_dual_{timestamp}.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        for seconds, label, text in merged:
            f.write(f"[{format_timestamp(seconds)}] [{label}] {text}\n")

    print(f"Transcript written to {transcript_path}")

    if args.keep_wav:
        print(f"WAVs kept at {them_wav} and {you_wav}")
    else:
        os.remove(them_wav)
        os.remove(you_wav)


if __name__ == "__main__":
    main()
