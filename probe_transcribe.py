import time
import wave

from faster_whisper import WhisperModel

AUDIO_FILE = "probe.wav"
MODELS = ["tiny.en", "base.en", "small.en", "medium.en"]


def get_audio_duration(path):
    with wave.open(path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / rate


def transcribe(model, audio_file):
    segments, _info = model.transcribe(
        audio_file,
        condition_on_previous_text=False,
    )
    return "".join(segment.text for segment in segments)


def benchmark(model_name, audio_file, duration):
    print(f"\n=== {model_name} ===")

    load_start = time.perf_counter()
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    load_time = time.perf_counter() - load_start
    print(f"Load time: {load_time:.2f}s")

    # First run pays for download / disk warm-up; discarded.
    transcribe(model, audio_file)

    transcribe_start = time.perf_counter()
    text = transcribe(model, audio_file)
    transcribe_time = time.perf_counter() - transcribe_start
    rtf = transcribe_time / duration

    word_count = len(text.split())

    print(f"Transcribe time (2nd run): {transcribe_time:.2f}s")
    print(f"RTF: {rtf:.4f}")
    print(f"Word count: {word_count}")
    print(f"Transcript:\n{text.strip()}")


def main():
    duration = get_audio_duration(AUDIO_FILE)
    print(f"Audio duration: {duration:.2f}s")

    for model_name in MODELS:
        benchmark(model_name, AUDIO_FILE, duration)


if __name__ == "__main__":
    main()
