import wave

import numpy as np
import pyaudiowpatch as pyaudio

RECORD_SECONDS = 30
OUTPUT_FILE = "probe.wav"
CHUNK = 1024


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


def main():
    with pyaudio.PyAudio() as p:
        device = resolve_loopback_device(p)
        assert device["index"] == 10, (
            f"Expected loopback device index 10, resolved to {device['index']} "
            f"({device['name']!r}) instead. Refusing to proceed."
        )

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
        format_name = "paInt16" if sample_format == pyaudio.paInt16 else "paFloat32"

        print(
            f"Recording {RECORD_SECONDS}s from index={device['index']} "
            f"{device['name']!r} @ {rate}Hz, {channels}ch, format={format_name}"
        )

        frames = []
        num_chunks = int(rate / CHUNK * RECORD_SECONDS)
        for _ in range(num_chunks):
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)

        stream.stop_stream()
        stream.close()

        raw = b"".join(frames)

        with wave.open(OUTPUT_FILE, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(rate)
            wf.writeframes(raw)

        if sample_format == pyaudio.paInt16:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        else:
            samples = np.frombuffer(raw, dtype=np.float32).astype(np.float64)

        duration = len(samples) / channels / rate
        rms = np.sqrt(np.mean(samples ** 2))
        peak = np.max(np.abs(samples))
        zero_fraction = np.mean(samples == 0.0)

        print(f"Duration: {duration:.2f}s")
        print(f"RMS: {rms:.6f}")
        print(f"Peak absolute amplitude: {peak:.6f}")
        print(f"Fraction of samples exactly zero: {zero_fraction:.4%}")


if __name__ == "__main__":
    main()
