import pyaudiowpatch as pyaudio


def main():
    with pyaudio.PyAudio() as p:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)

        default_output_index = wasapi_info["defaultOutputDevice"]
        default_output = p.get_device_info_by_index(default_output_index)
        print("Default output device:")
        print(
            f"  index={default_output['index']} "
            f"name={default_output['name']!r} "
            f"rate={int(default_output['defaultSampleRate'])} "
            f"channels={default_output['maxOutputChannels']}"
        )

        print("\nWASAPI loopback devices:")
        for dev in p.get_loopback_device_info_generator():
            print(
                f"  index={dev['index']} "
                f"name={dev['name']!r} "
                f"rate={int(dev['defaultSampleRate'])} "
                f"channels={dev['maxInputChannels']}"
            )


if __name__ == "__main__":
    main()
