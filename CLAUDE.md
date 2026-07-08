# Local AI Notetaker

Offline meeting transcription on Windows 11. Captures WASAPI loopback (system audio)
plus microphone, transcribes with faster-whisper, summarizes via local Ollama.
No audio or text ever leaves this machine.

Built in phases. Aman drives; each phase ends at a gate he verifies by hand.

## Working agreement

- **One phase at a time.** Never implement a later phase because it seems obvious.
  Stop at the gate and say so.
- **Never declare a gate passed.** Only Aman can pass a gate. Report what you
  observed; do not conclude the phase succeeded.
- **Claude Code cannot hear audio.** A script that exits 0 and writes a non-empty
  WAV has proved nothing. Silence is the default failure mode of this entire project.
  Where useful, compute an RMS value as a *proxy* signal -- but say plainly that a
  human still has to listen.
- Commit at every passed gate. Tag the commit `phase-N`.
- Propose a plan before non-trivial changes. Ask rather than assume.

## Environment

- Python 3.14 (standard build, not free-threaded) in `.venv`, already created
- Activate with `.\.venv\Scripts\Activate.ps1`
- Installed: PyAudioWPatch, faster-whisper, numpy, scipy, requests
- PyAudioWPatch is Windows-only.

## Phases

1. Capture system audio via WASAPI loopback. Gate: Aman hears the audio in a WAV.
2. Transcribe with faster-whisper. Gate: text is correct, RTF measured.
3. Batch notetaker: record to WAV, transcribe after. Gate: coherent transcript.
4. Streaming: queue, chunking, VAD.
5. Second stream for the mic -> free speaker labels.
6. Summarize with local Ollama.
7. Polish: hotkey, tray icon, live view.

## Known traps -- do not rediscover these

**Whisper hallucinates on silence.** Near-silent audio produces "Thanks for watching!"
and similar YouTube-training-data artifacts. Gate chunks on RMS before transcribing.

**`condition_on_previous_text=True` (the default) causes a repetition death spiral.**
One bad transcription becomes context for the next. Always set it to `False`.

**Ollama's default `num_ctx` is 4096 and it truncates silently.** It does not error.
A one-hour meeting is ~12,000 tokens, so the summary would silently cover only the
last third. Always pass `"options": {"num_ctx": 16384}`.

**The PyAudio callback runs on a real-time audio thread.** It may do exactly one
thing: `queue.put(in_data)`. No numpy, no resampling, no printing. Anything else
causes dropouts.

**Chunk on pauses, not on a clock.** Fixed-interval cuts slice words in half.
Flush on ~0.7s of low RMS, with a hard cutoff at ~25s.

**Do not mix the mic and loopback streams into one signal.** Independent hardware
clocks drift apart over an hour. Keep them separate, transcribe separately, tag
each line `[You]` / `[Them]`.

## Verification

`fixture.wav` (once it exists) is the regression fixture. Any change to chunking,
VAD, or model config must be re-run against it and the transcript diffed.

Do not report an improvement without a number.

## Resource constraints (CPU-only laptop)

- Always pass `cpu_threads=4` to WhisperModel. Never leave it at the default 0,
  which grabs every core and starves the meeting Aman is actually in.
- Delete each WAV once its transcript is written. Audio is 640 MB/hour.
- Prefer batch transcription over streaming when both would work.
