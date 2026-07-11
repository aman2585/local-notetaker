# Learnings

## 1. A clean benchmark that measured nothing
Ran 4 Whisper models against a 10s clip. Exit 0, tidy table, all four in
perfect agreement. Result: "take a chance and build something." Six words.

30s of conversational speech is ~75-90 words. Six words in 10s is ~36 wpm,
about a quarter of human speech rate. The clip was a cold-open montage:
one pull-quote over music.

Every surface signal said success. The tell was a domain prior about what
the output *should* weigh, not anything in the logs.
Re-ran on 30s of real dialogue: 90 words, RTFs roughly doubled.

## 2. RTF measured under conditions that will never occur
Benchmark ran with cpu_threads=0 -- all cores, nothing competing.
The tool's actual job is transcribing a Zoom call *while Zoom is running*.
medium.en at RTF 0.85 is under 1.0 only in a world where the meeting
isn't happening. Benchmark conditions were the inverse of deployment.

## 3. Whisper hallucinates fluent text into silence
Near-silent input yields "Thanks for watching!" -- YouTube training-data
residue. Confident, well-formed, undetectable by any check that looks at
exit codes, output length, or well-formedness. Only a human comparing
against ground truth catches it.

## 4. .gitignore silently swallowed the most valuable file
Wrote LEARNINGS.md into notes/, which is gitignored because it holds
meeting transcripts. `git add .` reported success. The file was never
tracked. Same failure shape as the rest of this list: the tool said yes.

## 5. RTF is not a fixed number -- it swings 3x with system load
Same model, same machine, same script:
  - 8.5-min run, nothing else active:      RTF 0.21
  - earlier run while fighting a browser:  RTF 0.68
A single RTF measurement is nearly meaningless without stating what else
was running. The tool's real job is transcribing *while* a call runs, so
the contended number is the honest one -- not the idle benchmark.

## 6. The silence hallucination survived into dual-track
The [You] mic track was silent between my actual sentences. Whisper filled
each silent gap with a bare "you" -- a known silence artifact -- roughly
every 30s. condition_on_previous_text=False prevented the *spiral* (they
never cascaded) but did nothing about *isolated* hallucination on silence.
Fix belongs upstream of Whisper: gate each chunk on RMS and skip
transcription entirely when it's below a speech threshold. The model should
never see the silence in the first place.
Same signature as every failure in this project: exit 0, clean output,
plausible text, wrong. Only ground truth catches it.

## 7. Fixing silence-hallucination changed the real transcript too -- for better and worse
RMS-gating (0.008) removed all 6 phantom "you" lines AND made my real speech
more coherent: handed to Whisper as one contiguous run instead of silence-split
fragments, it transcribed cleaner. But one residual hallucination survived on
the [Them] track ("Lifting." on a quiet podcast beat) -- gating reduces the
problem, doesn't eliminate it. A fix with a real tradeoff and a known limit,
not a clean victory.
