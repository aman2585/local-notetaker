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
