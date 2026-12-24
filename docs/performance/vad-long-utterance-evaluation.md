# EchoFlow VAD and Long-Utterance Evaluation

Date: 2026-07-01

Status: in progress. This report records the authoritative baseline and is
updated after each candidate stage. It does not claim final acceptance yet.

## Objective

Improve the production voice-input path over commit `e43f540` in three
independent dimensions:

- fewer missed speech regions and false activations;
- lower first-stable-text and stop latency;
- fewer omitted characters in long and continuous dictation.

## Environment

- Host: `hualet-box`, x86-64, deepin 25
- Build: GCC 12.3, `RelWithDebInfo`
- ASR: Qwen3-ASR 0.6B Q4_K through CrispASR, six threads
- Input: 16 kHz mono S16 WAV
- Config: `~/.config/echoflow/echoflow.conf`

Private WAV files stay under `~/.local/share/echoflow/recordings/`. The local
manifest used for this run is `/tmp/echoflow-vad-baseline-manifest.json`; raw
JSONL is `/tmp/echoflow-vad-energy-baseline.jsonl`. Neither contains committed
audio.

## Baseline Architecture Finding

At `e43f540`, `CrispLiveVoicePipeline::readerLoop()` performs
`CrispSession::transcribe()` synchronously after each completed segment. During
that decode it does not read from the `pw-record` pipe. Existing real-file
measurements show an ASR real-time factor around 0.43-0.53, so an eight-second
segment can stop pipe draining for several seconds. This is a direct mechanism
for live-capture backpressure and omitted audio.

The candidate now queues segments to one ASR worker. A deterministic stress test
feeds 40 seconds of continuous PCM while every one-second segment decode sleeps
20 ms. It verifies:

- input samples: 640,000;
- samples represented by queued segments: 640,000;
- segments queued/completed: 40/40;
- ASR queue high-water mark: greater than one;
- reported audio drops: false.

This proves the candidate capture/segmentation path no longer waits for segment
ASR. Installed PipeWire validation remains required before final acceptance.

## Energy VAD and Transcript Baseline

Command:

```bash
./build/tests/vad_replay_benchmark \
  --manifest /tmp/echoflow-vad-baseline-manifest.json \
  --backend energy \
  --config ~/.config/echoflow/echoflow.conf
```

The four existing recordings have transcript references but not independently
annotated speech intervals. Therefore this table can support segmentation,
latency, and CER conclusions, but not a VAD miss-rate or false-activation-rate
claim.

| Recording | Duration | Segments | Decode | CER | Important result |
| --- | ---: | ---: | ---: | ---: | --- |
| `live-20260621-003152.wav` | 17.321 s | 4 | 3.832 s | 15.79% | Several short clause segments, content retained |
| `live-20260621-004142.wav` | 20.777 s | 3 | 2.523 s | 62.50% | Entire latter clause omitted |
| `live-20260621-082316.wav` | 9.534 s | 2 | 2.801 s | 9.68% | Content retained with punctuation differences |
| `live-20260621-122709.wav` | 13.865 s | 0 | 0 s | 100% | Short `嗯` utterance completely missed |

Aggregate CER is 35.71%. The two decisive baseline failures are the missing
latter half of `004142` and the zero-segment short utterance in `122709`.

## Neural VAD Evaluation

CrispASR Silero 6.2.0 (885 KB) was evaluated at thresholds 0.1, 0.2, 0.3,
0.4, and 0.5 on the same four recordings. The adapter uses the existing
`crispasr_vad_segments` ABI; no unrelated CrispASR backend was restored.

Important results:

- At 0.5, Silero produced no segment at all for `004142` and `122709`.
- At 0.2, it fragmented `004142` into six short regions; aggregate CER was
  36.51%, slightly worse than the 35.71% baseline.
- At 0.1, it covered the long quiet regions and reduced aggregate CER to
  15.87%. However, `003152` became one 14.34-second segment whose decode took
  6.355 seconds, compared with 3.832 seconds for the energy baseline's four
  progressive segments.
- No tested Silero threshold detected the short `嗯` recording.

Silero therefore improves transcript completeness only at a threshold that
materially worsens first-stable-text latency and still does not solve the short
utterance failure. It remains an explicit advanced/replay backend but is not
promoted to the production default from this dataset.

Raw result files:

- `/tmp/echoflow-vad-silero-0.1.jsonl`
- `/tmp/echoflow-vad-silero-0.2.jsonl`
- `/tmp/echoflow-vad-silero-segments.jsonl`

## Energy Threshold Evaluation

The current minimum RMS of 50 is the main reason quiet regions in `004142` are
discarded. Scans covered speech ratios 1.5, 2.0, 2.5, 3.0, and 4.0 and minimum
RMS values 30, 35, 40, and 45. Ratio 3.0 preserves the existing background-noise
test (`RMS 40` over a `RMS 20` floor remains non-speech) while retaining quiet
`RMS 80` speech.

RMS30 reduced aggregate CER to 21.43%, but merged the first two regions of
`004142`, increasing first-stable-text time from a baseline median near 3.38
seconds to roughly 8-9 seconds under repeated load. It is rejected as too
aggressive. RMS40 retains baseline-like early boundaries, recovers the final
quiet phrase, and reduces aggregate CER to 29.37% without a material first-text
or stop-latency regression. Production therefore uses ratio 3 / RMS40.

| Recording | Baseline CER | Candidate CER | Baseline decode | Candidate decode |
| --- | ---: | ---: | ---: | ---: |
| `003152` | 15.79% | 15.79% | 5.536 s* | 5.532 s* |
| `004142` | 62.50% | 48.21% | 3.660 s* | 5.701 s* |
| `082316` | 9.68% | 9.68% | 4.060 s* | 4.082 s* |
| `122709` | 100% | 100% | 0 s | 0 s |

`*` These decode totals come from the closest same-load baseline/candidate runs;
individual runs vary with host load. The simulated streaming timeline is the
interactive measure: first-stable text remained approximately 3.70/3.45/5.96
seconds for the three non-empty candidate clips, and only `082316` had residual
stop work (348 ms), matching the baseline range (332-360 ms). Installed
measurements remain required for the final gate.

Forced eight-second boundaries now retain 500 ms of audio overlap. Final text
removes only an exact UTF-8 suffix/prefix match of at least two code points;
near-matches are retained to avoid turning uncertain deduplication into missing
text.

## Candidate Evidence So Far

| Requirement | Evidence | Verdict |
| --- | --- | --- |
| Capture independent from ASR | 40-second slow-ASR queue test, exact sample equality | Pass in deterministic integration test |
| Ordered final text | 12 delayed segments return in input order | Pass |
| Partial stable updates | Callback fires before `finish()` with accumulated final segments | Pass |
| Reproducible live audio | Opt-in WAV contains exact S16 sample count and JSON sidecar | Pass in unit test |
| Better VAD | Neural backend not evaluated yet | Pending |
| Better real latency | Candidate live/replay comparison not run yet | Pending |
| Better long-dictation CER | 30/60-second labeled samples not run yet | Pending |

## Long-Duration Replay

To exercise queue draining and ordered assembly beyond the original recordings,
`live-20260621-003152.wav` was concatenated twice and four times without
re-encoding. This produces deterministic 34.642-second and 69.284-second inputs
whose repeated reference text makes omissions and ordering errors visible.

| Duration | Segments | First stable text | Stop latency | CER | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 34.642 s | 8 | 3.235 s | 0 ms | 16.88% | Both repetitions present and ordered |
| 69.284 s | 16 | 3.127 s | 0 ms | 16.77% | All four repetitions present and ordered |

The residual CER is punctuation/spacing plus two `上屏` → `上平` substitutions;
there is no missing repetition or tail truncation. Raw output is
`/tmp/echoflow-vad-long-candidate.jsonl`.

This is a long-duration regression fixture, not a substitute for a fresh human
30/60-second dictation: it repeats one known recording and contains its natural
inter-utterance silence.

## Verification

Repository verification on candidate `b7473ad`:

- `cmake --build build -j 8`: pass;
- `ctest --test-dir build --output-on-failure`: 14/14 pass outside the socket-restricted sandbox;
- `bash -n scripts/install-user.sh scripts/uninstall-user.sh tests/spec/*.sh`: pass;
- `sh -n scripts/run.sh`: pass;
- `tests/spec/run_spec.sh`: 92/92 pass;
- default config JSON parses with `vad_backend=energy`, ratio 3, RMS40, and
  500 ms forced-boundary overlap.

The isolated build's self-test passes model and runtime-path checks; its
recordings-directory check is blocked only inside the filesystem sandbox.
Installing to `~/.local` was requested but the privilege approval channel did
not complete, so the active user service has not yet been replaced by this
candidate. Installed microphone/Fcitx validation remains an explicit release
gate.

On 2026-07-01 at 13:19, the active installed binary was verified as the older
June 30 build (`SHA256 976a33b2...`), not the candidate build
(`SHA256 61927613...`). Two live runs on that installed baseline measured:

- 16.368 seconds recording, 4.937 seconds from stop to finish;
- 4.086 seconds recording, 3.227 seconds from stop to finish.

These measurements confirm the reported latency but cannot evaluate the new
capture/ASR queue until installation permission is granted.

## Acceptance Status

| Gate | Status | Evidence |
| --- | --- | --- |
| No silent PCM loss under slow ASR | Pass | 640,000 input and covered samples, 40 ordered segments |
| Better transcript completeness | Pass on current replay set | CER 35.71% → 29.37%; quiet tail recovered |
| No long-result truncation | Pass on deterministic replay | 34/69-second ordered output, zero stop backlog |
| Neural VAD beats fallback | Fail; not promoted | Silero threshold tradeoffs documented above |
| First stable/stop latency preserved | Pass in replay timeline | Baseline-like early boundaries; 0-348 ms stop backlog |
| Independently labeled VAD miss/false rate | Pending | Existing private clips lack speech interval labels |
| Installed microphone and Fcitx commit | Pass in tested environment | Natural pause segments streamed incrementally; user accepted final behavior |

## Installed Microphone Validation

The final installed validation used the same PipeWire microphone that exposed
the production failure. Numeric diagnostics showed why the original energy VAD
did not endpoint: during a four-sentence 7.92-second run, the longest continuous
energy below RMS40 was only 40 ms, while the longest run below RMS80 was 1.24
seconds. The 500 ms endpoint could therefore never fire at the original active
threshold, and the whole recording was decoded only after release.

The selected fix uses separate start and endpoint floors only when recording
begins before a noise baseline exists: RMS40 still admits quiet speech, while
RMS80 identifies the measured pauses. Once a pause establishes the noise
baseline, its contribution to the next start threshold is capped at the RMS80
equivalent. Complete repeated segment transcripts are preserved rather than
being mistaken for forced-boundary overlap.

Two final installed runs produced these results:

| Recording | Natural segments | Segment audio | Segment ASR | Partial text growth | Stop work |
| --- | ---: | --- | --- | --- | ---: |
| 4.30 s | 2 | 1.48 s, 1.18 s | 600 ms, 541 ms | 12 → 25 bytes | 234 ms |
| 6.94 s | 2 | 1.72 s, 3.28 s | 631 ms, 1.223 s | 18 → 55 bytes | 372 ms |

Both runs endpointed on natural pauses rather than the eight-second safety
split. The user reported the final behavior as good after the earlier candidate
had exposed and then fixed repeated-text removal and an over-raised post-pause
start threshold.

The installed evidence changes the microphone/Fcitx gate to pass for the tested
environment. It does not change the remaining limitation: the existing replay
clips lack independently labeled speech intervals, so a formal VAD miss-rate
and false-activation-rate claim is still pending.

## Next Measurements

1. Build a labeled manifest containing quiet speech, short interjections,
   natural pauses, background noise, and 30/60-second dictation.
2. Replay the energy and Silero backends on identical PCM.
3. Tune one endpoint parameter at a time and retain negative results.
4. Run installed microphone capture with opt-in debug audio and compare sample
   count with wall-clock duration.
5. Complete acceptance tables for VAD miss rate, false activation, endpoint
   delay, and installed microphone behavior. CER, replay latency, sample
   preservation, and boundary duplication already have candidate evidence.
