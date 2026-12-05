# Results summary

Raw eval logs are in `raw/`. The main README has the full write-up; this file is the short version with a file index.

## Headline (text modality, 8 scenarios x 10 runs, exact checks, no LLM judge)

| Version | Pass rate | Notes |
| --- | --- | --- |
| Original bot | 50/80 with the reply check (60/80 as first reported) | Hindi replies after a tool call came out in English: 0/10 on hi_confirm, hi_reschedule, hi_opt_out |
| Current bot (fixed templates after tool calls) | 80/80 | Logs: `raw/v4-*.out` |

Audio mode (synthetic caller through real Whisper, 5 runs per scenario): 9/10. Log: `raw/audio.out`.
Negative control (checks that must fail): `raw/negative.out`.

## File index (`raw/`)

| File | What it is |
| --- | --- |
| `rep10-v1.out`, `rep10-v2.out` | Sweeps of the original bot and the v2 prompt attempt |
| `rep10-v3-*.out` | v3 prompt attempt, four scenarios that were re-run |
| `v4-*.out` | Final sweep of the current bot, one file per scenario |
| `audio.out`, `audio-v4.out`, `audio-manual.out` | Audio-mode runs |
| `negative.out` | Negative-control run |
| `bot-v2-prompt.py.txt` | The v2 system prompt, kept for the record |

`latency_bench.py` stays in this folder because it is a script, not a log.
