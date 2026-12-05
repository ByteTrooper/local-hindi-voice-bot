# Local English/Hindi appointment-reminder voice bot (Pipecat)

A fully local Pipecat bot with no API keys and no spend. A fictional clinic calls a patient to remind them of a Thursday 10 AM appointment, starts in English, switches to Hindi when the caller does, and has three tools: `confirm_appointment`, `reschedule_appointment(day)` and `opt_out`.

Design choice: the spoken confirmation after a tool call is a fixed EN/HI template, not a second LLM generation (see "Fixing the Hindi reply after a tool call"). The LLM still chooses the tool, its arguments, and every non-tool reply.

## What this demonstrates

- A cascaded STT -> LLM -> TTS voice pipeline on Pipecat that runs entirely on a CPU laptop, no API keys.
- Tool calling with a small local model, measured with a repeatable scripted eval (exact checks, no LLM judge), including a failure found, root-caused and fixed (Hindi replies after tool calls).
- Honest reporting: before/after tables, negative controls, and a limitations section.

## Architecture

```
caller audio -> faster-whisper (STT) -> Qwen2.5-3B via llama-server (LLM, tools)
                                            |-- tool call -> fixed EN/HI template reply
                                            `-- text reply -> script router
                                                   |-- Devanagari -> Piper (hi) \
                                                   `-- otherwise  -> Kokoro (en) -> caller audio
```

| Stage | Component |
| --- | --- |
| STT | faster-whisper `small`, int8, language auto-detect |
| LLM | Qwen2.5-3B-Instruct Q4_K_M via llama.cpp `llama-server` (OpenAI-compatible, `--jinja` for tool calls) |
| TTS (English) | Kokoro-82M, voice `af_heart` (torch `kokoro` package) |
| TTS (Hindi) | Piper `hi_IN-priyamvada-medium` |

`bot.py` routes each sentence by script: Devanagari goes to Piper, everything else to Kokoro. The LLM picks the language by picking the script.

Hardware used for all numbers: i5-1135G7, 8 threads, 31 GB RAM, no GPU, a normal desktop session running alongside (load average 5-9), Linux.

## Run from scratch

```sh
uv venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0+cpu"
uv pip install -r requirements.txt
# downloads (sizes below) into models/ and bin/
./start.sh --transport webrtc        # starts llama-server, then the bot; stops both on exit
```

`HF_HUB_OFFLINE=1` is set by the scripts, so Kokoro uses only the already-cached `hexgrad/Kokoro-82M` files.

## Downloads

| File | Size | Source |
| --- | --- | --- |
| llama-b12929-bin-ubuntu-x64.tar.gz (CPU) | 23.7 MB | github.com/ggml-org/llama.cpp/releases/download/b12929/ (sha256 verified against the release digest) |
| qwen2.5-3b-instruct-q4_k_m.gguf | 2.10 GB | huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF (sha256 verified against HF LFS oid) |
| hi_IN-priyamvada-medium.onnx (+ .json) | 63.5 MB | huggingface.co/rhasspy/piper-voices (sha256 aa63bcf2... matches LFS oid) |
| faster-whisper-small, Kokoro-82M | already cached | Hugging Face hub |

A Gemma 3 4B Q4_K_M (2.49 GB) was also downloaded and tried first; see Findings.

## Evals (`pipecat eval`)

Text-modality scripted scenarios against the real LLM, exact checks only (tool name and args, and reply script via regex: Devanagari present = Hindi, absent = English). No LLM judge is used in the pass/fail numbers. 8 scenarios x 10 runs, each run a fresh bot process.

```sh
evals/run.sh -r 10 -n my-run                   # the sweep (about 35 min on this CPU)
MANIFEST=$PWD/evals/manifest_negative.yaml evals/run.sh -n negative   # must fail
```

### Results

Same 8 scenarios, 10 runs each, text modality. "Before" is the original bot (free-form reply after the tool, 80 runs); "after" is the current bot (80 runs, `results/raw/v4-*.out`). No check was weakened: the scenario file is unchanged since the v3 sweep (its `hi_opt_out` reply check is the one added then).

| Scenario | Before | After |
| --- | --- | --- |
| en_confirm | 10/10 | 10/10 |
| en_reschedule (args `day: Monday`) | 10/10 | 10/10 |
| en_opt_out | 10/10 | 10/10 |
| hi_confirm (Hindi in, tool, Hindi reply) | 0/10 | 10/10 |
| hi_reschedule (`day: Monday`, Hindi reply) | 0/10 | 10/10 |
| hi_opt_out (tool + Hindi reply check) | 0/10 (10/10 tool-only, before the reply check existed) | 10/10 |
| switch_to_hindi | 10/10 | 10/10 |
| switch_back_to_english | 10/10 | 10/10 |
| **Total** | **50/80 with the reply check** (60/80 as first reported) | **80/80** |

Every Hindi utterance always produced the correct tool call and args; the whole failure was the language of the reply after the tool result.

Negative control (`evals/scenarios/scripted/negative_control.yaml`): expecting `reschedule_appointment` after "Yes, I will be there" and expecting Devanagari in the English greeting both fail as they must (0/2, from the first sweep; not re-run).

### Fixing the Hindi reply after a tool call

Root cause (reproduced with a direct request, 4/4 English): after a tool result, Qwen2.5-3B answers in English whatever the caller spoke; the English tool-result JSON and the English system prompt dominate.

Measured, in order:

1. Per-turn language tracking plus a final-turn instruction in the user position. A probe (4 runs each) with a trailing user message "tell the patient in one short Hindi sentence, in Devanagari" fixed the script (4/4 Devanagari), but the content was often wrong ("the plan to come is fine", "may you be blessed"). A `reply_language` hint inside the tool result also fixed the script but gave worse Hindi. Script right, meaning unreliable: not adopted.
2. Deterministic templates (adopted). After a successful tool call the bot detects the script of the caller's latest transcript (Devanagari = Hindi, else English), and speaks a fixed localized sentence built from the tool args (`CONFIRMATIONS` in `bot.py`, weekdays mapped to Hindi names). The tool handler does `run_llm=False` and emits the sentence as an LLM-style text reply, so the context, TTS and the evals see a normal assistant turn. 80/80 above.
3. Chat-template inspection for tool-role formatting: not needed.

What the template trades off:
- Less flexible: the confirmation cannot acknowledge anything extra the caller said, and the wording is identical every time.
- Hindi quality of the sentences is mine, not the model's (reviewed by no native speaker); a 3B model's free Hindi was worse.
- Language is decided from the caller's script, so romanised Hindi ("haan, main aaunga") gets the English template; a Whisper-detected language would be better. Mixed-script turns follow whatever contains any Devanagari.
- Adding a tool means adding a template.
- Upside: no second LLM call, so tool turns are faster and cannot drift. In the eval logs the time from the caller turn to the final reply was a median 7.6 s for `hi_confirm` against 13.6-15.4 s before, but these ran at different machine loads (load 1-9), so treat it as indicative only; `en_confirm` is 3.1 s median, `hi_reschedule` 11.7 s (mostly Hindi tool-call generation).
- The system prompt still says "After a tool returns, tell the caller in one sentence"; it is now unused and left as is to avoid disturbing the greeting behaviour I did not re-tune.
- A bigger model (7-8B) would probably answer in the right language after a tool result without templates, at higher latency; not tried (no new downloads).

Earlier prompt-only attempts, for the record (all with checks unchanged, all worse and reverted):
- v2 (explicit "that sentence must be Hindi in Devanagari"): 3/80 overall; garbled Devanagari even for English calls.
- v3 (shorter reminder): hi_confirm 0/10, hi_reschedule 0/10, hi_opt_out 0/10, switch_back_to_english 8/10. The v2 prompt is kept in `results/raw/bot-v2-prompt.py.txt`.

### Audio-mode test (STT and TTS in the loop)

The simulated caller is synthesized with the same Kokoro/Piper voices (`evals/factories.py`); the bot's real Whisper transcribes it. Run with `MANIFEST=$PWD/evals/manifest_audio.yaml evals/run.sh -r 5 -n audio`. Result with the current bot: 9/10 (English 4/5, Hindi 5/5; Hindi is checked for a Devanagari reply on the TTS text). The one failure: Whisper transcribed correctly, but a second spurious speech start from the synthetic caller's tail and no tool call within 60 s; not investigated further. Caller audio is synthetic TTS, not real speech or phone audio. Only 5 runs per scenario.

`pipecat eval suite` audio mode used to crash with "harness worker exited 1". Two causes, both fixed here, neither in Pipecat:
1. `factories` was not importable in the worker (`ModuleNotFoundError`); `evals/run.sh` now sets `PYTHONPATH`.
2. The real reason the error looked unrelated: the torch `kokoro` package calls `logger.remove()` on import, which deletes every loguru sink in the process. The bot imports it lazily inside the TTS constructor, i.e. after the harness added its debug-capture sink, so on exit the harness's `logger.remove(sink_id)` raised `ValueError: There is no existing handler` and masked the first exception. `bot.py` now no-ops `logger.remove` during that import. (Pipecat's `capture_pipeline_logs` could also guard that `remove`; I did not touch the clone.) Repro: any run with `-d` (debug), which `run.sh` passes, plus a factory that imports kokoro late.

### Latency and memory (this CPU, shared with a desktop)

| Stage | Measured |
| --- | --- |
| Whisper small int8, 2-3 s utterance | median 3.7 s (max 4.2 s) |
| Whisper base int8 | median 1.2 s but Hindi came out as Latin/Urdu script in my samples, unusable |
| Whisper large-v3 int8 | about 22 s per utterance, unusable |
| LLM time to first token, warm (210 turns) | median 0.77 s, p90 1.57 s; cold first greeting up to about 7 s |
| Kokoro English, first audio | 1.1-1.6 s |
| Piper Hindi, first audio | 0.2 s |
| Bot process RSS | about 7.6 GB (torch, Kokoro, Whisper, Piper) |
| llama-server RSS | about 3.5 GB |

A tool-using turn used to run the LLM twice (call, then spoken reply); now it runs once and the confirmation is a template, so an audio turn is roughly 3.7 s STT + 0.8 s LLM + 0.2-1.6 s TTS, about 5-6 s from end of speech to first audio (estimated from the stage numbers, not re-measured end to end). Too slow for natural conversation; fine for a demo.

## Findings

- Gemma 3 4B (the preferred model) does not call tools through llama.cpp: it answered in prose ("please confirm_appointment") in 0 of 5 probes (3 of them needed a tool), and its Hindi was no better. Qwen2.5-3B emits native tool calls, so I used it.
- Qwen2.5-3B in Hindi: correct tool and args, but a free-form follow-up sentence reverts to English (fixed with templates, above). Hindi text quality was not otherwise assessed by a Hindi speaker.
- Kokoro's Hindi voices are not in the cached Kokoro-82M snapshot, so Piper provides Hindi. misaki's English G2P wants a spaCy model download, so English uses the espeak G2P instead (slightly lower quality).

## Limitations

CPU-only latency, English/Hindi only, one scenario family, 10 runs per scenario (a 95% interval on 10/10 is still roughly 70-100%), regex script detection checks language, not fluency or correctness of the Hindi, no judge-LLM pass was run, audio only 5 runs per scenario, synthetic caller audio, post-tool replies are fixed templates, romanised Hindi gets the English confirmation, no eval covers Hindi tool turn followed by an English tool turn (the code takes the latest user message, untested end to end).

## License

MIT, see LICENSE.
