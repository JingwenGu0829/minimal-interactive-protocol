# A Minimal Harness for Interactive Voice Agents Built from Any Model API

DSC 180A Quarter 1 Project, UC San Diego. **Status: final for Quarter 1.**

A voice agent should stop when interrupted, remember only what the user heard, and keep
working while it talks. This project asks how little has to be built around an ordinary
chat model, served behind any HTTP API, to get that behavior. That surrounding code is
the *harness*. A part counts as necessary only if removing it causes a failure that can
be measured.

The harness has two layers:

1. **Four rules between components** (session, cancel, run identity, playback progress),
   enforced by one coordinator that treats every model as an HTTP endpoint.
2. **Two settings that face the chat model** once speech is a tool call: every inference
   must be a tool call, and an interrupted speech is recorded as only what was heard.

![The coordinator owns all conversation state; every model is an HTTP endpoint.](docs/architecture.png)

All speech in this project is simulated: text "plays" at a fixed rate per character. No
speech recognition, synthesis, or turn-detection model is run.

## Quick start

Requires Python 3.11 or newer (tested on 3.11 and 3.14). No GPU, API key, or network
connection is needed for the tests, once the dependencies are installed.

With [uv](https://docs.astral.sh/uv/), which also installs a suitable Python:

```bash
uv sync
uv run python run.py test
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py test
```

`uv.lock` and `requirements.txt` pin the same versions.

`python run.py test` takes a few seconds. It runs the unit tests and then the ablation on
the small test dialog, and writes its results to `outputs/test/`.

## The four primitives

| Primitive | What it guarantees |
| --- | --- |
| `session` | Conversation context survives across replies. |
| `cancel` | In-progress generation, synthesis, and playback can be stopped. |
| `run_identity` | Every event names the reply it belongs to, so late events can be rejected. |
| `playback_progress` | The player reports what was actually played, so history records what was heard. |

## Results in simulation

`python run.py ablation` removes one primitive at a time from a three-turn scripted
dialog in which the user interrupts the second reply:

| Removed primitive | Stop latency (ms) | Stale audio (ms) | Unheard chars in history | Prior messages in next request | Next reply delay (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 150 | 0 | 0 | 4 | 650 |
| `cancel` | 3000 | 0 | 0 | 4 | 2700 |
| `run_identity` | 425 | 200 | 0 | 4 | 650 |
| `playback_progress` | 150 | 0 | 57 | 4 | 650 |
| `session` | 150 | 0 | 0 | 0 | 650 |

**These numbers come from a simulation with assumed timings, not from real models or
speech.** They show that the protocol logic behaves as intended and that each removal
causes a different failure. `test/test_ablation.py` checks each value against numbers
worked out by hand.

`python run.py probe` tests the same session code on a real chat model, with speech still
simulated. The user interrupts a reply after two seconds and asks what the agent last
said. These are the counts from 10 trials per condition on one hosted chat model:

| Removed primitive | Quoted a fully played sentence | Quoted a sentence not fully played | Quoted no sentence from the reply |
| --- | ---: | ---: | ---: |
| none | 8 | 0 | 2 |
| `playback_progress` | 0 | 10 | 0 |
| `session` | 0 | 0 | 10 |

In the 2 trials in the first row, no sentence had fully played, so the model said it had
said nothing, even though the user had heard part of a sentence. In 7 trials in the last
row, the model invented a sentence it never said. The same probe on two self-hosted models is under
[Results on self-hosted models](#results-on-self-hosted-models).

## Speech as a tool

Setting `"speech_as_tool": true` changes how the model speaks: instead of writing text
that is always read aloud, it calls a `speak` tool. The four primitives stay the same,
but they now act on a tool call:

- An interruption closes the `speak` call. The model is not asked first.
- The call keeps the full text the model wrote. Its result says what happened:
  `{"status": "completed"}`, or `{"status": "interrupted", "heard_prefix": "..."}`.
- Other tools are not cancelled by an interruption. Their results are addressed by
  call id, so a result that arrives after the user cut in still lands in the history.
- A result that arrives while the agent is speaking waits until the speech ends.

Two toy tools exercise this: `get_weather` (slow, 2.5 s) and `multiply` (instant).
`python run.py tools` repeats the ablation on a dialog where the user interrupts while
the weather lookup is still running:

| Removed primitive | Stop latency (ms) | Stale audio (ms) | Unheard chars in history | Prior messages in next request | Next reply delay (ms) | Tool results in next request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 150 | 0 | 0 | 7 | 650 | 1 |
| `cancel` | 2350 | 0 | 0 | 7 | 2050 | 1 |
| `run_identity` | 400 | 200 | 0 | 7 | 650 | 1 |
| `playback_progress` | 150 | 0 | 44 | 7 | 650 | 1 |
| `session` | 150 | 0 | 0 | 0 | 650 | 0 |

As above, these are simulated timings. Each removal still causes its own failure, and
the weather result survives the interruption in every row that keeps the session.
`test/test_tools.py` checks the values by hand.

One simplification: the model is called again within a turn only when it used a tool
other than `speak`. A turn that only speaks ends when the speech ends.

## Results on self-hosted models

Two open models were served with SGLang 1.0.0 on two NVIDIA H100 GPUs: Qwen2.5-7B-Instruct
and Qwen2.5-72B-Instruct-AWQ (4-bit, split across both GPUs). Temperature 0.7, at most 400
new tokens, simulated speech at 20 ms per character. Every trial is stored in `results/`.

**Text-mode memory probe** (`python run.py probe`, 30 trials per condition). With all
primitives the models quoted a fully played sentence in 30 and 29 of 30 trials. Without
session, neither could quote anything in any trial. Without playback progress the failure
was different from the hosted model's: these servers write a whole reply in well under a
second, so all of it had been sent to the player before the user spoke, the coordinator
had already counted the reply as finished, and the interruption did not stop it in 60 of
60 trials. Playback progress keeps the history truthful and also keeps a reply stoppable
until its audio has actually played.

**Compliance** (`python run.py toolprobe`, 11 prompts, 10 trials each). A turn is compliant
if the model spoke only through `speak` and, where a tool was needed, called it and said
the correct answer aloud.

| Model | Setting | No tool (60) | Weather (30) | Multiply (20) | All (110) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | Plain text allowed | 9 | 0 | 0 | 9 |
| Qwen2.5-7B | Tool call required | 60 | 30 | 12 | 102 |
| Qwen2.5-72B (4-bit) | Plain text allowed | 25 | 0 | 0 | 25 |
| Qwen2.5-72B (4-bit) | Tool call required | 60 | 30 | 19 | 109 |

Both models called the needed tool in every plain-text-allowed turn, then wrote the answer
as plain text, which the user never hears. `"tool_choice": "required"` fixes most of this.

**Tool-mode memory probe** (tool call required, 20 trials per row). The user interrupts a
`speak` call and asks what the agent last said.

| Model | Condition | Quoted, not played | Quoted, played | Quoted neither | Not interrupted |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | All primitives, default record | 10 | 9 | 1 | 0 |
| Qwen2.5-7B | All primitives, heard-only record | 0 | 7 | 13 | 0 |
| Qwen2.5-7B | No playback progress | 10 | 0 | 1 | 9 |
| Qwen2.5-7B | No session | 0 | 0 | 20 | 0 |
| Qwen2.5-72B (4-bit) | All primitives, default record | 7 | 13 | 0 | 0 |
| Qwen2.5-72B (4-bit) | All primitives, heard-only record | 0 | 20 | 0 | 0 |
| Qwen2.5-72B (4-bit) | No playback progress | 3 | 0 | 0 | 17 |
| Qwen2.5-72B (4-bit) | No session | 0 | 0 | 20 | 0 |

In the default record the `speak` call keeps the full text the model wrote and its result
carries what was heard. The models read their own call and ignored the result. In the
heard-only record (`"record_heard_only": true`) the call is rewritten to the heard text,
and the error disappears. The history keeps whole sentences only, so a reply written as
one long sentence is recorded as unheard; that explains 10 of the 13 "quoted neither"
trials of the smaller model.

**Late result.** The user interrupts while `get_weather` is running, then asks only for
the temperature. With a tool call required, the 72B model said the right temperature in
40 of 40 trials. When the result was already in the history it never called the tool
again; when the call was still running it called the tool a second time in 20 of 20
trials. The model does not wait for the first call; see "Making the model wait" below. The 7B model rarely spoke during the lookup (5 of 40 trials), so this test says
little about it.

**Stop time** (`python run.py stoptime`). After the client closed the stream, the SGLang
server reported no running request within 35 ms in all 20 trials on the 72B model. On the 7B
model the median was 12 ms and the longest 20 ms.

**Asking the model to fill waits** (`required_and_filler`, one more sentence in the system
prompt). The 72B model then spoke during the weather lookup in 27 of 30 turns, up from 13.
Two side effects: under the default record it quoted an unplayed sentence in 18 of 20
trials (0 of 20 with the heard-only record), and when asked again before the lookup
returned it twice stated a temperature it had invented. On the 7B model the sentence
changed little, and compliance fell from 102 to 90 of 110 turns.

**Making the model wait** (72B, tool call required, 20 trials each, user asks again while
the lookup is running). Two changes were tried against the repeated tool call:

| Setting | Config key | Called the tool again | Right temperature | First audio after the user's turn |
| --- | --- | ---: | ---: | ---: |
| Placeholder says "running" | (default) | 20/20 | 20/20 | 0.5 s, then a second 2.5 s lookup |
| Placeholder adds "do not call this tool again" | `"pending_result_note": true` | 20/20 | 20/20 | 0.6 s, then a second lookup |
| New turn waits for outstanding tool results | `"hold_turn_for_results": true` | 0/20 | 20/20 | 2.6 s |

The instruction in the placeholder did nothing. Holding the turn in the coordinator
removed the repeated call; the user hears nothing while the turn is held.

**Limits.** One model family, eleven prompts, two toy tools, simulated speech. SGLang's
`qwen` tool-call parser drops plain text that follows a tool call in the same inference,
so counts of turns with plain text are a lower bound; counts of tool calls and spoken
answers are not affected.

## All build targets

| Command | What it does | Needs |
| --- | --- | --- |
| `python run.py test` | Unit tests, then ablation and baseline on unit test data | Nothing beyond `requirements.txt` |
| `python run.py ablation` | Writes `outputs/ablation.csv` and `outputs/ablation_timeline.svg` | Nothing beyond `requirements.txt` |
| `python run.py tools` | Writes `outputs/tool_ablation.csv` for speech-as-a-tool mode | Nothing beyond `requirements.txt` |
| `python run.py data` | Downloads three small files to `data/raw/` | Network |
| `python run.py baseline` | Summarizes them into `outputs/baseline.json` | `data` target |
| `python run.py all` | `data`, `baseline`, `ablation`, and `tools` | Network |
| `python run.py live` | Runs one conversation from `config/live.json` | That file, plus keys for any real endpoints |
| `python run.py probe` | Text-mode memory probe; writes `outputs/probe.json` | That file and a real chat endpoint |
| `python run.py toolprobe` | Compliance, tool-mode memory probe, and late result; writes `outputs/toolprobe.json` | That file and a chat endpoint with function calling |
| `python run.py stoptime` | Times how fast an SGLang server stops after the stream closes; writes `outputs/stoptime.json` | That file and an SGLang chat endpoint |
| `python run.py clean` | Deletes `outputs/` and `data/` | Nothing |

## Data

Raw data is never committed; `data/` is in `.gitignore`.

- **Unit test data** (`test/testdata/`) is small, synthetic, and committed. The dialog is
  short enough to check by hand. The `baseline/` files are made up and only mimic the
  shape of the real ones.
- **Published benchmark runs.** `python run.py data` downloads three small metadata files
  from the Hugging Face dataset
  [`gavinlaw/sglang-omni-fdb-native-runs`](https://huggingface.co/datasets/gavinlaw/sglang-omni-fdb-native-runs)
  (CC BY-NC 4.0), pinned to the revision in `config/default.json`. They are the dataset
  card, the capability declaration of a cascade deployment, and a replay comparing
  history forms. No account is needed.
- **Conversations with real models** (`results/`). One directory per model, holding the
  output of `probe`, `toolprobe`, and `stoptime`: every reply, every tool call with its
  arguments, and what had played when the user cut in. `filler` directories hold the
  extra run in which the system prompt asks the model to speak while a slow tool runs.
- **Not used.** The checkpoint planned to use
  [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) recordings.
  That needs real speech models and a turn detector, and was replaced by the tool
  experiments above.

## Using real models

Any OpenAI-compatible endpoint can fill each role, whether it is a hosted API or a model
you serve yourself (for example with SGLang or SGLang-Omni). Start from the example,
which uses the bundled mock server for every role and so runs offline:

```bash
cp config/live.example.json config/live.json
```

```bash
python run.py live
```

This writes `outputs/live.json` and `outputs/live.wav`. Audio "plays" by the clock rather
than through a loudspeaker.

To use a real endpoint, replace that role's entry in `config/live.json`. Any other role
can stay on `"mock"`. Keep the key in the environment variable named by `api_key_env`,
never in the file. `params` adds fields to each request:

```json
"chat": {
  "base_url": "https://api.openai.com/v1",
  "model": "YOUR_MODEL",
  "api_key_env": "OPENAI_API_KEY",
  "params": {"temperature": 0}
}
```

`config/live.json` also accepts `"repeats"` (trials per prompt, default 10) and
`"harnesses"` (which settings `toolprobe` runs: `tool_choice_auto`, `tool_choice_required`,
`required_and_filler`, `required_and_wait_note`, `required_and_hold_turn`) and
`"experiments"` (any of `compliance`, `interruption`, `late_result`).

### Serving a model with SGLang

The self-hosted results used this setup (Python 3.12, CUDA 13):

```bash
pip install sglang==1.0.0
```

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --tool-call-parser qwen --host 127.0.0.1 --port 31007
```

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-72B-Instruct-AWQ --tool-call-parser qwen --tp 2 --host 127.0.0.1 --port 31072
```

Then point the chat role at it and run the targets:

```json
"chat": {
  "base_url": "http://127.0.0.1:31007/v1",
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "params": {"temperature": 0.7, "max_tokens": 400}
}
```

**Limitation:** the HTTP path has been tested against one hosted chat API, two SGLang
chat servers, and the bundled mock server, but not against real speech synthesis or
recognition endpoints. The speech adapter requests 16-bit PCM and assumes the
`sample_rate` in the config.

## Code layout, and why

```
run.py                  Build script. Contains no protocol logic.
config/                 Parameters likely to change: timings, dataset revision, endpoints.
src/mip/protocol.py     Primitives, run states, commands, sentence splitting.
src/mip/session.py      The coordinator. The only place conversation state changes.
src/mip/simulate.py     Deterministic simulator and the ablation.
src/mip/figures.py      Draws the ablation as a timeline.
src/mip/tools.py        The `speak` tool schema and two toy tools.
src/mip/services.py     HTTP adapters for chat, speech, and transcription.
src/mip/live.py         Runs the same session over real HTTP in real time.
src/mip/probe.py        Text-mode memory probe on a real model.
src/mip/toolprobe.py    Compliance, tool-mode memory probe, and late result on a real model.
src/mip/stoptime.py     Times how fast a server stops generating after a cancel.
src/mip/mock_server.py  Scripted OpenAI-compatible server for tests and offline runs.
src/mip/baseline.py     Downloads and summarizes the published run metadata.
test/                   Unit tests and committed unit test data.
docs/                   The two figures used in the report.
results/                Stored trials from the real-model experiments.
```

The main decision is that `protocol.py` and `session.py` do no I/O. Each session method
takes one event and returns the commands it causes. As a result, the simulator and the
HTTP runner share one implementation, so the simulated results test the same logic that
talks to real services. It also keeps the project independent of any serving runtime.

SGLang-Omni is deliberately not a dependency. It pins specific PyTorch and CUDA packages
and is needed only as one possible endpoint, which the protocol reaches over HTTP.

## Scope

Turn detection is outside the harness: the caller reports when the user starts speaking
and when a turn is ready. All speech is simulated. The four primitives were evaluated on
two scripted dialogs in simulation; session and playback progress, and the two settings
for speech as a tool, were evaluated on real chat models with a small set of prompts.

## Attribution

- The design adapts ideas from the
  [SGLang-Omni interactive runtime](https://www.sglang.io/blog/omni-interactive-runtime):
  persistent sessions, response identity, and playback-based history. No SGLang-Omni code
  is used. The author also contributes to SGLang-Omni.
- Models: [Qwen2.5](https://qwenlm.github.io/blog/qwen2.5/), served with
  [SGLang](https://github.com/sgl-project/sglang).
- The empty-reply replay and capability file come from the published run dataset above.
- The `/v1/chat/completions`, `/v1/audio/speech`, and `/v1/audio/transcriptions` request
  formats follow the [OpenAI API](https://developers.openai.com/api/reference).
