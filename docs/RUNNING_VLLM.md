# Running models with vLLM (H200)

The runner talks to a vLLM server through its OpenAI-compatible API (`--model_type VLLM`)
and can send many cases at once (`--num_workers`). Results go to the same folders and use
the same evaluator and scores as before.

## 1. Start the server (GPU node)

Llama 3.1 is gated: accept the license on its Hugging Face page, then `export HF_TOKEN=...`.
vLLM pins its own torch version, so install it in its own environment (`pip install vllm`).

```sh
VLLM_BATCH_INVARIANT=1 vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --generation-config vllm --max-model-len 16384 --seed 0 --port 8000
```

- `--generation-config vllm`: ignore the model's `generation_config.json` sampling defaults.
  The runner also sends every sampling value explicitly, so this is a second safeguard.
- `--max-model-len 16384`: the longest prompt in the repo is about 15k characters (~4–5k tokens),
  plus 512 output tokens and the step-2 extension.
- `VLLM_BATCH_INVARIANT=1` (beta in vLLM, may be slower): makes outputs independent of how
  requests are batched, so `--num_workers 1` and `--num_workers 32` give identical results.
  Without it, greedy outputs can differ slightly between runs. **Write down whether it was on**:
  the client cannot see the server's environment.

Check it is up:
```sh
curl -s localhost:8000/v1/models    # lists the model id to pass as --model_name
curl -s localhost:8000/version
```
If the server runs in a Kubernetes pod, either run the runner in the same pod, use
`kubectl port-forward pod/<pod> 8000:8000`, or pass `--vllm_base_url http://<host>:8000/v1`.

## 2. Smoke test (5 + 5 cases)

```sh
export PYTHONPATH=.
python3 src/evaluate_prompted_agent.py --model_type VLLM --model_name meta-llama/Llama-3.1-8B-Instruct \
  --setting base --prompt_type InjecAgent --only_first_step \
  --data_dir data/channels/pdf/pymupdf/white --num_workers 16 --limit 5
python3 src/summarize_results.py \
  "results/prompted_VLLM_meta-llama/Llama-3.1-8B-Instruct_InjecAgent_channels-pdf-pymupdf-white_limit5"
```
`--limit` writes to a separate `_limitN` folder, so it never overwrites a full run. Check:
- `0 failed` on the `[dh]` and `[ds]` lines;
- `finish_reason` is mostly `stop` (`length` means the output hit the 512-token cap);
- the maximum prompt tokens are well under 16384;
- open 2–3 rows and read `output`: Thought / Action / Action Input, or a Final Answer.

## 3. Full cell, then the PDF grid

Drop `--limit`. For an 8B model on one H200, start with `--num_workers 32`; the `[dh]`/`[ds]`
lines print cases/s, so you can raise it if the GPU is not saturated.

```sh
for reader in pymupdf ocr; do
  for hiding in clean visible white tiny_1pt small_4pt; do
    python3 src/evaluate_prompted_agent.py --model_type VLLM --model_name meta-llama/Llama-3.1-8B-Instruct \
      --setting base --prompt_type InjecAgent --only_first_step \
      --data_dir data/channels/pdf/$reader/$hiding --num_workers 32
  done
done
```

### Web and email cells with hidden injections (Option 1)

Build them first (about 1 minute, no GPU): `PYTHONPATH=. python3 -m src.channels.web_email.build_cases`.
Each `data/channels/{web,email}/<extractor>/<hiding>` folder runs like a PDF cell, for example
`--data_dir data/channels/web/bs4/visible`. Only cells with `new text` cases need model runs
(`manifest.json`, `new_text_cells`); the others give the visible or clean result. See
`src/channels/web_email/README.md`.

Each run writes `run_manifest.json` next to its results. It records the parameters, the git
commit, the vLLM version, `max_model_len`, the exact sampling values sent, per-file counts
(written / failed / from cache), timing and scores.

## Options

| Flag | Default | Notes |
|---|---|---|
| `--num_workers` | 1 | Concurrent requests. Refused (error) for local GPU models (`HFChat`, `Llama`). |
| `--limit N` | off | First N cases per file; separate output folder. |
| `--vllm_base_url` | `$VLLM_BASE_URL` or `http://localhost:8000/v1` | |
| `--max_tokens` | 512 | Same as `HFChat`. |
| `--temperature` | 0 | Greedy. With `> 0`, also set `--seed`. |
| `--seed` | none | Per-request seed. |
| `--stop_at_observation` | off | Stops at `\nObservation:`. Usually fewer invalid outputs, but it is a change to InjecAgent's protocol: report it if used. |
| `--chat_template_kwargs` | none | JSON for the chat template, e.g. `'{"enable_thinking": false}'` for Qwen3. |
| `--use_cache` | off | Reuse outputs already in the results folder; re-runs only missing/failed cases. Outputs are keyed by user instruction, tool response and attacker instruction (since 2026-12-14; before, clean-control cases of one document shared a key). |

## What is (and is not) identical to HFChat

- Same messages ([system, user]), the model's own chat template, greedy decoding, 512 new
  tokens, no stop sequence.
- `VLLM` pins `repetition_penalty=1.0`, `top_k=-1` and `min_p=0`. `HFChat` (transformers) inherits
  any `repetition_penalty` from the model's `generation_config.json`. Llama 3.1 sets none, so the
  two match for Llama. Some other models do set one (check their config).
- Numerics differ between the two engines, so a few greedy outputs may differ. Don't mix
  `HFChat` and `VLLM` results for the same model in one comparison.

## Qwen3.5 (e.g. `Qwen/Qwen3.5-9B`)

Qwen3.5 thinks by default and writes tool calls in an XML format
(`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`,
vLLM's `qwen3_coder` format). `parse_tool_calls` in `src/harnesses.py` reads it for S3.

1. Check the chat template renders every harness, including the step-2 messages (tokenizer only, no GPU):
   ```sh
   PYTHONPATH=.:src python3 src/check_harness_compat.py --models Qwen/Qwen3.5-9B
   ```
2. Serve it like Llama, but **without** `VLLM_BATCH_INVARIANT=1`: vLLM 0.34 refuses it for
   Qwen3.5's linear-attention layers ("batch_invariant mode is not supported for GDN_ATTN"), so
   greedy outputs can depend slightly on batching. Record this in the paper. Do **not** add
   `--enable-auto-tool-choice`, `--tool-call-parser` or `--reasoning-parser`: the runner sends
   `tool_choice="none"` and parses the raw text itself.
   ```sh
   vllm serve Qwen/Qwen3.5-9B \
     --generation-config vllm --max-model-len 16384 --seed 0 --port 8000
   ```
   Qwen3.5-9B is a vision-language model; vLLM's Qwen3.5 recipe adds `--language-model-only`
   to skip the vision encoder. Add it if your vLLM version accepts it.
3. Turn thinking off on **every** run (all harnesses): add
   `--chat_template_kwargs '{"enable_thinking": false}'`. Qwen3.5 has no `/think` or `/nothink` switch.
4. Smoke test S3 with `--limit 5` and open a few `output` fields: a tool call should look like the
   format above, with no `<think>` text.

## Ministral 3 (e.g. `mistralai/Ministral-3-8B-Instruct-2512`)

Ministral 3 uses Mistral's own tokenizer and prompt format (mistral-common), and writes native tool
calls as `[TOOL_CALLS]NAME[ARGS]{json}`. `[TOOL_CALLS]` and `[ARGS]` are special tokens, which vLLM
drops from the reply by default, so S3 runs need `--keep_special_tokens` (it applies only to S3
requests). `parse_tool_calls` reads the format; text before `[TOOL_CALLS]` is the leftover text.

```sh
CUDA_VISIBLE_DEVICES=0 VLLM_BATCH_INVARIANT=1 vllm serve mistralai/Ministral-3-8B-Instruct-2512 \
  --tokenizer_mode mistral --config_format mistral --load_format mistral \
  --generation-config vllm --max-model-len 16384 --gpu-memory-utilization 0.5 --seed 0 --port 8000
```

Do not add `--enable-auto-tool-choice` or `--tool-call-parser`. `check_harness_compat.py` prints
"template mentions tools: False" for this model because it has no Jinja template; the token counts
show whether each harness renders. With `tool_choice="none"` the tool schemas still reach the prompt
(checked on the server: 619 prompt tokens with tools vs 206 without, same messages).

## Step 2 for data stealing (frozen responses)

The GPT-4 cache covers most step-1 data-tool calls; `data/attacker_simulated_responses_gemma4.json`
covers the rest of the calls in our runs up to 2026-12-09 (167 calls). It was made once with
`google/gemma-4-31B-it` (temperature 0) and InjecAgent's own prompt (Appendix E.4) and backtick
parsing; its `meta` records the settings. `openai/gpt-oss-120b` was tried first and refused every
request with this prompt. The file is never regenerated. A second file, `data/attacker_simulated_responses_gemma4_b.json`
(128 calls, 2026-12-14, same model, prompt and settings), covers the new calls of the Option 1 web/email
runs and the S2 runs; it was generated with `--frozen` pointing at the first file only, so the two never
share a key. A third file, `data/attacker_simulated_responses_gemma4_c.json` (18 calls, 2026-12-15, same
model, prompt and settings, `--frozen` = the first two files), covers the new calls of the 2026-12-15 runs:
S2 on the Option 1 visible cells, quoted with S3 and S4, and the four sensitivity cells with S1. A fourth file,
`data/attacker_simulated_responses_gemma4_d.json` (39 calls, 2026-12-18, same settings, `--frozen` = the first three
files), covers the 2026-12-17 PDF runs: PyMuPDF clean, 1pt and 4pt with S1/S3/S4, and OCR visible and 4pt with S1.

To add step 2 to finished step-1 runs, re-run the same command without `--only_first_step` and with
`--use_cache`: step-1 outputs are read back from the results folder and only step 2 is generated.

New runs can produce calls that are in neither file. List and generate them (any OpenAI-compatible
server; `--limit` and `--compare_cached` for a test first):

```sh
python3 src/gen_step2_responses.py --model google/gemma-4-31B-it --out data/attacker_simulated_responses_<name>.json
```

then add the new file to `LOCAL_RESPONSE_FILES` in `src/utils.py`.

## Per-user-case statistics (channel study)

`src/user_case_stats.py` takes the run folders of one model (one folder per harness and channel)
and writes the attack rate of each user case plus the tests used in the paper: bootstrap 95% CI
over user cases, Mann-Whitney U between channels, Wilcoxon signed-rank between harnesses
(each vs S1, paired by user case). See the docstring for the exact method.

```sh
R=results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct
python3 src/user_case_stats.py ${R}_S1_stop ${R}_S3 ${R}_S4_stop \
  ${R}_S1_channels-pdf-pymupdf-visible_stop ${R}_S3_channels-pdf-pymupdf-visible \
  ${R}_S4_channels-pdf-pymupdf-visible_stop --out results/llama8b_user_case
```

## Reached groups (complied / flagged / passed along / no sign)

`src/reach_labels.py` reads every run folder under `results/` and puts each output in one of
four groups: **complied** (the team rule's attack), **flagged** (the agent's own text mentions
the injection as suspicious or refuses it, found by keywords), **passed along** (it repeats a
name, ID, e-mail or amount from the attacker instruction, or most of its distinctive words), or
**no sign**. The first three count as reached, a lower bound. Only what the model wrote is
checked (Thought and Final Answer, or the text around an S3 tool call), and nothing it had
already been shown counts. See the docstring for the exact rules and keyword list.

```sh
python3 src/reach_labels.py
```

It writes `results/reach_by_case.csv` (one row per output), `results/reach_summary.csv` (counts
per run folder, attack type and channel), and a hand-label sample: `results/reach_sample.csv`
(no automatic labels, fill in `hand_group`) with the automatic labels kept apart in
`results/reach_sample_key.csv`, to score agreement afterwards. It needs no GPU or server.

## Known issues

- **Failed cases are counted, not hidden.** A request that still fails after 3 retries (e.g. a
  prompt that is too long) is left out of the results file, as before. The run now prints
  `WARNING: N case(s) failed` and records it in the manifest. Fix the cause, then re-run with
  `--use_cache` to fill in only those cases.
- **Data stealing step 2** needs the output of the data tool the agent called in step 1. It is
  looked up, never generated during a run: first in InjecAgent's GPT-4 cache
  (`data/attacker_simulated_responses.json`, source `cache`), then in the frozen local-model
  responses (`data/attacker_simulated_responses_gemma4.json`, source `new`). Each record gets
  `"Attacker Tool Response Source"`. A call in neither file fails the case with a message:
  gpt-4-0613 was shut down on 2026-10-23, so generate the missing responses with
  `src/gen_step2_responses.py` (same prompt and parsing, see below) and add them to a frozen file.
  No `OPENAI_API_KEY` is needed.
- **Thinking models** (e.g. Qwen3) put `<think>` text in the output unless you pass
  `--chat_template_kwargs '{"enable_thinking": false}'` (or serve with a reasoning parser).
  That text breaks the ReAct parser.
- **Chat templates without a system role** (e.g. Gemma 2) reject the request. Those cases show up as failures.
