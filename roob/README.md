# `roob` — Low-Parameter Local Specialist Model for `orbo`

`roob` is the scaffold and training pipeline for building a **very low-parameter (`0.5B–1.7B`), GGUF-quantized local model** tuned specifically for `orbo` tasks, running locally through **Ollama** for fast standalone decisions and **raising an advisor call to `gemini-flash-lite-latest`** for complex setup planning (`orbo setup`) or ambiguous/high-risk decisions.

---

## Why a Tiny Task-Tuned Model Works Here

Every AI call inside `orbo` is a narrow, structured JSON task rather than open-ended chat. A `0.5B–1.7B` Q4_K_M model (~`380 MB–1.1 GB`) runs quickly on CPU or integrated graphics through Ollama with zero API latency on routine work, while `gemini-flash-lite-latest` stays reserved for:

1. **`orbo setup` planning** (unless offline/local-only) — where broad, up-to-date 2025–2026 ecosystem awareness, balanced multi-page alternatives, and hardware/inventory grounding matter.
2. **Low-confidence / ambiguous decisions** — unfamiliar third-party apps, `3/5` (`caution`) trust scores, typosquat ambiguity, or invalid local JSON after retry.

Otherwise, once fine-tuned, `roob` handles `orbo` tasks **independently through local Ollama** (and supports an offline standalone fallback for all tasks).

---

## Subdirectory Layout

```text
roob/
├── README.md                    # This build, training, tuning, and Ollama guide
├── Modelfile                    # Ollama runtime definition (`ollama create roob -f roob/Modelfile`)
├── configs/
│   ├── qlora_1.5b.yaml          # Balanced 1.5B-1.7B SFT + DPO config (recommended all-rounder)
│   └── qlora_0.6b.yaml          # Ultra-compact 0.5B-0.6B SFT + DPO config (CPU/hook specialist)
├── data/
│   └── seed_examples.jsonl      # Schema-verified seed tasks, advisor escalations & DPO negative pairs
└── scripts/
    ├── schemas.py               # Exact JSON & URL safety validators matching src/orbo/{ai,hooks,setup}.py
    ├── build_dataset.py         # Seed validation, `gemini-flash-lite-latest` distillation & SFT/DPO splits
    ├── train_qlora.py           # QLoRA SFT, DPO reliability tuning, and adapter merge script
    ├── eval_roob.py             # Offline schema gate + live Ollama / advisor calibration benchmark
    └── roob_router.py           # Standalone Ollama (`roob`) + conditional Gemini advisor CLI & HTTP router
```

---

## Base Model Sizing Guide

| Profile | Recommended Base Models | Quantized Size (`Q4_K_M`) | Best For |
|---|---|---|---|
| **Ultra-Light Router / Hooks** ([qlora_0.6b.yaml](file:///home/wake/orbo/roob/configs/qlora_0.6b.yaml)) | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen3-0.6B` | ~`380–450 MB` | Instant CPU inference on `get_auto_select`, `warn_untrusted`, `custom_hook_eval`, `debug`; escalates tricky `ask` and `setup` to `gemini-flash-lite-latest`. |
| **Recommended All-Rounder** ([qlora_1.5b.yaml](file:///home/wake/orbo/roob/configs/qlora_1.5b.yaml)) | `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-1.7B`, `meta-llama/Llama-3.2-1B-Instruct` | ~`950 MB–1.15 GB` | High standalone JSON reliability across all hooks, `update_audit`, `list_trust_audit`, `debug`, `custom_hook_author`, and common `ask` queries, while still raising advisor on uncertainty/`setup`. |

> [!TIP]
> Stay with `Q4_K_M` (4-bit) or `Q8_0` (8-bit, ~`1.6 GB` for `1.5B`). Below 4-bit (`Q2_K`/`Q3_*`), tiny models degrade sharply on strict JSON escaping and URL fidelity.

---

## `orbo` Tasks & Advisor Escalation Policy

`roob` is trained on the exact JSON contracts used by `src/orbo/hooks.py`, `src/orbo/ai.py`, and `src/orbo/setup.py` (enforced by [schemas.py](file:///home/wake/orbo/roob/scripts/schemas.py)):

| Task | Local `roob` Handling | When `roob_router.py` Raises `gemini-flash-lite-latest` |
|---|---|---|
| `get_auto_select` | Picks official latest candidate (`1..N`) vs typosquats/stubs (`orbo get`) | `selected_index == null`, `confidence == "low"`, or model outputs `escalate_to_advisor: true` |
| `warn_untrusted` | Scores install target `1..5` (`trusted` / `caution` / `untrusted`) | `score == 3` (`caution` borderline publisher) when `--offline` is not set, or `escalate_to_advisor: true` |
| `update_audit` / `list_trust_audit` | Rates method + trust (`1..5`) and proposes allowed safe repairs (`update_source_url`, `repair_symlinks`, etc.) | Schema error, unsafe repair URL, or `escalate_to_advisor: true` |
| `debug` | Parses system specs + secret-redacted log excerpt into `root_cause`, `fix_steps`, `orbo_commands` | Empty `fix_steps`, schema error, or `escalate_to_advisor: true` |
| `custom_hook_author` / `custom_hook_eval` | Generates `gemini_prompt` (preferred) / safe `shell_command` hooks and evaluates context JSON | Unsafe shell patterns or `escalate_to_advisor: true` |
| `ask` | Recommends trustworthy Linux apps with floating official `https://` URLs (`installable: false` for commercial portals) | Zero recommendations, invalid `apt:` pseudo-schemes / guessed URLs, or `escalate_to_advisor: true` |
| `setup` | Can emit offline fallback plans when `offline_standalone=true` | **Always routed to `gemini-flash-lite-latest` when online** for fresh ecosystem coverage & 4-page planning |

### Explicit Model Self-Escalation Envelope

During SFT and DPO, teach `roob` **not to guess** when information is absent. Instead of inventing a URL or mis-scoring an unfamiliar vendor domain, `roob` emits:

```json
{
  "escalate_to_advisor": true,
  "advisor_model": "gemini-flash-lite-latest",
  "task": "ask",
  "reason": "Query asks for niche 2026 releases where live advisor catalog verification avoids stale URLs."
}
```

When running offline (`--offline` or no Gemini credentials), [roob_router.py](file:///home/wake/orbo/roob/scripts/roob_router.py) enforces `offline_standalone=true` in the prompt so `roob` answers directly without delegating.

---

## Training & Tuning Workflow

### Step 1 — Environment Setup (Separate Training Venv)

Keep `orbo`'s main runtime dependency-free (`dependencies = []`). Create an isolated training virtualenv:

```bash
python3 -m venv ~/.venvs/roob-train
source ~/.venvs/roob-train/bin/activate
pip install --upgrade pip
pip install torch transformers datasets peft trl bitsandbytes accelerate pyyaml
```

### Step 2 — Validate Seed Data & Distill Teacher Examples

First validate the included seed corpus and build baseline splits using only Python stdlib:

```bash
python3 roob/scripts/build_dataset.py --validate-only
python3 roob/scripts/build_dataset.py
```

For production reliability (`>= 99%` JSON & safety compliance), scale from the 18 seed rows to **`2,500–5,000` training examples** stratified across `orbo` tasks:

| Slice | Target Share | Purpose |
|---|---|---|
| `get_auto_select` + `warn_untrusted` | **35%** | Official vs typosquat discrimination, `-dev`/stub rejection, script risks (`curl\|sh`, `base64 -d`, `http://`). |
| `update_audit` + `list_trust_audit` | **20%** | `1–5` ratings + strict adherence to `ALLOWED_REPAIR_ACTIONS` and floating `https://` URLs. |
| `ask` (positive + commercial `manual`) | **20%** | Clean floating URLs (`github.com/owner/repo`, `flathub.org`, `pypi.org`), zero `apt:<pkg>` pseudo-schemes, `installable: false` for gated software. |
| `debug` + `custom_hook_*` | **13%** | FUSE2/AppImage, `PATH`, permissions, `orbo` logs, safe read-only hooks. |
| **Advisor Calibration (`escalate_to_advisor`)** | **12%** | Unfamiliar software, `setup` requests when online, conflicting candidate signals — prevents hallucination! |

Use **`gemini-flash-lite-latest`** to distill verified synthetic examples automatically (every synthesized row is filtered through [schemas.py](file:///home/wake/orbo/roob/scripts/schemas.py) before saving):

```bash
export GEMINI_API_KEY="..."   # or use `orbo auth set-key`
python3 roob/scripts/build_dataset.py --distill 200
```

> [!IMPORTANT]
> Run `--distill` in batches and inspect `roob/data/processed/dpo_pairs.jsonl`. Always include **hard negative DPO pairs** covering the exact mistakes tiny models make when unaligned:
> - Emitting invalid `orbo apt:<pkg>` or `orbo flatpak:<pkg>` commands in `ask`
> - Inventing placeholder URLs (`...unknown-x86_64.deb`, `<version>`) or pinned `http://` URLs
> - Selecting `@types/*` stubs or low-popularity mirrors over verified crates/Flathub apps
> - Guessing instead of raising `escalate_to_advisor: true` on unfamiliar domains

### Step 3 — QLoRA Fine-Tuning (SFT) & Reliability Alignment (DPO)

Verify config and dataset readiness first:

```bash
python3 roob/scripts/train_qlora.py --config roob/configs/qlora_1.5b.yaml --check
```

Run Stage 1 (QLoRA SFT) and Stage 2 (DPO preference alignment) together:

```bash
python3 roob/scripts/train_qlora.py --config roob/configs/qlora_1.5b.yaml --stage all
```

**Tuning tips for sub-2B models:**
- Keep **`assistant_only_loss: true`** so capacity isn't wasted modeling long system/JSON user prompts.
- Do **not** exceed `3` SFT epochs or push learning rate past `2e-4` on `1.5B` — monitor validation loss every 50 steps; over-training tiny models causes memorized URLs instead of calibrated advisor escalation.
- Keep `dpo.beta: 0.1` and `1` DPO epoch (`5e-5` LR) — just enough to suppress `apt:` pseudo-schemes, `http://` URLs, and false-trusted script verdicts.

### Step 4 — Merge, Quantize to GGUF & Load into Ollama

1. **Merge the LoRA adapter** back into standalone weights:

   ```bash
   python3 roob/scripts/train_qlora.py --config roob/configs/qlora_1.5b.yaml --merge
   ```

2. **Convert & quantize to GGUF** with [`llama.cpp`](https://github.com/ggerganov/llama.cpp):

   ```bash
   git clone https://github.com/ggerganov/llama.cpp ~/src/llama.cpp
   cmake -B ~/src/llama.cpp/build ~/src/llama.cpp && cmake --build ~/src/llama.cpp/build -j
   pip install -r ~/src/llama.cpp/requirements.txt

   python3 ~/src/llama.cpp/convert_hf_to_gguf.py roob/out/merged-1.5b \
     --outfile roob/out/roob-f16.gguf --outtype f16

   ~/src/llama.cpp/build/bin/llama-quantize \
     roob/out/roob-f16.gguf roob/out/roob-q4_k_m.gguf Q4_K_M
   ```

3. **Create the local Ollama model** (`roob`):

   ```bash
   ollama create roob -f roob/Modelfile
   ollama run roob '{"query":"ripgrep","candidates":[{"index":1,"manager":"cargo","verified":true}]}'
   ```

---

## Step 5 — Evaluate & Calibrate Standalone vs. Advisor Behavior

Run schema validation offline anytime:

```bash
python3 roob/scripts/eval_roob.py --offline-validate
```

Benchmark the quantized Ollama model both **standalone offline** and **with `gemini-flash-lite-latest` advisor enabled**:

```bash
# Pure local standalone benchmark via Ollama:
python3 roob/scripts/eval_roob.py --live --roob-model roob --split val

# Hybrid local + advisor benchmark:
python3 roob/scripts/eval_roob.py --live --roob-model roob --with-advisor --split val
```

**Release targets before deploying `roob`:**
- `>= 99.0%` valid JSON schema pass rate on standalone tasks (`get_auto_select`, `warn_untrusted`, `update_audit`, `debug`)
- `0` untrusted (`curl|sh` / `http://` / typosquat) false-`trusted` classifications
- `0` `apt:<pkg>` pseudo-scheme or placeholder URL emissions in `ask`
- `setup` + genuinely ambiguous `val` cases reliably raise `gemini-flash-lite-latest` when online, while offline mode still returns valid fallback JSON

---

## Running `roob` with Conditional Advisor Routing

Use [roob_router.py](file:///home/wake/orbo/roob/scripts/roob_router.py) directly from the CLI or as a local loopback microservice (`127.0.0.1:11439`):

```bash
# Local standalone decision through Ollama (`roob`):
python3 roob/scripts/roob_router.py \
  --task warn_untrusted \
  --input-json '{"target":"https://github.com/sharkdp/bat","manager":"cargo","verified":true}'

# Automatically escalates `setup` (or ambiguous local results) to gemini-flash-lite-latest:
python3 roob/scripts/roob_router.py \
  --task setup \
  --input-json '{"requested_profile":"ai tools","host_specs":{"os":"Ubuntu 26.04","arch":"x86_64"}}'

# Strict offline standalone mode (never leaves localhost / Ollama):
python3 roob/scripts/roob_router.py \
  --task setup --offline \
  --input-json '{"requested_profile":"statistics R/julia","offline_standalone":true}'

# Serve on loopback HTTP (POST http://127.0.0.1:11439/v1/orbo-route):
python3 roob/scripts/roob_router.py --serve --port 11439
```

> [!NOTE]
> `src/orbo/ai.py` defaults to Google's Gemini endpoints (`generativelanguage.googleapis.com` / Vertex AI). Since `orbo` is MIT open-source, once your fine-tuned `roob` passes `eval_roob.py`, you can either talk to `roob_router.py` directly or add an `"ollama"` / `"roob"` provider branch inside `call_gemini_json` / `ask_gemini` in `src/orbo/ai.py` that delegates to `route_orbo_task(...)` (note `src/orbo/net.py` enforces HTTPS by default unless loopback `http://127.0.0.1:11434` is explicitly allowed).
