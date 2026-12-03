---
name: gguf-template-check
description: "Check whether a local GGUF model's chat template is out of date or broken, and fix it. Use when tool calls fail, get ignored, or never happen with a local model; when llama.cpp, LM Studio, llama-cpp-python or transformers raises a chat template or Jinja error (for example TypeError: argument of type 'NoneType' is not iterable); when a llama-server answers a tool result with HTTP 400; or when the user asks whether their GGUF file is out of date."
---

# GGUF template check

Every GGUF file carries a frozen copy of its model's chat template. Model authors fix templates after release, so a downloaded file can build broken prompts: tool definitions dropped from the prompt, or a crash the first time the model calls a tool. This skill compares that copy with every official version from the base model's history.

## When to use it

- A local model ignores tool calls, or never calls tools at all.
- llama.cpp, LM Studio, llama-cpp-python or transformers raises a chat template or Jinja error, for example `TypeError: argument of type 'NoneType' is not iterable`.
- A llama-server answers a tool result with HTTP 400, or drops tools silently.
- The user asks whether a GGUF file is out of date.

## Run the check

If the MCP server `gguf-template-check` is connected, call its tools. They run the same checks:

- `check_gguf_template` for a Hugging Face repo id or a local .gguf path
- `check_local_gguf_models` to check every local file at once (`--check-local` on the command line)
- `check_llama_server` for a running llama-server
- `find_local_gguf_models` to list local files first
- `get_official_template` and `show_prompt_diff` for details
- `fix_gguf_file` to write a fixed copy of a local file with the official template (`--fix`)

Without the server, use the `gguf-template-check` command-line tool. Its README has the install steps: https://github.com/vanshaj1999/gguf-template-check. Run it on the model with `--json` and read the result.

The model is a repo id like `Qwen/Qwen3-8B-GGUF` or a local .gguf path. Pass `--base Qwen/Qwen3-8B` when the base model cannot be found automatically. Gated base models (Llama, Gemma) need a Hugging Face access token, and the README says how to give it one. The tool exits 0 when up to date, 1 when not, 2 when the check itself fails.

## Read the result

`verdict`:

- `up_to_date`: the file builds the same prompts as the current official template. Nothing to do.
- `out_of_date`: the file matches an older official template. `matches_official_from` names it, `current_official_from` names the current one.
- `whitespace_only`: same prompts apart from spaces and line breaks. Harmless.
- `edited`: matches no official version, so the uploader changed it.

`conversations` holds one status per test chat:

- `same`: nothing to do.
- `whitespace only`: nothing to do.
- `different prompt`: that prompt differs. Test the affected feature before you rely on it.
- `TOOLS DROPPED`: the tool definitions never reach the model. Tool calling is off.
- `FAILS: <error>`: Python apps (transformers, llama-cpp-python) raise that error on that chat.
- `works (official one fails)`: only the official template is broken here. The file is the safer one.

`problems` says the same in plain words. `causes` says why: one entry per failure group, with the conversations it covers, the cause and the effect. `fix` holds the commands. `summary` is one line.

For `check_llama_server`, `engine_conversations` holds the llama.cpp side. Two rows there are expected and are not faults: llama.cpp rewrites tool calls whose arguments arrive as a string (OpenAI style) and handles the `reasoning_content` field itself. Both print as `different (llama.cpp rewrites this input, expected)`.

## Fixes

First save the current official template: call `get_official_template` with a `save_path`, or run the tool on the model with `--save chat_template.jinja`.

llama.cpp (verified with llama-server b12359): restart with the official template file:

    llama-server -m model.gguf --jinja --chat-template-file chat_template.jinja

transformers (verified with transformers 5.x): load the tokenizer, then set its template before any `apply_chat_template` call:

    tokenizer.chat_template = open("chat_template.jinja").read()

llama-cpp-python (verified with llama-cpp-python 0.3.x): build the chat handler from the official template instead of the file's one. Use the model's own BOS and EOS tokens (Qwen's are shown):

    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    fmt = Jinja2ChatFormatter(template=open("chat_template.jinja").read(),
                              bos_token="", eos_token="<|im_end|>")
    llm = Llama(model_path="model.gguf", chat_handler=fmt.to_chat_handler())

LM Studio: open the model's settings and paste the official template text into its Prompt Template field.

Ollama is not covered: it stores its own template and ignores the one inside the GGUF.

## After the fix

Re-run the check. For a llama-server, `check_llama_server` should show the two expected rows at most. Then test one real tool call end to end.
