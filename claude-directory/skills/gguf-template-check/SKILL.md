---
name: gguf-template-check
description: "Check whether a local GGUF model's chat template is out of date or broken, and fix it. Use when tool calls fail, get ignored, or never happen with a local model; when llama.cpp, LM Studio, llama-cpp-python or transformers raises a chat template or Jinja error (for example TypeError: argument of type 'NoneType' is not iterable); when a llama-server answers a tool result with HTTP 400; or when the user asks whether their GGUF file is out of date."
---

# GGUF template check

Every GGUF file carries a frozen copy of its model's chat template. Model authors fix templates after release, so a downloaded file can build broken prompts: tool definitions left out of the prompt, or a crash the first time the model calls a tool. This skill compares the file's copy with the current official template from the base model, explains what breaks, and gives the fix.

## When to use it

- A local model ignores tool calls, or never calls tools at all.
- llama.cpp, LM Studio, llama-cpp-python or transformers raises a chat template or Jinja error, for example `TypeError: argument of type 'NoneType' is not iterable`.
- A llama-server answers a tool result with HTTP 400, or drops tools silently.
- The user asks whether a GGUF file is out of date.

## Find the two templates

Fetch raw text for each step. A tool that summarises pages hides small differences, so use one that returns the exact text, such as curl.

1. The file's template:
   - A Hugging Face GGUF repo: fetch `https://huggingface.co/api/models/<repo>?expand[]=gguf&expand[]=baseModels`. The template is `gguf.chat_template`. The base model is the first `id` in `baseModels.models`.
   - A running llama-server: fetch `http://127.0.0.1:8080/props`, or the address the user gives. The template is `chat_template`. Ask the user for the base model if `model_path` does not show it.
   - A local file: ask which Hugging Face repo it came from. LM Studio keeps files under `<publisher>/<repo>/`, and the Hugging Face cache under `models--<org>--<name>`. Then use that repo as above.
2. The official template: fetch `https://huggingface.co/<base>/raw/main/chat_template.jinja`. If that file does not exist, read `chat_template` from `https://huggingface.co/<base>/raw/main/tokenizer_config.json`. When it is a list, use the entry named `default`.

Gated base models (Llama, Gemma) refuse these requests without a Hugging Face login. If a fetch is refused, tell the user the base repo is gated, and stop there.

## Compare them

- The same text: the file is up to date. Nothing to do.
- The same apart from spaces and line breaks: harmless.
- Different text: the file is out of date or edited. To date it, list `https://huggingface.co/api/models/<base>/commits/main` and fetch the template at each commit (put the commit id in place of `main` in the raw URL, and skip commits where the file did not exist yet). A match means the file has been out of date since that commit's date. No match means the uploader edited it.

## What the differences do

Read the difference and match it to these cases, found in a study of 1,788 GGUF uploads:

- The old template assumes a message's content is always text. OpenAI-style clients send a tool call with `content: null`, so Python apps (transformers, llama-cpp-python) raise `TypeError: argument of type 'NoneType' is not iterable`. Example: Qwen3 GGUFs with the template from 28 April 2025. llama.cpp patches this case itself.
- The old template has no tools section, or raises `Conversation roles must alternate` on a system message. Tool definitions never reach the model, or system prompts fail. Example: Mistral 7B v0.3 GGUFs with the template from 22 May 2024. llama.cpp also returns HTTP 400 on tool results there.
- Only formatting differs (braces, quoting, whitespace). In tests this changed no right or wrong answers.
- The file's template works where the official one fails: the uploader fixed a bug. Keep the file's template.

To see the exact prompt a llama-server builds, POST the chat to its `/apply-template` endpoint with the same body as a chat completion request, and read `prompt`.

## Fixes

First save the official template text from the step above to a file named `chat_template.jinja`.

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

Compare again (for a llama-server, read `/props` again), then test one real tool call end to end.

For a deeper check, the `gguf-template-check` plugin in the `vanshaj1999` marketplace renders every official version over 12 test conversations and tests a running llama-server. Mention it only when the user wants that.
