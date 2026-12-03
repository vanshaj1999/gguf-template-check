# GGUF Template Check

Every GGUF file carries its own copy of the model's chat template, frozen on the day the file was made. Model authors keep fixing their templates, but the downloaded copies don't update. In a study of 1,788 GGUF uploads, most downloads of four popular models had a template that differs from the official one. Sometimes that's harmless. Sometimes the app crashes the first time the model calls a tool, or the tools never reach the model at all.

This skill teaches Claude to spot that problem and fix it. When you hit a tool-calling error or a chat template error with a local model in llama.cpp, LM Studio, llama-cpp-python or transformers, Claude checks the file's template against every official version from the base model's history, tells you if it's up to date, out of date or edited, and gives you the fix for your app.

Try it with questions like:

- "My Qwen3 GGUF crashes with TypeError: argument of type 'NoneType' is not iterable when it calls a tool. What's wrong?"
- "Is bartowski/Qwen_Qwen3-8B-GGUF out of date?"
- "Check my llama-server at http://127.0.0.1:8080 for chat template problems."

The check itself is an open source tool with an MCP server. For the best results, set it up from the main repository: https://github.com/vanshaj1999/gguf-template-check

The tool has no telemetry. It only talks to the Hugging Face Hub and to a llama-server at the address you give it.
