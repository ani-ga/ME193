"""Stage 3 probe: what does the App Lab LLM brick run, how fast is it, and does its server honour a
grammar? Triggered by sending the command `llmprobe`. Results go to the log AND the reply topic.

Check 3 asks for a grammar that only allows the word "banana". If the answer is exactly "banana",
the server obeys grammars, and the planner can use data/grammar.gbnf through it.
"""
import json
import time
import urllib.request


def run_probe(say):
    """`say(text)` reports a line (log + MQTT)."""
    try:
        from arduino.app_bricks.llm import LargeLanguageModel      # module path may differ: see error
    except Exception as e:
        say(f"probe: cannot import the LLM brick: {e!r}")
        return

    try:
        llm = LargeLanguageModel(system_prompt="Answer in one short sentence.", temperature=0.0, max_tokens=24)
    except Exception as e:
        say(f"probe: cannot create the LLM: {e!r}")
        return

    # 1. which models does the local server offer?
    try:
        say(f"probe 1 list_models: {llm.list_models()}")
    except Exception as e:
        say(f"probe 1 list_models failed: {e!r}")

    # 2. a plain answer, timed
    try:
        start = time.time()
        answer = llm.chat("Say hello.")
        say(f"probe 2 chat ({time.time() - start:.1f} s): {answer!r}")
    except Exception as e:
        say(f"probe 2 chat failed: {e!r}")
        return

    # 3. does the server obey a grammar? Talk to its OpenAI-compatible endpoint directly.
    try:
        client = llm.get_client()
        base = getattr(client, "openai_api_base", None) or getattr(client, "base_url", None)
        model = getattr(client, "model_name", None) or getattr(client, "model", None)
        say(f"probe 3 server: base={base} model={model}")
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": "Name a colour."}],
            "max_tokens": 8,
            "temperature": 0,
            "grammar": 'root ::= "banana"',
        }).encode()
        request = urllib.request.Request(str(base).rstrip("/") + "/chat/completions", data=body,
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
        with urllib.request.urlopen(request, timeout=60) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
        verdict = "GRAMMAR WORKS" if text.strip().lower() == "banana" else "grammar was ignored"
        say(f"probe 3 grammar test: {text!r} -> {verdict}")
    except Exception as e:
        say(f"probe 3 grammar test failed: {e!r}")
