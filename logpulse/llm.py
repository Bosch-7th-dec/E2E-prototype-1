"""Structured-output LLM client for the Advisor. Local Ollama by default (nothing leaves the machine).

    LLM_PROVIDER=ollama | openai        (.env in the repo root, see .env.example)
    OLLAMA_MODEL=llama3.2:3b            OLLAMA_HOST=http://127.0.0.1:11434
    API_BASE_URL / API_KEY / API_MODEL  any OpenAI-compatible endpoint

chat_json() returns the raw JSON text; the caller validates it (pydantic) and decides on retries / fallback.
available() answers fast whether the model can be used at all, so a missing Ollama costs no timeout.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

DEFAULT_MODEL = "llama3.2:3b"  # won the bake-off (eval/advisor_bench.py) over qwen2.5:3b


class LLMUnavailable(RuntimeError):
    pass


def provider():
    return os.getenv("LLM_PROVIDER", "ollama")


def model_name(model=None):
    if model:
        return model
    return os.getenv("OLLAMA_MODEL", DEFAULT_MODEL) if provider() == "ollama" else os.getenv("API_MODEL", "")


def _ollama(timeout):
    try:
        import ollama
    except ImportError as e:
        raise LLMUnavailable("python package 'ollama' not installed") from e
    return ollama.Client(host=os.getenv("OLLAMA_HOST") or None, timeout=timeout)


def available(model=None, timeout=3):
    """(ok, reason). Ollama: server reachable and the model pulled. OpenAI-compatible: a key is set."""
    model = model_name(model)
    if provider() != "ollama":
        return (bool(os.getenv("API_KEY")) and bool(model), "API_KEY / API_MODEL not set")
    try:
        names = [m.model for m in _ollama(timeout).list().models]
    except LLMUnavailable as e:
        return False, str(e)
    except Exception as e:  # server down, connection refused, ...
        return False, f"ollama not reachable: {type(e).__name__}"
    base = model if ":" in model else f"{model}:latest"
    if model not in names and base not in names:
        return False, f"model {model} not pulled (have: {', '.join(names) or 'none'})"
    return True, "ok"


def warm(model=None, timeout=120):
    """Load the model into memory once (first call otherwise pays the load time)."""
    if provider() == "ollama":
        try:
            _ollama(timeout).generate(model=model_name(model), prompt="ok", options={"num_predict": 1}, keep_alive="30m")
        except Exception:
            pass


def chat_json(messages, schema, model=None, temperature=0.2, num_ctx=4096, num_predict=700, timeout=120):
    """One chat call constrained to `schema` (JSON schema dict). Returns the response text."""
    model = model_name(model)
    if provider() == "ollama":
        try:
            r = _ollama(timeout).chat(model=model, messages=messages, format=schema,
                                      options={"temperature": temperature, "num_ctx": num_ctx,
                                               "num_predict": num_predict}, keep_alive="30m")
        except LLMUnavailable:
            raise
        except Exception as e:
            raise LLMUnavailable(f"ollama call failed: {type(e).__name__}: {e}") from e
        return r.message.content
    try:
        from openai import OpenAI
    except ImportError as e:
        raise LLMUnavailable("python package 'openai' not installed") from e
    client = OpenAI(base_url=os.getenv("API_BASE_URL"), api_key=os.getenv("API_KEY"), timeout=timeout)
    msgs = list(messages)
    msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\nReply with JSON matching this schema:\n" + json.dumps(schema)}
    try:
        r = client.chat.completions.create(model=model, messages=msgs, temperature=temperature,
                                           response_format={"type": "json_object"})
    except Exception as e:
        raise LLMUnavailable(f"API call failed: {type(e).__name__}: {e}") from e
    return r.choices[0].message.content
