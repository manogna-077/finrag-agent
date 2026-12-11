"""One place to call the LLM, with retries (free tiers rate-limit often)."""
import json
import time

from google import genai

from src.config import GEMINI_API_KEY, GEMINI_MODEL

_client = None


def _get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise SystemExit("Set GEMINI_API_KEY in your .env file first.")
        # 90-second limit per call: a stuck connection raises a timeout (and is retried) instead of hanging forever.
        _client = genai.Client(api_key=GEMINI_API_KEY, http_options={"timeout": 90_000})
    return _client


def generate(prompt: str, as_json: bool = False, retries: int = 5):
    """Return the model's text, or a parsed dict when as_json=True."""
    config = {"temperature": 0}
    if as_json:
        config["response_mime_type"] = "application/json"
    for attempt in range(retries):
        try:
            resp = _get_client().models.generate_content(model=GEMINI_MODEL, contents=prompt, config=config)
            text = (resp.text or "").strip()
            return json.loads(text) if as_json else text
        except json.JSONDecodeError:
            if attempt == retries - 1:
                return {}
        except Exception as e:  # rate limits, network blips
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if isinstance(code, int) and 400 <= code < 500 and code != 429:
                # Bad key, unknown model, bad request: retrying won't help, show Google's message.
                raise SystemExit(f"Gemini API error {code}: {getattr(e, 'message', e)}")
            if attempt == retries - 1:
                raise
            wait = 5 * (attempt + 1)
            print(f"  LLM call failed ({type(e).__name__} {code or ''}); retrying in {wait}s")
            time.sleep(wait)
