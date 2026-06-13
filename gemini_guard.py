import asyncio
import time
import os
from datetime import date

try:
    from google import genai as google_genai
    from google.genai import types as genai_types
    _SDK = "new"
    _client = google_genai.Client(
        api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    )
    print("✅ Using new google.genai SDK")
except ImportError:
    import google.generativeai as genai_old
    _SDK = "old"
    _api_key_old = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if _api_key_old:
        genai_old.configure(api_key=_api_key_old)
    print("✅ Using legacy google.generativeai SDK")

_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if _api_key:
    print(f"✅ Gemini API key loaded (starts with: {_api_key[:8]}...)")
else:
    print("❌ CRITICAL: No Gemini API key found! Set GEMINI_API_KEY in Render environment variables.")

MAX_CALLS_PER_DAY = 200
MAX_CALLS_PER_30S = 10

_calls_today     = 0
_today_date      = date.today()
_request_history = []
_lock            = asyncio.Lock()


def _reset_daily_if_needed():
    global _calls_today, _today_date
    today = date.today()
    if today != _today_date:
        _calls_today = 0
        _today_date  = today


async def ask_gemini(contents, system=None, model_name="gemini-1.5-flash",
                     history=None, safety_settings=None):
    global _calls_today, _request_history

    if not _api_key:
        return "❌ No Gemini API key configured. Please set GEMINI_API_KEY in Render environment variables."

    async with _lock:
        _reset_daily_if_needed()

        if _calls_today >= MAX_CALLS_PER_DAY:
            return "⚠️ The daily limit for AI requests has been reached. Please try again tomorrow."

        now = time.time()
        _request_history = [t for t in _request_history if now - t < 30]
        if len(_request_history) >= MAX_CALLS_PER_30S:
            return "⏱️ The system is currently busy. Please try again in a few seconds!"

        _request_history.append(now)
        _calls_today += 1

    try:
        if _SDK == "new":
            # New google.genai SDK
            cfg = genai_types.GenerateContentConfig(
                system_instruction=system or "",
                max_output_tokens=1024,
            )
            all_messages = []
            if history:
                for turn in history:
                    role = turn.get("role", "user")
                    parts = turn.get("parts", [])
                    text  = parts[0].get("text", "") if parts and isinstance(parts[0], dict) else ""
                    if text:
                        all_messages.append(
                            genai_types.Content(role=role, parts=[genai_types.Part(text=text)])
                        )
            # New message
            new_parts = []
            for item in contents:
                if isinstance(item, str):
                    new_parts.append(genai_types.Part(text=item))
                else:
                    import io as _io
                    buf = _io.BytesIO()
                    item.save(buf, format="PNG")
                    new_parts.append(genai_types.Part(
                        inline_data=genai_types.Blob(mime_type="image/png", data=buf.getvalue())
                    ))
            if new_parts:
                all_messages.append(genai_types.Content(role="user", parts=new_parts))

            response = await asyncio.to_thread(
                _client.models.generate_content,
                model=model_name,
                contents=all_messages,
                config=cfg,
            )
        else:
            # Legacy google.generativeai SDK
            kwargs = {"model_name": model_name}
            if system:
                kwargs["system_instruction"] = system
            model = genai_old.GenerativeModel(**kwargs)
            if history:
                chat     = await asyncio.to_thread(model.start_chat, history=history)
                response = await asyncio.to_thread(chat.send_message, contents)
            else:
                response = await asyncio.to_thread(model.generate_content, contents)

        return response.text.strip()

    except Exception as e:
        print(f"❌ Gemini Guard Core Error ({type(e).__name__}): {e}")
        raise e


def get_stats() -> dict:
    _reset_daily_if_needed()
    now = time.time()
    return {
        "calls_today":    _calls_today,
        "calls_this_30s": len([t for t in _request_history if now - t < 30]),
        "daily_limit":    MAX_CALLS_PER_DAY,
    }
