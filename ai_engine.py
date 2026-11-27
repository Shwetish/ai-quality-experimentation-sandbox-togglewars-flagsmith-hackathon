import os
import time
from flagsmith import Flagsmith
from google import genai
from google.genai import types
from google.genai.errors import ServerError

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"

FLAGSMITH_KEY = os.environ.get("FLAGSMITH_ENV_KEY", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")

flagsmith_client = Flagsmith(environment_key=FLAGSMITH_KEY)
gemini_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else genai.Client()


def get_experiment_config(identity: str) -> dict:
    """Fetches killswitch and A/B variant from Flagsmith for a given user identity."""
    identity_state = flagsmith_client.get_identity_flags(identity)
    all_flags = {f.feature_name: f for f in identity_state.all_flags()}

    # 1. Check killswitch (supports common naming)
    killswitch_on = False
    for ks_name in ("emergency_ai_killswitch", "ai_killswitch", "killswitch"):
        if ks_name in all_flags and all_flags[ks_name].enabled:
            killswitch_on = True
            break

    # 2. Check A/B variant across all enabled features
    variant = "control_basic"
    for feat_name, flag in all_flags.items():
        val = str(flag.value or "").strip()
        if flag.enabled and val in ("control_basic", "treatment_grounded"):
            variant = val
            break
        if feat_name == "treatment_grounded" and flag.enabled:
            variant = "treatment_grounded"
            break

    return {"killswitch_on": killswitch_on, "variant": variant}

def get_flagsmith_state(identity: str) -> dict:
    """Wrapper used by the Streamlit sidebar preview."""
    return get_experiment_config(identity)


def build_prompt_for_variant(
    variant: str, user_prompt: str, context_note: str = ""
) -> tuple[str, str]:
    """Returns (system_instruction, formatted_prompt) based on the active A/B variant."""
    if variant == "treatment_grounded":
        system_instruction = (
            "You are a factual, QA-verified AI assistant. Answer concisely and accurately. "
            "If reference context is provided, ground every claim strictly in that context. "
            "If information is missing or uncertain, explicitly state what is unknown rather than guessing."
        )
        formatted_prompt = (
            f"Reference Context:\n{context_note}\n\nQuestion:\n{user_prompt}"
            if context_note.strip()
            else f"Question:\n{user_prompt}\n(Note: No external context supplied; state clearly if uncertain.)"
        )
    else:
        system_instruction = "You are a helpful AI assistant. Answer the user's question."
        formatted_prompt = user_prompt

    return system_instruction, formatted_prompt


def run_ai_experiment(user_id: str, prompt: str, reference_context: str = "") -> dict:
    """Checks Flagsmith killswitch + A/B variant, calls Gemini with retry/fallback, and measures latency."""
    config = get_experiment_config(user_id)

    if config["killswitch_on"]:
        return {
            "user_id": user_id,
            "status": "BLOCKED_BY_KILLSWITCH",
            "variant": config["variant"],
            "model_used": "none",
            "response": "AI responses are temporarily paused by the emergency safety killswitch.",
            "latency_ms": 0.0,
        }

    system_instruction, formatted_prompt = build_prompt_for_variant(
        config["variant"], prompt, reference_context
    )
    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.2 if config["variant"] == "treatment_grounded" else 0.7,
    )

    models_to_try = [PRIMARY_MODEL, FALLBACK_MODEL]
    start_time = time.perf_counter()

    for model_name in models_to_try:
        for attempt in range(1, 3):  # up to 2 attempts per model
            try:
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=formatted_prompt,
                    config=gen_config,
                )
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                return {
                    "user_id": user_id,
                    "status": "OK",
                    "variant": config["variant"],
                    "model_used": model_name,
                    "response": response.text or "",
                    "latency_ms": latency_ms,
                }
            except ServerError as exc:
                if getattr(exc, "code", None) == 503 and attempt < 2:
                    time.sleep(1.5 * attempt)
                    continue
                break  # try next fallback model

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "user_id": user_id,
        "status": "ERROR_503_UNAVAILABLE",
        "variant": config["variant"],
        "model_used": "none",
        "response": "Gemini is temporarily experiencing high demand (503). Please retry shortly.",
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    sample_question = "What is the capital of Maharashtra and what is one major IT hub city there?"
    for uid in ["user_01", "user_02", "user_03", "user_04"]:
        result = run_ai_experiment(uid, sample_question)
        print(
            f"--- {uid} | Status: {result['status']} | Variant: {result['variant']} "
            f"| Model: {result['model_used']} | Latency: {result['latency_ms']} ms ---"
        )
        print(result["response"])
        print()