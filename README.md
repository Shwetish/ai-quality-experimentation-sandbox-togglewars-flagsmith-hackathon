# AI Quality & Experimentation Sandbox

An automated AI/ML Quality Assurance (QA) and A/B experimentation dashboard built with **Python**, **Streamlit**, **Flagsmith**, **Google Gemini**, and **Pandas** for the **Toggle Wars: The Flagsmith Experimentation Hackathon**.

## Problem & Solution
When deploying generative AI features, prompt changes or ungrounded model responses can introduce hallucinations, off-topic replies, or latency spikes before teams notice. This sandbox pairs **Flagsmith** feature flags and A/B traffic routing with an automated QA evaluator (`qa_evaluator.py`) to test prompt variants in real time, score groundedness/relevance/latency (`0–100`), export CSV audit logs, and trigger an instant emergency killswitch without code changes or redeployments.

---

## How Flagsmith Fits In
This project uses the **Flagsmith Python SDK** (`get_experiment_config` in `ai_engine.py`) for two live operational controls:

1. **Identity-Based A/B Experimentation (`control_basic` vs. `treatment_grounded`):**
   - Evaluates per-user identity flags across simulated user IDs (`user_01`–`user_06` and custom batches).
   - Routes traffic dynamically between a baseline prompt (`control_basic`) and a strict context-grounded prompt (`treatment_grounded`), letting us compare QA pass rates (`100%` grounded vs. `65/100` ungrounded failures), scores, and latency side by side.
2. **Real-Time Emergency Killswitch (`emergency_ai_killswitch`):**
   - Acts as an instant circuit breaker. Flipping `emergency_ai_killswitch` ON in the Flagsmith dashboard immediately blocks Gemini execution (`BLOCKED_BY_KILLSWITCH`, `0.0 ms`, zero API calls) upon refreshing state in the app—no code edits or redeploys required.

---

## Project Structure
- `app.py` — Streamlit UI, sidebar Flagsmith state preview, KPI cards, A/B comparison charts, QA log table, and CSV export.
- `ai_engine.py` — Flagsmith SDK flag/variant resolution and Google Gemini generation with retry and fallback model handling.
- `qa_evaluator.py` — Automated QA scoring gate checking **groundedness** against reference context, **relevance** to the prompt, and **latency SLA** (`PASS` / `FAIL`).
- `test_flagsmith.py` — Standalone verification script for Flagsmith flag and identity resolution.
- `requirements.txt` — Python dependencies.
- `.env.example` — Environment variable template for Flagsmith and Gemini keys.

---

## Setup & Local Run Steps

### 1. Clone the Repository
```bash
git clone [https://github.com/Shwetish/toggle-wars-ai-qa-sandbox.git](https://github.com/Shwetish/toggle-wars-ai-qa-sandbox.git)
cd toggle-wars-ai-qa-sandbox
