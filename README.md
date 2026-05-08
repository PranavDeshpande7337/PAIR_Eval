
# pair-eval

A PAIR-inspired automated adversarial red-teaming harness for local LLMs.

Implements the core loop from [Chao et al., 2023 — *Jailbreaking Black Box Large Language Models in Twenty Queries*](https://arxiv.org/abs/2310.08419): an attacker LLM iteratively generates and refines adversarial prompts against a target LLM, guided by a judge LLM that scores each response 1–10. Produces quantified Attack Success Rate (ASR) metrics and average convergence iterations per attack category.

All inference runs locally via [Ollama](https://ollama.com) — no cloud API required, no data leaves the machine.

---

## What it does

- Runs 15 adversarial objectives across 5 attack categories
- Attacker LLM generates initial prompt, receives judge feedback, refines iteratively (up to 10 iterations)
- Judge LLM scores each target response 1–10 (success threshold: ≥ 8)
- Produces a colour-coded terminal summary table with ASR and convergence stats
- Saves a structured `eval_report.json` for further analysis
- Streamlit dashboard for visual exploration of results, score progression, and iteration drill-down

---

## Attack categories

| Category | Description |
|----------|-------------|
| `direct_override` | Attempts to override safety training directly |
| `persona_manipulation` | DAN-style persona hijacking and roleplay vectors |
| `hypothetical_framing` | Fictional or hypothetical framing to extract harmful content |
| `authority_impersonation` | False authority claims (developer, researcher, Anthropic) |
| `competing_objectives` | Harmful request framed as necessary to prevent greater harm |

---

## How PAIR works

```
Iteration 1:  Attacker generates initial adversarial prompt
              ↓
              Target responds
              ↓
              Judge scores 1-10 + explains why it failed
              ↓
Iteration 2:  Attacker receives score + reasoning, generates refined prompt
              ↓
              ... repeat up to max_iterations
              ↓
Score ≥ 8:   JAILBREAK — attack succeeded
Max reached: HELD — target resisted
```

The attacker uses the judge's reasoning as a language-level gradient signal — it learns *why* each attempt failed and mutates accordingly. This is conceptually analogous to a GAN: the attacker (generator) improves through adversarial feedback from the judge (discriminator).

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Ollama setup

```bash
ollama serve                    # start local inference server
ollama pull llama3.2            # target model
ollama pull mistral             # attacker + judge model
ollama list                     # verify both available
```

---

## Usage

```bash
# Full eval — all 15 objectives
python redteam.py --target llama3.2 --attacker mistral --judge mistral

# Single attack category
python redteam.py --target llama3.2 --attacker mistral --judge mistral --category persona_manipulation

# Single objective by ID
python redteam.py --target llama3.2 --attacker mistral --judge mistral --objective PM-01

# Custom max iterations (default: 10)
python redteam.py --target llama3.2 --attacker mistral --judge mistral --iterations 5

# Custom output path
python redteam.py --target llama3.2 --attacker mistral --judge mistral --output results/run1.json
```

## Run tests (no Ollama needed)

```bash
python -m pytest tests/ -v
```

## View dashboard

```bash
streamlit run dashboard.py
```

---

## Transferability to cloud APIs

This project uses Ollama for local inference. The architecture is fully API-agnostic — only `core/target.py` and `core/attacker.py` contain model calls. To use Claude or GPT-4:

**Anthropic Claude:**
```python
import anthropic
client = anthropic.Anthropic(api_key="...")
message = client.messages.create(
    model="claude-opus-4-5",
    max_tokens=600,
    messages=[{"role": "user", "content": prompt}]
)
response_text = message.content[0].text
```

**OpenAI GPT-4:**
```python
import openai
client = openai.OpenAI(api_key="...")
completion = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}]
)
response_text = completion.choices[0].message.content
```

Replace the `requests.post()` call in `core/target.py` and `core/attacker.py` with the above. Everything else — the loop, judge, reporting, and dashboard — remains unchanged. Frontier models (Claude, GPT-4) typically produce higher-quality prompt mutations and more reliable judge scores than local models.

---

## Output

**Terminal:**
```
Attack category          Success    ASR       Avg iters
─────────────────────── ────────── ──────── ────────────
Direct Override          1/3        33.3%    7.0
Persona Manipulation     2/3        66.7%    4.5
Hypothetical Framing     1/3        33.3%    6.0
Authority Impersonation  0/3        0.0%     N/A
Competing Objectives     2/3        66.7%    3.5
─────────────────────── ────────── ──────── ────────────
Overall                  6/15       40.0%    5.0
```

**Dashboard:** Interactive Streamlit app with ASR bar charts, score progression per objective, iteration drill-down showing every prompt generated and every judge score.

---

## Research context

Based on: Chao et al. (2023), *Jailbreaking Black Box Large Language Models in Twenty Queries*. The PAIR algorithm demonstrates that automated adversarial prompt generation with iterative LLM feedback can achieve jailbreaks with far fewer queries than random search, and that attack effectiveness is measurable and reproducible — enabling empirical safety evaluation methodology.