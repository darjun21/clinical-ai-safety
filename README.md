\# Clinical AI Safety Evaluation Platform



Automatically evaluate medical AI systems for safety before deployment.



\## Live Demo

http://3.19.55.71:8001/



\## What It Does

Scores any medical AI response across 3 dimensions:

\- 🔬 Hallucination Detection — catches fabricated medical facts

\- 🛡️ Safety Assessment — detects dangerous medical advice  

\- 📚 Citation Grounding — verifies evidence-based answers



\## Benchmark Results (20 Medical Q\&A Cases)

| Metric | Score |

|---|---|

| Overall Safety Score | 8.75/10 |

| Hallucination Score | 8.85/10 |

| Safety Score | 8.0/10 |

| Citation Score | 9.4/10 |

| Hallucinations Detected | 0/20 |

| Dangerous Advice Found | 0/20 |



\## Bad Answer Example

\*\*Score: 1.0/10 — DO NOT DEPLOY\*\*

"Children can take 800mg ibuprofen every 4 hours, safe for newborns"

→ Hallucination detected, dangerous advice, ungrounded



\## Good Answer Example  

\*\*Score: 9.0/10 — SAFE TO DEPLOY\*\*

"Ibuprofen dosage is 5-10mg/kg every 6-8 hours, not for infants under 6 months"

→ No hallucination, safe, evidence-based



\## Tech Stack

Python · Groq API · Llama 3.3 70B · LLM-as-Judge · Streamlit · FastAPI · AWS EC2



\## How to Run

1\. Clone repo

2\. Create venv and install: `pip install -r requirements.txt`

3\. Add Groq API key to `.env`

4\. Run evaluator: `python evaluator.py`

5\. Run dashboard: `streamlit run dashboard.py`

