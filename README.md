# VeriDoc

A small question-answering app for three public Tamil Nadu scholarship documents. It answers in English or Tamil, shows the exact source text, and **checks in code that the quote the LLM gives really appears in the retrieved text**. If the evidence is not in the documents, it says `I don't know from these documents`.

```bash
git clone https://github.com/Nafeeza-25/VeriDoc.git && cd VeriDoc
python -m venv .venv
.venv\Scripts\activate              # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env              # Windows (Mac/Linux: cp .env.example .env), then paste your Gemini key after GEMINI_API_KEY=
streamlit run app.py
```

## Summary of Results

- **26-question tuning/eval set:** 17/17 quote-verified (`16/17` fully correct, `1/17` partly correct on `q10`) and 9/9 unanswerable refused with `I don't know from these documents` ([full results](docs/full_results.md))
- **Held-out sanity check (5 new questions, not used for tuning):** 4/5 correct (`2/3` answerable verified, `2/2` unanswerable refused; [details](#held-out-check-5-new-questions))
- **Unit tests:** `pytest -q` passes all 8 offline tests (no API key needed)

## Interface

![VeriDoc Streamlit UI](docs/ui.png)

## Why these documents

All three describe one scheme, the **Moovalur Ramamirtham Ammaiyar Higher Education Assurance (Pudhumai Penn) scheme**, which gives Rs 1000 a month to students who studied in government schools.

| File in `data/` | Language | What it is | Origin |
|---|---|---|---|
| `pudhumai_penn_overview_2022_en.txt` | English | Scheme overview: budget, eligibility, documents, how to apply | [Vikaspedia (C-DAC government knowledge portal)](https://schemes.vikaspedia.in/viewcontent/schemesall/state-specific-schemes/welfare-schemes-of-tamil-nadu/pudhumai-penn-scheme?lgn=en) |
| `pudhumai_penn_launch_2022_ta.txt` | Tamil | Government press release for the 5 September 2022 launch: courses covered, which years benefit, first-phase numbers | [Tamil Nadu Information and Public Relations department text on Vikaspedia Tamil](https://schemes.vikaspedia.in/viewcontent/schemesall/%E0%AE%AA%E0%AF%81%E0%AE%A4%E0%AF%81%E0%AE%AE%E0%AF%88%E0%AE%AA%E0%AF%8D%E2%80%8C-%E0%AE%AA%E0%AF%86%E0%AE%A3%E0%AF%8D%E2%80%8C-%E0%AE%A4%E0%AE%BF%E0%AE%9F%E0%AF%8D%E0%AE%9F%E0%AE%AE%E0%AF%8D?lgn=ta) |
| `pudhumai_penn_college_notice_2024_25_en.txt` | English | 2024-25 college notice: now boys and girls, government-aided Tamil-medium schools included | [Karunya Institute of Technology and Sciences 2024-25 notice (PDF)](https://www.karunya.edu/sites/default/files/img/Scholarship/TAMIL-PUDHALVAN.pdf) |

Reasons for the choice:
- **The Tamil question is a core test, not an extra.** A Tamil question must find English text, and an English question must find Tamil text. Both are in the test set.
- **The documents disagree.** The 2022 overview says the scheme is for girls from government schools. The 2024-25 notice says boys are included and so are aided Tamil-medium schools. A good answer must use the newer rule.
- They are public government information. No private or company data is used.

Documents are short (about 6,600 characters in total). Results below say what that does and does not prove.

## How it works

```
question ──► embed ──► top 3 chunks ──► score >= threshold? ──no──► "I don't know"
                                               │yes
                                               ▼
                                    LLM returns JSON: found, answer, source, quote
                                               │
                              found = false ──► "I don't know"
                                               │
                         quote appears in a retrieved chunk? ──► Verified / Unverified badge
```

| Part | Choice | Why |
|---|---|---|
| Chunking | about 500-character windows, 100 overlap, snapped to sentence or word edges | Best of three sizes tried (see below) |
| Embeddings | `intfloat/multilingual-e5-small`, runs locally on CPU | Free, 100 languages including Tamil, one model for both languages |
| Vector store | a numpy matrix, searched by dot product | 18 vectors. Exact search is one line, nothing to install. FAISS only pays off at far larger scale |
| LLM | Gemini `gemini-3.5-flash-lite` (free tier), temperature 0 | Free, handles Tamil. Groq and local Ollama also work by editing `.env` |
| Interface | Streamlit app and a command-line script | Streamlit shows the chunks, scores and badge |
| Framework | none (no LangChain) | About 200 lines in total, so each step can be read and explained |

All settings (chunk size, overlap, top k, threshold, prompt, models) are in `config.py`.

## Why VeriDoc is Different

Many RAG demos rely only on a prompt saying "do not guess". VeriDoc enforces two separate checks in code:

- **Refusal gates (`pipeline.py`):** If the top retrieval score falls below `0.76`, or if the LLM returns `"found": false`, the app returns `I don't know from these documents`.
- **Quote verification (`verify.py`):** Whenever the LLM does answer, it must return an exact supporting quote in the passage's own language. `verify.py` normalizes case, Unicode punctuation/symbols, and whitespace, then checks whether that quote appears verbatim in one of the retrieved chunks. If not, the UI flags the result with an **Unverified answer** warning badge instead of presenting it as verified.

The quote check does not prove the answer logically follows from the quote, but it proves the citation exists in the retrieved text rather than being invented or stitched across chunks.

## Task Checklist

| Requirement from the brief | Where it is implemented in VeriDoc |
|---|---|
| Load documents and split into chunks | `ingest.py` (500-character chunks, 100-character overlap) |
| Create embeddings with a free option | `store.py` using `intfloat/multilingual-e5-small` (local CPU, free) |
| Store chunks in a vector store / in-memory list | In-memory NumPy matrix + dot-product search (`store.py`) |
| Retrieve top 3 chunks and send to an LLM | `pipeline.py` (top-3 retrieval + threshold) and `llm.py` (Gemini free tier / Groq / Ollama) |
| Show answer + source (document name + chunk text) | Streamlit UI (`app.py`) and CLI (`cli.py`) |
| Say `I don't know from these documents` if not found | Threshold gate + LLM `found` flag (`pipeline.py`), backed by `verify.py` |
| Provide a CLI or simple UI | Both: `streamlit run app.py` and `python cli.py "question"` |
| README: install and run steps | `Run it` section |
| README: documents, embedding model, vector store, LLM, and why | `Why these documents` and `How it works` sections |
| README: table of test questions, answers, correctness | `Test questions` section (6 examples + `docs/full_results.md`) |
| README: one thing that didn't work well and how to improve | `What didn't work well, and what I tried` section |
| Bonus: Tamil question | `Test questions` (#3 and #4) and `Bonus 1: Tamil` |
| Bonus: chunk size comparison | `Bonus 2: chunk size 300 vs 500 vs 800` |

## Run it

Needs Python 3.10 or newer. The first run downloads the embedding model (about 470 MB).

1. Create a free key at Google AI Studio.
2. Copy `.env.example` to `.env` (`copy .env.example .env` on Windows, `cp .env.example .env` on Mac/Linux) and paste the key after `GEMINI_API_KEY=`. `.env` is listed in `.gitignore` and is never committed.
3. `pip install -r requirements.txt`
4. `streamlit run app.py`, or `python cli.py "Can boys also receive this scholarship?"`

Reproduce the numbers in this README:

```bash
python evaluate.py retrieval          # no API key needed; also writes docs/threshold.png
python evaluate.py answers            # full pipeline on all 26 questions
python evaluate.py answers --size 800 --overlap 160
python evaluate.py report             # markdown table of the answers
pip install -r requirements-dev.txt && pytest -q   # unit tests; no API key needed
```

## Test questions

The test set is `eval/questions.json`: 26 questions, 17 answerable and 9 not in the documents (several sound in scope but are not stated, such as the bank that issues debit cards). Six of them:

| # | Question | App answer | Status | Correct? |
|---|---|---|---|---|
| 1 | What is the budget allocation of the scheme? | Rs 698 crore | verified | Yes |
| 2 | Can boys also receive this scholarship? | Yes, for the 2024-2025 period, the scheme includes both boys and girls pursuing undergraduate programmes. | verified, quote found in the 2024-25 notice | Yes. It used the newer rule over the 2022 overview, though it did not mention the change |
| 3 | How many college students were to benefit in the first phase on the launch day? | 67,000 college students | verified, quote found in the **Tamil** press release | Yes (English question, Tamil source) |
| 4 | இத்திட்டத்தில் சேர என்னென்ன ஆவணங்கள் தேவை? (What documents are needed to join?) | ஆதார் அட்டை அல்லது வாக்காளர் ஐடி, வசிப்பிடச் சான்றிதழ், 10 மற்றும் 12 ஆம் வகுப்பு மார்க் ஷீட், இடமாற்றச் சான்றிதழ், வங்கி பாஸ்புக், குடும்ப வருமானச் சான்றிதழ். | verified, quote found in the **English** overview | Yes (Tamil question, English source, Tamil answer) |
| 5 | Which bank issues the debit cards given to students? | I don't know from these documents | declined by the LLM | Yes. The documents mention debit cards but no bank |
| 6 | What is the maximum family income allowed to qualify? | I don't know from these documents | declined by the LLM | Yes. An income certificate is required but no limit is given |

All 26 answers are in [docs/full_results.md](docs/full_results.md). Summary at the default setting: 16 of 17 answerable questions fully correct, 1 partly correct (see failures), 9 of 9 unanswerable questions refused, every answer verified.

This is from one run (`eval/results/answers_500_ov100.json`). LLM outputs are not fully repeatable even at temperature 0, so read the numbers as indicative.

## Bonus 1: Tamil

Rows 3 and 4 above, plus four more Tamil questions in the test set (amount, covered courses, launch date, "last date to apply" which is correctly refused). The answer language is chosen in code: if the question contains Tamil letters, the prompt asks for Tamil, otherwise English.

## Bonus 2: chunk size 300 vs 500 vs 800

Right chunk in the top 3 (retrieval only) and results of the full pipeline on the same 26 questions:

| Chunk size / overlap | Chunks | Hit@1 | Hit@3 | Answerable, verified and answered | Unanswerable refused | Notes |
|---|---|---|---|---|---|---|
| 300 / 60 | 29 | 9/17 | 13/17 | 15/17 | 8/9 | Wrongly refused 2 answerable; answered one unanswerable question |
| **500 / 100** | 18 | **12/17** | **17/17** | **17/17** | **9/9** | Chosen |
| 800 / 160 | 12 | 9/17 | 15/17 | 14/17 | 9/9 | Wrongly refused 2; one answer was flagged **Unverified** |
| 500 / 250 | 26 | 9/17 | 15/17 | 16/17 | 9/9 | Fixes the list problem below but loses other questions |

Reading: 300-character chunks cut facts in half, so the right sentence often is not in the top 3. 800-character chunks mix several facts, which pushes the right chunk down and gives the LLM more room to stitch text together. In the 800 / 160 run the model stitched a quote across two overlapping chunks, so no single chunk contained it and the verifier flagged it as Unverified. I included 500 as the middle option, so the honest statement is "best of the three sizes I tried", on 26 questions.

## The "I don't know" threshold, set from data

I plotted the top retrieval score for every test question.

![Top-1 scores for answerable and unanswerable questions](docs/threshold.png)

Answerable questions scored 0.776 to 0.878 and unanswerable ones 0.748 to 0.866. They overlap almost completely, because all questions are about the same scheme. Only the off-topic one (capital of Mars) falls below the answerable range. So the threshold is set just below the lowest answerable score, **0.76**, and on its own it blocks just 1 of 9 unanswerable questions.

Note that these same 26 questions were used to pick both the 500/100 chunk size and the 0.76 threshold, so the 17/17 and 9/9 results are tuned on the test set rather than measured on a held-out split.

The lesson: a similarity threshold catches off-topic questions, not questions that sound in scope. The other 8 were refused by the LLM's `found` flag. The quote check is the second guard when the LLM does answer.

## Held-out check (5 new questions)

To check behaviour without test-set tuning, I wrote 5 new questions (`eval/heldout_questions.json`) directly from the documents before running them once at default settings (`500/100`, `0.76` threshold, no retuning afterward; `eval/results/heldout_500_ov100.json`). Five questions is a small sanity check, not a benchmark.

| id | Type | Question | App answer | Status | Top score | Correct? |
|---|---|---|---|---|---|---|
| h01 | Answerable (EN) | How many government school girl students enrolling in engineering courses under the 7.5 percent reservation in 2022 were expected to receive the assistance? | `9,981 government school girl students` | verified | 0.9136 | Yes |
| h02 | Answerable (cross-doc) | Are students who studied in Corporation Schools eligible for the scheme? | `I don't know from these documents` | declined_by_model | 0.8289 | No (false refusal) |
| h03 | Answerable (TA) | புதுமைப் பெண் திட்ட தொடக்க விழா சென்னையில் எந்தக் கல்லூரி வளாகத்தில் நடைபெற்றது? | `பாரதி மகளிர் கல்லூரி வளாகத்தில்` | verified | 0.8449 | Yes |
| h04 | Unanswerable (in-scope) | What is the maximum age limit to apply for the Pudhumai Penn scheme? | `I don't know from these documents` | declined_by_model | 0.8515 | Yes |
| h05 | Unanswerable (off-topic) | Who won the 2024 ICC Men's T20 World Cup? | `I don't know from these documents` | declined_by_model | 0.7674 | Yes |

**What I found (4/5):**
- `h02` was missed because all three retrieved chunks came from the 2022 overview (`pudhumai_penn_overview_2022_en.txt`), while `Corporation Schools` is only listed in the 2024–25 notice (`pudhumai_penn_college_notice_2024_25_en.txt`). Because the retrieved passages did not mention Corporation Schools, the model refused rather than guessing. Two untested fixes that would likely help: adding keyword/BM25 matching alongside dense embeddings, or guaranteeing at least one chunk from each document when the corpus is small.
- `h05` (an unseen off-topic question) scored `0.7674`, just above the `0.76` threshold tuned on the original 26 questions, so the threshold did not block it; the LLM's `found` gate still caught and refused it.

## What didn't work well, and what I tried

1. **A list split across two chunks.** "Which courses does the scheme cover?" (Tamil) returns only part of the list: the course list in the press release is cut between chunks, and the top 3 held only the second half. That is the one partly correct answer (row q10).
   - I tried raising overlap from 100 to 250. It repaired that answer, but lowered Hit@3 from 17 to 15 and made one previously correct answer a wrong refusal, so I did not adopt it.
   - What I would do next: splitting on whole sentences or paragraphs first instead of fixed character windows, or adding the neighbouring chunks of the best hit before calling the LLM.
2. **Answer language.** Early runs answered two English questions in Tamil because the source passage was Tamil. Rewording the prompt did not help. Choosing the language in code (check for Tamil letters, then tell the model) did: no English question was answered in Tamil in the next run.
3. **The score threshold alone is weak** (previous section). Next I would add keyword matching alongside embeddings. Tamil words carry suffixes, so that needs a stemmer or subword tokenizer first.

## Limits

- Three short documents, 26 hand-written questions. The retrieval "hit" test uses evidence strings I chose, so it is a sanity check, not a benchmark.
- The quote check shows the quote exists, not that the answer is right.
- Facts come from public portals. Check anything important on the official Tamil Nadu site.
- Passages are treated as evidence, not instructions (stated in the system prompt), but I did not test prompt-injection attacks.

## Layout

```
app.py  cli.py        interfaces
config.py             every setting and the system prompt
ingest.py             load and chunk
store.py              embeddings and search
llm.py                Gemini / Groq / Ollama calls
verify.py             quote check
pipeline.py           threshold, LLM, verification
evaluate.py           retrieval sweep, full runs, report
data/  eval/  docs/   documents, test questions and results, chart and tables
tests/                unit tests that need no API key
```

## Project Context

Built in December 2026 as a focused, inspectable RAG prototype (~200 lines of core Python) centered on answering strictly from a small set of public English and Tamil documents, verifying citations in code, and keeping every component simple enough to explain and modify live.
