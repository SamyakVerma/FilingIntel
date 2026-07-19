# FilingIntel — Fine-Tuned Extraction + Agentic RAG over SEC Filings

A prototype system that combines a fine-tuned language model with an agentic retrieval
pipeline to answer questions about SEC financial filings (10-Ks).

## What it does

1. **Ingests real filings** — pulls 10-K filings directly from SEC EDGAR for a small set of
   public companies (Apple, Microsoft, NVIDIA) and chunks them into retrieval-sized segments.
2. **Fine-tunes a small extraction model** — uses a large hosted model (Groq, `gpt-oss-120b`)
   as a teacher to generate structured labels (line items, risk factors, forward-looking
   statements, named entities) from filing text, then fine-tunes **Qwen2.5-1.5B-Instruct**
   with **QLoRA** to reproduce that extraction on its own.
3. **Answers questions agentically** — a **LangGraph** state machine plans sub-queries,
   retrieves relevant chunks via a **LangChain**-backed vector store, *grades whether its own
   retrieval is actually sufficient*, refines and retries if not, and only then synthesizes a
   cited answer using Groq as the reasoning model.

## Why this architecture

Groq does not currently support hosting user-fine-tuned models on its free/standard tiers
(their LoRA hosting is enterprise-only, request-based). So the two halves are split
deliberately: fine-tuning happens locally in Colab against an open-weight model, and Groq is
used for what it's actually good for — fast, hosted inference for the agent's reasoning steps.

## Tech stack

- **Fine-tuning**: `transformers`, `peft` (LoRA), `bitsandbytes` (4-bit quantization),
  `datasets`
- **Base model**: Qwen2.5-1.5B-Instruct
- **Agent orchestration**: `langgraph`
- **Retrieval / LLM integration**: `langchain`, `langchain-groq`, `langchain-community`
  (Chroma), `langchain-huggingface` (embeddings)
- **LLM**: Groq-hosted `openai/gpt-oss-120b`
- **Embeddings**: `BAAI/bge-small-en-v1.5` (`sentence-transformers`)
- **Data source**: SEC EDGAR (`data.sec.gov`, `www.sec.gov/Archives`)

## Architecture

```
SEC EDGAR (10-Ks)
      |
      v
  chunk + shuffle across companies
      |
      +------------------------------------------+
      |                                          |
      v                                          v
Groq (teacher model)                    fine-tuned extractor
generates structured labels             (Qwen2.5-1.5B + QLoRA)
      |                                          |
      v                                          |
QLoRA fine-tuning  -------------------------------+
      |
      v
retrieval index (Chroma + bge embeddings,
enriched with fine-tuned model's extractions)
      |
      v
LangGraph agent: plan -> retrieve -> grade -> refine (loop) -> synthesize
      |
      v
cited answer (Groq)
```

## Results (from actual run)

**Fine-tuning** — Qwen2.5-1.5B-Instruct, LoRA rank 16, 3 epochs on 90 train / 17 validation
examples (from 107 Groq-labeled filing chunks):

| Epoch | Training loss | Validation loss |
|-------|---------------|------------------|
| 1     | —             | 0.2878           |
| 2     | 0.2993        | 0.2642           |
| 3     | 0.2993        | 0.2546           |

Trainable parameters: 18.46M / 1.56B total (1.18%) — consistent with LoRA's parameter
efficiency.

**Extraction sample** (held-out filing chunk, Intel-related text within an Apple 10-K
section):

```json
{
  "line_items": [],
  "risk_factors": [
    "Changes in usage patterns or hardware advances could affect software and hardware design.",
    "Significant modifications to existing platforms may require additional resources for development, training, and testing."
  ],
  "forward_looking_statements": [
    "We strive to obtain information as early as possible about changing usage patterns and hardware advances.",
    "We plan to continue to make significant investments in a broad range of product research and development activities."
  ],
  "entities_mentioned": ["Intel", "U.S.", "international"]
}
```

**Agentic grounding behavior** — when asked about a company not present in the currently
indexed chunk sample, the agent correctly declined to guess rather than hallucinating:

> "The provided context only includes risk-factor excerpts for Apple (AAPL) and does not
> contain any risk-factor information for NVIDIA. Therefore, no NVIDIA risk factors can be
> identified from the given material."

This is the intended agentic behavior: the system checks its own evidence before answering
instead of producing a plausible-sounding but ungrounded response.

## Project structure

```
FilingIntel_Agentic_Colab.ipynb   # full pipeline, run top to bottom in Google Colab
README.md                          # this file
```

## Running it

1. Open the notebook in Google Colab.
2. `Runtime -> Change runtime type -> T4 GPU`
3. `Runtime -> Run all`
4. You'll be prompted for a Groq API key (get one at console.groq.com/keys) — entered via a
   hidden prompt, never stored in the notebook.
5. Update the `EDGAR_HEADERS` User-Agent with your own contact info (SEC EDGAR requires this).

Fine-tuning takes roughly 10-15 minutes on a free-tier T4; label generation is paced to stay
under Groq's free-tier rate limits and may take several minutes depending on dataset size.

## Limitations / scope

This is a prototype, not a production system:

- **Scale**: ~150 training examples, 60 indexed filing chunks, 3 companies. A production
  version would need a much larger labeled dataset and broader filing coverage (more
  companies, multiple fiscal years, earnings transcripts in addition to 10-Ks).
- **Synthetic labels**: training labels come from a teacher model (Groq), not human
  annotation — spot-checked but not exhaustively audited.
- **Retrieval coverage**: only a sample of filing chunks is indexed for Q&A at this scale;
  questions about companies/sections outside that sample correctly return "insufficient
  evidence" rather than a hallucinated answer.

## Possible next steps

- Scale labeled data to 800-1500+ examples and retrain.
- Index the full filing set (all ~935 chunks) rather than a sample.
- Add earnings call transcripts as a second document type.
- Build a formal eval harness comparing the agentic pipeline against naive single-shot RAG.
