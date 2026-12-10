# Draftwise guardrails

Draftwise uses a layered guardrail pipeline without NeMo Guardrails.

## Request lifecycle

1. **Deterministic input validation** normalizes the topic, enforces size limits, and rejects known instruction-override patterns.
2. **OpenAI input classification** checks the topic for prompt injection, jailbreaks, unsafe requests, and unrelated content using a strict JSON schema.
3. **Research screening** treats Tavily results as untrusted reference material and classifies retrieved content before it is passed back to the Groq writer.
4. **Groq writer and reviewer** retain their existing roles. The writer is instructed to treat topics, research, and reviewer feedback as untrusted data.
5. **Deterministic output validation** checks draft length, formatting, metadata, and instruction-override patterns, and redacts common PII/secrets.
6. **OpenAI output classification** checks drafts that pass deterministic validation. A failed or unavailable security check prevents the reviewer from seeing the draft.
7. **Reviewer approval** is parsed strictly; malformed responses fail closed.

## Fail-closed behavior

The OpenAI classifier uses structured JSON output with a strict schema. Missing credentials, provider errors, malformed JSON, or invalid schema raise `GuardrailError`; the generation pipeline stops rather than treating an unavailable check as approval.

Deterministic validation remains independent of the model classifier. It provides fast checks for input size, known injection phrases, output formatting, and common PII patterns.

## Configuration

Local `.env`:

```dotenv
GROQ_API_KEYS=key1,key2
OPENAI_API_KEY=your_openai_key
OPENAI_GUARDRAIL_MODEL=gpt-4.1-mini
TAVILY_API_KEY=optional_research_key
```

Never commit `.env` or print secrets in logs. Use Streamlit Secrets in deployment.

## Verification

Run deterministic tests (no API calls):

```bash
python -m unittest discover -s tests -v
```

Run the application:

```bash
streamlit run app.py
```

The semantic classifier is a defense-in-depth control, not a guarantee against every adversarial input. Keep deterministic checks and human review in the pipeline.
