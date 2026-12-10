# Draftwise guardrails

## Request lifecycle

1. **Deterministic topic validation** normalizes input, enforces size limits, and rejects known instruction-override patterns.
2. **NeMo input rails** run before Groq generation. Colang 1.0 intent flows classify prompt injection, unrelated requests, and unsafe assistance. A systematic Python action checks PII and secrets on every input.
3. **Research screening** treats Tavily results as untrusted data. Retrieved text is checked by input rails before it is wrapped as reference-only content and sent back to the writer.
4. **Groq writer** generates the post. Topic, retrieved research, and reviewer feedback are explicitly treated as untrusted data in the writer prompt.
5. **Deterministic draft validation** normalizes content, checks length/paragraph/hashtag/reviewer-metadata rules, and redacts common PII patterns.
6. **NeMo output rails** inspect the actual assistant draft using `LLMRails.check()` with an assistant-role message. A systematic action checks sensitive data; Colang output flows screen unsafe generated content and instruction-injection text.
7. **Groq reviewer** only receives a draft after output checks pass. Malformed reviewer verdicts fail closed.

## NeMo structure

The implementation follows the webinar's three-part Colang structure:

- `define user` / `define bot` intents with representative utterances
- `define flow` rules that refuse and stop
- YAML `rails.input.flows` and `rails.output.flows` for systematic actions
- Python `@action(is_system_action=True)` functions registered on each `LLMRails` instance

Input and research payloads are checked as user messages. Generated drafts are checked as assistant messages, so NeMo executes genuine output rails rather than pretending an output check is an input check.

## Fail-closed behavior

Only `RailStatus.PASSED` is accepted. `BLOCKED`, `MODIFIED`, unexpected statuses, timeouts, and provider/configuration errors do not permit generation to continue. A blocked draft is replaced with a withholding notice and is never sent to the reviewer.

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

Unit tests (no API calls):

```bash
python -m unittest discover -s tests -v
```

Live NeMo smoke checks (uses the configured OpenAI guard model):

```bash
python scripts/smoke_nemo_guardrails.py
```

The live smoke script checks safe and blocked examples across topic input, retrieved research, and generated-draft output. Semantic LLM classification is probabilistic; these tests are regression checks, not proof that every adversarial input will be detected. Keep deterministic checks and human review in the pipeline.
