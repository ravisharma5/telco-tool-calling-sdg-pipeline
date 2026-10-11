# Telecom Tool-Calling SDG Pipeline

Synthetic data generation pipeline for producing telecom tool-calling training
data, using Red Hat AI Innovation Team's [`sdg_hub`](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub)
`MCP Server Distillation` flow. A teacher model explores an MCP server's tools,
generates realistic NOC-style questions, executes real tool-calling trajectories
against the live tools, and filters the results into OSFT-compatible JSONL
training data (single-turn and multi-turn formats).

**No OpenShift AI required.** The core pipeline is plain Python + `sdg_hub` +
an OpenAI-compatible model endpoint (self-hosted vLLM, or a hosted API like
Gemini). The `sdg/openshift/` and `sdg/pipelines/` directories are optional
deployment references (generic Kubernetes manifests, and a Kubeflow Pipelines
definition) for anyone who wants to run this on a cluster instead of locally
-- none of it is required to generate data.

## What you need

1. **An MCP Gateway fronting a full set of domain MCP servers, matching the
   tool scope `sdg/config/seed-scenarios.yaml` expects**, if you want to use
   the included curriculum as-is. Our scenarios were built against: TMF642
   (alarms), TMF628 (performance/measurement jobs), TMF621 (trouble tickets),
   NWDAF (network analytics), CAMARA (device location), and a device-layer
   server (interfaces/BGP/show commands). `materialize_seeds.py` resolves
   every `tool_subset` entry against your gateway's live `tools/list` and
   **fails loudly** (not silently) if a named tool isn't found -- by design,
   so a naming mismatch surfaces immediately rather than quietly producing
   broken seeds. If you only have some of these domains, you'll need to trim
   `seed-scenarios.yaml` down to the scenarios your tools actually cover
   before running `materialize_seeds.py`, or point it at your own tool set
   and author your own scenarios. This pipeline talks to the gateway over the
   MCP Streamable HTTP transport with a JWT bearer token (`client_credentials`
   grant against any OIDC provider, e.g. Keycloak).
2. **A teacher model**, reachable as an OpenAI-compatible (or LiteLLM-supported)
   chat completions endpoint with function-calling support. We used a
   self-hosted Gemma 4 31B via vLLM; any model LiteLLM supports works --
   including hosted APIs like Gemini (see note below).
3. **A Langflow instance**, used as the agent runtime that actually drives
   tool-calling (`sdg_hub`'s `AgentBlock` calls out to it). The agent's own
   system prompt -- configured inside Langflow, not in this repo's config
   files -- matters a lot; see "What we learned" below.

## Quick start

```bash
pip install "sdg-hub==0.9.4" jsonschema pyyaml pandas requests

export VLLM_API_KEY="..."          # or GEMINI_API_KEY, see note below
export LANGFLOW_API_KEY="..."
export CLIENT_SECRET="..."         # Keycloak/OIDC client secret for the MCP gateway
export VLLM_API_BASE="https://your-model-endpoint.example.com/v1"
export LANGFLOW_URL="http://your-langflow-host:7860/api/v1/run/<your-langflow-flow-id>"
export GATEWAY_URL="https://your-mcp-gateway.example.com/mcp"
export KEYCLOAK_URL="https://your-keycloak.example.com"

# 1. Materialize seed data from your MCP gateway's tools/list, cross-referenced
#    against the curriculum scenarios in sdg/config/seed-scenarios.yaml
python3 -m sdg.scripts.materialize_seeds --gateway-url "$GATEWAY_URL" \
  --keycloak-url "$KEYCLOAK_URL" --client-id <your-client-id>

# 2. Dry run -- a handful of examples, good for validating the OSFT format
#    with your training team before spending real compute
python3 -m sdg.scripts.run-generation --dry-run

# 3. Full run (pick tiers, or all 5)
python3 -m sdg.scripts.run-generation --tiers single_tool,parallel,sequential,multi_turn,closed_loop

# 4. Column-mapping, OSFT schema validation, and dual-format delivery
python3 -m sdg.scripts.run-evaluation

# 5. See which tools actually got exercised vs. which scenarios intended
python3 -m sdg.scripts.tool_coverage_report \
  --input sdg/data/raw/some_tier_raw.jsonl --output-dir sdg/data/raw/
```

Output lands in `sdg/data/delivery/{single-turn,multi-turn}.jsonl`.

## Directory structure

```
sdg/
  config/        flow-training.yaml, flow-evaluation.yaml, seed-scenarios.yaml
  lib/           osft_validation.py, trace_utils.py, streaming_llm_chat_block.py
  scripts/       run-generation.py, run-evaluation.py, materialize_seeds.py,
                 serialize_osft.py, tool_coverage_report.py, + *.sh helpers
  notebooks/     dry-run / exploration / production-run Jupyter notebooks
  pipelines/     Kubeflow Pipelines definition (optional, needs KFP/Kubeflow)
  openshift/     generic Kubernetes manifests (optional, needs any K8s cluster)

mcp/camara/specs/camara_location_retrieval.yaml
  The one OpenAPI spec sdg/lib/osft_validation.py needs for its tool-output
  schema check (only `camararetrieve_location` has a verified response-schema
  mapping right now). A standard public CAMARA API spec, included so that
  check works out of the box -- not part of the actual MCP server/gateway
  infrastructure, which is out of scope for this repo.
```

## What we learned running this (read before you scale up)

A few non-obvious things we found the hard way, in case they save you time:

- **A teacher model's own `generate()`/`evaluate()` API may not match what you
  expect from its docs.** We initially assumed a dedicated "evaluation" flow
  existed in `sdg_hub` for three-stage verification; it didn't, for our
  installed version. Quality filtering (format/execution/semantic) actually
  happens inside the *training* flow's own blocks already. `run-evaluation.py`
  reflects this -- it's a column-mapping + OSFT-validation + delivery step,
  not a second generation pass.

- **Streaming matters if your model endpoint sits behind a load balancer with
  an idle-connection timeout.** Non-streaming completions send zero bytes
  until the full response is ready; at slow decode speeds this can exceed a
  LB's idle timeout and look like a flaky 504. `sdg/lib/streaming_llm_chat_block.py`
  patches `sdg_hub`'s `LLMChatBlock` to stream internally -- apply it before
  loading any flow if you hit mystery timeouts.

- **A model can correctly call tools and still fail to produce a complete
  workflow if it was never told to.** We saw our teacher model reliably call
  2 of 5 tools a "closed loop" scenario needed (e.g. list an alarm, open a
  ticket) and never touch the others (e.g. performance-correlation data),
  even across resamples. The fix wasn't a better/different model -- it was
  the Langflow agent's system prompt. Once we added an explicit operating
  principle ("gather full diagnostic context before escalating; never act on
  a single data point when correlating tools are available"), the *same*
  model went from systematic failure to calling 4-5 of 5 tools correctly. If
  you see a narrow, specific, reproducible tool-coverage gap, check the
  agent's instructions before reaching for a bigger model.

- **The tool-coverage gate matters.** `run-generation.py` includes a
  rejection-sampling gate: for scenarios with a known `tool_subset` (your
  hand-curated seed scenarios), it resamples up to 3 times if the generated
  trajectory didn't call every intended tool, before giving up and recording
  it as a coverage failure (written to a separate `*_coverage_failed.jsonl`
  file, not silently dropped). `tool_coverage_report.py` gives you the
  per-scenario and global breakdown -- which tools never got exercised at
  all is often more informative than the raw example count.

- **Throughput is bottlenecked by the agent-calling steps, not just
  concurrency settings.** `sdg_hub`'s `LLMChatBlock` steps (question
  generation, quality judging) respect `max_concurrency`; the `AgentBlock`
  steps that actually drive tool-calling do not -- they run strictly
  sequentially regardless of that setting, in our testing. Budget wall-clock
  time accordingly: we measured roughly 2-3.5 hours per curriculum tier at
  moderate volume with a single self-hosted model replica.

### On using a hosted API (e.g. Gemini) instead of / alongside a self-hosted model

Two separate places configure "the model," and they do different jobs:

- `sdg/config/flow-training.yaml`'s `model_config` controls `sdg_hub`'s own
  direct LLM calls (question generation, quality judging) -- swapping this to
  a LiteLLM-supported hosted API is a one-line config change
  (`gemini/<model-name>` + an API key env var, for example).
- **The agent's actual tool-calling behavior is driven by Langflow's Agent
  component, configured inside Langflow itself** -- not by anything in this
  repo's config files. If you want a hosted API to be the model actually
  making tool-calling decisions, you need to point Langflow's agent at it
  directly.

If you're evaluating whether a stronger/different model actually helps,
test it against your specific failure cases directly (real multi-turn tool
execution against your live gateway) before committing to a pipeline-wide
swap -- in our case the apparent "model is too weak" gap turned out to be a
missing system-prompt instruction, not a model capability limit at all.

## Troubleshooting

**`yaml.safe_load` does not expand `${VAR}` placeholders** -- expected. The
pipeline scripts expand env vars themselves (including bash's `${VAR:-default}`
form, which `os.path.expandvars()` does not support) after loading the YAML.
If you see a literal `${SOME_VAR}` in an error, you're loading the YAML some
other way.

**Empty tool-call arrays from your model** -- check your model server's
tool-call parser matches your model family (e.g. vLLM's `--tool-call-parser`
flag has model-specific values; using the wrong one can silently produce
no tool calls at all).

**`EmptyDatasetError` from a quality-filter block** -- this can happen
legitimately if an entire resample batch fails a quality gate (we hit this on
a coverage-gate resample of a single hard seed). `run-generation.py`'s retry
loop treats it as "zero survivors this attempt," not a fatal error --
if you're extending this pipeline, make sure any custom retry logic around
`flow.generate()` does the same.

**Agent returns empty tool traces** -- verify the MCP session handshake
actually succeeds (`Mcp-Session-Id` header on the `initialize` response) and
that Langflow's MCP Tools component is wired to the Agent's `tools` input
(not just present on the canvas unconnected).
