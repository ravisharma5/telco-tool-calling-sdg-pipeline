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

First, an MCP Gateway in front of a full set of domain MCP servers. If you
want to use the curriculum in `sdg/config/seed-scenarios.yaml` as-is, your
gateway needs to cover the same ground ours did: TMF642 (alarms), TMF628
(performance/measurement jobs), TMF621 (trouble tickets), NWDAF (network
analytics), CAMARA (device location), and a device-layer server for
interfaces/BGP/show commands. `materialize_seeds.py` resolves every
`tool_subset` entry against your gateway's live `tools/list`, and it fails
loudly, not silently, if a tool name doesn't resolve. That's deliberate: a
naming mismatch should blow up immediately instead of quietly producing
broken seeds you don't notice until three steps later. If you only have some
of these domains, trim `seed-scenarios.yaml` down to what your tools
actually cover, or write your own scenarios against your own tool set.
Authentication is JWT over MCP Streamable HTTP, `client_credentials` grant
against whatever OIDC provider you use (we used Keycloak).

Second, a teacher model behind an OpenAI-compatible or LiteLLM-supported
chat completions endpoint with function calling. We ran a self-hosted Gemma
4 31B on vLLM; anything LiteLLM supports should work, including a hosted API
like Gemini (more on that below).

Third, a Langflow instance. This is the part people skip past and then get
confused by later — Langflow is the agent runtime that actually drives
tool-calling (`sdg_hub`'s `AgentBlock` calls out to it), and the agent's
system prompt lives *inside Langflow*, not in any config file in this repo.
That distinction matters more than it sounds like it should. See "What we
learned" below.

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

A handful of things cost us real time. Passing them on so they don't cost you the same.

`sdg_hub`'s own API didn't match what we expected from its docs. We'd
assumed there was a dedicated "evaluation" flow for three-stage verification
(format, execution, semantic). There wasn't, at least not for the version we
installed — that checking already happens inside the training flow's own
blocks. So `run-evaluation.py` isn't a second generation pass; it's column
mapping, OSFT validation, and delivery. Worth knowing before you go looking
for a flow that doesn't exist.

If your model endpoint sits behind a load balancer with an idle-connection
timeout, turn on streaming or you'll chase a ghost. Non-streaming completions
send nothing back until the whole response is ready. At slow decode speeds
that can outlast the LB's idle window, and it just looks like a random,
unreproducible 504. `sdg/lib/streaming_llm_chat_block.py` patches `sdg_hub`'s
`LLMChatBlock` to stream internally. Apply it before loading any flow if
you're seeing mystery timeouts. It's probably this.

Here's the one that actually surprised us. A model can call tools correctly
and still never produce a complete workflow, simply because nobody told it
to. Our teacher model reliably called 2 of the 5 tools a "closed loop"
scenario needed (list an alarm, open a ticket) and never touched the rest
(performance-correlation data), even across resamples. We assumed that meant
the model wasn't strong enough. It wasn't that. The actual fix was one
missing instruction in the Langflow agent's system prompt: gather full
diagnostic context before escalating, never act on one data point when
correlating tools exist. With that sentence added, the same model went from
systematic failure to 4 or 5 out of 5 tools. No model swap. So if you hit a
narrow, specific, reproducible gap in what tools get called, check the
agent's instructions before you reach for a bigger model.

The tool-coverage gate in `run-generation.py` is doing real work, not just
bookkeeping. For scenarios with a known `tool_subset`, it resamples up to 3
times if a trajectory didn't call everything it was supposed to, and only
then gives up and logs it as a coverage failure. That goes to its own
`*_coverage_failed.jsonl` file rather than getting silently dropped. Run
`tool_coverage_report.py` against your output when you're done. Which tools
never got exercised at all usually tells you more than the raw example
count.

Budget your time around the agent-calling steps, not the concurrency knobs.
`sdg_hub`'s `LLMChatBlock` steps (question generation, quality judging)
respect `max_concurrency`. The `AgentBlock` steps that actually do the
tool-calling don't. In our testing they ran strictly sequentially no matter
what we set. At moderate volume, with one self-hosted model replica, that
worked out to roughly 2-3.5 hours per curriculum tier.

### Using a hosted API (Gemini or similar) instead of a self-hosted model

There are two different places "the model" lives here, and they're easy to
conflate. `sdg/config/flow-training.yaml`'s `model_config` controls
`sdg_hub`'s own direct calls: question generation, quality judging. Swapping
that to a hosted API is a one-line change (`gemini/<model-name>` plus an API
key). But the thing that actually decides which tools get called is
Langflow's Agent component, configured inside Langflow itself, not in
anything this repo ships. If you want a hosted model making the tool-calling
decisions, you have to point Langflow's agent at it directly. Changing
`model_config` alone won't touch that behavior.

And before you commit to a pipeline-wide model swap because generation feels
weak: test the stronger model against your actual failing scenarios first,
with real multi-turn tool execution against your live gateway. In our case
the "the model is too weak" diagnosis was wrong. It was one missing sentence
in a system prompt.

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
