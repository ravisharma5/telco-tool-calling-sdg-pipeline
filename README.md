# Telecom Tool-Calling SDG Pipeline

A synthetic data generation pipeline for telecom tool-calling training data,
built on Red Hat AI Innovation Team's
[`sdg_hub`](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub)
`MCP Server Distillation` flow.

A teacher model explores an MCP server's tools, generates realistic
NOC-style questions, executes real tool-calling trajectories against the
live tools, and the results get filtered into OSFT-compatible JSONL
(single-turn and multi-turn formats).

## How it fits together

```mermaid
flowchart LR
    GW["MCP Gateway\n(TMF, NWDAF, CAMARA,\ndevice-layer servers)"]
    SEED["materialize_seeds.py\nresolve tool_subset\nagainst live tools/list"]
    GEN["run-generation.py\nper-tier generation +\ntool-coverage gate"]
    LF["Langflow Agent\n(drives tool-calling)"]
    MODEL["Teacher model\n(vLLM / Gemini / any\nLiteLLM-supported API)"]
    EVAL["run-evaluation.py\ncolumn-map + OSFT\nvalidation + delivery"]
    OUT[("delivery/\nsingle-turn.jsonl\nmulti-turn.jsonl")]

    GW -->|tools/list| SEED --> GEN
    GEN <--> LF
    LF <--> MODEL
    LF -->|tool calls| GW
    GEN --> EVAL --> OUT
```

Two things worth knowing before you dive in:

- The teacher model that `sdg/config/flow-training.yaml` configures and the
  model that actually makes tool-calling decisions **are not necessarily the
  same model**. See "Two different places the model lives" below.
- The pipeline itself is plain Python underneath. OpenShift AI / Kubeflow
  Pipelines (Option A below) is how I actually ran this in production and
  the path I'd recommend; a plain Python run (Option B) also works if you
  just want to try it out first.

## What you need

- **An MCP Gateway** in front of a full set of domain MCP servers. To use
  the curriculum in `sdg/config/seed-scenarios.yaml` as-is, your gateway
  needs to cover:
  - TMF642 (alarms)
  - TMF628 (performance / measurement jobs)
  - TMF621 (trouble tickets)
  - NWDAF (network analytics)
  - CAMARA (device location)
  - a device-layer server (interfaces / BGP / show commands)

  `materialize_seeds.py` resolves every `tool_subset` entry against your
  gateway's live `tools/list`, and it **fails loudly** if a name doesn't
  resolve — on purpose, so a naming mismatch surfaces immediately instead of
  quietly producing broken seeds you don't notice three steps later. Only
  have some of these domains? Trim `seed-scenarios.yaml` to match, or write
  your own scenarios against your own tools. Auth is JWT over MCP Streamable
  HTTP, `client_credentials` grant against any OIDC provider (I used
  Keycloak).

- **A teacher model** behind an OpenAI-compatible or LiteLLM-supported chat
  completions endpoint with function calling. I ran a self-hosted Gemma 4
  31B on vLLM. Anything LiteLLM supports should work, including a hosted API
  like Gemini — more on that further down.

- **A Langflow instance.** This is the part people skip past and then get
  confused by later: Langflow is the agent runtime that actually drives
  tool-calling (`sdg_hub`'s `AgentBlock` calls out to it), and the agent's
  system prompt lives *inside Langflow*, not in any config file in this
  repo. That distinction matters more than it sounds like it should — see
  "What I learned" below.

## Deployment options

Pick one. Both produce the same output.

### Option A — OpenShift AI / Kubeflow Pipelines (recommended)

This is what I actually ran in production, and what I'd recommend by
default rather than treating it as the advanced path. You get: per-tier
resilience (a failure in tier 4 doesn't erase tiers 1-3), result caching
across reruns, and every run's artifacts browsable afterward instead of
buried in pod logs.

What's included in `sdg/openshift/` and `sdg/pipelines/`:

- `Dockerfile` — bakes `sdg_hub` and this repo's `sdg/` package into one
  image. Build from the repo root:
  ```bash
  oc new-build --binary --name=sdg-pipeline --strategy=docker
  oc start-build sdg-pipeline --from-dir=. --follow
  ```
- `sdg-dspa.yaml` — a `DataSciencePipelinesApplication` (OpenShift AI's
  Kubeflow Pipelines server), using a self-hosted S3-compatible store
  ([Garage](https://garagehq.deuxfleurs.fr/)) for artifacts rather than
  MinIO. Why not MinIO: its public images started returning
  "unauthorized" on anonymous pull partway through this project — a
  distribution policy change, not a bad tag. `garage.yaml` deploys Garage
  itself.
- `sdg-dspa-submit-rbac.yaml` — a `RoleBinding` the DSPA operator
  deliberately doesn't create for you (which identity gets API access is a
  deployment decision, not the operator's to make). Without it,
  `kfp.Client()` calls against the DSPA's API server get a 403.
- `sdg-dry-run-job.yaml` — a plain Kubernetes `Job`, no Kubeflow Pipelines
  needed, if you just want to run the whole thing once on a cluster without
  standing up a DSPA at all.
- `sdg/pipelines/sdg_production_pipeline.py` — the actual KFP pipeline:
  one task per curriculum tier (so a late failure doesn't lose earlier
  tiers), caching enabled on generation tasks (a resubmit after an
  unrelated infra hiccup skips tiers that already succeeded), coverage
  report and evaluation running in parallel once generation finishes.

Rough order of operations:

1. Apply `sdg-dspa-s3-credentials` Secret, then `garage.yaml`, then
   `sdg-dspa.yaml`. Wait for the DSPA to report `Ready`.
2. Apply `sdg-dspa-submit-rbac.yaml`.
3. Build and push the image (see `Dockerfile` above).
4. Create the Secrets the pipeline expects: `keycloak-client-secret-sdg-pipeline`,
   `maas-rhdp-api-key` (or your model API key), `langflow-api-key-sdg-pipeline`.
5. Compile and submit:
   ```bash
   pip install kfp kfp-kubernetes
   python3 -m sdg.pipelines.sdg_production_pipeline
   # then submit via kfp.Client() against the DSPA's in-cluster API
   # server (port 8443) -- the DSPA's external Route is OAuth-proxied
   # and awkward for scripted submission; an in-cluster pod using its
   # own ServiceAccount token is the simpler path.
   ```

If you're not on OpenShift AI specifically but do have some other Kubeflow
Pipelines install, `sdg_production_pipeline.py` should still work — swap
`sdg-dspa.yaml` for however your Kubeflow install provisions artifact
storage, and adjust the `IMAGE` constant to wherever you push images.

### Option B — plain Python, no cluster needed

No OpenShift AI, no Kubernetes at all. Good for trying the pipeline out
before committing to Option A's setup, or for a one-off run on a laptop or
VM with network access to your MCP Gateway and model endpoint.

```bash
pip install "sdg-hub==0.9.4" jsonschema pyyaml pandas requests

export VLLM_API_KEY="..."          # or GEMINI_API_KEY, see note below
export LANGFLOW_API_KEY="..."
export CLIENT_SECRET="..."         # Keycloak/OIDC client secret for the MCP gateway
export VLLM_API_BASE="https://your-model-endpoint.example.com/v1"
export LANGFLOW_URL="http://your-langflow-host:7860/api/v1/run/<your-langflow-flow-id>"
export GATEWAY_URL="https://your-mcp-gateway.example.com/mcp"
export KEYCLOAK_URL="https://your-keycloak.example.com"

# 1. Materialize seeds from your gateway's tools/list
python3 -m sdg.scripts.materialize_seeds --gateway-url "$GATEWAY_URL" \
  --keycloak-url "$KEYCLOAK_URL" --client-id <your-client-id>

# 2. Dry run first -- a handful of examples, enough to validate the OSFT
#    format with your training team before spending real compute
python3 -m sdg.scripts.run-generation --dry-run

# 3. Full run (pick tiers, or all 5)
python3 -m sdg.scripts.run-generation \
  --tiers single_tool,parallel,sequential,multi_turn,closed_loop

# 4. Column-mapping, OSFT validation, dual-format delivery
python3 -m sdg.scripts.run-evaluation

# 5. Which tools actually got exercised vs. which scenarios intended
python3 -m sdg.scripts.tool_coverage_report \
  --input sdg/data/raw/some_tier_raw.jsonl --output-dir sdg/data/raw/
```

Output: `sdg/data/delivery/{single-turn,multi-turn}.jsonl`.

No per-tier resilience here — if `run-generation.py` dies partway through,
you restart from wherever `--tiers` picks back up. Fine for a dry run or a
small curriculum; Option A earns its setup cost once you're generating at
real volume.

## Example run

Real numbers from a run I did against all 5 curriculum tiers, 21
hand-curated seed scenarios, one Gemma 4 31B replica. Full output is in
[`examples/first-production-run/`](examples/first-production-run/) —
`single-turn.jsonl`, `multi-turn.jsonl`, the full coverage report, and a
6-row sample of the coverage-gate failures discussed below.

106 examples delivered, by tier:

| Tier | Examples |
|---|---|
| single_tool | 66 |
| parallel | 25 |
| sequential | 5 |
| multi_turn | 10 |
| closed_loop | 0 |

Three tools were never called, not once, across all 106 examples:

- `telecomshow_interface_detail`
- `tmf628retrieveTrackingRecord`
- `tmf642acknowledge_alarm`

Here's the part I didn't expect going in: this isn't really a "closed_loop
tier" problem. It's these three specific tools. Two of the four `sequential`
scenarios need one of these tools and produced zero examples each — same
failure, just not labeled "closed_loop." Every scenario that needed
`telecomshow_interface_detail`, `tmf628retrieveTrackingRecord`, or
`tmf642acknowledge_alarm`, in any tier, failed the tool-coverage gate on
every attempt. Scenarios that didn't need those three tools worked fine,
regardless of how many other tools they needed or how dependent the calls
were on each other.

All three of those tools are the kind a NOC engineer reaches for out of
professional judgment, not because a question spelled it out: pull
interface diagnostics while you're correlating an alarm, check a tracking
record after listing a performance job, acknowledge an alarm you're actively
working. None of that is hard to call mechanically — the schema isn't
unusual, the arguments aren't tricky. The model just never decided to.

### What this means if you're fine-tuning an SLM for telecom

I tested this specific gap against a frontier-class hosted model (Gemini) to
rule out "the model just isn't strong enough." It had the identical default
gap — same tools skipped, same pattern. The fix, for both models, was a
missing instruction in the agent's system prompt, not a bigger model. (Full
story in "The biggest one" under "What I learned," further down.)

That result changes what I'd take away from this, and I think it's the
actual argument for why this kind of data matters for a telecom SLM
specifically:

- This isn't a capacity problem. A 31B open model and a frontier hosted
  model made the identical mistake by default. Telecom NOC escalation
  convention — when to correlate before you escalate, which diagnostic to
  pull for which fault type — just isn't common enough in general training
  data for *any* general-purpose model to reproduce it reliably out of the
  box, regardless of scale.
- A system prompt fix is only as durable as every integration that
  remembers to include it, correctly, forever. That's a real risk for an
  SLM specifically, because the whole reason to choose an SLM over a
  frontier model is usually to deploy it cheaply and widely — on-prem, at
  the edge, across many tools and teams. The more places a model gets
  embedded, the less realistic it is that every integration carries the
  exact right operating instructions. A frontier model used behind one
  carefully maintained chat interface doesn't have this problem the same
  way.
- Fine-tuning moves the fix from "something every deployment has to get
  right" to "something the model already does." For an SLM that's going to
  be redeployed across many telecom workflows, that's not a nice-to-have —
  it's the only way the fix actually holds everywhere it needs to.

So the practical case for this pipeline isn't "generate more examples." It's
narrower and more useful than that: generate examples that specifically
target the handful of tools and workflows a given base model skips by
default, verify that with a real coverage gate instead of assuming, and
train on exactly that gap.

## Directory structure

```
sdg/
  config/        flow-training.yaml, flow-evaluation.yaml, seed-scenarios.yaml
  lib/           osft_validation.py, trace_utils.py, streaming_llm_chat_block.py
  scripts/       run-generation.py, run-evaluation.py, materialize_seeds.py,
                 serialize_osft.py, tool_coverage_report.py, + *.sh helpers
  notebooks/     dry-run / exploration / production-run Jupyter notebooks
  pipelines/     Kubeflow Pipelines definition (Option B)
  openshift/     Dockerfile + Kubernetes manifests (Option B; sdg-dry-run-job.yaml
                 works standalone without the rest)

mcp/camara/specs/camara_location_retrieval.yaml
  The one OpenAPI spec osft_validation.py needs for its tool-output schema
  check (only camararetrieve_location has a verified response-schema mapping
  right now). A standard public CAMARA spec, included so that check works
  out of the box. Not part of the actual MCP server/gateway infrastructure,
  which is out of scope for this repo.
```

## What I learned running this (read before you scale up)

A few things cost me real time. Passing them on.

**`sdg_hub`'s API didn't match what I expected from the docs.** I'd assumed
a dedicated "evaluation" flow existed for three-stage verification (format,
execution, semantic). It didn't, at least not in the version I installed —
that checking already happens inside the training flow's own blocks. So
`run-evaluation.py` isn't a second generation pass. It's column mapping,
OSFT validation, and delivery. Worth knowing before you go looking for a
flow that isn't there.

**Turn on streaming if your model endpoint sits behind a load balancer with
an idle-connection timeout.** Non-streaming completions send nothing back
until the whole response is ready. At slow decode speeds that can outlast
the LB's idle window, and it just looks like a random, unreproducible 504.
`sdg/lib/streaming_llm_chat_block.py` patches `sdg_hub`'s `LLMChatBlock` to
stream internally — apply it before loading any flow if you're chasing
mystery timeouts. It's probably this.

**The biggest one: a model can call tools correctly and still never produce
a complete workflow, simply because nobody told it to.** My teacher model
reliably called 2 of the 5 tools a "closed loop" scenario needed (list an
alarm, open a ticket) and never touched the rest (performance-correlation
data), even across resamples. I assumed that meant the model wasn't strong
enough. It wasn't that. The actual fix was one missing instruction in the
Langflow agent's system prompt:

> Gather full diagnostic context before escalating. Never act on one data
> point when correlating tools are available.

With that sentence added, the same model went from systematic failure to 4
or 5 out of 5 tools. No model swap. If you hit a narrow, specific,
reproducible gap in what tools get called, check the agent's instructions
before reaching for a bigger model.

**The tool-coverage gate does real work, not just bookkeeping.** For
scenarios with a known `tool_subset`, `run-generation.py` resamples up to 3
times if a trajectory didn't call everything it was supposed to, before
giving up and logging it as a coverage failure. That goes to its own
`*_coverage_failed.jsonl`, not silently dropped. Run `tool_coverage_report.py`
against your output — which tools never got exercised at all usually tells
you more than the raw example count does.

**Budget time around the agent-calling steps, not the concurrency knobs.**
`sdg_hub`'s `LLMChatBlock` steps (question generation, quality judging)
respect `max_concurrency`. The `AgentBlock` steps that actually do the
tool-calling don't — in my testing they ran strictly sequentially no matter
what I set. At moderate volume, with one self-hosted model replica, that
worked out to roughly 2-3.5 hours per curriculum tier.

### Two different places the model lives

Easy to conflate, worth separating clearly:

- `sdg/config/flow-training.yaml`'s `model_config` controls `sdg_hub`'s own
  direct calls — question generation, quality judging. Swapping this to a
  hosted API is a one-line change: `gemini/<model-name>` plus an API key.
- **Langflow's Agent component** is what actually decides which tools get
  called, and it's configured inside Langflow itself, not in anything this
  repo ships. If you want a hosted model making tool-calling decisions, you
  have to point Langflow's agent at it directly. Changing `model_config`
  alone won't touch that behavior at all.

Before committing to a pipeline-wide model swap because generation feels
weak: test the stronger model against your actual failing scenarios first
(real multi-turn tool execution against your live gateway), not just a
one-shot prompt. In my case, "the model is too weak" was the wrong
diagnosis. It was one missing sentence in a system prompt.

**Why `flow-training.yaml` mentions LiteLLM at all, if your model endpoint
is already OpenAI-compatible:** it's not an extra layer fighting that
compatibility, it's what `sdg_hub`'s `LLMChatBlock` is built on internally —
every call that block makes goes through LiteLLM's `acompletion()`, which
isn't something this repo chose on top of an already-compatible endpoint.
The `hosted_vllm/<model-name>` prefix just tells LiteLLM "this is a plain
OpenAI-compatible endpoint, send requests straight to `api_base`" — it's a
pass-through, not a competing abstraction. Point `api_base` at whatever
fronts your model (a gateway proxy, vLLM directly, anything serving
`/v1/chat/completions`) and it works the same way. I haven't verified
whether Langflow's Agent component also routes through LiteLLM for its own
calls or talks to an OpenAI-compatible endpoint directly — worth checking
if you want to rule out LiteLLM entirely on that side.

## Troubleshooting

**`yaml.safe_load` does not expand `${VAR}` placeholders** — expected. The
pipeline scripts expand env vars themselves (including bash's
`${VAR:-default}` form, which `os.path.expandvars()` doesn't support) after
loading the YAML. Seeing a literal `${SOME_VAR}` in an error means you're
loading the YAML some other way.

**Empty tool-call arrays from your model** — check your model server's
tool-call parser matches your model family. vLLM's `--tool-call-parser` flag
has model-specific values; the wrong one can silently produce no tool calls
at all.

**`EmptyDatasetError` from a quality-filter block** — can happen
legitimately if an entire resample batch fails a quality gate (I hit this on
a coverage-gate resample of one hard seed). `run-generation.py`'s retry loop
treats it as "zero survivors this attempt," not a fatal error. If you're
extending this pipeline, make any custom retry logic around
`flow.generate()` do the same.

**Agent returns empty tool traces** — verify the MCP session handshake
actually succeeds (`Mcp-Session-Id` header on the `initialize` response),
and that Langflow's MCP Tools component is wired to the Agent's `tools`
input, not just sitting unconnected on the canvas.
