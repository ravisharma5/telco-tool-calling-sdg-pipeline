# Telecom Tool-Calling SDG Pipeline

A synthetic data generation machenism for telecom tool-calling training. The pipeline uses the Red Hat AI Innovation Team's [`sdg_hub`](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub) `MCP Server Distillation` flow.

A teacher model explores an MCP server's tools, generates realistic NOC-style questions, executes real tool-calling trajectories against the live tools, and the results get filtered into OSFT-compatible JSONL (single-turn and multi-turn formats).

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

- The model named in `sdg/config/flow-training.yaml` and the model that chooses tools can be different. See "Two places the model is configured".
- The scripts are plain Python. I ran them on OpenShift AI / Kubeflow Pipelines (Option A), and I'd do that again for a real curriculum. Option B is the same scripts on a laptop, which is enough for a first look.

## What you need

### MCP Gateway
The gateway has to front the domain MCP servers. `sdg/config/seed-scenarios.yaml` assumes these are present:

- TMF642 (alarms)
- TMF628 (performance / measurement jobs)
- TMF621 (trouble tickets)
- NWDAF (network analytics)
- CAMARA (device location)
- a device-layer server (interfaces, BGP, show commands)

  `materialize_seeds.py` resolves every `tool_subset` entry against your
  gateway's live `tools/list`, and it **fails loudly** if a name doesn't
  resolve, on purpose, so a naming mismatch surfaces immediately instead of
  quietly producing broken seeds you don't notice three steps later. Only
  have some of these domains? Trim `seed-scenarios.yaml` to match, or write
  your own scenarios against your own tools. Auth is JWT over MCP Streamable
  HTTP, `client_credentials` grant against any OIDC provider (I used
  Keycloak).

- **A teacher model** behind an OpenAI-compatible or a chat completions endpoint with function calling. I ran a self-hosted Gemma 4 31B on vLLM. Anything LiteLLM supports should work, including a hosted API like Gemini — more on that further down.

### Teacher model

An OpenAI-compatible or a chat completions endpoint with function calling. I used a self-hosted Gemma 4 31B on vLLM. A hosted API such as Gemini works too. The model split is described further down.

### Langflow

Langflow is the agent that calls the tools. `sdg_hub`'s `AgentBlock` talks to it. The system prompt is stored in Langflow. Paste `sdg/config/langflow-agent-system-prompt.md` into your Agent component's `system_prompt` field to start from the same prompt this pipeline used — see "One missing prompt line" under "What I learned" for a telecom-specific addition I tried there that didn't actually hold up, so you don't repeat the experiment.

## Deployment

Both options write the same files.

### Option A: OpenShift AI / Kubeflow Pipelines

This is what I ran. A failure in tier 4 leaves tiers 1-3 on disk. Generation tasks are cached, so a resubmit after an infra problem skips tiers that already finished. Artifacts stay in object storage, which is easier to inspect than pod logs.

`sdg/openshift/` and `sdg/pipelines/` contain:

- `Dockerfile` packs `sdg_hub` and this repo's `sdg/` package into one image. Build from the repo root:

  ```bash
  oc new-build --binary --name=sdg-pipeline --strategy=docker
  oc start-build sdg-pipeline --from-dir=. --follow
  ```

- `sdg-dspa.yaml` is a `DataSciencePipelinesApplication`, OpenShift AI's Kubeflow Pipelines server. Artifacts go to [Garage](https://garagehq.deuxfleurs.fr/), a self-hosted S3 store, via `garage.yaml`. I moved off MinIO after its public images started returning "unauthorized" on anonymous pull. That was a distribution policy change midway through the project.

- `sdg-dspa-submit-rbac.yaml` is a `RoleBinding`. The DSPA operator will not create it, because it doesn't decide which identity may call the API. Without the binding, `kfp.Client()` gets a 403.

- `sdg-dry-run-job.yaml` is a plain Kubernetes `Job`. Use it for a single cluster run when you don't want a DSPA.

- `sdg/pipelines/sdg_production_pipeline.py` is the pipeline. One task per curriculum tier, so a late failure keeps the earlier tiers. Generation tasks have caching on. After generation, the coverage report and evaluation run in parallel.

Order I used:

1. Apply the `sdg-dspa-s3-credentials` Secret, then `garage.yaml`, then `sdg-dspa.yaml`. Wait until the DSPA reports `Ready`.
2. Apply `sdg-dspa-submit-rbac.yaml`.
3. Build and push the image (`Dockerfile` above).
4. Create the Secrets the pipeline reads: `keycloak-client-secret-sdg-pipeline`, `maas-rhdp-api-key` (or your model API key), and `langflow-api-key-sdg-pipeline`.
5. Compile and submit:

   ```bash
   pip install kfp kfp-kubernetes
   python3 -m sdg.pipelines.sdg_production_pipeline
   # Submit with kfp.Client() to the DSPA's in-cluster API server
   # on port 8443. The external Route sits behind an OAuth proxy,
   # which makes scripted submission awkward. An in-cluster pod
   # using its own ServiceAccount token is simpler.
   ```

On a Kubeflow Pipelines install that isn't OpenShift AI, `sdg_production_pipeline.py` should still run. Replace `sdg-dspa.yaml` with your artifact storage, and set the `IMAGE` constant to the registry you push to.

### Option B: plain Python

No cluster. Fine for a first run on a laptop or VM that can reach the MCP Gateway and the model endpoint. Once tiers take hours, Option A's cache and per-tier tasks are worth the setup.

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

# 2. Dry run first. A handful of examples is enough to check the OSFT
#    format with the training team before you spend real compute.
python3 -m sdg.scripts.run-generation --dry-run

# 3. Full run. Pass the tiers you want, or all 5.
python3 -m sdg.scripts.run-generation \
  --tiers single_tool,parallel,sequential,multi_turn,closed_loop

# 4. Column mapping, OSFT validation, dual-format delivery
python3 -m sdg.scripts.run-evaluation

# 5. Which tools were actually called, against what the scenarios asked for
python3 -m sdg.scripts.tool_coverage_report \
  --input sdg/data/raw/some_tier_raw.jsonl --output-dir sdg/data/raw/
```

Output goes to `sdg/data/delivery/{single-turn,multi-turn}.jsonl`.

If `run-generation.py` dies partway, start again with `--tiers` set to whatever is left. That's fine for a dry run. It gets old at full volume.

## Example run

From a run I did: all 5 curriculum tiers, the 21 scenarios in `seed-scenarios.yaml`, one Gemma 4 31B replica. Files are in [`examples/first-production-run/`](examples/first-production-run/): `single-turn.jsonl`, `multi-turn.jsonl`, the coverage report, and a 6-row sample of the coverage-gate failures.

106 examples came out:

| Tier | Examples |
|---|---|
| single_tool | 66 |
| parallel | 25 |
| sequential | 5 |
| multi_turn | 10 |
| closed_loop | 0 |

Three tools were never called in any of those 106 examples:

- `telecomshow_interface_detail`
- `tmf628retrieveTrackingRecord`
- `tmf642acknowledge_alarm`

I first read the zero in `closed_loop` as a broken tier. The misses line up with those three names, and they show up in other tiers too. Two of the four `sequential` scenarios need one of them and also produced nothing. Every scenario that listed any of the three failed the coverage gate on every attempt. Scenarios that left them out completed, including ones with several dependent calls.

A NOC engineer pulls interface detail while correlating an alarm, checks a tracking record after listing a performance job, and acknowledges an alarm they're already working. The question doesn't have to name the tool. The schemas and arguments are ordinary. The model still never called them.

### What this means if you're fine-tuning an SLM for telecom

I tested this specific gap against a frontier model (Gemini) to rule out "the model just isn't strong enough." It had the identical default gap, same tools skipped, same pattern. My first theory was a missing instruction in the agent's system prompt, not a bigger model — I tried that fix twice, against the real pipeline, and neither version held up. Full story in "One missing prompt line" under "What I learned," further down, but the short version: **this gap didn't respond to system-prompt engineering with either model.** Two different instructions, one scoped and one unconditional, both failed to close it — and the unconditional one broke three previously-reliable scenarios in other tiers while fixing nothing.

That's a more interesting result than "the fix worked," honestly. It means:

- This isn't a capacity problem. A 31B open model and a frontier hosted
  model made the identical mistake by default, and neither could be
  reliably talked out of it with agent instructions. Telecom NOC escalation
  convention — when to correlate before you escalate, which diagnostic to
  pull for which fault type — isn't common enough in general training data
  for *any* general-purpose model to reproduce it reliably out of the box,
  regardless of scale or prompting.
- It's also not a prompting problem, at least not one I could solve. The
  instruction either didn't fire reliably (sdg_hub's own question-generation
  step doesn't consistently phrase investigative scenarios as investigative,
  so a scoped instruction's precondition often never triggers) or, made
  unconditional to force it to fire, actively taught the model to pad
  simple, explicit-step tasks with tool calls nobody asked for.
- A system prompt fix, even a working one, is only as durable as every
  integration that remembers to include it, correctly, forever. That's a
  real risk for an SLM specifically, because the whole reason to choose an
  SLM over a frontier model is usually to deploy it cheaply and widely
  on-prem, at the edge, across many tools and teams. The more places a
  model gets embedded, the less realistic it is that every integration
  carries the exact right operating instructions.
- Fine-tuning moves the fix from "something every deployment has to get
  right" to "something the model already does." Given prompting didn't
  close this gap on either model tested, fine-tuning (with training data
  from a teacher that *can* do this reliably) looks like the actual next
  step, not a nice-to-have.

So the practical case for this pipeline is: generate examples that
specifically target the handful of tools and workflows a given base model
skips by default, verify that with a real coverage gate instead of
assuming, and — where the gap doesn't close with the current teacher, as
happened here — swap in a stronger teacher for exactly those scenarios
rather than trying to prompt your way out of it. That's the concrete ask:
a stronger teacher (or multi-turn access to one) scoped to `closed_loop`'s
TMF628/NWDAF performance-correlation workflow and the device-layer
disambiguation gap (`telecomshow_interface_detail` vs. similar-sounding
tools), not a general capacity upgrade across the board.

## Directory structure

```
sdg/
  config/        flow-training.yaml, flow-evaluation.yaml, seed-scenarios.yaml,
                 langflow-agent-system-prompt.md
  lib/           osft_validation.py, trace_utils.py, streaming_llm_chat_block.py
  scripts/       run-generation.py, run-evaluation.py, materialize_seeds.py,
                 serialize_osft.py, tool_coverage_report.py, *.sh helpers
  notebooks/     dry-run, exploration, and production-run notebooks
  pipelines/     Kubeflow Pipelines definition (Option A)
  openshift/     Dockerfile and Kubernetes manifests (Option A).
                 sdg-dry-run-job.yaml can run on its own.

mcp/camara/specs/camara_location_retrieval.yaml
```

`osft_validation.py` needs that OpenAPI file for its tool-output schema check. Right now only `camararetrieve_location` has a verified response-schema mapping. The spec is a public CAMARA document, included so the check works without extra setup. The MCP servers and the gateway are outside this repo.

## What I learned running this

These are the ones that cost me time.

### No separate eval flow

I expected `sdg_hub` to ship an evaluation flow for format, execution, and semantic checks. In the version I installed, those checks already run inside the training flow. `run-evaluation.py` maps columns, validates OSFT, and writes the delivery files.

### Stream if a load balancer is in front of the model

A non-streaming completion stays quiet until the whole response is ready. Slow decode can outlast the balancer's idle timeout, and the symptom is a 504 that a retry doesn't reproduce. `sdg/lib/streaming_llm_chat_block.py` patches `sdg_hub`'s `LLMChatBlock` so it streams internally. Import that before you load a flow. When I chased random 504s, this was the cause.

### One missing prompt line (that turned out not to be the fix)

On closed-loop scenarios the teacher model called 2 of the 5 tools it was supposed to: list an alarm, open a ticket. It left the performance-correlation calls alone, including across resamples. My first theory was a missing instruction in the Langflow agent's system prompt — it had nothing telling it when to keep investigating versus act immediately. I validated this against a single, hand-picked, already-investigative question replayed through a live multi-turn loop against both Gemma 4 and Gemini: adding one line ("gather full diagnostic context before escalating, never act on one data point when correlating tools are available") took both models from 2/5 to 4-5/5 tools on that specific question. Looked like a clean win.

It wasn't, once tested against the real pipeline instead of one replayed question. Two attempts:

**Attempt 1 — scoped to tasks that imply investigation**, with an explicit carve-out for tasks that give exact steps (to protect `single_create_trouble_ticket`-style scenarios from picking up unneeded tool calls):

> **Investigating network issues**
> - When a task asks you to detect, correlate, diagnose, or investigate a problem (rather than listing the exact steps to take), check every diagnostic domain that could be relevant before you conclude or escalate — alarms, performance/analytics data, and device/interface-level details are often independent signals that corroborate or rule out each other. Do not stop at the first tool that returns a plausible signal (e.g. an alarm) if the task implies a broader investigation.
> - When a task instead asks for a specific, explicit action or a defined sequence of steps, do exactly that — do not add investigative tool calls that were not implied by the task.

Result: **0/3 closed_loop scenarios passed** — no better than no fix at all. Cause: sdg_hub's own question-generation step usually phrases even the "investigative" scenarios as direct two-step requests ("check alarms, open a ticket if you find any") rather than open-ended investigations, so the instruction's precondition rarely fired. The one scenario whose generated question *was* genuinely investigative still failed — the model called an unrelated tool (`telecomlist_devices`) instead of the intended `telecomshow_interfaces`/`telecomshow_interface_detail`, a tool-disambiguation miss the instruction doesn't address at all.

**Attempt 2 — the unconditional version** (the exact line validated in the single-question test, no carve-out): also **0/3 closed_loop scenarios passed**. Zero improvement on the target problem. And regression-testing it against `single_tool` and `parallel` (previously 0 coverage failures in either tier) turned up **3 new failures**: `single_list_performance_jobs`, `parallel_analytics_and_interfaces`, `parallel_location_and_analytics` — scenarios with one or two explicit tools and no investigation implied, now padded with tool calls nobody asked for.

I reverted the system prompt to Langflow's stock template. Neither version earned its complexity. The single-question replay test was real evidence, but it only tested "does this help when the question is already phrased investigatively" — it couldn't surface either sdg_hub's own question-phrasing inconsistency or the unconditional version's cost to unrelated scenarios, and both turned out to matter more than the original result suggested.

If you're setting up your own Langflow agent: check `tool_coverage_report.py`'s per-scenario breakdown for which tools your teacher model skips by default, and don't assume a system-prompt tweak will close it before you've tested the *specific failing scenario* against the real pipeline — not a hand-picked replayed question. The stock prompt (no telecom-specific addition — it didn't survive testing) is at `sdg/config/langflow-agent-system-prompt.md`, with the full story linked from there.

### Coverage failures

For a scenario with a known `tool_subset`, `run-generation.py` resamples up to 3 times when a trajectory misses a required tool. After that it writes the row to `*_coverage_failed.jsonl` and moves on. Run `tool_coverage_report.py` on the output. A run can look fine by example count while a few tools are absent from all of it.

### The slow part ignores max_concurrency

`LLMChatBlock` steps (question generation, quality judging) honor `max_concurrency`. The `AgentBlock` steps that call tools didn't, in my testing. They ran one after another regardless of the setting. With one self-hosted replica, a curriculum tier took about 2 to 3.5 hours.

### Two places the model is configured

`model_config` in `sdg/config/flow-training.yaml` is what `sdg_hub` uses for its own calls: question generation and quality judging. Pointing that at a hosted API is a one-line change, `gemini/<model-name>` plus an API key.

Tool choice happens in Langflow's Agent component, configured in Langflow. Changing `model_config` leaves that alone. To have a hosted model pick tools, point the Langflow agent at it.

If a run looks weak, try the stronger model on the scenarios that are actually failing, with real multi-turn calls against the live gateway — not a one-shot check. I first suspected a system-prompt fix would be enough and it wasn't; see "One missing prompt line" for why that didn't hold up and what I'd actually try next for this specific gap.

### Why flow-training.yaml mentions LiteLLM

`sdg_hub`'s `LLMChatBlock` sends every call through LiteLLM's `acompletion()`. That's how the block is built, even when the endpoint already speaks OpenAI's API. The `hosted_vllm/<model-name>` prefix tells LiteLLM to forward the request to `api_base` as-is. Set `api_base` to whatever fronts the model: a gateway proxy, vLLM, anything serving `/v1/chat/completions`.

I haven't checked whether Langflow's Agent component also goes through LiteLLM, or calls an OpenAI-compatible endpoint on its own. Look there if you want LiteLLM off that path.

## Troubleshooting

`yaml.safe_load` leaves `${VAR}` alone. The pipeline scripts expand env vars after loading the YAML, including bash `${VAR:-default}`, which `os.path.expandvars()` doesn't handle. A literal `${SOME_VAR}` in an error means some other code loaded the file.

Empty tool-call arrays: the model server's tool-call parser probably doesn't match the model. vLLM's `--tool-call-parser` takes model-specific values. The wrong one can return no tool calls and no error.

`EmptyDatasetError` from a quality-filter block can be legitimate. I hit it when an entire resample batch failed the quality gate on a hard seed. `run-generation.py` counts that attempt as zero survivors and continues. Custom retry logic around `flow.generate()` should do the same.

Empty tool traces from the agent: confirm the MCP handshake completes (`Mcp-Session-Id` on the `initialize` response), and that Langflow's MCP Tools component is wired to the Agent's `tools` input. A component sitting unconnected on the canvas is unused.
