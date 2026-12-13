# Rayline ARC

## Overview

`rayline_arc` is an experimental, artifact-verified selection algorithm for a
switch-aware orchestrator. A dedicated vLLM pooling deployment performs the
encoder inference; Semantic Router verifies and executes the small F32 policy
head, applies cache-loss and stay-margin policy, and owns transactional episode
state.

It aligns to `config/algorithm/selection/rayline-arc.yaml`.

The public implementation is schema-generic. Arm identities, provider/model
bindings, prices, and private goldens come only from an immutable mounted
runtime artifact and must not be copied into source configuration.

## Key Advantages

- Keeps the SLM encoder on vLLM while the router owns deterministic policy.
- Verifies artifact hashes, tensor shapes, arm order, and startup goldens.
- Prices switches using the artifact's immutable cache-aware cost snapshot.
- Serializes same-episode decisions and commits state only after successful
  upstream response headers.
- Fails closed on artifact, encoder, policy, or state errors.

## What Problem Does It Solve?

Ordinary prompt routers select each request independently. ARC routes a
multi-turn episode with a learned history representation while accounting for
the quality advantage of another arm, the cost of losing a warm provider KV
cache, and a stable stay margin. The split architecture keeps heavy encoder
inference in vLLM and keeps the small auditable decision policy in Semantic
Router.

## When to Use

Use ARC only for a frozen, compatible `rayline.mtrouter-runtime.v3` artifact
whose logical arms can be mapped exactly to configured providers. Keep it
experimental until CPU, Redis, CUDA, dispatch, privacy, and full-stack gates
pass for the exact artifact and vLLM build. Other selectors are a better fit
when requests are independent or an immutable orchestrator artifact is not
available.

## Contract

ARC is deliberately stricter than other selectors:

- `minimum_candidates`, a route `action` and a `lora_name` on a model ref
  are refused: the arm set is fixed and positional, an arm is the worker id
  verbatim, an arm a turn cannot use is masked rather than removed, and a
  terminal action would resolve a turn before the artifact saw it.
- `on_error` must be `fail_closed`; selection errors never choose the first
  candidate.
- `adaptations.mode` must be `bypass`; Router Learning cannot replace the ARC
  decision.
- `modelRefs` must be unique, remain in artifact arm order, and must not
  collide with an auto-routing alias. Startup rejects any mismatch with the
  mounted manifest, including a configured endpoint whose credential does not
  come from exactly the worker's declared `api_key_env`.
- Router Replay must be disabled for ARC decisions (a decision-level
  `router_replay` plugin with `enabled: false` when replay is globally on);
  episode requests are never persisted.
- The encoder model and revision are frozen. The vLLM build, IO plugin,
  serializer, and required serving capabilities are pinned and checked by
  readiness.
- Redis is the durable episode backend. `memory` requires
  `development_mode: true`, a positive bound, and sticky single-replica use.
- Redis passwords are named through `password_env`; the canonical config never
  contains the credential value.
- Retained-session deployments choose exactly one `encoder.base_url` or a
  static, versioned `encoder.replicas` set. Replica mode requires an explicit
  final-turn close header and disables per-client retries.

## Configuration

```yaml
routing:
  decisions:
    - name: arc-route
      rules:
        operator: AND
        conditions:
          - type: domain
            name: business
      modelRefs:
        # Replace these public placeholders with the artifact-declared logical
        # arms, in exact manifest order, in private deployment configuration.
        - model: public-arm-a
          use_reasoning: false
        - model: public-arm-b
          use_reasoning: true
      adaptations:
        mode: bypass
      algorithm:
        type: rayline_arc
        on_error: fail_closed
        rayline_arc:
          artifact_dir: /var/lib/vllm-sr/rayline-arc
          artifact_revision: ${RAYLINE_ARC_ARTIFACT_REVISION}
          encoder:
            base_url: http://rayline-arc-encoder:8000
            model: Qwen/Qwen3.5-0.8B
            model_revision: 2fc06364715b967f1860aea9cf38778875588b17
            expected_build_id: ${RAYLINE_ARC_VLLM_BUILD_ID}
            expected_io_plugin_version: rayline-arc-io@0.1.0
            serializer_version: mtrouter-token-blocks-v2
            serving_rung: B
            required_pooling_capabilities:
              - chunked_causal_mean
            modal_key_env: RAYLINE_ARC_MODAL_KEY
            modal_secret_env: RAYLINE_ARC_MODAL_SECRET
            connect_timeout_seconds: 5
            total_timeout_seconds: 180
            max_retries: 1
          episode:
            id_header: x-rayline-episode-id
            backend: redis
            key_prefix: "vsr:rayline-arc:"
            acquire_timeout_seconds: 30
            lease_ttl_seconds: 60
            idle_ttl_seconds: 900
            max_in_memory_episodes: 1024
            redis:
              address: redis:6379
              password_env: RAYLINE_ARC_REDIS_PASSWORD
              pool_size: 16
```

`total_timeout_seconds` is the complete encoder request budget across retries,
not a per-attempt timeout. Freeze the production value from the maximum-context
GPU canary; do not assume the example is an adequate production threshold.

`serving_rung: B` selects vLLM's in-engine causal MEAN path and requires
`chunked_causal_mean`. Rung A's `all_plugin_mean` remains a diagnostic
bootstrap and is not the production maximum-context serving shape.

The stateless comparison arm reports only `chunked_causal_mean` and uses
vLLM's standard `/pooling` wire. To select the explicit retained-session wire,
require both capabilities:

```yaml
required_pooling_capabilities:
  - chunked_causal_mean
  - resumable_causal_mean
```

That mode sends the complete reconstructible history directly to
`/v1/rayline/arc/session/pooling`. Exact token extensions compute only their
suffix; retry, mismatch, eviction, affinity loss, and restart remain correct
because the session is optional acceleration state. Automatic prefix caching
stays disabled: `resumable_causal_mean` describes a pinned live request, not a
vLLM prefix-cache hit.

### Concurrent turns on one episode

`episode.consistency` chooses how a cell handles two turns of one conversation
in flight at once. It is a per-cell choice made at deployment, never a request
header.

| Value | Behaviour | Use for |
|---|---|---|
| `strict` (default) | Turns on one episode take an exclusive lease and run one at a time. A turn that cannot take the lease within `acquire_timeout_seconds` is refused with 429 and `x-vsr-failure-class: session_busy`. Every turn is decided from the state the previous one committed. | Eval and training cells, where each reply must be on-policy and correctly attributed. |
| `relaxed` | A turn reads the episode without a lease and commits only if no other turn committed in between. A turn never waits and is never refused over episode state: a lost race or an unavailable store only drops that turn's state update, counted as `relaxed_dropped`. A relaxed cell also starts while its store is down, and decides statelessly until the store is back. | Serving cells, where availability matters more than exact continuity. |

In either mode, an identical resend of a turn still being decided joins that
turn's decision instead of competing with it.

A relaxed turn whose decision takes longer than `idle_ttl_seconds` also drops
its update: by then the episode it read could have expired and been recreated.
Relaxed episode state is best effort. In one narrow race at that boundary, a
stale first turn can still land on an episode that has just expired from
disuse; no live state is lost when it does.

`relaxed` does not yet accept `close_header` or the `resumable_causal_mean`
encoder capability (a retained encoder session serializes same-episode
encodes).

In the policy-service mode, a relaxed cell sends `episode_mode: relaxed` on
each decide call, so the service takes no session lock and keeps no session
state for it: concurrent turns on one episode are all decided, each with a
full encode. Not every policy service can do that (a package on the vLLM
encoder, or pinned to a runtime without unretained prediction, answers
`unsupported_request`). A relaxed policy cell therefore asks for one relaxed
decision before it arms, and stays not ready, logging
`rayline_arc_policy_relaxed_unsupported`, until the service serves one.

### Static retained-encoder replicas

For one to eight independent vLLM retained-session services, replace
`encoder.base_url` with a static membership block. All replicas share the same
model, build, plugin, serializer, capabilities, timeout, and optional Modal
credential shape:

```yaml
encoder:
  replicas:
    - id: encoder-a
      base_url: http://rayline-arc-encoder-a:8000
      state: active
    - id: encoder-b
      base_url: http://rayline-arc-encoder-b:8000
      state: active
  failover:
    schema_version: rayline.arc.encoder-failover.v1
    unavailable_status_codes: [404, 410, 502, 503, 504]
    unavailable_cooldown_seconds: 30
    max_remaps: 1
  model: Qwen/Qwen3.5-0.8B
  model_revision: 2fc06364715b967f1860aea9cf38778875588b17
  expected_build_id: ${RAYLINE_ARC_VLLM_BUILD_ID}
  expected_io_plugin_version: rayline-arc-io@0.1.0
  serializer_version: mtrouter-token-blocks-v2
  serving_rung: B
  required_pooling_capabilities:
    - chunked_causal_mean
    - resumable_causal_mean
  connect_timeout_seconds: 5
  total_timeout_seconds: 180
  max_retries: 0
episode:
  id_header: x-rayline-episode-id
  close_header: x-rayline-episode-close
  # Keep the remaining Redis lease/TTL fields from the complete example.
```

New episodes use deterministic rendezvous placement across `active` members.
An existing episode stays on its persisted owner even when that member is
`draining`. Only an explicitly configured HTTP status can trigger one remap;
transport, timeout, decode, and identity failures fail closed without calling
a peer. Treat the status list as a deployment assertion that those responses
occur before retained mutation, not as a generic retry list.

The configured close header accepts exact `true` on a final request. After the
provider returns 2xx, Semantic Router concurrently closes every visited
encoder owner. Clean close clears encoder affinity but retains ARC policy
history. For rolling replacement, first change a member from `active` to
`draining`, wait at least `episode.idle_ttl_seconds` after its last admitted
owner while watching close/session metrics, and only then remove it. Premature
removal fails closed.

### Dynamic retained-encoder membership

Dynamic membership replaces `encoder.replicas` with a reviewed Redis document;
it does not change the v1 request, affinity, remap, or close contract.

```yaml
encoder:
  membership:
    schema_version: rayline.arc.encoder-membership.v1
    source: redis
    refresh_seconds: 5
  failover:
    schema_version: rayline.arc.encoder-failover.v1
    unavailable_status_codes: [503]
    unavailable_cooldown_seconds: 30
    max_remaps: 1
```

The controller stores a revisioned membership document at
`<episode.key_prefix>encoder-membership`. It must publish `active` to
`draining` first, then wait one full `episode.idle_ttl_seconds` and prove that
the aggregate persisted owner/visited-owner count is zero before its CAS
removal revision. A router accepts only ordered revisions and pins a stable
replica ID to its original endpoint. If the source is missing at startup, the
router fails closed; if it fails after startup, the router retains the last
valid snapshot.

Run membership mutation in the separate controller image, never in the router
process. The controller reads the same canonical config and supports
privacy-safe `status`, one-shot `drain`/`reconcile`, and a continuous `run`
loop:

```bash
rayline-arc-controller status --config /app/config.yaml --decision arc-prod
rayline-arc-controller register --config /app/config.yaml \
  --decision arc-prod --replica-id encoder-c \
  --base-url https://encoder-c.internal
rayline-arc-controller drain --config /app/config.yaml \
  --decision arc-prod --replica-id encoder-a
rayline-arc-controller run --config /app/config.yaml \
  --decision arc-prod --interval 5s
```

`register` is idempotent only for the exact active ID/endpoint pair. It rejects
endpoint changes and draining-ID reactivation. Each router probes a newly
registered endpoint before adopting that membership revision; a failed probe
leaves its last valid snapshot in service.

Set `RAYLINE_ARC_CONTROLLER_PASSWORD_ENV` to the name of a controller-only
Redis password variable when the controller uses credentials distinct from
the router, and set `RAYLINE_ARC_CONTROLLER_REDIS_USERNAME` for a named Redis
ACL user. The router identity needs read-only access to the membership key;
the controller identity needs membership CAS authority plus read/scan access
to episode ownership fields.

See [Rayline ARC Retained-Encoder Replica Contract](../../../../../tools/agent/docs/architecture/rayline-arc-replica-membership.md)
for the full interaction, failure, observability, and rollout model.

Modal proxy authentication is configured by environment-variable name, never
by embedding credentials in YAML. Configure `modal_key_env` and
`modal_secret_env` together for a protected Modal web endpoint, or omit both
for an internal endpoint that does not use Modal proxy authentication.

## Tool names as a routing signal

`include_tool_names` folds the turn's available tool names into the first user
turn, where the opening system prompt would go:

```text
[available tools] Ledger, Scribe, Amend, Lantern, Anvil

rename the helper in the cache module
```

Names only, in the order the caller declared them, and never the schemas. A
2026-09-17 encoder probe measured all three renderings over 200 episodes
against the frozen head:

| rendering | tokens | cosine p10 | first-turn decisions changed |
|---|---|---|---|
| names | 42 | .996 | 7.6% |
| names with descriptions | 225 | .984 | 13.8% |
| full JSON schemas | 3,140 | .820 | 40.4% |

The schema block lands level with the bar that keeps `include_system_text`
off, and with the same signature: cross-episode similarity at the first
boundary rises from .75 to .98 as the shared prefix drowns the per-episode
signal. Tool definitions sit on the same dose-response curve as any other
shared prefix, so sending the contract destroys the signal it was meant to
add, while sending the names does not.

Off by default. The probe established that names are safe to send, not that
they improve routing: those 7.6% are decisions changing with no evidence they
changed for the better, and the selector has never been trained with tool
names. An eval against the current router decides that, not this probe.

Turning it on changes what the selector is asked on every routed turn, not
only on route lookups.

## The cell's context limit

`max_context_tokens` is the longest context the cell promises to score, in
the router's own token estimate: the encoder's capacity, or a smaller window
the operator chooses. It is declared on the decision, beside the encoder
pointer that sets it, so the number a gateway advertises is declared once in
the cell's config rather than hard-coded downstream.

```yaml
algorithm:
  type: rayline_arc
  rayline_arc:
    max_context_tokens: 1000000
```

It is the operator's statement and the cell config is its one source: the
router takes it as written and does not compare it with the encoder's own
capacity (the artifact manifest's or the package profile's `max_tokens`).
Declare the encoder's capacity, or a smaller window; a larger one publishes
a context the encoder refuses after admission.

Two things follow from declaring it. `GET /v1/models` publishes it on the
alias as `routing.max_context_tokens`, so a gateway derives the window it
advertises from the cell. And in artifact mode a turn whose estimate exceeds
it is refused before the episode lease and before any encoder call, as
`over_context_limit`: like `no_context_arm`, a 400 invalid request saying
`prompt is too long: N tokens > M maximum`, as a provider answers an
over-length prompt, so a client shortens the conversation rather than
retrying it. The decision-only `/v1/route` consult still answers it as a 503.

That refusal is on the router's estimate, the same conservative byte count
the per-arm masks read, not on the encoder's tokenizer: a turn under the
limit here can still be refused by the encoder, and a Responses turn that
resumes stored history is counted by its body alone, as the masks count it.
A close-header turn refused this way closes no retained session, which then
waits for the encoder's idle eviction. Policy-service mode does not refuse on
it: the service refuses a context its encoder cannot hold on its own count,
and the router keeps the episode on its held arm for that turn
(pathfinder#3329), which a pre-lease refusal would bypass.

Omitted, it declares nothing: no turn is refused on it and the listing omits
it, so a cell that predates the field behaves as it did. The reference config
declares the arms' own 131072. The per-arm
`context_window_size` masks below apply either way; the limit bounds the
alias, the windows bound which arms a turn can land on.

## Holding a tool loop on its model family

`hold_family_in_tool_loop` keeps a tool loop on the model family that opened
it. A turn is mid-loop when its last message returns the result of a tool
call that the episode's previous arm made: a Chat `tool` message, an
Anthropic `tool_result` block, or a Responses `function_call_output`. Such a
turn is scored only among the arms of the previous arm's family. The next user
turn may switch families again.

```yaml
algorithm:
  type: rayline_arc
  rayline_arc:
    hold_family_in_tool_loop: true
```

A switch mid-loop changes the reasoning the loop was built on, by target:

- to a Claude arm, over any wire format (Messages, or Chat and Responses
  through OpenRouter): only reasoning Claude provably wrote is carried, which
  is a Messages client's signed thinking block, a Responses reasoning item or
  `reasoning_details` item tagged `anthropic-claude-v1`, or an encrypted blob
  the episode records as issued by that worker. A mixed `reasoning_details`
  array keeps only Claude's items and its text is rebuilt from them. A
  reasoning-only assistant turn left empty is removed; a turn that called a
  tool keeps its call. Everything else (unsigned thinking,
  `reasoning_content`, `reasoning_details` of another format or of none) is
  dropped and counted as `foreign_dropped` in `reasoning_dropped`: Messages
  accepts thinking only with a signature, and over Chat, OpenRouter hands an
  assistant message's reasoning to Claude, which Anthropic refuses with
  `content_filter`;
- to any other arm (kimi, glm, DeepSeek, MiMo, ...) over Chat or Responses:
  Claude's thinking keeps its text as reasoning but loses its signature, its
  `redacted_thinking` is dropped, and unsigned reasoning and
  `reasoning_details` are carried unchanged. Without an episode record nothing
  proves who wrote unsigned reasoning, and DeepSeek and MiMo need their own
  `reasoning_content` back, so only a Claude arm drops what it cannot prove.

When Claude is served over Chat, the Messages output gives its thinking the
signature OpenRouter returned for it (`reasoning_details` tagged
`anthropic-claude-v1`), buffered or as a `signature_delta`, so a Messages
client replays Claude's thinking signed. A Claude arm reached over Chat is
sent that thinking back as the same signed `reasoning_details` item, so
Claude keeps its own reasoning across turns instead of losing it to the drop.

Which blocks are dropped depends only on each block and the arm's family, so
consecutive turns on one model send the same prefix and keep their prompt
cache. Claude is recognised by its family, so a Claude arm whose provider
model id has no `anthropic/` segment needs `publisher: anthropic` on its card.

So a loop that leaves Claude loses the thinking Claude can verify, and one
that enters Claude loses the other model's reasoning. Some providers (DeepSeek,
MiMo) also answer 400 when a tool history lacks their own reasoning content,
which a switch to Claude and back removes.

An arm's family is who made its model:

1. the model card's `publisher`, from the catalog or from
   `routing.modelCards[].publisher`;
2. otherwise, the first path segment of the provider model id the arm
   dispatches to (`deepseek/deepseek-v4-flash` is `deepseek`), without any
   `@variant` suffix.

The fallback only holds where a provider namespaces models by vendor, as
OpenRouter does. When a provider serves models under its own namespace
(`local/...`, `accounts/<name>/...`), set `publisher` on each model's card, or
every model behind that provider counts as one family.

The hold yields to every hard constraint (disabled, non-vision and incapable
arms, fallback exclusions). When it would leave no eligible arm, it is lifted
for that turn rather than refusing it. Both outcomes are logged as
`rayline_arc_tool_loop_family_hold`. In policy-service mode the hold narrows
the offered actions instead of the scored arms.

Off by default.

## Route lookup

A caller that owns its own provider keys and its own LLM bill can ask for the
selection without the execution:

```text
POST /v1/routes
```

The request body is the body that caller was going to send anyway -- the same
bytes `/v1/messages` or `/v1/responses` would have taken. Fields the selector
does not read, such as `max_tokens` or `temperature`, are ignored rather than
refused; `model` is ignored too, so neither auto-routing alias means anything
here.

One path serves every dialect, so the dialect has to be established from the
request. It is inferred from the body's own shape wherever the body says which
it is: a `system`, `stop_sequences` or `thinking` member, an `input_schema` on
a tool, a server tool declaring only its `type`, or a `tool_use` content block
make it Anthropic Messages; a `system`, `developer` or `tool` role inside
`messages[]`, a `tool_calls` member, a `function` on a tool or any of Chat's
own sampling fields make it Chat Completions. `max_tokens` decides nothing,
because both dialects accept it.

A body that carries none of those markers is read as Chat Completions and
answered with a `format_inferred` warning naming the choice. Send
`x-rayline-format` to settle it rather than be told:

| `x-rayline-format` | Dialect |
|---|---|
| `anthropic` | Anthropic Messages |
| `chat` | OpenAI Chat Completions |
| `responses` | OpenAI Responses |

The header wins over inference. An unrecognised value is ignored rather than
refused, because inference still has an answer and failing a well-formed
request over a header typo would be the worse of the two.

The answer names the model, the reasoning configuration the arm was scored
under, what it was chosen over, and both rate cards, so the caller can build
the provider call and compute its own savings without a reporting call back:

```json
{
  "route_id": "rte_7b929848",
  "object": "route",
  "model": "worker/model-id",
  "worker": "worker-id",
  "provider": "provider-slug",
  "thinking": { "mode": "off", "budget_tokens": null },
  "checkpoint": "arc-2026-09-12.c82a1f3e",
  "alternatives": [{ "model": "other/model-id", "worker": "other-worker-id", "provider": "provider-slug", "score": 0.62 }],
  "baseline": { "model": "reference/model-id", "input_per_mtok": 3.0, "output_per_mtok": 15.0, "cache_read_per_mtok": 0.3, "cache_write_per_mtok": 3.75 },
  "selected_pricing": { "input_per_mtok": 0.435, "output_per_mtok": 0.87, "cache_read_per_mtok": 0.0435, "cache_write_per_mtok": 0.544 },
  "warnings": [],
  "usage": { "encoded_input_tokens": 1840, "cache_read_tokens": 1200 },
  "latency_ms": 212
}
```

`thinking.budget_tokens` is the budget the arm was scored under, not a
suggestion. Executing a thinking-on arm with a different budget makes the
decision and the execution diverge on the axis the choice was made on.

`worker` and `provider` identify which arm was chosen. Two arms can serve the
same model through different providers at different prices -- the manifest
requires worker ids to be unique, not model names -- so `model` alone is not
enough to execute the decision that was made. `provider` is omitted when the
arm declares none.

`alternatives` explains the choice. It is not a failover list: those arms were
scored and rejected for this turn, and an arm a hard constraint removed before
scoring is not listed at all. Each entry names its arm the same way the
selected one does, because two arms serving one model would otherwise print as
two identical lines, and the list is sorted by score rather than left in
manifest order.

`warnings` is always present and usually empty. It names the ways a request
can produce a well-formed, plausible route while quietly not being the request
that was asked for -- tools dropped before encoding, a checkpoint pin this
cell cannot honour.

`baseline` is the artifact's declared reference worker. An artifact that
declares none omits the field rather than substituting a plausible model.

`checkpoint` pairs the release name an operator set in `checkpoint_label` with
the artifact's hash. The hash pins exactly one artifact but tells a reader
nothing; the label is readable but is not unique across deployments that reuse
a release name. Neither half alone is the identity.

There is deliberately no confidence score and no per-request explanation. The
selector has no source for either today, and a constant published under those
names reads as measured.

### Timing

One lookup is bounded by `deadline_ms`, default 1500, and a lookup that
exceeds it answers 504. The bound is the endpoint's own: the encoder's
`total_timeout_seconds` is sized for a dispatched turn that streams for
minutes and wraps whatever context it is handed, so a lookup that inherited it
would leave a waiting caller for the routed turn's timeout.

A lookup that collides with another on the same conversation, or with a busy
encoder, answers 429 with `Retry-After`. That is a healthy router saying when
to come back, not an unavailable one, and it is worth honouring: retrying
immediately lands on the lease or the queue that produced the contention.

Every "come back later" answer carries a machine-readable `error.code`, so a
caller can tell them apart without parsing the message:

| Status | `error.code` | Meaning | Retry |
|---|---|---|---|
| 429 | `lookup_capacity` | admission: the cell's lookup slots stayed busy for the whole queue wait | after `Retry-After` |
| 429 | `contended` | the conversation's episode lease or an encoder slot was briefly busy | after `Retry-After` (1 s) |
| 429 | `caller_budget` | this caller (conversation) sent more than `lookups_per_minute`, or has `max_inflight` lookups still holding the backend | after `Retry-After` (the window's end, or 2 s) |
| 504 | `deadline_exceeded` | the lookup did not answer within `deadline_ms` | with backoff; a large body may never fit |

### Lookup admission

A lookup drives the same encoders that dispatched turns use, and a large one
(hundreds of thousands of tokens) can hold an encoder for tens of seconds. The
policy service runs one encode at a time per container and does not cancel an
encode whose lookup has given up, so unbounded lookups queue live turns behind
them. `routes_api.admission` is the lookups' own lane: it caps how many
lookups may be in flight at once, so they cannot take the policy Server
session slots live turns need. It is on by default once the endpoint is:

```yaml
routes_api:
  enabled: true
  deadline_ms: 30000
  admission:
    disabled: false      # true: no lane (every lookup goes straight in)
    max_inflight: 1      # 0 or absent: 8
    queue_wait_ms: 2000  # 0: 2000 ms, or half deadline_ms when that is shorter
    abandoned_hold_tokens_per_second: 0  # 0: 35000; see below
```

- **Scope.** With the `redis` episode backend the cap is cell-wide: each slot
  is a Redis lease shared by every router instance, keyed by the decision
  backend's URLs, so recipes that call one policy service share its slots
  (give them the same `max_inflight`). With the `memory` backend there is no
  shared store and the cap is per router process; the router says which at
  startup (`rayline_routes_admission`, `scope: cell|process`).
- **Waiting.** A lookup that finds every slot taken waits up to
  `queue_wait_ms` for one, inside its own `deadline_ms` (the wait must be
  shorter than the deadline). It holds the slot until the backend answers
  (see below). If no slot
  frees in time it is answered `429 lookup_capacity` with `Retry-After` set to
  the queue wait rounded up to whole seconds.
- **Why the wait is short.** A slot can be held for the whole lookup deadline
  or longer, so a long wait mostly parks the caller for a slot it will not get. The
  default absorbs the common case, a burst of small lookups that each clear
  in well under a second, and turns the rest into a prompt 429.
- **Dispatched turns are unaffected.** The gate is only on `/v1/routes`;
  routed traffic never passes through it.
- **Redis failure fails open** to the per-process cap: an outage of the
  episode store admits lookups at `max_inflight` per instance rather than
  refusing them all. A Redis call that does not answer within 250 ms (50 ms
  when the queue wait is nearly spent) counts as a failure; the gate then
  stops consulting Redis for a few seconds and logs
  `rayline_routes_admission_fail_open` once per trip.
- **A crashed holder** frees its slot when its lease expires, at the longer
  of `deadline_ms` and 120 s, plus a few seconds.
- **Changing `max_inflight` on a config reload.** The cell-wide Redis cap
  never exceeds the larger of the old and new limits (slots are numbered).
  The per-process cap, which binds only on the `memory` backend or while
  failed open, is shared per backend and limit, so while the old router
  generation drains it may briefly admit the old and the new limit side by
  side. Recipes on one backend with different `max_inflight` are logged at
  startup (`rayline_routes_admission_limit_conflict`).
- **A lookup that times out keeps its slot until the encode finishes.** The
  backend does not stop encoding when the caller stops waiting. An ephemeral
  lookup (every lookup when `episode_writes` is false) runs its decision
  detached from the caller, bounded at 120 s: the caller still gets its 504
  at `deadline_ms`, and the slot is released when the backend answers, so
  the next lookup is not admitted onto a backend still busy with this one.
- **A lookup that joins an episode is never detached.** It decides on its
  caller's context, so its deadline cancels the decision: it commits
  nothing and releases the episode lease, as an abandoned lookup must not
  advance its conversation. Only its slot outlives it: one that ends with
  its deadline passed (or its caller gone) keeps the slot for the encode it
  started, estimated as its tokens (those the decision reported, or the
  request body at four bytes a token) at `abandoned_hold_tokens_per_second`
  (default 35000, about one container's full-encode rate) plus a second,
  capped at 120 s, all counted from when the decision began. The hold ends
  at least a second before the slot's cell-wide lease runs out, so no other
  router instance is admitted on an expired lease while this one still
  holds the slot. It logs `rayline_routes_abandoned_hold` with `hold_ms`,
  and a reload waits for pending releases.
  One that answers, or is refused while its caller still waits, frees the
  slot at once. A lookup whose caller left while it was queued starts no
  encode and frees its slot.

`llm_rayline_arc_routes_admission_total{outcome, backend}` counts outcomes
(`admitted`, `queued`, `shed`, `cancelled`, `fail_open`) and
`llm_rayline_arc_routes_admission_wait_seconds{outcome}` the time spent
waiting; serialized lookups show as `queued` with waits near the holder's
encode time.

Tracked lookups also leave retained encoder sessions behind, one per
conversation, each occupying the encoder container's session budget until
the encoder evicts it. `llm_rayline_arc_routes_lookup_sessions` is, per
router process, the conversations whose last tracked lookup left a session
(`session_action` `created`, `rebuilt`, `appended` or `reused`) within the
episode `idle_ttl_seconds`; `rayline_routes_lookup_session` logs each such
lookup with `session_action` and the count (`lookup_sessions`). It is an
estimate to sum across router processes against the budget: it overcounts
sessions the encoder evicted sooner, does not count a lookup whose decision
failed (a deadline that cancelled it mid-encode may still leave a session),
and does not see the sessions routed turns hold.

A scripted client -- a latency test, a batch job -- should send lookups one
at a time per cell where it can, honour `Retry-After` on any 429 (with jitter
and a growing backoff on repeats), and send a stable conversation identity
(`x-rayline-session` on this endpoint; `X-Conversation-Id` where a gateway in
front keys conversations on it) so its lookups are attributable in the
cell's logs. Retrying a `lookup_capacity` 429 at once only lands on the same
busy slot. Admission waits and sheds show up in the latency such a test
measures: read `wait_ms` on `rayline_routes_admission_wait` before reading a
slow lookup as a slow encode.

The default lane of 8 is sized against the Server's 10 sessions per
container: it leaves at least two of a single warm container's sessions to
live turns. Even if every lookup held its slot for the whole default 1.5 s
deadline, 8 slots serve over 300 lookups a minute, ten callers at the
gateway's own 30-a-minute per-user limit at once.

### Retry-storm protection

A client that retries a refused lookup in a loop reaches the backend at
whatever rate it retries: the lane caps concurrency, not rate, and a fast
refusal frees its slot at once. Three more guards sit in front of the lane,
each on by default:

```yaml
routes_api:
  enabled: true
  caller_budget:
    disabled: false
    lookups_per_minute: 0   # 0: 120 per caller per fixed minute
    max_inflight: 0         # 0: 4 per caller at once
  refusal_cache:
    disabled: false
    ttl_ms: 0               # 0: 60000
    max_entries: 0          # 0: 4096 per router process
```

- **Caller budget.** The caller is the conversation the lookup names
  (`x-rayline-session`, with `x-rayline-branch`), which a gateway composes
  from the user and the conversation, so a client retrying one turn is one
  caller. Past `lookups_per_minute` in the current minute, or with
  `max_inflight` of its lookups still holding the backend (a lookup holds
  its caller's slot until the backend answers, like the lane's), it is
  answered `429 caller_budget` before any backend work. A lookup that names
  no conversation is not counted against any caller; the lane still bounds
  it. With the `redis` episode backend the counts are cell-wide (one
  counter per caller per minute, one sorted set of in-flight holders with
  lease expiries); with `memory` they are per process. A Redis failure fails
  open to the per-process counts for a few seconds and logs
  `rayline_routes_caller_budget_fail_open` once per trip. The default rate is
  4x the gateway's own per-user limit, so a caller the gateway admits never
  reaches it; the default concurrency is half the default lane.
- **Refusal cache.** A lookup the decision refused with a deterministic 4xx
  (`422` undecidable, `400 unknown_price_model`, a body the service cannot
  represent, a refused `routing.execution`) is refused the same way every
  time. For `ttl_ms`, the same caller sending the same body with the same
  `x-rayline-*` headers (the route id aside) is answered that refusal from
  the router's memory, without the backend, marked
  `x-rayline-refusal-cache: hit`. A 408, 409, 429 or any 5xx is never cached,
  nor a refusal the cell made before calling the backend, nor the refusal
  of a lookup that joins an episode (its answer can depend on what the
  episode held at that moment).
- **Retry headers.** Every non-2xx on `/v1/routes` says whether to retry:
  `429` and `503` carry `Retry-After` (integer seconds) and
  `x-should-retry: true`; `502` and `504` carry `Retry-After`; every other
  `4xx` carries `x-should-retry: false`. A `503` on a live ARC turn carries
  `Retry-After` too. A value the producer already set is kept.

`llm_rayline_arc_routes_caller_budget_total{outcome, backend}` counts
`admitted`, `rate_limited`, `inflight_limited`, `fail_open` and `anonymous`;
`llm_rayline_arc_routes_refusal_cache_total{outcome}` counts `hit`, `stored`
and `evicted`; `llm_rayline_arc_retry_hints_total{surface, status,
should_retry, retry_after}` counts the hints on every cell non-2xx.

### Lookup encode limit

A throwaway lookup -- one with no `x-rayline-session`, or on a cell with
`episode_writes` off -- joins no conversation, so its encode is always a
full one: it holds a policy container for the whole transcript, at about
35k tokens a second, and live turns on that container wait behind it. On a
policy-service cell, `routes_api.max_encode_tokens` bounds the context such a
lookup may send to the encoder:

```yaml
routes_api:
  enabled: true
  max_encode_tokens: 0   # 0 or absent: no bound
```

The bound is on the router's own estimate, the conservative byte count that
`max_context_tokens` and the per-arm masks read, not on the encoder's
tokenizer. A throwaway lookup over it is not encoded: it is answered with
the policy package's fallback action (`decision.fallback_action_id`), when
the cell binds it, and carries the `encode_size_bypass` warning and reports
any tools as not encoded. A lookup with routing controls (its result points
need the policy's scores), or on a package with no bound fallback, is
encoded as before.

Tracked lookups are never bounded. They append to their conversation's
retained session as a routed turn does, so after the first lookup of a
conversation (a full encode, as a routed turn's first is) the service
encodes what is new; how much it re-encodes is the service's own call.
Turns the router dispatches are never bounded either, and an artifact cell
refuses the key: it bounds its context with `max_context_tokens`.

`llm_rayline_arc_routes_encode_bypass_total{outcome}` counts throwaway
lookups over the bound by outcome (`fallback`, `encoded`), and
`rayline_routes_encode_bypass` logs each with `context_tokens` and
`max_encode_tokens`. Choose the bound from the encode time a lookup may hold
a container for, not from the encoder's capacity.

### Lookup sessions

A throwaway lookup decides under a minted episode id. That covers every
lookup with `routing.execution`, caller `routing.prices`, `exclusive` or
exploration, and every lookup on a cell with `episode_writes` off. On a
policy-service cell with the routes API on and a single
`policy_service.base_url`, a throwaway lookup that names a conversation
(`x-rayline-session`) appends to a warm encoder session kept per
conversation instead of encoding its transcript from token 0. There is no
setting.

The session belongs to the conversation's lookup scope, an episode id
derived from the authenticated user and the conversation, never the
conversation's routed episode. The decide is sent strict with
`session_scope: "lookup"`, so the service keeps the encoder session and
records nothing on it: no turn, no held arm, no staging. The lookup still
commits nothing and still carries its `prices_untracked` or
`exploration_untracked` warning. Exploration draws on the scope are
deterministic per conversation, as on a tracked episode.

The policy service must advertise `lookup_sessions`: such a cell is not ready
until it does (`rayline_arc_policy_service_unsupported` names the
capability), so the service is deployed first. There is no one-shot fallback:

- A concurrent lookup on the same conversation (`session_busy`) is waited out
  until the lookup's deadline. A lookup still waiting there answers `504
  deadline_exceeded`, as any lookup that ran out of time does.
- A service that refuses the scope, or stopped advertising it, fails the
  lookup with `503`, logged as `rayline_routes_lookup_session_failed` with
  its class.

Lookups the scope does not apply to are decided one-shot, as before: one that
names no conversation, a zdr turn, a call classified as a side call (logged
`rayline_routes_lookup_scope_skipped`), and every lookup on a cell with
`policy_service.replicas`. A replica pool's capability list is the cell's,
not each replica's, and a lookup could fail over to an older replica that
would run it as a strict episode.

On a cell with policy sessions (a Modal Server with sticky sessions), each
lookup scope keeps one Modal session, so every lookup on the conversation
reaches the container that holds its warm encoder session. The session is
pinned per scope beside the episodes (in Redis with a Redis episode store,
so every router instance shares it; per process otherwise), never in the
episode state. Both the session and its pin idle out after 600 s, the
service's default lookup-session TTL, or the cell's own session idle timeout
when that is shorter. A pinned session that is gone moves the lookup once, to
a new session it pins; the session it left is then ended. The cell never closes a
lookup session: the service ends it on its own idle TTL, and evicts lookup
sessions before live ones when its cache is full. A throwaway lookup over
`max_encode_tokens` is still answered without an encode.

Each lookup's `routing_decision` event carries `lookup_session`,
`session_action` and `encode_ms`.

### Episodes

Three optional request headers shape continuity:

| Header | Effect |
|---|---|
| `x-rayline-session` | the conversation this lookup belongs to. **Absent means stateless**, which is what a playground wants: experimenting must not advance a real conversation. A tracked lookup shares its episode with the generation turns that send the same value in `episode.id_header` |
| `x-rayline-branch` | a subagent lane inside that conversation, so concurrent subagents are separate trajectories rather than each other's previous turn. A generation turn joins the same lane by sending `<session>:<branch>` as its session |
| `x-rayline-route-id` | a caller-minted id this router adopts and echoes, so one id spans both records. Up to 128 bytes, the most a report may name; a longer one is not adopted, and the answer warns `route_id_not_adopted` |

A branch without a session names a lane in no conversation, so it is dropped
and reported as a `branch_ignored` warning rather than silently making the
lookup stateless.

Continuity also has to be switched on. With `episode_writes` off, which is the
default, every lookup is ephemeral: the episode identity is minted per call
and thrown away, nothing is leased and nothing is stored, so a lookup costs
the encode and nothing else. A caller that sends `x-rayline-session` to such a
cell gets an `episode_not_tracked` warning rather than silence, because a
route computed without the conversation is indistinguishable from one computed
with it.

Turn `episode_writes` on for a gateway that calls this endpoint on every turn
of an agentic run. A stable episode identity is also the encoder's prefix
cache key, so continuity and encoder efficiency arrive together, and neither
is reachable without the lease that serializes concurrent turns on one
conversation.

On a policy-service cell, a tracked lookup does not record a turn: the caller
runs the model out of the cell's sight, and may ask again for the same turn.
The decision is stored as the conversation's pending decision, and the
conversation's next request, a lookup or a generation turn, settles it from
its messages:

- a request that carries a reply right after the messages the decision was
  for is the next turn: the decision is recorded as a turn that ran, marked
  `inferred` in the episode's ledger, before the new turn is decided;
- any other request is the same turn asked again (identical, with its last
  message edited, or with a message appended and no reply) or a departure
  from it: the pending decision is dropped and the turn is decided afresh,
  on the turns that ran. A repeat never replays the earlier answer.

A pending decision that nothing settles expires with the episode. The decided
model also becomes the conversation's last served model, kept for seven days:
a conversation that comes back after its episode expired, with nothing
reported about what ran, is held to the last decision, even if the caller
never ran it. One limit
remains: a policy service that remembers its last pick per conversation may
fall back to that pick when the episode has no recorded turn in the current
context (right after a compaction or a changed beginning), so a repeat ask
there can lean towards the earlier answer.
`episode.turn_index` is the turn the decision is for, so asking again reports
the same number; `episode.stayed` compares with the last turn that ran. A
caller that routinely ignores the answer will see `episode.stayed` stop making
sense, which is the signal that its episode ids are not stable per
conversation. `episode` is omitted entirely from an ephemeral lookup rather
than reported as turn zero. An artifact-mode cell still records the turn at
decision time, assuming the caller ran it.

### Reporting what ran

A caller that runs the model itself can tell the cell what ran right after
the turn, instead of leaving the next request to infer it. `POST /v1/report`
is served wherever `/v1/routes` is, with the same `x-rayline-session` and
`x-rayline-branch` headers, and records the conversation's pending decision
as a turn marked `reported`, for the model that actually ran:

```json
{
  "route_id": "rte_0123456789abcdef",
  "report_id": "optional idempotency key",
  "model": "arc-1.0",
  "executed": {
    "model": "anthropic/claude-sonnet-5",
    "thinking_level": "up",
    "action_id": "64 hex characters",
    "usage": {
      "prompt_tokens": 18234,
      "cache_read_tokens": 17900,
      "cache_write_tokens": 300,
      "cache_ttl_seconds": 300
    },
    "finished_at": "2026-11-18T14:03:07.412Z"
  }
}
```

- `route_id` names the lookup's decision; a call that finished more than a
  minute before that decision was made is not its turn. A report without it is used only
  to settle the conversation's pending decision, if the call finished after
  that decision was made; with nothing pending it changes nothing. `report_id`
  marks a retry of the same report as a duplicate. `model` is the ARC id the
  conversation is routed by (the default tier when absent; a name that is
  not an ARC model this cell serves is refused).
- `executed.model` is required, in the names a lookup returns. `action_id`
  (a lookup's `policy_action_id` or an alternative's `action_id`) or
  `thinking_level` pick the exact action; with the model alone, the decided
  action is taken when it is that model's. A model no arm of the package
  serves (a local model) is recorded as a turn with no arm.
- `usage` is what the cell records of a call it serves: `prompt_tokens` is
  the whole prompt, cache read and write included. `finished_at` is required:
  when the call's response completed. Output tokens and cost are not
  accepted.
- Limits: `route_id` and `report_id` up to 128 bytes, `executed.model` up to
  256 bytes, `cache_ttl_seconds` from 1 to 86400 when present, the whole
  body up to 16 KiB, `finished_at` at most one minute ahead of the cell's
  clock; unknown members are refused.

A well-formed report is answered `200` whether it changed the record or was
ignored, so a caller never retries a report that was read:
`{"object": "route.report", "status": "recorded" | "ignored", "reason", "route_id", "turn_index", "attributed"}`.
Reasons when recorded: `pending_resolved`, `client_report_replaced`.
Reasons when ignored: `not_tracked` (`episode_writes` off, or not a
policy-service cell; nothing is stored), `no_episode`, `not_pending` (the
named decision was already recorded, replaced by a repeat ask, or dropped,
so a report that comes after the next turn changes nothing; or, naming no
decision, there was none pending), `duplicate`, `superseded`. Otherwise the
answer is an error in the lookup's envelope: `400` for a malformed report,
`429 episode_busy` with `retry-after` while another request is updating the
conversation, `503` or `504` when the episode store fails or is slow.

`x-rayline-report-source: gateway` marks a report from a gateway in front of
the cell, of a call it sent to a provider itself; `client`, or no header, is
a client's report, and any other value is refused with `400`. When both name the same `route_id`, the gateway's report wins, while
no later turn has been recorded. The header decides nothing else. A gateway
that exposes this endpoint must set or overwrite it and remove it from client
requests, or a client could claim the gateway's precedence.

### Enabling it

```yaml
routing:
  decisions:
    - name: rayline_arc_reference_route
      algorithm:
        type: rayline_arc
        on_error: fail_closed
        rayline_arc:
          routes_api:
            enabled: true
            deadline_ms: 1500
            checkpoint_label: arc-2026-09-12
            episode_writes: false
            # The lookups' lane (see "Lookup admission"): 0 selects 8.
            admission:
              max_inflight: 0
            # Per-caller budget and refusal cache (see "Retry-storm
            # protection"); absent selects the defaults.
            caller_budget: {}
            refusal_cache: {}
            # Optional, policy-service cells: skip the encode for long
            # throwaway lookups (see "Lookup encode limit").
            max_encode_tokens: 0
```

Off by default, and deliberately not implied by configuring the algorithm. A
lookup drives the encoder with no paying turn behind it, and lands on the same
instance that serves routed traffic, so a cell acquires that load when an
operator says so. While it is off the path answers 404 for every method, so a
prober cannot tell a cell that has it switched off from one that never had it.

Errors use the Anthropic error envelope rather than this router's own, because
a caller of this endpoint is already parsing that envelope from the endpoint
it would otherwise have called. A contended lookup answers 429, not 503: the
router is healthy and briefly busy with that session.

### Routing controls: presets, a caller's V, prices and temperature

A policy-service cell with `routes_api.routing` serves the public Decisions
controls pinned in pathfinder's ARC public contract (pathfinder#5664,
`docs/contracts/arc-public-api.openapi.yaml`; spellings marked proposed). The
body may carry a `routing` block beside the inference body:

```json
{"model": "arc-1.0", "messages": [...],
 "routing": {"value_usd": 1.5, "temperature": 0.7, "exclusive": true,
             "prices": {"anthropic/claude-sonnet-5": {"input": 3, "cache_read": 0.3, "cache_write": 3.75, "output": 15}}}}
```

The cell reads and removes the block before the codec sees the body, and
refuses an invalid one with the contract's `error.code` (`value_out_of_bounds`,
`tier_value_immutable`, `price_leg_missing`, `unknown_price_model`, ...). One
decide asks the policy service at `swift` (V 0.1), `sage` (V 4.5) and, with
`value_usd`, `custom`, each at `cost_weight = 1 / V` as a tier point, from the
lookup's one encode. The answer keeps today's top-level route and adds
`presets.swift`, `presets.sage`, `custom` when `value_usd` was sent, and a
`routing` echo. Caller prices replace the live feed for that decision, keyed
by the provider model id the cell dispatches; with `exclusive` only their
models are offered. A temperature goes out as exploration on the `decisions`
surface (caller's, never training data, the cell's `exploration_salt`), and a
result whose draw the service did not report is `unsupported`, never shown as
applied. A pick missing for a point, prices the service did not apply, or a
record contradicting the requested temperature answers 502
`inconsistent_upstream`. Without `routes_api.routing`, a body carrying the
block answers 503 `unavailable`.

`llm_rayline_arc_routes_lookups_total{execution}` counts lookups by the
`routing.execution` envelope they carry (`none`, `v1`, `v2`), so the labels
show what share of lookups send one and in which version. A lookup is
counted once its routing block is read, whatever it is then answered,
including a refusal of its messages; one refused before that (a body that is
not JSON, a routing block that is itself invalid) is not. Each answered
lookup's `routing_decision` event carries the same value as
`routing_execution`.

### Routing on generation turns: arc-1.0's V and T

A policy-service cell with `policy_service.generation_routing` reads a
generation turn's `routing.{value_usd, temperature}` on `/v1/messages`,
`/v1/chat/completions` and `/v1/responses`, and removes the block before the
codec, the encoder or the provider sees the body. On the configurable cell
(`caller_value: true`, `arc-1.0`) the turn is decided at
`cost_weight = 1 / value_usd`, with `value_usd` in [0.1, 5], and a decision
echoed at another weight is not served. A tier cell (Swift, Sage) accepts its
own V restated and refuses any other with 400 `tier_value_immutable`.
`routing.temperature` is the hosted caller T: it is sent only on a turn
eligible to explore, on a cell whose `exploration_temperature` sets
`caller_temperature`, and the service clamps it to the cell's cap.
`routing.prices` and `routing.exclusive` are refused
(`prices_not_supported`). `x-vsr-routing-applied` and
`x-vsr-routing-unapplied` name what the turn applied.

### Caller-facing signals: routing.signals

`routing.signals` (for example `["topic.operation", "topic.domain"]`) asks
the policy service for caller-facing content signals. They are metadata for
the caller's own policy and change no route, so the member is accepted on
`/v1/routes` and on generation turns alike. The cell checks only its shape
(an array of distinct, non-empty strings; `[]` is the same as absent) and
forwards the names as the decide request's `signals`. It keeps no list of
signal names: the service admits or refuses them, and a refusal answers the
service's reason as `error.code` (`signal_not_supported` and
`signal_not_admitted` as 400, `signal_heads_unavailable` as 503). A lookup
answers the service's block, keyed by signal name, as the top-level `signals`
member; a generation turn answers it in the `x-vsr-signals` header as one
compact JSON object. A turn the service did not decide (a hold) has no block
and lists `signals` in `x-vsr-routing-unapplied`. Without `routing.signals`
nothing in the decide request or the answer changes.

### Describing the cell as one model

A gateway that fronts this cell as one model needs to say what that model is:
its context window, its output limit, whether it takes an image, whether it
takes a tool, what it costs. Those are per-arm facts, and the cell knows them,
so the model listing states them rather than leaving the gateway to hard-code
a copy. `GET /v1/models` lists the alias and, under its `routing` block, the
candidates the alias may resolve to:

```json
{
  "id": "rayline/arc-dev",
  "object": "model",
  "owned_by": "vllm-semantic-router",
  "routing": {
    "resolution": "virtual",
    "selectable": true,
    "default_route": true,
    "recipe": "default",
    "trust_turn_signal_headers": true,
    "candidates": [
      {
        "model": "worker-id",
        "provider_model": "worker/model-id",
        "provider": "openrouter",
        "thinking": { "mode": "off" },
        "vision": false,
        "tools": true,
        "context_window": 1048576,
        "max_output_tokens": 128000,
        "pricing": { "currency": "USD", "input_per_mtok": 0.56, "output_per_mtok": 1.76, "cache_read_per_mtok": 0.104, "cache_write_per_mtok": 0.56 },
        "disabled": false,
        "provider_pin": { "pinned": true, "order": ["z-ai"], "allow_fallbacks": false }
      }
    ]
  }
}
```

The candidates are listed under the alias and not as ids of their own,
because this cell refuses every id but the alias: they are what the selector
chooses among, not what a caller chooses. The gateway derives one model
document from them -- the smallest context window, the cheapest and dearest
rate, whether every selectable candidate takes a tool -- and addresses it by
the alias.

Every value is read off the loaded config and nothing else. The list is the
arms of the alias's `rayline_arc` decision in artifact order, so the array
position is the arm ordinal, and `model` names the arm the way a route's
`worker` does. Only a `rayline_arc` decision is described: its arm set is
fixed, every arm is a plain model ref, and the decision takes no route
action, no minimum and no algorithm-owned models, so the list is exactly
what the artifact chooses among. An alias whose decisions are of any other
kind carries no `candidates` key; those algorithms resolve a request through
paths the refs alone do not describe, and are a follow-up.
`provider_model` is the id it dispatches as.
`thinking.mode` is the decision's `use_reasoning` for that arm. `vision` is the
card's verdict, which is capable when the card is silent; `tools` is the
card's positive `tools` claim, which an unmarked card does not make.
`context_window` and `max_output_tokens` are the card's `context_window_size`
and `max_output_tokens`, null where the card declares none. `pricing` is the
card's rate card in the route lookup's spelling, and `disabled` is the card's
out-of-service flag: a disabled arm is listed, so the arms keep their
artifact ordinals, and marked, so the gateway leaves it out of what it
derives. `provider_pin` is present on an arm dispatched through OpenRouter:
`{"pinned": false}` when the card sets no `provider_preferences`, so
OpenRouter chooses the provider per request, and otherwise `pinned: true`
beside the card's `provider_preferences` in their wire spelling (`order`,
`only`, `ignore`, `allow_fallbacks`, `require_parameters`,
`data_collection`, `zdr`, `max_price`; an unset member is absent). It is
the provider object a Chat Completions or Messages body carries, and the one
every private turn carries on any format, with its data mode added. A
standard turn's native Responses body carries none.

Beside the candidates, the alias carries `routing.max_context_tokens` when
the decision declares `max_context_tokens` ("The cell's context limit"
above): the longest context the cell promises to score, which bounds the
window a gateway may advertise for the alias whatever the arms' windows are.
It is absent when the decision declares none. The alias also carries
`routing.trust_turn_signal_headers`: whether the decision reads the
gateway's turn-signal headers, the privacy headers
(`x-rayline-privacy-mode`, `x-rayline-privacy-allowed-arms`) among them;
false for an artifact-mode decision, which has no policy service. A gateway
computes a private request's allowed arms from `provider_pin` and sends the
privacy headers only to an alias that trusts them. Beside them it may send
`x-rayline-privacy-allowed-endpoints: <arm>=<tag>|<tag>,...`, the endpoint
tags each allowed arm may be served by: the cell keeps an arm's endpoints to
the ones its pin reaches in the routing-price feed and the header lists, an
arm the header leaves out or none of whose reachable endpoints it lists is
excluded, and a header it cannot parse excludes every arm. An arm listed as
`<arm>=`, with no tags, is allowed and goes out on its own pin, unpicked;
an arm id may hold `@`. A private turn without the header is not picked:
its arm's pin goes out with the data-use members. With no feed the
cell masks by the arm names alone. A picked endpoint is sent as the
gateway's pinned block: `only` and `order` the tag, no fallbacks, every
endpoint the feed records under the tag in `ignore`, and `max_price` at the
tag's recorded prompt and completion price (a lower configured cap stays). `routing.served_endpoint_header` is true
on an ARC alias whose policy service has `routing_prices` configured, and
false on one without it: the cell states the endpoint that served a turn in
`x-vsr-served-endpoint` whenever it picked the endpoint or the feed records
the arm's one tag as a leaf, so a gateway
may treat a successful turn without the header as one OpenRouter routed
freely, and a feed-less cell, which never sends it, does not claim to. Nothing else about the
decision is published: the gateway derives its document from the candidates and that
limit, and when the arm set changes the candidates change with it, so there
is no artifact pin to key on.

Two things about the numbers. `max_output_tokens` is also the limit the
router dispatches when a request states none of its own, so declaring it on a
card changes what such a request is sent. And `context_window` is enforced at
selection as a mask, not a filter: a turn longer than an arm's window excludes
that arm where it stands, the way an image turn excludes a text-only arm, and
a turn longer than every arm's window fails closed with `no_context_arm`, a
400 `prompt is too long`. The router's generic context filter, which removes a
plain decision's candidate from the list, is not applied to a `rayline_arc`
decision, because a shortened positional list does not steer a turn, it fails
it with `candidate_count`. Declare windows on ARC cards only on a build that
carries the mask; an earlier build applies the filter and fails every turn
above the smallest declared window.

### The ARC public ids on a tier cell

The ARC product ids are bare -- `arc-swift`, `arc-sage` and the configurable
`arc-1.0` -- and the prefixed `rayline/arc-swift`, `rayline/arc-sage` and
`rayline/arc-1.0` stay accepted aliases. A cell serves one product at its own
operating point, so its `auto_model_names` lists that product's ids, bare and
prefixed, beside any internal alias the gateway dispatches under, and nothing
else:

```yaml
global:
  router:
    auto_model_names: ["rayline/arc-dev", "arc-sage", "rayline/arc-sage"]
```

Both spellings resolve to the same decision and list the same candidates, and
another tier's ids are refused like any unknown model: a tier turn is never
answered by another tier's cell. A deployment whose ingress mirrors the
allow-list (an Envoy Lua guard, for example) lists the same ids there.

## Deployment

The public Helm profile is
`deploy/helm/semantic-router/values-rayline-arc.yaml`. It mounts an existing
read-only `rayline-arc-artifact` PVC and reads credentials and private pins
from an existing `rayline-arc-runtime` Secret. Before deployment:

1. Populate the PVC from the immutable artifact revision. Do not use a mutable
   tag, and do not edit the mounted artifact in place.
2. Create the Secret keys named in the profile, including the protected Modal
   encoder endpoint, Modal proxy credentials, Redis address/password, and
   OpenRouter key.
3. Create a private values overlay containing every artifact-declared logical
   arm in exact manifest order. Its provider model, provider slug, thinking
   mode, and four cache-aware prices must match the manifest exactly.
4. Deploy the protected Rung B encoder from
   `src/vllm-plugins/rayline_arc_io/modal_service.py` only after its CUDA
   correctness gate passes.
5. For replica mode, provide stable IDs and independent endpoints in the
   private values overlay. Do not place a load balancer behind one replica ID;
   the ID is the retained-state owner.

Render and deploy a pinned chart release:

```bash
helm upgrade --install semantic-router \
  deploy/helm/semantic-router \
  --namespace semantic-router \
  --create-namespace \
  --values deploy/helm/semantic-router/values-rayline-arc.yaml \
  --values /private/rayline-arc-values.yaml \
  --atomic --wait
```

Readiness is intentionally fail closed. A missing credential, unavailable
encoder or Redis store, mutable/mismatched artifact, build/plugin/capability
drift, arm-order mismatch, provider mismatch, or pricing mismatch keeps ARC
unavailable rather than selecting a default arm.

For local CPU integration, `make rayline-arc-test-integration` builds and runs
real Envoy, Semantic Router, and Redis with a generated full-shape synthetic
artifact plus contract-faithful encoder and provider doubles. It covers both
arms, dispatch ownership, 2xx/non-2xx transactions, stream abort, client
cancel, same-episode fencing, cross-episode concurrency, two-replica affinity,
explicit-status failover, cooldown recovery, close fanout, stable-zero retained
sessions, router restart, and log privacy. It does not claim Qwen/CUDA
correctness; the Modal CUDA gate is separate.

## Rollback

Keep the prior Helm release, encoder deployment, artifact PVC, private values
overlay, and Secret version available as one immutable set. If readiness or
live canaries fail, stop admitting ARC traffic and roll back the router:

```bash
helm history semantic-router --namespace semantic-router
helm rollback semantic-router <LAST_GOOD_REVISION> \
  --namespace semantic-router --wait
```

Restore the matching previous encoder deployment and Secret/PVC references if
they changed. Do not point old router code at a new artifact or rewrite an
artifact in place. Verify `/health`, one public synthetic request per arm,
Redis episode advancement on 2xx, and absence of privacy canaries in logs
before restoring traffic. Delete or scale down the failed Modal deployment
after traffic is removed so it cannot continue incurring GPU cost.

## Status

This algorithm remains experimental. It is architecture-parity support, not a
model-quality or promotion claim. Production readiness additionally requires
the GPU numerical gates, Redis transaction tests, provider dispatch checks,
privacy canary, and full-stack acceptance described by the implementation
plan.
