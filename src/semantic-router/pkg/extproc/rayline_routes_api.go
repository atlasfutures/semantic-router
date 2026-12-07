/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package extproc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/google/uuid"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/raylinearc"
)

// raylineRoutesAPIPath answers one question -- where should this request go --
// and the body it asks it with is the request the caller was about to send.
//
// It is served from here rather than from the management listener because the
// decision is a property of the data plane: the selector, the episode store
// and the turn normalizer all live behind this filter, and the ingress
// listener already delivers this path to it. Exposing the management listener
// would mean a new Envoy cluster for a surface that is not management.
const raylineRoutesAPIPath = "/v1/routes"

const (
	// raylineRoutesSessionHeader names the conversation this decision belongs
	// to. Absent means stateless, which is what a playground wants:
	// experimenting must not advance a real conversation's trajectory.
	raylineRoutesSessionHeader = "x-rayline-session"
	// raylineRoutesBranchHeader separates concurrent subagent lanes inside one
	// conversation, so they do not collapse onto a single trajectory.
	raylineRoutesBranchHeader = "x-rayline-branch"
	// raylineRoutesCheckpointHeader pins a checkpoint. This cell serves one
	// artifact, so a pin that names anything is reported rather than honoured.
	raylineRoutesCheckpointHeader = "x-rayline-checkpoint"
	// raylineRoutesFormatHeader lets a caller state the dialect instead of
	// having it inferred. The body stays exactly what they were going to
	// send, which is the point of the endpoint, and the one thing the body
	// cannot always say about itself is which of two overlapping dialects it
	// is written in.
	raylineRoutesFormatHeader = "x-rayline-format"
	// raylineRoutesRouteIDHeader carries a caller-minted id. Adopting it means
	// one id spans the caller's own record and this router's.
	raylineRoutesRouteIDHeader = "x-rayline-route-id"
)

// raylineRouteIDPrefix marks an id as naming a route rather than a request or
// a session. It is spelled out rather than reused from the legacy consult's
// rt_ because the two are minted by different parties and joining them by
// prefix would be a coincidence, not a contract.
const raylineRouteIDPrefix = "rte_"

// raylineRoutesResponse is the decision as a caller reads it.
//
// Every field here is a bounded fact about the choice. Provider order,
// fallback flags and dialect rewriting are deliberately absent: those are
// how this router would have executed the call, and executing it is the
// caller's job now.
type raylineRoutesResponse struct {
	RouteID string `json:"route_id"`
	Object  string `json:"object"`
	Model   string `json:"model"`
	// Worker and Provider identify WHICH arm was selected. Two arms may serve
	// the same model through different providers at different prices -- the
	// manifest requires worker ids to be unique, not model names -- so the
	// model alone cannot be executed faithfully.
	Worker       string                 `json:"worker"`
	Provider     string                 `json:"provider,omitempty"`
	Thinking     raylineRoutesThinking  `json:"thinking"`
	Checkpoint   string                 `json:"checkpoint,omitempty"`
	Alternatives []raylineRoutesScore   `json:"alternatives"`
	Baseline     *raylineRoutesBaseline `json:"baseline,omitempty"`
	Pricing      raylineRoutesPricing   `json:"selected_pricing"`
	Warnings     []string               `json:"warnings"`
	Episode      *raylineRoutesEpisode  `json:"episode,omitempty"`
	Usage        raylineRoutesUsage     `json:"usage"`
	LatencyMS    int64                  `json:"latency_ms"`
	// ThinkingLevel and PolicyActionID name the policy-service action, which
	// two routes on one worker differ by; absent outside that mode.
	ThinkingLevel  string `json:"thinking_level,omitempty"`
	PolicyActionID string `json:"policy_action_id,omitempty"`
	// Identity is the route's own identity (pathfinder #5874), on a
	// policy-service lookup with routing controls.
	Identity *raylineRoutesIdentity `json:"identity,omitempty"`
	// Receipt is the route's own receipt (hybrid routing v2).
	Receipt *raylineRoutesReceipt `json:"receipt,omitempty"`
	// Presets, Custom and Routing are the Decisions results and the echo of
	// the request's routing block (pathfinder#5664), on a cell that serves
	// routing controls: presets always, custom exactly when routing.value_usd
	// was sent, routing exactly when the request carried it. Exploration is
	// the service's record for the lookup's own decision when the request
	// asked for a temperature and the service reported one
	// (memex-desktop#7531 reads it).
	Presets     *raylineRoutesPresets     `json:"presets,omitempty"`
	Custom      *raylineRoutesResult      `json:"custom,omitempty"`
	Routing     *raylineRoutesRoutingEcho `json:"routing,omitempty"`
	Exploration json.RawMessage           `json:"exploration,omitempty"`
	// Candidates and CandidatesContext are the offered stage-one table and
	// its context (pathfinder#5717), present exactly when the request asked
	// for predictions and the cell applied them: JSON null off a boundary.
	Candidates        json.RawMessage `json:"candidates,omitempty"`
	CandidatesContext json.RawMessage `json:"candidates_context,omitempty"`
	// Signals is the policy service's signals block (pathfinder #5943),
	// keyed by signal name and passed through as the service wrote it;
	// present exactly when the request sent routing.signals.
	Signals json.RawMessage `json:"signals,omitempty"`
}

type raylineRoutesThinking struct {
	Mode string `json:"mode"`
	// BudgetTokens is null rather than zero when thinking is off, so a caller
	// reading it as a number cannot mistake "no budget applies" for "a budget
	// of zero applies".
	BudgetTokens *uint64 `json:"budget_tokens"`
}

type raylineRoutesScore struct {
	Model string `json:"model"`
	// Which arm, not just which model. Two arms can serve one model through
	// different providers at different prices, so a list keyed on the model
	// alone repeats itself and explains nothing.
	Worker   string  `json:"worker"`
	Provider string  `json:"provider,omitempty"`
	Score    float64 `json:"score"`
	// ActionID and ThinkingLevel are the exact action the arm's score came
	// from (pathfinder#5717); absent from a cell that does not know it.
	ActionID      string `json:"action_id,omitempty"`
	ThinkingLevel string `json:"thinking_level,omitempty"`
}

type raylineRoutesPricing struct {
	InputPerMTok      float64 `json:"input_per_mtok"`
	OutputPerMTok     float64 `json:"output_per_mtok"`
	CacheReadPerMTok  float64 `json:"cache_read_per_mtok"`
	CacheWritePerMTok float64 `json:"cache_write_per_mtok"`
}

type raylineRoutesBaseline struct {
	Model             string  `json:"model"`
	InputPerMTok      float64 `json:"input_per_mtok"`
	OutputPerMTok     float64 `json:"output_per_mtok"`
	CacheReadPerMTok  float64 `json:"cache_read_per_mtok"`
	CacheWritePerMTok float64 `json:"cache_write_per_mtok"`
}

type raylineRoutesEpisode struct {
	TurnIndex int  `json:"turn_index"`
	Stayed    bool `json:"stayed"`
}

type raylineRoutesUsage struct {
	EncodedInputTokens int `json:"encoded_input_tokens"`
	CacheReadTokens    int `json:"cache_read_tokens"`
}

// raylineRoutesAPIEnabled reports whether this deployment serves the endpoint.
//
// It is off until an operator turns it on, even where an ARC decision is
// configured. The endpoint drives the encoder with no paying turn behind it,
// so a cell should not acquire that traffic by upgrading.
func (r *OpenAIRouter) raylineRoutesAPIEnabled() bool {
	return r.raylineRoutesConfig() != nil
}

// raylineRoutesDecisionIn is the ARC decision among decisions that turns
// the endpoint on, or nil.
func raylineRoutesDecisionIn(decisions []config.Decision) *config.Decision {
	for index := range decisions {
		algorithm := decisions[index].Algorithm
		if !raylineARCSelection(algorithm) || algorithm.RaylineARC == nil {
			continue
		}
		if algorithm.RaylineARC.RoutesAPI.Enabled {
			return &decisions[index]
		}
	}
	return nil
}

// raylineRoutesDecision is the routes-enabled ARC decision of a recipe (the
// top-level decisions for the default recipe), or nil where that recipe does
// not serve lookups.
func (r *OpenAIRouter) raylineRoutesDecision(recipe *config.RoutingRecipe) *config.Decision {
	if r == nil || r.Config == nil {
		return nil
	}
	if recipe == nil || recipe.Name == config.DefaultRecipeName {
		return raylineRoutesDecisionIn(r.Config.Decisions)
	}
	return raylineRoutesDecisionIn(recipe.Profile.Decisions)
}

// raylineRoutesEncodesToolNames reports whether the decision shows the
// selector the turn's tool names, which decides what the tools warning can
// honestly claim.
func raylineRoutesEncodesToolNames(decision *config.Decision) bool {
	return decision != nil && decision.Algorithm.RaylineARC.IncludeToolNames
}

// raylineRoutesConfig returns the endpoint's configuration, or nil where this
// deployment does not serve it: the default recipe's, which is what turns the
// endpoint on.
func (r *OpenAIRouter) raylineRoutesConfig() *config.RaylineARCRoutesAPIConfig {
	decision := r.raylineRoutesDecision(nil)
	if decision == nil {
		return nil
	}
	return &decision.Algorithm.RaylineARC.RoutesAPI
}

// raylineRoutesTier resolves the lookup's model to the recipe and decision
// that serve it. A body whose model cannot be read resolves to the default
// recipe, and the body checks that follow refuse it. A tier this cell does
// not serve is refused (404 model_not_served), and any other ARC-shaped name
// as unknown_model: neither is ever decided on another tier's recipe.
func (r *OpenAIRouter) raylineRoutesTier(body []byte) (*config.RoutingRecipe, *config.Decision, *routesContractError) {
	var envelope struct {
		Model json.RawMessage `json:"model"`
	}
	var model string
	if json.Unmarshal(body, &envelope) != nil || json.Unmarshal(envelope.Model, &model) != nil {
		return r.Config.DefaultRecipe(), r.raylineRoutesDecision(nil), nil
	}
	// A public tier this cell does not serve is the contract's 404
	// model_not_served; any other ARC-shaped name is not an ARC id at all.
	refusal := &routesContractError{
		status: 404, errType: "not_found_error", code: "model_not_served", message: "Model not found: " + model,
	}
	if raylineARCCanonicalTier(model) == "" {
		refusal = routesInvalid("unknown_model", "Unknown ARC model or pin: "+model+
			". ARC ids are arc-1.0, arc-sage, arc-swift.")
	}
	recipe, ok := raylineARCRecipeForModel(r.Config, model)
	if !ok {
		return nil, nil, refusal
	}
	decision := r.raylineRoutesDecision(recipe)
	if decision == nil {
		if raylineARCCanonicalTier(model) != "" || raylineARCShapedModel(model) {
			return nil, nil, refusal
		}
		// A name outside the ARC namespace that some non-ARC recipe
		// selects is not a tier: a lookup reads it as it always has.
		recipe = r.Config.DefaultRecipe()
		decision = r.raylineRoutesDecision(recipe)
	}
	return recipe, decision, nil
}

// raylineRoutesModelOf is the body's top-level model, or "".
func raylineRoutesModelOf(body []byte) string {
	var envelope struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(body, &envelope)
	return envelope.Model
}

// raylineRoutesCellModelNames are the names this cell itself serves besides
// the public ids: its auto model names and its entrypoint names (the tiers'
// versioned ids on a multi-recipe cell).
func (r *OpenAIRouter) raylineRoutesCellModelNames() []string {
	names := append([]string{}, r.Config.EffectiveAutoModelNames()...)
	for _, entrypoint := range r.Config.Entrypoints {
		names = append(names, entrypoint.ModelNames...)
	}
	return names
}

// raylineRoutesCheckpoint composes the public checkpoint identity.
//
// The hash alone identifies the artifact but tells a reader nothing; the
// label alone is not unique across deployments that reuse a release name. The
// pair is readable and still pins exactly one artifact.
func raylineRoutesCheckpoint(label string, revisionHash string) string {
	if label == "" {
		return revisionHash
	}
	if revisionHash == "" {
		return label
	}
	return label + "." + revisionHash
}

// isRaylineRoutesRequest matches the request the body phase must answer itself
// instead of routing. Method is not re-checked: the header phase already
// refused everything but POST on this path.
func isRaylineRoutesRequest(ctx *RequestContext) bool {
	if ctx == nil {
		return false
	}
	return normalizeRequestPath(requestPathFromContext(ctx)) == raylineRoutesAPIPath
}

func requestPathFromContext(ctx *RequestContext) string {
	if ctx == nil || ctx.Headers == nil {
		return ""
	}
	return ctx.Headers[":path"]
}

// handleRaylineRoutesAPI answers one route lookup and returns an immediate
// response. It returns nil when the request is not a route lookup, so the
// body phase falls through to routing.
func (r *OpenAIRouter) handleRaylineRoutesAPI(
	body []byte,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if !isRaylineRoutesRequest(ctx) {
		return nil
	}
	// The body as sent, before the routing block is read out of it: the
	// refusal cache keys on what the caller sends again.
	sentBody := body
	if !r.raylineRoutesAPIEnabled() {
		return r.createRaylineRoutesError(ctx, 404, "not_found_error", "endpoint not found")
	}
	// The header phase already refused every other method. Checking again is
	// cheap, and the alternative is that one path reaching here without that
	// validation answers a GET with a route.
	if method := raylineRoutesHeader(ctx, ":method"); method != "" && method != "POST" {
		return r.createRaylineRoutesError(ctx, 405, "invalid_request_error", "method not allowed")
	}

	// The tier first: every setting below is the deciding recipe's own. A
	// tier this cell does not serve is refused after the body checks, so a
	// malformed body is still told what is wrong with it.
	recipe, target, tierRefusal := r.raylineRoutesTier(body)
	if tierRefusal != nil {
		target = r.raylineRoutesDecision(nil)
	} else if ctx != nil {
		ctx.RaylineARCIdentity = raylineARCIdentityFor(r.Config, recipe, raylineRoutesModelOf(body))
	}
	settings := &target.Algorithm.RaylineARC.RoutesAPI
	wireFormat, warnings, detail := readRaylineRoutesBody(body, raylineRoutesEncodesToolNames(target), raylineRoutesHeader(ctx, raylineRoutesFormatHeader))
	if detail != "" {
		return r.createRaylineRoutesError(ctx, 400, "invalid_request_error", detail)
	}
	warnings = append(warnings, raylineRoutesHeaderWarnings(ctx, settings)...)
	// The public routing controls (pathfinder#5664). A body's routing block
	// is read, validated and removed before the codec sees the body; on a
	// cell that does not serve them it is refused rather than ignored.
	// Presence first: on a cell that does not serve the controls, a body that
	// carries the block is unavailable whatever the block says.
	if settings.Routing == nil && raylineRoutesBodyCarriesRouting(body) {
		return r.createRaylineRoutesCodedError(ctx, &routesContractError{
			status: 503, errType: "api_error", code: "unavailable",
			message: "this ARC cell does not serve routing controls",
		})
	}
	routing, body, refusal := readRaylineRoutesRouting(body, r.raylineRoutesCellModelNames(),
		target.Algorithm.RaylineARC.PolicyService.EffectiveValueUSDMax())
	if refusal != nil {
		return r.createRaylineRoutesCodedError(ctx, refusal)
	}
	// Counted as soon as the envelope is known: what callers send, not what succeeds.
	metrics.RecordRaylineARCRoutesLookup(routing.executionVersion())
	if tierRefusal != nil {
		return r.createRaylineRoutesCodedError(ctx, tierRefusal)
	}
	if routing != nil && routing.prices != nil && ctx != nil && ctx.RaylineARCIdentity != nil {
		ctx.RaylineARCIdentity.priceProfile = headers.RaylinePriceProfileInline
	}
	var controls *selection.RaylineARCRouteControls
	if settings.Routing != nil {
		if unknown := raylineRoutesUnknownPriceModels(routing, r.raylineRoutesDecisionWorkerModels(target)); len(unknown) > 0 {
			return r.createRaylineRoutesCodedError(ctx, routesUnknownPriceModel(
				"routing.prices names a model this ARC release does not offer: "+strings.Join(unknown, ", ")+".", unknown))
		}
		controls = raylineRoutesControls(routing, settings.Routing, time.Now())
	}
	// The format the body was actually read under, recorded before selection
	// runs. wireFormatOf reads this when a decode fails, and without the
	// update it still held the path-derived default -- so a caller who sent
	// x-rayline-format: anthropic, and whose body the Anthropic codec then
	// refused, was told it "could not be read as openai.chat.v1 messages".
	if ctx != nil {
		ctx.SourceFormat = wireFormat
	}

	runtime := r.routeDecisionRuntimeState()
	if runtime == nil {
		return r.createRaylineRoutesError(
			ctx,
			503,
			"api_error",
			"route lookup is not available on this router",
		)
	}

	// The deadline is this endpoint's own, not the encoder's. The encoder is
	// configured for a dispatched turn that streams for minutes and wraps
	// whatever context it is handed; the caller here is waiting on an answer,
	// so the bound has to be imposed from outside.
	lookupContext, cancel := context.WithTimeout(
		r.raylineRoutesContext(ctx),
		settings.EffectiveDeadline(),
	)
	defer cancel()

	routeID := raylineRoutesRouteID(ctx)
	// Retry-storm protection comes before any encoder or episode work, in
	// cost order: a repeat of a request the decision just refused is
	// answered from memory; then the caller's own budget; then the lane.
	// The lane's wait is spent inside the lookup deadline: a lookup that
	// waited still answers within deadline_ms. The caller's and the lane's
	// slots are held until the backend answers, which for an ephemeral
	// lookup can be after this handler has (see raylineRoutesDecide).
	refusalKey := raylineRoutesRefusalKey(ctx, raylineRoutesCallerIdentity(ctx), sentBody)
	if replayed := r.replayRaylineRoutesRefusal(ctx, settings, refusalKey, routeID); replayed != nil {
		return replayed
	}
	callerTicket, refused := r.admitRaylineRoutesCaller(ctx, lookupContext, recipe, routeID)
	if refused != nil {
		return refused
	}
	ticket, refused := r.admitRaylineRoutesLookup(ctx, lookupContext, recipe, routeID)
	if refused != nil {
		callerTicket.Release()
		return refused
	}
	if callerTicket.Held() {
		ticket = ticket.Also(callerTicket.Release)
	}
	episode := raylineRoutesEpisodeIdentity(ctx)
	// Ephemeral unless this cell keeps episodes and the caller named a
	// conversation. Both halves are required: without the identity there is
	// no trajectory to join, and without the setting this cell does not keep
	// one to join it to.
	ephemeral := episode == "" || !settings.EpisodeWrites
	// A lookup carrying routing.execution is stateless: the caller owns its
	// execution state, so nothing is read from or written to an episode. An
	// ephemeral consult decides under a fresh random episode id, so no two
	// callers (nor two lookups) ever share an encoder session.
	if controls != nil && (controls.Execution != nil || controls.ExecutionV2 != nil) {
		ephemeral = true
	}
	// The service also decides these ephemerally (see RouteDecision); the
	// consult keeps the caller's flag so its own accounting of why still
	// runs.
	stateless := ephemeral || raylineARCRoutingJoinsNoEpisode(controls)
	started := time.Now()
	consult := raylineRoutesConsultWithControls(body, routeID, episode, ephemeral, wireFormat, controls, ctx.Headers, recipe.Name)
	// A lookup that is decided ephemerally, here or by the service (caller
	// prices, exclusive, exploration), may append to its conversation's
	// lookup session (rayline_routes_lookup_scope.go).
	consult.LookupScope = raylineRoutesLookupScope(authHeaderUserID(ctx), episode)
	if deadline, bounded := lookupContext.Deadline(); bounded {
		consult.CallerDeadline = deadline
	}
	decision, err := raylineRoutesDecide(
		lookupContext,
		&r.background,
		runtime.RouteDecision,
		consult,
		ticket,
		settings.Admission.EffectiveAbandonedHoldTokensPerSecond(),
		stateless,
	)
	if err != nil {
		response := r.raylineRoutesFailure(ctx, lookupContext, routeID, err)
		// Only a decision that read no episode state is the same for the
		// same request: a tracked lookup's refusal can depend on what its
		// episode held, or failed to read, at that moment.
		if stateless {
			r.rememberRaylineRoutesRefusal(settings, refusalKey, response)
		}
		return response
	}

	decisionFields := map[string]interface{}{
		"routing_decision_id": routeID,
		"selected_worker":     decision.SelectedWorker,
		"worker_model":        decision.WorkerModel,
		"interface":           "routes",
		"recipe":              string(recipe.Name),
		"routing_execution":   routing.executionVersion(),
	}
	addRaylineRoutesEncodeFields(decisionFields, decision.Encode)
	logging.ComponentEvent("extproc", "routing_decision", decisionFields)
	if ctx != nil && ctx.RaylineARCIdentity != nil {
		ctx.RaylineARCIdentity.arm, ctx.RaylineARCIdentity.model = decision.SelectedWorker, decision.WorkerModel
	}
	// Same claim as the error path: this body is the route contract, not an
	// inference response to be re-encoded into a client protocol.
	payload := raylineRoutesPayload(
		routeID,
		raylineRoutesCheckpoint(settings.CheckpointLabel, decision.Checkpoint),
		decision,
		raylineRoutesToolWarnings(warnings, decision.ToolsEncoded),
		time.Since(started),
	)
	if controls != nil {
		if err := raylineRoutesAddResults(&payload, routing, decision); err != nil {
			return r.raylineRoutesFailure(ctx, lookupContext, routeID,
				fmt.Errorf("%w: %w", routerruntime.ErrRouteDecisionInconsistent, err))
		}
	}
	ctx.ImmediateResponseEncoded = true
	if controls != nil && controls.ExecutionV2 != nil && len(controls.ExecutionV2.StandIns) > 0 {
		// The executor is answered under the plain actions it offered
		// (rayline_arc_plain_stand_in.go).
		encoded, err := json.Marshal(payload)
		if err == nil {
			encoded, err = renamePlainAliasesInAnswer(encoded, controls.ExecutionV2.StandIns)
		}
		if err != nil {
			return r.raylineRoutesFailure(ctx, lookupContext, routeID, err)
		}
		return r.createJSONResponse(200, json.RawMessage(encoded))
	}
	return r.createJSONResponse(200, payload)
}

// raylineRoutesContext keeps the decision on the request's own trace, and
// falls back to the processing context only when the header phase recorded
// none.
func (r *OpenAIRouter) raylineRoutesContext(ctx *RequestContext) context.Context {
	if ctx != nil && ctx.TraceContext != nil {
		return ctx.TraceContext
	}
	return context.Background()
}

// raylineRoutesDecide runs the lookup's decision and frees its admission slot
// when the backend answers.
//
// A tracked lookup decides on the lookup's own context, as before: detached,
// an abandoned lookup would still commit its episode turn. Its deadline
// cancels the decision but not the encode the policy container already
// started, so a tracked lookup that ends with its context done keeps its
// slot for that encode's estimated duration (raylineRoutesAbandonedHold);
// one that answers, or is refused while its caller still waits, frees it at
// once. An ephemeral lookup that holds a slot decides on a context
// detached from the caller and bounded by RouteLookupDetachBound, because the
// backend does not stop encoding when the caller stops waiting: freeing the
// slot at the 504 would admit the next lookup onto a backend still busy with
// this one. The caller still waits only inside its own deadline; the late
// answer is discarded, and the slot is freed when it arrives. The detached
// run is counted in background, so the router that owns the backend's
// clients is not closed under it by a reload.
func raylineRoutesDecide(
	lookupContext context.Context,
	background *sync.WaitGroup,
	decide func(context.Context, routerruntime.RouteDecisionRequest) (routerruntime.RouteDecision, error),
	request routerruntime.RouteDecisionRequest,
	ticket raylinearc.RouteLookupTicket,
	holdTokensPerSecond int,
	ephemeral bool,
) (routerruntime.RouteDecision, error) {
	if !ticket.Held() {
		return decide(lookupContext, request)
	}
	// A caller that left while queued starts no encode nobody waits for.
	if err := lookupContext.Err(); err != nil {
		ticket.Release()
		return routerruntime.RouteDecision{}, err
	}
	if !ephemeral {
		started := time.Now()
		held := false
		// Every exit that schedules no delayed release frees the slot now,
		// a panic included: the panic goes on up, the slot does not leak.
		defer func() {
			if !held {
				ticket.Release()
			}
		}()
		decision, err := decide(lookupContext, request)
		if lookupContext.Err() == nil {
			return decision, err
		}
		now := time.Now()
		leaseLeft, leased := ticket.LeaseRemaining(now)
		hold := raylineRoutesAbandonedHold(
			raylineRoutesEncodeTokens(decision, request.Body), holdTokensPerSecond,
			now.Sub(started), leaseLeft, leased,
		)
		logging.ComponentEvent("extproc", "rayline_routes_abandoned_hold", map[string]interface{}{
			"routing_decision_id": request.DecisionID,
			"hold_ms":             hold.Milliseconds(),
		})
		if hold <= 0 {
			return decision, err
		}
		// Counted in background, so a reload's Close waits for the release
		// rather than closing the gate's Redis client under it.
		held = true
		background.Add(1)
		time.AfterFunc(hold, func() {
			defer background.Done()
			ticket.Release()
		})
		return decision, err
	}
	detached, cancel := context.WithTimeout(context.WithoutCancel(lookupContext), raylinearc.RouteLookupDetachBound)
	type outcome struct {
		decision routerruntime.RouteDecision
		err      error
	}
	answered := make(chan outcome, 1)
	background.Add(1)
	go func() {
		defer background.Done()
		// Released from in here, not by the handler returning: the slot is
		// the backend's, and the backend is busy until this call returns.
		defer ticket.Release()
		defer cancel()
		defer func() {
			if recovered := recover(); recovered != nil {
				answered <- outcome{err: fmt.Errorf("route decision panicked: %v", recovered)}
			}
		}()
		decision, err := decide(detached, request)
		answered <- outcome{decision: decision, err: err}
	}()
	select {
	case result := <-answered:
		return result.decision, result.err
	case <-lookupContext.Done():
		return routerruntime.RouteDecision{}, lookupContext.Err()
	}
}

// raylineRoutesFailure classifies a failed lookup.
//
// Expiry is read from the lookup's own context rather than from the error.
// The selector converts every failure into a bounded class string on purpose,
// so a cancelled encode arrives here as "encoder" and a cancelled lease as
// "episode_timeout", neither of which unwraps to context.DeadlineExceeded.
// The context is the only thing that still knows, and it is sufficient: if
// this deadline fired, the lookup ran out of time whatever else also went
// errRaylineRoutesRequestShape distinguishes the two causes that reach this
// surface as an invalid body: a decision service that could not represent
// something the request carries, rather than a body the codec could not read.
// Both answer 400; only the message differs, so a caller is not told its body
// failed to parse when it parsed fine.
var errRaylineRoutesRequestShape = errors.New("the routing decision cannot represent this request")

// errRaylineRoutesStatelessPath distinguishes a third cause that reaches this
// surface as an invalid body: the turn asked to continue a stored conversation
// by id on a path that does not do stateful continuation. It answers 400 with
// statelessPathMessage, the same text the ExtProc path returns, so a caller
// sees one behaviour on both entrypoints (memex-desktop#7484).
//
// This is a tag matched by errors.Is, never a message: the text below is not
// what the caller reads, so it must not be mistaken for a second copy of
// statelessPathMessage and edited to match it.
var errRaylineRoutesStatelessPath = errors.New("route does not continue a stored conversation by id")

// errRaylineRoutesLookupDeadline tags a lookup-scoped decision whose
// deadline passed undecided, answered 504 deadline_exceeded.
var errRaylineRoutesLookupDeadline = errors.New("route lookup deadline passed before its decision")

// errRaylineRoutesUnknownPriceModel tags the service's refusal of a priced
// model its package does not offer (pathfinder#5668), answered 400
// unknown_price_model.
var errRaylineRoutesUnknownPriceModel = errors.New("routing.prices names a model the package does not offer")

// errRaylineRoutesCallerPricesUnsupported and ...Inconsistent tag the
// service's refusal of the caller's price world, each answered 400 with its
// own code (caller_prices_unsupported, caller_prices_inconsistent) rather
// than the generic request-shape refusal.
var (
	errRaylineRoutesCallerPricesUnsupported  = errors.New("the package cannot decide under caller prices")
	errRaylineRoutesCallerPricesInconsistent = errors.New("routing.prices prices one model group more than one way")
)

// raylineRoutesRefusedPriceModels are the models a service unknown_price_model
// refusal names; empty when it names none.
func raylineRoutesRefusedPriceModels(err error) []string {
	var failure *raylineARCSelectionFailure
	if errors.As(err, &failure) && failure.models != nil {
		return failure.models
	}
	return []string{}
}

// wrong on the way.
func (r *OpenAIRouter) raylineRoutesFailure(
	ctx *RequestContext,
	lookupContext context.Context,
	routeID string,
	err error,
) *ext_proc.ProcessingResponse {
	contended := errors.Is(err, routerruntime.ErrRouteDecisionContended)
	invalid := errors.Is(err, routerruntime.ErrRouteDecisionInvalidBody)
	// A refused routing.execution answers its own code, before anything else.
	var executionRefusal *routeExecutionRefusal
	if errors.As(err, &executionRefusal) {
		return r.createRaylineRoutesCodedError(ctx, executionRefusal.contract())
	}
	// So does a refused routing.signals, with the service's own reason.
	var signalRefusal *routeSignalRefusal
	if errors.As(err, &signalRefusal) {
		return r.createRaylineRoutesCodedError(ctx, signalRefusal.contract())
	}
	// A lookup-scoped decision that found its deadline passed says so itself:
	// on a detached lookup its answer can arrive before the lookup's own
	// context has registered the expiry.
	expired := errors.Is(lookupContext.Err(), context.DeadlineExceeded) || errors.Is(err, errRaylineRoutesLookupDeadline)
	logging.ComponentErrorEvent("extproc", "routing_decision_failed", map[string]interface{}{
		"routing_decision_id": routeID,
		"error":               err.Error(),
		"contended":           contended,
		"deadline_exceeded":   expired,
	})
	// A request the decision could not read is the caller's to fix, and no
	// amount of retrying changes that, so answering 503 would blame a healthy
	// router for a request that can never succeed. Two causes reach here: the
	// codec refused the body (it passed the shallow envelope check and failed
	// the real decode -- a bad role, a malformed content block, a missing
	// required field), or a decision service could not represent something the
	// request carries. The message distinguishes them, because "could not be
	// read as messages" is wrong for a body that parsed.
	if invalid && errors.Is(err, errRaylineRoutesUnknownPriceModel) {
		return r.createRaylineRoutesCodedError(ctx, routesUnknownPriceModel(
			"routing.prices names a model this ARC release does not offer.", raylineRoutesRefusedPriceModels(err)))
	}
	if invalid && errors.Is(err, errRaylineRoutesCallerPricesUnsupported) {
		return r.createRaylineRoutesCodedError(ctx, routesInvalid("caller_prices_unsupported",
			"this ARC release cannot decide under caller prices; send the lookup without routing.prices."))
	}
	if invalid && errors.Is(err, errRaylineRoutesCallerPricesInconsistent) {
		return r.createRaylineRoutesCodedError(ctx, routesInvalid("caller_prices_inconsistent",
			"routing.prices prices one ARC model group more than one way; price every model of a group alike."))
	}
	if invalid {
		detail := "request body could not be read as " + string(wireFormatOf(ctx)) + " messages"
		if errors.Is(err, errRaylineRoutesRequestShape) {
			detail = requestShapeRefusalMessage
		}
		if errors.Is(err, errRaylineRoutesStatelessPath) {
			detail = statelessPathMessage
		}
		return r.createRaylineRoutesError(ctx, 400, "invalid_request_error", detail)
	}
	// A decision the service answered inconsistently with the request's
	// routing controls is withheld: never shown as applied.
	if errors.Is(err, routerruntime.ErrRouteDecisionInconsistent) {
		return r.createRaylineRoutesCodedError(ctx, &routesContractError{
			status: 502, errType: "api_error", code: "inconsistent_upstream",
			message: "route lookup returned a decision inconsistent with its routing controls",
		})
	}
	// A turn the policy would not decide is answered as the ExtProc path
	// answers it: 422 undecidable, never a default model. A private turn
	// with no allowed arm is the same 422 and says why.
	if errors.Is(err, routerruntime.ErrRouteDecisionNoPrivateArm) {
		return r.createRaylineRoutesError(ctx, 422, "invalid_request_error", noPrivateArmMessage)
	}
	if errors.Is(err, routerruntime.ErrRouteDecisionUndecidable) {
		return r.createRaylineRoutesError(ctx, 422, "invalid_request_error", undecidableMessage)
	}
	// A lookup that ran out of time is reported as exactly that. Folding it
	// into the 503 would tell the caller this router is unhealthy when the
	// honest answer is that it did not answer in the budget they are entitled
	// to, and the two have different fixes.
	if expired {
		return r.createRaylineRoutesCodedError(ctx, &routesContractError{
			status: 504, errType: "timeout_error", code: "deadline_exceeded",
			message: "route lookup exceeded its deadline",
		})
	}
	// Contention is not an outage. A 503 sends a caller into fallback and
	// reads as this router being down; a contended lookup is a healthy router
	// that is briefly busy with this very session, so it says so and says
	// when to come back.
	if contended {
		return raylineRoutesRetryAfter(r.createRaylineRoutesCodedError(ctx, &routesContractError{
			status: 429, errType: "rate_limit_error", code: "contended",
			message: "route lookup contended: the session or the encoder is briefly at capacity",
		}), raylineRoutesContendedRetrySeconds)
	}
	// Fail closed. The selector owns the choice and has no fallback arm, so
	// answering with a default here would replace a policy decision with this
	// handler's guess.
	return r.createRaylineRoutesError(ctx, 503, "api_error", "route lookup failed")
}

func raylineRoutesPayload(
	routeID string,
	checkpoint string,
	decision routerruntime.RouteDecision,
	warnings []string,
	elapsed time.Duration,
) raylineRoutesResponse {
	payload := raylineRoutesResponse{
		RouteID:      routeID,
		Object:       "route",
		Model:        decision.WorkerModel,
		Worker:       decision.SelectedWorker,
		Provider:     decision.Provider,
		Thinking:     raylineRoutesThinkingOf(decision.Thinking),
		Checkpoint:   checkpoint,
		Alternatives: raylineRoutesAlternatives(decision.Alternatives, decision.PredictionsApplied),
		Pricing:      raylineRoutesPricingOf(decision.SelectedPricing),
		Warnings:     append(warnings, decision.Warnings...),
		Usage: raylineRoutesUsage{
			EncodedInputTokens: decision.Usage.EncodedInputTokens,
			CacheReadTokens:    decision.Usage.CacheReadTokens,
		},
		LatencyMS:      elapsed.Milliseconds(),
		ThinkingLevel:  decision.ThinkingLevel,
		PolicyActionID: decision.PolicyActionID,
	}
	if payload.Warnings == nil {
		payload.Warnings = []string{}
	}
	if decision.Baseline.Model != "" {
		baseline := raylineRoutesPricingOf(decision.Baseline.Pricing)
		payload.Baseline = &raylineRoutesBaseline{
			Model:             decision.Baseline.Model,
			InputPerMTok:      baseline.InputPerMTok,
			OutputPerMTok:     baseline.OutputPerMTok,
			CacheReadPerMTok:  baseline.CacheReadPerMTok,
			CacheWritePerMTok: baseline.CacheWritePerMTok,
		}
	}
	if decision.Episode != nil {
		payload.Episode = &raylineRoutesEpisode{
			TurnIndex: decision.Episode.TurnIndex,
			Stayed:    decision.Episode.Stayed,
		}
	}
	return payload
}

func raylineRoutesPricingOf(pricing routerruntime.RoutePricing) raylineRoutesPricing {
	return raylineRoutesPricing{
		InputPerMTok:      pricing.InputPerMTok,
		OutputPerMTok:     pricing.OutputPerMTok,
		CacheReadPerMTok:  pricing.CacheReadPerMTok,
		CacheWritePerMTok: pricing.CacheWritePerMTok,
	}
}

func raylineRoutesThinkingOf(thinking routerruntime.RouteThinking) raylineRoutesThinking {
	rendered := raylineRoutesThinking{Mode: thinking.Mode}
	if thinking.BudgetTokens > 0 {
		budget := thinking.BudgetTokens
		rendered.BudgetTokens = &budget
	}
	return rendered
}

// raylineRoutesAlternatives renders the alternatives. Each names its action
// and thinking level only on an answer that carries predictions
// (pathfinder#5717): the fields belong to that answer, and every other
// answer is the one the contract states without them.
func raylineRoutesAlternatives(
	alternatives []routerruntime.RouteAlternative,
	withActions bool,
) []raylineRoutesScore {
	rendered := make([]raylineRoutesScore, 0, len(alternatives))
	for _, alternative := range alternatives {
		score := raylineRoutesScore{
			Model:    alternative.Model,
			Worker:   alternative.Worker,
			Provider: alternative.Provider,
			Score:    alternative.Score,
		}
		if withActions {
			score.ActionID, score.ThinkingLevel = alternative.ActionID, alternative.ThinkingLevel
		}
		rendered = append(rendered, score)
	}
	return rendered
}

// readRaylineRoutesBody discriminates the wire format from the body's own
// shape, so the same bytes serve this endpoint and the executing one.
//
// This is the discrimination the platform's own client already performs, kept
// here rather than pushed onto the caller as a protocol field: a field would
// be one more thing to get wrong, and getting it wrong would be silent.
func readRaylineRoutesBody(
	body []byte,
	encodesToolNames bool,
	formatHint string,
) (llmprotocol.WireFormat, []string, string) {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(body, &envelope); err != nil || envelope == nil {
		return "", nil, "request body must be a JSON object"
	}
	warnings := raylineRoutesBodyWarnings(envelope, encodesToolNames)
	_, hasInput := envelope["input"]
	raw, hasMessages := envelope["messages"]
	if !hasInput && !hasMessages {
		return "", nil, "request body must carry messages or input"
	}
	if hasMessages {
		var messages []json.RawMessage
		if err := json.Unmarshal(raw, &messages); err != nil || len(messages) == 0 {
			return "", nil, "messages must be a non-empty list of message objects"
		}
	}
	// The header is consulted before any inference, including the Responses
	// one. A caller who states the dialect has said the one thing the body
	// cannot always say about itself, and an override that some body shapes
	// silently outrank is not an override -- it is a second inference rule
	// the caller has no way to predict.
	if declared, ok := declaredWireFormat(formatHint); ok {
		return declared, warnings, ""
	}
	if hasInput {
		return llmprotocol.OpenAIResponsesV1, warnings, ""
	}
	format, certain := messagesDialect(envelope)
	if !certain {
		// Say so rather than route on a coin flip. The two dialects decode a
		// bare message array almost identically, so this is rarely visible --
		// which is exactly why it needs announcing when it happens.
		warnings = append(warnings, "format_inferred: the body carries no field unique to Anthropic Messages or Chat Completions, and was read as "+string(format))
	}
	return format, warnings, ""
}

// anthropicOnlyFields and chatOnlyFields are members that exist in one
// messages dialect and not the other. Neither list has to be exhaustive: it
// only has to be right, because a field in the wrong list would misread a
// well-formed body.
var (
	anthropicOnlyFields = []string{"system", "stop_sequences", "anthropic_version", "thinking"}
	// Roles Chat carries inside the message array. Anthropic hoists system
	// text to a top-level field, so a system or developer turn in messages[]
	// is Chat by construction.
	chatOnlyRoles  = map[string]bool{"system": true, "developer": true, "tool": true}
	chatOnlyFields = []string{
		"max_completion_tokens", "frequency_penalty", "presence_penalty",
		"logprobs", "top_logprobs", "n", "seed", "logit_bias",
	}
)

// messagesDialect separates Anthropic Messages from Chat Completions, and
// reports whether the body actually said which it was.
//
// An earlier version keyed solely on max_completion_tokens, so a Chat request
// that omitted it -- the field is optional -- was read as Anthropic. Reading
// several markers, in a defined order, removes that single point of failure:
// a body can only be misread now if it carries markers from both dialects,
// which is already malformed.
func messagesDialect(envelope map[string]json.RawMessage) (llmprotocol.WireFormat, bool) {
	if format, present := messagesRoleDialect(envelope["messages"]); present {
		return format, true
	}
	if format, present := messagesToolsDialect(envelope["tools"]); present {
		return format, true
	}
	for _, field := range anthropicOnlyFields {
		if _, present := envelope[field]; present {
			return llmprotocol.AnthropicMessagesV1, true
		}
	}
	for _, field := range chatOnlyFields {
		if _, present := envelope[field]; present {
			return llmprotocol.OpenAIChatV1, true
		}
	}
	// max_tokens deliberately decides nothing. It is required by Anthropic
	// Messages and accepted by Chat as a legacy field, so a Chat body using
	// it was being read as Anthropic and then interpreted under the wrong
	// codec. A field both dialects accept cannot discriminate between them.
	// A body with no marker at all is Chat. It cannot be valid Anthropic --
	// max_tokens is required there and would have been caught above -- so
	// defaulting the other way made every ordinary Chat request fail the
	// Anthropic codec and answer 400.
	return llmprotocol.OpenAIChatV1, false
}

// raylineRoutesBodyWarnings names what this router did with the body other
// than what the body asked for.
//
// A developer who sends tools and gets a well-formed decision back has no way
// to learn that the tools were never encoded, because the answer looks right
// either way. That is the class of mistake this array exists to retire.
// messagesRoleDialect reads the dialect off the message roles.
//
// A system, developer or tool role inside messages[] is Chat by
// construction, because Anthropic carries system text in a top-level field
// and tool results as content blocks on a user turn. A message carrying
// tool_calls is Chat for the same reason.
// declaredWireFormat reads an explicit dialect from the caller. An
// unrecognised value is ignored rather than refused: the body is still
// readable by inference, and failing a well-formed request over a header
// typo would be a worse answer than the one inference gives.
func declaredWireFormat(hint string) (llmprotocol.WireFormat, bool) {
	switch strings.ToLower(strings.TrimSpace(hint)) {
	case "anthropic", string(llmprotocol.AnthropicMessagesV1):
		return llmprotocol.AnthropicMessagesV1, true
	case "chat", string(llmprotocol.OpenAIChatV1):
		return llmprotocol.OpenAIChatV1, true
	case "responses", string(llmprotocol.OpenAIResponsesV1):
		return llmprotocol.OpenAIResponsesV1, true
	default:
		return "", false
	}
}

func messagesRoleDialect(raw json.RawMessage) (llmprotocol.WireFormat, bool) {
	if len(raw) == 0 {
		return "", false
	}
	var messages []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &messages); err != nil {
		return "", false
	}
	for _, message := range messages {
		if _, present := message["tool_calls"]; present {
			return llmprotocol.OpenAIChatV1, true
		}
		if _, present := message["tool_call_id"]; present {
			return llmprotocol.OpenAIChatV1, true
		}
		// Anthropic carries a tool call and its result as content blocks on
		// ordinary user and assistant turns. Such a body names no dialect any
		// other way -- its roles are ordinary and max_tokens says nothing --
		// so without this the commonest agentic Anthropic request in
		// existence falls through to Chat and is refused by a codec that has
		// no such blocks.
		if format, present := messageContentDialect(message["content"]); present {
			return format, true
		}
		var role string
		if err := json.Unmarshal(message["role"], &role); err != nil {
			continue
		}
		if chatOnlyRoles[role] {
			return llmprotocol.OpenAIChatV1, true
		}
	}
	return "", false
}

// anthropicOnlyContentBlocks are content block types Anthropic Messages
// defines and Chat Completions does not. Chat's own array form carries text
// and image_url blocks, and expresses tool traffic with the tool_calls member
// and the tool role instead, so these types cannot appear in a Chat body.
var anthropicOnlyContentBlocks = map[string]bool{
	"tool_use":          true,
	"tool_result":       true,
	"thinking":          true,
	"redacted_thinking": true,
}

// messageContentDialect reads the dialect off one message's content blocks.
// A string content, which both dialects accept, says nothing.
func messageContentDialect(raw json.RawMessage) (llmprotocol.WireFormat, bool) {
	if len(raw) == 0 {
		return "", false
	}
	var blocks []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return "", false
	}
	for _, block := range blocks {
		var blockType string
		if err := json.Unmarshal(block["type"], &blockType); err != nil {
			continue
		}
		if anthropicOnlyContentBlocks[blockType] {
			return llmprotocol.AnthropicMessagesV1, true
		}
	}
	return "", false
}

// messagesToolsDialect reads the dialect off the tool declarations.
//
// The two dialects declare the same tool differently and unmistakably:
// Anthropic puts the JSON Schema on input_schema at the top of the tool
// object, and Chat nests the whole callable under a function member. A body
// whose only distinguishing feature is its tools -- ordinary roles, plain
// string content, max_tokens -- is otherwise read as Chat and then refused.
func messagesToolsDialect(raw json.RawMessage) (llmprotocol.WireFormat, bool) {
	if len(raw) == 0 {
		return "", false
	}
	var tools []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &tools); err != nil {
		return "", false
	}
	for _, tool := range tools {
		if _, present := tool["function"]; present {
			return llmprotocol.OpenAIChatV1, true
		}
		if _, present := tool["input_schema"]; present {
			return llmprotocol.AnthropicMessagesV1, true
		}
		// A schema-less server tool -- web search, the advisor -- declares only
		// a type, which is the one thing it has. Chat expresses every tool as
		// type "function" with the callable nested under `function`, so a type
		// that is neither of the callable spellings, on an object carrying no
		// `function`, can only be Anthropic's. Without this the commonest
		// server-tool request has no marker at all, reads as Chat, and is
		// refused by a codec that has no such tool -- while the selector, which
		// now encodes these by their type, is told they were there.
		var toolType string
		if err := json.Unmarshal(tool["type"], &toolType); err != nil {
			continue
		}
		if toolType != "" && toolType != "function" && toolType != "custom" {
			return llmprotocol.AnthropicMessagesV1, true
		}
	}
	return "", false
}

func raylineRoutesBodyWarnings(
	envelope map[string]json.RawMessage,
	encodesToolNames bool,
) []string {
	warnings := []string{}
	if !declaresTools(envelope["tools"]) {
		// Presence is not the question. Clients commonly serialise an absent
		// tool collection as `"tools": []`, and a warning on that claims the
		// route was shaped by tools the projection never saw -- in the
		// encoding case, that names influenced a decision they took no part
		// in. Both spellings of "no tools" have nothing to explain.
		return warnings
	}
	// What the cell did with the tools, not what it used to do with them. On
	// a cell that encodes names, the old warning was simply false: the names
	// reached the selector and can change the arm it picks, so telling a
	// caller their tools did not influence the route would misdescribe the
	// decision they are being handed.
	if encodesToolNames {
		warnings = append(warnings, "tool_schemas_not_encoded: tool names influenced this route; their descriptions and schemas were not encoded")
		return warnings
	}
	warnings = append(warnings, raylineRoutesToolsNotEncoded)
	return warnings
}

// declaresTools reports whether the body actually offers the model a tool, as
// opposed to carrying the member with nothing in it.
func declaresTools(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	var tools []json.RawMessage
	if err := json.Unmarshal(raw, &tools); err != nil {
		// Not a list. Malformed rather than empty, and the codec will say so
		// in a moment -- warning about it here would explain a route that is
		// not going to exist.
		return false
	}
	return len(tools) > 0
}

// wireFormatOf reports the format this request was read as, for an error
// message that names it. Empty before the body phase has run.
func wireFormatOf(ctx *RequestContext) llmprotocol.WireFormat {
	if ctx == nil || ctx.SourceFormat == "" {
		return llmprotocol.AnthropicMessagesV1
	}
	return ctx.SourceFormat
}

func raylineRoutesHeaderWarnings(
	ctx *RequestContext,
	settings *config.RaylineARCRoutesAPIConfig,
) []string {
	warnings := []string{}
	if len(raylineRoutesHeader(ctx, raylineRoutesRouteIDHeader)) > raylinearc.MaxReportIDBytes {
		warnings = append(warnings, fmt.Sprintf("route_id_not_adopted: %s is longer than %d bytes, so this route id was minted instead",
			raylineRoutesRouteIDHeader, raylinearc.MaxReportIDBytes))
	}
	if raylineRoutesHeader(ctx, raylineRoutesCheckpointHeader) != "" {
		warnings = append(warnings, "checkpoint_not_pinned: this cell serves one checkpoint and the requested pin was ignored")
	}
	// A caller who sends a conversation id and gets a plausible route back has
	// no way to see that continuity was never applied. Every turn would look
	// like a first turn, and the only symptom is routing that is quietly worse
	// than it should be.
	if settings != nil && !settings.EpisodeWrites &&
		raylineRoutesHeader(ctx, raylineRoutesSessionHeader) != "" {
		warnings = append(warnings, "episode_not_tracked: this cell keeps no episodes for route lookups, so the conversation did not influence this route")
	}
	// A branch names a lane inside a conversation, so it means nothing
	// without the conversation. Sent alone it is silently dropped and the
	// lookup becomes ephemeral, which looks identical to a correct stateless
	// call: the caller gets a plausible route and loses every branch's
	// continuity and its retained encoder prefix with no symptom to read.
	if raylineRoutesHeader(ctx, raylineRoutesBranchHeader) != "" &&
		raylineRoutesHeader(ctx, raylineRoutesSessionHeader) == "" {
		warnings = append(warnings, "branch_ignored: "+raylineRoutesBranchHeader+" names a lane inside a conversation and was dropped because "+raylineRoutesSessionHeader+" was absent")
	}
	return warnings
}

// raylineRoutesEpisodeIdentity composes the episode this decision belongs to.
//
// It is the session exactly as a generation turn sends it in the episode
// header, because both paths hash that one string into the episode key, and
// a lookup and the turns of its conversation must land on one episode. Any
// encoding applied here and not there splits them.
//
// The branch is folded in the way the gateway folds it into the session,
// userId:conversationId[:branch]: two concurrent subagents on one
// conversation are two trajectories, and scoring them as one would make each
// read as the other's previous turn. Session "a" with branch "b" is the lane
// a generation turn sending "a:b" joins. That is not a collision between
// callers: whoever controls the session header already names any episode on
// generation, which hashes the raw value. Accounts stay apart on the lookup
// scope by its length-prefixed user (raylineRoutesLookupScope).
//
// An absent session yields an empty identity, which makes the lookup
// ephemeral. So does a cell with episode_writes off, whatever the caller
// sent.
func raylineRoutesEpisodeIdentity(ctx *RequestContext) string {
	session := raylineRoutesHeader(ctx, raylineRoutesSessionHeader)
	if session == "" {
		return ""
	}
	branch := raylineRoutesHeader(ctx, raylineRoutesBranchHeader)
	if branch == "" {
		return session
	}
	return session + ":" + branch
}

// raylineRoutesRouteID adopts the caller's id when it sent one, so a single id
// spans their record and ours, and mints one otherwise.
//
// An id longer than a report may name is not adopted: a lookup returns only
// route ids its caller can report (raylineRoutesHeaderWarnings says so).
func raylineRoutesRouteID(ctx *RequestContext) string {
	if adopted := raylineRoutesHeader(ctx, raylineRoutesRouteIDHeader); adopted != "" &&
		len(adopted) <= raylinearc.MaxReportIDBytes {
		return adopted
	}
	// Half a UUID, not a quarter. Eight hex characters is 32 bits, where a
	// birthday collision becomes likely in the tens of thousands of lookups --
	// well inside one busy day, and this id is the join key a support lookup
	// and a later settle call both rely on being unique.
	return raylineRouteIDPrefix + strings.ReplaceAll(uuid.NewString(), "-", "")[:16]
}

func raylineRoutesHeader(ctx *RequestContext, name string) string {
	if ctx == nil || ctx.Headers == nil {
		return ""
	}
	return strings.TrimSpace(ctx.Headers[name])
}

// raylineRoutesConsult composes the consult this endpoint sends the selector.
//
// It is a function rather than a literal at the call site so the surface can
// be asserted without standing up the whole selection stack. That mattered:
// the field was once added to the request type and to this endpoint's
// documentation without ever being set, which is indistinguishable from the
// bug it exists to prevent.
func raylineRoutesConsult(
	body []byte,
	routeID string,
	episode string,
	ephemeral bool,
	wireFormat llmprotocol.WireFormat,
	headers map[string]string,
) routerruntime.RouteDecisionRequest {
	return raylineRoutesConsultWithControls(body, routeID, episode, ephemeral, wireFormat, nil, headers, "")
}

// raylineRoutesConsultWithControls is the consult with the lookup's routing
// controls, nil for none.
func raylineRoutesConsultWithControls(
	body []byte,
	routeID string,
	episode string,
	ephemeral bool,
	wireFormat llmprotocol.WireFormat,
	controls *selection.RaylineARCRouteControls,
	headers map[string]string,
	recipe config.RecipeName,
) routerruntime.RouteDecisionRequest {
	return routerruntime.RouteDecisionRequest{
		Recipe:     string(recipe),
		Routing:    controls,
		Body:       body,
		DecisionID: routeID,
		SessionID:  episode,
		Ephemeral:  ephemeral,
		WireFormat: wireFormat,
		Headers:    headers,
		// Named, not defaulted. The two consult surfaces share one
		// RouteDecision method and disambiguate a multi-decision deployment
		// differently; an unset surface reads as the legacy consult and
		// resolves a different decision than this endpoint's own routes_api
		// claim.
		Surface: routerruntime.RouteDecisionSurfaceRoutes,
	}
}

// raylineRoutesGuardBreach answers a streamed body that broke an accumulation
// guard, in this endpoint's own envelope.
//
// It exists because the generic handling -- return the error, close the
// ExtProc stream, let Envoy decide -- resolves to "forward upstream" under
// failure_mode_allow, and forwarding is the one outcome this endpoint is
// defined by never producing.
func (r *OpenAIRouter) raylineRoutesGuardBreach(
	ctx *RequestContext,
	err error,
) *ext_proc.ProcessingResponse {
	// A report shares this path; its caller is told about its own body.
	what := "route lookup body"
	if isRaylineReportRequest(ctx) {
		what = "report body"
	}
	if errors.Is(err, ErrStreamedBodyTimeout) {
		return r.createRaylineRoutesError(
			ctx,
			504,
			"timeout_error",
			what+" did not arrive within the accumulation deadline",
		)
	}
	return r.createRaylineRoutesError(
		ctx,
		413,
		"invalid_request_error",
		what+" exceeds the accumulation limit",
	)
}

// raylineRoutesContendedRetrySeconds is how long a contended caller is told to
// wait. One second, because the thing it collided with is one turn's episode
// lease or one encoder slot, both of which clear in about that time. A longer
// delay would make a healthy router look unavailable.
const raylineRoutesContendedRetrySeconds = 1

// raylineRoutesRetryAfter says when to come back.
//
// A 429 that carries no Retry-After leaves an automated client with nothing
// to honour, and the default behaviour is then an immediate retry -- onto the
// same lease or the same encoder queue that produced the contention, which
// amplifies exactly what the refusal was trying to shed.
func raylineRoutesRetryAfter(
	response *ext_proc.ProcessingResponse,
	seconds int,
) *ext_proc.ProcessingResponse {
	immediate := response.GetImmediateResponse()
	if immediate == nil {
		return response
	}
	if immediate.Headers == nil {
		immediate.Headers = &ext_proc.HeaderMutation{}
	}
	immediate.Headers.SetHeaders = append(
		immediate.Headers.SetHeaders,
		&core.HeaderValueOption{
			Header: &core.HeaderValue{
				Key:      "retry-after",
				RawValue: []byte(strconv.Itoa(seconds)),
			},
		},
	)
	return response
}

// createRaylineRoutesError answers in the Anthropic error envelope rather than
// this router's own, because a caller of this endpoint is already parsing that
// envelope from the endpoint it would otherwise have called. One error path
// for both is the point of taking the same body.
func (r *OpenAIRouter) createRaylineRoutesError(
	ctx *RequestContext,
	statusCode int,
	errorType string,
	message string,
) *ext_proc.ProcessingResponse {
	response := r.createJSONResponse(statusCode, map[string]interface{}{
		"type": "error",
		"error": map[string]interface{}{
			"type":    errorType,
			"message": message,
		},
	})
	// Claim the body before the protocol contract re-encodes it. Every
	// immediate response at 400 or above is otherwise rewritten into the
	// source format's error shape, which for this path resolves to Chat --
	// so the envelope this endpoint documents, and its specific message,
	// would never reach a caller. Marking it encoded is how a producer says
	// the body is already in its final wire form.
	if ctx != nil {
		ctx.ImmediateResponseEncoded = true
	}
	return response
}

// raylineRoutesBodyCarriesRouting reports whether the body names a routing
// member at all, null included.
func raylineRoutesBodyCarriesRouting(body []byte) bool {
	var envelope map[string]json.RawMessage
	if json.Unmarshal(body, &envelope) != nil {
		return false
	}
	_, present := envelope["routing"]
	return present
}

const (
	raylineRoutesToolsNotEncoded       = "tools_not_encoded: tools were dropped before encoding and did not influence this route"
	raylineRoutesToolsNotEncodedPrefix = "tools_not_encoded:"
	raylineRoutesToolSchemasPrefix     = "tool_schemas_not_encoded:"
)

// raylineRoutesToolWarnings settles the tool warning against what the
// decision's encoding did with the request's tools. The body warnings name
// a tool only when the request declared one; a decision that encoded them
// drops the warning, one that did not states tools_not_encoded, and an
// unknown leaves the configured account as it was.
func raylineRoutesToolWarnings(warnings []string, encoded *bool) []string {
	if encoded == nil {
		return warnings
	}
	settled := make([]string, 0, len(warnings))
	for _, warning := range warnings {
		tool := strings.HasPrefix(warning, raylineRoutesToolsNotEncodedPrefix) || strings.HasPrefix(warning, raylineRoutesToolSchemasPrefix)
		switch {
		case !tool:
			settled = append(settled, warning)
		case !*encoded:
			settled = append(settled, raylineRoutesToolsNotEncoded)
		}
	}
	return settled
}

// raylineRoutesAbandonedHoldFixed is the fixed part of an abandoned tracked
// lookup's hold: a full encode's fixed cost (about 0.2 s) with margin.
var raylineRoutesAbandonedHoldFixed = time.Second

// raylineRoutesAbandonedLeaseMargin is how long before its cell-wide lease
// runs out an abandoned lookup's slot is released at the latest.
const raylineRoutesAbandonedLeaseMargin = time.Second

// raylineRoutesAbandonedHold is how much longer an abandoned tracked lookup
// keeps its slot, elapsed after its decision began: the encode it started,
// at tokensPerSecond, plus the fixed part, capped at RouteLookupDetachBound
// from the start, less what has already elapsed. A slot with a cell-wide
// lease (leased) is released at least raylineRoutesAbandonedLeaseMargin
// before leaseLeft runs out, so no other replica is admitted on an expired
// lease while this one still holds the slot. Zero or less: release now.
func raylineRoutesAbandonedHold(tokens, tokensPerSecond int, elapsed, leaseLeft time.Duration, leased bool) time.Duration {
	if tokensPerSecond <= 0 {
		tokensPerSecond = config.DefaultRaylineARCRoutesAbandonedHoldTokensPerSecond
	}
	total := time.Duration(float64(tokens)/float64(tokensPerSecond)*float64(time.Second)) + raylineRoutesAbandonedHoldFixed
	if total > raylinearc.RouteLookupDetachBound {
		total = raylinearc.RouteLookupDetachBound
	}
	hold := total - elapsed
	if leased && hold > leaseLeft-raylineRoutesAbandonedLeaseMargin {
		hold = leaseLeft - raylineRoutesAbandonedLeaseMargin
	}
	return hold
}

// raylineRoutesEncodeTokens is the size of the encode a lookup started: the
// tokens its decision reports encoding, or, when it reported none (a
// cancelled decision reports nothing), the body at four bytes a token.
func raylineRoutesEncodeTokens(decision routerruntime.RouteDecision, body []byte) int {
	if tokens := decision.Usage.EncodedInputTokens + decision.Usage.CacheReadTokens; tokens > 0 {
		return tokens
	}
	return len(body) / 4
}
