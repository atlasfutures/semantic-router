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

// The Rayline ARC policy-service mode: an external service runs the encoder,
// head and selection rule and returns the decision; this router binds the
// chosen action to a worker (website/docs/proposals/rayline-arc-policy-service.md).

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/atlasfutures/semantic-router/rayline-core/cachecontext"
	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/raylinearc"
)

const (
	policyFormatAnthropic = "anthropic_messages"
	policyFormatOpenAI    = "openai_chat"
	policyFormatResponses = "openai_responses"

	arcFailurePolicyRequestFormat = "policy_request_format"
)

// policySessionActions is the closed set the encoder session contract names;
// the service's value becomes a metric label, so any other is dropped.
var policySessionActions = map[string]bool{"created": true, "rebuilt": true, "appended": true, "reused": true}

type policyBinding struct {
	// arm is the worker the package binds the action to: the policy's arm,
	// which held offers, scores and episode state use.
	arm int
	// dispatchArm is the worker the action is sent on: arm, or the
	// to-worker of a dispatch_model_overrides entry for it.
	dispatchArm int
	level       string
	// model is the action's trained model, when the binding declares it.
	model string
	// base is the effort a v5 action is dispatched at, which the episode's
	// effort pin compares (rayline_arc_effort_pin.go); nil for a v4 binding.
	base *effortBase
}

// policyServiceScorer carries the worker catalog and action bindings. It does
// not score embeddings: the policy service decides, and Select branches to it
// before any encode.
type policyServiceScorer struct {
	// lookupSessionsDegraded logs, once, that the service keeps no lookup
	// sessions and route lookups run one-shot.
	lookupSessionsDegraded sync.Once
	schedule               string
	// twoStage is a package whose service chooses the model itself, at the
	// package's stage-one boundaries, and holds it between them (its
	// manifest carries stage_one). The schedule then holds nothing on a main
	// turn: every main turn is offered every model and may change it.
	twoStage bool
	// attestable is a two-stage package whose stage one chooses a model, not
	// a model at an effort (PackageStageOneByModel): any action of the served
	// model names its held candidate, so a lost replica's turn is re-asked
	// with that model attested. A model-effort package is re-asked narrowed.
	attestable bool
	// armOffered is, per arm, whether the package's stage one offers its
	// model; nil when the package states no by-model offer.
	armOffered []bool
	// thinkingControls is the package manifest's thinking_controls_sha256,
	// part of a Decisions answer's identity; empty for a v4 package.
	thinkingControls string
	// actionArms are a v5 package's trained arms per action, for checking
	// a Decisions caller's attribution; nil for a v4 package.
	actionArms map[string][]string
	// busyWait bounds how long a decision retries the service's
	// session_busy (the episode's acquire timeout).
	busyWait    time.Duration
	alias       string
	sha256      string
	workerIDs   []string
	workers     []raylinearc.WorkerManifest
	bindings    map[string]policyBinding
	actionOrder []string
	// catalogOrder is every bound action, masked ones too, in binding
	// order: a worker's trained model is named from it, whether or not the
	// worker has an action to offer.
	catalogOrder []string
	// heldReleasable marks the arms with no action to offer (every one of
	// their bindings masked); a hold on one is released. Nil when nothing
	// is masked.
	heldReleasable []bool
	// effortOverrides is the cell's dispatch_effort_overrides, by worker.
	effortOverrides map[string]string
	// placementScopes is each worker's placer key scope
	// (raylineARCPlacementScope), by worker; absent is "".
	placementScopes map[string]string
	// fallback is ADR 0120's fallback: excluded models leave the offer, and
	// an excluded held model forces a decision.
	fallback bool
	// fallbackActionID is the package manifest's fallback action, when it
	// names one this cell binds; a throwaway lookup over
	// routes_api.max_encode_tokens is answered with it.
	fallbackActionID string
	// routes names each worker's route in the cell exclusion table.
	routes []string
	// privacyRoutes and zdrRoutes are the routes a privacy or zdr turn
	// takes: an arm's override pin for that mode in place of its standard
	// one. Equal to routes at an arm that declares none, so such an arm's
	// exclusions stay shared.
	privacyRoutes []string
	zdrRoutes     []string
	// episodeMode is the decide request's episode_mode: empty (strict) or
	// relaxed.
	episodeMode string
	// cacheContext sends the episode's cache evidence on each decide.
	cacheContext bool
	// decisionsV2 is the cell's Decisions API v2 request members; nil sends
	// none.
	decisionsV2 *policyDecisionsV2
	// toolFreeTier is a cell whose package declares a tool-free override
	// for its tier (pathfinder#6164): it asks the service for its verdict.
	toolFreeTier bool
	// advertised is the service's capability list as its readiness listing
	// stated it; a request uses an optional capability (predictions) only
	// when it is here.
	advertised atomic.Pointer[[]string]
	// exploration is the cell's Stage-1 exploration member; nil sends none.
	exploration *policyExploration
	// sideStrictUntil (unix nanoseconds) is how long a strict cell sends its
	// side calls strict after the service last showed it cannot serve them
	// relaxed; zero or past means relaxed.
	sideStrictUntil atomic.Int64
	// delta is a cell that stages its strict main turns and sends held
	// turns as deltas (ADR 0155, decide_mode delta). staged is the episodes'
	// staged turns; deltaUnsupported is a package that refused a delta
	// decide, whose turns are sent in full from then on.
	delta         bool
	appendTimeout time.Duration
	staged        *policyStagedTurns
	// stagedTurnsServed is set at readiness when the service advertises
	// staged turns; until then, and without it, a delta cell sends every
	// turn in full.
	stagedTurnsServed atomic.Bool
	// appendAdmission is the appends' own admission gate: an append is
	// optional work and never takes a slot a turn's decide could need.
	appendAdmission  *raylinearc.AdmissionGate
	deltaUnsupported atomic.Bool
	// startDeadline bounds a routed turn that starts its episode
	// (rayline_arc_start_fallback.go).
	startDeadline time.Duration
}

// policySideCallStrictFor is how long a strict cell keeps its side calls
// strict once the service has shown it cannot serve them relaxed. The service
// may be redeployed with relaxed support, so the router asks again after it.
const policySideCallStrictFor = 10 * time.Minute

// sideCallEpisodeMode is the episode_mode a side call is sent with. A side
// call commits nothing and holds no lease, so it is decided relaxed: the
// service takes no session lock and leaves the main conversation's session
// untouched. Only a strict cell whose service recently could not serve
// relaxed sends it strict, as before.
func (scorer *policyServiceScorer) sideCallEpisodeMode(now time.Time) string {
	if scorer.episodeMode == raylinearc.PolicyEpisodeModeRelaxed ||
		now.UnixNano() >= scorer.sideStrictUntil.Load() {
		return raylinearc.PolicyEpisodeModeRelaxed
	}
	return scorer.episodeMode
}

// sideCallsRelaxedUnsupported records that the service served a relaxed side
// call strict (it predates episode_mode) or refused it (its package cannot
// serve relaxed), so side calls go strict for a while.
func (scorer *policyServiceScorer) sideCallsRelaxedUnsupported(now time.Time, how string) {
	scorer.sideStrictUntil.Store(now.Add(policySideCallStrictFor).UnixNano())
	logging.ComponentWarnEvent("extproc", "rayline_arc_policy_side_call_strict", map[string]interface{}{
		"package_alias": scorer.alias,
		"reason":        how,
		"retry_seconds": policySideCallStrictFor.Seconds(),
	})
}

func (scorer *policyServiceScorer) WorkerIDs() []string { return scorer.workerIDs }
func (scorer *policyServiceScorer) ArtifactID() string  { return scorer.alias }
func (scorer *policyServiceScorer) EncoderRevision() string {
	return "policy-service"
}

func (scorer *policyServiceScorer) Select(
	[]float32, []bool, *raylinearc.EpisodeState, int, time.Time,
) (raylinearc.Decision, error) {
	return raylinearc.Decision{}, errors.New("the policy service decides; there is no embedding to score")
}

func (scorer *policyServiceScorer) Worker(index int) (raylinearc.WorkerManifest, bool) {
	if index < 0 || index >= len(scorer.workers) {
		return raylinearc.WorkerManifest{}, false
	}
	return scorer.workers[index], true
}

// raylineARCScorerGeneration numbers the scorers this process builds. A
// route's exclusion is scoped to the scorer that named it, so a config reload,
// which builds new scorers, starts with no route excluded, whatever it
// changed about the routes (credentials, a base path) that the route's name
// cannot see.
var raylineARCScorerGeneration atomic.Uint64

func newPolicyServiceScorer(
	cfg *config.RouterConfig,
	decision *config.Decision,
) *policyServiceScorer {
	policy := decision.Algorithm.RaylineARC.PolicyService
	generation := strconv.FormatUint(raylineARCScorerGeneration.Add(1), 10)
	scorer := &policyServiceScorer{
		fallback:         policy.FallbackEnabled(),
		effortOverrides:  policy.DispatchEffortOverrides,
		schedule:         policy.ModelSchedule,
		twoStage:         policy.PackageTwoStage(),
		attestable:       policy.PackageTwoStage() && policy.PackageStageOneByModel(),
		thinkingControls: policy.PackageThinkingControlsSHA256(),
		busyWait:         time.Duration(decision.Algorithm.RaylineARC.Episode.AcquireTimeoutSeconds) * time.Second,
		startDeadline:    policy.StartDeadline(),
		alias:            policy.PackageAlias,
		sha256:           policy.PackageSHA256,
		bindings:         make(map[string]policyBinding, len(policy.Bindings)),
		// Off, the decide request carries no cache_context, as before it.
		cacheContext: policy.CacheContext,
		decisionsV2:  newPolicyDecisionsV2(policy.DecisionsV2),
		toolFreeTier: policyCellHasToolFreeOverride(policy),
		exploration:  newPolicyExploration(policy),
	}
	if decision.Algorithm.RaylineARC.Episode.RelaxedConsistency() {
		scorer.episodeMode = raylinearc.PolicyEpisodeModeRelaxed
	}
	// Only a strict cell stages turns, and only one whose episodes stay on
	// one service (no replica pool). A delta decides on the same tokens as a
	// full request, so an eval cell may send them too.
	if policy.SendsTurnDeltas() && scorer.episodeMode == "" && len(policy.Replicas) == 0 {
		scorer.delta = true
		scorer.appendTimeout = policyAppendTimeout(time.Duration(policy.TotalTimeoutSeconds)*time.Second, scorer.busyWait)
		scorer.staged = newPolicyStagedTurns()
		scorer.appendAdmission = raylinearc.NewAdmissionGate(policy.MaxInflightCalls)
	}
	index := make(map[string]int, len(decision.ModelRefs))
	for arm, modelRef := range decision.ModelRefs {
		if scope := raylineARCWorkerPlacementScope(cfg, modelRef.Model); scope != "" {
			if scorer.placementScopes == nil {
				scorer.placementScopes = map[string]string{}
			}
			scorer.placementScopes[modelRef.Model] = scope
		}
		index[modelRef.Model] = arm
		scorer.workerIDs = append(scorer.workerIDs, modelRef.Model)
		scorer.workers = append(scorer.workers, policyWorkerManifest(cfg, modelRef))
		route := policyWorkerRoute(cfg, modelRef, "")
		privacyRoute := policyWorkerRoute(cfg, modelRef, config.ProviderTurnModePrivacy)
		zdrRoute := policyWorkerRoute(cfg, modelRef, config.ProviderTurnModeZDR)
		if route != "" {
			route = generation + "\x00" + route
			privacyRoute = generation + "\x00" + privacyRoute
			zdrRoute = generation + "\x00" + zdrRoute
		}
		scorer.routes = append(scorer.routes, route)
		scorer.privacyRoutes = append(scorer.privacyRoutes, privacyRoute)
		scorer.zdrRoutes = append(scorer.zdrRoutes, zdrRoute)
	}
	// A binding the config masked (a steered control on a Vertex AI worker
	// whose registry cell does not admit it) stays in the catalog, so a
	// response or attribution naming it is still this package's, and is
	// never offered.
	masked := raylineARCMaskedBindingIDs(decision, config.RaylineARCMaskedBindings(cfg, decision))
	for _, binding := range policy.Bindings {
		level, model := binding.Level, binding.Model
		var base *effortBase
		// A v5 binding is only its action and worker; the package names the
		// model and the control's level.
		if action, ok := policy.PackageV5Action(binding.ActionID); ok {
			level, model = "", action.Model
			dispatched, sentOn, _ := raylineARCDispatchedControl(policy, binding.ActionID, action.Control)
			override, overridden := policy.DispatchEffortOverride(sentOn)
			shape := effortBaseOf(dispatched, override, overridden)
			base = &shape
			if action.Control.Instruction != nil {
				level = action.Control.Instruction.Level
			}
			if scorer.actionArms == nil {
				scorer.actionArms = map[string][]string{}
			}
			scorer.actionArms[binding.ActionID] = action.TrainedArmIDs
		}
		// dispatch_model_overrides sends the action on its to-worker; the
		// policy still holds and offers it on its own worker.
		worker, _ := policy.DispatchWorker(binding.Worker)
		scorer.bindings[binding.ActionID] = policyBinding{
			arm: index[binding.Worker], dispatchArm: index[worker], level: level, model: model, base: base,
		}
		scorer.catalogOrder = append(scorer.catalogOrder, binding.ActionID)
		if !masked[binding.ActionID] {
			scorer.actionOrder = append(scorer.actionOrder, binding.ActionID)
		}
	}
	offerable := scorer.bindings
	if len(masked) > 0 {
		offerable = make(map[string]policyBinding, len(scorer.bindings))
		scorer.heldReleasable = make([]bool, len(scorer.workers))
		for arm := range scorer.heldReleasable {
			scorer.heldReleasable[arm] = true
		}
		for actionID, binding := range scorer.bindings {
			if !masked[actionID] {
				offerable[actionID] = binding
				if binding.arm >= 0 && binding.arm < len(scorer.heldReleasable) {
					scorer.heldReleasable[binding.arm] = false
				}
			}
		}
	}
	scorer.armOffered = policyArmOffered(policy.PackageStageOneOfferedModels(), offerable, len(scorer.workers))
	if fallback := policy.PackageFallbackActionID(); fallback != "" {
		if _, bound := scorer.bindings[fallback]; bound {
			scorer.fallbackActionID = fallback
		}
	}
	return scorer
}

// policyWorkerManifest describes a worker from its model card and modelRef,
// the facts the artifact manifest would otherwise carry: rates from the
// card's pricing (zero when absent, as the v3 manifest would for an unpriced
// arm), the provider pin from its provider_preferences, the thinking mode
// from use_reasoning, and which dispatch backend its provider is, so
// OpenRouter-only accounting stays OpenRouter-only.
// policyWorkerRoute names the route a worker dispatches to: the worker, the
// backend endpoint it resolves to, the provider model there and the
// OpenRouter provider preferences sent with it. A config reload that changes
// any of them is another route. A worker served by several endpoints has no
// route here: Envoy balances its calls across them, so a failure cannot be
// pinned on one, and excluding the whole worker would also take its healthy
// endpoints out of the offer.
//
// A privacy or zdr turn's route carries the arm's override pin for that mode
// (standard_provider_preferences or zdr_provider_preferences) when it declares
// one, so an override host's failure excludes the arm for that mode's turns
// only. The worker manifest below reads the standard pin only: an override
// changes which host serves a private turn, not the worker the policy
// decides over.
func policyWorkerRoute(cfg *config.RouterConfig, modelRef config.ModelRef, privacyMode string) string {
	if len(cfg.GetEndpointsForModel(modelRef.Model)) > 1 {
		return ""
	}
	address, endpoint, _, _ := cfg.ResolvePrimaryBackendForModel(modelRef.Model)
	preferences, _ := json.Marshal(cfg.ProviderPreferencesForTurn(modelRef.Model, privacyMode))
	return strings.Join([]string{
		modelRef.Model, endpoint, address, cfg.ResolveExternalModelID(modelRef.Model, endpoint), string(preferences),
	}, "\x00")
}

func policyWorkerManifest(cfg *config.RouterConfig, modelRef config.ModelRef) raylinearc.WorkerManifest {
	model := modelRef.Model
	// The route dispatch takes: the primary backend, not the first listed.
	_, endpoint, _, _ := cfg.ResolvePrimaryBackendForModel(model)
	worker := raylinearc.WorkerManifest{
		ID: model, Model: cfg.ResolveExternalModelID(model, endpoint),
		ThinkingMode: "off", DispatchBackend: raylinearc.DispatchOpenAICompat,
	}
	if modelRef.UseReasoning != nil && *modelRef.UseReasoning {
		worker.ThinkingMode = "on"
	}
	if profile, err := cfg.GetProviderProfileForEndpoint(endpoint); err == nil && providerIsOpenRouter(profile) {
		worker.DispatchBackend = raylinearc.DispatchOpenRouter
	}
	if pin := cfg.ProviderPreferencesForModel(model); pin != nil {
		worker.OpenRouterProviderOrder = append([]string(nil), pin.Order...)
		// A provider is the worker's only when OpenRouter may use no other:
		// with fallbacks allowed, the first preference need not serve.
		if len(pin.Order) > 0 && worker.DispatchBackend == raylinearc.DispatchOpenRouter &&
			pin.AllowFallbacks != nil && !*pin.AllowFallbacks {
			worker.OpenRouterProviderSlug = pin.Order[0]
		}
		worker.OpenRouterAllowFallbacks = pin.AllowFallbacks == nil || *pin.AllowFallbacks
	}
	if params, ok := cfg.ModelConfig[model]; ok {
		pricing := params.Pricing
		worker.EstimatedInputCostPerToken = pricing.PromptPer1M / tokensPerMillion
		worker.EstimatedOutputCostPerToken = pricing.CompletionPer1M / tokensPerMillion
		worker.EstimatedCacheReadCostPerToken = pricing.CachedInputPer1M / tokensPerMillion
		if pricing.CacheWritePer1M != nil {
			worker.EstimatedCacheWriteCostPerToken = *pricing.CacheWritePer1M / tokensPerMillion
		}
	}
	return worker
}

func policyRequestFormat(format llmprotocol.WireFormat) string {
	switch format {
	case llmprotocol.AnthropicMessagesV1:
		return policyFormatAnthropic
	case llmprotocol.OpenAIChatV1:
		return policyFormatOpenAI
	case llmprotocol.OpenAIResponsesV1:
		return policyFormatResponses
	default:
		return ""
	}
}

// createRaylineARCPolicySelector builds the selector for the policy-service
// mode and arms it in the background once the service reports the configured
// package loaded.
func createRaylineARCPolicySelector(
	cfg *config.RouterConfig,
	decision *config.Decision,
	recipe config.RecipeName,
) (
	selection.Selector,
	raylinearc.EpisodeStore,
	func() error,
	raylineARCSessionCloseFunc,
	string,
) {
	arcConfig := decision.Algorithm.RaylineARC
	policy := arcConfig.PolicyService
	unavailable := func(class string) (
		selection.Selector, raylinearc.EpisodeStore, func() error, raylineARCSessionCloseFunc, string,
	) {
		return newUnrecoverableRaylineARCSelector(policy.PackageSHA256), nil, nil, nil, class
	}
	if !raylineARCPolicyDispatchReady(cfg, decision) || !raylineARCPolicyActionsCarriable(cfg, decision) {
		return unavailable("dispatch_contract")
	}
	modalKey, keyErr := raylineARCOptionalSecret(policy.ModalKeyEnv)
	modalSecret, secretErr := raylineARCOptionalSecret(policy.ModalSecretEnv)
	if keyErr != nil || secretErr != nil {
		return unavailable("policy_service_auth")
	}
	clientFor := func(baseURL string) *raylinearc.PolicyServiceClient {
		return raylinearc.NewPolicyServiceClient(raylinearc.PolicyServiceConfig{
			BaseURL:        baseURL,
			ModalKey:       modalKey,
			ModalSecret:    modalSecret,
			TotalTimeout:   time.Duration(policy.TotalTimeoutSeconds) * time.Second,
			ConnectTimeout: time.Duration(policy.ConnectTimeoutSeconds) * time.Second,
		})
	}
	// A cell with replicas routes each episode to its owner (a pool); one
	// without calls its base_url exactly as before.
	var client *raylinearc.PolicyServiceClient
	var pool *raylinearc.PolicyServicePool
	var sessions *raylinearc.PolicySessionBackend
	switch {
	case policy.Sessions.Enabled:
		// A sessioned Modal Server: one URL that autoscales, each episode on
		// its own session.
		var sessionsErr error
		if sessions, sessionsErr = raylinearc.NewPolicySessionBackend(clientFor(policy.BaseURL), raylinearc.PolicySessionConfig{
			IdleTimeout:  time.Duration(policy.Sessions.EffectiveIdleTimeoutSeconds()) * time.Second,
			StartTimeout: time.Duration(policy.Sessions.EffectiveStartTimeoutSeconds()) * time.Second,
		}); sessionsErr != nil {
			return unavailable("policy_service_sessions")
		}
	case len(policy.Replicas) == 0:
		client = clientFor(policy.BaseURL)
	default:
		var poolErr error
		if pool, poolErr = newRaylineARCPolicyServicePool(policy, clientFor); poolErr != nil {
			return unavailable("policy_service_replicas")
		}
	}
	episodeStore, closeStore, err := createRaylineARCEpisodeStore(arcConfig.Episode)
	if err != nil {
		return unavailable("episode_store")
	}
	probeContext, cancelProbe := context.WithCancel(context.Background())
	closeResources := func() error {
		cancelProbe()
		if closeStore != nil {
			return closeStore()
		}
		return nil
	}
	selector := newRaylineARCSelector(nil, nil, nil, policy.PackageSHA256)
	selector.recipe = recipe
	selector.readinessWait = arcConfig.ReadinessWait()
	armed := &raylineARCArmedComponents{
		scorer:         newPolicyServiceScorer(cfg, decision),
		admission:      raylinearc.NewAdmissionGate(policy.MaxInflightCalls),
		policy:         client,
		policyPool:     pool,
		policySessions: sessions,
		sessionBudget:  newPolicySessionBudget(policy, sessions, episodeStore),
		prices:         newRoutingPriceCache(policy.RoutingPrices),
	}
	if armed.prices != nil {
		go armed.prices.Run(probeContext)
	}
	scorer := armed.scorer.(*policyServiceScorer)
	check := func(ctx context.Context, client *raylinearc.PolicyServiceClient) error {
		advertised := func(capabilities []string) {
			scorer.setAdvertised(capabilities)
			scorer.armDelta(capabilities)
		}
		if err := requireRaylineARCPolicyServing(ctx, client, policy, arcConfig.RoutesAPI.Routing, advertised); err != nil {
			return err
		}
		if err := requireRaylineRoutesLookupSessions(arcConfig, scorer); err != nil {
			return err
		}
		if scorer.episodeMode == raylinearc.PolicyEpisodeModeRelaxed {
			return probeRelaxedPolicyDecide(ctx, client, scorer)
		}
		return nil
	}
	probe := func(ctx context.Context) error {
		if sessions != nil {
			// Every request to a sessioned Server needs a session, the
			// readiness check's too; the start also warms a container.
			return sessions.Probe(ctx, check)
		}
		if pool != nil {
			// Ready once one active replica serves the package; a replica
			// that does not takes no episode until a re-check passes.
			return pool.Probe(ctx, check)
		}
		return check(ctx, client)
	}
	if pool != nil {
		go pool.Reprobe(probeContext, check, policyReplicaReprobeInterval)
	}
	raylineARCArmInBackground(
		probeContext,
		selector,
		armed,
		probe,
		raylineARCProbeBackoffFromConfig(config.RaylineARCEncoderConfig{}),
		raylineARCWait,
	)
	return selector, episodeStore, closeResources, nil, raylineARCReadinessPendingClass
}

// policySessionRevision is the trace's session revision: a relaxed call has
// none, and reports 0 as a first call would.
func policySessionRevision(revision *int) int {
	if revision == nil {
		return 0
	}
	return *revision
}

// relaxedProbeEpisodeIDHash names the readiness probe's episode. A relaxed
// call touches no session state, so it collides with nothing.
var relaxedProbeEpisodeIDHash = strings.Repeat("0", 64)

// probeRelaxedPolicyDecide asks for one relaxed decision before a relaxed
// cell arms, because only a decide call shows whether the service can serve
// relaxed: a package on the vLLM encoder, or pinned to a runtime without
// unretained prediction, answers unsupported_request. Until it can, the cell
// stays not ready rather than failing every turn. A relaxed call holds no
// session, so the probe leaves the service's state as it found it.
func probeRelaxedPolicyDecide(
	ctx context.Context,
	client *raylinearc.PolicyServiceClient,
	scorer *policyServiceScorer,
) error {
	pkg := raylinearc.PolicyPackageRef{Alias: scorer.alias, PackageSHA256: scorer.sha256}
	response, err := client.Decide(ctx, raylinearc.PolicyDecisionRequest{
		SchemaVersion: raylinearc.PolicyDecisionRequestSchema,
		Package:       pkg,
		EpisodeIDHash: relaxedProbeEpisodeIDHash,
		ContextEpoch:  "0",
		RequestFormat: policyFormatAnthropic,
		Request: raylinearc.PolicyClientRequest{
			Messages: json.RawMessage(`[{"role":"user","content":"readiness probe"}]`),
		},
		Attribution: []raylinearc.PolicyAttribution{},
		Selection: raylinearc.PolicySelection{
			AvailableActionIDs:  append([]string(nil), scorer.actionOrder...),
			OperatingPoint:      raylinearc.PolicyOperatingPoint{Name: "default"},
			PreferenceDimension: "overall",
		},
		Shadow:      []raylinearc.PolicyPackageRef{},
		EpisodeMode: raylinearc.PolicyEpisodeModeRelaxed,
	})
	var failure *raylinearc.PolicyServiceError
	if errors.As(err, &failure) && failure.Class == raylinearc.PolicyRelaxedUnsupportedClass {
		logRelaxedPolicyUnsupported(scorer, failure.Class)
	}
	if err != nil {
		return err
	}
	// A service that predates episode_mode may accept the field and serve the
	// call strict. Only an answer for this package with no session revision
	// shows the call ran unretained.
	if response.Package != pkg || response.Encoding.SessionRevision != nil {
		logRelaxedPolicyUnsupported(scorer, errRelaxedPolicyIgnored.Class)
		return errRelaxedPolicyIgnored
	}
	return nil
}

// errRelaxedPolicyIgnored is a relaxed probe the service answered as strict.
var errRelaxedPolicyIgnored = &raylinearc.PolicyServiceError{Class: "relaxed_ignored"}

func logRelaxedPolicyUnsupported(scorer *policyServiceScorer, class string) {
	logging.ComponentErrorEvent("extproc", "rayline_arc_policy_relaxed_unsupported", map[string]interface{}{
		"package_alias": scorer.alias,
		"class":         class,
	})
}

type policyClientRequest struct {
	System   json.RawMessage `json:"system"`
	Tools    json.RawMessage `json:"tools"`
	Messages json.RawMessage `json:"messages"`
}

// selectViaPolicyService asks the policy service for the decision and maps
// the chosen action onto the worker pool.
func (selector *raylineARCSelector) selectViaPolicyService(
	ctx context.Context,
	armed *raylineARCArmedComponents,
	selCtx *selection.SelectionContext,
	arcContext *selection.RaylineARCSelectionContext,
	workerIDs []string,
	state *raylinearc.EpisodeState,
	excluded []bool,
	hard []bool,
	hold toolLoopHold,
) (decided *selection.SelectionResult, _ error) {
	// The offer below can still lift the tool-loop hold, so its outcome is
	// logged once, when the turn's selection ends.
	defer func() { hold.log(arcContext) }()
	scorer, ok := armed.scorer.(*policyServiceScorer)
	if !ok {
		return nil, arcSelectionFailure("policy_scorer")
	}
	if arcContext.RequestFormat == "" {
		return nil, arcSelectionFailure(arcFailurePolicyRequestFormat)
	}
	clientRequest, messages, roles, err := policyClientRequestOf(arcContext)
	if err != nil {
		return nil, arcSelectionFailure("policy_request_body")
	}
	signals := raylineARCPolicyTurnSignals(
		arcContext.PolicySignalHeaders, arcContext.RequestFormat, clientRequest, messages, arcContext.EpisodeIDHash,
	)
	// A request classified as a side call ahead of the episode read holds no
	// lease, so it is served as one. An unknown pre-classification holds the
	// lease and stays open to a positive reading of the materialized request.
	if arcContext.PolicyCallKind != "" && arcContext.PolicyCallKind != raylinearc.PolicyCallUnknown {
		signals.CallKind, signals.CallKindSource = arcContext.PolicyCallKind, arcContext.PolicyCallKindSource
	}
	// One request digests its transcript several times; each message is
	// canonicalized once.
	digests := raylinearc.NewPrefixDigests(messages)
	turn, attribution, transition := raylinearc.PolicyTurnFrom(state.Policy, digests, roles, state.TurnIndex, signals)
	prefixShape := observePolicyPrefix(arcContext, clientRequest, digests, state.Policy, signals, transition)
	sideCall := signals.CallKind == raylinearc.PolicyCallSide
	if arcContext.RoutesLookupSession {
		switch {
		case sideCall:
			leaveRaylineRoutesLookupScope(arcContext, raylineRoutesLookupLeftSideCall)
		case !scorer.advertises(raylinearc.PolicyCapabilityLookupSessions):
			leaveRaylineRoutesLookupScope(arcContext, raylineRoutesLookupLeftUnadvertised)
		}
	}
	scheduled := scorer.schedule != "" && !sideCall
	// A two-stage package's service owns the model choice: it decides at the
	// package's stage-one boundaries, a typed user message among them, which
	// the turn-count schedule cannot see, and holds the model between them
	// from the request's attribution and its episode memory (pathfinder
	// arc_serving_contract.md, "Stage one"). Holding here would hide those
	// boundaries from it (semantic-router#265), so every main turn is offered
	// every model, as at a schedule boundary, and keeps the arm it decided
	// for a retry as a boundary does. A side call is held either way.
	atBoundary := scheduled && (scorer.twoStage ||
		raylinearc.ModelChangeAllowed(state.TurnIndex, turn.EpochStartTurn, turn.CompactionCount))
	retainedArm, retained := -1, false
	if atBoundary {
		retainedArm, retained = state.PolicyBoundary.RetainedArmFrom(digests, state.TurnIndex, turn)
	}
	held := -1
	// A side call keeps the held arm whatever the schedule says; a turn holds
	// it between the schedule's boundaries; a retry at a boundary keeps the
	// arm that boundary already decided.
	switch {
	case retained:
		held = retainedArm
	case sideCall && state.PolicyBoundary != nil && state.PolicyBoundary.TurnIndex == state.TurnIndex:
		// A main turn decided this boundary and has not committed yet: its
		// arm is the one in use.
		held = state.PolicyBoundary.Arm
	case state.PreviousArm != nil && (sideCall || scheduled && !atBoundary):
		held = *state.PreviousArm
	}
	// ADR 0120: a model this context excluded, or a route the cell excluded,
	// cannot be held. Its turn decides again among the rest, as at a schedule
	// boundary, and that decision is held from here as a boundary decision is.
	// Neither can an arm the hard mask excludes -- one the prompt has outgrown
	// or that cannot take this turn's image -- or every turn until the next
	// boundary would fail with nothing to offer. A side call released this
	// way is marked forced and decides at a boundary like a main turn; the
	// decision it records is kept out of the episode by the transaction,
	// which never retains a boundary for a side call (retainPolicyBoundary).
	var cellOut map[int]string
	if scorer.fallback && !sideCall && turn != nil {
		cellOut = scorer.cellExclusions(selector.now(), arcContext.PrivacyMode)
	}
	// The session's family exclusions (pathfinder#6066 D3) hold across the
	// contexts the session opens, where the context's own exclusions end.
	families := []string(nil)
	if scorer.fallback && !sideCall && turn != nil {
		families = arcContext.FamilyExclusions
	}
	fallback := scorer.fallback && !sideCall && turn != nil &&
		(len(turn.Exclusions) > 0 || len(cellOut) > 0 || len(families) > 0)
	// Each worker stays at the base its transcript started at
	// (rayline_arc_effort_pin.go).
	pins := scorer.effortPins(state.Controls)
	pinMasked, pinLifted := 0, false
	var offer func(cellOut map[int]string) ([]string, int, bool)
	offer = func(cellOut map[int]string) ([]string, int, bool) {
		pinMasked = 0
		held, forced := held, false
		out := func(arm int, model string) bool {
			_, routeOut := cellOut[arm]
			return fallback && (turn.Excludes(model) || routeOut || raylinearc.ExcludesFamily(families, model))
		}
		// A held arm under dispatch_model_overrides is sent on its to-worker,
		// so that worker's route and model release it too (its hard mask is
		// already the to-worker's, servedModelRefs).
		if held >= 0 {
			sent := scorer.armDispatch(held)
			if out(sent, scorer.armModel(sent)) || len(hard) == len(workerIDs) && hard[held] {
				held, forced = -1, true
			}
		}
		// A held arm with nothing to offer (every binding masked, e.g. a
		// hold kept from before its worker moved to Vertex AI) is released.
		if held >= 0 && held < len(scorer.heldReleasable) && scorer.heldReleasable[held] {
			held, forced = -1, true
		}
		available := make([]string, 0, len(scorer.actionOrder))
		for _, actionID := range scorer.actionOrder {
			arm, sent := scorer.bindings[actionID].arm, scorer.bindings[actionID].dispatchArm
			// The hard mask already carries each arm's to-worker
			// (servedModelRefs).
			if len(excluded) == len(workerIDs) && excluded[arm] {
				continue
			}
			if held >= 0 && arm != held {
				continue
			}
			// Route, model and family exclusions follow the worker the action
			// is sent on.
			if out(sent, scorer.dispatchedModel(actionID)) {
				continue
			}
			if scorer.effortPinned(actionID, pins) {
				pinMasked++
				continue
			}
			available = append(available, actionID)
		}
		if len(available) == 0 && pinMasked > 0 {
			// The pin is advice: a turn it would leave nothing to serve
			// switches effort, a cache boundary, rather than failing.
			pins, pinLifted = nil, true
			return offer(cellOut)
		}
		return available, held, forced
	}
	// loggedRoutes keeps the route exclusions in force for the log, even when
	// the offer sets them aside; offeredRoutes are the ones the offer applied.
	loggedRoutes, offeredRoutes := cellOut, cellOut
	available, offeredHeld, forced := offer(cellOut)
	if len(available) == 0 && !slices.Equal(excluded, hard) {
		// The tool-loop family hold yields to the fallback's exclusions,
		// a model's and a route's alike: when they leave its family nothing
		// to serve, the turn leaves the family, before any failed route is
		// offered again.
		hold = toolLoopHold{outcome: "lifted_by_exclusion"}
		excluded = hard
		available, offeredHeld, forced = offer(cellOut)
	}
	if len(available) == 0 && len(families) > 0 {
		// A family exclusion is advice too: a session whose every
		// remaining model is of the excluded family (a private turn whose
		// allowed arms are all one vendor's) is offered that family again
		// rather than failing every turn of the session.
		families = nil
		available, offeredHeld, forced = offer(cellOut)
	}
	if len(available) == 0 && len(cellOut) > 0 {
		// Route exclusions are advice: when they would leave nothing, the
		// turn is offered as though no route had failed, rather than failing
		// every request until they expire.
		available, offeredHeld, forced = offer(nil)
		offeredRoutes = nil
	}
	if forced {
		held, retained, atBoundary = -1, false, true
	} else {
		held = offeredHeld
	}
	logRaylineARCEffortPin(arcContext, pins, pinMasked, pinLifted)
	logRaylineARCPolicyTurn(arcContext.EpisodeIDHash, arcContext.Fork, signals, transition, state.TurnIndex, turn, held >= 0, retained)
	// Every model excluded leaves nothing to serve, and the turn fails.
	if len(available) == 0 {
		logRaylineARCEmptyOffer(arcContext, scorer, emptyOffer{
			stage: "offer", held: held, retained: retained, sideCall: sideCall, fallback: fallback,
			excluded: excluded, hard: hard, cellOut: loggedRoutes, turn: turn,
		})
		return nil, arcSelectionFailure("policy_no_available_action")
	}
	routeControls := arcContext.RouteControls
	if routeControls != nil && routeControls.Exclusive {
		// routing.exclusive: only the priced models are candidates. None
		// of them able to take this turn is a turn the lookup cannot
		// decide, never one decided among the unpriced.
		available = routeExclusiveOffer(scorer, available, routeControls.PricedModels)
		if len(available) == 0 {
			return nil, arcSelectionFailure(arcFailurePolicyUndecidable)
		}
	}
	// A throwaway lookup over routes_api.max_encode_tokens is answered
	// without the service, before anything is staged or a session is bound.
	if bypass := selector.policyEncodeSizeBypass(
		armed, selCtx, arcContext, state, scorer, turn, messages, sideCall, atBoundary, retained, available, workerIDs,
	); bypass != nil {
		bypass.RaylineARC.SettlementPrices = armed.prices
		bypass.RaylineARC.EndpointFeed = arcContext.EndpointFeed
		bypass.RaylineARC.MaskedArms = policyMaskedArms(scorer, workerIDs, excluded, fallback, turn, offeredRoutes)
		return bypass, nil
	}
	request := raylinearc.PolicyDecisionRequest{
		SchemaVersion: raylinearc.PolicyDecisionRequestSchema,
		Package:       raylinearc.PolicyPackageRef{Alias: scorer.alias, PackageSHA256: scorer.sha256},
		EpisodeIDHash: policyServiceEpisode(arcContext),
		ContextEpoch:  turn.ContextEpoch(),
		RequestFormat: arcContext.RequestFormat,
		Request:       clientRequest,
		Attribution:   attribution,
		Selection: raylinearc.PolicySelection{
			AvailableActionIDs:  available,
			OperatingPoint:      raylinearc.PolicyOperatingPoint{Name: "default"},
			PreferenceDimension: "overall",
		},
		Shadow:      []raylinearc.PolicyPackageRef{},
		EpisodeMode: scorer.episodeMode,
	}
	if sideCall {
		request.EpisodeMode = scorer.sideCallEpisodeMode(selector.now())
	}
	scorer.decisionsV2.apply(&request)
	if weight := arcContext.TurnCostWeight; weight != nil {
		// Configurable ARC: the turn's own V, within the bounds readiness
		// checked the package admits.
		turnWeight := *weight
		request.Selection.OperatingPoint.CostWeight = &turnWeight
	}
	explorationExcluded := scorer.exploration.apply(&request, arcContext.PolicySignalHeaders, sideCall)
	pricesStatus := attachRoutingPrices(armed.prices, &request)
	request.RoutingPrices = routeFeedPrices(scorer, request.RoutingPrices)
	applyRouteControls(&request, scorer, routeControls)
	request.Signals = turnSignals(arcContext)
	predictionsAsked := false
	if routeControls != nil && routeControls.Predictions && scorer.advertises(raylinearc.PolicyCapabilityPredictions) {
		predictionsAsked = true
		if !slices.Contains(request.ResponseFields, raylinearc.PolicyCapabilityPredictions) {
			request.ResponseFields = append(append([]string(nil), request.ResponseFields...), raylinearc.PolicyCapabilityPredictions)
		}
	}
	// Whether the encode included the request's tools, asked only on a
	// lookup (its tools warning reads it) and only of a service that lists
	// the opt-in (an older one refuses the field).
	scorer.askToolFreeOverride(&request)
	if arcContext.RoutesLookup && scorer.advertises(raylinearc.PolicyCapabilityToolDefinitionsStatus) &&
		!slices.Contains(request.ResponseFields, raylinearc.PolicyCapabilityToolDefinitionsStatus) {
		request.ResponseFields = append(append([]string(nil), request.ResponseFields...), raylinearc.PolicyCapabilityToolDefinitionsStatus)
	}
	// How much of the encode the service's retained session already held,
	// for the lookup's cache_read_tokens; asked under the same rule.
	if arcContext.RoutesLookup && scorer.advertises(raylinearc.PolicyCapabilitySessionReuse) &&
		!slices.Contains(request.ResponseFields, raylinearc.PolicyCapabilitySessionReuse) {
		request.ResponseFields = append(append([]string(nil), request.ResponseFields...), raylinearc.PolicyCapabilitySessionReuse)
	}
	var execution *selection.RaylineARCRouteExecution
	if routeControls != nil {
		execution = routeControls.Execution
	}
	// A caller's routing.execution stands in for VSR's own episode for this
	// lookup only; it is checked against the package and offer first.
	var executionV2 *selection.RaylineARCRouteExecutionV2
	if routeControls != nil {
		executionV2 = routeControls.ExecutionV2
	}
	unknownTargets, class := applyRoutePolicyAndExecutionV2(&request, scorer, routeControls)
	if class != "" {
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
			"class": class, "episode_id_hash": arcContext.EpisodeIDHash,
		})
		return nil, arcSelectionFailure(class)
	}
	if len(unknownTargets) > 0 {
		ids := make([]string, 0, len(unknownTargets))
		for _, entry := range unknownTargets {
			ids = append(ids, entry.ActionID)
		}
		logging.ComponentWarnEvent("extproc", "rayline_arc_route_targets_unknown", map[string]interface{}{
			"count": len(ids), "action_ids": ids, "episode_id_hash": arcContext.EpisodeIDHash,
		})
	}
	if class := applyRouteExecution(&request, scorer, execution); class != "" {
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
			"class": class, "episode_id_hash": arcContext.EpisodeIDHash,
		})
		return nil, arcSelectionFailure(class)
	}
	// A lookup scope is strict whatever the cell's mode or the lookup's
	// routing.execution (which would send it relaxed): the service keeps its
	// encoder session, and records nothing on it.
	if arcContext.RoutesLookupSession {
		request.EpisodeMode, request.SessionScope = "", raylinearc.PolicySessionScopeLookup
	}
	// The episode's cache evidence is read at each call, so a retry's gaps
	// are as of that call, on the wall clock the commit dates warmth by. A
	// lookup with an execution context sends the caller's admitted evidence
	// instead: it has no episode warmth of its own.
	withCacheContext := func(request *raylinearc.PolicyDecisionRequest) {
		if execution != nil {
			request.CacheContext = routeExecutionCacheContext(execution)
			return
		}
		if executionV2 != nil {
			request.CacheContext = routeExecutionV2CacheContext(executionV2)
			return
		}
		if !scorer.cacheContext {
			return
		}
		request.CacheContext = cachecontext.BuildPolicyCacheContext(state.Warmth, time.Now().UTC(), scorer.actionArm)
	}
	// Admission is checked after the episode lease and before each service
	// call, as the artifact mode checks it before encoding: a shed request
	// answers 429 and never occupies the service. A slot is held for one
	// call only, never through a session_busy backoff.
	admit := func() (func(), error) {
		release, acquireErr := armed.admission.Acquire()
		recordARCAdmission(armed.admission, acquireErr == nil)
		if acquireErr != nil {
			return nil, acquireErr
		}
		metrics.SetRaylineARCEncoderInflight(armed.admission.Inflight())
		return func() {
			release()
			metrics.SetRaylineARCEncoderInflight(armed.admission.Inflight())
		}, nil
	}
	// A turn with no episode memory of its model carries VSR's own record of
	// the model this conversation last served, read before the first ask
	// (rayline_arc_derived_hold.go), on the first ask of a package whose
	// manifest says it is two-stage: attested, with every action still
	// offered, for a stage one that reads the field and holds or decides
	// with that model (memex-desktop #7417); narrowed to that model's actions,
	// a caller hold, for a stage one that is not attestable. With no record
	// the ask goes out plain and the policy decides the turn at a start
	// (pathfinder ADR 0149). A package VSR does not know to be two-stage
	// keeps the record for the refusal path below. Only a model-unit stage
	// one is attested: there any action of the model names the held
	// candidate, while a model-effort one would read another effort as the
	// held candidate and switch effort off a boundary. A held model this turn
	// excludes has no action to attest or offer, so the ask goes out plain
	// and a refusal fails below, never retried empty.
	// derived is the record's model and its offer once one is derived (its
	// model is empty until then); attestedFirst is the action the first ask
	// attested, empty when it did not. narrow asks on offer alone, one
	// model's actions: the caller hold.
	var derived derivedHold
	derivedOffer, attestedFirst := false, ""
	narrow := func(offer []string) {
		available = offer
		derivedOffer = true
		request.Selection.AvailableActionIDs = offer
	}
	if held < 0 && scorer.twoStage && execution == nil && executionV2 == nil {
		if found, ok := derivedHoldOffer(scorer, arcContext, available); ok && len(found.offer) > 0 {
			derived = found
			logRaylineARCDerivedHold(arcContext, derived, "first")
			if scorer.attestable {
				attestedFirst = derived.offer[0]
				request.Selection.AttestedHeldActionID = &attestedFirst
			} else {
				narrow(derived.offer)
			}
		}
	}
	// Every call of this turn, busy retries and re-asks included, goes to
	// the one replica the binding settles on.
	decider, replicaBinding := armed.policyDeciderFor(arcContext.EpisodeIDHash, state)
	// An ephemeral (zdr) turn is never staged or appended, and once it is
	// decided the service is asked to drop what it holds for the episode
	// (rayline_arc_policy_private.go). A privacy-mode turn is not ephemeral.
	ephemeral := arcContext.EphemeralTurn
	// A throwaway lookup commits nothing, as a side call does, so it binds as
	// one: a session it starts is ended once it is decided, never left to
	// hold a container's session slot until Modal's idle timeout.
	sessionBinding := armed.policySessionBindingFor(state, sideCall || arcContext.RoutesThrowaway, ephemeral)
	// A turn that would open a new session counts against its caller's
	// budget; past it, the turn is decided one-shot (relaxed) on the shared
	// overflow session and opens none (rayline_arc_policy_session_budget.go).
	if armed.sessionBudget.overBudget(ctx, arcContext, state, sessionBinding, ephemeral) {
		sessionBinding = armed.policySessions.BindOverflow()
		request.EpisodeMode = raylinearc.PolicyEpisodeModeRelaxed
	}
	if arcContext.RoutesLookupSession && armed.policySessions != nil {
		// A lookup scope keeps one Modal session, pinned per scope, so each
		// lookup reaches the container that holds its warm encoder session
		// (rayline_routes_lookup_scope.go).
		sessionBinding = bindPolicyLookupSession(ctx, armed.policySessions, arcContext)
		defer func() {
			if decided != nil {
				pinPolicyLookupSession(ctx, arcContext, sessionBinding, sessionBinding.Pinned(), armed.policySessions.LookupIdleTimeout())
			}
		}()
	}
	if sessionBinding != nil {
		decider = sessionBinding
	}
	if ephemeral {
		tracked := &privateDecideTracker{policyDecider: decider}
		decider = tracked
		defer releasePrivatePolicyEpisode(ctx, arcContext, request, tracked, replicaBinding, sessionBinding)
	} else if sessionBinding != nil {
		// Off the turn's path: each end is bounded on a detached context, and
		// nothing reads the binding once the turn has no decision or an
		// ephemeral one (only a persisting turn's trace keeps it, for the
		// commit). A persisting turn that failed without a decision has
		// nothing for a commit to record either, so it ends what it started;
		// the session its episode records is never one of those.
		defer func() {
			if decided == nil {
				go sessionBinding.EndUnrecorded(ctx)
			} else if sessionBinding.Ephemeral() {
				go sessionBinding.Release(ctx)
			}
		}()
	}
	started := selector.now()
	// A delta cell stages its strict main turns and sends a turn that
	// extends the staged prefix as a delta, decided synchronously like any
	// other turn (rayline_arc_policy_delta.go).
	staging := scorer.policyDeltaEligible(&request, sideCall, ephemeral)
	if staging {
		staged := true
		request.Stage = &staged
	}
	if scorer.delta && !sideCall && !ephemeral && !arcContext.RoutesLookupSession {
		scorer.hydratePolicyStagedTurn(ctx, arcContext, state.TurnIndex)
	}
	var deltaBase policyStagedTurn
	deltaOutcome := ""
	if staging {
		deltaBase, deltaOutcome = policyDeltaFor(scorer, arcContext.EpisodeIDHash, state, turn, transition, request.RequestFormat, messages)
		// delta_mismatch_reason is "none" when the delta goes out; the soak
		// reads the rest as the rate at which the client's echo of the
		// appended reply missed VSR's (appended_mismatch) and why else.
		mismatch := deltaOutcome
		if mismatch == policyDecisionModeDelta {
			mismatch = "none"
		}
		metrics.RecordRaylineARCPolicyStagedTurn(mismatch)
		logging.ComponentEvent("extproc", "rayline_arc_policy_staged_turn", map[string]interface{}{
			"request_id": arcContext.RequestID, "episode_id_hash": arcContext.EpisodeIDHash,
			"delta_mismatch_reason": mismatch,
		})
	}
	decisionMode := policyStagedFullMode(staging)
	busyWait := scorer.busyWait
	// A lookup scope's session_busy is a concurrent lookup on the same
	// conversation: it is waited out until the lookup's deadline.
	// A routed turn that starts its episode is bounded by the start deadline
	// and served the package's fallback action past it
	// (rayline_arc_start_fallback.go); every other call keeps the turn's.
	decideCtx := ctx
	startFallback := scorer.startFallbackEligible(transition, arcContext, routeControls, execution, executionV2, available)
	if startFallback {
		var cancel context.CancelFunc
		decideCtx, cancel = context.WithTimeout(ctx, scorer.startDeadline)
		defer cancel()
	}
	throughBusy := func(request raylinearc.PolicyDecisionRequest, wait time.Duration) (*raylinearc.PolicyDecisionResponse, error) {
		if deadline, scoped := policyLookupSessionDeadline(arcContext); scoped {
			return decidePolicyThroughBusyUntil(decideCtx, decider, request, deadline, true, admit, withCacheContext)
		}
		return decidePolicyThroughBusy(decideCtx, decider, request, wait, admit, withCacheContext)
	}
	firstBusyWait := policyFirstBusyWait(busyWait, scorer.policyAppendUnsettled(arcContext.EpisodeIDHash, state.TurnIndex))
	var response *raylinearc.PolicyDecisionResponse
	if deltaOutcome == policyDecisionModeDelta {
		deltaRequest := request
		deltaRequest.Request = policyShellOf(request.Request)
		deltaRequest.TurnDelta = &raylinearc.PolicyTurnDelta{
			BasePrefixDigest: deltaBase.prefixDigest, Messages: messages[deltaBase.count:],
		}
		response, err = throughBusy(deltaRequest, firstBusyWait)
		if policyDeltaRefused(err) {
			// The service holds no staged turn this delta extends, or cannot
			// read one: the turn is sent in full, as a sync cell sends it.
			var refusal *raylinearc.PolicyServiceError
			_ = errors.As(err, &refusal)
			if refusal.Class == raylinearc.PolicyTurnDeltaUnsupportedClass {
				scorer.deltaUnsupported.Store(true)
			}
			logging.ComponentWarnEvent("extproc", "rayline_arc_policy_delta_resent", map[string]interface{}{
				"request_id": arcContext.RequestID, "episode_id_hash": arcContext.EpisodeIDHash, "class": refusal.Class,
			})
			response, err = throughBusy(request, busyWait)
		} else {
			decisionMode = policyDecisionModeDelta
		}
	} else {
		response, err = throughBusy(request, firstBusyWait)
		// An episode's start shed at the service's edge is asked once more
		// (rayline_arc_policy_start_retry.go); nothing else is.
		response, err = retryPolicyStartOnce(decideCtx, transition, arcContext.EpisodeIDHash, response, err,
			func() (*raylinearc.PolicyDecisionResponse, error) {
				return throughBusy(request, busyWait)
			})
	}
	// A strict cell's relaxed side call that the service refused as
	// unsupported is decided strict instead, as it was before side calls
	// went relaxed.
	var refused *raylinearc.PolicyServiceError
	if request.SessionScope == "" && request.EpisodeMode != scorer.episodeMode && errors.As(err, &refused) &&
		refused.Class == raylinearc.PolicyRelaxedUnsupportedClass {
		scorer.sideCallsRelaxedUnsupported(selector.now(), "refused")
		request.EpisodeMode = scorer.episodeMode
		decisionMode = policyStagedFullMode(staging)
		response, err = throughBusy(request, busyWait)
	}
	// A lookup whose deadline passed undecided (its scope busy until then,
	// no time left to start a call, or any failure that landed past it)
	// answers as any lookup out of time. Checked first: a late failure wraps
	// its cause, a scope refusal included, and the deadline is the outcome.
	if arcContext.RoutesLookupSession && errors.Is(err, raylinearc.ErrPolicyLookupDeadline) {
		return nil, failRaylineRoutesLookupScope(arcContext, arcFailureLookupDeadline)
	}
	// A service that refuses the lookup scope fails the lookup loudly
	// (rayline_routes_lookup_scope.go).
	if arcContext.RoutesLookupSession && policyLookupScopeRefused(err) {
		return nil, failRaylineRoutesLookupScope(arcContext, arcFailureLookupScopeRefused)
	}
	var cold *raylinearc.PolicyServiceError
	switch {
	case attestedFirst != "" && err == nil:
		logRaylineARCAttestedHold(arcContext, derived, attestedFirst, response.Decision.SelectedActionID)
	case attestedFirst != "" && policyServiceAnswered(err) && !policyExplorationRefused(err):
		// Any refusal the service answers the attested ask with -- held_unknown
		// from a package that predates the field, invalid_request from one
		// that rejects it, any other refusal -- is asked once more narrowed to
		// the served model, as the re-ask always was: the attested ask may
		// only add a decision, never serve worse than the old hold. An
		// exploration refusal is the cell's config, not the package's age, so
		// it stands. A call the service never answered (a transport failure,
		// a shed admission) is not asked again: the attestation did not cause
		// it, and the first ask's failure is the turn's.
		request.Selection.AttestedHeldActionID = nil
		narrow(derived.offer)
		logRaylineARCDerivedHold(arcContext, derived, "re-ask")
		decisionMode = policyStagedFullMode(staging)
		response, err = throughBusy(request, busyWait)
	case derived.model == "" && held < 0 && execution == nil && executionV2 == nil &&
		errors.As(err, &cold) && cold.Class == raylinearc.PolicyStageOneHeldUnknownClass:
		// A refusal the first ask did not anticipate: the recorded model is
		// excluded this turn, or the package's manifest does not say it is
		// two-stage (an older or manifest-less package), so the record stayed
		// off the first ask. With a record naming a model this turn excludes,
		// nothing is offered and the turn fails as any empty offer does, never
		// retried empty. Otherwise the turn is asked once more narrowed to the
		// recorded model, as the re-ask always was.
		if late, ok := derivedHoldOffer(scorer, arcContext, available); ok {
			derived = late
			if len(derived.offer) == 0 {
				logRaylineARCDerivedHold(arcContext, derived, "none")
				logRaylineARCEmptyOffer(arcContext, scorer, emptyOffer{
					stage: "derived_hold", held: held, retained: retained, sideCall: sideCall, fallback: fallback,
					excluded: excluded, hard: hard, cellOut: loggedRoutes, turn: turn,
					derivedModel: derived.model, derivedSource: derived.source,
				})
				return nil, arcSelectionFailure("policy_no_available_action")
			}
			logRaylineARCDerivedHold(arcContext, derived, "re-ask")
			narrow(derived.offer)
			decisionMode = policyStagedFullMode(staging)
			response, err = throughBusy(request, busyWait)
		}
	}
	// A refusal of the caller's routing.signals answers the service's own
	// reason as its public code, whatever else the request carried.
	if class := signalRefusalClass(err); class != "" {
		return nil, arcSelectionFailure(class)
	}
	// A refusal of the caller's routing.execution or routing.policy answers
	// its public code (selection_refused reasons such as no_feasible_target
	// and policy_preset_not_admitted), ahead of the generic undecidable
	// mapping below, which would otherwise swallow it.
	if err != nil && (execution != nil || executionV2 != nil || routeControls != nil && routeControls.Policy != nil) {
		if class := routeExecutionServiceRefusal(err); class != "" {
			if class == arcFailureExecutionNotAdmitted && (execution != nil && execution.HoldScope != "" ||
				executionV2 != nil && executionV2.HoldActionID != nil) {
				class = arcFailureExecutionHoldUnavailable
			}
			return nil, arcSelectionFailure(class)
		}
	}
	// Any refusal to decide that stands -- a cold turn no record holds, or the
	// policy finding no supported selection, the held action unavailable and
	// so on -- fails the turn as undecidable. The service no longer serves its
	// package's fallback action in their place.
	if errors.As(err, &cold) && cold.Class == raylinearc.PolicySelectionRefusedClass &&
		raylinearc.PolicyRefusalReason(cold.Detail) == "unknown_price_model" {
		failure := arcSelectionFailure(arcFailureRoutesUnknownPriceModel)
		if routeControls != nil {
			failure.models = routeRefusedPriceModels(cold.Detail, routeControls.PricedModels)
		}
		return nil, failure
	}
	if errors.As(err, &cold) && (cold.Class == raylinearc.PolicyStageOneHeldUnknownClass ||
		cold.Class == raylinearc.PolicySelectionRefusedClass) {
		logRaylineARCUndecidable(arcContext, raylinearc.PolicyRefusalReason(cold.Detail), derived.source, held >= 0, sideCall)
		return nil, arcSelectionFailure(arcFailurePolicyUndecidable)
	}
	var shed *policyAdmissionError
	if errors.As(err, &shed) {
		return nil, boundedARCEncoderFailure(shed.err)
	}
	latency := selector.now().Sub(started)
	// The offer may have narrowed since (a derived hold's re-ask): the
	// fallback is served only while the turn still offers it and no record
	// holds the episode's model.
	if err != nil && startFallback && derived.model == "" && slices.Contains(available, scorer.fallbackActionID) &&
		policyStartLapsed(ctx, decideCtx, err) {
		if served := selector.policyStartFallback(
			armed, selCtx, arcContext, state, scorer, turn, messages, sideCall, retained, workerIDs,
			policyStartLapseReason(decideCtx, err), latency,
		); served != nil {
			served.RaylineARC.SettlementPrices = armed.prices
			served.RaylineARC.EndpointFeed = arcContext.EndpointFeed
			served.RaylineARC.MaskedArms = policyMaskedArms(scorer, workerIDs, excluded, fallback, turn, offeredRoutes)
			// The fallback records no session: the episode starts again on
			// its next turn, so any session this turn started is ended now
			// rather than left to hold a container's slot.
			if sessionBinding != nil && !sessionBinding.Ephemeral() {
				go sessionBinding.EndUnrecorded(ctx)
			}
			return served, nil
		}
	}
	if err != nil {
		class := "transport"
		var failure *raylinearc.PolicyServiceError
		if errors.As(err, &failure) {
			class = failure.Class
			// pathfinder#3329: a context the service's encoder cannot hold
			// keeps the episode's held action rather than failing the turn;
			// so does media the projection cannot read (pathfinder#5281).
			// A Decisions lookup with routing controls is not held: a hold
			// asks the service nothing, so it has no tier pick at any
			// requested point, and the lookup would commit its episode and
			// then fail for want of a preset. It fails as an unheld turn
			// does, before anything commits.
			if offerKind, holds := policyHoldOfferKinds[class]; holds && routeControls == nil {
				if held := selector.policyCapacityHold(
					armed, selCtx, arcContext, state, scorer, failure, turn, messages, sideCall, atBoundary,
					retained, available, workerIDs, latency,
				); held != nil {
					held.RaylineARC.OfferKind = offerKind
					recordPolicyReplica(held.RaylineARC, replicaBinding)
					recordPolicySession(held.RaylineARC, sessionBinding, state, arcContext.EpisodeIDHash)
					held.RaylineARC.SettlementPrices = armed.prices
					held.RaylineARC.EndpointFeed = arcContext.EndpointFeed
					held.RaylineARC.MaskedArms = policyMaskedArms(scorer, workerIDs, excluded, fallback, turn, offeredRoutes)
					return held, nil
				}
			}
		}
		fields := map[string]interface{}{"class": class, "episode_id_hash": arcContext.EpisodeIDHash}
		// A caller price world the service refused answers its own code,
		// not the generic request_shape 400.
		if failure != nil && class == "unsupported_request" && routeControls != nil && routeControls.Prices != nil {
			if refused := routeCallerPricesRefusal(failure.Detail); refused != "" {
				fields["reason"] = failure.Detail["reason"]
				logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", fields)
				return nil, arcSelectionFailure(refused)
			}
		}
		// A timeout or transport failure names what failed (a dial, TLS or
		// read error, and the status when one was answered); the client has
		// already dropped the URL and redacted the credentials.
		if failure != nil && failure.Cause != "" {
			fields["error"] = failure.Cause
		}
		// Every answered failure logs its HTTP status, so an unclassified
		// answer (class status) can be told apart without a probe.
		if failure != nil && failure.Status != 0 {
			fields["status"] = failure.Status
		}
		// An error code outside the service's closed set is logged, bounded,
		// so a foreign answer is named without a probe.
		if failure != nil {
			if code, ok := failure.Detail["error"].(string); ok {
				fields["upstream_error"] = code
			}
		}
		// With nothing to hold, a media refusal fails as the
		// unsupported_request it is on the wire (request_shape); the log keeps
		// its bounded sub_reason.
		if class == raylinearc.PolicyMediaRefusedClass {
			class = "unsupported_request"
			fields["class"], fields["reason"], fields["sub_reason"] = class, raylinearc.PolicyMediaRefusedClass, failure.Detail["sub_reason"]
		}
		// The cell's decisions_v2 against its package: every turn fails so,
		// so the log names the reason.
		// So is its exploration member against its service and package.
		if class == raylinearc.PolicyDecisionsV2RefusedClass || class == raylinearc.PolicyExplorationRefusedClass {
			fields["reason"] = failure.Detail["reason"]
		}
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", fields)
		return nil, arcSelectionFailure("policy_service_" + class)
	}
	// A decision is only this package's if the service says it is: a service
	// that swapped the package under the alias is not the one readiness armed.
	if response.Package != request.Package {
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
			"class": "package_mismatch", "episode_id_hash": arcContext.EpisodeIDHash,
		})
		return nil, arcSelectionFailure("policy_package_mismatch")
	}
	// Every action the package scores must be one this router can dispatch.
	// A package whose catalog outgrew the bindings is a different package in
	// all but its alias, so no turn is served from it.
	for _, action := range response.Actions {
		if _, bound := scorer.bindings[action.ActionID]; !bound {
			logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
				"class": "catalog_unbound", "episode_id_hash": arcContext.EpisodeIDHash,
			})
			return nil, arcSelectionFailure("policy_catalog_unbound")
		}
	}
	binding, ok := scorer.bindings[response.Decision.SelectedActionID]
	if !ok {
		return nil, arcSelectionFailure("policy_unbound_action")
	}
	// Only an offered action may be dispatched: the offer already removed
	// excluded arms (vision, capability, operator-disabled) and, while the
	// schedule holds the model, every other model's actions.
	if !slices.Contains(available, response.Decision.SelectedActionID) ||
		!policySelectedActionAvailable(response) {
		return nil, arcSelectionFailure("policy_action_not_offered")
	}
	// A strict call advances the service's session and a relaxed one advances
	// none, so the revision says which the service actually served. A
	// service that ignored episode_mode would otherwise hold a relaxed cell's
	// episodes exclusively without anyone seeing it.
	// A strict cell's side call asked relaxed of a service that predates
	// episode_mode is answered strict, with a revision: that is how side
	// calls were served before, so it stands, and later ones go strict.
	servedRelaxed := request.EpisodeMode == raylinearc.PolicyEpisodeModeRelaxed
	if servedRelaxed && response.Encoding.SessionRevision != nil && request.EpisodeMode != scorer.episodeMode {
		scorer.sideCallsRelaxedUnsupported(selector.now(), "served_strict")
		servedRelaxed = false
	}
	if (response.Encoding.SessionRevision == nil) != servedRelaxed {
		return nil, arcSelectionFailure("policy_session_revision")
	}
	// The echo is recorded as the decision's price audit, so it must be the
	// prices this request sent.
	if class := routingPriceEchoMismatch(request.RoutingPrices, response.RoutingPricesUsed); class != "" {
		// A lookup's own prices unechoed is the service not applying them:
		// inconsistent (502), as recordRouteControls classes it.
		if routeControls != nil && routeControls.Prices != nil {
			class = arcFailureRoutesPricesNotApplied
		}
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
			"class": class, "episode_id_hash": arcContext.EpisodeIDHash,
		})
		return nil, arcSelectionFailure(class)
	}
	if scorer.decisionsV2.operatingPointMismatch(response) || turnOperatingPointMismatch(arcContext.TurnCostWeight, response) {
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
			"class": arcFailurePolicyOperatingPointMismatch, "episode_id_hash": arcContext.EpisodeIDHash,
		})
		return nil, arcSelectionFailure(arcFailurePolicyOperatingPointMismatch)
	}
	recordRoutingPriceDecision(response.RoutingPricesUsed)
	turnWeightApplied := arcContext.TurnCostWeight != nil
	decision := policyDecision(scorer, response, binding, workerIDs, excluded)
	if !validARCDecision(decision, workerIDs) {
		return nil, arcSelectionFailure("artifact_result")
	}
	// The service encoded this request; a later turn's prefix break is
	// explained against it.
	rememberPolicyPrefix(arcContext.EpisodeIDHash, prefixShape)
	encoded := &raylinearc.EncoderResult{
		SerializedTokens:  response.Encoding.TokenCount,
		FullHistoryTokens: response.Encoding.TokenCount,
		SessionAction:     boundedPolicySessionAction(response.Encoding.SessionAction),
		SessionRevision:   policySessionRevision(response.Encoding.SessionRevision),
		EngineBuildID:     response.Encoding.EngineBuildID,
	}
	if retained, appended, ok := policyEncodeSplit(response.Encoding); ok {
		encoded.RetainedPrefixTokens, encoded.AppendedTokens = retained, appended
	}
	// encoder_latency keeps its artifact-mode meaning, the encode alone, as
	// the service timed it; the round trip is policy_latency.
	var encodeLatency time.Duration
	if encode := response.TimingMillis.Encode; encode != nil && *encode > 0 {
		encodeLatency = time.Duration(*encode * float64(time.Millisecond))
	}
	result := selector.selectionResult(armed, selCtx, arcContext, state, encoded, decision, encodeLatency)
	result.RaylineARC.PolicyLatency = latency
	result.RaylineARC.PolicyHTTP = response.HTTPTiming
	result.RaylineARC.EncoderLatencyUnknown = response.TimingMillis.Encode == nil
	result.RaylineARC.PolicyDecisionMode = decisionMode
	if staging {
		result.RaylineARC.PolicyStaging = scorer.newPolicyStaging(
			arcContext, request.RequestFormat, turn, messages, roles, decider, sessionBinding,
		)
	}
	recordPolicyReplica(result.RaylineARC, replicaBinding)
	recordPolicySession(result.RaylineARC, sessionBinding, state, arcContext.EpisodeIDHash)
	result.Reasoning = "policy-service ARC decision (" + response.Decision.Reason + ")"
	result.RaylineARC.PolicyActionID = response.Decision.SelectedActionID
	result.RaylineARC.PolicyArmID = response.Decision.SelectedArmID
	result.RaylineARC.ThinkingLevel = binding.level
	result.RaylineARC.PolicyActionModel = binding.model
	scorer.applyDispatchArm(result, selCtx, binding, arcContext.PrivacyMode)
	result.RaylineARC.PolicySideCall = sideCall
	result.RaylineARC.OfferKind = policyOfferKind(derivedOffer, forced, retained, held)
	result.RaylineARC.MaskedArms = policyMaskedArms(scorer, workerIDs, excluded, fallback, turn, offeredRoutes)
	result.RaylineARC.PolicyPackageSHA256 = scorer.sha256
	result.RaylineARC.PolicyToolDefinitionsStatus = response.Encoding.ToolDefinitionsStatus
	result.RaylineARC.TurnCostWeightApplied = turnWeightApplied
	recordToolFreeOverride(result.RaylineARC, &request, response, clientRequest)
	result.RaylineARC.RoutingPricesStatus = pricesStatus
	result.RaylineARC.SettlementPrices = armed.prices
	result.RaylineARC.EndpointFeed = arcContext.EndpointFeed
	result.RaylineARC.RoutingPricesUsed = response.RoutingPricesUsed
	result.RaylineARC.PolicyPredictedCostUSD = policySelectedPredictedCost(response)
	if weight := response.Decision.OperatingPoint.CostWeight; weight != nil {
		echoed := *weight
		result.RaylineARC.PolicyCostWeight = &echoed
	}
	scorer.decisionsV2.record(result.RaylineARC, response, policyTierPickValid(scorer, available))
	// A lookup's exploration is the caller's, never the cell's: the cell's
	// record keeps only what the cell itself sent (Decisions draws are
	// never training data, so they reach neither llm_usage nor the episode).
	cellExploration := &request
	if routeControls != nil && routeControls.Exploration != nil {
		withoutRoute := request
		withoutRoute.Selection.Exploration = nil
		cellExploration = &withoutRoute
	}
	scorer.exploration.record(result.RaylineARC, cellExploration, response, explorationExcluded)
	result.RaylineARC.PolicyArmActions = policyArmActions(scorer, response, len(workerIDs))
	result.RaylineARC.PolicyArmOffered = scorer.armOffered
	if routeControls != nil {
		identity := routeIdentity(scorer, response)
		if class := checkRouteExecutionOffer(execution, identity); class != "" {
			return nil, arcSelectionFailure(class)
		}
		if execution != nil && routeExecutionTraceMissing(&request, response) {
			return nil, arcSelectionFailure(arcFailureRoutesExecutionTraceMissing)
		}
		// A lookup that asked for signals and got no block fails here,
		// before anything commits, as inconsistent (502).
		if len(routeControls.Signals) > 0 && response.Signals == nil {
			return nil, arcSelectionFailure(arcFailureRoutesSignalsMissing)
		}
		if executionV2 != nil {
			if class := checkRouteOfferPin(executionV2.ExpectOffer, identity); class != "" {
				return nil, arcSelectionFailure(class)
			}
		}
		if executionV2 != nil || routeControls.Policy != nil {
			result.RaylineARC.RouteReceipt = routeReceiptWithUnknownTargets(response.Decision.Receipt, unknownTargets)
		}
		result.RaylineARC.RouteIdentity = &identity
		result.RaylineARC.RouteExecutionApplied = execution != nil
		if execution != nil {
			result.RaylineARC.RouteCacheTrace = response.Decision.CacheTrace
		}
	}
	if len(request.Signals) > 0 {
		result.RaylineARC.Signals = response.Signals
	}
	if class := recordRouteControls(result.RaylineARC, scorer, routeControls, response, available, predictionsAsked); class != "" {
		logging.ComponentErrorEvent("extproc", "rayline_arc_policy_service_failed", map[string]interface{}{
			"class": class, "episode_id_hash": arcContext.EpisodeIDHash,
		})
		return nil, arcSelectionFailure(class)
	}
	if !sideCall {
		// A side call commits no ledger entry, so its price audit is in the
		// selection log only.
		audit := raylinearc.NewPolicyPriceAudit(scorer.sha256, response.RoutingPricesUsed, result.RaylineARC.PolicyPredictedCostUSD)
		result.RaylineARC.PolicyTurnState = turn.Clone()
		result.RaylineARC.PolicyNextState = turn.NextWithPricesFrom(
			digests, response.Decision.SelectedActionID, response.Decision.SelectedArmID, audit,
		)
		var retainedBoundary *raylinearc.PolicyBoundaryDecision
		if retained {
			retainedBoundary = state.PolicyBoundary
		}
		recordPolicyExplorationOrigin(result.RaylineARC, turn, retainedBoundary, servedRelaxed)
	}
	if atBoundary && !retained {
		result.RaylineARC.PolicyBoundary = raylinearc.NewPolicyBoundaryDecisionFrom(binding.arm, state.TurnIndex, turn, digests)
	}
	if fallback {
		logRaylineARCFallbackDecision(arcContext.EpisodeIDHash, arcContext.RequestID, state.TurnIndex, turn, scorer.cellOutWorkers(loggedRoutes), families, forced, available, response)
	}
	return result, nil
}

// policyOfferKind names why the turn offered what it did (RaylineARCTrace.OfferKind).
func policyOfferKind(derived, forced, retained bool, held int) string {
	switch {
	case derived:
		return "derived_hold"
	case forced:
		return "fallback"
	case retained:
		return "retained"
	case held >= 0:
		return "held"
	default:
		return "fresh"
	}
}

// policyMaskedArms marks the arms a real mask kept out of the offer: the
// hard mask and the tool-loop family hold (excluded), and the fallback's
// model and route exclusions as the offer applied them. A held turn's
// unoffered arms are not masked.
func policyMaskedArms(
	scorer *policyServiceScorer,
	workerIDs []string,
	excluded []bool,
	fallback bool,
	turn *raylinearc.PolicyEpisodeState,
	routes map[int]string,
) []bool {
	masked := make([]bool, len(workerIDs))
	for arm := range masked {
		if len(excluded) == len(workerIDs) && excluded[arm] {
			masked[arm] = true
			continue
		}
		if !fallback {
			continue
		}
		// A remapped arm is out where its to-worker is, as in the offer.
		sent := scorer.armDispatch(arm)
		if _, out := routes[sent]; out || turn.Excludes(scorer.armModel(sent)) {
			masked[arm] = true
		}
	}
	return masked
}

// actionModel is the trained model an action serves: its binding's declared
// model, or its worker when the binding declares none.
func (scorer *policyServiceScorer) actionModel(actionID string) string {
	binding, ok := scorer.bindings[actionID]
	if !ok {
		return ""
	}
	if binding.model != "" {
		return binding.model
	}
	return scorer.armModel(binding.arm)
}

// applyDispatchArm names the worker the turn is sent on. Under a
// dispatch_model_overrides entry that is the to-worker: the result's model
// and DispatchArm move to it, while SelectedArm, and so the episode's held
// arm, stays the policy's own.
func (scorer *policyServiceScorer) applyDispatchArm(
	result *selection.SelectionResult, selCtx *selection.SelectionContext, binding policyBinding, privacyMode string,
) {
	result.RaylineARC.WorkerProviderModel = scorer.workers[binding.dispatchArm].Model
	result.RaylineARC.WorkerRoute = scorer.routeFor(binding.dispatchArm, privacyMode)
	if binding.dispatchArm == binding.arm || binding.dispatchArm >= len(selCtx.CandidateModels) {
		return
	}
	dispatched := selCtx.CandidateModels[binding.dispatchArm]
	result.SelectedModel, result.LoRAName = dispatched.Model, dispatched.LoRAName
	arm := binding.dispatchArm
	result.RaylineARC.DispatchArm = &arm
	result.RaylineARC.DispatchModel = scorer.armModel(arm)
}

// armDispatch is the arm a policy arm's actions are sent on: the to-worker
// of its dispatch_model_overrides entry, or the arm itself.
func (scorer *policyServiceScorer) armDispatch(arm int) int {
	for _, actionID := range scorer.actionOrder {
		if binding := scorer.bindings[actionID]; binding.arm == arm {
			return binding.dispatchArm
		}
	}
	return arm
}

// dispatchedModel is the trained model actionID is served by: its own, or
// under dispatch_model_overrides the to-worker's.
func (scorer *policyServiceScorer) dispatchedModel(actionID string) string {
	binding, ok := scorer.bindings[actionID]
	if !ok || binding.dispatchArm == binding.arm {
		return scorer.actionModel(actionID)
	}
	return scorer.armModel(binding.dispatchArm)
}

// routeFor is the route an arm's turn in the given privacy mode takes: its
// privacy route on a privacy turn, its zdr route on a zdr turn (or one in a
// mode the cell does not know, served as zdr, as ProviderPreferencesForTurn
// does), otherwise its standard one.
func (scorer *policyServiceScorer) routeFor(arm int, privacyMode string) string {
	switch privacyMode {
	case "":
	case config.ProviderTurnModePrivacy:
		if arm < len(scorer.privacyRoutes) {
			return scorer.privacyRoutes[arm]
		}
	default:
		if arm < len(scorer.zdrRoutes) {
			return scorer.zdrRoutes[arm]
		}
	}
	return scorer.routes[arm]
}

// cellExclusions are the arms whose routes the cell has excluded at now,
// with the failure class that excluded each.
func (scorer *policyServiceScorer) cellExclusions(now time.Time, privacyMode string) map[int]string {
	var out map[int]string
	for arm := range scorer.routes {
		route := scorer.routeFor(arm, privacyMode)
		if route == "" {
			continue
		}
		if class, excluded := raylineARCWorkerExclusions.active(route, now); excluded {
			if out == nil {
				out = map[int]string{}
			}
			out[arm] = class
		}
	}
	return out
}

// cellOutWorkers lists route exclusions for the fallback log.
func (scorer *policyServiceScorer) cellOutWorkers(cellOut map[int]string) []map[string]string {
	routes := make([]map[string]string, 0, len(cellOut))
	for arm, worker := range scorer.workerIDs {
		if class, ok := cellOut[arm]; ok {
			routes = append(routes, map[string]string{"worker": worker, "class": class})
		}
	}
	return routes
}

// actionArm is the worker the package binds actionID to.
func (scorer *policyServiceScorer) actionArm(actionID string) (int, bool) {
	binding, ok := scorer.bindings[actionID]
	return binding.arm, ok
}

// armModel is the trained model a worker serves, read from its bindings.
func (scorer *policyServiceScorer) armModel(arm int) string {
	order := scorer.catalogOrder
	if order == nil {
		order = scorer.actionOrder
	}
	for _, actionID := range order {
		if binding := scorer.bindings[actionID]; binding.arm == arm && binding.model != "" {
			return binding.model
		}
	}
	if arm >= 0 && arm < len(scorer.workerIDs) {
		return scorer.workerIDs[arm]
	}
	return ""
}

// logRaylineARCFallbackDecision records a decision taken with exclusions in
// force: what was excluded and why, what was offered, what was chosen and
// how the package scored it, so Phase 2 can learn refusal risk from it
// (ADR 0120). The request id joins it to the turn's llm_usage line.
func logRaylineARCFallbackDecision(
	episodeIDHash string,
	requestID string,
	turnIndex uint64,
	turn *raylinearc.PolicyEpisodeState,
	routes []map[string]string,
	families []string,
	forced bool,
	offered []string,
	response *raylinearc.PolicyDecisionResponse,
) {
	if families == nil {
		families = []string{}
	}
	excluded := make([]map[string]string, 0, len(turn.Exclusions))
	for _, exclusion := range turn.Exclusions {
		excluded = append(excluded, map[string]string{"model": exclusion.Model, "class": exclusion.Class})
	}
	scores := make([]map[string]interface{}, 0, len(response.Actions))
	for _, action := range response.Actions {
		scores = append(scores, map[string]interface{}{
			"action_id": action.ActionID, "score": action.Score,
			"available": action.Available, "supported": action.Supported,
		})
	}
	reason := "excluded_offer"
	if forced {
		reason = "fallback_redecide"
	}
	logging.ComponentEvent("extproc", "rayline_arc_fallback_decision", map[string]interface{}{
		"episode_id_hash":    episodeIDHash,
		"request_id":         requestID,
		"turn_index":         turnIndex,
		"reason":             reason,
		"excluded":           excluded,
		"excluded_routes":    routes,
		"excluded_families":  families,
		"offered_action_ids": offered,
		"selected_action_id": response.Decision.SelectedActionID,
		"decision_reason":    response.Decision.Reason,
		"scores":             scores,
	})
}

const (
	policyBusyRetryFirst = 25 * time.Millisecond
	policyBusyRetryMax   = 400 * time.Millisecond
)

// policyAdmissionError is a decision refused admission before its call.
type policyAdmissionError struct{ err error }

func (err *policyAdmissionError) Error() string { return err.err.Error() }

// decidePolicyThroughBusy asks the service for the decision and retries a
// session_busy answer for up to wait. The service holds a strict episode for
// the length of one decision. Two main turns never reach it at once, because
// the episode lease serializes them, but a side call takes no lease: its
// decision can overlap a main turn's (Claude Code sends its title call
// alongside the first turn). Either one then waits out the other's decision,
// which is short, instead of being refused. Each call takes its own admission
// slot and returns it before any backoff.
func decidePolicyThroughBusy(
	ctx context.Context,
	client policyDecider,
	request raylinearc.PolicyDecisionRequest,
	wait time.Duration,
	admit func() (func(), error),
	prepare func(*raylinearc.PolicyDecisionRequest),
) (*raylinearc.PolicyDecisionResponse, error) {
	return decidePolicyThroughBusyUntil(ctx, client, request, time.Now().Add(wait), false, admit, prepare)
}

// decidePolicyThroughBusyUntil retries session_busy until deadline; without
// lastTry, the retries stop at the last backoff that fits. With lastTry (a
// wait bounded by a caller's deadline), a backoff that would pass the
// deadline is cut so the call is tried once more just before it, and a call
// still busy then is held until the deadline and returned without another
// try: no decide starts once the caller has stopped waiting, even on a
// context that outlives the caller, and the caller's deadline has passed
// when the failure arrives, so it answers as any lookup out of time does.
func decidePolicyThroughBusyUntil(
	ctx context.Context,
	client policyDecider,
	request raylinearc.PolicyDecisionRequest,
	deadline time.Time,
	lastTry bool,
	admit func() (func(), error),
	prepare func(*raylinearc.PolicyDecisionRequest),
) (*raylinearc.PolicyDecisionResponse, error) {
	backoff := policyBusyRetryFirst
	var response *raylinearc.PolicyDecisionResponse
	var err error
	// past reports, for a wait bounded by a caller's deadline, that the
	// deadline has passed.
	past := func() bool { return lastTry && !time.Now().Before(deadline) }
	// expired is a failure at or past the caller's deadline, whatever its
	// cause (a session start, a transport error, an admission refusal): the
	// lookup ran out of time, and answers as one that did.
	expired := func(cause error) error {
		if cause == nil || errors.Is(cause, raylinearc.ErrPolicyLookupDeadline) {
			return raylinearc.ErrPolicyLookupDeadline
		}
		return fmt.Errorf("%w: %w", raylinearc.ErrPolicyLookupDeadline, cause)
	}
	for {
		// A wait bounded by a caller's deadline starts no call at or past
		// it, the first included: the caller is no longer waiting, and the
		// context may outlive it (a detached lookup).
		if past() {
			return nil, expired(nil)
		}
		release, admitErr := admit()
		if admitErr != nil {
			if past() {
				return nil, expired(admitErr)
			}
			return nil, &policyAdmissionError{err: admitErr}
		}
		if prepare != nil {
			prepare(&request)
		}
		// Admission and preparation may have used the time left.
		if past() {
			release()
			return nil, expired(nil)
		}
		response, err = client.Decide(ctx, request)
		release()
		if err != nil && past() {
			return nil, expired(err)
		}
		var failure *raylinearc.PolicyServiceError
		if err == nil || !errors.As(err, &failure) || failure.Class != "session_busy" {
			return response, err
		}
		wait := backoff
		if time.Now().Add(backoff).After(deadline) {
			if !lastTry {
				return response, err
			}
			if wait = time.Until(deadline) - policyBusyRetryFirst; wait <= 0 {
				holdUntil(ctx, deadline)
				return nil, raylinearc.ErrPolicyLookupDeadline
			}
		}
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			if past() {
				return nil, expired(err)
			}
			return response, err
		case <-timer.C:
		}
		if backoff *= 2; backoff > policyBusyRetryMax {
			backoff = policyBusyRetryMax
		}
	}
}

// holdUntil waits until deadline or until ctx ends, whichever is first.
func holdUntil(ctx context.Context, deadline time.Time) {
	timer := time.NewTimer(time.Until(deadline))
	defer timer.Stop()
	select {
	case <-ctx.Done():
	case <-timer.C:
	}
}

// policyClientRequestOf is the request the service projects, with the
// messages (Responses: items) attribution indexes and the role of each. A
// Responses request was materialized when the selection context was built;
// the others are the client's system, tools and messages exactly as received.
func policyClientRequestOf(
	arcContext *selection.RaylineARCSelectionContext,
) (raylinearc.PolicyClientRequest, []json.RawMessage, []string, error) {
	if arcContext.RequestFormat == policyFormatResponses {
		if len(arcContext.PolicyInput) == 0 {
			return raylinearc.PolicyClientRequest{}, nil, nil, errPolicyResponsesInputEmpty
		}
		roles, err := policyResponsesRoles(arcContext.PolicyInput)
		if err != nil {
			return raylinearc.PolicyClientRequest{}, nil, nil, err
		}
		tools, err := policyResponsesTools(arcContext.RawRequest)
		if err != nil {
			return raylinearc.PolicyClientRequest{}, nil, nil, err
		}
		return raylinearc.PolicyClientRequest{
			Input: arcContext.PolicyInput, Instructions: arcContext.PolicyInstructions, Tools: tools,
		}, arcContext.PolicyInput, roles, nil
	}
	var body policyClientRequest
	if err := json.Unmarshal(arcContext.RawRequest, &body); err != nil || len(body.Messages) == 0 {
		return raylinearc.PolicyClientRequest{}, nil, nil, errors.New("messages must be a nonempty array")
	}
	messages, roles, err := policyMessages(body.Messages)
	if err != nil {
		return raylinearc.PolicyClientRequest{}, nil, nil, err
	}
	return raylinearc.PolicyClientRequest{System: body.System, Tools: body.Tools, Messages: body.Messages}, messages, roles, nil
}

// policyResponsesTools is the top-level tools of a Responses body exactly as
// the client sent them, or [] when it sent none (or null): on the Responses
// API an omitted tools means the request has none, and only a router that
// forwards tools can say so -- an omitted member is what an older router
// sends, so the service reads it as coverage unknown. The body is this
// turn's own: a previous_response_id turn resolves its earlier items from the
// store, but its tools are the ones this request carries. The service needs
// them to know the harness shell's tool-definition coverage.
func policyResponsesTools(raw []byte) (json.RawMessage, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var body struct {
		Tools json.RawMessage `json:"tools"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		return nil, err
	}
	if len(body.Tools) == 0 || string(body.Tools) == "null" {
		return json.RawMessage(`[]`), nil
	}
	return body.Tools, nil
}

// policyMessages splits the raw messages array without re-encoding any
// message, and reads each role for attribution.
func policyMessages(raw json.RawMessage) ([]json.RawMessage, []string, error) {
	var messages []json.RawMessage
	if err := json.Unmarshal(raw, &messages); err != nil || len(messages) == 0 {
		return nil, nil, errors.New("messages must be a nonempty array")
	}
	roles := make([]string, len(messages))
	for index, message := range messages {
		var envelope struct {
			Role string `json:"role"`
		}
		if err := json.Unmarshal(message, &envelope); err != nil {
			return nil, nil, err
		}
		roles[index] = envelope.Role
	}
	return messages, roles, nil
}

// policyDecision reports each arm's best action score, so the trace and the
// alternatives rank workers the way the service ranked their actions.
func policyDecision(
	scorer *policyServiceScorer,
	response *raylinearc.PolicyDecisionResponse,
	binding policyBinding,
	workerIDs []string,
	excluded []bool,
) raylinearc.Decision {
	count := len(workerIDs)
	scores := make([]float32, count)
	scored := make([]bool, count)
	for _, action := range response.Actions {
		bound, ok := scorer.bindings[action.ActionID]
		if !ok || !action.Available {
			continue
		}
		if !scored[bound.arm] || float32(action.Score) > scores[bound.arm] {
			scores[bound.arm] = float32(action.Score)
			scored[bound.arm] = true
		}
	}
	excludedArms := make([]bool, count)
	for arm := range excludedArms {
		excludedArms[arm] = !scored[arm] || (len(excluded) == count && excluded[arm])
	}
	return raylinearc.Decision{
		SelectedArm:                 binding.arm,
		SelectedWorker:              workerIDs[binding.arm],
		RawScores:                   scores,
		AdjustedScores:              append([]float32(nil), scores...),
		SwitchCostUSD:               make([]float64, count),
		CacheMissTokens:             make([]int, count),
		ColdSwitchUpgradeExemptions: make([]bool, count),
		ExcludedArms:                excludedArms,
	}
}

// policySelectedActionAvailable reports whether the response scores its own
// selection as available; a response that selects an action it marks
// unavailable contradicts itself and is not served.
func policySelectedActionAvailable(response *raylinearc.PolicyDecisionResponse) bool {
	for _, action := range response.Actions {
		if action.ActionID == response.Decision.SelectedActionID {
			return action.Available
		}
	}
	return false
}

func boundedPolicySessionAction(action string) string {
	if policySessionActions[action] {
		return action
	}
	return ""
}

// turnOperatingPointMismatch reports a decision taken at another cost weight
// than the turn's own, or echoed with none: it is not the caller's V.
func turnOperatingPointMismatch(weight *float64, response *raylinearc.PolicyDecisionResponse) bool {
	if weight == nil {
		return false
	}
	echoed := response.Decision.OperatingPoint.CostWeight
	return echoed == nil || *echoed != *weight
}

func (scorer *policyServiceScorer) setAdvertised(capabilities []string) {
	copied := append([]string(nil), capabilities...)
	scorer.advertised.Store(&copied)
}

// advertises reports whether the service's readiness listing stated
// capability; false before any listing.
func (scorer *policyServiceScorer) advertises(capability string) bool {
	list := scorer.advertised.Load()
	return list != nil && slices.Contains(*list, capability)
}

// policyArmActions is, per arm, the available action whose score the arm's
// score is (policyDecision keeps each arm's best), with its level.
// policyArmOffered marks, per arm, whether any of its actions is of a model
// the package's stage one offers; nil when the package states no by-model
// offer, so every arm stands.
func policyArmOffered(offered []string, bindings map[string]policyBinding, arms int) []bool {
	if offered == nil {
		return nil
	}
	marks := make([]bool, arms)
	for _, binding := range bindings {
		if binding.arm >= 0 && binding.arm < arms && slices.Contains(offered, binding.model) {
			marks[binding.arm] = true
		}
	}
	return marks
}

func policyArmActions(scorer *policyServiceScorer, response *raylinearc.PolicyDecisionResponse, arms int) []selection.RaylineARCArmAction {
	actions := make([]selection.RaylineARCArmAction, arms)
	best := make([]float64, arms)
	for _, action := range response.Actions {
		binding, ok := scorer.bindings[action.ActionID]
		if !ok || !action.Available || binding.arm < 0 || binding.arm >= arms {
			continue
		}
		if actions[binding.arm].ActionID == "" || action.Score > best[binding.arm] {
			actions[binding.arm] = selection.RaylineARCArmAction{ActionID: action.ActionID, ThinkingLevel: binding.level}
			if binding.dispatchArm != binding.arm {
				sent := binding.dispatchArm
				actions[binding.arm].DispatchArm = &sent
			}
			best[binding.arm] = action.Score
		}
	}
	return actions
}

// policyEncodeSplit is the service's split of its encode (session_reuse):
// the tokens its retained encoder session already held and the tokens it
// encoded. ok only when both are stated and split token_count exactly; a
// service that was not asked, or predates the field, states neither, and the
// selection keeps reporting no reuse as before.
func policyEncodeSplit(encoding raylinearc.PolicyEncoding) (retained, appended int, ok bool) {
	if encoding.RetainedPrefixTokens == nil || encoding.AppendedTokens == nil {
		return 0, 0, false
	}
	retained, appended = *encoding.RetainedPrefixTokens, *encoding.AppendedTokens
	if retained < 0 || appended < 0 || retained+appended != encoding.TokenCount {
		return 0, 0, false
	}
	return retained, appended, true
}
