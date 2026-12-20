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

package raylinearc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
)

const maxPolicyServiceResponseBytes = 4 << 20

// PolicyServiceConfig is the resolved client configuration; credentials are
// values here, read from the environment by readiness.
type PolicyServiceConfig struct {
	BaseURL      string
	ModalKey     string
	ModalSecret  string
	TotalTimeout time.Duration
	// ConnectTimeout bounds the dial and the TLS handshake; zero selects
	// DefaultPolicyServiceConnectTimeout.
	ConnectTimeout time.Duration
	// SessionToken, when set, routes every call to one Modal sticky session
	// (Modal-Authorization) instead of authenticating with the proxy key: a
	// sessioned Server admits a session's requests by its token alone. Set
	// only through WithSessionToken; never logged.
	SessionToken string
}

// DefaultPolicyServiceConnectTimeout matches the encoder's shipped connect
// timeout.
const DefaultPolicyServiceConnectTimeout = 5 * time.Second

// The HTTP/2 health checks of the client's connections. A connection that
// reads nothing for the ping interval is pinged, and closed when the ping is
// not answered in time; one that cannot write a byte for the write-byte
// timeout is closed. Either way its calls fail and the next ones dial anew,
// rather than queue behind a dead socket.
const (
	policyHTTP2PingInterval     = 15 * time.Second
	policyHTTP2PingTimeout      = 5 * time.Second
	policyHTTP2WriteByteTimeout = 10 * time.Second
)

// PolicyServiceClient calls the policy service's decide and packages endpoints.
type PolicyServiceClient struct {
	config PolicyServiceConfig
	http   *http.Client
	// stall, when watched, cuts a decide whose body write or first response
	// byte overruns (policy_stall.go). Only a session binding sets it: it
	// alone can move a cut turn somewhere the late body cannot reach.
	stall policyStallLimits
}

// PolicyServiceError is a failure with a bounded class for metrics and logs:
// the service's error code when it answered one, otherwise transport, status
// or decode.
type PolicyServiceError struct {
	Class  string
	Status int
	// Detail is the refusal's detail for the classes a caller acts on
	// (context_exceeds_encoder_capacity: token_count and max_tokens;
	// selection_refused, stage_one_held_unknown, decisions_v2_refused and
	// exploration_refused: a bounded reason; media_refused: a bounded
	// sub_reason); nil
	// otherwise, so no free-form service text travels further.
	Detail map[string]any
	// HTTPTiming is the httptrace of the exchange that failed, set by
	// doTraced; a held selection built from an answered refusal logs it.
	HTTPTiming *PolicyHTTPTiming
	// Cause is, for a timeout or transport failure, what the HTTP client
	// reported (a dial, TLS or read error), without the request URL and with
	// any credential the request carried redacted, bounded for a log field.
	// Error never prints it.
	Cause string
	// Stall is the stalled phase of a decide the client cut (class timeout),
	// nil for any other failure.
	Stall *PolicyStallEvent
}

func (err *PolicyServiceError) Error() string {
	return fmt.Sprintf("policy service failed (class=%s status=%d)", err.Class, err.Status)
}

// policyServiceErrorCodes is the contract's closed set of error codes
// (pathfinder arc_policy_contract.ErrorCode). A class becomes a metric label
// and a log field, so a code outside the set is never passed through.
var policyServiceErrorCodes = map[string]bool{
	"invalid_request":                  true,
	"package_not_loaded":               true,
	"package_hash_mismatch":            true,
	"session_busy":                     true,
	"unsupported_request":              true,
	"selection_refused":                true,
	"context_exceeds_encoder_capacity": true,
	"session_capacity":                 true,
	"backend_unavailable":              true,
}

// PolicyServiceErrorClass bounds a service error code to the contract's set;
// anything else is "service_error".
func PolicyServiceErrorClass(code string) string {
	if policyServiceErrorCodes[code] {
		return code
	}
	return "service_error"
}

// PolicyCapacityRefusalClass is the service's refusal of a context its
// encoder cannot hold (pathfinder arc_serving_contract.md, "Encoder capacity").
const PolicyCapacityRefusalClass = "context_exceeds_encoder_capacity"

// capacityRefusalDetail keeps the two counts the contract allows a capacity
// refusal to carry, as integers; anything else in the detail is dropped.
func capacityRefusalDetail(detail map[string]any) map[string]any {
	kept := map[string]any{}
	for _, key := range []string{"token_count", "max_tokens"} {
		if value, ok := detail[key].(float64); ok && value >= 0 && value == float64(int(value)) {
			kept[key] = int(value)
		}
	}
	return kept
}

// PolicyRelaxedUnsupportedClass is the class of a relaxed decide the service
// cannot serve: its package runs on the vLLM encoder, or is pinned to a
// runtime without unretained prediction (unsupported_request with a
// relaxed_* detail.reason).
const PolicyRelaxedUnsupportedClass = "relaxed_unsupported"

// PolicyStageOneHeldUnknownClass is a two-stage package's refusal to decide
// a mid-conversation turn without knowing the model serving it
// (selection_refused with detail.reason stage_one_held_unknown). A caller
// that names that model by narrowing the offer to it is served.
const PolicyStageOneHeldUnknownClass = "stage_one_held_unknown"

// PolicySelectionRefusedClass is the policy's refusal to decide a turn
// (selection_refused) for any reason other than stage_one_held_unknown.
const PolicySelectionRefusedClass = "selection_refused"

// policyRefusalReasons are the selection_refused reasons the service states
// (pathfinder deploy/arc-policy-service/service.py). A reason outside the set
// is logged as "other", so no free-form service text becomes a log value.
var policyRefusalReasons = map[string]bool{
	"stage_one_held_unknown":         true,
	"stage_one_model_unavailable":    true,
	"no_supported_selection":         true,
	"held_action_unavailable":        true,
	"reference_unavailable":          true,
	"attribution_out_of_catalog":     true,
	"action_not_in_catalog":          true,
	"operating_point_not_adjustable": true,
	// Stage-1 exploration guardrails (pathfinder#5436).
	"exploration_tau_exceeds_ceiling":    true,
	"exploration_basis_mismatch":         true,
	"exploration_unsupported_by_package": true,
	// A caller's own prices name a model no arm dispatches (pathfinder#5668).
	"unknown_price_model": true,
	// The cell's action allow-list and operating-point bounds, and hybrid
	// routing v2's refusals (pathfinder #5906, selection_refusals_v2.v1.json).
	"action_not_admitted":           true,
	"operating_point_out_of_bounds": true,
	"no_feasible_target":            true,
	"policy_preset_not_admitted":    true,
	"policy_schedule_not_admitted":  true,
	// A tool-free override that would exclude every offered action
	// (pathfinder arc-tool-free-service, stage_one.tool_free_overrides).
	"tool_free_override_excludes_every_offered_model": true,
}

// policyCallerPricesRefusalReasons are the unsupported_request reasons a
// caller's price world is refused with (pathfinder#5668).
var policyCallerPricesRefusalReasons = map[string]bool{
	"caller_prices_unsupported":  true,
	"caller_prices_inconsistent": true,
}

// maxPolicyRefusalModels bounds the models a refusal may name: a caller
// prices at most 256.
const maxPolicyRefusalModels = 256

// policyRefusalModels are the string entries of a refusal's detail.models,
// bounded; nil when it has none.
func policyRefusalModels(detail map[string]any) []any {
	list, ok := detail["models"].([]any)
	if !ok {
		return nil
	}
	models := []any{}
	for _, entry := range list {
		if model, ok := entry.(string); ok && len(models) < maxPolicyRefusalModels {
			models = append(models, model)
		}
	}
	return models
}

// PolicyRefusalReason is a selection refusal's bounded reason.
func PolicyRefusalReason(detail map[string]any) string {
	reason, _ := detail["reason"].(string)
	if policyRefusalReasons[reason] {
		return reason
	}
	return "other"
}

// PolicyMediaRefusedClass is the projection's typed refusal of a content part
// it cannot read (unsupported_request with detail.reason media_refused,
// pathfinder#5281). The part stays in the conversation, so every later turn
// is refused the same way; a caller holds the episode's last served action
// rather than failing each of them. A service that predates the typed reason
// answers runtime_refused, which stays unsupported_request.
const PolicyMediaRefusedClass = "media_refused"

// policyMediaRefusalSubReasons are the media refusal reasons the projection
// states (pathfinder curation/canonical_media.py RefusalReason). A sub_reason
// outside the set is logged as "other", so no free-form service text becomes
// a log value.
var policyMediaRefusalSubReasons = map[string]bool{
	"remote_image_unsupported":       true,
	"file_image_unsupported":         true,
	"unsupported_image_source":       true,
	"undecodable_image":              true,
	"unsupported_image_media_type":   true,
	"image_aspect_ratio_unsupported": true,
	"image_too_large":                true,
	"image_size_unsupported":         true,
	"image_mode_unsupported":         true,
	"document_unsupported":           true,
	"audio_unsupported":              true,
	"malformed_redacted_thinking":    true,
	"vision_token_in_text":           true,
}

// PolicyMediaRefusalSubReason is a media refusal's bounded sub_reason.
func PolicyMediaRefusalSubReason(detail map[string]any) string {
	reason, _ := detail["sub_reason"].(string)
	if policyMediaRefusalSubReasons[reason] {
		return reason
	}
	return "other"
}

// PolicyDecisionsV2RefusedClass is the service's refusal of a cell's
// Decisions API v2 request members (pathfinder#5443): a cost weight outside
// the package's declared bounds (selection_refused,
// operating_point_out_of_bounds), a package whose model choice declares no
// bounds (operating_point_not_adjustable), or tier points on a package that
// cannot re-score them (unsupported_request, tier_points_unsupported). They
// are the cell's configuration against its package, not the caller's request
// and not the policy declining one turn, so every turn of the cell fails the
// same way: they are neither held nor reported as undecidable.
const PolicyDecisionsV2RefusedClass = "decisions_v2_refused"

// policyDecisionsV2RefusalReasons maps each Decisions API v2 refusal reason
// to the error code that carries it.
var policyDecisionsV2RefusalReasons = map[string]string{
	"operating_point_out_of_bounds":  "selection_refused",
	"operating_point_not_adjustable": "selection_refused",
	"tier_points_unsupported":        "unsupported_request",
}

// PolicyExplorationRefusedClass is the service's refusal of a cell's Stage-1
// exploration member (pathfinder#5436, selection_refused): a tau above the
// replica's ceiling (exploration_tau_exceeds_ceiling), a tau calibrated on
// another package (exploration_basis_mismatch), or a package that cannot
// explore (exploration_unsupported_by_package). Like decisions_v2_refused,
// they are the cell's configuration against its service and package, so
// every eligible turn fails the same way: neither held nor undecidable.
const PolicyExplorationRefusedClass = "exploration_refused"

var policyExplorationRefusalReasons = map[string]bool{
	"exploration_tau_exceeds_ceiling":    true,
	"exploration_basis_mismatch":         true,
	"exploration_unsupported_by_package": true,
}

// PolicySessionMismatchClass is a staged-turn refusal (unsupported_request /
// session_mismatch, ADR 0155): the service holds no staged turn this delta or
// append extends. The turn is sent in full instead.
const PolicySessionMismatchClass = "session_mismatch"

// PolicyTurnDeltaUnsupportedClass is a package that takes no delta decide
// (unsupported_request / turn_delta_unsupported_by_package).
const PolicyTurnDeltaUnsupportedClass = "turn_delta_unsupported"

// PolicyAppendUnsupportedClass is a service that predates the append: it
// answers the operation 404 or 405.
const PolicyAppendUnsupportedClass = "append_unsupported"

// PolicyReleaseUnsupportedClass is a service that predates the release: it
// answers the operation 404 or 405, and keeps an episode's state until it
// evicts it, as before the release.
const PolicyReleaseUnsupportedClass = "release_unsupported"

// PolicySignalRefusedClass is the service's refusal of a request's
// caller-facing signals (pathfinder #5943: unsupported_request with a
// detail.reason such as signal_not_supported, signal_not_admitted or
// signal_heads_unavailable). The reason is passed to the caller unchanged as
// the public code, so the router keeps no list of signal names of its own.
const PolicySignalRefusedClass = "signal_refused"

// policySignalRefusalReason matches a signal refusal's reason: bounded, so
// no free-form service text becomes a public code or a log value.
var policySignalRefusalReason = regexp.MustCompile(`^signal_[a-z0-9_]{1,48}$`)

func policyFailureClass(failure PolicyErrorResponse) string {
	reason, _ := failure.Detail["reason"].(string)
	if failure.Error == "unsupported_request" && policySignalRefusalReason.MatchString(reason) {
		return PolicySignalRefusedClass
	}
	if code, ok := policyDecisionsV2RefusalReasons[reason]; ok && code == failure.Error {
		return PolicyDecisionsV2RefusedClass
	}
	if failure.Error == "selection_refused" && policyExplorationRefusalReasons[reason] {
		return PolicyExplorationRefusedClass
	}
	if failure.Error == "selection_refused" && reason == PolicyStageOneHeldUnknownClass {
		return PolicyStageOneHeldUnknownClass
	}
	if failure.Error == "unsupported_request" {
		if strings.HasPrefix(reason, "relaxed_") {
			return PolicyRelaxedUnsupportedClass
		}
		if reason == PolicyMediaRefusedClass {
			return PolicyMediaRefusedClass
		}
		switch reason {
		case "session_mismatch":
			return PolicySessionMismatchClass
		case "turn_delta_unsupported_by_package":
			return PolicyTurnDeltaUnsupportedClass
		}
	}
	return PolicyServiceErrorClass(failure.Error)
}

func NewPolicyServiceClient(config PolicyServiceConfig) *PolicyServiceClient {
	connect := config.ConnectTimeout
	if connect <= 0 {
		connect = DefaultPolicyServiceConnectTimeout
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DialContext = (&net.Dialer{Timeout: connect, KeepAlive: 30 * time.Second}).DialContext
	transport.TLSHandshakeTimeout = connect
	transport.HTTP2 = &http.HTTP2Config{
		SendPingTimeout:  policyHTTP2PingInterval,
		PingTimeout:      policyHTTP2PingTimeout,
		WriteByteTimeout: policyHTTP2WriteByteTimeout,
	}
	return &PolicyServiceClient{config: config, http: &http.Client{Transport: transport}}
}

// WithSessionToken is this client routed to one Modal sticky session: the
// same connections and timeouts, the session's token instead of the proxy
// key. An empty token is the client itself.
func (client *PolicyServiceClient) WithSessionToken(token string) *PolicyServiceClient {
	if client == nil || token == "" {
		return client
	}
	routed := *client
	routed.config.SessionToken = token
	routed.http = noRedirectClient(client.http)
	return &routed
}

// withStallLimits is this client with each decide watched for a stall.
func (client *PolicyServiceClient) withStallLimits(limits policyStallLimits) *PolicyServiceClient {
	if client == nil || !limits.watched() {
		return client
	}
	watched := *client
	watched.stall = limits
	return &watched
}

// withFreshConnection is this client on a transport of its own that keeps
// no connection: its one call dials anew, so it never waits behind a
// connection an earlier call stalled on. The returned func releases it.
func (client *PolicyServiceClient) withFreshConnection() (*PolicyServiceClient, func()) {
	base, ok := client.http.Transport.(*http.Transport)
	if !ok {
		return client, func() {}
	}
	transport := base.Clone()
	transport.DisableKeepAlives = true
	fresh := *client
	fresh.http = &http.Client{Transport: transport, CheckRedirect: client.http.CheckRedirect}
	return &fresh, transport.CloseIdleConnections
}

// noRedirectClient shares a client's connections but never follows a
// redirect: a session token or proxy key must not reach another origin.
func noRedirectClient(base *http.Client) *http.Client {
	return &http.Client{
		Transport:     base.Transport,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
}

// Packages reads the service's loaded packages, naming the pin it needs. A
// store-mode service (one app hot-loading packages from a volume) loads and
// lists a package only for the pin that names it, and a service that serves
// a fixed set ignores the query and lists what it has. The listing is always
// asked for detail=capabilities; a service that predates it ignores the
// parameter and lists no capabilities.
func (client *PolicyServiceClient) Packages(ctx context.Context, alias, sha256 string) (*PolicyPackagesResponse, error) {
	query := url.Values{"detail": {"capabilities"}}
	if alias != "" {
		query.Set("alias", alias)
		query.Set("package_sha256", sha256)
	}
	body, err := client.do(ctx, http.MethodGet, "/v1/rayline/arc/policy/packages?"+query.Encode(), nil)
	if err != nil {
		return nil, err
	}
	response, err := DecodePolicyPackagesResponse(body)
	if err != nil {
		return nil, &PolicyServiceError{Class: "decode"}
	}
	return response, nil
}

// RequirePackage fails unless the service has loaded exactly this package.
func (client *PolicyServiceClient) RequirePackage(ctx context.Context, alias, sha256 string) error {
	_, err := client.LoadedPackage(ctx, alias, sha256)
	return err
}

// LoadedPackage is the listing's entry for exactly this package, once the
// service has loaded it; it fails as RequirePackage does.
func (client *PolicyServiceClient) LoadedPackage(ctx context.Context, alias, sha256 string) (*PolicyLoadedPackage, error) {
	_, loaded, err := client.ServedPackage(ctx, alias, sha256)
	return loaded, err
}

// ServedPackage is LoadedPackage with the listing it came from, whose
// capabilities say which opt-in request members the service serves.
func (client *PolicyServiceClient) ServedPackage(
	ctx context.Context,
	alias, sha256 string,
) (*PolicyPackagesResponse, *PolicyLoadedPackage, error) {
	packages, err := client.Packages(ctx, alias, sha256)
	if err != nil {
		return nil, nil, err
	}
	for index := range packages.Packages {
		loaded := &packages.Packages[index]
		if loaded.Alias != alias {
			continue
		}
		if loaded.PackageSHA256 != sha256 {
			return nil, nil, &PolicyServiceError{Class: "package_hash_mismatch"}
		}
		if loaded.State != "loaded" {
			return nil, nil, &PolicyServiceError{Class: "package_not_loaded"}
		}
		return packages, loaded, nil
	}
	return nil, nil, &PolicyServiceError{Class: "package_not_loaded"}
}

// Decide asks the service for one decision.
func (client *PolicyServiceClient) Decide(
	ctx context.Context,
	request PolicyDecisionRequest,
) (*PolicyDecisionResponse, error) {
	payload, err := EncodePolicyDecisionRequest(request)
	if err != nil {
		return nil, &PolicyServiceError{Class: "request"}
	}
	body, timing, err := client.doTraced(ctx, http.MethodPost, "/v1/rayline/arc/policy/decide", payload)
	if err != nil {
		return nil, err
	}
	response, err := DecodePolicyDecisionResponse(body)
	if err != nil {
		return nil, &PolicyServiceError{Class: "decode"}
	}
	response.HTTPTiming = timing
	return response, nil
}

// Append extends the episode's staged turn by its assistant output (ADR
// 0155). A service that predates the operation fails with
// PolicyAppendUnsupportedClass.
func (client *PolicyServiceClient) Append(
	ctx context.Context,
	request PolicyAppendRequest,
) (*PolicyAppendResponse, error) {
	payload, err := EncodePolicyAppendRequest(request)
	if err != nil {
		return nil, &PolicyServiceError{Class: "request"}
	}
	body, err := client.do(ctx, http.MethodPost, "/v1/rayline/arc/policy/append", payload)
	if err != nil {
		var failure *PolicyServiceError
		if errors.As(err, &failure) && failure.Class == "status" &&
			(failure.Status == http.StatusNotFound || failure.Status == http.StatusMethodNotAllowed) {
			return nil, &PolicyServiceError{Class: PolicyAppendUnsupportedClass, Status: failure.Status}
		}
		return nil, err
	}
	response, err := DecodePolicyAppendResponse(body)
	if err != nil {
		return nil, &PolicyServiceError{Class: "decode"}
	}
	return response, nil
}

// policyReleaseRetryDelay is the wait before a release's one retry.
const policyReleaseRetryDelay = 500 * time.Millisecond

// PolicyReleaseTimeout bounds one release, its retry included, on one
// session or replica. It runs off the turn's path.
const PolicyReleaseTimeout = 10 * time.Second

// Release asks the service to drop what it holds for one episode. The reply
// body is not read. A service that predates the operation fails with
// PolicyReleaseUnsupportedClass. A 503 means the service could not close the
// episode's encoder sessions and kept its state for a retry, so it is asked
// once more, within ctx.
func (client *PolicyServiceClient) Release(ctx context.Context, request PolicyReleaseRequest) error {
	if request.SchemaVersion == "" {
		request.SchemaVersion = PolicyReleaseRequestSchema
	}
	payload, err := MarshalUnescaped(request)
	if err != nil {
		return &PolicyServiceError{Class: "request"}
	}
	err = client.releaseOnce(ctx, payload)
	var failure *PolicyServiceError
	if errors.As(err, &failure) && failure.Status == http.StatusServiceUnavailable {
		timer := time.NewTimer(policyReleaseRetryDelay)
		defer timer.Stop()
		select {
		case <-ctx.Done():
			return err
		case <-timer.C:
		}
		err = client.releaseOnce(ctx, payload)
	}
	return err
}

func (client *PolicyServiceClient) releaseOnce(ctx context.Context, payload []byte) error {
	if _, err := client.do(ctx, http.MethodPost, "/v1/rayline/arc/policy/release", payload); err != nil {
		var failure *PolicyServiceError
		if errors.As(err, &failure) && failure.Class == "status" {
			switch failure.Status {
			case http.StatusNoContent:
				// exchange reads any status but 200 as a refusal; the release
				// may answer either success.
				return nil
			case http.StatusNotFound, http.StatusMethodNotAllowed:
				return &PolicyServiceError{Class: PolicyReleaseUnsupportedClass, Status: failure.Status}
			}
		}
		return err
	}
	return nil
}

// The outcomes of one turn's episode release, worst first: failed (a call
// that errored or timed out), unsupported (a service that predates the
// release), released, and none (no call was due).
const (
	PolicyReleaseFailed      = "failed"
	PolicyReleaseUnsupported = "unsupported"
	PolicyReleaseReleased    = "released"
	PolicyReleaseNone        = "none"
)

// PolicyReleaseOutcomeOf classifies one Release call's error.
func PolicyReleaseOutcomeOf(err error) string {
	var failure *PolicyServiceError
	switch {
	case err == nil:
		return PolicyReleaseReleased
	case errors.As(err, &failure) && failure.Class == PolicyReleaseUnsupportedClass:
		return PolicyReleaseUnsupported
	default:
		return PolicyReleaseFailed
	}
}

func worsePolicyReleaseOutcome(current, next string) string {
	rank := func(outcome string) int {
		switch outcome {
		case PolicyReleaseFailed:
			return 3
		case PolicyReleaseUnsupported:
			return 2
		case PolicyReleaseReleased:
			return 1
		default:
			return 0
		}
	}
	if rank(next) > rank(current) {
		return next
	}
	return current
}

func (client *PolicyServiceClient) do(
	ctx context.Context,
	method string,
	path string,
	payload []byte,
) ([]byte, error) {
	body, _, err := client.doTraced(ctx, method, path, payload)
	return body, err
}

// doTraced is do with the exchange's httptrace timing, read once the body is
// in; the timing is nil only when the request could not be built.
func (client *PolicyServiceClient) doTraced(
	ctx context.Context,
	method string,
	path string,
	payload []byte,
) ([]byte, *PolicyHTTPTiming, error) {
	ctx, cancel := context.WithTimeout(ctx, client.config.TotalTimeout)
	defer cancel()
	ctx, trace := withPolicyHTTPTrace(ctx)
	var watch *policyStallWatch
	if client.stall.watched() {
		ctx, watch = watchPolicyStall(ctx, client.stall, int64(len(payload)))
	}
	body, err := client.exchange(ctx, method, path, payload, watch)
	var stalled *PolicyStallEvent
	if watch != nil {
		stalled = watch.stop()
	}
	timing := trace.snapshot()
	var cut *errPolicyStall
	if stalled != nil && errors.As(context.Cause(ctx), &cut) {
		// The watch cut the attempt: a timeout, with the phase it stalled
		// in, even if an answer raced the cut in. The cut is what the turn
		// acts on (the session is left), so the answer is dropped.
		body = nil
		err = &PolicyServiceError{Class: "timeout", Stall: stalled, Cause: "policy service " + stalled.Phase + " stall"}
	}
	var failure *PolicyServiceError
	if errors.As(err, &failure) {
		failure.HTTPTiming = timing
	}
	return body, timing, err
}

func (client *PolicyServiceClient) exchange(
	ctx context.Context,
	method string,
	path string,
	payload []byte,
	watch *policyStallWatch,
) ([]byte, error) {
	var reader io.Reader
	if payload != nil {
		reader = bytes.NewReader(payload)
	}
	endpoint := strings.TrimRight(client.config.BaseURL, "/") + path
	request, err := http.NewRequestWithContext(ctx, method, endpoint, reader)
	if err != nil {
		return nil, &PolicyServiceError{Class: "request"}
	}
	if payload != nil && watch != nil {
		// The watch counts what the transport takes of the body, for the
		// stall's log line; the length and a rewind stay as they were.
		request.Body = watch.body(payload)
		request.GetBody = func() (io.ReadCloser, error) { return watch.body(payload), nil }
	}
	if payload != nil {
		request.Header.Set("Content-Type", "application/json")
	}
	if client.config.SessionToken != "" {
		request.Header.Set("Modal-Authorization", "Bearer "+client.config.SessionToken)
	} else if client.config.ModalKey != "" {
		request.Header.Set("Modal-Key", client.config.ModalKey)
		request.Header.Set("Modal-Secret", client.config.ModalSecret)
	}
	response, err := client.http.Do(request)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return nil, &PolicyServiceError{Class: "timeout", Cause: client.transportCause(err)}
		}
		return nil, &PolicyServiceError{Class: "transport", Cause: client.transportCause(err)}
	}
	defer func() { _ = response.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(response.Body, maxPolicyServiceResponseBytes+1))
	if err != nil {
		return nil, &PolicyServiceError{Class: "transport", Status: response.StatusCode, Cause: client.transportCause(err)}
	}
	if len(body) > maxPolicyServiceResponseBytes {
		return nil, &PolicyServiceError{Class: "transport", Status: response.StatusCode, Cause: "response body exceeds the limit"}
	}
	if response.StatusCode != http.StatusOK && client.config.SessionToken != "" {
		if class := policySessionFailureClass(response.StatusCode, body); class != "" {
			return nil, &PolicyServiceError{Class: class, Status: response.StatusCode}
		}
	}
	if response.StatusCode != http.StatusOK {
		var failure PolicyErrorResponse
		if json.Unmarshal(body, &failure) == nil && failure.Error != "" {
			refusal := &PolicyServiceError{Class: policyFailureClass(failure), Status: response.StatusCode}
			switch refusal.Class {
			case PolicyCapacityRefusalClass:
				refusal.Detail = capacityRefusalDetail(failure.Detail)
			case PolicySelectionRefusedClass, PolicyStageOneHeldUnknownClass:
				refusal.Detail = map[string]any{"reason": PolicyRefusalReason(failure.Detail)}
				// An unknown_price_model refusal keeps the models it names,
				// as strings only; the cell keeps those the caller priced.
				if refusal.Detail["reason"] == "unknown_price_model" {
					if models := policyRefusalModels(failure.Detail); models != nil {
						refusal.Detail["models"] = models
					}
				}
			case "unsupported_request":
				// The caller price world refusals (pathfinder#5668) keep
				// their bounded reason, so the cell answers each its code.
				if reason, _ := failure.Detail["reason"].(string); policyCallerPricesRefusalReasons[reason] {
					refusal.Detail = map[string]any{"reason": reason}
				}
			case "invalid_request":
				// A refused session_scope keeps the field it names, so a
				// lookup can tell its scope was refused and decide without it.
				if field, _ := failure.Detail["field"].(string); field == PolicySessionScopeField {
					refusal.Detail = map[string]any{"field": field}
				}
			case PolicyMediaRefusedClass:
				refusal.Detail = map[string]any{"sub_reason": PolicyMediaRefusalSubReason(failure.Detail)}
			case PolicyDecisionsV2RefusedClass, PolicyExplorationRefusedClass, PolicySignalRefusedClass:
				refusal.Detail = map[string]any{"reason": failure.Detail["reason"]}
			case "service_error":
				// An error code outside the service's closed set is not the
				// service's own answer: the log keeps the code, bounded.
				refusal.Detail = map[string]any{"error": policyForeignErrorCode(failure.Error)}
				// On a session token a 404 so is from in front of the service
				// (prod 2026-11-21: decides on long-idle sessions answered it
				// until the episode moved), so the turn moves, once.
				if client.config.SessionToken != "" && response.StatusCode == http.StatusNotFound {
					refusal.Class = PolicySessionUnrecognisedClass
				}
			}
			return nil, refusal
		}
		if client.config.SessionToken != "" && policySessionUnrecognisedStatus(response.StatusCode) && !json.Valid(body) {
			return nil, &PolicyServiceError{Class: PolicySessionUnrecognisedClass, Status: response.StatusCode}
		}
		return nil, &PolicyServiceError{Class: "status", Status: response.StatusCode}
	}
	return body, nil
}

// policyForeignErrorPattern is an error code a log may carry as written:
// short, and words, digits and separators only.
var policyForeignErrorPattern = regexp.MustCompile(`^[A-Za-z0-9_.:\- ]{1,64}$`)

// policyForeignErrorCode is an error code outside the service's closed set,
// as a log field: the code itself when it is short plain words, else only its
// length, so no free-form text travels further.
func policyForeignErrorCode(code string) string {
	if policyForeignErrorPattern.MatchString(code) {
		return code
	}
	return fmt.Sprintf("[withheld] len=%d", len(code))
}

// maxPolicyTransportCauseBytes bounds PolicyServiceError.Cause.
const maxPolicyTransportCauseBytes = 256

// policyCauseValue matches what an HTTP error may quote from the exchange (a
// redirect's Location, absolute or relative, which may carry userinfo or a
// query credential): a quoted value, an absolute URL, or a query.
var policyCauseValue = regexp.MustCompile(`"(?:[^"\\]|\\.)*"|[A-Za-z][A-Za-z0-9+.-]*://\S*|\?\S*`)

// transportCause is the log text of a failed HTTP exchange: the error without
// the request URL (a *url.Error keeps only its operation and cause), any value
// it quotes, any other URL or query, every credential this client sends
// replaced, and only printable ASCII, bounded.
func (client *PolicyServiceClient) transportCause(err error) string {
	if err == nil {
		return ""
	}
	text := err.Error()
	var urlErr *url.Error
	if errors.As(err, &urlErr) && urlErr.Err != nil {
		text = urlErr.Op + ": " + urlErr.Err.Error()
	}
	text = policyCauseValue.ReplaceAllString(text, "<redacted>")
	for _, secret := range []string{client.config.SessionToken, client.config.ModalKey, client.config.ModalSecret} {
		if secret != "" {
			text = strings.ReplaceAll(text, secret, "redacted")
		}
	}
	cleaned := make([]byte, 0, len(text))
	for index := 0; index < len(text) && len(cleaned) < maxPolicyTransportCauseBytes; index++ {
		if character := text[index]; character >= ' ' && character <= '~' {
			cleaned = append(cleaned, character)
		} else {
			cleaned = append(cleaned, '?')
		}
	}
	return string(cleaned)
}
