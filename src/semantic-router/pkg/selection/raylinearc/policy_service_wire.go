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

// Wire types for the Rayline ARC policy service. The normative contract is
// pathfinder's docs/arc_serving_contract.md; testdata/policy_service holds
// byte-identical copies of its fixtures. Nullable fields are pointers and are
// always emitted, as the Python side emits them.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/atlasfutures/semantic-router/rayline-core/cachecontext"
	"github.com/atlasfutures/semantic-router/rayline-core/thinkingcontrol"
)

const (
	PolicyPackageSchema          = "rayline.arc-policy-package.v4"
	PolicyPackageSchemaV5        = "rayline.arc-policy-package.v5"
	PolicyPackageSchemaV6        = "rayline.arc-policy-package.v6"
	PolicyDecisionRequestSchema  = "rayline.arc.policy-decision-request.v1"
	PolicyDecisionResponseSchema = "rayline.arc.policy-decision-response.v1"
	PolicyPackagesSchema         = "rayline.arc.policy-packages.v1"
	PolicyAppendRequestSchema    = "rayline.arc.policy-append-request.v1"
	PolicyAppendResponseSchema   = "rayline.arc.policy-append-response.v1"
	PolicyReleaseRequestSchema   = "rayline.arc.policy-release-request.v1"

	policyDecisionModeFactored = "factored"
)

type PolicyPackageRef struct {
	Alias         string `json:"alias"`
	PackageSHA256 string `json:"package_sha256"`
}

type PolicyAttribution struct {
	Message  int     `json:"message"`
	ActionID string  `json:"action_id"`
	ArmID    *string `json:"arm_id"`
}

type PolicyOperatingPoint struct {
	Name           string   `json:"name"`
	CostWeight     *float64 `json:"cost_weight"`
	Reference      *string  `json:"reference"`
	MaxQualityDrop *float64 `json:"max_quality_drop"`
	QualityMargin  *float64 `json:"quality_margin"`
}

type PolicySelection struct {
	AvailableActionIDs  []string             `json:"available_action_ids"`
	HeldActionID        *string              `json:"held_action_id"`
	Reference           *string              `json:"reference"`
	OperatingPoint      PolicyOperatingPoint `json:"operating_point"`
	PreferenceDimension string               `json:"preference_dimension"`
	// AttestedHeldActionID names, by one of its actions, the model this
	// episode's own record says last served it (pathfinder
	// arc_serving_contract.md, "Stage one", memex-desktop #7417). It is sent
	// only on the re-ask after a stage_one_held_unknown refusal, with every
	// action still offered, so the service decides a typed user turn or holds
	// the model rather than VSR narrowing the offer. Omitted otherwise.
	AttestedHeldActionID *string `json:"attested_held_action_id,omitempty"`
	// LastServedActionID is an external executor's truthful record of the
	// action that last executed (routing.execution v2 last_served): unlike
	// attested_held_action_id it need not be offered. Omitted when absent.
	LastServedActionID *string `json:"last_served_action_id,omitempty"`
	// TierPoints are named cost weights the service also decides at
	// (Decisions API v2, pathfinder#5443); the response's decision.tier_picks
	// carries each. Omitted when none are configured.
	TierPoints []PolicyTierPoint `json:"tier_points,omitempty"`
	// Exploration asks for a Stage-1 exploration draw (pathfinder#5436); the
	// response's decision.stage_one.exploration records it. Omitted unless
	// the cell configures it and the turn's user is eligible.
	Exploration *PolicyExplorationRequest `json:"exploration,omitempty"`
}

type PolicyEvaluation struct {
	Benchmark string `json:"benchmark"`
	TaskID    string `json:"task_id"`
}

// PolicyClientRequest carries the client's request as the service projects
// it with pathfinder's training intake. For anthropic_messages and
// openai_chat it is the client's system, tools and messages exactly as
// received. For openai_responses it is Input, the fully materialized item
// history (stored history resolved from previous_response_id, then this
// turn's input), Instructions, and Tools, this turn's top-level tools as the
// client sent them ([] when it sent none; extproc's policyResponsesTools),
// omitted only by a caller that holds no client body; System and Messages
// are absent.
type PolicyClientRequest struct {
	System   json.RawMessage `json:"system"`
	Tools    json.RawMessage `json:"tools"`
	Messages json.RawMessage `json:"messages"`

	Input        []json.RawMessage `json:"-"`
	Instructions *string           `json:"-"`
	// Shell is a delta decide's request (turn_delta, ADR 0155): the
	// client's shell without its conversation, which is the staged turn's
	// messages then the delta's. PolicyShellMessages writes system and
	// tools; PolicyShellInput writes instructions and tools. Empty is a full
	// request.
	Shell string `json:"-"`
}

// ContextBytes is about the size of the request in full: its raw members'
// bytes, without encoding it. A delta decide declares it for the stall watch
// (PolicyDecisionRequest.ContextBytes).
func (request PolicyClientRequest) ContextBytes() int64 {
	size := len(request.System) + len(request.Tools) + len(request.Messages)
	for _, item := range request.Input {
		size += len(item)
	}
	if request.Instructions != nil {
		size += len(*request.Instructions)
	}
	return int64(size)
}

// The two shells a delta decide's request can be (PolicyClientRequest.Shell).
const (
	PolicyShellMessages = "messages"
	PolicyShellInput    = "input"
)

// PolicyTurnDelta is a delta decide's conversation: the messages (Responses:
// items) after the staged turn whose prefix digest is BasePrefixDigest.
type PolicyTurnDelta struct {
	BasePrefixDigest string            `json:"base_prefix_digest"`
	Messages         []json.RawMessage `json:"messages"`
}

type policyChatRequestWire struct {
	System   json.RawMessage `json:"system"`
	Tools    json.RawMessage `json:"tools"`
	Messages json.RawMessage `json:"messages"`
}

type policyResponsesRequestWire struct {
	Input        []json.RawMessage `json:"input"`
	Instructions *string           `json:"instructions"`
	Tools        json.RawMessage   `json:"tools,omitempty"`
}

// MarshalJSON writes the shape the request format carries: input items for
// Responses, messages otherwise. The client's system, tools and messages
// (and each input item) are written byte for byte as held, not re-encoded:
// json.Marshal would escape '<', '>' and '&' and compact whitespace, so the
// service would receive bytes the client never sent.
func (request PolicyClientRequest) MarshalJSON() ([]byte, error) {
	var buffer bytes.Buffer
	switch request.Shell {
	case PolicyShellMessages:
		return request.marshalShell(&buffer, []rawJSONField{{"system", request.System}, {"tools", request.Tools}})
	case PolicyShellInput:
		instructions, err := MarshalUnescaped(request.Instructions)
		if err != nil {
			return nil, err
		}
		fields := []rawJSONField{{"instructions", instructions}}
		if len(request.Tools) > 0 {
			fields = append(fields, rawJSONField{"tools", request.Tools})
		}
		return request.marshalShell(&buffer, fields)
	}
	if request.Input != nil {
		buffer.WriteString(`{"input":[`)
		for index, item := range request.Input {
			if index > 0 {
				buffer.WriteByte(',')
			}
			if err := writeRawJSON(&buffer, item); err != nil {
				return nil, err
			}
		}
		instructions, err := MarshalUnescaped(request.Instructions)
		if err != nil {
			return nil, err
		}
		buffer.WriteString(`],"instructions":`)
		buffer.Write(instructions)
		// tools is an optional member of the Responses shape: a request
		// without it is written as an older router writes it.
		if len(request.Tools) > 0 {
			buffer.WriteString(`,"tools":`)
			if err := writeRawJSON(&buffer, request.Tools); err != nil {
				return nil, err
			}
		}
		buffer.WriteByte('}')
		return buffer.Bytes(), nil
	}
	for index, field := range []struct {
		name string
		raw  json.RawMessage
	}{{"system", request.System}, {"tools", request.Tools}, {"messages", request.Messages}} {
		if index == 0 {
			buffer.WriteString(`{"`)
		} else {
			buffer.WriteString(`,"`)
		}
		buffer.WriteString(field.name)
		buffer.WriteString(`":`)
		if err := writeRawJSON(&buffer, field.raw); err != nil {
			return nil, err
		}
	}
	buffer.WriteByte('}')
	return buffer.Bytes(), nil
}

type rawJSONField struct {
	name string
	raw  json.RawMessage
}

// marshalShell writes a delta decide's shell: the full request's members
// without its conversation, each byte for byte as held.
func (request PolicyClientRequest) marshalShell(buffer *bytes.Buffer, fields []rawJSONField) ([]byte, error) {
	buffer.WriteByte('{')
	for index, field := range fields {
		if index > 0 {
			buffer.WriteByte(',')
		}
		buffer.WriteByte('"')
		buffer.WriteString(field.name)
		buffer.WriteString(`":`)
		if err := writeRawJSON(buffer, field.raw); err != nil {
			return nil, err
		}
	}
	buffer.WriteByte('}')
	return buffer.Bytes(), nil
}

// writeRawJSON writes raw unchanged, or null when it is absent, refusing
// bytes that are not one JSON value.
func writeRawJSON(buffer *bytes.Buffer, raw json.RawMessage) error {
	if len(raw) == 0 {
		buffer.WriteString("null")
		return nil
	}
	if !json.Valid(raw) {
		return errors.New("a forwarded client field is not valid JSON")
	}
	buffer.Write(raw)
	return nil
}

// MarshalUnescaped is json.Marshal without HTML escaping. json.Marshal
// rewrites '<', '>' and '&' as \u003c, \u003e and \u0026, so text the client
// sent with those characters would reach the service rewritten.
func MarshalUnescaped(value any) ([]byte, error) {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buffer.Bytes(), []byte("\n")), nil
}

// UnescapeHTMLEscapes rewrites the \u003c, \u003e and \u0026 escapes in a
// JSON value's strings as the characters they stand for, leaving every other
// byte as it is. The value decodes to the same thing either way; this makes
// its bytes independent of whether some earlier encoder escaped them (a
// response store that encoded with json.Marshal did).
func UnescapeHTMLEscapes(value []byte) []byte {
	out := make([]byte, 0, len(value))
	inString := false
	for index := 0; index < len(value); index++ {
		c := value[index]
		if !inString {
			inString = c == '"'
			out = append(out, c)
			continue
		}
		switch c {
		case '"':
			inString = false
			out = append(out, c)
		case '\\':
			if index+5 < len(value) && value[index+1] == 'u' {
				switch strings.ToLower(string(value[index+2 : index+6])) {
				case "003c":
					out, index = append(out, '<'), index+5
					continue
				case "003e":
					out, index = append(out, '>'), index+5
					continue
				case "0026":
					out, index = append(out, '&'), index+5
					continue
				}
			}
			if index+1 < len(value) {
				out = append(out, c, value[index+1])
				index++
			} else {
				out = append(out, c)
			}
		default:
			out = append(out, c)
		}
	}
	return out
}

// policyDecisionEnvelope is PolicyDecisionRequest without its request, which
// EncodePolicyDecisionRequest writes itself: encoding/json compacts whatever
// a MarshalJSON returns, so the client's bytes cannot pass through it intact.
type policyDecisionEnvelope struct {
	SchemaVersion string                           `json:"schema_version"`
	Package       PolicyPackageRef                 `json:"package"`
	EpisodeIDHash string                           `json:"episode_id_hash"`
	ContextEpoch  string                           `json:"context_epoch"`
	RequestFormat string                           `json:"request_format"`
	Request       PolicyClientRequest              `json:"-"`
	Attribution   []PolicyAttribution              `json:"attribution"`
	Selection     PolicySelection                  `json:"selection"`
	Evaluation    *PolicyEvaluation                `json:"evaluation"`
	Shadow        []PolicyPackageRef               `json:"shadow"`
	EpisodeMode   string                           `json:"episode_mode,omitempty"`
	SessionScope  string                           `json:"session_scope,omitempty"`
	RoutingPrices *PolicyRoutingPrices             `json:"routing_prices,omitempty"`
	CacheContext  *cachecontext.PolicyCacheContext `json:"cache_context,omitempty"`
	// ResponseFields mirrors PolicyDecisionRequest.ResponseFields.
	ResponseFields []string `json:"response_fields,omitempty"`
	// Hybrid routing v2 (pathfinder #5904, arc_policy_contract
	// DecisionRequest), each omitted when absent, so a request without them
	// is byte-identical to one from before: the public routing.policy as
	// sent, the executor's event, its admitted per-action capacity, the
	// turn key its decision and draw derive from, and a re-consult's reason.
	// Any of them (or selection.last_served_action_id) asks for
	// decision.receipt.
	Policy    *PolicyMember          `json:"policy,omitempty"`
	Event     *PolicyExecutorEvent   `json:"event,omitempty"`
	Capacity  []PolicyActionCapacity `json:"capacity,omitempty"`
	TurnKey   string                 `json:"turn_key,omitempty"`
	Reconsult *string                `json:"reconsult,omitempty"`
	// Signals names the caller-facing content signals the response's
	// signals block answers (pathfinder #5943, the public routing.signals
	// as sent). Omitted when absent, so a request without it is
	// byte-identical to one from before. The names are the service's to
	// admit or refuse; they change no decision.
	Signals []string `json:"signals,omitempty"`
	Stage   *bool    `json:"stage,omitempty"`
	// TurnDelta is written after the request, its messages byte for byte.
	TurnDelta *PolicyTurnDelta `json:"-"`
	// ContextBytes is never sent.
	ContextBytes int64 `json:"-"`
}

// EncodePolicyDecisionRequest is the decide body: every field as json.Marshal
// writes it, without HTML escaping, and the request carrying the client's
// bytes unchanged.
func EncodePolicyDecisionRequest(request PolicyDecisionRequest) ([]byte, error) {
	if len(request.Capacity) == 0 {
		request.Capacity = nil
	}
	envelope, err := MarshalUnescaped(policyDecisionEnvelope(request))
	if err != nil {
		return nil, err
	}
	client, err := request.Request.MarshalJSON()
	if err != nil {
		return nil, err
	}
	body := make([]byte, 0, len(envelope)+len(client)+16)
	body = append(body, envelope[:len(envelope)-1]...)
	body = append(body, `,"request":`...)
	body = append(body, client...)
	if delta := request.TurnDelta; delta != nil {
		var buffer bytes.Buffer
		digest, err := MarshalUnescaped(delta.BasePrefixDigest)
		if err != nil {
			return nil, err
		}
		buffer.WriteString(`,"turn_delta":{"base_prefix_digest":`)
		buffer.Write(digest)
		buffer.WriteString(`,"messages":`)
		if err := writeRawJSONArray(&buffer, delta.Messages); err != nil {
			return nil, err
		}
		buffer.WriteByte('}')
		body = append(body, buffer.Bytes()...)
	}
	return append(body, '}'), nil
}

// writeRawJSONArray writes items as one JSON array, each byte for byte.
func writeRawJSONArray(buffer *bytes.Buffer, items []json.RawMessage) error {
	buffer.WriteByte('[')
	for index, item := range items {
		if index > 0 {
			buffer.WriteByte(',')
		}
		if len(item) == 0 {
			return errors.New("a forwarded message is empty")
		}
		if err := writeRawJSON(buffer, item); err != nil {
			return err
		}
	}
	buffer.WriteByte(']')
	return nil
}

// UnmarshalJSON reads either shape strictly: a request with input carries
// only input, instructions and (optionally) tools.
func (request *PolicyClientRequest) UnmarshalJSON(data []byte) error {
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(data, &keys); err != nil {
		return err
	}
	_, hasMessages := keys["messages"]
	_, hasInput := keys["input"]
	if !hasMessages && !hasInput {
		// A delta decide's shell: Responses' carries instructions.
		if _, responses := keys["instructions"]; responses {
			var wire struct {
				Instructions *string         `json:"instructions"`
				Tools        json.RawMessage `json:"tools,omitempty"`
			}
			if err := decodeStrict(data, &wire); err != nil {
				return err
			}
			*request = PolicyClientRequest{Shell: PolicyShellInput, Instructions: wire.Instructions, Tools: wire.Tools}
			return nil
		}
		var wire struct {
			System json.RawMessage `json:"system"`
			Tools  json.RawMessage `json:"tools"`
		}
		if err := decodeStrict(data, &wire); err != nil {
			return err
		}
		*request = PolicyClientRequest{Shell: PolicyShellMessages, System: wire.System, Tools: wire.Tools}
		return nil
	}
	if hasInput {
		var wire policyResponsesRequestWire
		if err := decodeStrict(data, &wire); err != nil {
			return err
		}
		*request = PolicyClientRequest{Input: wire.Input, Instructions: wire.Instructions, Tools: wire.Tools}
		return nil
	}
	var wire policyChatRequestWire
	if err := decodeStrict(data, &wire); err != nil {
		return err
	}
	*request = PolicyClientRequest{System: wire.System, Tools: wire.Tools, Messages: wire.Messages}
	return nil
}

type PolicyDecisionRequest struct {
	SchemaVersion string              `json:"schema_version"`
	Package       PolicyPackageRef    `json:"package"`
	EpisodeIDHash string              `json:"episode_id_hash"`
	ContextEpoch  string              `json:"context_epoch"`
	RequestFormat string              `json:"request_format"`
	Request       PolicyClientRequest `json:"request"`
	Attribution   []PolicyAttribution `json:"attribution"`
	Selection     PolicySelection     `json:"selection"`
	Evaluation    *PolicyEvaluation   `json:"evaluation"`
	Shadow        []PolicyPackageRef  `json:"shadow"`
	// EpisodeMode is "relaxed" for a relaxed cell: the service takes no lock
	// and keeps no session, so concurrent calls on one episode are all
	// served. Strict is the field's absence, the form every caller sent
	// before it existed (pathfinder#3068).
	EpisodeMode string `json:"episode_mode,omitempty"`
	// SessionScope is "lookup" on a POST /v1/routes lookup that appends to
	// its conversation's lookup encoder session (PolicySessionScopeLookup):
	// strict, with no recorded turn, no held arm read and the busy lock on
	// the lookup scope alone. Sent only to a service that advertises
	// PolicyCapabilityLookupSessions; omitted otherwise, so every other
	// request is byte-identical to one from before it.
	SessionScope string `json:"session_scope,omitempty"`
	// RoutingPrices are live per-model rates from the routing price feed.
	// Absent, the service scores with the package's prices; it is omitted
	// rather than null so a request without it is byte-identical to one
	// from before live prices.
	RoutingPrices *PolicyRoutingPrices `json:"routing_prices,omitempty"`
	// CacheContext is each recently served action's last call and its
	// prompt cache (cachecontext.BuildPolicyCacheContext); nil omits it.
	CacheContext *cachecontext.PolicyCacheContext `json:"cache_context,omitempty"`
	// ResponseFields names the opt-in per-action response blocks
	// (price_per_mtok, thinking; Decisions API v2). Omitted when none are
	// configured, so the request is v1's.
	ResponseFields []string `json:"response_fields,omitempty"`
	// Hybrid routing v2 (pathfinder #5904, arc_policy_contract
	// DecisionRequest), each omitted when absent, so a request without them
	// is byte-identical to one from before: the public routing.policy as
	// sent, the executor's event, its admitted per-action capacity, the
	// turn key its decision and draw derive from, and a re-consult's reason.
	// Any of them (or selection.last_served_action_id) asks for
	// decision.receipt.
	Policy    *PolicyMember          `json:"policy,omitempty"`
	Event     *PolicyExecutorEvent   `json:"event,omitempty"`
	Capacity  []PolicyActionCapacity `json:"capacity,omitempty"`
	TurnKey   string                 `json:"turn_key,omitempty"`
	Reconsult *string                `json:"reconsult,omitempty"`
	// Signals names the caller-facing content signals the response's
	// signals block answers (pathfinder #5943, the public routing.signals
	// as sent). Omitted when absent, so a request without it is
	// byte-identical to one from before. The names are the service's to
	// admit or refuse; they change no decision.
	Signals []string `json:"signals,omitempty"`
	// Stage keeps this strict main turn staged for an off-path append and a
	// delta decide (ADR 0155, pathfinder arc_serving_contract.md, "Staged
	// turns"). Omitted unless the cell sends deltas (decide_mode delta).
	Stage *bool `json:"stage,omitempty"`
	// TurnDelta replaces the conversation with the messages after a staged
	// turn; Request is then the shell only (Shell). Omitted otherwise.
	TurnDelta *PolicyTurnDelta `json:"turn_delta,omitempty"`
	// ContextBytes is the size of the episode's full context, the client
	// request in full (PolicyClientRequest.ContextBytes), which a delta
	// decide's body does not carry. Never sent: the stall watch scales a
	// decide's first-byte bound on it (policy_stall.go). Zero: the body's.
	ContextBytes int64 `json:"-"`
}

// PolicyMember is the decide request's policy: the public routing.policy as
// sent (a preset and overrides), nulls omitted.
type PolicyMember struct {
	Preset    string                `json:"preset"`
	Overrides *PolicyMemberOverride `json:"overrides,omitempty"`
}

type PolicyMemberOverride struct {
	Schedule  *PolicyMemberSchedule  `json:"schedule,omitempty"`
	Selection *PolicyMemberSelection `json:"selection,omitempty"`
}

// PolicyMemberSelection is prefer-local's thresholds; an omitted one keeps
// the preset's.
type PolicyMemberSelection struct {
	MinPPass      *float64 `json:"min_p_pass,omitempty"`
	MaxRestTokens *int     `json:"max_rest_tokens,omitempty"`
}

// PolicyMemberSchedule is, per dimension, the switch-point classes; an
// omitted dimension keeps the preset's.
type PolicyMemberSchedule struct {
	// Pointers, so an explicitly empty set (no switch points) is sent as []
	// and only an omitted dimension is left out.
	Model    *[]string `json:"model,omitempty"`
	Thinking *[]string `json:"thinking,omitempty"`
}

// PolicyExecutorEvent is the executor's event for this turn.
type PolicyExecutorEvent struct {
	Kind       *string                   `json:"kind"`
	Basis      string                    `json:"basis"`
	Compaction *PolicyExecutorCompaction `json:"compaction"`
}

type PolicyExecutorCompaction struct {
	SummaryMessage *int `json:"summary_message"`
	RetainedFrom   *int `json:"retained_from"`
	New            bool `json:"new"`
}

// PolicyActionCapacity is one action's admitted capacity verdict: fits null
// is unknown, false excludes it with its reason.
type PolicyActionCapacity struct {
	ActionID  string  `json:"action_id"`
	Placement string  `json:"placement"`
	Fits      *bool   `json:"fits"`
	Reason    *string `json:"reason"`
}

// PolicyAppendRequest is the off-path append (POST
// /v1/rayline/arc/policy/append): a strict episode's staged turn extended by
// that turn's assistant output. Attribution is the whole ledger over the
// extended conversation, authoritative for what served each assistant
// message.
type PolicyAppendRequest struct {
	SchemaVersion string              `json:"schema_version"`
	Package       PolicyPackageRef    `json:"package"`
	EpisodeIDHash string              `json:"episode_id_hash"`
	ContextEpoch  string              `json:"context_epoch"`
	Messages      []json.RawMessage   `json:"messages"`
	Attribution   []PolicyAttribution `json:"attribution"`
	Profile       *string             `json:"profile,omitempty"`
}

// EncodePolicyAppendRequest is the append body, its messages byte for byte.
func EncodePolicyAppendRequest(request PolicyAppendRequest) ([]byte, error) {
	if len(request.Messages) == 0 {
		return nil, errors.New("an append carries the turn's assistant output")
	}
	envelope := struct {
		SchemaVersion string              `json:"schema_version"`
		Package       PolicyPackageRef    `json:"package"`
		EpisodeIDHash string              `json:"episode_id_hash"`
		ContextEpoch  string              `json:"context_epoch"`
		Attribution   []PolicyAttribution `json:"attribution"`
		Profile       *string             `json:"profile,omitempty"`
	}{request.SchemaVersion, request.Package, request.EpisodeIDHash, request.ContextEpoch, request.Attribution, request.Profile}
	encoded, err := MarshalUnescaped(envelope)
	if err != nil {
		return nil, err
	}
	var buffer bytes.Buffer
	buffer.Write(encoded[:len(encoded)-1])
	buffer.WriteString(`,"messages":`)
	if err := writeRawJSONArray(&buffer, request.Messages); err != nil {
		return nil, err
	}
	buffer.WriteByte('}')
	return buffer.Bytes(), nil
}

// PolicyReleaseRequest asks the service to drop everything it holds for one
// episode (POST /v1/rayline/arc/policy/release): its staged turn, parked
// tokens, encoder session and tokenizer memo. It carries no conversation
// content, only the package and the episode hash. A private turn sends it
// after its decide, so the service holds its content for that call only.
type PolicyReleaseRequest struct {
	SchemaVersion string           `json:"schema_version"`
	Package       PolicyPackageRef `json:"package"`
	EpisodeIDHash string           `json:"episode_id_hash"`
}

// PolicyAppendResponse is the append's reply. Hold, the service's fallback
// lease for the next turn, is kept opaque and never read: VSR decides every
// turn (ADR 0155's amendment parks the lease).
type PolicyAppendResponse struct {
	SchemaVersion string           `json:"schema_version"`
	Package       PolicyPackageRef `json:"package"`
	// PrefixDigest is the staged turn's digest after the append: the next
	// delta decide's base_prefix_digest. VSR echoes it, never computes it.
	PrefixDigest string `json:"prefix_digest"`
	// Messages is the staged turn's message (item) count after the append:
	// where the next delta's messages start.
	Messages     int             `json:"messages"`
	Encoding     PolicyEncoding  `json:"encoding"`
	Hold         json.RawMessage `json:"hold,omitempty"`
	TimingMillis PolicyTiming    `json:"timing_ms"`
}

// DecodePolicyAppendResponse refuses unknown fields, another schema and a
// malformed prefix digest or count.
func DecodePolicyAppendResponse(body []byte) (*PolicyAppendResponse, error) {
	var response PolicyAppendResponse
	if err := decodeStrict(body, &response); err != nil {
		return nil, err
	}
	if response.SchemaVersion != PolicyAppendResponseSchema {
		return nil, fmt.Errorf("policy append schema %q", response.SchemaVersion)
	}
	if !policySHA256Hex.MatchString(response.PrefixDigest) || response.Messages < 1 {
		return nil, errors.New("policy append reply is malformed")
	}
	return &response, nil
}

// PolicyEpisodeModeRelaxed is the decide request's episode_mode for a relaxed
// cell.
const PolicyEpisodeModeRelaxed = "relaxed"

// PolicySessionScopeLookup is the decide request's session_scope for a lookup
// that keeps a warm encoder session per conversation and commits nothing.
const PolicySessionScopeLookup = "lookup"

// PolicySessionScopeField is the decide request's member a refusal names in
// detail.field when it refuses session_scope.
const PolicySessionScopeField = "session_scope"

// PolicyPredictedUsage is an action's predicted tokens per billed leg from
// the stage-two usage head (pathfinder#5443). A leg the head has no fit
// support for is null, which stays nil here, never 0; the whole object is
// null when every leg is unknown or the recipe has no usage head.
type PolicyPredictedUsage struct {
	UncachedInput *float64 `json:"uncached_input"`
	CacheRead     *float64 `json:"cache_read"`
	CacheWrite    *float64 `json:"cache_write"`
	Output        *float64 `json:"output"`
}

type PolicyActionScore struct {
	ActionID         string                `json:"action_id"`
	Available        bool                  `json:"available"`
	Supported        bool                  `json:"supported"`
	Selected         bool                  `json:"selected"`
	Score            float64               `json:"score"`
	PredictedQuality *float64              `json:"predicted_quality"`
	PredictedUsage   *PolicyPredictedUsage `json:"predicted_usage"`
	PredictedCostUSD *float64              `json:"predicted_cost_usd"`
	// PricePerMtok and Thinking are present only when the request named them
	// in response_fields (Decisions API v2, pathfinder#5443).
	PricePerMtok *PolicyPricePerMtok   `json:"price_per_mtok,omitempty"`
	Thinking     *PolicyActionThinking `json:"thinking,omitempty"`
}

// PolicyResolvedOperatingPoint is the operating point the decision was taken
// at. CostWeight is the request's own where it sent one (Decisions API v2),
// else the recipe's; a null stays nil, so a missing echo is never read as 0.
type PolicyResolvedOperatingPoint struct {
	Name       string   `json:"name"`
	PointID    string   `json:"point_id"`
	CostWeight *float64 `json:"cost_weight"`
}

type PolicyDecision struct {
	SelectedActionID string                       `json:"selected_action_id"`
	SelectedArmID    string                       `json:"selected_arm_id"`
	Reason           string                       `json:"reason"`
	OperatingPoint   PolicyResolvedOperatingPoint `json:"operating_point"`
	// TierPicks is present only when the request sent selection.tier_points
	// (Decisions API v2, pathfinder#5443), keyed by tier point name.
	TierPicks map[string]PolicyTierPick `json:"tier_picks,omitempty"`
	// Predictions is present only when the request named response_fields:
	// predictions (pathfinder#5717).
	Predictions *PolicyDecisionPredictions `json:"predictions,omitempty"`
	// StageOne is present only when the request sent selection.exploration
	// with tau > 0 (pathfinder#5436); the service omits it, never nulls it.
	StageOne *PolicyDecisionStageOne `json:"stage_one,omitempty"`
	// CacheTrace is decision.cache_trace (pathfinder #5875,
	// arc_policy_contract.DecisionCacheTrace), answered to response_fields
	// ["cache_trace"]: how the decision priced cache warmth per Stage-1
	// candidate. VSR copies it into the routing.execution echo.
	CacheTrace *PolicyCacheTrace `json:"cache_trace,omitempty"`
	// Receipt is how this decide was taken (hybrid routing v2,
	// arc_policy_contract.DecisionReceipt), present exactly when the request
	// carried a v2 member; every result of the decide shares it.
	Receipt *PolicyDecisionReceipt `json:"receipt,omitempty"`
}

// PolicyDecisionReceipt is decision.receipt. VSR copies it onto each public
// result with that result's action and control, never recomputed.
type PolicyDecisionReceipt struct {
	Policy          *string                 `json:"policy"`
	DecidedBy       PolicyReceiptDecidedBy  `json:"decided_by"`
	Eligible        PolicyReceiptEligible   `json:"eligible"`
	HeldFrom        *string                 `json:"held_from"`
	Excluded        []PolicyReceiptExcluded `json:"excluded"`
	CapacityUnknown []string                `json:"capacity_unknown"`
	Basis           *string                 `json:"basis"`
	// Selection is a prefer-local model decision's comparison (pathfinder
	// #5913), kept as the service wrote it; absent otherwise.
	Selection json.RawMessage `json:"selection,omitempty"`
}

type PolicyReceiptDecidedBy struct {
	Model    *string `json:"model"`
	Thinking string  `json:"thinking"`
}

type PolicyReceiptEligible struct {
	Model    *string `json:"model"`
	Thinking *string `json:"thinking"`
}

type PolicyReceiptExcluded struct {
	ActionID string `json:"action_id"`
	Reason   string `json:"reason"`
}

// PolicyCacheTrace is decision.cache_trace: the boundary, the effective
// user_turn_cache and where it came from, and one row per Stage-1
// candidate (empty off a user message).
type PolicyCacheTrace struct {
	Boundary      *string                     `json:"boundary"`
	UserTurnCache *string                     `json:"user_turn_cache"`
	Source        *string                     `json:"source"`
	Candidates    []PolicyCacheTraceCandidate `json:"candidates"`
}

// PolicyCacheTraceCandidate is one candidate's cache pricing: its package
// actions, whether its model is held, the warmth basis and probability, the
// evidence entry that priced it (null when none did), and the prefix count.
type PolicyCacheTraceCandidate struct {
	Model  string  `json:"model"`
	Effort *string `json:"effort"`
	Held   bool    `json:"held"`
	// Offered: some arm of this candidate was available to this request
	// (after the cell's allow-list and exclusive).
	Offered          bool     `json:"offered"`
	ActionIDs        []string `json:"action_ids"`
	Basis            *string  `json:"basis"`
	PWarm            *float64 `json:"p_warm"`
	EvidenceActionID *string  `json:"evidence_action_id"`
	PrefixTokens     *int     `json:"prefix_tokens"`
	PrefixBasis      *string  `json:"prefix_basis"`
}

type PolicyScoredPackage struct {
	Package             PolicyPackageRef    `json:"package"`
	PolicyID            string              `json:"policy_id"`
	Decision            PolicyDecision      `json:"decision"`
	Actions             []PolicyActionScore `json:"actions"`
	PackageVerification PolicyVerification  `json:"package_verification,omitempty"`
}

// Package verification, as a policy service reports it (pathfinder#3120,
// #3138): "verified" when the package's goldens reproduced on the replica at
// load, "unverified" when it carries none. A service that predates
// verification omits the field, which means unknown.
type PolicyVerification string

const (
	PolicyPackageVerified   PolicyVerification = "verified"
	PolicyPackageUnverified PolicyVerification = "unverified"
)

// UnmarshalJSON admits only the contract's two values. Omission stays the
// empty value (unknown); an explicit null or any other value is malformed.
func (verification *PolicyVerification) UnmarshalJSON(data []byte) error {
	var value string
	if string(data) == "null" || json.Unmarshal(data, &value) != nil {
		return fmt.Errorf("policy package verification %s", data)
	}
	switch PolicyVerification(value) {
	case PolicyPackageVerified, PolicyPackageUnverified:
		*verification = PolicyVerification(value)
		return nil
	default:
		return fmt.Errorf("policy package verification %q", value)
	}
}

type PolicyShadowFailure struct {
	Package PolicyPackageRef `json:"package"`
	Error   string           `json:"error"`
}

// PolicyShadowResult is one shadow package: scored, or failed with a code.
type PolicyShadowResult struct {
	Scored  *PolicyScoredPackage
	Failure *PolicyShadowFailure
}

func (result *PolicyShadowResult) UnmarshalJSON(data []byte) error {
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(data, &keys); err != nil {
		return err
	}
	if _, failed := keys["error"]; failed {
		result.Failure = &PolicyShadowFailure{}
		return decodeStrict(data, result.Failure)
	}
	result.Scored = &PolicyScoredPackage{}
	return decodeStrict(data, result.Scored)
}

func (result PolicyShadowResult) MarshalJSON() ([]byte, error) {
	if result.Failure != nil {
		return json.Marshal(result.Failure)
	}
	return json.Marshal(result.Scored)
}

type PolicyEncoding struct {
	ProfileID        string `json:"profile_id"`
	TokenizationID   string `json:"tokenization_id"`
	RepresentationID string `json:"representation_id"`
	TokenCount       int    `json:"token_count"`
	SessionAction    string `json:"session_action"`
	// SessionRevision is null for a relaxed call, which advances no session.
	SessionRevision *int `json:"session_revision"`
	// ToolDefinitionsStatus is whether the encode included the request's
	// tool definitions: "present", "absent" or "unknown" (pathfinder#5751),
	// sent only when the request's response_fields asked for it; nil
	// otherwise.
	ToolDefinitionsStatus *string `json:"tool_definitions_status,omitempty"`
	// RetainedPrefixTokens and AppendedTokens split TokenCount into the
	// tokens the service's retained encoder session already held and the
	// tokens it encoded, sent only when the request's response_fields asked
	// for session_reuse and the encoder reported its reuse; nil otherwise.
	RetainedPrefixTokens *int   `json:"retained_prefix_tokens,omitempty"`
	AppendedTokens       *int   `json:"appended_tokens,omitempty"`
	EngineBuildID        string `json:"engine_build_id"`
}

type PolicyTiming struct {
	Encode *float64 `json:"encode"`
	Score  *float64 `json:"score"`
	Total  float64  `json:"total"`
}

type PolicyPricing struct {
	ScenarioID      string `json:"scenario_id"`
	PricingIdentity string `json:"pricing_identity"`
}

type PolicyDecisionResponse struct {
	// HTTPTiming is the client's httptrace of the exchange that returned
	// this response, set by PolicyServiceClient.Decide; never on the wire.
	HTTPTiming               *PolicyHTTPTiming    `json:"-"`
	Package                  PolicyPackageRef     `json:"package"`
	PolicyID                 string               `json:"policy_id"`
	Decision                 PolicyDecision       `json:"decision"`
	Actions                  []PolicyActionScore  `json:"actions"`
	SchemaVersion            string               `json:"schema_version"`
	Pricing                  PolicyPricing        `json:"pricing"`
	Encoding                 PolicyEncoding       `json:"encoding"`
	TimingMillis             PolicyTiming         `json:"timing_ms"`
	Shadow                   []PolicyShadowResult `json:"shadow"`
	QualityParityEstablished bool                 `json:"quality_parity_established"`
	PackageVerification      PolicyVerification   `json:"package_verification,omitempty"`
	// RoutingPricesUsed echoes which prices scored the decision; the service
	// sends it exactly when the request carried routing_prices.
	RoutingPricesUsed *PolicyRoutingPricesUsed `json:"routing_prices_used,omitempty"`
	// Signals is the service's signals block, keyed by signal name, present
	// exactly when the request named signals. It is opaque here: the router
	// passes it to the caller as the service wrote it.
	Signals json.RawMessage `json:"signals,omitempty"`
}

type PolicyErrorResponse struct {
	Error  string         `json:"error"`
	Detail map[string]any `json:"detail"`
}

type PolicyInferencePackage struct {
	Name         string `json:"name"`
	SourceDigest string `json:"source_digest"`
}

type PolicyLoadedPackage struct {
	Alias         string `json:"alias"`
	PackageSHA256 string `json:"package_sha256"`
	PackageID     string `json:"package_id"`
	PolicyID      string `json:"policy_id"`
	ProfileID     string `json:"profile_id"`
	DecisionMode  string `json:"decision_mode"`
	State         string `json:"state"`
	// Verification is the package's verification; absent means unknown.
	Verification PolicyVerification `json:"verification,omitempty"`
	// FallbackActionID and FallbackModel are the package manifest's
	// decision.fallback_action_id and that action's model, stated as a pair
	// or not at all (pathfinder#3677). They are decoded so a listing that
	// states them still validates, and never read: no fallback model serves
	// a turn the policy did not decide.
	FallbackActionID string `json:"fallback_action_id,omitempty"`
	FallbackModel    string `json:"fallback_model,omitempty"`
	// AdjustableCostWeight is stated only on a listing asked for
	// detail=capabilities (pathfinder#5454): the cost weights this package's
	// model choice honours, or null when it declares none.
	AdjustableCostWeight PolicyAdjustableCostWeight `json:"adjustable_cost_weight,omitzero"`
}

// policySHA256Hex is a lowercase sha256 hex digest.
var policySHA256Hex = regexp.MustCompile(`^[0-9a-f]{64}$`)

// checkFallback refuses half a fallback pair, an explicit null, an action id
// that is not a sha256 hex digest, and an empty model.
func (loaded *PolicyLoadedPackage) checkFallback(raw map[string]json.RawMessage) error {
	for _, name := range []string{"fallback_action_id", "fallback_model"} {
		if value, present := raw[name]; present && string(value) == "null" {
			return fmt.Errorf("policy packages %s is null", name)
		}
	}
	_, hasAction := raw["fallback_action_id"]
	_, hasModel := raw["fallback_model"]
	if hasAction != hasModel {
		return fmt.Errorf("policy packages fallback_action_id and fallback_model must be stated together")
	}
	if !hasAction {
		return nil
	}
	if !policySHA256Hex.MatchString(loaded.FallbackActionID) {
		return fmt.Errorf("policy packages fallback_action_id %q is not a sha256 hex digest", loaded.FallbackActionID)
	}
	if loaded.FallbackModel == "" {
		return fmt.Errorf("policy packages fallback_model is empty")
	}
	return nil
}

type PolicyPackagesResponse struct {
	SchemaVersion    string                 `json:"schema_version"`
	EngineBuildID    string                 `json:"engine_build_id"`
	InferencePackage PolicyInferencePackage `json:"inference_package"`
	Packages         []PolicyLoadedPackage  `json:"packages"`
	// Capabilities is stated only on a listing asked for
	// detail=capabilities (pathfinder#5454); absent means none.
	Capabilities []string `json:"capabilities,omitzero"`
}

// PolicyCatalogAction is one dispatchable action: model, native effort,
// budget and steering bytes. VSR binds it to a worker; TrainedArmIDs are
// opaque to VSR.
type PolicyCatalogAction struct {
	ActionID           string   `json:"action_id"`
	Model              string   `json:"model"`
	Effort             *string  `json:"effort"`
	ReasoningMaxTokens *int     `json:"reasoning_max_tokens"`
	Level              *string  `json:"level"`
	SteeringSuffix     string   `json:"steering_suffix"`
	TrainedArmIDs      []string `json:"trained_arm_ids"`
}

// PolicyPackageManifest is a v4 manifest.
type PolicyPackageManifest struct {
	PolicyPackageCommon
	Actions []PolicyCatalogAction `json:"actions"`
}

// PolicyCatalogActionV5 is one v5 action: a model and a thinking control
// (ADR 0109). Control keeps the manifest's bytes, so its control_id is
// recomputed over exactly what the package names; ActionID and TrainedArmIDs
// are opaque to VSR.
type PolicyCatalogActionV5 struct {
	ActionID      string          `json:"action_id"`
	Model         string          `json:"model"`
	Control       json.RawMessage `json:"control"`
	ControlID     string          `json:"control_id"`
	Level         *string         `json:"level"`
	TrainedArmIDs []string        `json:"trained_arm_ids"`
}

// PolicyPackageManifestV5 is a v5 manifest. ThinkingControlsSHA256 names the
// compiled registry the actions were resolved from; it is informational.
type PolicyPackageManifestV5 struct {
	PolicyPackageCommon
	ThinkingControlsSHA256 string                  `json:"thinking_controls_sha256"`
	Actions                []PolicyCatalogActionV5 `json:"actions"`
}

// The encoding profile's optional members and the one value each may state;
// absent selects the recorded-form projection and keeps harness injections.
const (
	PolicyConversationCanonicalV1          = "canonical_v1"
	PolicyHarnessInjectionsStripClaudeCode = "strip_claude_code_2_1_v1"
	// PolicyRopeYarnF4 is Qwen's static YaRN, factor 4 over 262,144 trained
	// positions, served to 1,010,000 tokens (pathfinder#3514); absent is the
	// encoder checkpoint's own RoPE.
	PolicyRopeYarnF4 = "yarn-f4"
	// PolicyHarnessShellInclude keeps the harness shell in the encoder input;
	// absent excludes it. PolicyHarnessShellIncludeV2 keeps it under tool
	// rule v2 (pathfinder#3653: nameless built-ins become allowlisted type
	// markers, namespaces stay nested). Both are opaque to VSR; the policy
	// service applies the projection.
	PolicyHarnessShellInclude   = "include"
	PolicyHarnessShellIncludeV2 = "include_v2"
	// PolicyEnvironmentScrubV1 and PolicyEnvironmentScrubV2 scrub harness
	// environment text from the encoder input; absent keeps it.
	PolicyEnvironmentScrubV1 = "scrub_v1"
	PolicyEnvironmentScrubV2 = "scrub_v2"
)

// policyLayer is encoding_profile.layer: final (the full encoder) or
// block_<k-1> for an encoder truncated to its first k layers.
var policyLayer = regexp.MustCompile(`^(final|block_[0-9]+)$`)

// PolicySerializerV1 is the text profile's serializer, the one v4 and v5
// packages name.
const PolicySerializerV1 = "arc-role-blocks-v1"

// checkConversation checks a v4 or v5 profile: a text profile, so its
// serializer is v1 and it holds none of v6's image members, and every
// optional member names a value the contract defines.
func (common *PolicyPackageCommon) checkConversation() error {
	profile := common.EncodingProfile
	if profile.Serializer != PolicySerializerV1 {
		return fmt.Errorf("policy package encoding_profile.serializer %q is not a text profile's", profile.Serializer)
	}
	for name, raw := range map[string]json.RawMessage{
		"modalities": profile.Modalities, "image_processor": profile.ImageProcessor,
		"positions": profile.Positions, "vision": profile.Vision,
	} {
		if raw != nil {
			return fmt.Errorf("policy package encoding_profile.%s belongs to a v6 (image) profile", name)
		}
	}
	return common.checkProfileMembers(PolicyConversationCanonicalV1)
}

// checkProfileMembers checks the optional members every profile shares;
// conversation, when present, must be the one value the schema allows.
func (common *PolicyPackageCommon) checkProfileMembers(conversation string) error {
	profile := common.EncodingProfile
	for name, member := range map[string]struct {
		raw     json.RawMessage
		allowed []string
	}{
		"conversation":       {profile.Conversation, []string{conversation}},
		"harness_injections": {profile.HarnessInjections, []string{PolicyHarnessInjectionsStripClaudeCode}},
		"rope":               {profile.Rope, []string{PolicyRopeYarnF4}},
		"harness_shell":      {profile.HarnessShell, []string{PolicyHarnessShellInclude, PolicyHarnessShellIncludeV2}},
		"environment":        {profile.Environment, []string{PolicyEnvironmentScrubV1, PolicyEnvironmentScrubV2}},
	} {
		if member.raw == nil {
			continue
		}
		var value string
		if err := json.Unmarshal(member.raw, &value); err != nil || !slices.Contains(member.allowed, value) {
			return fmt.Errorf("policy package encoding_profile.%s %s is not one the contract defines", name, member.raw)
		}
	}
	if profile.Layer != nil {
		var layer string
		if err := json.Unmarshal(profile.Layer, &layer); err != nil || !policyLayer.MatchString(layer) {
			return fmt.Errorf("policy package encoding_profile.layer %s is not one the contract defines", profile.Layer)
		}
	}
	return nil
}

// checkLivePrices allows live_prices_affect_decisions only on a factored
// package, in every manifest version: only a factored package ranks
// price-free heads against priced usage, so only one can score the
// request's routing_prices (Pathfinder's contract does the same).
func (common *PolicyPackageCommon) checkLivePrices() error {
	if common.Pricing.LivePricesAffectDecisions && common.Decision.Mode != policyDecisionModeFactored {
		return fmt.Errorf("policy package live_prices_affect_decisions on a %q package", common.Decision.Mode)
	}
	return nil
}

// PolicyPackageCommon is every manifest section v4 and v5 share; v5 differs
// only in its actions and thinking_controls_sha256.
type PolicyPackageCommon struct {
	SchemaVersion string `json:"schema_version"`
	PackageID     string `json:"package_id"`
	ServingPolicy struct {
		SchemaVersion string            `json:"schema_version"`
		PolicyID      string            `json:"policy_id"`
		Files         map[string]string `json:"files"`
	} `json:"serving_policy"`
	Head *struct {
		File              string   `json:"file"`
		SHA256            string   `json:"sha256"`
		Format            string   `json:"format"`
		TorchVersion      string   `json:"torch_version"`
		DynamicDimensions []string `json:"dynamic_dimensions"`
	} `json:"head"`
	EncodingProfile struct {
		Serializer      string `json:"serializer"`
		Projection      string `json:"projection"`
		ToolDefinitions string `json:"tool_definitions"`
		// Conversation and HarnessInjections name how the policy service
		// encodes the request: conversation absent is the recorded-form
		// transcript projection and canonical_v1 the bundle recipe's
		// canonical projection; harness_injections absent keeps harness
		// injections and strip_claude_code_2_1_v1 strips Claude Code's. The
		// service applies them; VSR only requires values the contract
		// defines.
		// Raw, so an explicit null is told apart from an omitted member.
		Conversation      json.RawMessage `json:"conversation,omitempty"`
		HarnessInjections json.RawMessage `json:"harness_injections,omitempty"`
		// Rope names the encoder's RoPE variant: absent is the
		// checkpoint's own, yarn-f4 the YaRN extension. It changes every
		// readout, so the profile states it; the service checks its engine
		// serves it, and VSR only requires a value the contract defines.
		Rope json.RawMessage `json:"rope,omitempty"`
		// Layer is the readout layer: absent or final is the full
		// encoder, block_<k-1> one truncated to its first k layers (every
		// depth-12 package states block_11).
		Layer json.RawMessage `json:"layer,omitempty"`
		// HarnessShell and Environment name the encoder input projection:
		// absent excludes the harness shell and keeps environment text;
		// include/include_v2 and scrub_v1/scrub_v2 are the alternatives the service
		// applies. Absent at their defaults, as pathfinder omits them.
		HarnessShell json.RawMessage `json:"harness_shell,omitempty"`
		Environment  json.RawMessage `json:"environment,omitempty"`
		// Modalities, ImageProcessor, Positions and Vision are the members
		// of a v6 image-reading profile (canonical_v2, ADR 0122); a v4 or v5
		// profile refuses them, and v6 decodes each strictly
		// (checkImageProfile).
		Modalities      json.RawMessage `json:"modalities,omitempty"`
		ImageProcessor  json.RawMessage `json:"image_processor,omitempty"`
		Positions       json.RawMessage `json:"positions,omitempty"`
		Vision          json.RawMessage `json:"vision,omitempty"`
		EncoderModel    string          `json:"encoder_model"`
		EncoderRevision string          `json:"encoder_revision"`
		DType           string          `json:"dtype"`
		MaxTokens       int             `json:"max_tokens"`
		Readout         string          `json:"readout"`
		Dimension       int             `json:"dimension"`
	} `json:"encoding_profile"`
	InferencePackage PolicyInferencePackage `json:"inference_package"`
	Decision         struct {
		Mode               string               `json:"mode"`
		Selection          string               `json:"selection"`
		Horizon            string               `json:"horizon"`
		CostWeight         float64              `json:"cost_weight"`
		FallbackActionID   string               `json:"fallback_action_id"`
		ReferenceActionIDs map[string]string    `json:"reference_action_ids"`
		OperatingBounds    map[string][]float64 `json:"operating_bounds"`
		ModelSchedule      *string              `json:"model_schedule"`
	} `json:"decision"`
	Pricing struct {
		ScenarioID      string `json:"scenario_id"`
		PricingIdentity string `json:"pricing_identity"`
		// LivePricesAffectDecisions is the package's capability to score
		// the request's routing_prices; live rates reach a decision only
		// through the request. Either value is accepted: the router sends
		// the same request, and the service's echo says what it used.
		LivePricesAffectDecisions bool `json:"live_prices_affect_decisions"`
	} `json:"pricing"`
	Calibration json.RawMessage `json:"calibration"`
	Goldens     *struct {
		File                    string  `json:"file"`
		SHA256                  string  `json:"sha256"`
		Cases                   int     `json:"cases"`
		RequiredSelectionParity float64 `json:"required_selection_parity"`
		ScoreTolerance          float64 `json:"score_tolerance"`
	} `json:"goldens"`
	Provenance struct {
		RegistryID string `json:"registry_id"`
		HFRepo     string `json:"hf_repo"`
		HFPath     string `json:"hf_path"`
		HFRevision string `json:"hf_revision"`
		DatasetID  string `json:"dataset_id"`
		Fold       *int   `json:"fold"`
	} `json:"provenance"`
	// StageOne is a two-stage package's stage-one part (pathfinder
	// StageOnePart: the selector, its boundaries, offered models and proxy
	// arms). The policy service owns it and applies it; VSR only carries it,
	// so it stays raw and opaque. Absent is a single-stage package; when
	// present it must be a JSON object (checkStageOne).
	StageOne json.RawMessage `json:"stage_one,omitempty"`
}

// checkStageOne refuses a stated stage_one that is not a JSON object: an
// explicit null or any other JSON value is malformed, never "single-stage"
// (that is omission).
func (common *PolicyPackageCommon) checkStageOne() error {
	if common.StageOne == nil {
		return nil
	}
	var part map[string]json.RawMessage
	if string(common.StageOne) == "null" || json.Unmarshal(common.StageOne, &part) != nil {
		return fmt.Errorf("policy package stage_one %s is not an object", common.StageOne)
	}
	return nil
}

// DecodePolicyDecisionResponse refuses unknown fields, trailing bytes, a
// different schema, and a primary or shadow result that does not mark exactly
// its nonempty decided action.
func DecodePolicyDecisionResponse(body []byte) (*PolicyDecisionResponse, error) {
	var response PolicyDecisionResponse
	if err := decodeStrict(body, &response); err != nil {
		return nil, err
	}
	if response.SchemaVersion != PolicyDecisionResponseSchema {
		return nil, fmt.Errorf("policy decision schema %q", response.SchemaVersion)
	}
	if err := requireOneSelected(response.Decision, response.Actions); err != nil {
		return nil, err
	}
	if err := response.RoutingPricesUsed.validate(); err != nil {
		return nil, err
	}
	if response.Signals != nil && !isJSONObject(response.Signals) {
		return nil, fmt.Errorf("policy decision signals is not an object")
	}
	for _, shadow := range response.Shadow {
		if shadow.Scored == nil {
			continue
		}
		if err := requireOneSelected(shadow.Scored.Decision, shadow.Scored.Actions); err != nil {
			return nil, fmt.Errorf("shadow %s: %w", shadow.Scored.Package.Alias, err)
		}
	}
	return &response, nil
}

func requireOneSelected(decision PolicyDecision, actions []PolicyActionScore) error {
	if decision.SelectedActionID == "" {
		return fmt.Errorf("policy decision names no action")
	}
	selected := 0
	for _, action := range actions {
		if action.Selected {
			selected++
			if action.ActionID != decision.SelectedActionID {
				return fmt.Errorf("selected action differs from the decision")
			}
		}
	}
	if selected != 1 {
		return fmt.Errorf("policy decision marks %d selected actions", selected)
	}
	return nil
}

// DecodePolicyPackagesResponse refuses unknown fields and another schema.
func DecodePolicyPackagesResponse(body []byte) (*PolicyPackagesResponse, error) {
	var response PolicyPackagesResponse
	if err := decodeStrict(body, &response); err != nil {
		return nil, err
	}
	if response.SchemaVersion != PolicyPackagesSchema {
		return nil, fmt.Errorf("policy packages schema %q", response.SchemaVersion)
	}
	// The members' presence, not their decoded values, tells a half pair or a
	// null from an absent pair.
	var raw struct {
		Packages []map[string]json.RawMessage `json:"packages"`
	}
	if err := json.Unmarshal(body, &raw); err != nil || len(raw.Packages) != len(response.Packages) {
		return nil, fmt.Errorf("policy packages listing is malformed")
	}
	for index := range response.Packages {
		if err := response.Packages[index].checkFallback(raw.Packages[index]); err != nil {
			return nil, err
		}
	}
	return &response, nil
}

// DecodePolicyPackageManifest refuses unknown fields and another schema.
func DecodePolicyPackageManifest(body []byte) (*PolicyPackageManifest, error) {
	var manifest PolicyPackageManifest
	if err := decodeStrict(body, &manifest); err != nil {
		return nil, err
	}
	if manifest.SchemaVersion != PolicyPackageSchema {
		return nil, fmt.Errorf("policy package schema %q", manifest.SchemaVersion)
	}
	if err := manifest.checkLivePrices(); err != nil {
		return nil, err
	}
	if err := manifest.checkConversation(); err != nil {
		return nil, err
	}
	if err := manifest.checkStageOne(); err != nil {
		return nil, err
	}
	return &manifest, nil
}

// DecodePolicyPackageManifestV5 refuses unknown fields, another schema, live
// prices, and an action whose control is not a thinking control, whose
// control_id does not recompute from it (ADR 0107 decision 8), or whose level
// is not its instruction's. Whether each control is in the loaded registry
// and admitted for its worker is the binding's check.
func DecodePolicyPackageManifestV5(body []byte) (*PolicyPackageManifestV5, error) {
	var manifest PolicyPackageManifestV5
	if err := decodeStrict(body, &manifest); err != nil {
		return nil, err
	}
	if manifest.SchemaVersion != PolicyPackageSchemaV5 {
		return nil, fmt.Errorf("policy package schema %q", manifest.SchemaVersion)
	}
	if err := manifest.checkLivePrices(); err != nil {
		return nil, err
	}
	if err := manifest.checkConversation(); err != nil {
		return nil, err
	}
	if err := manifest.checkStageOne(); err != nil {
		return nil, err
	}
	if err := manifest.checkControlActions(); err != nil {
		return nil, err
	}
	return &manifest, nil
}

// checkControlActions is v5's catalog check, which v6 shares: actions
// non-empty with unique ids, each naming a model and a thinking control whose
// control_id recomputes and whose level is its instruction's.
func (manifest *PolicyPackageManifestV5) checkControlActions() error {
	if len(manifest.Actions) == 0 {
		return fmt.Errorf("policy package has no actions")
	}
	seen := make(map[string]bool, len(manifest.Actions))
	for _, action := range manifest.Actions {
		if action.ActionID == "" || seen[action.ActionID] {
			return fmt.Errorf("action %q is empty or repeated", action.ActionID)
		}
		seen[action.ActionID] = true
		if action.Model == "" {
			return fmt.Errorf("action %s names no model", action.ActionID)
		}
		control, err := thinkingcontrol.ParseControl(action.Control)
		if err != nil {
			return fmt.Errorf("action %s: %w", action.ActionID, err)
		}
		id, err := thinkingcontrol.ControlIDOf(action.Control)
		if err != nil || id != action.ControlID || control.ID() != action.ControlID {
			return fmt.Errorf("action %s: control_id %s does not recompute from its control", action.ActionID, action.ControlID)
		}
		if (control.Instruction == nil) != (action.Level == nil) ||
			(control.Instruction != nil && *action.Level != control.Instruction.Level) {
			return fmt.Errorf("action %s: level is not its control's instruction level", action.ActionID)
		}
	}
	return nil
}

// PolicyPackageSchemaOf reads a manifest's schema_version.
func PolicyPackageSchemaOf(body []byte) (string, error) {
	var head struct {
		SchemaVersion string `json:"schema_version"`
	}
	if err := json.Unmarshal(body, &head); err != nil {
		return "", err
	}
	return head.SchemaVersion, nil
}

func decodeStrict(body []byte, target any) error {
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return err
	}
	return ensureJSONEOF(decoder)
}

// isJSONObject reports whether raw is a JSON object (not null).
func isJSONObject(raw json.RawMessage) bool {
	var members map[string]json.RawMessage
	return json.Unmarshal(raw, &members) == nil && members != nil
}
