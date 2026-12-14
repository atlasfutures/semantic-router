// Copyright 2025-2026 vLLM Semantic Router.
// Modifications Copyright 2026 The Rayline Authors.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from vLLM Semantic Router
// (https://github.com/vllm-project/semantic-router) and modified by the
// Rayline Authors. See rayline-core/NOTICE.

package protocolcodec

import (
	"bytes"
	"encoding/json"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

type anthropicResponseWire struct {
	ID           string              `json:"id"`
	Type         string              `json:"type"`
	Role         string              `json:"role"`
	Model        string              `json:"model"`
	Content      json.RawMessage     `json:"content"`
	StopReason   *string             `json:"stop_reason"`
	StopSequence *string             `json:"stop_sequence"`
	Usage        *anthropicUsageWire `json:"usage"`
	Error        *anthropicErrorWire `json:"error,omitempty"`
	Container    json.RawMessage     `json:"container"`
	StopDetails  json.RawMessage     `json:"stop_details"`
	// Provider is OpenRouter's extension: the upstream that served the turn,
	// on a buffered response and on a stream's message_start message.
	Provider *string `json:"provider,omitempty"`
}

type anthropicUsageWire struct {
	InputTokens              int64                           `json:"input_tokens"`
	OutputTokens             int64                           `json:"output_tokens"`
	CacheCreationInputTokens int64                           `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int64                           `json:"cache_read_input_tokens"`
	CacheCreation            anthropicCacheCreationUsageWire `json:"cache_creation"`
	InferenceGeo             string                          `json:"inference_geo"`
	OutputTokensDetails      anthropicOutputUsageDetailsWire `json:"output_tokens_details"`
	ServerToolUse            anthropicServerToolUsageWire    `json:"server_tool_use"`
	ServiceTier              string                          `json:"service_tier"`
	providerUsageCostWire
}

type anthropicCacheCreationUsageWire struct {
	Ephemeral1hInputTokens int64 `json:"ephemeral_1h_input_tokens"`
	Ephemeral5mInputTokens int64 `json:"ephemeral_5m_input_tokens"`
}

type anthropicOutputUsageDetailsWire struct {
	ThinkingTokens int64 `json:"thinking_tokens"`
}

type anthropicServerToolUsageWire struct {
	WebFetchRequests  int64 `json:"web_fetch_requests"`
	WebSearchRequests int64 `json:"web_search_requests"`
}

type anthropicErrorWire struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

type anthropicTransportErrorWire struct {
	Type      string              `json:"type"`
	Error     *anthropicErrorWire `json:"error"`
	RequestID string              `json:"request_id,omitempty"`
}

func (AnthropicMessagesCodec) DecodeResponse(body []byte, policy llmprotocol.Policy) (llmprotocol.Response, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	// The Router's own usage_source is the one member read beyond the
	// published contract, so a Messages body this Router wrote decodes.
	var marked anthropicUnknownUsageResponseWire
	if err := decodeProviderWire(body, &marked, policy); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	if marked.UsageSource != "" && marked.UsageSource != UsageSourceUnknown {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, invalidProviderResponse("usage_source_invalid", "usage_source must be "+UsageSourceUnknown)
	}
	wire := marked.anthropicResponseWire
	if err := validateAnthropicResponseResource(wire); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	diagnostics := anthropicResponseMetadataDiagnostics(wire, policy)
	response, err := decodeAnthropicResponseResource(wire, policy)
	if err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	appendAnthropicResponseUsage(&response, wire.Usage, policy, &diagnostics)
	if marked.UsageSource == UsageSourceUnknown {
		// The usage object is a placeholder; the turn's usage is unknown.
		response.Usage = llmprotocol.Usage{State: llmprotocol.UsageUnavailable}
	}
	envelope := responseEnvelope(llmprotocol.AnthropicMessagesV1, body, response.Generation, response.SourceStopReason, policy)
	if envelope.Response != nil {
		// The provider name is the Router's telemetry, never the client's: a
		// replay sends the upstream's bytes without it, or not at all.
		envelope.Response = withoutTopLevelMember(envelope.Response, "provider")
	}
	return response, envelope, diagnostics, nil
}

func anthropicResponseMetadataDiagnostics(wire anthropicResponseWire, policy llmprotocol.Policy) llmprotocol.Diagnostics {
	var diagnostics llmprotocol.Diagnostics
	if len(wire.Container) > 0 && !bytes.Equal(bytes.TrimSpace(wire.Container), []byte("null")) {
		appendProviderFieldOmission(&diagnostics, policy, llmprotocol.AnthropicMessagesV1, "container", "container execution metadata is not model output")
	}
	if len(wire.StopDetails) > 0 && !bytes.Equal(bytes.TrimSpace(wire.StopDetails), []byte("null")) {
		appendProviderFieldOmission(&diagnostics, policy, llmprotocol.AnthropicMessagesV1, "stop_details", "structured refusal detail has no neutral representation")
	}
	return diagnostics
}

func decodeAnthropicResponseResource(wire anthropicResponseWire, policy llmprotocol.Policy) (llmprotocol.Response, error) {
	response := llmprotocol.Response{Generation: 1, ID: wire.ID, Model: wire.Model, Usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable}}
	if wire.Provider != nil {
		response.UpstreamProvider = *wire.Provider
	}
	if wire.Error != nil {
		response.Error = &llmprotocol.ProtocolError{Category: decodeProviderErrorCategory(wire.Error.Type), Code: wire.Error.Type, Message: wire.Error.Message}
		response.StopReason = llmprotocol.StopError
	}
	contents, err := decodeAnthropicResponseContent(wire.Content, policy)
	if err != nil && wire.Error == nil {
		return llmprotocol.Response{}, err
	}
	if len(contents) > 0 {
		response.Output = []llmprotocol.OutputItem{{ID: llmprotocol.StableID("anthropic-response", wire.ID), Role: llmprotocol.RoleAssistant, Content: contents}}
	}
	if wire.StopReason != nil && response.Error == nil {
		response.SourceStopReason = *wire.StopReason
		response.StopReason = decodeAnthropicStop(*wire.StopReason)
		if anthropicStopWithoutSequence(response.StopReason, wire.StopSequence) {
			response.StopReason = llmprotocol.StopEndTurn
		} else if response.StopReason == llmprotocol.StopSequence {
			response.MatchedStopSequence = *wire.StopSequence
		}
		// Kept as Router telemetry, and still reported as omitted: no
		// client is sent it.
		response.StopDetails = decodeStopDetails(wire.StopDetails)
	}
	markAnthropicCutToolCall(response)
	return response, nil
}

// markAnthropicCutToolCall marks the tool_use block a stop cut off.
// Anthropic documents a max_tokens response whose last block is a tool_use as
// one holding an incomplete tool use block, and returns its input as {}
// (recorded live), so the call looks whole unless it is marked. A stop at the
// context window is the same cut at a different limit, and a refusal stops
// the model mid-call (CutToolCallStop): under any of them the last tool_use
// was never finished, whatever its input.
func markAnthropicCutToolCall(response llmprotocol.Response) {
	if !llmprotocol.CutToolCallStop(response.StopReason) || len(response.Output) == 0 {
		return
	}
	contents := response.Output[len(response.Output)-1].Content
	if len(contents) > 0 && contents[len(contents)-1].ToolCall != nil {
		contents[len(contents)-1].ToolCall.Incomplete = true
	}
}

func appendAnthropicResponseUsage(
	response *llmprotocol.Response,
	usage *anthropicUsageWire,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) {
	if usage == nil {
		return
	}
	response.Usage = decodeAnthropicUsage(*usage)
	response.UpstreamServiceTier = usage.ServiceTier
	appendProviderFieldOmissions(diagnostics, policy, llmprotocol.AnthropicMessagesV1, map[string]bool{
		"usage.cache_creation": usage.CacheCreation.Ephemeral1hInputTokens != 0 ||
			usage.CacheCreation.Ephemeral5mInputTokens != 0,
		"usage.inference_geo": usage.InferenceGeo != "",
		"usage.server_tool_use": usage.ServerToolUse.WebFetchRequests != 0 ||
			usage.ServerToolUse.WebSearchRequests != 0,
		"usage.service_tier": usage.ServiceTier != "",
	}, "provider usage metadata has no neutral accounting bucket")
}

func decodeAnthropicUsage(wire anthropicUsageWire) llmprotocol.Usage {
	inputTotal := wire.InputTokens + wire.CacheReadInputTokens + wire.CacheCreationInputTokens
	reasoning, other := anthropicOutputSplit(wire)
	return llmprotocol.Usage{
		State:         llmprotocol.UsageAvailable,
		InputUncached: authoritative(wire.InputTokens), InputCacheRead: authoritative(wire.CacheReadInputTokens), InputCacheWrite: authoritative(wire.CacheCreationInputTokens),
		OutputReasoning: reasoning, OutputOther: other,
		InputTotal: authoritative(inputTotal), OutputTotal: authoritative(wire.OutputTokens), Total: llmprotocol.TokenCount{Value: llmprotocol.Int64(inputTotal + wire.OutputTokens), Provenance: llmprotocol.UsageDerived},
		ProviderCost: wire.providerUsageCostWire.decode(),
	}
}

// anthropicOutputSplit reads the thinking breakdown, or leaves it unknown.
//
// A provider that states more thinking tokens than output tokens has stated a
// split that cannot be true. The totals beside it still can be, and they are
// what the turn cost, so they are kept and only the split is dropped. The
// Chat decoder answers the same shape the same way; the two have to agree,
// because the same arm reaches this router through both.
func anthropicOutputSplit(wire anthropicUsageWire) (reasoning, other llmprotocol.TokenCount) {
	thinking := wire.OutputTokensDetails.ThinkingTokens
	if thinking < 0 || thinking > wire.OutputTokens {
		reportUnreconciledUsage("usage.output_tokens_details")
		return unknownCount(), unknownCount()
	}
	return authoritative(thinking), derived(wire.OutputTokens - thinking)
}

func (AnthropicMessagesCodec) EncodeResponse(response llmprotocol.Response, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	if response.Error != nil {
		var diagnostics llmprotocol.Diagnostics
		if response.Usage.State == llmprotocol.UsageAvailable {
			appendAccountingOmission(&diagnostics, policy, envelope.Format, llmprotocol.AnthropicMessagesV1, "usage", "Messages error envelopes cannot carry token usage")
		}
		return encodeAnthropicError(response.Error, response.ProviderRequestID), diagnostics, nil
	}
	// A body whose thinking a Router marker will sign is not the upstream's
	// any more, so it is encoded rather than replayed.
	if !ResponseMintsThinkingMarkers(response) &&
		envelope.CanReplay(llmprotocol.AnthropicMessagesV1, response.Generation, policy, true) {
		return append([]byte(nil), envelope.Response...), nil, nil
	}
	var diagnostics llmprotocol.Diagnostics
	// A refusal is a turn Messages represents exactly: stop_reason "refusal"
	// and the provider's refusal text. A refused turn often carries no usage
	// (Anthropic's safeguards refuse before generating). Messages requires a
	// usage object, so the client gets the schema's zero-valued one, noted as
	// approximated; the refusal is not failed as lossy, which used to reach a
	// Messages client as a 200 with an error body (#150). The router's own
	// accounting reads the provider's usage, not this body, and keeps it
	// unknown.
	refusal := response.StopReason == llmprotocol.StopContentFilter || responseRefuses(response)
	if usageUnavailable(response.Usage) && refusal {
		diagnostics = appendDiagnostics(diagnostics, llmprotocol.Diagnostics{{
			Source: envelope.Format, Target: llmprotocol.AnthropicMessagesV1, Field: "usage",
			Action: llmprotocol.DiagnosticApproximated,
			Reason: "a refused turn without provider usage carries Messages' required usage object, zero-valued",
		}}, policy.Limits.Diagnostics)
	}
	if usageUnavailable(response.Usage) && !refusal {
		if err := appendLossy(
			&diagnostics, policy, envelope.Format, llmprotocol.AnthropicMessagesV1,
			"usage", "Messages requires usage; emitted an explicit zero-valued usage object",
		); err != nil {
			return nil, diagnostics, err
		}
	}
	if len(response.Alternatives) > 0 {
		if err := appendLossy(&diagnostics, policy, envelope.Format, llmprotocol.AnthropicMessagesV1, "response.alternatives", "Messages has one output sequence"); err != nil {
			return nil, diagnostics, err
		}
	}
	// Claude served over Chat: its signature rides in reasoning_details,
	// which Messages cannot carry, so it becomes the thinking signature.
	output := withClaudeThinkingSignatures(withoutResponsesOnlyOutput(response.Output))
	// Thinking no provider signed is signed with a Router marker when the
	// Router asks, so the client resends it as thinking rather than text.
	output = withThinkingMarkers(output, response.ThinkingMarkerFamily)
	if outputHoldsReasoningDetails(output) {
		// Messages has no member for reasoning_details: the reasoning text
		// is kept, the details are not, and a carrier with no text is
		// removed whole.
		appendUnmodeledDrop(&diagnostics, policy, envelope.Format, llmprotocol.AnthropicMessagesV1, "content.reasoning_details")
	}
	contents := make([]llmprotocol.Content, 0)
	for _, item := range withoutReasoningDetailsCarriers(output) {
		contents = append(contents, item.Content...)
	}
	if refusal {
		contents = refusalAsText(contents)
	}
	contentDiagnostics, err := anthropicContentDiagnostics(contents, envelope.Format, policy)
	diagnostics = appendDiagnostics(diagnostics, contentDiagnostics, policy.Limits.Diagnostics)
	if err != nil {
		return nil, diagnostics, err
	}
	content, err := encodeAnthropicContent(contents)
	if err != nil {
		return nil, diagnostics, err
	}
	stop := encodeAnthropicStop(response.StopReason)
	if refusal {
		stop = encodeAnthropicStop(llmprotocol.StopContentFilter)
	}
	wire := anthropicResponseWire{ID: response.ID, Type: "message", Role: "assistant", Model: response.Model, Content: content, StopReason: &stop, Usage: encodeAnthropicUsage(response.Usage)}
	if response.StopReason == llmprotocol.StopSequence && !refusal {
		wire.StopSequence = &response.MatchedStopSequence
	}
	if refusal && usageUnavailable(response.Usage) {
		body, err := marshalWire(anthropicUnknownUsageResponseWire{anthropicResponseWire: wire, UsageSource: UsageSourceUnknown})
		return body, diagnostics, err
	}
	body, err := marshalWire(wire)
	return body, diagnostics, err
}

// UsageSourceUnknown marks a client response whose usage object is the
// schema's zero-valued placeholder: the provider stated no usage for the
// turn. A proxy that bills from the client wire records the turn's usage as
// unknown, not as zero tokens. It extends the usage_source member a cut
// stream already carries ("stream_estimate"); a turn with provider usage
// carries no usage_source at all.
const UsageSourceUnknown = "unknown"

// anthropicUnknownUsageResponseWire is a Messages response plus the Router's
// usage_source, kept off anthropicResponseWire for the reason the truncation
// frame is: that struct is the published contract.
type anthropicUnknownUsageResponseWire struct {
	anthropicResponseWire
	UsageSource string `json:"usage_source"`
}

// responseRefuses reports refusal content in a response's output: a turn
// whose model refused, whatever stop its source format gave it.
func responseRefuses(response llmprotocol.Response) bool {
	for _, item := range response.Output {
		for _, content := range item.Content {
			if content.Kind == llmprotocol.ContentRefusal {
				return true
			}
		}
	}
	return false
}

// refusalAsText states a refusal's content as the text Messages carries it
// in. Under stop_reason "refusal" nothing is lost: the stop reason says what
// the text is.
func refusalAsText(contents []llmprotocol.Content) []llmprotocol.Content {
	stated := make([]llmprotocol.Content, len(contents))
	for index, content := range contents {
		if content.Kind == llmprotocol.ContentRefusal {
			content.Kind = llmprotocol.ContentText
		}
		stated[index] = content
	}
	return stated
}

func encodeAnthropicUsage(usage llmprotocol.Usage) *anthropicUsageWire {
	wire := newAnthropicUsageWire()
	if usageUnavailable(usage) {
		return wire
	}
	inputTokens := tokenValue(usage.InputUncached)
	if usage.InputUncached.Value == nil {
		inputTokens = tokenValue(usage.InputTotal)
	}
	cacheWrite := tokenValue(usage.InputCacheWrite)
	*wire = anthropicUsageWire{
		InputTokens: inputTokens, OutputTokens: tokenValue(usage.OutputTotal),
		CacheCreationInputTokens: cacheWrite, CacheReadInputTokens: tokenValue(usage.InputCacheRead),
		CacheCreation:       anthropicCacheCreationUsageWire{Ephemeral5mInputTokens: cacheWrite},
		InferenceGeo:        "global",
		OutputTokensDetails: anthropicOutputUsageDetailsWire{ThinkingTokens: tokenValue(usage.OutputReasoning)},
		ServerToolUse:       anthropicServerToolUsageWire{},
		ServiceTier:         "standard",
	}
	return wire
}

func newAnthropicUsageWire() *anthropicUsageWire {
	return &anthropicUsageWire{
		InferenceGeo: "global",
		ServiceTier:  "standard",
	}
}

func usageUnavailable(usage llmprotocol.Usage) bool {
	return usage.State == llmprotocol.UsageUnavailable ||
		usage.InputTotal.Value == nil && usage.OutputTotal.Value == nil
}

// anthropicStopWithoutSequence reports a stop_sequence reason that names no
// matched sequence. Anthropic always names it, but a Messages-compatible
// upstream has been seen to send stop_reason "stop_sequence" with a null
// stop_sequence after a complete reply. Failing the turn
// turned a usable reply into a retry loop on the same arm, so the reply is
// read as a plain end_turn stop instead; SourceStopReason keeps the upstream's
// own string for telemetry.
func anthropicStopWithoutSequence(stop llmprotocol.StopReason, sequence *string) bool {
	return stop == llmprotocol.StopSequence && (sequence == nil || *sequence == "")
}

func decodeAnthropicStop(reason string) llmprotocol.StopReason {
	switch reason {
	case "end_turn":
		return llmprotocol.StopEndTurn
	case "max_tokens":
		return llmprotocol.StopMaxTokens
	case "stop_sequence":
		return llmprotocol.StopSequence
	case "tool_use":
		return llmprotocol.StopToolCall
	case "refusal":
		return llmprotocol.StopContentFilter
	case "pause_turn":
		return llmprotocol.StopPaused
	case "model_context_window_exceeded":
		return llmprotocol.StopContextWindow
	default:
		return llmprotocol.StopUnknown
	}
}

func encodeAnthropicStop(reason llmprotocol.StopReason) string {
	switch reason {
	case llmprotocol.StopMaxTokens:
		return "max_tokens"
	case llmprotocol.StopSequence:
		return "stop_sequence"
	case llmprotocol.StopToolCall:
		return "tool_use"
	case llmprotocol.StopContentFilter:
		return "refusal"
	case llmprotocol.StopPaused:
		return "pause_turn"
	case llmprotocol.StopContextWindow:
		return "model_context_window_exceeded"
	default:
		return "end_turn"
	}
}

func encodeAnthropicError(protocolError *llmprotocol.ProtocolError, requestID string) []byte {
	return AnthropicMessagesCodec{}.EncodeTransportError(llmprotocol.TransportError{
		Error: protocolError, ProviderRequestID: requestID,
	})
}

func (AnthropicMessagesCodec) DecodeTransportError(
	body []byte,
	policy llmprotocol.Policy,
) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	var wire anthropicTransportErrorWire
	if err := decodeProviderWire(body, &wire, policy); err != nil {
		return llmprotocol.TransportError{}, nil, err
	}
	if wire.Type != "error" {
		return llmprotocol.TransportError{}, nil, invalidProviderResponse(
			"invalid_upstream_error_envelope",
			"Anthropic transport error type must be error",
		)
	}
	if wire.Error == nil {
		return llmprotocol.TransportError{}, nil, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"upstream_error_required",
			"upstream transport error body is missing error details",
			nil,
		)
	}
	if err := validateTransportErrorDetails(wire.Error.Type, wire.Error.Message); err != nil {
		return llmprotocol.TransportError{}, nil, err
	}
	return llmprotocol.TransportError{
		Error: &llmprotocol.ProtocolError{
			Category: decodeProviderErrorCategory(wire.Error.Type),
			Code:     wire.Error.Type, Message: wire.Error.Message,
		},
		ProviderRequestID: wire.RequestID,
	}, nil, nil
}

func (AnthropicMessagesCodec) EncodeTransportError(transportError llmprotocol.TransportError) []byte {
	protocolError := transportError.Error
	if protocolError == nil {
		protocolError = llmprotocol.NewError(llmprotocol.ErrorInternal, "internal", "request failed", nil)
	}
	wire := anthropicTransportErrorWire{
		Type: "error", RequestID: transportError.ProviderRequestID,
		Error: &anthropicErrorWire{Type: canonicalAnthropicErrorType(protocolError), Message: protocolError.Message},
	}
	body, _ := json.Marshal(wire)
	return body
}

func canonicalAnthropicErrorType(protocolError *llmprotocol.ProtocolError) string {
	if protocolError == nil {
		return "api_error"
	}
	if canonicalAnthropicErrorTypeMatchesCategory(protocolError.Code, protocolError.Category) {
		return protocolError.Code
	}
	switch protocolError.Category {
	case llmprotocol.ErrorInvalidRequest, llmprotocol.ErrorUnsupportedFeature:
		return "invalid_request_error"
	case llmprotocol.ErrorAuthentication:
		return "authentication_error"
	case llmprotocol.ErrorPermission:
		return "permission_error"
	case llmprotocol.ErrorNotFound:
		return "not_found_error"
	case llmprotocol.ErrorConflict:
		return "conflict_error"
	case llmprotocol.ErrorRateLimited:
		return "rate_limit_error"
	case llmprotocol.ErrorUpstreamTimeout:
		return "timeout_error"
	default:
		return "api_error"
	}
}

func canonicalAnthropicErrorTypeMatchesCategory(code string, category llmprotocol.ErrorCategory) bool {
	categories := map[string][]llmprotocol.ErrorCategory{
		"invalid_request_error": {llmprotocol.ErrorInvalidRequest, llmprotocol.ErrorUnsupportedFeature},
		"request_too_large":     {llmprotocol.ErrorInvalidRequest, llmprotocol.ErrorUnsupportedFeature},
		"authentication_error":  {llmprotocol.ErrorAuthentication},
		"billing_error":         {llmprotocol.ErrorUpstreamUnavailable},
		"permission_error":      {llmprotocol.ErrorPermission},
		"not_found_error":       {llmprotocol.ErrorNotFound},
		"conflict_error":        {llmprotocol.ErrorConflict},
		"rate_limit_error":      {llmprotocol.ErrorRateLimited},
		"timeout_error":         {llmprotocol.ErrorUpstreamTimeout},
		"api_error":             {llmprotocol.ErrorUpstreamUnavailable, llmprotocol.ErrorInternal},
		"overloaded_error":      {llmprotocol.ErrorUpstreamUnavailable, llmprotocol.ErrorInternal},
	}
	for _, allowed := range categories[code] {
		if allowed == category {
			return true
		}
	}
	return false
}
