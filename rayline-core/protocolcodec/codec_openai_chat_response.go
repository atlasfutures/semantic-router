// Copyright 2025-2026 vLLM Semantic Router.
// Modifications Copyright 2026 The Rayline Authors.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from vLLM Semantic Router
// (https://github.com/vllm-project/semantic-router) and modified by the
// Rayline Authors. See rayline-core/NOTICE.

package protocolcodec

import (
	"encoding/json"
	"fmt"
	"math"
	"time"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

func (OpenAIChatCodec) DecodeResponse(body []byte, policy llmprotocol.Policy) (llmprotocol.Response, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	var wire chatResponseWire
	if err := decodeProviderWire(body, &wire, policy); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	if err := validateChatResponseResource(wire); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	if err := validateChatExecutionMetadata(wire.SystemFingerprint); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	response := decodeChatResponseEnvelope(wire)
	var diagnostics llmprotocol.Diagnostics
	appendProviderFieldOmissions(&diagnostics, policy, llmprotocol.OpenAIChatV1, map[string]bool{
		"choices.message.tool_calls.function.TokenizedArguments": chatChoicesHaveTokenizedArguments(wire.Choices),
		"kv_transfer": wire.hasLegacyKVTransferMetadata(),
		"metadata":    len(wire.Metadata) > 0,
		"moderation":  len(wire.Moderation) > 0,
	}, "response request metadata is not model output")
	if err := decodeChatChoices(wire, &response, policy); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, diagnostics, err
	}
	decodeChatResponseUsage(wire.Usage, &response, &diagnostics, policy)
	envelope := responseEnvelope(llmprotocol.OpenAIChatV1, body, response.Generation, response.SourceStopReason, policy)
	if envelope.Response != nil {
		// The provider name is the Router's telemetry, never the client's: a
		// replay sends the upstream's bytes without it, or not at all.
		envelope.Response = withoutTopLevelMember(envelope.Response, "provider")
	}
	return response, envelope, diagnostics, nil
}

func chatChoicesHaveTokenizedArguments(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		for _, call := range choice.Message.ToolCalls {
			if call.Function.TokenizedArguments != nil {
				return true
			}
		}
	}
	return false
}

func decodeChatResponseUsage(
	wire *chatUsageWire,
	response *llmprotocol.Response,
	diagnostics *llmprotocol.Diagnostics,
	policy llmprotocol.Policy,
) {
	if wire == nil {
		return
	}
	response.Usage = decodeChatUsage(*wire)
	appendProviderFieldOmissions(diagnostics, policy, llmprotocol.OpenAIChatV1, map[string]bool{
		"usage.compute_units":                                        len(wire.ComputeUnits) > 0,
		"usage.prompt_tokens_details.audio_tokens":                   wire.PromptTokensDetails != nil && wire.PromptTokensDetails.AudioTokens != 0,
		"usage.prompt_tokens_details.image_tokens":                   wire.PromptTokensDetails != nil && wire.PromptTokensDetails.ImageTokens != 0,
		"usage.prompt_tokens_details.text_tokens":                    wire.PromptTokensDetails != nil && wire.PromptTokensDetails.TextTokens != 0,
		"usage.completion_tokens_details.accepted_prediction_tokens": wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.AcceptedPredictionTokens != 0,
		"usage.completion_tokens_details.audio_tokens":               wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.AudioTokens != 0,
		"usage.completion_tokens_details.rejected_prediction_tokens": wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.RejectedPredictionTokens != 0,
		"usage.completion_tokens_details.text_tokens":                wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.TextTokens != 0,
	}, "provider accounting detail has no separate protocol-neutral bucket")
}

func decodeChatResponseEnvelope(wire chatResponseWire) llmprotocol.Response {
	response := llmprotocol.Response{
		Generation: 1, ID: wire.ID, Model: wire.Model,
		Usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
	}
	if wire.Created > 0 {
		response.CreatedAt = time.Unix(wire.Created, 0).UTC()
	}
	if wire.Provider != nil {
		response.UpstreamProvider = *wire.Provider
	}
	if wire.ServiceTier != nil {
		response.UpstreamServiceTier = string(*wire.ServiceTier)
	}
	if wire.Error != nil {
		response.Error = &llmprotocol.ProtocolError{
			Category: decodeProviderErrorCategory(wire.Error.Type, wire.Error.Code),
			Code:     wire.Error.Code, Message: wire.Error.Message, Parameter: wire.Error.Param,
		}
		response.StopReason = llmprotocol.StopError
	}
	return response
}

func decodeChatChoices(wire chatResponseWire, response *llmprotocol.Response, policy llmprotocol.Policy) error {
	choices, err := normalizedChatChoices(wire.Choices)
	if err != nil {
		return err
	}
	for choiceIndex, choice := range choices {
		item, err := decodeChatChoiceItem(choice, wire.ID, policy)
		if err != nil {
			return err
		}
		if choiceIndex == 0 {
			response.Evidence.TokenLogprobs = decodeChatTokenLogprobs(choice.Logprobs)
			if choice.FinishReason != nil {
				response.SourceStopReason = *choice.FinishReason
				response.StopReason = decodeChatChoiceStop(*choice.FinishReason, choice.NativeFinishReason)
			}
			// The neutral response has one stop for every choice, so with
			// alternatives the choice's own stop is left as it was rather
			// than imposed on the others.
			if len(choices) == 1 && responsesOutputHasToolCall([]llmprotocol.OutputItem{item}) {
				response.StopReason = chatToolCallStop(response.StopReason)
			}
			// A message with no content (null, or "") under a length stop or
			// a refusal is a reply that wrote nothing (max_tokens 1 can end
			// that way), not an empty output item: the response carries no
			// primary output.
			if !chatItemWritesNothing(item) || !llmprotocol.EmptyOutputStop(response.StopReason) {
				response.Output = append(response.Output, item)
			}
			if choice.NativeFinishReason != nil {
				response.ProviderStopReason = boundStopTelemetry(*choice.NativeFinishReason)
			}
			response.StopDetails = decodeStopDetails(choice.StopDetails)
			continue
		}
		response.Alternatives = append(response.Alternatives, []llmprotocol.OutputItem{item})
	}
	markChatCutToolCall(response, policy.Limits.JSONDepth)
	return nil
}

// chatItemWritesNothing reports a decoded Chat message that carries nothing:
// no content at all, or only the empty string Chat providers send for a
// reply with no text.
func chatItemWritesNothing(item llmprotocol.OutputItem) bool {
	for _, content := range item.Content {
		if content.Kind != llmprotocol.ContentText || content.Text != "" || len(content.Citations) != 0 {
			return false
		}
	}
	return true
}

// markChatCutToolCall marks the tool call a length stop cut off, as the Chat
// stream decoder does: only the last call of the reply, only under a length
// stop (finish_reason "length", or OpenRouter's native length reason), and
// only when its arguments are the start of an object rather than a whole
// one. Anything else keeps failing as a malformed call.
func markChatCutToolCall(response *llmprotocol.Response, maximumDepth int) {
	if response.StopReason != llmprotocol.StopMaxTokens || len(response.Output) == 0 {
		return
	}
	contents := response.Output[0].Content
	if len(contents) == 0 {
		return
	}
	call := contents[len(contents)-1].ToolCall
	if call == nil || !llmprotocol.TruncatedJSONObject([]byte(call.Arguments), maximumDepth) {
		return
	}
	call.Incomplete = true
}

func decodeChatChoiceItem(choice chatChoiceWire, responseID string, policy llmprotocol.Policy) (llmprotocol.OutputItem, error) {
	if err := validateChatChoiceExtensions(choice); err != nil {
		return llmprotocol.OutputItem{}, err
	}
	message, err := decodeChatResponseMessage(choice.Message, choice.Index, policy)
	if err != nil {
		return llmprotocol.OutputItem{}, err
	}
	item := llmprotocol.OutputItem{ID: message.ID, Role: message.Role, Content: message.Content}
	if item.ID == "" && policy.MissingStableIDs == llmprotocol.MissingIDGenerateStable {
		item.ID = llmprotocol.StableID("chat-response", responseID, fmt.Sprint(choice.Index))
	}
	return item, nil
}

func decodeChatTokenLogprobs(wire *chatLogprobsWire) []llmprotocol.TokenLogprob {
	if wire == nil {
		return nil
	}
	tokens := make([]llmprotocol.TokenLogprob, 0, len(wire.Content))
	for _, token := range wire.Content {
		decoded := llmprotocol.TokenLogprob{Token: token.Token, Logprob: token.Logprob}
		for _, alternative := range token.TopLogprobs {
			decoded.Alternatives = append(decoded.Alternatives, llmprotocol.TokenLogprobAlternative{
				Token: alternative.Token, Logprob: alternative.Logprob,
			})
		}
		tokens = append(tokens, decoded)
	}
	return tokens
}

func decodeChatUsage(wire chatUsageWire) llmprotocol.Usage {
	usage := llmprotocol.Usage{
		State:           llmprotocol.UsageAvailable,
		InputUncached:   unknownCount(),
		InputCacheRead:  unknownCount(),
		InputCacheWrite: unknownCount(),
		OutputReasoning: unknownCount(),
		OutputOther:     unknownCount(),
		InputTotal:      authoritative(wire.PromptTokens),
		OutputTotal:     authoritative(wire.CompletionTokens),
		Total:           authoritative(wire.TotalTokens),
		ProviderCost:    wire.providerUsageCostWire.decode(),
	}
	if wire.PromptTokensDetails != nil {
		decodeInputCacheLegs(&usage, wire.PromptTokens, wire.PromptTokensDetails.CachedTokens,
			wire.PromptTokensDetails.CacheWriteTokens, "usage.prompt_tokens_details")
	}
	if wire.CompletionTokensDetails != nil {
		reasoning := wire.CompletionTokensDetails.ReasoningTokens
		if chatReasoningOutsideCompletion(wire) {
			// The provider counts reasoning beside completion_tokens, not
			// inside it, and its total says so. The output total is
			// total_tokens less prompt_tokens, both stated by the provider,
			// so it is billed and settled as authoritative. The split keeps
			// the provenance it has in the inclusive shape (reasoning
			// stated, the rest derived), so a stream whose usage updates
			// move between the two shapes never lowers its evidence.
			usage.OutputReasoning = authoritative(reasoning)
			usage.OutputOther = derived(wire.CompletionTokens)
			usage.OutputTotal = authoritative(wire.CompletionTokens + reasoning)
		} else if reasoning >= 0 && reasoning <= wire.CompletionTokens {
			usage.OutputReasoning = authoritative(reasoning)
			usage.OutputOther = derived(wire.CompletionTokens - reasoning)
		} else {
			reportUnreconciledUsage("usage.completion_tokens_details")
		}
	}
	return usage
}

// chatReasoningOutsideCompletion reports a usage object whose reasoning
// tokens are counted beside completion_tokens rather than inside it, as xAI
// counts them: total_tokens is prompt + completion + reasoning, and not
// prompt + completion. Only the total decides it, so a provider that counts
// reasoning inside completion_tokens, as OpenAI does, is never read this way,
// and a usage object that matches neither reading is left to the totals
// check.
func chatReasoningOutsideCompletion(wire chatUsageWire) bool {
	if wire.CompletionTokensDetails == nil {
		return false
	}
	prompt, completion, reasoning := wire.PromptTokens, wire.CompletionTokens, wire.CompletionTokensDetails.ReasoningTokens
	if prompt < 0 || completion < 0 || reasoning <= 0 ||
		completion > math.MaxInt64-reasoning || prompt > math.MaxInt64-completion-reasoning {
		return false
	}
	return wire.TotalTokens == prompt+completion+reasoning
}

func (OpenAIChatCodec) EncodeResponse(response llmprotocol.Response, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	if response.Error != nil {
		var diagnostics llmprotocol.Diagnostics
		if response.Usage.State == llmprotocol.UsageAvailable {
			appendAccountingOmission(&diagnostics, policy, envelope.Format, llmprotocol.OpenAIChatV1, "usage", "Chat Completions error envelopes cannot carry token usage")
		}
		return OpenAIChatCodec{}.EncodeTransportError(llmprotocol.TransportError{Error: response.Error}), diagnostics, nil
	}
	if !chatSourceStopMisstated(envelope.SourceStop, response.StopReason) &&
		envelope.CanReplay(llmprotocol.OpenAIChatV1, response.Generation, policy, true) {
		return append([]byte(nil), envelope.Response...), nil, nil
	}
	var diagnostics llmprotocol.Diagnostics
	if err := appendChatStopReasonDiagnostic(&diagnostics, response.StopReason, envelope.Format, policy); err != nil {
		return nil, diagnostics, err
	}
	appendUncarriedCitationDiagnostic(&diagnostics, policy, envelope.Format, llmprotocol.OpenAIChatV1, response.Output)
	response.Output = withoutForeignServerToolOutput(withoutResponsesOnlyOutput(response.Output))
	wire := chatResponseWire{ID: response.ID, Object: "chat.completion", Model: response.Model}
	if !response.CreatedAt.IsZero() {
		wire.Created = response.CreatedAt.Unix()
	}
	choices, err := encodeChatChoices(response)
	if err != nil {
		return nil, diagnostics, err
	}
	wire.Choices = choices
	wire.Usage = encodeChatUsage(response.Usage, policy.PublishProviderCost)
	body, err := marshalWire(wire)
	return body, diagnostics, err
}

func appendChatStopReasonDiagnostic(
	diagnostics *llmprotocol.Diagnostics,
	stopReason llmprotocol.StopReason,
	source llmprotocol.WireFormat,
	policy llmprotocol.Policy,
) error {
	switch stopReason {
	case llmprotocol.StopContextWindow:
		appendContextWindowStop(diagnostics, policy, source, llmprotocol.OpenAIChatV1)
		return nil
	case llmprotocol.StopPaused, llmprotocol.StopCanceled, llmprotocol.StopUnknown:
		return appendLossy(
			diagnostics, policy, source, llmprotocol.OpenAIChatV1,
			"response.stop_reason", "Chat Completions cannot represent the source terminal reason",
		)
	default:
		return nil
	}
}

func encodeChatChoices(response llmprotocol.Response) ([]chatChoiceWire, error) {
	primary, err := encodeChatOutput(response.Output, 0, response.StopReason)
	if err != nil {
		return nil, err
	}
	choices := []chatChoiceWire{primary}
	for index, alternative := range response.Alternatives {
		choice, err := encodeChatOutput(alternative, index+1, response.StopReason)
		if err != nil {
			return nil, err
		}
		choices = append(choices, choice)
	}
	return choices, nil
}

func encodeChatOutput(items []llmprotocol.OutputItem, index int, stop llmprotocol.StopReason) (chatChoiceWire, error) {
	combined := llmprotocol.Message{Role: llmprotocol.RoleAssistant}
	for _, item := range items {
		if item.Role != "" {
			combined.Role = item.Role
		}
		combined.Content = append(combined.Content, item.Content...)
	}
	message, err := encodeChatMessage(combined)
	if err != nil {
		return chatChoiceWire{}, err
	}
	if len(combined.Content) == 0 {
		// A reply that wrote nothing still carries its message: Chat
		// clients read choices[0].message.content as a string.
		message.Content = json.RawMessage(`""`)
	}
	reason := encodeChatStop(stop)
	return chatChoiceWire{Index: index, Message: message, FinishReason: &reason}, nil
}

func encodeChatUsage(usage llmprotocol.Usage, publishProviderCost bool) *chatUsageWire {
	if usage.State == llmprotocol.UsageUnavailable || usage.InputTotal.Value == nil && usage.OutputTotal.Value == nil && usage.Total.Value == nil {
		return nil
	}
	prompt := tokenValue(usage.InputTotal)
	completion := tokenValue(usage.OutputTotal)
	total := tokenValue(usage.Total)
	if total == 0 {
		total = prompt + completion
	}
	wire := &chatUsageWire{PromptTokens: prompt, CompletionTokens: completion, TotalTokens: total}
	if usage.InputCacheRead.Value != nil || usage.InputCacheWrite.Value != nil {
		// The encoded bytes are as before: cached_tokens always, cache_write_tokens when nonzero.
		wire.PromptTokensDetails = &chatPromptTokensDetailsWire{
			CachedTokens: int64Pointer(tokenValue(usage.InputCacheRead)), CacheWriteTokens: nonzeroPointer(tokenValue(usage.InputCacheWrite)),
		}
	}
	if usage.OutputReasoning.Value != nil {
		wire.CompletionTokensDetails = &chatCompletionTokensDetailsWire{ReasoningTokens: tokenValue(usage.OutputReasoning)}
	}
	if publishProviderCost {
		wire.providerUsageCostWire = encodeProviderUsageCost(usage.ProviderCost, chatCostSpelling)
	}
	return wire
}

// chatSourceStopMisstated reports a Chat body whose finish_reason says
// another stop than the one decoded from it: OpenRouter labels a reply cut at
// the output limit "tool_calls" and says "max_output_tokens" only in
// native_finish_reason. Such a body is never handed back as it is, or a Chat
// client reads the cut call as one to run. A body holding a tool call under
// no finish_reason misstates it too: its client must be told "tool_calls"
// (chatToolCallStop).
func chatSourceStopMisstated(sourceStop string, stop llmprotocol.StopReason) bool {
	if sourceStop == "" {
		return stop == llmprotocol.StopToolCall
	}
	return decodeChatStop(sourceStop) != stop
}

// UpstreamBodyMisstatesStop reports an upstream response body whose own stop
// field says something other than its decoded stop, so a same-format client
// has to be sent the re-encoded body rather than the upstream's. Only a Chat
// body can: its finish_reason is the one field OpenRouter overrides with a
// native reason (chatSourceStopMisstated).
func UpstreamBodyMisstatesStop(format llmprotocol.WireFormat, response llmprotocol.Response) bool {
	return format == llmprotocol.OpenAIChatV1 && chatSourceStopMisstated(response.SourceStopReason, response.StopReason)
}

func decodeChatStop(reason string) llmprotocol.StopReason {
	switch reason {
	case "stop":
		return llmprotocol.StopEndTurn
	case "length":
		return llmprotocol.StopMaxTokens
	case "tool_calls", "function_call":
		return llmprotocol.StopToolCall
	case "content_filter":
		return llmprotocol.StopContentFilter
	default:
		return llmprotocol.StopUnknown
	}
}

// chatToolCallStop is the stop of a Chat reply that carries a completed tool
// call. Some OpenAI-compatible servers end such a reply with finish_reason
// "stop", or with none; an agent loop reads the stop reason, and a plain end
// of turn beside a tool call stalls it, so the call wins, as it does for a
// completed function_call item in the Responses decoder. Every other stop
// stays: a call cut at the output limit ends as the length stop it is
// (decodeChatChoiceStop), and the cut-call handling depends on that.
func chatToolCallStop(stop llmprotocol.StopReason) llmprotocol.StopReason {
	switch stop {
	case llmprotocol.StopEndTurn, "":
		return llmprotocol.StopToolCall
	default:
		return stop
	}
}

func encodeChatStop(reason llmprotocol.StopReason) string {
	switch reason {
	case llmprotocol.StopMaxTokens, llmprotocol.StopContextWindow:
		return "length"
	case llmprotocol.StopToolCall:
		return "tool_calls"
	case llmprotocol.StopContentFilter:
		return "content_filter"
	default:
		return "stop"
	}
}

func (OpenAIChatCodec) DecodeTransportError(
	body []byte,
	policy llmprotocol.Policy,
) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	return decodeOpenAITransportError(body, policy)
}

func (OpenAIChatCodec) EncodeTransportError(transportError llmprotocol.TransportError) []byte {
	return encodeOpenAITransportError(transportError)
}
