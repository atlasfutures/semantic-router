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
	"fmt"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

type chatResponseWire struct {
	ID      string           `json:"id"`
	Object  string           `json:"object,omitempty"`
	Created int64            `json:"created"`
	Model   string           `json:"model"`
	Choices []chatChoiceWire `json:"choices"`
	Usage   *chatUsageWire   `json:"usage,omitempty"`
	// Provider names the upstream an aggregator routed the turn to. It is
	// decoded so it stops counting as a dropped unknown member and can be
	// named in Router telemetry. Encoding never sets it.
	Provider *string `json:"provider,omitempty"`
	// Metadata is read only for its presence (it is request metadata, not
	// model output), so a provider's value of any JSON type is accepted:
	// some serving stacks report arrays here, such as weight_versions.
	Metadata          map[string]json.RawMessage `json:"metadata,omitempty"`
	Moderation        json.RawMessage            `json:"moderation,omitempty"`
	Error             *chatErrorWire             `json:"error,omitempty"`
	ServiceTier       *chatServiceTierWire       `json:"service_tier,omitempty"`
	SystemFingerprint *string                    `json:"system_fingerprint,omitempty"`
	PromptLogprobs    *chatNullOnlyWire          `json:"prompt_logprobs,omitempty"`
	PromptTokenIDs    []int64                    `json:"prompt_token_ids,omitempty"`
	PromptText        *chatNullOnlyWire          `json:"prompt_text,omitempty"`
	KVTransferParams  *chatKVTransferParamsWire  `json:"kv_transfer_params,omitempty"`
	ECTransferParams  *chatNullOnlyWire          `json:"ec_transfer_params,omitempty"`
	Metrics           *chatNullOnlyWire          `json:"metrics,omitempty"`
	DoRemoteDecode    *bool                      `json:"do_remote_decode,omitempty"`
	DoRemotePrefill   *bool                      `json:"do_remote_prefill,omitempty"`
	RemoteBlockIDs    []int64                    `json:"remote_block_ids,omitempty"`
	RemoteEngineID    *string                    `json:"remote_engine_id,omitempty"`
	RemoteHost        *string                    `json:"remote_host,omitempty"`
	RemotePort        *int64                     `json:"remote_port,omitempty"`
}

// hasLegacyKVTransferMetadata recognizes the flat KV-transfer response
// metadata emitted by older vLLM-compatible servers. Newer servers place the
// handshake under kv_transfer_params, but both shapes remain in deployed
// provider fleets. The fields stay typed so strict decoding remains intact.
func (wire chatResponseWire) hasLegacyKVTransferMetadata() bool {
	return wire.DoRemoteDecode != nil || wire.DoRemotePrefill != nil || wire.RemoteBlockIDs != nil ||
		wire.RemoteEngineID != nil || wire.RemoteHost != nil || wire.RemotePort != nil
}

type chatChoiceWire struct {
	Index         int                 `json:"index"`
	Message       chatMessageWire     `json:"message"`
	FinishReason  *string             `json:"finish_reason"`
	Logprobs      *chatLogprobsWire   `json:"logprobs,omitempty"`
	StopReason    *chatStopReasonWire `json:"stop_reason,omitempty"`
	TokenIDs      []int64             `json:"token_ids,omitempty"`
	RoutedExperts *chatNullOnlyWire   `json:"routed_experts,omitempty"`
	// NativeFinishReason is OpenRouter's: the serving provider's own reason
	// (see decodeChatChoiceStop).
	NativeFinishReason *string `json:"native_finish_reason,omitempty"`
	// StopDetails is Anthropic's structured stop reason, where it is passed
	// through. With NativeFinishReason it is refusal telemetry (see
	// llmprotocol.StopDetails).
	StopDetails json.RawMessage `json:"stop_details,omitempty"`
}

type chatServiceTierWire string

func (tier *chatServiceTierWire) UnmarshalJSON(raw []byte) error {
	var value string
	if err := json.Unmarshal(raw, &value); err != nil {
		return err
	}
	switch value {
	// ultrafast is OpenRouter's; the others are OpenAI's.
	case "auto", "default", "flex", "priority", "scale", "ultrafast":
		*tier = chatServiceTierWire(value)
		return nil
	default:
		return fmt.Errorf("unsupported chat service tier")
	}
}

// chatNullOnlyWire closes provider fields which this protocol version only
// observes as null. A future non-null representation must be modeled before it
// can cross the strict provider boundary.
type chatNullOnlyWire struct{}

func (*chatNullOnlyWire) UnmarshalJSON(raw []byte) error {
	if !bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return fmt.Errorf("chat execution field must be null")
	}
	return nil
}

// An empty object is the complete supported kv-transfer marker. Provider
// additions fail decode under DisallowUnknownFields.
type chatKVTransferParamsWire struct{}

type chatStopReasonWire struct {
	Text    *string
	Integer *int64
}

func (reason *chatStopReasonWire) UnmarshalJSON(raw []byte) error {
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		if len(text) == 0 || len(text) > 128 {
			return fmt.Errorf("chat stop reason string is invalid")
		}
		reason.Text = &text
		return nil
	}
	var integer int64
	if err := json.Unmarshal(raw, &integer); err == nil {
		reason.Integer = &integer
		return nil
	}
	return fmt.Errorf("chat stop reason must be a string or integer")
}

// Chat logprobs are private model-execution evidence. The neutral response
// codec recognizes their closed wire shape so strict provider decoding does
// not reject a valid response; Looper's confidence evaluator consumes the
// evidence separately from publishable response content and accounting.
type chatLogprobsWire struct {
	Content []chatTokenLogprobWire `json:"content"`
	Refusal []chatTokenLogprobWire `json:"refusal,omitempty"`
}

type chatTokenLogprobWire struct {
	Token       string                    `json:"token"`
	Logprob     float64                   `json:"logprob"`
	Bytes       []int64                   `json:"bytes,omitempty"`
	TopLogprobs []chatTopTokenLogprobWire `json:"top_logprobs"`
}

type chatTopTokenLogprobWire struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
	Bytes   []int64 `json:"bytes,omitempty"`
}

type chatUsageWire struct {
	PromptTokens            int64                            `json:"prompt_tokens"`
	CompletionTokens        int64                            `json:"completion_tokens"`
	TotalTokens             int64                            `json:"total_tokens"`
	ComputeUnits            json.RawMessage                  `json:"compute_units,omitempty"`
	PromptTokensDetails     *chatPromptTokensDetailsWire     `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *chatCompletionTokensDetailsWire `json:"completion_tokens_details,omitempty"`
	providerUsageCostWire
}

// chatPromptTokensDetailsWire keeps each cache leg's presence: a leg the
// upstream did not send is unknown, never a reported 0.
type chatPromptTokensDetailsWire struct {
	CachedTokens     *int64 `json:"cached_tokens,omitempty"`
	CacheWriteTokens *int64 `json:"cache_write_tokens,omitempty"`
	AudioTokens      int64  `json:"audio_tokens,omitempty"`
	TextTokens       int64  `json:"text_tokens,omitempty"`
	ImageTokens      int64  `json:"image_tokens,omitempty"`
}

type chatCompletionTokensDetailsWire struct {
	AcceptedPredictionTokens int64 `json:"accepted_prediction_tokens,omitempty"`
	AudioTokens              int64 `json:"audio_tokens,omitempty"`
	ReasoningTokens          int64 `json:"reasoning_tokens"`
	TextTokens               int64 `json:"text_tokens,omitempty"`
	RejectedPredictionTokens int64 `json:"rejected_prediction_tokens,omitempty"`
}

type chatErrorWire struct {
	Message string `json:"message"`
	Type    string `json:"type,omitempty"`
	Param   string `json:"param,omitempty"`
	Code    string `json:"code,omitempty"`
}

func validateChatExecutionMetadata(systemFingerprint *string) error {
	if systemFingerprint != nil && (len(*systemFingerprint) == 0 || len(*systemFingerprint) > 256) {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"invalid_upstream_execution_metadata",
			"upstream Chat system fingerprint is invalid",
			nil,
		)
	}
	return nil
}

func validateChatChoiceExtensions(choice chatChoiceWire) error {
	return validateChatOutputExtensions(choice.Message.Audio, choice.Message.LegacyFunctionCall)
}

func validateChatChunkChoiceExtensions(choice chatChunkChoiceWire) error {
	// Neutral stream events intentionally have no token-logprob evidence slot.
	// Reject non-null evidence instead of silently dropping it during the
	// provider-to-public stream rewrite.
	if choice.Logprobs != nil {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"unsupported_upstream_stream_logprobs",
			"upstream streamed Chat log probabilities are unsupported",
			nil,
		)
	}
	return validateChatOutputExtensions(choice.Delta.Audio, choice.Delta.LegacyFunctionCall)
}

func validateChatOutputExtensions(
	audio *chatAudioOutputWire,
	legacyFunctionCall *chatLegacyCallWire,
) error {
	if audio != nil {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"unsupported_upstream_audio",
			"upstream Chat output audio is unsupported",
			nil,
		)
	}
	if legacyFunctionCall != nil {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"unsupported_upstream_function_call",
			"upstream legacy Chat function calls are unsupported",
			nil,
		)
	}
	return nil
}
