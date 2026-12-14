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
	"io"
	"sort"
	"strings"
	"sync"

	logging "github.com/atlasfutures/semantic-router/rayline-core/diagnostics"
	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

type chatStreamDecoder struct {
	streamState
	framer             sseFramer
	contentIndexes     map[chatContentKey]int
	nextContentIndexes map[int]int
	// upstreamProvider and sourceStop are what the upstream said about itself:
	// which provider served the turn and what it named the stop. Neither is a
	// client contract; both are stamped on the neutral events so the Router can
	// attribute a turn it only ever sees as a stream.
	upstreamProvider string
	sourceStop       string
	// upstreamServiceTier is the service_tier a chunk named: the tier the
	// upstream served the turn at.
	upstreamServiceTier string
	// providerStop and stopDetails are the chunk-stated stop telemetry
	// (native_finish_reason, stop_details); see llmprotocol.StopDetails.
	providerStop string
	stopDetails  *llmprotocol.StopDetails
}

type chatContentKey struct {
	item int
	kind llmprotocol.ContentKind
}
type chatStreamEncoder struct {
	streamState
	itemStarted bool
	toolIndexes map[string]int
	// claudeItems is how many anthropic-claude-v1 items this stream has
	// minted: the next item's index. OpenRouter keys items by index, so each
	// block takes the next one. claudeItemIndexes is the index each thinking
	// block's fragments share; reasoningText is a block's text so far when
	// the encoder must wait for the signature to mint its item
	// (stream_chat_claude_reasoning.go).
	claudeItems       int
	claudeItemIndexes map[streamContentKey]int
	reasoningText     map[streamContentKey]*strings.Builder

	// reportedDrops are the count-undeliverable reasons this encoder has
	// logged, so one turn is one line.
	reportedDrops map[string]struct{}
}

func (OpenAIChatCodec) NewDecoder(context llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamDecoder {
	return newStateDiagnosticDecoder(&chatStreamDecoder{
		streamState:        streamState{context: context, policy: policy},
		framer:             newSSEFramer(policy.Limits.SSEFrameBytes),
		contentIndexes:     make(map[chatContentKey]int),
		nextContentIndexes: make(map[int]int),
	}, policy)
}

func (OpenAIChatCodec) NewEncoder(context llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamEncoder {
	return &chatStreamEncoder{streamState: streamState{context: context, policy: policy}, toolIndexes: make(map[string]int)}
}

// chatChunkWire always writes choices: the include_usage chunk carries
// "choices": [] beside usage (encodeChatStreamFrame), as OpenAI's does.
//
// Rayline is this Router's own member (stream_rayline_truncated.go). It is raw
// on the way in so that whatever an upstream puts under the name -- a boolean,
// a number, a shape of its own -- is carried as bytes and discarded, never
// decoded and never a reason to fail the stream.
type chatChunkWire struct {
	ID                string                    `json:"id"`
	Object            string                    `json:"object,omitempty"`
	Created           int64                     `json:"created,omitempty"`
	Model             string                    `json:"model,omitempty"`
	Choices           []chatChunkChoiceWire     `json:"choices"`
	Usage             *chatUsageWire            `json:"usage,omitempty"`
	Provider          *string                   `json:"provider,omitempty"`
	Moderation        json.RawMessage           `json:"moderation,omitempty"`
	Obfuscation       string                    `json:"obfuscation,omitempty"`
	Error             *chatErrorWire            `json:"error,omitempty"`
	Rayline           json.RawMessage           `json:"rayline,omitempty"`
	ServiceTier       *chatServiceTierWire      `json:"service_tier,omitempty"`
	SystemFingerprint *string                   `json:"system_fingerprint,omitempty"`
	PromptLogprobs    *chatNullOnlyWire         `json:"prompt_logprobs,omitempty"`
	PromptTokenIDs    []int64                   `json:"prompt_token_ids,omitempty"`
	PromptText        *chatNullOnlyWire         `json:"prompt_text,omitempty"`
	KVTransferParams  *chatKVTransferParamsWire `json:"kv_transfer_params,omitempty"`
	ECTransferParams  *chatNullOnlyWire         `json:"ec_transfer_params,omitempty"`
	Metrics           *chatNullOnlyWire         `json:"metrics,omitempty"`
	DoRemoteDecode    *bool                     `json:"do_remote_decode,omitempty"`
	DoRemotePrefill   *bool                     `json:"do_remote_prefill,omitempty"`
	RemoteBlockIDs    []int64                   `json:"remote_block_ids,omitempty"`
	RemoteEngineID    *string                   `json:"remote_engine_id,omitempty"`
	RemoteHost        *string                   `json:"remote_host,omitempty"`
	RemotePort        *int64                    `json:"remote_port,omitempty"`
}

func (wire chatChunkWire) hasLegacyKVTransferMetadata() bool {
	return wire.DoRemoteDecode != nil || wire.DoRemotePrefill != nil || wire.RemoteBlockIDs != nil ||
		wire.RemoteEngineID != nil || wire.RemoteHost != nil || wire.RemotePort != nil
}

func (wire chatChunkWire) hasTokenizedToolArguments() bool {
	for _, choice := range wire.Choices {
		for _, call := range choice.Delta.ToolCalls {
			if call.Function.TokenizedArguments != nil {
				return true
			}
		}
	}
	return false
}

type chatChunkChoiceWire struct {
	Index        int                `json:"index"`
	Delta        chatChunkDeltaWire `json:"delta"`
	FinishReason *string            `json:"finish_reason"`
	// NativeFinishReason is OpenRouter's: the serving provider's own reason,
	// beside the OpenAI-vocabulary finish_reason it maps it to.
	NativeFinishReason *string `json:"native_finish_reason,omitempty"`
	// StopDetails is Anthropic's structured stop reason, where it is passed
	// through. With NativeFinishReason it is refusal telemetry (see
	// llmprotocol.StopDetails).
	StopDetails   json.RawMessage     `json:"stop_details,omitempty"`
	Logprobs      *chatLogprobsWire   `json:"logprobs,omitempty"`
	StopReason    *chatStopReasonWire `json:"stop_reason,omitempty"`
	TokenIDs      []int64             `json:"token_ids,omitempty"`
	RoutedExperts *chatNullOnlyWire   `json:"routed_experts,omitempty"`
}

type chatChunkDeltaWire struct {
	Role               string                  `json:"role,omitempty"`
	Content            *string                 `json:"content,omitempty"`
	Reasoning          *string                 `json:"reasoning_content,omitempty"`
	AlternateReasoning *string                 `json:"reasoning,omitempty"`
	ReasoningDetails   json.RawMessage         `json:"reasoning_details,omitempty"`
	Refusal            *string                 `json:"refusal,omitempty"`
	Audio              *chatAudioOutputWire    `json:"audio,omitempty"`
	LegacyFunctionCall *chatLegacyCallWire     `json:"function_call,omitempty"`
	ToolCalls          []chatChunkToolCallWire `json:"tool_calls,omitempty"`
	Annotations        []chatAnnotationWire    `json:"annotations,omitempty"`
}

type chatChunkToolCallWire struct {
	Index    int                  `json:"index"`
	ID       string               `json:"id,omitempty"`
	Type     string               `json:"type,omitempty"`
	Function chatFunctionCallWire `json:"function"`
}

func (decoder *chatStreamDecoder) Push(chunk []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if err := decoder.observeProviderStreamBytes(chunk); err != nil {
		return nil, nil, err
	}
	frames, err := decoder.framer.Push(chunk)
	if err != nil {
		return nil, nil, err
	}
	var events []llmprotocol.Event
	var diagnostics llmprotocol.Diagnostics
	for _, frame := range frames {
		decoded, frameDiagnostics, decodeErr := decoder.pushFrame(frame)
		events = append(events, decoded...)
		diagnostics = appendDiagnostics(diagnostics, frameDiagnostics, decoder.policy.Limits.Diagnostics)
		if decodeErr != nil {
			return events, diagnostics, decodeErr
		}
	}
	return events, diagnostics, nil
}

// pushFrame stamps every event it produces with what the upstream has said
// about itself so far. The provider name and the upstream stop string arrive on
// chunks, and the Router reads them off the reconstructed response.
func (decoder *chatStreamDecoder) pushFrame(frame []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events, diagnostics, err := decoder.decodeProviderFrame(frame)
	for index := range events {
		if events[index].Type == llmprotocol.EventKeepalive {
			continue
		}
		if decoder.upstreamProvider != "" {
			events[index].UpstreamProvider = decoder.upstreamProvider
		}
		if decoder.upstreamServiceTier != "" {
			events[index].UpstreamServiceTier = decoder.upstreamServiceTier
		}
		if decoder.sourceStop != "" {
			events[index].SourceStopReason = decoder.sourceStop
		}
		if decoder.providerStop != "" {
			events[index].ProviderStopReason = decoder.providerStop
		}
		if decoder.stopDetails != nil {
			events[index].StopDetails = decoder.stopDetails
		}
	}
	return events, diagnostics, err
}

func (decoder *chatStreamDecoder) decodeProviderFrame(frame []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	parsed, err := decoder.parseProviderSSEFrame(frame)
	if err != nil {
		return nil, nil, err
	}
	if parsed.commentOnly() {
		return decoder.keepalive()
	}
	if !parsed.HasData {
		return nil, nil, nil
	}
	if decoder.terminal {
		return nil, nil, invalidProviderResponse("stream_event_after_terminal", "Chat stream emitted data after its terminal sentinel")
	}
	if sentinelCutShort(parsed.Data) {
		// The bytes stopped inside the sentinel. It is not a document to
		// decode -- doing so reported a transport cut as malformed upstream
		// JSON and cost the turn its terminal and its count -- and the bytes
		// that never came would have completed it.
		return nil, nil, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable, upstreamFrameCutCode,
			"upstream Chat stream ends inside its terminal sentinel", io.ErrUnexpectedEOF,
		)
	}
	if bytes.Equal(bytes.TrimSpace(parsed.Data), []byte("[DONE]")) {
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventResponseCompleted, StopReason: decoder.stop, Usage: &decoder.usage})
		if err != nil {
			// A refused terminal is no event: handing back its zero value
			// beside the error would reach the encoder as an unknown event
			// and hide the error that refused it.
			return nil, nil, err
		}
		return []llmprotocol.Event{event}, nil, nil
	}
	var chunk chatChunkWire
	if err := decodeProviderWire(parsed.Data, &chunk, decoder.policy); err != nil {
		return nil, nil, err
	}
	if err := validateChatStreamChunk(chunk); err != nil {
		return nil, nil, err
	}
	if err := decoder.observeProviderIdentity(chunk.ID, chunk.Model); err != nil {
		return nil, nil, err
	}
	decoder.observeUpstreamAttribution(chunk)
	if chunk.Error != nil {
		failure := chatStreamFailureEvent(chunk.Error)
		failure.UpstreamResponseID = chunk.ID
		event, err := decoder.next(failure)
		if err != nil {
			return nil, nil, err
		}
		return []llmprotocol.Event{event}, nil, nil
	}
	events, diagnostics, err := decoder.decodeChunkEvents(chunk)
	diagnostics = decoder.appendProviderChunkDiagnostics(chunk, diagnostics)
	return events, diagnostics, err
}

// observeUpstreamAttribution keeps the last non-empty value of each. A provider
// that names itself once names itself for the turn, and a finish reason only
// arrives on the chunk that ends the choice.
func (decoder *chatStreamDecoder) observeUpstreamAttribution(chunk chatChunkWire) {
	if chunk.Provider != nil && *chunk.Provider != "" {
		decoder.upstreamProvider = *chunk.Provider
	}
	if chunk.ServiceTier != nil && *chunk.ServiceTier != "" {
		decoder.upstreamServiceTier = string(*chunk.ServiceTier)
	}
	for _, choice := range chunk.Choices {
		if choice.FinishReason != nil && *choice.FinishReason != "" {
			decoder.sourceStop = *choice.FinishReason
		}
		if choice.NativeFinishReason != nil && *choice.NativeFinishReason != "" {
			decoder.providerStop = boundStopTelemetry(*choice.NativeFinishReason)
		}
		if details := decodeStopDetails(choice.StopDetails); details != nil {
			decoder.stopDetails = details
		}
	}
}

func (decoder *chatStreamDecoder) appendProviderChunkDiagnostics(
	chunk chatChunkWire,
	diagnostics llmprotocol.Diagnostics,
) llmprotocol.Diagnostics {
	if chunk.hasTokenizedToolArguments() {
		appendProviderFieldOmission(
			&diagnostics, decoder.policy, llmprotocol.OpenAIChatV1,
			"choices.delta.tool_calls.function.TokenizedArguments",
			"provider tokenization metadata is not model output",
		)
	}
	if chunk.hasLegacyKVTransferMetadata() {
		appendProviderFieldOmission(
			&diagnostics, decoder.policy, llmprotocol.OpenAIChatV1,
			"stream.kv_transfer", "provider KV-transfer metadata is not model output",
		)
	}
	if len(chunk.Moderation) > 0 && !bytes.Equal(bytes.TrimSpace(chunk.Moderation), []byte("null")) {
		appendProviderFieldOmission(
			&diagnostics, decoder.policy, llmprotocol.OpenAIChatV1,
			"stream.moderation", "moderation metadata has no protocol-neutral representation",
		)
	}
	return diagnostics
}

func validateChatStreamChunk(chunk chatChunkWire) error {
	if err := validateChatStreamEnvelope(chunk); err != nil {
		return err
	}
	if len(chunk.Choices) > 1 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"stream_multiple_choices",
			"streaming multiple choices is unsupported",
			nil,
		)
	}
	for _, choice := range chunk.Choices {
		if choice.FinishReason != nil && !validChatFinishReason(*choice.FinishReason) {
			return invalidProviderResponse("invalid_chat_finish_reason", "Chat finish reason is not recognized")
		}
		if err := validateChatChunkChoiceExtensions(choice); err != nil {
			return err
		}
		seenToolIndexes := make(map[int]struct{}, len(choice.Delta.ToolCalls))
		for _, call := range choice.Delta.ToolCalls {
			if call.Index < 0 {
				return invalidProviderResponse("invalid_stream_tool_index", "Chat stream tool index must be non-negative")
			}
			if _, duplicate := seenToolIndexes[call.Index]; duplicate {
				return invalidProviderResponse("duplicate_stream_tool_index", "Chat stream tool indexes must be unique within a chunk")
			}
			seenToolIndexes[call.Index] = struct{}{}
		}
	}
	return nil
}

func validateChatStreamEnvelope(chunk chatChunkWire) error {
	if chunk.Object != "" && chunk.Object != "chat.completion.chunk" {
		return invalidProviderResponse("invalid_chat_stream_object", "Chat stream object must be chat.completion.chunk")
	}
	if chunk.Error != nil {
		return validateTransportErrorDetails(chunk.Error.Type, chunk.Error.Message)
	}
	return validateChatExecutionMetadata(chunk.SystemFingerprint)
}

func chatStreamFailureEvent(wire *chatErrorWire) llmprotocol.Event {
	return llmprotocol.Event{
		Type: llmprotocol.EventResponseFailed,
		Error: &llmprotocol.ProtocolError{
			Category: decodeProviderErrorCategory(wire.Type, wire.Code),
			Code:     wire.Code, Message: wire.Message, Parameter: wire.Param,
		},
		StopReason:     llmprotocol.StopError,
		Failure:        llmprotocol.FailureTransport,
		UpstreamStated: true,
	}
}

func (decoder *chatStreamDecoder) decodeChunkEvents(chunk chatChunkWire) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events := make([]llmprotocol.Event, 0, 8)
	if !decoder.started {
		event, nextErr := decoder.next(llmprotocol.Event{Type: llmprotocol.EventResponseStarted, ResponseID: chunk.ID, Model: chunk.Model})
		if nextErr != nil {
			return nil, nil, nextErr
		}
		events = append(events, event)
	}
	for _, choice := range chunk.Choices {
		choiceEvents, choiceErr := decoder.decodeChoice(choice)
		if choiceErr != nil {
			return nil, nil, choiceErr
		}
		events = append(events, choiceEvents...)
	}
	if chunk.Usage != nil {
		usage := decodeChatUsage(*chunk.Usage)
		event, nextErr := decoder.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &usage})
		if nextErr != nil {
			return nil, nil, nextErr
		}
		events = append(events, event)
	}
	return events, nil, nil
}

func (decoder *chatStreamDecoder) decodeChoice(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if choice.Index != 0 {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "stream_multiple_choices", "streaming multiple choices is unsupported", nil)
	}
	if decoder.completedItems[choice.Index] && chatChunkDeltaIsEmpty(choice.Delta) {
		decoder.observeRepeatedFinishReason(choice.FinishReason, choice.NativeFinishReason)
		return nil, nil
	}
	events, err := decoder.decodeChoiceTextEvents(choice)
	if err != nil {
		return nil, err
	}
	toolEvents, err := decoder.decodeToolCalls(choice.Delta.ToolCalls)
	if err != nil {
		return nil, err
	}
	events = append(events, toolEvents...)
	completed, err := decoder.completeChoice(choice.FinishReason, choice.NativeFinishReason)
	return append(events, completed...), err
}

func (decoder *chatStreamDecoder) decodeChoiceTextEvents(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	events := make([]llmprotocol.Event, 0, 5)
	if chatChoiceNeedsItem(choice) && !decoder.items[choice.Index] {
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: choice.Index, Role: llmprotocol.RoleAssistant})
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
	for _, create := range decoder.chatChoiceEventFactories(choice) {
		event, err := create()
		if err != nil {
			return nil, err
		}
		if event != nil {
			events = append(events, event...)
		}
	}
	return events, nil
}

// chatChunkDeltaIsEmpty reports whether a delta adds nothing to the item it
// names. OpenRouter repeats the finished choice on the chunk that carries
// usage, with a role and an empty content string and nothing else. Reading
// that as a delta ends the stream one frame before the client receives its
// usage and stop, so an empty delta on a choice that has already finished is a
// no-op. A delta that carries anything is still a lifecycle error.
func chatChunkDeltaIsEmpty(delta chatChunkDeltaWire) bool {
	return emptyChatDeltaText(delta.Content) && emptyChatDeltaText(delta.Reasoning) &&
		emptyChatDeltaText(delta.AlternateReasoning) && emptyChatDeltaText(delta.Refusal) &&
		!chatDeltaHasReasoningDetails(delta) &&
		delta.Audio == nil && delta.LegacyFunctionCall == nil &&
		len(delta.ToolCalls) == 0 && len(delta.Annotations) == 0
}

func emptyChatDeltaText(text *string) bool {
	return text == nil || *text == ""
}

// observeRepeatedFinishReason ingests the finish reason the trailing chunk
// repeats. Repeating the same outcome is what OpenRouter does. A different one
// is kept out rather than refused: this chunk arrives after the client already
// holds the content, so failing here would poison a stream that was served,
// which is the failure this whole change removes. The first reason wins and
// the disagreement is logged.
func (decoder *chatStreamDecoder) observeRepeatedFinishReason(reason, native *string) {
	if reason == nil {
		return
	}
	trailing := decoder.choiceStop(*reason, native)
	if trailing == decoder.stop {
		return
	}
	reportChangedFinishReason(decoder.stop, trailing)
}

// reportedFinishReasonChanges keeps one line per distinct pair per process. The
// set of stop reasons is closed and small, so every disagreement is still
// named while a provider that always does this cannot flood the log.
var reportedFinishReasonChanges sync.Map

// reportChangedFinishReason names the two reasons and nothing else. Stop
// reasons are a closed vocabulary; no response content passes through here.
func reportChangedFinishReason(first, trailing llmprotocol.StopReason) {
	key := string(first) + ">" + string(trailing)
	if _, seen := reportedFinishReasonChanges.LoadOrStore(key, struct{}{}); seen {
		return
	}
	logging.ComponentWarnEvent("protocolcodec", "stream_finish_reason_changed", map[string]interface{}{
		"first":    string(first),
		"trailing": string(trailing),
	})
}

// An empty string is not model output. A provider that always sends a field
// fills it with one, and reading that as a delta opens a content block that
// never receives a delta. On a thinking arm, where every reasoning chunk also
// carries content:"", it opens one such block per token. So a block is opened
// only by text that says something.
func chatChoiceNeedsItem(choice chatChunkChoiceWire) bool {
	return !emptyChatDeltaText(choice.Delta.Content) || len(choice.Delta.Annotations) > 0 ||
		!emptyChatDeltaText(choice.Delta.Reasoning) || !emptyChatDeltaText(choice.Delta.AlternateReasoning) ||
		chatDeltaHasReasoningDetails(choice.Delta) || choice.Delta.Refusal != nil
}

// chatDeltaHasReasoningDetails reports whether a delta carries a non-empty
// reasoning_details fragment. A malformed one is not model output and is
// treated as absent.
func chatDeltaHasReasoningDetails(delta chatChunkDeltaWire) bool {
	details, valid := decodeReasoningDetailsArray(delta.ReasoningDetails)
	return valid && details != nil
}

type chatEventFactory func() ([]llmprotocol.Event, error)

// chatChoiceEventFactories orders the deltas one chunk carries. Reasoning
// goes first, so a chunk that ends the reasoning and starts the answer opens
// the reasoning block ahead of the text, as the buffered decoder orders them.
// Across chunks the order is the order of arrival: bytes already sent cannot
// be moved, so reasoning that resumes after text has started becomes a further
// reasoning block after that text, as Messages interleaved thinking does.
func (decoder *chatStreamDecoder) chatChoiceEventFactories(choice chatChunkChoiceWire) []chatEventFactory {
	return []chatEventFactory{
		func() ([]llmprotocol.Event, error) { return decoder.decodeReasoningDelta(choice) },
		func() ([]llmprotocol.Event, error) { return decoder.decodeContentDelta(choice) },
		func() ([]llmprotocol.Event, error) { return decoder.decodeAnnotations(choice) },
		func() ([]llmprotocol.Event, error) { return decoder.decodeRefusalDelta(choice) },
	}
}

func (decoder *chatStreamDecoder) decodeContentDelta(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if emptyChatDeltaText(choice.Delta.Content) {
		return nil, nil
	}
	content := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: *choice.Delta.Content}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventOutputTextDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentText),
		Delta:        *choice.Delta.Content, Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

// decodeReasoningDelta reads a chunk's reasoning text and its
// reasoning_details fragment into one reasoning delta. A fragment with no text
// beside it -- a signature, an encrypted blob -- is a delta with no text,
// as an Anthropic signature_delta is.
func (decoder *chatStreamDecoder) decodeReasoningDelta(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	reasoning := choice.Delta.Reasoning
	if emptyChatDeltaText(reasoning) {
		reasoning = choice.Delta.AlternateReasoning
	}
	var details json.RawMessage
	if chatDeltaHasReasoningDetails(choice.Delta) {
		details, _ = decodeReasoningDetailsArray(choice.Delta.ReasoningDetails)
	}
	if emptyChatDeltaText(reasoning) && details == nil {
		return nil, nil
	}
	text := ""
	if !emptyChatDeltaText(reasoning) {
		text = *reasoning
	}
	content := llmprotocol.Content{
		Kind: llmprotocol.ContentReasoning, Text: text, Reasoning: llmprotocol.ReasoningScopeText,
		Extensions: reasoningDetailsFields(details),
	}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventReasoningDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentReasoning),
		Delta:        text, Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

func (decoder *chatStreamDecoder) decodeRefusalDelta(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if choice.Delta.Refusal == nil {
		return nil, nil
	}
	content := llmprotocol.Content{Kind: llmprotocol.ContentRefusal, Text: *choice.Delta.Refusal}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventOutputTextDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentRefusal),
		Delta:        *choice.Delta.Refusal, Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

func (decoder *chatStreamDecoder) decodeAnnotations(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if len(choice.Delta.Annotations) == 0 {
		return nil, nil
	}
	citations, err := decodeChatAnnotations(choice.Delta.Annotations)
	if err != nil {
		return nil, err
	}
	content := llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: citations}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventOutputTextDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentText), Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

func (decoder *chatStreamDecoder) chatContentIndex(itemIndex int, kind llmprotocol.ContentKind) int {
	lookup := chatContentKey{item: itemIndex, kind: kind}
	if index, found := decoder.contentIndexes[lookup]; found {
		return index
	}
	index := decoder.nextContentIndexes[itemIndex]
	decoder.nextContentIndexes[itemIndex] = index + 1
	decoder.contentIndexes[lookup] = index
	return index
}

func (decoder *chatStreamDecoder) decodeToolCalls(calls []chatChunkToolCallWire) ([]llmprotocol.Event, error) {
	events := make([]llmprotocol.Event, 0, len(calls)*2)
	for _, call := range calls {
		if call.Type != "" && call.Type != "function" {
			return nil, llmprotocol.NewError(
				llmprotocol.ErrorUnsupportedFeature,
				"unsupported_tool_call",
				"only function tool calls enter the model protocol",
				nil,
			)
		}
		itemIndex := call.Index + 1
		if !decoder.items[itemIndex] {
			started, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: itemIndex, Role: llmprotocol.RoleAssistant, ToolCall: &llmprotocol.ToolCall{ID: call.ID, Name: call.Function.Name}})
			if err != nil {
				return nil, err
			}
			events = append(events, started)
		}
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventToolCallDelta, ItemIndex: itemIndex, ToolCall: &llmprotocol.ToolCall{ID: call.ID, Name: call.Function.Name, Arguments: call.Function.Arguments}})
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
	return events, nil
}

func (decoder *chatStreamDecoder) completeChoice(reason, native *string) ([]llmprotocol.Event, error) {
	if reason == nil {
		return nil, nil
	}
	decoder.stop = decoder.choiceStop(*reason, native)
	if len(decoder.items) == 0 {
		if decoder.stop == llmprotocol.StopToolCall {
			return nil, invalidProviderResponse("stream_tool_output_missing", "Chat stream ended with tool_calls but emitted no tool call")
		}
		// The stream ended without a single content delta: the model spent
		// the turn on a stop token. An item still opens and closes, because
		// the turn happened and its stop reason and usage belong to it, but
		// it names no content. Naming a text content here is what made every
		// such turn reach the client as an empty text block, which reads as
		// an answer the model never gave.
		started, err := decoder.next(llmprotocol.Event{
			Type: llmprotocol.EventOutputItemStarted, ItemIndex: 0,
			Role: llmprotocol.RoleAssistant,
		})
		if err != nil {
			return nil, err
		}
		completed, err := decoder.next(llmprotocol.Event{
			Type: llmprotocol.EventOutputItemCompleted, ItemIndex: 0, StopReason: decoder.stop,
		})
		return []llmprotocol.Event{started, completed}, err
	}
	active := make([]int, 0, len(decoder.items))
	for itemIndex := range decoder.items {
		if !decoder.completedItems[itemIndex] {
			active = append(active, itemIndex)
		}
	}
	sort.Ints(active)
	events := make([]llmprotocol.Event, 0, len(active))
	for _, itemIndex := range active {
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: itemIndex, StopReason: decoder.stop})
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
	return events, nil
}

// choiceStop maps a choice's finish reason, then lets a tool call the stream
// carried win over an end-of-turn reason (chatToolCallStop).
func (decoder *chatStreamDecoder) choiceStop(reason string, native *string) llmprotocol.StopReason {
	stop := decodeChatChoiceStop(reason, native)
	for _, kind := range decoder.itemKinds {
		if kind == llmprotocol.ContentToolCall {
			return chatToolCallStop(stop)
		}
	}
	return stop
}

// decodeChatChoiceStop maps a choice's finish reason, letting a native length
// reason win. OpenRouter labels a tool call cut off at the output limit
// finish_reason "tool_calls" and states the provider's own reason,
// "max_output_tokens", only in native_finish_reason (recorded live from an
// OpenAI model). Read as tool_calls, the cut call's truncated arguments look
// malformed; read as the length stop it is, the turn ends as one.
func decodeChatChoiceStop(reason string, native *string) llmprotocol.StopReason {
	if native != nil && chatNativeLengthReason(*native) {
		return llmprotocol.StopMaxTokens
	}
	return decodeChatStop(reason)
}

// chatNativeLengthReason reports a provider's own reason for stopping at the
// output limit, as OpenRouter's native_finish_reason states it.
func chatNativeLengthReason(native string) bool {
	switch native {
	case "max_output_tokens", "max_tokens", "length":
		return true
	default:
		return false
	}
}

func (decoder *chatStreamDecoder) Finalize(reason error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events, diagnostics, frameErr := finalizeDecoderFrames(decoder.framer.Finalize, decoder.pushFrame, decoder.policy.Limits.Diagnostics)
	if frameErr != nil {
		return events, diagnostics, frameErr
	}
	terminalEvents, err := decoder.finalize(reason)
	// A tier stated on a chunk that emitted nothing still reaches the turn.
	for index := range terminalEvents {
		if decoder.upstreamServiceTier != "" && terminalEvents[index].Type != llmprotocol.EventKeepalive {
			terminalEvents[index].UpstreamServiceTier = decoder.upstreamServiceTier
		}
	}
	events = append(events, terminalEvents...)
	return events, diagnostics, err
}

func (encoder *chatStreamEncoder) Push(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if encoder.terminal {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already terminal", nil)
	}
	normalized, err := encoder.next(event)
	if err != nil {
		return nil, nil, err
	}
	event = normalized
	if directChatStreamEvent(event.Type) {
		return encoder.encodeDirectEvent(event)
	}
	// A provider-run web search is not something a Chat choice can show; the
	// answer that follows it is. A redacted_thinking block is carried as the
	// reasoning.encrypted item a Chat client can replay, once, when the block
	// completes (chat_claude_reasoning.go).
	if carriedAnthropicServerBlock(event.Content) != nil {
		if event.Type == llmprotocol.EventOutputItemCompleted {
			if data, ok := OpaqueReasoningData(*event.Content); ok {
				return encoder.encodeClaudeRedactedThinking(event, data)
			}
		}
		return nil, nil, nil
	}
	if event.Type == llmprotocol.EventOutputItemCompleted {
		return nil, nil, nil
	}
	chunk := chatChunkWire{ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model}
	choice := chatChunkChoiceWire{Index: 0}
	diagnostics, emitChunk, err := encoder.applyChunkEvent(event, &chunk, &choice)
	if err != nil || !emitChunk {
		return nil, diagnostics, err
	}
	if event.Type != llmprotocol.EventUsageUpdated {
		chunk.Choices = []chatChunkChoiceWire{choice}
	}
	frame, err := encodeChatStreamFrame(encoder.context, chunk)
	return [][]byte{frame}, diagnostics, err
}

func directChatStreamEvent(eventType llmprotocol.EventType) bool {
	return eventType == llmprotocol.EventResponseCompleted ||
		eventType == llmprotocol.EventResponseFailed || eventType == llmprotocol.EventProviderOpaque ||
		eventType == llmprotocol.EventKeepalive
}

func (encoder *chatStreamEncoder) applyChunkEvent(
	event llmprotocol.Event,
	chunk *chatChunkWire,
	choice *chatChunkChoiceWire,
) (llmprotocol.Diagnostics, bool, error) {
	switch event.Type {
	case llmprotocol.EventResponseStarted:
		encoder.startChatItem(choice)
	case llmprotocol.EventOutputItemStarted:
		return nil, encoder.startChatItem(choice), nil
	case llmprotocol.EventOutputTextDelta:
		applyChatTextDelta(event, choice)
	case llmprotocol.EventReasoningDelta:
		return encoder.applyChatReasoningDelta(event, choice)
	case llmprotocol.EventToolCallDelta:
		if err := encoder.applyToolCallDelta(event, choice); err != nil {
			return nil, false, err
		}
	case llmprotocol.EventUsageUpdated:
		if event.Usage == nil {
			return nil, false, llmprotocol.NewError(llmprotocol.ErrorInternal, "usage_event_invalid", "usage event is invalid", nil)
		}
		// Usage evidence is accumulated by streamState and rendered exactly once
		// from the terminal event when the public client requested it.
		return nil, false, nil
	default:
		return nil, false, nil
	}
	return nil, true, nil
}

func (encoder *chatStreamEncoder) startChatItem(choice *chatChunkChoiceWire) bool {
	if encoder.itemStarted {
		return false
	}
	choice.Delta.Role = "assistant"
	encoder.itemStarted = true
	return true
}

func applyChatTextDelta(event llmprotocol.Event, choice *chatChunkChoiceWire) {
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
		choice.Delta.Refusal = &event.Delta
	} else {
		choice.Delta.Content = &event.Delta
	}
	if event.Content != nil && len(event.Content.Citations) > 0 {
		choice.Delta.Annotations = encodeChatAnnotations(event.Content.Citations)
	}
}

func (encoder *chatStreamEncoder) applyChatReasoningDelta(
	event llmprotocol.Event,
	choice *chatChunkChoiceWire,
) (llmprotocol.Diagnostics, bool, error) {
	if event.Content != nil {
		if details, _ := reasoningDetailsOf(*event.Content); details != nil {
			choice.Delta.ReasoningDetails = details
			if event.Delta == "" {
				return nil, true, nil
			}
		}
		if event.Content.Signature != "" {
			// The block's signature, which a Messages arm sends after the
			// text: Chat has no member for it, so the block is carried as
			// the reasoning_details item a Chat client can replay
			// (stream_chat_claude_reasoning.go).
			return encoder.applyClaudeThinkingSignature(event, choice)
		}
		encoder.applyClaudeThinkingText(event, choice)
	}
	choice.Delta.Reasoning = &event.Delta
	return nil, true, nil
}

func (encoder *chatStreamEncoder) applyToolCallDelta(event llmprotocol.Event, choice *chatChunkChoiceWire) error {
	if event.ToolCall == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInternal, "tool_event_invalid", "tool event is invalid", nil)
	}
	index, found := encoder.toolIndexes[event.ToolCall.ID]
	if !found {
		index = len(encoder.toolIndexes)
		encoder.toolIndexes[event.ToolCall.ID] = index
	}
	choice.Delta.ToolCalls = []chatChunkToolCallWire{{
		Index: index, ID: event.ToolCall.ID, Type: "function",
		Function: chatFunctionCallWire{Name: event.ToolCall.Name, Arguments: event.ToolCall.Arguments},
	}}
	return nil
}

func (encoder *chatStreamEncoder) encodeDirectEvent(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	switch event.Type {
	case llmprotocol.EventResponseCompleted:
		return encoder.encodeCompletion(event)
	case llmprotocol.EventResponseFailed:
		if event.Failure == llmprotocol.FailureTruncated {
			return encoder.encodeChatTruncation(event)
		}
		encoder.terminal = true
		if event.Error == nil {
			return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "error_event_invalid", "error event is invalid", nil)
		}
		var diagnostics llmprotocol.Diagnostics
		if event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
			appendAccountingOmission(&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target, "usage", "Chat Completions error events cannot carry token usage")
		}
		frame, err := encodeSSE("", openAITransportErrorEnvelope(event.Error))
		return [][]byte{frame}, diagnostics, err
	case llmprotocol.EventProviderOpaque:
		if encoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || encoder.context.Source != encoder.context.Target {
			return nil, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "opaque_event", "opaque provider event cannot cross formats", nil)
		}
		return [][]byte{append([]byte(nil), event.Opaque...)}, nil, nil
	case llmprotocol.EventKeepalive:
		return [][]byte{sseKeepaliveComment()}, nil, nil
	default:
		return nil, nil, nil
	}
}

func (encoder *chatStreamEncoder) encodeCompletion(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	return encoder.encodeChatTerminal(event, "")
}

// encodeChatTerminal writes the three frames this format ends a turn with: the
// chunk that names the stop, the usage-only chunk where the client asked for
// one, and the sentinel. truncated, when set, is the cause a turn the Router
// ended states beside its stop (stream_rayline_truncated.go).
func (encoder *chatStreamEncoder) encodeChatTerminal(
	event llmprotocol.Event,
	truncated string,
) ([][]byte, llmprotocol.Diagnostics, error) {
	encoder.terminal = true
	var diagnostics llmprotocol.Diagnostics
	if err := appendChatStopReasonDiagnostic(&diagnostics, event.StopReason, encoder.context.Source, encoder.policy); err != nil {
		return nil, diagnostics, err
	}
	reason := encodeChatStop(event.StopReason)
	finishChunk := chatChunkWire{
		ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model,
		Choices: []chatChunkChoiceWire{{Index: 0, Delta: chatChunkDeltaWire{}, FinishReason: &reason}},
	}
	if truncated != "" {
		// Beside the stop it qualifies, on the chunk that states it: a header
		// cannot be sent once the stream has started, and a client reading the
		// stop has the cause in the same frame rather than having to correlate
		// two.
		member, err := json.Marshal(raylineChunkWire{Truncated: truncated})
		if err != nil {
			return nil, nil, err
		}
		finishChunk.Rayline = member
	}
	finishFrame, err := encodeChatStreamFrame(encoder.context, finishChunk)
	if err != nil {
		return nil, nil, err
	}
	if streamUsageRequested(encoder.context) && event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
		usageChunk := chatChunkWire{
			ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model,
			Usage: encodeChatUsage(*event.Usage, encoder.policy.PublishProviderCost),
		}
		usageFrame, err := encodeChatStreamFrame(encoder.context, usageChunk)
		if err != nil {
			return nil, nil, err
		}
		return [][]byte{finishFrame, usageFrame, []byte("data: [DONE]\n\n")}, diagnostics, nil
	}
	return [][]byte{finishFrame, []byte("data: [DONE]\n\n")}, diagnostics, nil
}

// encodeChatTruncation ends a turn the Router cut in the only terminal Chat
// Completions defines.
//
// The format has no error frame that also carries usage, and a bare error
// frame is what left every cut turn unbilled: no finish_reason, no usage, no
// [DONE], so a client could neither close the turn nor account for the
// generation the upstream charged for. So the turn ends the way the format ends
// a turn stopped at a limit -- a final chunk naming the stop, the usage chunk,
// the sentinel -- which is true of what happened: the Router stopped the model
// where it stood. Nothing here is invented; these are the same three frames
// encodeCompletion writes, from the same helpers.
//
// The stop is "length", because that is the nearest thing this format's closed
// vocabulary has to a turn infrastructure ended (encodeChatStop). Read
// literally it says the model exhausted its budget, which is true of a deadline
// and not of a connection that broke, so the cause travels beside it in one
// namespaced member and a client choosing between retrying and asking for less
// work reads that (stream_rayline_truncated.go).
// reportDroppedTruncationCount names a count this encoder could not write,
// once per turn: an encoder serves one stream, so its own memo is per stream.
func (encoder *chatStreamEncoder) reportDroppedTruncationCount(name, reason string) {
	key := name + ":" + reason
	if encoder.reportedDrops == nil {
		encoder.reportedDrops = map[string]struct{}{}
	}
	if _, seen := encoder.reportedDrops[key]; seen {
		return
	}
	encoder.reportedDrops[key] = struct{}{}
	reportUnwritableTruncationUsage(name, reason)
}

func (encoder *chatStreamEncoder) encodeChatTruncation(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	// A count the client never asked to be told is still dropped here, as it is
	// on any other terminal: the usage-only chunk is opt-in in this format
	// (streamUsageRequested). That is the client's choice rather than a
	// capability this encoder lacks, so it is named and the turn still closes.
	if event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable &&
		!streamUsageRequested(encoder.context) {
		encoder.reportDroppedTruncationCount(
			"chat", "the client did not request the stream usage chunk (stream_options.include_usage)",
		)
	}
	return encoder.encodeChatTerminal(event, event.Truncation)
}

func encodeChatStreamFrame(context llmprotocol.StreamContext, chunk chatChunkWire) ([]byte, error) {
	obfuscation, err := newStreamObfuscation(context)
	if err != nil {
		return nil, err
	}
	chunk.Obfuscation = obfuscation
	if chunk.Choices == nil {
		// OpenAI's usage chunk is "choices": [] beside usage, never without
		// the key, and strict stream schemas (opencode) refuse the chunk
		// when it is missing.
		chunk.Choices = []chatChunkChoiceWire{}
	}
	return encodeSSE("", chunk)
}

func (encoder *chatStreamEncoder) Finalize(reason error) ([][]byte, llmprotocol.Diagnostics, error) {
	if encoder.terminal {
		return nil, nil, nil
	}
	encoder.terminal = true
	if reason != nil {
		body := OpenAIChatCodec{}.EncodeTransportError(llmprotocol.TransportError{
			Error: streamFinalizationError(reason, "stream ended before completion"),
		})
		return [][]byte{append([]byte("data: "), append(body, []byte("\n\n")...)...)}, nil, nil
	}
	return [][]byte{[]byte("data: [DONE]\n\n")}, nil, nil
}
