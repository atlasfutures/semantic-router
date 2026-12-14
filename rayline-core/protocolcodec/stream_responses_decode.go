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
	"strings"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

func (decoder *responsesStreamDecoder) decodeResponsesLifecycleEvent(
	event llmprotocol.Event,
	wire responsesEventWire,
	frame []byte,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	switch wire.Type {
	case "response.created", "response.queued", "response.in_progress":
		if decoder.started {
			return nil, nil, nil
		}
		applyResponsesStart(&event, wire)
	case "response.completed", "response.incomplete":
		decoder.applyResponsesCompletion(&event, wire)
	case "response.failed":
		applyResponseFailure(&event, wire)
	case "error":
		applyResponsesTransportFailure(&event, wire)
	case "response.content_part.added", "response.content_part.done",
		"response.output_text.done", "response.refusal.done",
		"response.reasoning_summary_part.added", "response.reasoning_summary_part.done",
		"response.reasoning_summary_text.done", "response.reasoning_text.done":
		return nil, nil, nil
	case "response.function_call_arguments.done":
		index := responsesWireOutputIndex(wire)
		unstreamed := len(decoder.toolArguments[index]) == 0
		if err := decoder.validateResponsesToolDone(wire); err != nil {
			return nil, nil, err
		}
		if !unstreamed {
			return nil, nil, nil
		}
		// Some servers (LM Studio) send a call's arguments only here, with no
		// delta. They go on as the call's one argument delta, the event every
		// client encoder writes arguments from: a Chat client is otherwise
		// sent finish_reason "tool_calls" and no call. The check above has
		// already proved them a JSON object and stored them as the call's
		// arguments; the delta appends them, so that copy is cleared first.
		decoder.toolArguments[index] = nil
		wire.Delta = wire.Arguments
		if err := decoder.applyResponsesToolDelta(&event, wire); err != nil {
			return nil, nil, err
		}
		return decoder.emitResponsesEvent(event)
	case "response.web_search_call.in_progress", "response.web_search_call.searching",
		"response.web_search_call.completed":
		// A web search's progress is not carried: the item's added and done
		// events carry what a client needs, and the done item holds the
		// query and sources.
		return nil, nil, nil
	default:
		if err := decoder.applyUnknownResponsesEvent(&event, frame); err != nil {
			return nil, nil, err
		}
	}
	return decoder.emitResponsesEvent(event)
}

func (decoder *responsesStreamDecoder) validateResponsesToolDone(wire responsesEventWire) error {
	index := responsesWireOutputIndex(wire)
	call := decoder.toolCalls[index]
	// The event's name is not in the published schema and some servers (LM
	// Studio) leave it out: the call keeps the name its added event gave it,
	// which that event must carry. An absent, null or empty name says
	// nothing; any other must agree.
	if wire.Name != "" && wire.Name != call.Name {
		return invalidProviderResponse("stream_tool_identity_mismatch", "Responses function-call done event changed the tool name")
	}
	arguments := decoder.toolArguments[index]
	if len(arguments) == 0 {
		if !isJSONObject([]byte(wire.Arguments), decoder.policy.Limits.JSONDepth) {
			return invalidProviderResponse("invalid_stream_tool_arguments", "Responses function-call done arguments must be a JSON object")
		}
		decoder.toolArguments[index] = []byte(wire.Arguments)
		decoder.toolArgumentsDone[index] = true
		return nil
	}
	if string(arguments) != wire.Arguments && !settledArguments(arguments, wire.Arguments, decoder.policy.Limits.JSONDepth) {
		return invalidProviderResponse("stream_tool_arguments_mismatch", "Responses function-call done arguments do not match streamed arguments")
	}
	decoder.toolArgumentsDone[index] = true
	return nil
}

func applyResponsesStart(event *llmprotocol.Event, wire responsesEventWire) {
	event.Type = llmprotocol.EventResponseStarted
	if wire.Response != nil {
		event.ResponseID, event.Model = wire.Response.ID, wire.Response.Model
	}
}

func (decoder *responsesStreamDecoder) applyResponsesItemStart(event *llmprotocol.Event, wire responsesEventWire) error {
	event.Type = llmprotocol.EventOutputItemStarted
	if len(wire.Item) == 0 {
		return nil
	}
	item, err := decodeResponsesItemWire(wire.Item, decoder.policy, true)
	if err != nil {
		return err
	}
	if err := validateResponsesOutputItemResource(wire.Item, item, decoder.policy.Limits); err != nil {
		return err
	}
	if item.Status != "" && item.Status != "in_progress" {
		return invalidProviderResponse(
			"stream_item_status_mismatch",
			"Responses output item added event requires in_progress status",
		)
	}
	event.ItemID = item.ID
	decoder.itemTypes[responsesWireOutputIndex(wire)] = item.Type
	event.Role = llmprotocol.RoleAssistant
	if item.Type == "function_call" {
		// An added item's "{}" is a start placeholder (this codec's Responses
		// encoder writes one for every call it opens from a Messages stream),
		// not the call's arguments: the deltas or the done event carry those.
		// It is not passed on, so a call with no delta gets its done
		// arguments as its one delta, and a client that adds the deltas to
		// the added item's arguments does not assemble "{}" twice.
		arguments := item.Arguments
		if strings.TrimSpace(arguments) == "{}" {
			arguments = ""
		}
		event.ToolCall = &llmprotocol.ToolCall{ID: item.CallID, Name: item.Name, Arguments: arguments, Namespace: item.Namespace}
	} else if item.Type == "reasoning" {
		event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentReasoning}
	} else if item.Type == "image_generation_call" {
		event.Content = &llmprotocol.Content{
			Kind:           llmprotocol.ContentGeneratedImage,
			GeneratedImage: decodeResponsesGeneratedImage(item),
		}
	} else if item.Type == "web_search_call" {
		content := webSearchCallContent(item)
		event.Content = &content
	}
	return nil
}

func (decoder *responsesStreamDecoder) applyResponsesToolDelta(event *llmprotocol.Event, wire responsesEventWire) error {
	event.Type = llmprotocol.EventToolCallDelta
	call := decoder.toolCalls[responsesWireOutputIndex(wire)]
	if len(wire.Item) > 0 {
		item, err := decodeResponsesItemWire(wire.Item, decoder.policy, true)
		if err != nil {
			return err
		}
		if item.CallID != "" {
			call.ID = item.CallID
		}
	}
	if wire.Name != "" {
		call.Name = wire.Name
	}
	call.Arguments = wire.Delta
	event.ToolCall = &call
	return nil
}

func (decoder *responsesStreamDecoder) applyResponsesCompletion(event *llmprotocol.Event, wire responsesEventWire) {
	event.Type = llmprotocol.EventResponseCompleted
	event.StopReason = llmprotocol.StopEndTurn
	if wire.Type == "response.completed" && decoder.hasCompletedToolCall() {
		event.StopReason = llmprotocol.StopToolCall
	}
	if wire.Type == "response.incomplete" {
		event.StopReason = llmprotocol.StopUnknown
		if wire.Response != nil && wire.Response.IncompleteDetails != nil {
			switch wire.Response.IncompleteDetails.Reason {
			case "max_output_tokens":
				event.StopReason = llmprotocol.StopMaxTokens
			case "content_filter":
				event.StopReason = llmprotocol.StopContentFilter
			}
		}
	}
	if wire.Response != nil && wire.Response.Usage != nil {
		usage := decodeResponsesUsage(*wire.Response.Usage)
		event.Usage = &usage
	}
	if wire.Response != nil {
		event.UpstreamServiceTier = responsesServedTier(wire.Response.ServiceTier)
	}
}

func (decoder *responsesStreamDecoder) hasCompletedToolCall() bool {
	for index, itemType := range decoder.itemTypes {
		if itemType == "function_call" && decoder.completedItems[index] {
			return true
		}
	}
	return false
}

func (decoder *responsesStreamDecoder) applyUnknownResponsesEvent(event *llmprotocol.Event, frame []byte) error {
	if decoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || decoder.context.Source != decoder.context.Target {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unknown_stream_event", "Responses stream event is unsupported", nil)
	}
	event.Type, event.Opaque = llmprotocol.EventProviderOpaque, append([]byte(nil), frame...)
	return nil
}

func (decoder *responsesStreamDecoder) emitResponsesEvent(
	event llmprotocol.Event,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if event.UpstreamServiceTier == "" && event.Type != llmprotocol.EventKeepalive {
		event.UpstreamServiceTier = decoder.upstreamServiceTier
	}
	normalized, err := decoder.next(event)
	if err != nil {
		return nil, nil, err
	}
	return []llmprotocol.Event{normalized}, nil, nil
}

func (decoder *responsesStreamDecoder) applyResponseAnnotation(
	event *llmprotocol.Event, wire responsesEventWire,
) error {
	if wire.Annotation == nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_missing", "Responses citation event is missing its annotation", nil)
	}
	outputIndex := responsesWireOutputIndex(wire)
	itemID, itemFound := decoder.itemIDs[outputIndex]
	if !itemFound || wire.ItemID == "" || wire.ItemID != itemID {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_item", "Responses citation event does not match its active output item", nil)
	}
	if wire.ContentIndex == nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_content_index", "Responses citation event is missing its content index", nil)
	}
	key := streamContentKey{item: outputIndex, content: *wire.ContentIndex}
	expected := decoder.nextAnnotationIndexes[key]
	if wire.AnnotationIndex == nil || *wire.AnnotationIndex != expected {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_index", "Responses citation indexes must be monotonic and contiguous", nil)
	}
	citations, err := decodeResponsesAnnotations([]responsesAnnotationWire{*wire.Annotation})
	if err != nil {
		return err
	}
	event.Type = llmprotocol.EventOutputTextDelta
	event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: citations}
	decoder.nextAnnotationIndexes[key] = expected + 1
	return nil
}

func (decoder *responsesStreamDecoder) applyCompletedResponseItem(
	event *llmprotocol.Event, wire responsesEventWire,
) error {
	event.Type = llmprotocol.EventOutputItemCompleted
	if len(wire.Item) == 0 {
		return nil
	}
	item, err := decoder.validateCompletedResponseItem(wire)
	if err != nil {
		return err
	}
	event.ItemID = item.ID
	if err := decoder.applyCompletedResponseItemKind(event, wire, item); err != nil {
		return err
	}
	decoder.completedOutput[responsesWireOutputIndex(wire)] = append(json.RawMessage(nil), wire.Item...)
	return nil
}

func (decoder *responsesStreamDecoder) validateCompletedResponseItem(wire responsesEventWire) (responsesItemWire, error) {
	item, err := decodeResponsesItemWire(wire.Item, decoder.policy, true)
	if err != nil {
		return responsesItemWire{}, err
	}
	if err := validateResponsesOutputItemResource(wire.Item, item, decoder.policy.Limits); err != nil {
		return responsesItemWire{}, err
	}
	if item.Type == "image_generation_call" && item.Status != "completed" && item.Status != "failed" {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_status_mismatch", "Responses image generation item done event requires completed or failed status",
		)
	}
	// A web search may end failed, which is its own terminal status.
	failedSearch := item.Type == "web_search_call" && item.Status == "failed"
	if item.Type != "image_generation_call" && !failedSearch &&
		item.Status != "" && item.Status != "completed" && item.Status != "incomplete" {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_status_mismatch", "Responses output item done event requires completed or incomplete status",
		)
	}
	if expected := decoder.itemTypes[responsesWireOutputIndex(wire)]; expected == "" || item.Type != expected {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_kind_mismatch", "Responses output item completion changed its item type",
		)
	}
	return item, nil
}

func (decoder *responsesStreamDecoder) applyCompletedResponseItemKind(
	event *llmprotocol.Event,
	wire responsesEventWire,
	item responsesItemWire,
) error {
	switch item.Type {
	case "function_call":
		if err := decoder.validateResponsesCallCompletion(event.ItemIndex, item); err != nil {
			return err
		}
		event.ToolCall = &llmprotocol.ToolCall{
			ID: item.CallID, Name: item.Name, Arguments: item.Arguments, Namespace: item.Namespace,
			Incomplete: item.Status == "incomplete",
		}
	case "message":
		if decoder.itemKinds[responsesWireOutputIndex(wire)] == llmprotocol.ContentToolCall {
			return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_item_kind_mismatch", "upstream completed a tool item as a message", nil)
		}
	case "reasoning":
		event.Content = &llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Extensions: encryptedReasoningFields(item.EncryptedContent),
		}
	case "image_generation_call":
		event.Content = &llmprotocol.Content{
			Kind:           llmprotocol.ContentGeneratedImage,
			GeneratedImage: decodeResponsesGeneratedImage(item),
		}
	case "web_search_call":
		content := webSearchCallContent(item)
		event.Content = &content
	default:
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_output_item", "Responses completed an unsupported output item", nil)
	}
	return nil
}

func applyResponseFailure(event *llmprotocol.Event, wire responsesEventWire) {
	event.Type = llmprotocol.EventResponseFailed
	event.StopReason = llmprotocol.StopError
	event.Failure = llmprotocol.FailureResponse
	event.UpstreamStated = true
	event.Error = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_stream_error", "upstream stream failed", nil)
	var upstreamError *responsesErrorWire
	if wire.Response != nil {
		event.ResponseID, event.Model = wire.Response.ID, wire.Response.Model
		upstreamError = wire.Response.Error
		if wire.Response.Usage != nil {
			usage := decodeResponsesUsage(*wire.Response.Usage)
			event.Usage = &usage
		}
	}
	if upstreamError != nil {
		event.Error.Category = decodeProviderErrorCategory(upstreamError.Code)
		event.Error.Code, event.Error.Message = upstreamError.Code, upstreamError.Message
	}
}

func applyResponsesTransportFailure(event *llmprotocol.Event, wire responsesEventWire) {
	event.Type = llmprotocol.EventResponseFailed
	event.StopReason = llmprotocol.StopError
	event.Failure = llmprotocol.FailureTransport
	event.UpstreamStated = true
	event.Error = llmprotocol.NewError(
		llmprotocol.ErrorUpstreamUnavailable, "upstream_stream_error", "upstream stream failed", nil,
	)
	if wire.Code != nil {
		event.Error.Code = *wire.Code
		event.Error.Category = decodeProviderErrorCategory(*wire.Code)
	}
	if wire.Message != "" {
		event.Error.Message = wire.Message
	}
	if wire.Param != nil {
		event.Error.Parameter = *wire.Param
	}
}

func (decoder *responsesStreamDecoder) Finalize(reason error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	// The [DONE] after the terminal event ended the stream, so any unfinished
	// input after it is rejected too, as pushFrame rejects a whole frame,
	// before the framer's end-of-stream cleanup drops or reclassifies it.
	if decoder.doneAfterTerminal && len(decoder.framer.buffer) != 0 {
		return nil, nil, invalidProviderResponse("stream_event_after_terminal", "Responses stream sent a frame after its [DONE] sentinel")
	}
	events, diagnostics, frameErr := finalizeDecoderFrames(decoder.framer.Finalize, decoder.pushFrame, decoder.policy.Limits.Diagnostics)
	if frameErr != nil {
		return events, diagnostics, frameErr
	}
	terminalEvents, err := decoder.finalize(reason)
	// A tier stated on a lifecycle event that emitted nothing still reaches
	// a cut turn.
	for index := range terminalEvents {
		if decoder.upstreamServiceTier != "" && terminalEvents[index].Type != llmprotocol.EventKeepalive {
			terminalEvents[index].UpstreamServiceTier = decoder.upstreamServiceTier
		}
	}
	events = append(events, terminalEvents...)
	return events, diagnostics, err
}

// validateResponsesCallCompletion holds a Responses function_call to the
// status its provider gave it. Responses says a call was cut off by ending
// the item "incomplete"; an item it calls "completed", or names no status
// for, claims whole arguments, so arguments that are not a JSON object are
// malformed, whatever the terminal says, as a buffered response of that
// shape is.
func (decoder *responsesStreamDecoder) validateResponsesCallCompletion(itemIndex int, item responsesItemWire) error {
	if item.Status == "incomplete" {
		return nil
	}
	arguments := []byte(item.Arguments)
	if len(arguments) == 0 {
		arguments = decoder.toolArguments[itemIndex]
	}
	if !isJSONObject(arguments, decoder.policy.Limits.JSONDepth) {
		return decoder.refusedToolArguments(itemIndex, arguments, "item_completed")
	}
	return nil
}
