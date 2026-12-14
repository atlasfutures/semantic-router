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

// ChatUsageStreamFilter is the public form of a same-format Chat stream. It
// removes Router-requested accounting evidence when the public client did not
// opt into usage, and it states a stop at the output limit as Chat does: a
// choice whose native_finish_reason is a length reason ends with
// finish_reason "length", whatever label the upstream gave it (OpenRouter
// says "tool_calls" for a call cut at the limit, which a client would run),
// and a stream that carried a tool call ends with "tool_calls" rather than
// "stop", as the stream decoder reads it (chatToolCallStop).
// A provider error frame is restated in its public form. It preserves every
// other JSON field, including provider extensions, and is
// independent from neutral semantic decoding used for accounting.
type ChatUsageStreamFilter struct {
	framer          sseFramer
	frames          int
	pendingTerminal []byte
	failure         error
	finalized       bool
	keepUsage       bool
	finish          chatFinishState
}

// chatFinishState is what restateChatFinish remembers across frames: whether
// a frame carried a tool call delta, whether the choice has finished, and
// whether its finish was restated as "tool_calls", which a trailing repeat of
// "stop" then follows.
type chatFinishState struct {
	toolCall, finished, restated bool
}

func NewChatUsageStreamFilter(limit int) *ChatUsageStreamFilter {
	return &ChatUsageStreamFilter{framer: newSSEFramer(limit)}
}

// NewChatPassthroughStreamFilter is the filter for a same-format Chat stream
// whose client asked for usage: it keeps usage and only restates a native
// length finish.
func NewChatPassthroughStreamFilter(limit int) *ChatUsageStreamFilter {
	return &ChatUsageStreamFilter{framer: newSSEFramer(limit), keepUsage: true}
}

func (filter *ChatUsageStreamFilter) Push(chunk []byte) ([]byte, error) {
	if filter == nil {
		return nil, nil
	}
	if filter.failure != nil {
		return nil, filter.failure
	}
	if filter.finalized {
		return nil, llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already finalized", nil)
	}
	frames, err := filter.framer.Push(chunk)
	if err != nil {
		return nil, filter.poison(err)
	}
	return filter.filterFrames(frames)
}

func (filter *ChatUsageStreamFilter) Finalize() ([]byte, error) {
	if filter == nil {
		return nil, nil
	}
	if filter.finalized {
		return nil, nil
	}
	filter.finalized = true
	if filter.failure != nil {
		return nil, filter.failure
	}
	frames, err := filter.framer.Finalize()
	if err != nil {
		return nil, filter.poison(err)
	}
	output, err := filter.filterFrames(frames)
	if err != nil {
		return nil, err
	}
	output = append(output, filter.pendingTerminal...)
	filter.pendingTerminal = nil
	return output, nil
}

func (filter *ChatUsageStreamFilter) filterFrames(frames [][]byte) ([]byte, error) {
	var output bytes.Buffer
	for _, frame := range frames {
		filtered, keep, hasData, terminal, err := filterChatUsageFrame(frame, filter.framer.limit, filter.frames == 0, filter.keepUsage, &filter.finish)
		filter.frames++
		if err != nil {
			return nil, filter.poison(err)
		}
		if len(filter.pendingTerminal) != 0 && hasData {
			return nil, filter.poison(invalidProviderResponse(
				"stream_event_after_terminal",
				"Chat stream emitted data after its terminal sentinel",
			))
		}
		if terminal {
			filter.pendingTerminal = append(filter.pendingTerminal[:0], filtered...)
			continue
		}
		if keep {
			output.Write(filtered)
		}
	}
	return output.Bytes(), nil
}

func (filter *ChatUsageStreamFilter) poison(err error) error {
	if err != nil && filter.failure == nil {
		filter.failure = err
	}
	filter.pendingTerminal = nil
	return filter.failure
}

func filterChatUsageFrame(frame []byte, limit int, first, keepUsage bool, finish *chatFinishState) ([]byte, bool, bool, bool, error) {
	parsed, err := parseSSEFrameAtPosition(frame, limit, first)
	if err != nil {
		return nil, false, false, false, err
	}
	if !parsed.HasData {
		return frame, true, false, false, nil
	}
	if bytes.Equal(bytes.TrimSpace(parsed.Data), []byte("[DONE]")) {
		return frame, true, true, true, nil
	}
	var object map[string]json.RawMessage
	if err := decodeProviderWire(parsed.Data, &object, llmprotocol.DefaultPolicy()); err != nil {
		return nil, false, true, false, err
	}
	restated, err := restateChatFinish(object, finish)
	if err != nil {
		return nil, false, true, false, err
	}
	// A provider error raised mid-stream reaches the client only in its
	// public form.
	publicError, err := publicChatStreamError(object)
	if err != nil {
		return nil, false, true, false, err
	}
	restated = restated || publicError
	// rayline is this Router's own statement about a turn it ended, minted
	// by its encoder alone. One arriving from an upstream -- a provider, or
	// a router in front of this one -- is not relayed: a client reading the
	// member must be able to trust that this Router cut the turn.
	if _, upstreamMarker := object["rayline"]; upstreamMarker {
		delete(object, "rayline")
		restated = true
	}
	usage, hasUsage := object["usage"]
	if !hasUsage || keepUsage {
		if !restated {
			return frame, true, true, false, nil
		}
		encoded, err := encodeSSE(parsed.Event, object)
		return encoded, err == nil, true, false, err
	}
	var choices []json.RawMessage
	if rawChoices, exists := object["choices"]; exists && !bytes.Equal(bytes.TrimSpace(rawChoices), []byte("null")) {
		if err := json.Unmarshal(rawChoices, &choices); err != nil {
			return nil, false, true, false, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_chat_stream", "Chat stream choices are invalid", err)
		}
	}
	if len(choices) == 0 && !bytes.Equal(bytes.TrimSpace(usage), []byte("null")) {
		return nil, false, true, false, nil
	}
	delete(object, "usage")
	filtered, err := encodeSSE(parsed.Event, object)
	return filtered, err == nil, true, false, err
}

// restateChatFinish sets the finish_reason each choice states to the one the
// stream decoder reads (decodeChatChoiceStop, chatToolCallStop): "length"
// beside a native length reason, and "tool_calls" for a "stop" that ends a
// stream which carried a tool call. Only the first finish is restated, and a
// trailing chunk that repeats it: a later "stop" after any other first finish
// is left as the upstream wrote it, as the decoder keeps the first reason. A
// stream has one choice (the decoder refuses more). It reports whether it
// changed anything.
func restateChatFinish(object map[string]json.RawMessage, state *chatFinishState) (bool, error) {
	rawChoices, exists := object["choices"]
	if !exists {
		return false, nil
	}
	// Most frames are text deltas: only one that may name a native reason
	// or open the first tool call is read, and after a tool call, every
	// frame until the finish, then any that may repeat a restated "stop".
	if !bytes.Contains(rawChoices, []byte("native_finish_reason")) &&
		(state.toolCall || !bytes.Contains(rawChoices, []byte(`"tool_calls"`))) &&
		(!state.toolCall || state.finished && (!state.restated || !bytes.Contains(rawChoices, []byte(`"stop"`)))) {
		return false, nil
	}
	var choices []map[string]json.RawMessage
	if err := json.Unmarshal(rawChoices, &choices); err != nil {
		return false, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_chat_stream", "Chat stream choices are invalid", err)
	}
	changed := false
	for _, choice := range choices {
		var delta struct {
			ToolCalls []json.RawMessage `json:"tool_calls"`
		}
		_ = json.Unmarshal(choice["delta"], &delta)
		state.toolCall = state.toolCall || len(delta.ToolCalls) > 0
		var finish, native *string
		_ = json.Unmarshal(choice["finish_reason"], &finish)
		_ = json.Unmarshal(choice["native_finish_reason"], &native)
		switch {
		case finish == nil:
		case native != nil && chatNativeLengthReason(*native):
			if *finish != "length" {
				choice["finish_reason"] = json.RawMessage(`"length"`)
				changed = true
			}
		case state.toolCall && *finish == "stop" && (!state.finished || state.restated):
			choice["finish_reason"] = json.RawMessage(`"tool_calls"`)
			state.restated = true
			changed = true
		}
		state.finished = state.finished || finish != nil
	}
	if !changed {
		return false, nil
	}
	encoded, err := json.Marshal(choices)
	if err != nil {
		return false, err
	}
	object["choices"] = encoded
	return true, nil
}
