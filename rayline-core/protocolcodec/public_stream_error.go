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

// PublicStreamFilter is the public form of a same-format stream: the upstream
// frames the client receives, with what it may not see rewritten. Both Chat
// and Anthropic same-format streams pass through one (semantic-router #222).
type PublicStreamFilter interface {
	Push(chunk []byte) ([]byte, error)
	Finalize() ([]byte, error)
}

// publicChatStreamError replaces the error member of a Chat stream object
// with its public form (llmprotocol.PublicUpstreamError). Only the members
// the Chat error envelope names survive: OpenRouter's metadata member carries
// the provider's raw body. It reports whether the object had an error.
func publicChatStreamError(object map[string]json.RawMessage) (bool, error) {
	raw, exists := object["error"]
	if !exists || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return false, nil
	}
	var wire openAITransportErrorDetailWire
	if err := json.Unmarshal(raw, &wire); err != nil {
		return true, invalidProviderResponse("invalid_chat_stream_error", "Chat stream error is invalid")
	}
	code := ""
	if wire.Code != nil {
		code = wire.Code.Value
	}
	parameter := ""
	if wire.Param != nil {
		parameter = *wire.Param
	}
	public := llmprotocol.PublicUpstreamError(&llmprotocol.ProtocolError{
		Category: decodeProviderErrorCategory(wire.Type, code),
		Code:     code, Message: wire.Message, Parameter: parameter,
	}, 0)
	encoded, err := json.Marshal(openAITransportErrorEnvelope(public).Error)
	if err != nil {
		return true, err
	}
	object["error"] = encoded
	return true, nil
}

// AnthropicPublicStreamFilter passes a same-format Anthropic stream through
// frame by frame, as the upstream wrote it, except an error event, which is
// restated in its public form, and content blocks that overlap, which are
// sent one at a time (anthropicBlockOrder). With a thinking-marker family it also signs
// each thinking block the upstream left unsigned with a Router marker
// (thinkingMarkerPassthrough).
type AnthropicPublicStreamFilter struct {
	framer    sseFramer
	failure   error
	finalized bool
	mint      thinkingMarkerPassthrough
	order     *anthropicBlockOrder
}

// NewAnthropicPublicStreamFilter returns the filter. markerFamily is the
// family to mint thinking markers for, or empty to mint none.
func NewAnthropicPublicStreamFilter(limit int, markerFamily string) *AnthropicPublicStreamFilter {
	return &AnthropicPublicStreamFilter{
		framer: newSSEFramer(limit), mint: thinkingMarkerPassthrough{family: markerFamily},
		order: newAnthropicBlockOrder(),
	}
}

func (filter *AnthropicPublicStreamFilter) Push(chunk []byte) ([]byte, error) {
	if filter.failure != nil {
		return nil, filter.failure
	}
	if filter.finalized {
		return nil, llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already finalized", nil)
	}
	frames, err := filter.framer.Push(chunk)
	if err != nil {
		filter.failure = err
		return nil, err
	}
	return filter.filterFrames(frames)
}

// Cut is what the client receives on the chunk a caller ends the stream on,
// before the upstream ended it. published is what Push returned for that
// chunk and terminal is the encoder's frames for it, ending in the terminal
// the caller's cut gave the turn.
//
// The client stays on the filter's frames: the encoder numbers blocks its own
// way and holds a tool call until it closes, so its content frames on this
// chunk do not continue what the filter sent. Blocks the filter was holding
// behind the open one are sent now, in order, since the decoder has counted
// them, and every block is stopped under the index the client knows it by
// (anthropicBlockOrder.close). The upstream's own message_delta, message_stop
// and error are dropped -- the turn ends on the caller's terminal, taken from
// the encoder, and nothing else of the encoder's is sent. The filter is
// finalized.
func (filter *AnthropicPublicStreamFilter) Cut(published, terminal []byte) ([]byte, error) {
	if filter.finalized {
		return nil, llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already finalized", nil)
	}
	filter.finalized = true
	if filter.failure != nil {
		return nil, filter.failure
	}
	content := published
	if filter.order != nil {
		held, err := filter.order.close()
		if err != nil {
			filter.failure = err
			return nil, err
		}
		released, err := filter.writeOrdered(held)
		if err != nil {
			return nil, err
		}
		content = append(append([]byte(nil), published...), released...)
	}
	var output bytes.Buffer
	if err := filter.writeFrames(&output, content, func(eventType string) bool { return !anthropicTerminalEvent(eventType) }); err != nil {
		return nil, err
	}
	if err := filter.writeFrames(&output, terminal, anthropicTerminalEvent); err != nil {
		return nil, err
	}
	return output.Bytes(), nil
}

// anthropicTerminalEvent reports the Messages events that end a turn, and the
// [DONE] sentinel some providers send after message_stop: a client that
// honours it would stop before the cut's terminal.
func anthropicTerminalEvent(eventType string) bool {
	return eventType == "message_delta" || eventType == "message_stop" || eventType == "error" ||
		eventType == "[DONE]"
}

// writeFrames writes the whole SSE frames of body whose event type keep
// accepts.
func (filter *AnthropicPublicStreamFilter) writeFrames(output *bytes.Buffer, body []byte, keep func(string) bool) error {
	framer := newSSEFramer(filter.framer.limit)
	frames, err := framer.Push(body)
	if err != nil {
		return err
	}
	for _, frame := range frames {
		parsed, err := parseSSEFrame(frame, filter.framer.limit)
		if err != nil {
			return err
		}
		var wire struct {
			Type string `json:"type"`
		}
		eventType := parsed.Event
		if parsed.HasData && json.Unmarshal(parsed.Data, &wire) == nil && wire.Type != "" {
			eventType = wire.Type
		} else if bytes.Equal(bytes.TrimSpace(parsed.Data), []byte("[DONE]")) {
			eventType = "[DONE]"
		}
		if keep(eventType) {
			output.Write(frame)
		}
	}
	return nil
}

func (filter *AnthropicPublicStreamFilter) Finalize() ([]byte, error) {
	if filter.finalized {
		return nil, nil
	}
	filter.finalized = true
	if filter.failure != nil {
		return nil, filter.failure
	}
	frames, err := filter.framer.Finalize()
	if err != nil {
		filter.failure = err
		return nil, err
	}
	output, err := filter.filterFrames(frames)
	if err != nil {
		return nil, err
	}
	if filter.order == nil {
		return output, nil
	}
	held, err := filter.order.finish()
	if err != nil {
		filter.failure = err
		return nil, err
	}
	rest, err := filter.writeOrdered(held)
	if err != nil {
		return nil, err
	}
	return append(output, rest...), nil
}

func (filter *AnthropicPublicStreamFilter) filterFrames(frames [][]byte) ([]byte, error) {
	var output bytes.Buffer
	for _, frame := range frames {
		public, err := publicAnthropicStreamFrame(frame, filter.framer.limit)
		if err != nil {
			filter.failure = err
			return nil, err
		}
		ordered, err := filter.orderFrame(public)
		if err != nil {
			filter.failure = err
			return nil, err
		}
		written, err := filter.writeOrdered(ordered)
		if err != nil {
			return nil, err
		}
		output.Write(written)
	}
	return output.Bytes(), nil
}

// writeOrdered writes the frames the block order released, each after the
// thinking marker minted for it, if any.
func (filter *AnthropicPublicStreamFilter) writeOrdered(frames [][]byte) ([]byte, error) {
	var output bytes.Buffer
	for _, out := range frames {
		if filter.mint.family != "" {
			parsed, err := parseSSEFrame(out, filter.framer.limit)
			if err != nil {
				filter.failure = err
				return nil, err
			}
			signature, err := filter.mint.before(parsed)
			if err != nil {
				filter.failure = err
				return nil, err
			}
			output.Write(signature)
		}
		output.Write(out)
	}
	return output.Bytes(), nil
}

// orderFrame puts one public frame through the block order
// (anthropicBlockOrder), which passes it unchanged unless the upstream broke
// Messages' one-block-at-a-time order.
func (filter *AnthropicPublicStreamFilter) orderFrame(public []byte) ([][]byte, error) {
	if filter.order == nil {
		filter.order = newAnthropicBlockOrder()
	}
	parsed, err := parseSSEFrame(public, filter.framer.limit)
	if err != nil {
		return nil, err
	}
	return filter.order.push(public, parsed)
}

func publicAnthropicStreamFrame(frame []byte, limit int) ([]byte, error) {
	parsed, err := parseSSEFrame(frame, limit)
	if err != nil {
		return nil, err
	}
	if !parsed.HasData || !bytes.Contains(parsed.Data, []byte(`"error"`)) {
		return frame, nil
	}
	var wire anthropicTransportErrorWire
	if json.Unmarshal(parsed.Data, &wire) != nil {
		return frame, nil
	}
	// The event is typed as the decoder types it: by its JSON type, else by
	// its SSE event name (decodeAnthropicWireFrame).
	if eventType := wire.Type; eventType != "error" && (eventType != "" || parsed.Event != "error") {
		// Not an error event: a content frame that mentions the word.
		return frame, nil
	}
	upstream := &llmprotocol.ProtocolError{Category: llmprotocol.ErrorUpstreamUnavailable}
	if wire.Error != nil {
		upstream.Category = decodeProviderErrorCategory(wire.Error.Type)
		upstream.Code, upstream.Message = wire.Error.Type, wire.Error.Message
	}
	public := llmprotocol.PublicUpstreamError(upstream, 0)
	return encodeSSE(parsed.Event, anthropicTransportErrorWire{
		Type: "error", RequestID: wire.RequestID,
		Error: &anthropicErrorWire{Type: canonicalAnthropicErrorType(public), Message: public.Message},
	})
}
