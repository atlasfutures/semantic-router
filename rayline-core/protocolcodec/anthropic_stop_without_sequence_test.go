package protocolcodec

import (
	"fmt"
	"testing"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

// A Messages-compatible upstream sent stop_reason "stop_sequence" with a
// null stop_sequence after a complete reply. The decoder
// rejected it as an invalid provider response, the turn failed with no
// content sent, and the client's resend failed the same way on the same arm.
// The reply is read as an end_turn stop instead.

func anthropicStopWithoutSequenceBody(sequence string) []byte {
	return []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"text","text":"ok"}],"stop_reason":"stop_sequence","stop_sequence":` + sequence +
		`,"usage":{"input_tokens":1,"output_tokens":1}}`)
}

func anthropicStopWithoutSequenceStream(sequence string) []byte {
	return []byte("event: message_start\n" +
		`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"m","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":12,"output_tokens":1}}}` + "\n\n" +
		"event: content_block_start\n" +
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}` + "\n\n" +
		"event: content_block_stop\n" +
		`data: {"type":"content_block_stop","index":0}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","delta":{"stop_reason":"stop_sequence","stop_sequence":` + sequence + `},"usage":{"output_tokens":1}}` + "\n\n" +
		"event: message_stop\n" + `data: {"type":"message_stop"}` + "\n\n")
}

func TestAnthropicStopSequenceWithoutSequenceDecodesAsEndTurn(t *testing.T) {
	for _, sequence := range []string{`null`, `""`} {
		t.Run(sequence, func(t *testing.T) {
			response, envelope, _, err := (AnthropicMessagesCodec{}).DecodeResponse(
				anthropicStopWithoutSequenceBody(sequence), llmprotocol.DefaultPolicy())
			if err != nil {
				t.Fatalf("DecodeResponse() error = %v", err)
			}
			if response.StopReason != llmprotocol.StopEndTurn || response.MatchedStopSequence != "" {
				t.Fatalf("stop = %q matched = %q, want end_turn and none", response.StopReason, response.MatchedStopSequence)
			}
			if response.SourceStopReason != "stop_sequence" || envelope.SourceStop != "stop_sequence" {
				t.Fatalf("source stop = %q / %q, want the upstream's stop_sequence", response.SourceStopReason, envelope.SourceStop)
			}
			if err := llmprotocol.ValidateResponse(response, llmprotocol.DefaultPolicy().Limits); err != nil {
				t.Fatalf("decoded response fails validation: %v", err)
			}
		})
	}
}

func TestAnthropicStopSequenceWithMatchStillCarriesIt(t *testing.T) {
	response, _, _, err := (AnthropicMessagesCodec{}).DecodeResponse(
		anthropicStopWithoutSequenceBody(`"END"`), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeResponse() error = %v", err)
	}
	if response.StopReason != llmprotocol.StopSequence || response.MatchedStopSequence != "END" {
		t.Fatalf("stop = %q matched = %q, want stop_sequence END", response.StopReason, response.MatchedStopSequence)
	}
}

func TestAnthropicStopSequenceWithoutSequenceIsServedOnEveryFormat(t *testing.T) {
	engine := NewBuiltinEngine()
	source := llmprotocol.AnthropicMessagesV1
	want := map[llmprotocol.WireFormat]struct{ buffered, stream []string }{
		llmprotocol.OpenAIChatV1: {
			buffered: []string{`"content":"ok"`, `"finish_reason":"stop"`},
			stream:   []string{`"finish_reason":"stop"`, "data: [DONE]"},
		},
		llmprotocol.AnthropicMessagesV1: {
			buffered: []string{`"text":"ok"`, `"stop_reason":"end_turn"`},
			stream:   []string{`"stop_reason":"end_turn"`, "event: message_stop"},
		},
		llmprotocol.OpenAIResponsesV1: {
			buffered: []string{`"status":"completed"`, `"text":"ok"`},
			stream:   []string{"event: response.completed"},
		},
	}
	for _, target := range builtinFormats {
		for _, sequence := range []string{`null`, `""`} {
			t.Run(fmt.Sprintf("%s/%s", target, sequence), func(t *testing.T) {
				result, err := engine.TranslateResponse(source, target, anthropicStopWithoutSequenceBody(sequence), func(response *llmprotocol.Response) error {
					response.Model = "public-model"
					return nil
				})
				if err != nil {
					t.Fatalf("TranslateResponse() error = %v", err)
				}
				assertWireContains(t, result.Body, want[target].buffered)
				wire, err := runEmptyStream(engine, source, target, anthropicStopWithoutSequenceStream(sequence))
				if err != nil {
					t.Fatalf("stream failed: %v\n%s", err, wire)
				}
				assertNoStreamErrorFrame(t, wire)
				assertWireContains(t, wire, want[target].stream)
			})
		}
	}
}
