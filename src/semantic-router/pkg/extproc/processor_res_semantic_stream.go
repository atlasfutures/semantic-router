package extproc

import (
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
	"github.com/atlasfutures/semantic-router/rayline-core/protocolcodec"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
)

// semanticResponseStreamState is request-scoped reconstruction state for
// telemetry, replay, memory, and cache policy. It consumes neutral events from
// the same codec contract as buffered responses and never inspects client SSE JSON.
type semanticResponseStreamState struct {
	// requestID is the join key every other Router line carries. Without it a
	// line written from here can only be joined to its turn by timestamp.
	requestID  string
	responseID string
	// upstreamResponseID is the id the upstream gave the response (an
	// OpenRouter generation id), before the Router's own public id replaced it.
	upstreamResponseID string
	model              string
	stop               llmprotocol.StopReason
	// sourceStop and provider are what the upstream said about itself: the stop
	// string it sent and the provider that served the turn.
	sourceStop string
	// providerStop and stopDetails are the stop telemetry the stream stated
	// (llmprotocol.StopDetails), kept for a refused turn's diagnostics.
	providerStop string
	stopDetails  *llmprotocol.StopDetails
	provider     string
	// serviceTier is the tier the upstream said it served the turn at.
	serviceTier string
	usage       llmprotocol.Usage
	items       map[int]*semanticStreamItem
	order       []int
	terminal    bool
	failed      *llmprotocol.ProtocolError
	// upstreamFailed is the provider's error as it said it, before the
	// client's copy was made public; the failure is classed by it.
	upstreamFailed *llmprotocol.ProtocolError

	// generatedAtUsage is how much output the turn had produced when the
	// upstream last stated a count. A count stated before more output arrived
	// is a snapshot, not a settlement: Anthropic's message_start says
	// output_tokens 1 before a single delta, and a turn cut after that has
	// generated far more than 1 (outputRestatedPastSnapshot).
	generatedAtUsage int
	// outputForwarded says the target encoder has written something the
	// client can see (StreamEngine.OutputPublished): a delta of any kind, an
	// image's progress, a call's start where the format shows one. Text bytes
	// alone do not say so -- a call that has only started, or an image still
	// generating, is output a client holds with no bytes to count -- and the
	// decoded events alone do not either: a Chat target writes nothing for a
	// call's start, so a Chat client holds nothing yet.
	outputForwarded bool
}

type semanticStreamItem struct {
	id      string
	role    llmprotocol.Role
	text    string
	refusal string
	// refused records a refusal part even when its text is empty, so the
	// reconstructed response still says the model refused.
	refused      bool
	reasoning    string
	reasoningSig string
	toolCall     *llmprotocol.ToolCall
	// carried is a whole item the source format names and the contract does
	// not, such as a Responses web_search_call; the settled response keeps it
	// so a cache hit or a stored continuation shows it as the stream did.
	carried *llmprotocol.Content
	// citations and citationsRaw are the text's citations, as streamed: the
	// raw form an Anthropic web search wrote and the URL citations derived
	// from it or sent by a Responses provider.
	citations    []llmprotocol.Citation
	citationsRaw []json.RawMessage
	completed    bool
}

func (r *OpenAIRouter) handleSemanticStreamingResponseBody(
	responseBody []byte,
	endOfStream bool,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	// A turn the Router has already ended is over for the client. Whatever the
	// upstream keeps sending would arrive on a message it has been told is
	// finished, so none of it travels.
	if ctx != nil && ctx.StreamingComplete {
		// The response has already been ended, so this chunk ends nothing: a
		// second end-of-stream would be a second terminal on a finished
		// response.
		return buildResponseBodyContinueResponse(responseStreamBodyMutation(ctx, nil, false), nil)
	}
	recordStreamingTTFT(ctx)
	r.initializeSemanticResponseStream(ctx)
	buffers := semanticStreamBuffers{}
	held := r.holdingForHostRetry(ctx)
	buffers.push(responseBody, ctx)
	noteRefusalSignal(ctx)
	// A refusal while the frames are held is re-served in place on the
	// policy's next choice (rayline_arc_refusal_reserve.go). It comes first:
	// another host of the refusing model would refuse again.
	// A Chat stream states its usage on a chunk after the stop, so the
	// re-serve waits for it (or for the stream's end, below): the refused
	// call is settled with what it used.
	if !endOfStream && (refusedCallUsageIn(ctx) || faultsFirstAttempt(ctx)) &&
		r.reserveRefusedTurn(ctx) {
		return droppedHostChunk(ctx)
	}
	if held && !awaitingRefusalReserve(ctx) && r.retryAfterStreamFailure(ctx) {
		// The call failed in-band before any content; the arm's next host
		// takes the turn over, and its error never reaches the client.
		return droppedHostChunk(ctx)
	}
	overran := r.responseStreamOverran(ctx)
	// Checked after this chunk's content was observed, so a chunk that
	// carries content is never cut for the silence before it.
	silent := !overran && !endOfStream && (r.streamSilenceExceeded(ctx) || ctx.HostRetry != nil && ctx.HostRetry.exhausted)
	if silent && r.retryOnNextHost(ctx, turnFailureTimeout, streamFirstContentTimeoutCode) {
		// The arm's next host takes the turn over; nothing of this call
		// reaches the client.
		return droppedHostChunk(ctx)
	}
	// A body the Router read itself that ended in a read error is cut there,
	// even when its last frame looked final.
	readCut := !overran && endOfStream && ctx.UpstreamBodyCut != nil
	cut := overran || silent || readCut
	if cut || endOfStream {
		if readCut {
			buffers.recordError(ctx, ctx.UpstreamBodyCut, true)
			r.attachTruncatedStreamUsage(ctx, ctx.UpstreamBodyCut)
		}
		if overran {
			r.logResponseStreamTruncation(ctx)
			cut := r.truncatedStreamError()
			buffers.recordError(ctx, cut, true)
			r.attachTruncatedStreamUsage(ctx, cut)
		}
		if silent {
			r.logResponseStreamSilence(ctx)
			cut := silentStreamError(ctx)
			buffers.recordError(ctx, cut, true)
			r.attachTruncatedStreamUsage(ctx, cut)
		}
		buffers.finalize(ctx, cut)
		// A codec that states the stop only when its stream is finalized
		// (Messages) shows the refusal here, still before anything was sent.
		if !cut && r.reserveRefusedTurn(ctx) {
			return droppedHostChunk(ctx)
		}
		// The codec checks a deferred completion only when the stream is
		// finalized, so a stream that completed with no output shows it
		// here, still before anything was sent: it is re-sent like an
		// in-band failure.
		if !cut && held && !awaitingRefusalReserve(ctx) && streamOutputMissing(ctx.SemanticStreamErr) &&
			r.retryAfterStreamFailure(ctx) {
			return droppedHostChunk(ctx)
		}
		r.finalizeSemanticStreamingResponse(ctx, buffers.streamErr)
		if cut {
			releaseCutTurn(ctx)
		}
		ctx.HostRetry.stop()
	}
	// The turn is over either way here: the upstream reached its end, or the
	// Router ended it. Both have to end the response, or the client waits for
	// an EOF that only the platform will send.
	return r.holdHostRetryFrames(ctx, buffers.processingResponse(ctx, cut || endOfStream))
}

func (r *OpenAIRouter) initializeSemanticResponseStream(ctx *RequestContext) {
	if err := r.ensureSemanticResponseStream(ctx); err != nil {
		ctx.StreamingAborted = true
		logging.ComponentErrorEvent("extproc", "neutral_stream_init_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"error":      err.Error(),
		})
	}
}

type semanticStreamBuffers struct {
	translated []byte
	public     []byte
	// upstream is what arrived, kept only for the full-duplex reply, where a
	// chunk nothing rewrote still has to be handed back rather than left to
	// pass through.
	upstream  []byte
	streamErr error
	// filterCut says the turn was cut and public holds the client's whole
	// reply for it, terminal included (AnthropicPublicStreamFilter.Cut).
	filterCut bool
}

func (buffers *semanticStreamBuffers) push(responseBody []byte, ctx *RequestContext) {
	if len(responseBody) == 0 {
		return
	}
	if ctx.FullDuplexResponseBody {
		buffers.upstream = append(buffers.upstream, responseBody...)
	}
	if ctx.PublicStreamFilter != nil {
		filtered, err := ctx.PublicStreamFilter.Push(responseBody)
		buffers.public = append(buffers.public, filtered...)
		buffers.recordError(ctx, err, true)
	}
	if ctx.ProtocolResponseStream != nil {
		frames, events, diagnostics, err := ctx.ProtocolResponseStream.Push(responseBody)
		buffers.translated = appendProtocolFrames(buffers.translated, frames)
		observeProtocolStream(ctx, events, diagnostics)
		// Who wrote the bytes decides which answer is the honest one. With a
		// public filter the upstream's own frames are what reaches the client
		// and the encoder emits none, so the encoder's answer would call a
		// turn that already delivered a tool call pre-output -- and a cut
		// would then drop its count and close nothing.
		if ctx.SemanticStreamState != nil && streamForwardedOutput(ctx) {
			ctx.SemanticStreamState.outputForwarded = true
		}
		buffers.recordError(ctx, err, true)
	}
}

// streamForwardedOutput reports whether the client is holding output of this
// turn, asking whichever component is putting this route's bytes on the wire.
func streamForwardedOutput(ctx *RequestContext) bool {
	if ctx.PublicStreamFilter != nil {
		return ctx.ProtocolResponseStream.OutputDecoded()
	}
	return ctx.ProtocolResponseStream.OutputPublished()
}

func (buffers *semanticStreamBuffers) finalize(ctx *RequestContext, cut bool) {
	// A turn the Router cuts stays on the filter's frames to its end, with
	// only the terminal taken from the encoder (AnthropicPublicStreamFilter.Cut).
	// Switching writers on the last chunk sent the client the encoder's
	// content frames there, numbered its own way, while blocks the filter
	// held were counted and never sent. Only a cut that is the stream's one
	// failure qualifies: a frame the codec refused, or an error the upstream
	// sent, is the codec's to end the turn on, as it was.
	filterEnds := cut && ctx.ProtocolResponseStream != nil && ctx.SemanticStreamErr == buffers.streamErr &&
		(ctx.SemanticStreamState == nil || ctx.SemanticStreamState.upstreamFailed == nil)
	if ctx.ProtocolResponseStream != nil {
		frames, events, diagnostics, err := ctx.ProtocolResponseStream.Finalize(buffers.streamErr)
		buffers.translated = appendProtocolFrames(buffers.translated, frames)
		observeProtocolStream(ctx, events, diagnostics)
		buffers.recordError(ctx, err, true)
		filterEnds = filterEnds && err == nil
	}
	if filter, ok := ctx.PublicStreamFilter.(interface {
		Cut(published, terminal []byte) ([]byte, error)
	}); ok && filterEnds {
		// A filter that cannot end the turn leaves it to the codec's
		// terminal, which buffers.translated already holds.
		public, err := filter.Cut(buffers.public, buffers.translated)
		if err == nil {
			buffers.public, buffers.filterCut = public, true
		}
		buffers.recordError(ctx, err, false)
		return
	}
	if ctx.PublicStreamFilter != nil {
		filtered, err := ctx.PublicStreamFilter.Finalize()
		buffers.public = append(buffers.public, filtered...)
		buffers.recordError(ctx, err, false)
	}
}

func (buffers *semanticStreamBuffers) recordError(ctx *RequestContext, err error, overwrite bool) {
	if err == nil || !overwrite && buffers.streamErr != nil {
		return
	}
	buffers.streamErr = err
	ctx.StreamingAborted = true
	if ctx.SemanticStreamErr == nil {
		ctx.SemanticStreamErr = err
	}
}

func appendProtocolFrames(body []byte, frames [][]byte) []byte {
	for _, frame := range frames {
		body = append(body, frame...)
	}
	return body
}

func observeProtocolStream(
	ctx *RequestContext,
	events []llmprotocol.Event,
	diagnostics []llmprotocol.Diagnostic,
) {
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostics...)
	ctx.SemanticStreamState.observe(events)
	observeStreamContent(ctx, events)
}

func (buffers *semanticStreamBuffers) processingResponse(
	ctx *RequestContext,
	endOfStream bool,
) *ext_proc.ProcessingResponse {
	if buffers.filterCut {
		return buildResponseBodyContinueResponse(
			responseStreamBodyMutation(ctx, buffers.public, endOfStream), nil)
	}
	if ctx.ProtocolResponseStream != nil &&
		(requiresClientResponseRewrite(ctx) || ctx.StreamingAborted) {
		return buildResponseBodyContinueResponse(
			responseStreamBodyMutation(ctx, buffers.translated, endOfStream), nil)
	}
	if ctx.PublicStreamFilter != nil {
		return buildResponseBodyContinueResponse(
			responseStreamBodyMutation(ctx, buffers.public, endOfStream), nil)
	}
	// Nothing was rewritten, so the upstream chunk travels as it is. In the
	// full-duplex mode it still has to be handed back, because there the reply
	// is the response body rather than a mutation of it.
	if ctx.FullDuplexResponseBody {
		return buildResponseBodyContinueResponse(
			responseStreamBodyMutation(ctx, buffers.upstream, endOfStream), nil)
	}
	return buildResponseBodyContinueResponse(nil, nil)
}

func recordStreamingTTFT(ctx *RequestContext) {
	if ctx == nil || ctx.TTFTRecorded || ctx.ProcessingStartTime.IsZero() || ctx.RequestModel == "" {
		return
	}

	ttft := time.Since(ctx.ProcessingStartTime).Seconds()
	if ttft <= 0 {
		return
	}

	metrics.RecordModelTTFT(ctx.RequestModel, ttft)
	ctx.TTFTSeconds = ttft
	ctx.TTFTRecorded = true
	latency.UpdateTTFT(ctx.RequestModel, ttft)
	ctx.CacheWarmthEstimate = latency.EstimateCacheProbability(latency.CacheEstimationInput{
		Model:       ctx.RequestModel,
		TTFTSeconds: ttft,
	})
	maybeEmitTransitionEvent(ctx)
	logging.Debugf("Recorded TTFT on first streamed body chunk: model=%q, TTFT=%.4fs", ctx.RequestModel, ttft)
}

func (r *OpenAIRouter) ensureSemanticResponseStream(ctx *RequestContext) error {
	if ctx == nil {
		return fmt.Errorf("request context is unavailable")
	}
	if ctx.ProtocolResponseStream != nil {
		return nil
	}
	engine, err := r.protocolEngine()
	if err != nil {
		return err
	}
	source, target := responseWireFormats(ctx)
	streamContext := llmprotocol.StreamContext{
		Context: ctx.TraceContext, Source: source, Target: target,
		Options:     clientStreamOptions(ctx),
		PublicModel: ctx.RequestModel, PreviousResponseID: responseObjectPreviousID(ctx),
		ThinkingMarkerFamily: r.thinkingMarkerFamily(ctx),
		WorkerFamily:         r.workerFamily(ctx),
	}
	var mutation protocolcodec.StreamEventMutation
	responseID := responseObjectPublicID(ctx)
	namespaces := requestToolNamespaces(ctx)
	if responseID != "" {
		streamContext.ResponseID = responseID
	}
	mutation = func(event *llmprotocol.Event) error {
		// The stream's start (or a failure before any start) names the
		// upstream's id, kept before a public one replaces it: it reaches
		// the logs even when the turn is cut before any content.
		observeUpstreamStreamEventID(ctx, *event, streamContext)
		if event.ResponseID != "" && ctx.SemanticStreamState != nil {
			ctx.SemanticStreamState.upstreamResponseID = event.ResponseID
		}
		if responseID != "" {
			event.ResponseID = responseID
		}
		llmprotocol.RestoreToolNamespace(event.ToolCall, namespaces)
		// The stream state observes the provider's error (it classes the
		// failure); the re-encoded frame carries only its public form.
		if event.Type == llmprotocol.EventResponseFailed && event.Error != nil {
			if ctx.SemanticStreamState != nil {
				ctx.SemanticStreamState.upstreamFailed = event.Error
			}
			event.Error = publicUpstreamError(ctx, event.Error, 0, "stream")
		}
		return nil
	}
	stream, err := engine.NewStreamWithMutation(source, target, streamContext, mutation)
	if err != nil {
		return err
	}
	ctx.ProtocolResponseStream = stream
	if source == llmprotocol.OpenAIChatV1 && target == llmprotocol.OpenAIChatV1 {
		// A same-format Chat stream reaches the client through this filter,
		// never as raw upstream bytes: it drops usage the client did not ask
		// for, and restates an upstream's native length finish as "length".
		limit := llmprotocol.DefaultPolicy().Limits.SSEFrameBytes
		if streamUsageRequestedByClient(ctx) {
			ctx.PublicStreamFilter = protocolcodec.NewChatPassthroughStreamFilter(limit)
		} else {
			ctx.PublicStreamFilter = protocolcodec.NewChatUsageStreamFilter(limit)
		}
	}
	if source == llmprotocol.AnthropicMessagesV1 && target == llmprotocol.AnthropicMessagesV1 {
		// A same-format Anthropic stream travels as the upstream wrote it,
		// except a provider error event, which the client sees only in its
		// public form.
		ctx.PublicStreamFilter = protocolcodec.NewAnthropicPublicStreamFilter(
			llmprotocol.DefaultPolicy().Limits.SSEFrameBytes, streamContext.ThinkingMarkerFamily)
	}
	ctx.SemanticStreamState = &semanticResponseStreamState{
		requestID: ctx.RequestID,
		usage:     llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
		items:     make(map[int]*semanticStreamItem),
	}
	return nil
}

func streamUsageRequestedByClient(ctx *RequestContext) bool {
	options := clientStreamOptions(ctx)
	return options.IncludeUsage != nil && *options.IncludeUsage
}

//nolint:gocognit,cyclop,funlen // Observation is an exhaustive reducer over the closed neutral event contract.
func (state *semanticResponseStreamState) observe(events []llmprotocol.Event) {
	if state == nil {
		return
	}
	for _, event := range events {
		if event.ResponseID != "" {
			state.responseID = event.ResponseID
		}
		if event.Model != "" {
			state.model = event.Model
		}
		if event.Usage != nil {
			state.usage = *event.Usage
			state.generatedAtUsage = generatedTextBytes(state)
		}
		if event.StopReason != "" {
			state.stop = event.StopReason
		}
		if event.SourceStopReason != "" {
			state.sourceStop = event.SourceStopReason
		}
		if event.ProviderStopReason != "" {
			state.providerStop = event.ProviderStopReason
		}
		if event.StopDetails != nil {
			state.stopDetails = event.StopDetails
		}
		if event.UpstreamProvider != "" {
			state.provider = event.UpstreamProvider
		}
		if event.UpstreamServiceTier != "" {
			state.serviceTier = event.UpstreamServiceTier
		}
		switch event.Type {
		case llmprotocol.EventOutputItemStarted:
			item := state.item(event.ItemIndex)
			item.id = event.ItemID
			item.role = event.Role
			if event.ToolCall != nil {
				call := *event.ToolCall
				item.toolCall = &call
			}
			if event.Content != nil && event.Content.Kind == llmprotocol.ContentReasoning {
				item.reasoningSig = event.Content.Signature
			}
			if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
				item.refused = true
			}
			item.observeCarried(event.Content)
		case llmprotocol.EventOutputTextDelta:
			item := state.item(event.ItemIndex)
			if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
				item.refusal += event.Delta
				item.refused = true
			} else {
				item.text += event.Delta
			}
			item.observeCitations(event.Content)
		case llmprotocol.EventReasoningDelta:
			item := state.item(event.ItemIndex)
			item.reasoning += event.Delta
			// A signature arrives in one delta after the thinking, or split
			// across several; the fragments join in order, as the codec's
			// own encoders join them. Kept as the last fragment, a split
			// signature was stored short and counted short.
			if event.Content != nil && event.Content.Signature != "" {
				item.reasoningSig += event.Content.Signature
			}
		case llmprotocol.EventToolCallDelta:
			item := state.item(event.ItemIndex)
			if item.toolCall == nil {
				item.toolCall = &llmprotocol.ToolCall{}
			}
			if event.ToolCall != nil {
				if event.ToolCall.ID != "" {
					item.toolCall.ID = event.ToolCall.ID
				}
				if event.ToolCall.Name != "" {
					item.toolCall.Name = event.ToolCall.Name
				}
				if event.ToolCall.Namespace != "" {
					item.toolCall.Namespace = event.ToolCall.Namespace
				}
				item.toolCall.Arguments += event.ToolCall.Arguments
			}
		case llmprotocol.EventOutputItemCompleted:
			item := state.item(event.ItemIndex)
			item.completed = true
			if event.ToolCall != nil {
				call := *event.ToolCall
				item.toolCall = &call
			}
			item.observeCarried(event.Content)
		case llmprotocol.EventResponseCompleted:
			state.terminal = true
		case llmprotocol.EventResponseFailed:
			state.terminal = true
			state.failed = event.Error
		}
	}
}

// observeCitations keeps the citations a text delta carries.
func (item *semanticStreamItem) observeCitations(content *llmprotocol.Content) {
	if content == nil {
		return
	}
	item.citations = append(item.citations, content.Citations...)
	var raw []json.RawMessage
	if len(content.CitationsRaw) > 0 && json.Unmarshal(content.CitationsRaw, &raw) == nil {
		item.citationsRaw = append(item.citationsRaw, raw...)
	}
}

// observeCarried keeps the latest whole carried item an event names; the
// completion's copy replaces the start's.
func (item *semanticStreamItem) observeCarried(content *llmprotocol.Content) {
	if content == nil || content.Kind != llmprotocol.ContentUnmodeled || content.Unmodeled == nil {
		return
	}
	carried := *content
	item.carried = &carried
}

func (state *semanticResponseStreamState) item(index int) *semanticStreamItem {
	item := state.items[index]
	if item != nil {
		return item
	}
	item = &semanticStreamItem{role: llmprotocol.RoleAssistant}
	state.items[index] = item
	state.order = append(state.order, index)
	return item
}

//nolint:cyclop // Response assembly validates every terminal stream invariant in one place.
func (state *semanticResponseStreamState) response() (*llmprotocol.Response, error) {
	if state == nil || state.failed != nil || !state.terminal {
		return nil, fmt.Errorf("semantic stream did not complete successfully")
	}
	indices := append([]int(nil), state.order...)
	sort.SliceStable(indices, func(left, right int) bool { return indices[left] < indices[right] })
	output := make([]llmprotocol.OutputItem, 0, len(indices))
	for _, index := range indices {
		item := state.items[index]
		if item == nil || !item.completed {
			return nil, fmt.Errorf("semantic stream output item is incomplete")
		}
		contents := make([]llmprotocol.Content, 0, 4)
		if item.carried != nil {
			contents = append(contents, *item.carried)
		}
		if item.reasoning != "" || item.reasoningSig != "" {
			contents = append(contents, llmprotocol.Content{
				Kind: llmprotocol.ContentReasoning, Text: item.reasoning,
				Signature: item.reasoningSig,
			})
		}
		if item.refusal != "" || item.refused {
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentRefusal, Text: item.refusal})
		}
		if item.text != "" {
			text := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: item.text, Citations: item.citations}
			if len(item.citationsRaw) > 0 {
				text.CitationsRaw, _ = json.Marshal(item.citationsRaw)
			}
			contents = append(contents, text)
		}
		if item.toolCall != nil {
			call := *item.toolCall
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &call})
		}
		if len(contents) == 0 {
			// A model that answers with only a stop token completes its turn
			// like any other. Refusing here bills the turn, reports it
			// successful, and leaves settlement holding no response at all.
			//
			// The client is served no content block for such a turn -- an
			// Anthropic message whose content is empty is how that outcome is
			// said on the wire. The neutral contract cannot say it the same
			// way: ValidateResponse refuses an output item that names no
			// content (empty_output_item), so the record kept for settlement
			// holds an empty text block instead. The two differ on purpose.
			logging.ComponentWarnEvent("extproc", "upstream_completion_was_empty", map[string]interface{}{
				"request_id": state.requestID,
				"item_index": index,
			})
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentText})
		}
		itemID := item.id
		if itemID == "" {
			itemID = fmt.Sprintf("item_%d", index)
		}
		output = append(output, llmprotocol.OutputItem{ID: itemID, Role: item.role, Content: contents})
	}
	if state.stop == "" {
		state.stop = llmprotocol.StopUnknown
	}
	return &llmprotocol.Response{
		Generation: 1, ID: state.responseID, CreatedAt: time.Now().UTC(),
		Model: state.model, Output: output, StopReason: state.stop,
		SourceStopReason: state.sourceStop, UpstreamProvider: state.provider,
		UpstreamServiceTier: state.serviceTier,
		ProviderStopReason:  state.providerStop, StopDetails: state.stopDetails,
		Usage: state.usage,
	}, nil
}

func (r *OpenAIRouter) finalizeSemanticStreamingResponse(ctx *RequestContext, streamErr error) {
	if ctx == nil || ctx.StreamingComplete {
		return
	}
	ctx.StreamingComplete = true
	// A codec error an earlier chunk raised is the stream's own failure, even
	// when the chunk that ends the stream raises nothing: each chunk has its
	// own buffers, and at the end the codec replays its stored failure as the
	// stream's failed event, which would otherwise be read as the provider's.
	if streamErr == nil {
		streamErr = ctx.SemanticStreamErr
	}
	if streamErr != nil || ctx.SemanticStreamState == nil || !ctx.SemanticStreamState.terminal {
		ctx.StreamingAborted = true
	}
	semanticResponse, responseErr := ctx.SemanticStreamState.response()
	if responseErr == nil {
		// The buffered copy (cache, replay) is not minted: the reconstruction
		// keeps neither the reasoning_details that carried Claude's signature
		// nor the stream's block boundaries, so a marker minted here could sign
		// Claude's own thinking or differ from the one the client received.
		ctx.SemanticResponse = semanticResponse
	} else {
		ctx.StreamingAborted = true
	}
	// The terminal event arrived and nothing broke: a policy-service turn
	// commits once the response's final frame has been sent, and only then
	// caches its reply.
	commitDeferred := !ctx.StreamingAborted && selectionCommitsOnCompletion(ctx)
	refused := commitDeferred && llmprotocol.ResponseRefused(semanticResponse)
	if refused {
		// A refused turn is delivered but never recorded, and never cached.
		declineRefusedTurn(ctx)
		commitDeferred = false
	}
	if commitDeferred {
		deferSelectionCompletion(ctx, nil)
	}
	completionLatency := time.Duration(0)
	if !ctx.StartTime.IsZero() {
		completionLatency = time.Since(ctx.StartTime)
		if ctx.RequestModel != "" {
			metrics.RecordModelCompletionLatency(ctx.RequestModel, completionLatency.Seconds())
		}
	}
	inflight.End(ctx.InflightModel, ctx.InflightToken)
	ctx.InflightToken = 0

	r.classStreamFailure(ctx, semanticResponse, responseErr, streamErr)
	if commitDeferred && ctx.ResponseFailureClass == "" {
		// A policy turn whose lease was lost while it streamed cannot be
		// recorded: the cell failed it. The frames are gone, so it is classed
		// before its usage line, and the commit then fails as before.
		if err := selectionCompletionCommittable(ctx); err != nil {
			recordTurnFailure(ctx, selectionFailureUnavailable, ctx.SemanticStreamState != nil && len(ctx.SemanticStreamState.items) > 0)
		}
	}
	usage := truncatedStreamUsage(ctx, r.takeNeutralResponseUsage(ctx))
	r.reportSemanticStreamingUsage(ctx, completionLatency, usage)
	if !usage.estimated {
		// The calibrator learns the distance between the Router's own estimate
		// and a provider count. Feeding it the estimate would teach it that
		// the two already agree.
		r.calibrateTokenEstimator(ctx, usage.promptTokens)
	}

	if responseErr != nil {
		logging.ComponentWarnEvent("extproc", "neutral_stream_reconstruction_skipped", map[string]interface{}{
			"request_id": ctx.RequestID,
			"error":      responseErr.Error(),
		})
		return
	}
	encoded, err := r.encodeClientResponse(*semanticResponse, ctx)
	if err != nil {
		logging.ComponentWarnEvent("extproc", "neutral_stream_replay_encode_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"error":      err.Error(),
		})
		return
	}
	// An unrecorded turn is not cached: a retry served from the cache would
	// leave it unrecorded for good.
	if commitDeferred {
		deferSelectionCompletion(ctx, func() { r.updateResponseCache(ctx, encoded) })
		stageRaylineARCAppendSource(ctx, encoded)
	} else if !refused {
		r.updateResponseCache(ctx, encoded)
	}
	r.scheduleSemanticResponseMemoryStore(ctx, semanticResponse)
	r.persistResponseObject(ctx)
	r.attachRouterReplayResponse(ctx, encoded, true)
}

// classStreamFailure classes a streamed turn that did not deliver a served
// reply: a refusal, an error the provider raised mid-stream, or a 2xx stream
// that ended without its terminal event, or an in-band stream error. A stream
// the client or the proxy ended first (a receive error) is client_ended.
func (r *OpenAIRouter) classStreamFailure(
	ctx *RequestContext,
	semanticResponse *llmprotocol.Response,
	responseErr error,
	streamErr error,
) {
	state := ctx.SemanticStreamState
	sent := state != nil && len(state.items) > 0
	if ctx.StreamEndedAtSend {
		// The chunk whose Send failed delivered nothing: only what earlier,
		// sent chunks carried reached the client, whatever the class.
		sent = ctx.DeliveredStreamItems > 0
	}
	if plan := ctx.HostRetry; plan != nil && !plan.exposed {
		// Held for a host retry, the call's frames never reached the client.
		sent = ctx.DeliveredStreamItems > 0
	}
	var inBand *llmprotocol.ProtocolError
	switch {
	case responseErr == nil && llmprotocol.ResponseRefused(semanticResponse):
		recordTurnFailure(ctx, turnFailureRefusal, contentBeforeRefusal(semanticResponse))
	case streamErr != nil && errors.As(streamErr, &inBand):
		// An in-band stream error: the Router's own deadline cut, or a
		// provider stream the codec rejected. A receive error (the client or
		// the proxy ended the exchange) is classed client_ended below.
		class := turnFailureUpstreamError
		if routerStreamCutCodes[inBand.Code] {
			class = turnFailureTimeout
		}
		if plan := ctx.HostRetry; inBand.Code == reservedArmFailedCode && plan != nil && plan.failedClass != "" {
			class = plan.failedClass
		}
		recordTurnFailureDetail(ctx, class, codecStreamFailureDetail(inBand), sent)
		logToolArgumentsRefusal(ctx, streamErr)
	case responseErr != nil && (streamErr == nil || ctx.StreamEndedByReceiveError) && state != nil && state.terminal && state.failed == nil:
		// The stream ended properly but its output cannot be reconstructed
		// (an item never completed): the arm's reply is unusable.
		recordTurnFailureDetail(ctx, turnFailureUpstreamError, "stream_reconstruction_failed", sent)
	case ctx.StreamEndedByReceiveError && ctx.ResponseFailureClass == "" && (state == nil || !state.terminal && state.failed == nil):
		// Only a stream the provider had not finished: a provider failure
		// already observed, or a terminal whose output cannot be rebuilt,
		// keeps its own class; a complete stream records no failure.
		recordTurnFailureDetail(ctx, turnFailureClientEnded, clientEndedDetail(streamErr), sent)
	case streamErr != nil && !ctx.StreamEndedByReceiveError || state == nil:
	case state.failed != nil:
		failed := state.failed
		if state.upstreamFailed != nil {
			failed = state.upstreamFailed
		}
		recordTurnFailureDetail(ctx, streamFailureClass(failed), providerStreamFailureDetail(failed), sent)
	case !state.terminal:
		recordTurnFailure(ctx, turnFailureStreamCut, sent)
	}
}

// truncatedStreamUsage settles what a turn the platform cut actually cost.
//
// A stream that never reached its terminal event has no reconstructed response
// to read usage from, but the counts the upstream did send before the cut are
// still authoritative, and they are what the turn cost.
//
// When none arrived the turn is counted from what the Router itself forwarded,
// on a line that says the counts are an estimate. A turn that carried nothing
// at all is still named as uncounted, because there is nothing to estimate
// from and a number invented there would be a number about money.
func truncatedStreamUsage(ctx *RequestContext, usage responseUsageMetrics) responseUsageMetrics {
	if !usage.invalid || !ctx.StreamingAborted {
		return usage
	}
	if ctx.SemanticStreamState != nil {
		usage = responseUsageFromSemanticUsage(ctx.SemanticStreamState.usage)
		if usage.invalid {
			// The terminal the codec wrote for the cut has already reconciled
			// the count (reconciledTruncationUsage), and what it restated is
			// an estimate by provenance. That is the row, not a reason to
			// discard the stream's own input legs and measure everything.
			usage = responseUsageFromRestatedUsage(ctx.SemanticStreamState.usage)
		}
	}
	if !usage.invalid {
		return outputRestatedPastSnapshot(ctx, usage)
	}
	if estimated, carried := estimatedTruncatedStreamUsage(ctx); carried {
		// The counts are the Router's estimate; a charge the upstream
		// stated before the cut is still the upstream's.
		estimated.providerCost = usage.providerCost
		return estimated
	}
	logging.ComponentWarnEvent("extproc", "stream_truncated_uncounted", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      ctx.RequestModel,
		"reason":     usage.invalidReason,
	})
	return usage
}

func (r *OpenAIRouter) reportSemanticStreamingUsage(
	ctx *RequestContext,
	completionLatency time.Duration,
	usage responseUsageMetrics,
) {
	if ctx == nil {
		return
	}
	ctx.RaylineARCTransaction.stageCallUsage(usage)
	if usage.invalid {
		// The turn still happened and the upstream may have billed it. It
		// gets its usage record, with every count it never stated null, so
		// no call goes unaccounted for. A request with no resolved model
		// writes none, as on every other path.
		if ctx.RequestModel != "" {
			r.recordResponseCost(ctx, completionLatency, responseUsageMetrics{providerCost: usage.providerCost})
		}
		return
	}
	totalTokens := responseUsageTotal(usage)
	if r.RateLimiter != nil && ctx.RateLimitCtx != nil && totalTokens > 0 {
		r.RateLimiter.Report(*ctx.RateLimitCtx, ratelimit.TokenUsage{
			InputTokens:  usage.promptTokens,
			OutputTokens: usage.completionTokens,
			TotalTokens:  totalTokens,
		})
	}
	if totalTokens > 0 {
		recordSessionTurn(ctx, usage, r.sessionTurnPricing(ctx.RequestModel))
	}
	if ctx.RequestModel == "" {
		return
	}
	recordModelUsageTokens(ctx.RequestModel, usage)
	metrics.RecordModelWindowedRequest(
		ctx.RequestModel,
		completionLatency.Seconds(),
		int64(usage.promptTokens),
		int64(usage.completionTokens),
		false,
		false,
	)
	if usage.completionTokens > 0 && completionLatency > 0 {
		timePerToken := completionLatency.Seconds() / float64(usage.completionTokens)
		metrics.RecordModelTPOT(ctx.RequestModel, timePerToken)
		latency.UpdateTPOT(ctx.RequestModel, timePerToken)
	}
	replayUsage := r.recordResponseCost(ctx, completionLatency, usage)
	r.updateRouterReplayUsageCost(ctx, replayUsage)
	r.observeRouterLearningUsageTelemetry(ctx, completionLatency, usage, replayUsage)
}
