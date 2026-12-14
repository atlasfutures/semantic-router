// Copyright 2025-2026 vLLM Semantic Router.
// Modifications Copyright 2026 The Rayline Authors.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from vLLM Semantic Router
// (https://github.com/vllm-project/semantic-router) and modified by the
// Rayline Authors. See rayline-core/NOTICE.

package protocolcodec

import (
	"context"
	"errors"
	"math"
	"strings"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

func (state *streamState) completeItem(event llmprotocol.Event) (llmprotocol.Event, error) {
	event, err := state.prepareItemCompletion(event)
	if err != nil {
		return llmprotocol.Event{}, err
	}
	if err := state.validateCompletedItemContent(event); err != nil {
		return llmprotocol.Event{}, err
	}
	state.markItemComplete(event.ItemIndex)
	return event, nil
}

func (state *streamState) prepareItemCompletion(event llmprotocol.Event) (llmprotocol.Event, error) {
	if !state.items[event.ItemIndex] || state.completedItems[event.ItemIndex] {
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_item_lifecycle", "upstream completed an inactive output item", nil)
	}
	expectedItemID := state.itemIDs[event.ItemIndex]
	if event.ItemID != "" && event.ItemID != expectedItemID {
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_item_id_mismatch", "upstream completion changed its output item ID", nil)
	}
	event.ItemID = expectedItemID
	if state.itemKinds[event.ItemIndex] == llmprotocol.ContentToolCall {
		completed, err := state.completeToolItem(event)
		if err != nil {
			return llmprotocol.Event{}, err
		}
		event = completed
	} else if event.Content == nil && state.itemKinds[event.ItemIndex] != "" {
		event.Content = &llmprotocol.Content{Kind: state.itemKinds[event.ItemIndex]}
	}
	return event, nil
}

func (state *streamState) validateCompletedItemContent(event llmprotocol.Event) error {
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentGeneratedImage {
		if err := llmprotocol.ValidateGeneratedImage(event.Content.GeneratedImage, state.policy.Limits); err != nil {
			return upstreamSemanticValidationError(err)
		}
		if err := state.validateCompletedGeneratedImage(event.ItemIndex, event.Content.GeneratedImage); err != nil {
			return err
		}
	}
	return nil
}

func (state *streamState) completeToolItem(event llmprotocol.Event) (llmprotocol.Event, error) {
	arguments, complete, err := state.finalToolArguments(event)
	if err != nil {
		return llmprotocol.Event{}, err
	}
	if !complete {
		arguments, complete, err = state.normalizeToolArguments(arguments)
		if err != nil {
			return llmprotocol.Event{}, err
		}
	}
	if !complete && !llmprotocol.TruncatedJSONObject(arguments, state.policy.Limits.JSONDepth) {
		// A whole JSON value that is not an object, or an object with a
		// duplicate member, is no prefix of a call: it is malformed now.
		return llmprotocol.Event{}, state.refusedToolArguments(event.ItemIndex, arguments, "item_completed")
	}
	incomplete := !complete || event.ToolCall != nil && event.ToolCall.Incomplete
	if incomplete {
		facts := state.toolArgumentsFacts(event.ItemIndex, arguments)
		state.cutFacts = &facts
	}
	call := state.toolCalls[event.ItemIndex]
	if event.ToolCall != nil {
		call, err = state.mergeStreamToolIdentity(call, *event.ToolCall)
		if err != nil {
			return llmprotocol.Event{}, err
		}
	}
	if err := state.validateStreamToolIdentity(call, true); err != nil {
		return llmprotocol.Event{}, err
	}
	if err := state.claimStreamToolCallID(event.ItemIndex, call.ID); err != nil {
		return llmprotocol.Event{}, err
	}
	call.Arguments = string(arguments)
	// The item completes either way, so the same-item and lifecycle rules see
	// it finished; whether the turn may end with it is decided at the
	// terminal (validateCompletedLifecycle) or at the stream's end (finalize).
	call.Incomplete = incomplete
	if incomplete {
		state.cutItems[event.ItemIndex] = true
	}
	event.ToolCall = &call
	return event, nil
}

func (state *streamState) mergeStreamToolIdentity(current, incoming llmprotocol.ToolCall) (llmprotocol.ToolCall, error) {
	if err := state.validateStreamToolIdentity(incoming, false); err != nil {
		return llmprotocol.ToolCall{}, err
	}
	if incoming.ID != "" {
		if current.ID != "" && current.ID != incoming.ID {
			return llmprotocol.ToolCall{}, llmprotocol.NewError(
				llmprotocol.ErrorUpstreamUnavailable,
				"stream_tool_identity_mismatch",
				"upstream stream changed a tool call ID",
				nil,
			)
		}
		current.ID = incoming.ID
	}
	if incoming.Name != "" {
		if current.Name != "" && current.Name != incoming.Name {
			return llmprotocol.ToolCall{}, llmprotocol.NewError(
				llmprotocol.ErrorUpstreamUnavailable,
				"stream_tool_identity_mismatch",
				"upstream stream changed a tool name",
				nil,
			)
		}
		current.Name = incoming.Name
	}
	// The namespace is optional on a Responses item's start and may first
	// appear on its completion; like the name, it may be learned once and
	// never changed.
	if incoming.Namespace != "" {
		if current.Namespace != "" && current.Namespace != incoming.Namespace {
			return llmprotocol.ToolCall{}, llmprotocol.NewError(
				llmprotocol.ErrorUpstreamUnavailable,
				"stream_tool_identity_mismatch",
				"upstream stream changed a tool namespace",
				nil,
			)
		}
		current.Namespace = incoming.Namespace
	}
	return current, nil
}

func (state *streamState) claimStreamToolCallID(itemIndex int, callID string) error {
	if callID == "" {
		return nil
	}
	if index, duplicate := state.toolCallIndexes[callID]; duplicate && index != itemIndex {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"duplicate_stream_tool_call_id",
			"upstream stream reused a tool call ID",
			nil,
		)
	}
	state.toolCallIndexes[callID] = itemIndex
	return nil
}

func (state *streamState) validateStreamToolIdentity(call llmprotocol.ToolCall, required bool) error {
	if len(call.ID) > state.policy.Limits.IdentifierBytes || len(call.Name) > state.policy.Limits.ToolNameBytes {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"stream_tool_identity_limit",
			"upstream streamed tool identity exceeds the configured limit",
			nil,
		)
	}
	if required && (strings.TrimSpace(call.ID) == "" || strings.TrimSpace(call.Name) == "") {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"stream_tool_identity_required",
			"upstream streamed tool call requires an ID and name",
			nil,
		)
	}
	return nil
}

func (state *streamState) validateStreamToolArgumentAppend(current []byte, incoming string) error {
	for _, limit := range []int{
		state.policy.Limits.UnfinishedArguments,
		state.policy.Limits.ToolArgumentsBytes,
	} {
		if limit > 0 && (len(current) > limit || len(incoming) > limit-len(current)) {
			return llmprotocol.NewError(
				llmprotocol.ErrorUpstreamUnavailable,
				"tool_arguments_limit",
				"streamed tool arguments exceed the configured limit",
				nil,
			)
		}
	}
	return nil
}

// finalToolArguments returns a completing tool item's arguments and whether
// they are a complete JSON object. Arguments that are not are not an error
// here: the item is held as cut until the terminal says why (see cutItems).
func (state *streamState) finalToolArguments(event llmprotocol.Event) ([]byte, bool, error) {
	arguments := state.toolArguments[event.ItemIndex]
	if event.ToolCall != nil && event.ToolCall.Arguments != "" {
		if err := state.validateStreamToolArgumentAppend(nil, event.ToolCall.Arguments); err != nil {
			return nil, false, err
		}
		if len(arguments) > 0 && string(arguments) != event.ToolCall.Arguments &&
			!state.settlesTo(arguments, event.ToolCall.Arguments) {
			return nil, false, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_tool_arguments_mismatch", "upstream final tool arguments do not match streamed arguments", nil)
		}
		arguments = []byte(event.ToolCall.Arguments)
	}
	return arguments, isJSONObject(arguments, state.policy.Limits.JSONDepth), nil
}

func (state *streamState) markItemComplete(itemIndex int) {
	state.completedItems[itemIndex] = true
	for key := range state.itemTextBytes {
		if key.item != itemIndex {
			continue
		}
		delete(state.itemTextBytes, key)
		delete(state.itemTextRunes, key)
		delete(state.itemCitations, key)
	}
	delete(state.toolArguments, itemIndex)
	delete(state.toolArgumentChunks, itemIndex)
}

func (state *streamState) applyEventEvidence(event llmprotocol.Event) (llmprotocol.Event, error) {
	prepared, err := state.applyUsageEvidence(event)
	if err != nil {
		return llmprotocol.Event{}, err
	}
	event = prepared
	if event.StopReason != "" {
		state.stop = event.StopReason
	}
	if event.Type != llmprotocol.EventResponseCompleted && event.Type != llmprotocol.EventResponseFailed {
		return event, nil
	}
	return state.applyTerminalEvent(event)
}

func (state *streamState) applyUsageEvidence(event llmprotocol.Event) (llmprotocol.Event, error) {
	if event.Usage == nil {
		return event, nil
	}
	current := state.usage
	if event.Type == llmprotocol.EventResponseFailed && event.Failure == llmprotocol.FailureTruncated {
		current = concedeOutputToTruncation(current, *event.Usage)
	}
	merged, restated, err := mergeMonotonicUsage(current, *event.Usage)
	if err != nil {
		return llmprotocol.Event{}, err
	}
	for _, field := range restated {
		state.noteStateDiagnostic(llmprotocol.Diagnostic{
			Source: state.context.Source, Field: "usage." + field, Action: llmprotocol.DiagnosticDropped,
			Reason: "the provider restated a usage counter lower mid-stream; its latest statement is kept",
		})
	}
	state.usage = merged
	usage := state.usage
	event.Usage = &usage
	return event, nil
}

func (state *streamState) applyTerminalEvent(event llmprotocol.Event) (llmprotocol.Event, error) {
	var err error
	if event.Type == llmprotocol.EventResponseCompleted {
		event, err = state.validateCompletedEvent(event)
	} else {
		if err := state.heldCutFailure(llmprotocol.StopError, true); err != nil {
			return llmprotocol.Event{}, err
		}
		if event.Usage == nil && state.usage.State == llmprotocol.UsageAvailable {
			usage := state.usage
			event.Usage = &usage
		}
		event, err = validateFailedEvent(event)
	}
	if err != nil {
		return llmprotocol.Event{}, err
	}
	state.terminal = true
	return event, nil
}

func (state *streamState) validateCompletedEvent(event llmprotocol.Event) (llmprotocol.Event, error) {
	if err := state.validateCompletedLifecycle(event); err != nil {
		return llmprotocol.Event{}, err
	}
	event, err := validateCompletedStopReason(event)
	if err != nil {
		return llmprotocol.Event{}, err
	}
	if event.Usage == nil {
		usage := state.usage
		event.Usage = &usage
	}
	if err := llmprotocol.ValidateUsage(*event.Usage); err != nil {
		return llmprotocol.Event{}, err
	}
	return event, nil
}

func (state *streamState) validateCompletedLifecycle(event llmprotocol.Event) error {
	if !state.started {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_start_missing", "upstream stream completed before response start", nil)
	}
	if len(state.items) == 0 && !llmprotocol.EmptyOutputStop(event.StopReason) {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_output_missing", "upstream stream completed without output", nil)
	}
	for itemIndex := range state.items {
		if !state.completedItems[itemIndex] {
			return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_item_incomplete", "upstream stream completed with an active output item", nil)
		}
	}
	if len(state.toolArguments) != 0 {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_tool_arguments_incomplete", "upstream stream completed with unfinished tool arguments", nil)
	}
	if err := state.heldCutFailure(event.StopReason, false); err != nil {
		return err
	}
	if event.Error != nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_terminal_shape", "completed stream cannot contain an error", nil)
	}
	return nil
}

// heldCutFailure decides a held cut tool item (see cutItems) when the turn
// ends: with a completion under stop, or with a failure.
//
//   - A failure ends the turn before anything is said about the item. The
//     provider's in-band error (an Anthropic error event, a Chat error
//     chunk, a Responses response.failed or error), the Router's own end
//     (its deadline cut, a transport or receive end, Finalize with a
//     reason), or a stream that ends with no terminal at all
//     (stream_incomplete), is what the client is told, in its format, as
//     it would be with no cut item held. The item is never reported as a
//     tool-argument error: the unfinished arguments are the symptom, the
//     failure is the cause, and the first failure wins.
//   - A completion under a length stop (max_tokens, or the context window
//     filling up) is the length stop it is.
//   - A completion under a refusal is the refusal it is: the provider
//     stopped the model mid-call, and the cut call stays incomplete.
//   - A completion under any other stop is the provider saying the reply
//     finished, so the item's arguments are simply malformed.
func (state *streamState) heldCutFailure(stop llmprotocol.StopReason, failed bool) error {
	if len(state.cutItems) == 0 || failed || llmprotocol.CutToolCallStop(stop) {
		return nil
	}
	return state.heldCutRefusal("terminal")
}

// normalizeToolArguments settles whole arguments that are an object to
// Anthropic but not to the strict validator, a repeated member or an
// unpaired surrogate escape, as Anthropic settles them
// (llmprotocol.NormalizeToolArguments), and reports whether they are now a
// whole object. The deltas already sent carried the model's bytes; the
// completed call, which a Responses client reads its arguments from and the
// Router records the turn by, carries the settled ones, so a replay of the
// call is strict. The diagnostic says so without saying what changed.
func (state *streamState) normalizeToolArguments(arguments []byte) ([]byte, bool, error) {
	normalized, err := llmprotocol.NormalizeToolArguments(arguments, state.policy.Limits.JSONDepth)
	if err != nil {
		return arguments, false, nil
	}
	// The streamed bytes were bounded as they arrived, but the re-encoding
	// can be longer (encoding/json writes U+2028 as a six-byte escape), so
	// the settled object is bounded again.
	if limit := state.policy.Limits.ToolArgumentsBytes; limit > 0 && len(normalized) > limit {
		return arguments, false, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"tool_arguments_limit",
			"settled tool arguments exceed the configured limit",
			nil,
		)
	}
	state.noteStateDiagnostic(llmprotocol.Diagnostic{
		Source: state.context.Source, Field: "tool_call.arguments", Action: llmprotocol.DiagnosticApproximated,
		Reason: "the model repeated a member or wrote an unpaired surrogate escape; the last member wins and the escape becomes U+FFFD, as Anthropic decodes them",
	})
	return normalized, true, nil
}

// settlesTo reports a completion whose arguments are the streamed ones as
// normalizeToolArguments settled them upstream of this state: an encoder's
// state sees the model's bytes in the deltas and the settled object at the
// completion.
func (state *streamState) settlesTo(streamed []byte, final string) bool {
	return settledArguments(streamed, final, state.policy.Limits.JSONDepth)
}

// settledArguments reports final as streamed settled by
// llmprotocol.NormalizeToolArguments. A Responses stream this Router wrote
// streams the model's bytes in its deltas and the settled object in
// function_call_arguments.done, so a Router reading one accepts that pair.
func settledArguments(streamed []byte, final string, maximumDepth int) bool {
	normalized, err := llmprotocol.NormalizeToolArguments(streamed, maximumDepth)
	return err == nil && string(normalized) == final
}

// refusedToolArguments is invalid_stream_tool_arguments for a tool item
// whose arguments were refused at stage, carrying their content-free facts
// as its cause (llmprotocol.ToolArgumentsFacts) so the refusal's log line
// can say why without saying what.
func (state *streamState) refusedToolArguments(itemIndex int, arguments []byte, stage string) *llmprotocol.ProtocolError {
	facts := state.toolArgumentsFacts(itemIndex, arguments)
	facts.Stage = stage
	refusal := invalidStreamToolArguments()
	refusal.Cause = &facts
	return refusal
}

// heldCutRefusal is invalid_stream_tool_arguments for the held cut item,
// with the facts taken when it was cut.
func (state *streamState) heldCutRefusal(stage string) *llmprotocol.ProtocolError {
	refusal := invalidStreamToolArguments()
	if state.cutFacts != nil {
		facts := *state.cutFacts
		facts.Stage = stage
		refusal.Cause = &facts
	}
	return refusal
}

func (state *streamState) toolArgumentsFacts(itemIndex int, arguments []byte) llmprotocol.ToolArgumentsFacts {
	facts := llmprotocol.DescribeToolArguments(arguments)
	facts.ToolName = state.toolCalls[itemIndex].Name
	chunks := state.toolArgumentChunks[itemIndex]
	facts.Chunks, facts.ChunkSplitRune = chunks.count, chunks.splitRune
	return facts
}

func validateCompletedStopReason(event llmprotocol.Event) (llmprotocol.Event, error) {
	if event.StopReason == "" {
		event.StopReason = llmprotocol.StopUnknown
	}
	if event.StopReason == llmprotocol.StopSequence && event.MatchedStopSequence == "" {
		return llmprotocol.Event{}, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"matched_stop_sequence_required",
			"upstream stop_sequence reason requires the matched sequence",
			nil,
		)
	}
	if event.StopReason != llmprotocol.StopSequence && event.MatchedStopSequence != "" {
		return llmprotocol.Event{}, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"matched_stop_sequence_reason",
			"upstream matched stop sequence requires stop_sequence reason",
			nil,
		)
	}
	return event, nil
}

func validateFailedEvent(event llmprotocol.Event) (llmprotocol.Event, error) {
	if event.Error == nil {
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_failure_shape", "failed stream requires an error", nil)
	}
	if event.Usage != nil {
		if err := llmprotocol.ValidateUsage(*event.Usage); err != nil {
			return llmprotocol.Event{}, err
		}
	}
	switch event.Failure {
	case "":
		event.Failure = llmprotocol.FailureTransport
	// FailureTruncated is the Router's own: a turn it ended after the upstream
	// had produced output. No decoder mints it; the engine re-scopes the
	// terminal once the caller has stated what the turn cost.
	case llmprotocol.FailureTransport, llmprotocol.FailureResponse, llmprotocol.FailureTruncated:
	default:
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_failure_scope", "failed stream has an invalid failure scope", nil)
	}
	return event, nil
}

// validateTruncationCause holds the cause to its contract: stated only on a
// terminal the host truncated, and only in the vocabulary the codecs render.
// A cause on any other event, or a word outside the vocabulary, is a host
// bug rather than a stream to translate.
func validateTruncationCause(event llmprotocol.Event) error {
	if event.Truncation == "" {
		return nil
	}
	if event.Type != llmprotocol.EventResponseFailed || event.Failure != llmprotocol.FailureTruncated {
		return llmprotocol.NewError(llmprotocol.ErrorInternal, "stream_truncation_cause_scope",
			"a truncation cause belongs on a truncated terminal only", nil)
	}
	switch event.Truncation {
	case llmprotocol.TruncationDeadline, llmprotocol.TruncationSilence, llmprotocol.TruncationTransport:
		return nil
	}
	return llmprotocol.NewError(llmprotocol.ErrorInternal, "stream_truncation_cause_unknown",
		"a truncation cause must be one the codecs render", nil)
}

// usageCountNames names usageCounts' entries for diagnostics.
var usageCountNames = []string{
	"input_uncached", "input_cache_read", "input_cache_write",
	"output_reasoning", "output_other", "input_total", "output_total", "total",
}

// usageSplitCounts is how many leading usageCounts entries are splits of a
// total (uncached, cache read, cache write, reasoning, other) rather than
// totals.
const usageSplitCounts = 5

// mergeMonotonicUsage merges a usage statement into a stream's usage. Totals
// never go backwards: a provider whose input, output or overall total
// decreases is contradicting itself, and the stream fails. A split of a
// total may be restated lower (a provider re-dividing input between cached
// and uncached, or output between reasoning and other): the latest statement
// is kept, and the field is returned so the caller records it, rather than
// failing a stream whose answer the client already has.
func mergeMonotonicUsage(current, update llmprotocol.Usage) (llmprotocol.Usage, []string, error) {
	if err := llmprotocol.ValidateUsage(update); err != nil {
		return llmprotocol.Usage{}, nil, err
	}
	if current.State == llmprotocol.UsageAvailable && update.State == llmprotocol.UsageUnavailable {
		return llmprotocol.Usage{}, nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "usage_evidence_decreased", "upstream streaming usage evidence became unavailable", nil)
	}
	currentCounts := usageCounts(current)
	updateCounts := usageCounts(update)
	merged := make([]llmprotocol.TokenCount, len(currentCounts))
	var restated []string
	for index := range merged {
		existing, incoming := currentCounts[index], updateCounts[index]
		if index < usageSplitCounts && existing.Value != nil && incoming.Value != nil && *existing.Value > *incoming.Value &&
			usageEvidenceRank(incoming.Provenance) >= usageEvidenceRank(existing.Provenance) {
			merged[index] = incoming
			restated = append(restated, usageCountNames[index])
			continue
		}
		value, err := mergeTokenCount(existing, incoming)
		if err != nil {
			if protocolError, ok := err.(*llmprotocol.ProtocolError); ok && protocolError.Code == "usage_decreased" {
				return llmprotocol.Usage{}, nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "usage_decreased",
					"upstream streaming usage counter decreased: "+usageCountNames[index], nil)
			}
			return llmprotocol.Usage{}, nil, err
		}
		merged[index] = value
	}
	result := usageFromCounts(mergedUsageState(current.State, update.State), merged)
	result.ProviderCost = mergeProviderCost(current.ProviderCost, update.ProviderCost)
	if err := deriveUsageTotal(&result); err != nil {
		return llmprotocol.Usage{}, nil, err
	}
	if err := llmprotocol.ValidateUsage(result); err != nil {
		return llmprotocol.Usage{}, nil, err
	}
	return result, restated, nil
}

func mergeTokenCount(existing, incoming llmprotocol.TokenCount) (llmprotocol.TokenCount, error) {
	if incoming.Value == nil {
		return existing, nil
	}
	if existing.Value != nil && *existing.Value > *incoming.Value {
		return llmprotocol.TokenCount{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "usage_decreased", "upstream streaming usage counter decreased", nil)
	}
	if existing.Value != nil && usageEvidenceRank(incoming.Provenance) < usageEvidenceRank(existing.Provenance) {
		return llmprotocol.TokenCount{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "usage_evidence_decreased", "upstream streaming usage evidence quality decreased", nil)
	}
	return incoming, nil
}

func mergedUsageState(current, update llmprotocol.UsageState) llmprotocol.UsageState {
	if update != "" {
		return update
	}
	if current != "" {
		return current
	}
	return llmprotocol.UsageUnavailable
}

func usageCounts(usage llmprotocol.Usage) []llmprotocol.TokenCount {
	return []llmprotocol.TokenCount{
		usage.InputUncached, usage.InputCacheRead, usage.InputCacheWrite,
		usage.OutputReasoning, usage.OutputOther, usage.InputTotal, usage.OutputTotal, usage.Total,
	}
}

func usageFromCounts(state llmprotocol.UsageState, counts []llmprotocol.TokenCount) llmprotocol.Usage {
	return llmprotocol.Usage{
		State: state, InputUncached: counts[0], InputCacheRead: counts[1], InputCacheWrite: counts[2],
		OutputReasoning: counts[3], OutputOther: counts[4], InputTotal: counts[5],
		OutputTotal: counts[6], Total: counts[7],
	}
}

func deriveUsageTotal(usage *llmprotocol.Usage) error {
	if usage.InputTotal.Value == nil || usage.OutputTotal.Value == nil ||
		usage.Total.Value != nil && usage.Total.Provenance != llmprotocol.UsageDerived {
		return nil
	}
	if *usage.OutputTotal.Value > math.MaxInt64-*usage.InputTotal.Value {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "usage_overflow", "upstream streaming usage total overflowed", nil)
	}
	value := *usage.InputTotal.Value + *usage.OutputTotal.Value
	usage.Total = llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageDerived}
	return nil
}

func usageEvidenceRank(provenance llmprotocol.UsageProvenance) int {
	switch provenance {
	case llmprotocol.UsageAuthoritative:
		return 3
	case llmprotocol.UsageDerived:
		return 2
	case llmprotocol.UsageEstimated:
		return 1
	default:
		return 0
	}
}

func (state *streamState) finalize(reason error) ([]llmprotocol.Event, error) {
	if state.terminal {
		return nil, nil
	}
	// A stream that ends without its terminal is incomplete whether or not
	// a cut tool item is held: the failed event below lets the item yield
	// (heldCutFailure), so the client is told stream_incomplete, or the
	// reason the stream was ended for.
	if reason == nil {
		reason = errors.New("upstream stream ended without a terminal event")
	}
	protocolError := streamFinalizationError(reason, "upstream stream ended before completion")
	event, err := state.next(llmprotocol.Event{Type: llmprotocol.EventResponseFailed, Error: protocolError, StopReason: llmprotocol.StopError})
	if err != nil {
		return nil, err
	}
	return []llmprotocol.Event{event}, nil
}

func streamFinalizationError(reason error, incompleteMessage string) *llmprotocol.ProtocolError {
	var protocolError *llmprotocol.ProtocolError
	if errors.As(reason, &protocolError) {
		return protocolError
	}
	protocolError = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_incomplete", incompleteMessage, reason)
	switch {
	case errors.Is(reason, context.Canceled):
		protocolError = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_canceled", "stream was canceled", reason)
	case errors.Is(reason, context.DeadlineExceeded):
		protocolError = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_timeout", "stream deadline was exceeded", reason)
	}
	return protocolError
}
