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
	"reflect"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

type anthropicContentBlockDecoder func(json.RawMessage, int, llmprotocol.Policy) (llmprotocol.Content, error)

func decodeAnthropicContentArray(
	raw json.RawMessage,
	policy llmprotocol.Policy,
	providerOutput bool,
	decodeBlock anthropicContentBlockDecoder,
) ([]llmprotocol.Content, error) {
	var blockBodies []json.RawMessage
	var err error
	if providerOutput {
		err = decodeProviderValue(raw, &blockBodies, policy)
	} else {
		err = decodeWireValue(raw, &blockBodies, policy)
	}
	if err != nil {
		return nil, err
	}
	contents := make([]llmprotocol.Content, 0, len(blockBodies))
	for index, blockBody := range blockBodies {
		content, err := decodeBlock(blockBody, index, policy)
		if err != nil {
			return nil, err
		}
		contents = append(contents, content)
	}
	return contents, nil
}

func decodeAnthropicRequestContentBlock(body json.RawMessage, index int, policy llmprotocol.Policy) (llmprotocol.Content, error) {
	typeName, err := anthropicRequestContentType(body)
	if err != nil {
		return llmprotocol.Content{}, err
	}
	if !anthropicModelledRequestContent[typeName] || anthropicVariantIsUnnamed(typeName, body) {
		return carriedAnthropicBlock(typeName, body), nil
	}
	return decodeAnthropicContentBlock(body, typeName, index, policy, false)
}

func decodeAnthropicResponseContentBlock(body json.RawMessage, index int, policy llmprotocol.Policy) (llmprotocol.Content, error) {
	typeName, err := anthropicResponseContentType(body)
	if err != nil {
		return llmprotocol.Content{}, err
	}
	if anthropicCarriedResponseBlock(typeName) {
		return carriedAnthropicBlock(typeName, body), nil
	}
	content, err := decodeAnthropicContentBlock(body, typeName, index, policy, true)
	if err == nil && content.Kind == llmprotocol.ContentText && len(content.CitationsRaw) > 0 {
		content.Citations = webSearchURLCitations(content.CitationsRaw, content.Text)
	}
	return content, err
}

func decodeAnthropicContentBlock(
	body json.RawMessage,
	typeName string,
	index int,
	policy llmprotocol.Policy,
	providerOutput bool,
) (llmprotocol.Content, error) {
	var block anthropicContentWire
	var err error
	if providerOutput {
		err = decodeProviderValue(body, &block, policy)
	} else {
		err = decodeWireValue(body, &block, policy)
	}
	if err != nil {
		return llmprotocol.Content{}, err
	}
	location := anthropicBlockLocation(typeName, index)
	if err := validateAnthropicContentVariant(body, typeName, location, providerOutput); err != nil {
		return llmprotocol.Content{}, err
	}
	if providerOutput && len(block.Citations) > 0 && !validProviderCitations(block.Citations) {
		return llmprotocol.Content{}, invalidProviderResponse("invalid_citations",
			location+": content.citations is not a list of typed citation objects")
	}
	content, err := decodeAnthropicTypedContent(typeName, block, policy)
	if err == nil && providerOutput && typeName == "text" {
		// Provider citations of any kind are carried; see webSearchURLCitations.
		content.CitationsRaw = carriedAnthropicCitations(block.Citations)
	}
	if err != nil || providerOutput {
		// Provider output is not carried: a member the upstream added to a
		// completion is dropped and reported by the response leg's own policy,
		// and re-emitting it into a client answer would assert a shape no
		// client contract states.
		return content, err
	}
	content.Extensions = captureUnnamedMembers(body, reflect.TypeOf(anthropicContentWire{}), llmprotocol.AnthropicMessagesV1)
	return content, nil
}

func decodeAnthropicTypedContent(
	typeName string,
	block anthropicContentWire,
	policy llmprotocol.Policy,
) (llmprotocol.Content, error) {
	switch typeName {
	case "text":
		return llmprotocol.Content{
			Kind: llmprotocol.ContentText, Text: block.Text,
			CitationsRaw: carriedAnthropicCitations(block.Citations),
			Cache:        decodeAnthropicCacheControl(block.CacheControl),
		}, nil
	case "thinking":
		if block.CacheControl != nil {
			return llmprotocol.Content{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot attach cache_control to thinking content", nil)
		}
		return llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Text: block.Thinking, Signature: block.Signature,
			Reasoning: llmprotocol.ReasoningScopeText,
		}, nil
	case "image", "document":
		content, err := decodeAnthropicMediaContent(typeName, block.Source)
		content.CitationsRaw = carriedAnthropicCitations(block.Citations)
		content.Cache = decodeAnthropicCacheControl(block.CacheControl)
		return content, err
	case "tool_use":
		arguments := string(block.Input)
		if len(block.Input) == 0 {
			arguments = `{}`
		}
		return llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: block.ID, Name: block.Name, Arguments: arguments, Caller: block.Caller}, Cache: decodeAnthropicCacheControl(block.CacheControl)}, nil
	case "tool_result":
		resultContent, err := decodeAnthropicRequestContent(block.Content, policy)
		if err != nil {
			return llmprotocol.Content{}, err
		}
		return llmprotocol.Content{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: block.ToolUseID, Content: resultContent, IsError: block.IsError}, Cache: decodeAnthropicCacheControl(block.CacheControl)}, nil
	default:
		return llmprotocol.Content{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "Anthropic content type is unsupported", nil)
	}
}

func decodeAnthropicCacheControl(cache *anthropicCacheControlWire) *llmprotocol.CacheDirective {
	if cache == nil {
		return nil
	}
	return &llmprotocol.CacheDirective{Type: cache.Type, TTL: cache.TTL, Scope: cache.Scope}
}

func encodeAnthropicCacheControl(cache *llmprotocol.CacheDirective) *anthropicCacheControlWire {
	if cache == nil {
		return nil
	}
	return &anthropicCacheControlWire{Type: cache.Type, TTL: cache.TTL, Scope: cache.Scope}
}

func decodeAnthropicMediaContent(typeName string, source *anthropicMediaSourceWire) (llmprotocol.Content, error) {
	if source == nil {
		return llmprotocol.Content{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "media_source_required", "Anthropic media source is required", nil)
	}
	if err := validateAnthropicMediaSource(typeName, source); err != nil {
		return llmprotocol.Content{}, err
	}
	kind := llmprotocol.ContentImage
	if typeName == "document" {
		kind = llmprotocol.ContentFile
	}
	return llmprotocol.Content{Kind: kind, MediaType: source.MediaType, Data: source.Data, URL: source.URL, FileID: source.FileID}, nil
}

func validateAnthropicMediaSource(typeName string, source *anthropicMediaSourceWire) error {
	switch source.Type {
	case "base64":
		return validateAnthropicBase64Source(source)
	case "url":
		return validateAnthropicURLSource(source)
	case "file":
		return validateAnthropicFileSource(source)
	case "text", "content":
		if typeName != "document" {
			return invalidAnthropicMediaSource("Anthropic image sources do not support this source type")
		}
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_document_source",
			"Anthropic document source cannot be represented by the neutral protocol",
			nil,
		)
	case "":
		return invalidAnthropicMediaSource("Anthropic media source type is required")
	default:
		return invalidAnthropicMediaSource("Anthropic media source type is invalid")
	}
}

func validateAnthropicBase64Source(source *anthropicMediaSourceWire) error {
	if source.Data == "" || source.MediaType == "" {
		return invalidAnthropicMediaSource("Anthropic base64 media sources require data and media_type")
	}
	if source.URL != "" || source.FileID != "" || len(source.Content) > 0 {
		return invalidAnthropicMediaSource("Anthropic base64 media sources cannot contain another source variant")
	}
	return nil
}

func validateAnthropicURLSource(source *anthropicMediaSourceWire) error {
	if source.URL == "" {
		return invalidAnthropicMediaSource("Anthropic URL media sources require url")
	}
	if source.Data != "" || source.MediaType != "" || source.FileID != "" || len(source.Content) > 0 {
		return invalidAnthropicMediaSource("Anthropic URL media sources cannot contain another source variant")
	}
	return nil
}

func validateAnthropicFileSource(source *anthropicMediaSourceWire) error {
	if source.FileID == "" {
		return invalidAnthropicMediaSource("Anthropic file media sources require file_id")
	}
	if source.Data != "" || source.MediaType != "" || source.URL != "" || len(source.Content) > 0 {
		return invalidAnthropicMediaSource("Anthropic file media sources cannot contain another source variant")
	}
	return nil
}

func invalidAnthropicMediaSource(message string) error {
	return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_media_source", message, nil)
}

func (AnthropicMessagesCodec) EncodeRequest(request llmprotocol.Request, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	if envelope.CanReplay(llmprotocol.AnthropicMessagesV1, request.Generation, policy, false) {
		return append([]byte(nil), envelope.Request...), nil, nil
	}
	if err := validateAnthropicEncodableRequest(request); err != nil {
		return nil, nil, err
	}
	request, placement := placeAutoCacheBreakpoint(request, policy)
	diagnostics, validationErr := anthropicRequestDiagnostics(request, policy)
	diagnostics = appendDiagnostics(placement, diagnostics, policy.Limits.Diagnostics)
	if validationErr != nil {
		return nil, diagnostics, validationErr
	}
	wire, diagnostics, err := buildAnthropicRequestWire(request, policy, diagnostics)
	if err != nil {
		return nil, diagnostics, err
	}
	body, encodeErr := marshalWire(wire)
	if encodeErr != nil {
		return nil, diagnostics, encodeErr
	}
	appendCarriedToolDrops(&diagnostics, request, llmprotocol.AnthropicMessagesV1, policy)
	appendReasoningDetailsDrops(&diagnostics, request.Messages, llmprotocol.AnthropicMessagesV1, policy)
	body, encodeErr = mergeUnmodeledFields(body, request, llmprotocol.AnthropicMessagesV1, &diagnostics, policy)
	if encodeErr != nil {
		return body, diagnostics, encodeErr
	}
	return replayEquivalentAnthropicSource(body, request, envelope, policy), diagnostics, nil
}

func validateAnthropicEncodableRequest(request llmprotocol.Request) error {
	if err := refuseConfigurationUpdates(request, "Anthropic Messages"); err != nil {
		return err
	}
	if request.Sampling.Temperature != nil && *request.Sampling.Temperature > 1 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_anthropic_temperature",
			"Anthropic Messages cannot represent a temperature above 1",
			nil,
		)
	}
	if len(request.Messages) == 0 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"anthropic_messages_required",
			"Anthropic Messages requires at least one conversation message",
			nil,
		)
	}
	maxTokens := int64(defaultAnthropicMaxOutputTokens)
	if request.Sampling.MaxOutputTokens != nil {
		maxTokens = *request.Sampling.MaxOutputTokens
	}
	return validateAnthropicReasoningBudget(request, maxTokens, llmprotocol.ErrorUnsupportedFeature)
}

func buildAnthropicRequestWire(
	request llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics llmprotocol.Diagnostics,
) (anthropicRequestWire, llmprotocol.Diagnostics, error) {
	wire, baseDiagnostics, baseErr := encodeAnthropicBaseRequest(request)
	diagnostics = appendDiagnostics(diagnostics, baseDiagnostics, policy.Limits.Diagnostics)
	if baseErr != nil {
		return anthropicRequestWire{}, diagnostics, baseErr
	}
	if instructionErr := encodeAnthropicInstructions(&wire, request, policy, &diagnostics); instructionErr != nil {
		return anthropicRequestWire{}, diagnostics, instructionErr
	}
	if messagesErr := appendAnthropicMessages(&wire, request.Messages, request.Trusted.SourceFormat); messagesErr != nil {
		return anthropicRequestWire{}, diagnostics, messagesErr
	}
	if toolsErr := appendAnthropicTools(&wire, request, policy, &diagnostics); toolsErr != nil {
		return anthropicRequestWire{}, diagnostics, toolsErr
	}
	// Gated on the tools this target encoded, as on Chat and Responses: a
	// choice over tools that were all dropped, such as a Responses turn that
	// declares only carried tools, is one the provider would refuse.
	if len(wire.Tools) == 0 {
		appendUnchoosableToolChoiceDrop(&diagnostics, policy, request, llmprotocol.AnthropicMessagesV1, 0)
		return wire, diagnostics, nil
	}
	if toolChoiceErr := encodeAnthropicToolChoice(&wire, request); toolChoiceErr != nil {
		return anthropicRequestWire{}, diagnostics, toolChoiceErr
	}
	return wire, diagnostics, nil
}

func anthropicRequestDiagnostics(request llmprotocol.Request, policy llmprotocol.Policy) (llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	if err := appendAnthropicContentDiagnostics(&diagnostics, request, policy); err != nil {
		return diagnostics, err
	}
	if err := appendAnthropicStateDiagnostics(&diagnostics, request, policy); err != nil {
		return diagnostics, err
	}
	return diagnostics, appendAnthropicOutputDiagnostics(&diagnostics, request, policy)
}

func appendAnthropicContentDiagnostics(
	diagnostics *llmprotocol.Diagnostics,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
) error {
	contentGroups := make([][]llmprotocol.Content, 0, len(request.Instructions)+len(request.Messages))
	for _, instruction := range request.Instructions {
		contentGroups = append(contentGroups, instruction.Content)
	}
	for _, message := range request.Messages {
		contentGroups = append(contentGroups, message.Content)
	}
	for _, contents := range contentGroups {
		contentDiagnostics, err := anthropicContentDiagnostics(contents, request.Trusted.SourceFormat, policy)
		*diagnostics = appendDiagnostics(*diagnostics, contentDiagnostics, policy.Limits.Diagnostics)
		if err != nil {
			return err
		}
	}
	return nil
}

func appendAnthropicStateDiagnostics(
	diagnostics *llmprotocol.Diagnostics,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
) error {
	if request.PreviousResponseID != "" || request.ConversationID != "" || request.Store != nil || request.Truncation != "" {
		return appendLossy(diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "conversation_state", "Messages has no stateful response reference")
	}
	return nil
}

func appendAnthropicOutputDiagnostics(
	diagnostics *llmprotocol.Diagnostics,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
) error {
	if request.ReasoningEffort == "none" || request.ReasoningEffort == "minimal" {
		return appendLossy(
			diagnostics,
			policy,
			request.Trusted.SourceFormat,
			llmprotocol.AnthropicMessagesV1,
			"reasoning_effort",
			"Messages does not define the requested reasoning effort",
		)
	}
	if request.OutputFormat.Kind == llmprotocol.OutputJSONObject {
		return appendLossy(diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "output_format", "Messages requires an explicit JSON Schema")
	}
	if request.OutputFormat.Kind != llmprotocol.OutputJSONSchema {
		return nil
	}
	if request.OutputFormat.Strict != nil && !*request.OutputFormat.Strict {
		return appendLossy(diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "output_format.strict", "Messages always enforces its output schema")
	}
	if request.OutputFormat.Name != "" && request.OutputFormat.Name != "structured_output" {
		appendProviderFieldOmission(diagnostics, policy, request.Trusted.SourceFormat, "output_format.name", "Messages output schemas are unnamed")
	}
	if request.OutputFormat.Description != "" {
		appendProviderFieldOmission(diagnostics, policy, request.Trusted.SourceFormat, "output_format.description", "Messages output schemas do not carry descriptions")
	}
	return nil
}

func encodeAnthropicBaseRequest(request llmprotocol.Request) (anthropicRequestWire, llmprotocol.Diagnostics, error) {
	wire := anthropicRequestWire{
		Model: request.Model, Stream: request.Stream, Temperature: request.Sampling.Temperature,
		TopP: request.Sampling.TopP, TopK: request.Sampling.TopK, StopSequences: append([]string(nil), request.Sampling.Stop...),
	}
	var diagnostics llmprotocol.Diagnostics
	if request.Sampling.MaxOutputTokens == nil {
		wire.MaxTokens = llmprotocol.Int64(defaultAnthropicMaxOutputTokens)
		diagnostics = append(diagnostics, llmprotocol.Diagnostic{
			Source: request.Trusted.SourceFormat,
			Target: llmprotocol.AnthropicMessagesV1,
			Field:  "max_tokens",
			Action: llmprotocol.DiagnosticGenerated,
			Reason: "Anthropic Messages requires an explicit output limit; the source request omitted one",
		})
	} else {
		wire.MaxTokens = llmprotocol.Int64(*request.Sampling.MaxOutputTokens)
	}
	switch request.ReasoningMode {
	case llmprotocol.ReasoningModeDisabled:
		wire.Thinking = &anthropicThinkingWire{Type: "disabled"}
	case llmprotocol.ReasoningModeAdaptive:
		wire.Thinking = &anthropicThinkingWire{Type: "adaptive", Display: request.ReasoningDisplay}
	case llmprotocol.ReasoningModeEnabled:
		if request.ReasoningBudgetTokens == nil {
			return wire, diagnostics, llmprotocol.NewError(
				llmprotocol.ErrorInvalidRequest,
				"reasoning_budget_required",
				"enabled reasoning requires a token budget",
				nil,
			)
		}
		wire.Thinking = &anthropicThinkingWire{Type: "enabled", BudgetTokens: llmprotocol.Int64(*request.ReasoningBudgetTokens), Display: request.ReasoningDisplay}
	default:
		if request.ReasoningBudgetTokens != nil {
			wire.Thinking = &anthropicThinkingWire{Type: "enabled", BudgetTokens: llmprotocol.Int64(*request.ReasoningBudgetTokens)}
		}
	}
	if userID := request.EndUserID; userID != "" {
		wire.Metadata = &anthropicMetadataWire{UserID: userID}
	}
	if request.Trusted.SourceFormat == llmprotocol.AnthropicMessagesV1 {
		// The client's own automatic-caching member goes back as written, so
		// a routed turn that changed only the model still replays the
		// client's bytes. Every other source gets a placed breakpoint; see
		// placeAutoCacheBreakpoint.
		wire.CacheControl = encodeAnthropicCacheControl(request.AutoCache)
	}
	if request.ReasoningEffort != "" || request.OutputFormat.Kind == llmprotocol.OutputJSONSchema {
		wire.OutputConfig = &anthropicOutputConfigWire{Effort: request.ReasoningEffort}
		if request.OutputFormat.Kind == llmprotocol.OutputJSONSchema {
			wire.OutputConfig.Format = &anthropicJSONOutputFormatWire{
				Type:   "json_schema",
				Schema: append(json.RawMessage(nil), request.OutputFormat.Schema...),
			}
		}
	}
	return wire, diagnostics, nil
}

func validateAnthropicReasoningBudget(
	request llmprotocol.Request,
	maxTokens int64,
	category llmprotocol.ErrorCategory,
) error {
	if request.ReasoningBudgetTokens == nil ||
		request.ReasoningMode != "" && request.ReasoningMode != llmprotocol.ReasoningModeEnabled {
		return nil
	}
	budget := *request.ReasoningBudgetTokens
	if budget >= 1024 && budget < maxTokens {
		return nil
	}
	code := "invalid_anthropic_reasoning_budget"
	if category == llmprotocol.ErrorUnsupportedFeature {
		code = "unsupported_anthropic_reasoning_budget"
	}
	return llmprotocol.NewError(
		category,
		code,
		"Anthropic reasoning budget must be at least 1024 and less than max_tokens",
		nil,
	)
}

func encodeAnthropicInstructions(
	wire *anthropicRequestWire,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) error {
	if len(request.Instructions) == 0 {
		return nil
	}
	contents := make([]llmprotocol.Content, 0)
	for _, instruction := range request.Instructions {
		if instruction.Role == llmprotocol.RoleDeveloper {
			if err := appendLossy(diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "instructions.role", "Messages cannot preserve developer authority"); err != nil {
				return err
			}
		}
		contents = append(contents, instruction.Content...)
	}
	encoded, err := encodeAnthropicContent(contents)
	if err == nil {
		wire.System = encoded
	}
	return err
}

func appendAnthropicMessages(
	wire *anthropicRequestWire,
	messages []llmprotocol.Message,
	source llmprotocol.WireFormat,
) error {
	for _, message := range regroupAnthropicMessages(withoutRouterSignedThinking(messages), source) {
		encoded, err := encodeAnthropicMessage(message)
		if err != nil {
			return err
		}
		wire.Messages = append(wire.Messages, encoded...)
	}
	if len(wire.Messages) == 0 && len(messages) > 0 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"anthropic_messages_required",
			"Anthropic Messages requires at least one conversation message",
			nil,
		)
	}
	return nil
}

func appendAnthropicTools(
	wire *anthropicRequestWire,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) error {
	encoded := make([]json.RawMessage, 0, len(request.Tools))
	for _, tool := range request.Tools {
		schema, folded := anthropicInputSchema(tool.InputSchema)
		if folded {
			if err := appendLossy(
				diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "tools.input_schema.combinator",
				"Messages refuses a top-level oneOf, anyOf or allOf; its branches were folded into the object",
			); err != nil {
				return err
			}
		}
		body, err := json.Marshal(anthropicToolWire{
			Name: llmprotocol.QualifiedToolName(tool.Namespace, tool.Name), Description: llmprotocol.FlattenedToolDescription(tool),
			InputSchema: schema,
			Strict:      tool.Strict, Type: tool.Type, CacheControl: encodeAnthropicCacheControl(tool.Cache),
		})
		if err != nil {
			return llmprotocol.NewError(llmprotocol.ErrorInternal, "encode_wire", "wire request could not be encoded", err)
		}
		if carriedForTarget(tool.Extensions, llmprotocol.AnthropicMessagesV1) {
			if body, err = mergeUnnamedMembersInto(body, tool.Extensions); err != nil {
				return err
			}
		}
		encoded = append(encoded, body)
	}
	for _, carried := range forwardedCarriedTools(request, llmprotocol.AnthropicMessagesV1) {
		if mapped := anthropicHostedTool(carried, llmprotocol.AnthropicMessagesV1); mapped != nil {
			encoded = append(encoded, mapped)
		}
	}
	if len(encoded) == 0 {
		return nil
	}
	var err error
	wire.Tools, err = json.Marshal(encoded)
	return err
}

func encodeAnthropicToolChoice(wire *anthropicRequestWire, request llmprotocol.Request) error {
	if request.ToolChoice.Mode != "" {
		wire.ToolChoice = &anthropicToolChoiceWire{}
		switch request.ToolChoice.Mode {
		case llmprotocol.ToolChoiceAuto:
			wire.ToolChoice.Type = "auto"
		case llmprotocol.ToolChoiceNone:
			wire.ToolChoice.Type = "none"
		case llmprotocol.ToolChoiceRequired:
			wire.ToolChoice.Type = "any"
		case llmprotocol.ToolChoiceNamed:
			wire.ToolChoice.Type, wire.ToolChoice.Name = "tool", request.ToolChoice.Name
		default:
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_choice", "tool choice is invalid", nil)
		}
		if request.ParallelToolCalls != nil {
			disable := !*request.ParallelToolCalls
			wire.ToolChoice.DisableParallelToolUse = &disable
		}
	}
	return nil
}

// regroupAnthropicMessages rejoins consecutive messages of one wire group --
// the tool results a client sent in one user message, the text beside them,
// and a steer placed after them -- into one user message, so the provider
// receives the client's grouping rather than one message per result. A
// message whose every block is carried for another format, such as a resent
// Responses reasoning item, leaves nothing to send, and Anthropic refuses a
// message with empty content, so it is skipped; Chat and Responses skip it
// the same way.
//
// A Chat or Responses history has no Messages grouping to keep: Responses
// sends each reasoning item, function call and call output as an item of its
// own, and Chat each tool result as a message of its own. Their consecutive
// messages of one Messages role are joined into one turn, so a turn's
// parallel tool_use blocks share one assistant message and their tool_result
// blocks the user message after it, as Claude writes them. Anthropic joins
// consecutive turns of one role itself, but OpenRouter's Messages adapters for
// other model families convert message by message, and pair each tool result
// with the calls of the assistant message right before it.
func regroupAnthropicMessages(messages []llmprotocol.Message, source llmprotocol.WireFormat) []llmprotocol.Message {
	joinsTurns := source != llmprotocol.AnthropicMessagesV1
	grouped := make([]llmprotocol.Message, 0, len(messages))
	for _, message := range messages {
		if messageDropsWhole(message.Content, llmprotocol.AnthropicMessagesV1) {
			continue
		}
		last := len(grouped) - 1
		if last >= 0 && joinsAnthropicTurn(grouped[last], message, joinsTurns) {
			joined := grouped[last]
			if anthropicUserSide(joined.Role) {
				joined.Role = llmprotocol.RoleUser
			}
			joined.Content = append(append([]llmprotocol.Content(nil), joined.Content...), message.Content...)
			grouped[last] = joined
			continue
		}
		grouped = append(grouped, message)
	}
	return grouped
}

// joinsAnthropicTurn reports whether message continues the Messages turn of
// previous: both are of one wire group of tool results, or, when joinsTurns,
// both are of one Messages role.
func joinsAnthropicTurn(previous, message llmprotocol.Message, joinsTurns bool) bool {
	if anthropicUserSide(previous.Role) && anthropicUserSide(message.Role) {
		return joinsTurns || message.WireGroup != 0 && previous.WireGroup == message.WireGroup
	}
	return joinsTurns && previous.Role == llmprotocol.RoleAssistant && message.Role == llmprotocol.RoleAssistant
}

func anthropicUserSide(role llmprotocol.Role) bool {
	return role == llmprotocol.RoleUser || role == llmprotocol.RoleTool
}

func encodeAnthropicMessage(message llmprotocol.Message) ([]anthropicMessageWire, error) {
	role := message.Role
	if role == llmprotocol.RoleDeveloper {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "developer_message_position", "developer messages must be normalized as instructions", nil)
	}
	if role == llmprotocol.RoleTool {
		role = llmprotocol.RoleUser
	}
	if role != llmprotocol.RoleSystem && role != llmprotocol.RoleUser && role != llmprotocol.RoleAssistant {
		return nil, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_role", "message role cannot be encoded as Anthropic Messages", nil)
	}
	content, err := encodeAnthropicContent(message.Content)
	if err != nil {
		return nil, err
	}
	return []anthropicMessageWire{{Role: string(role), Content: content}}, nil
}

func encodeAnthropicContent(contents []llmprotocol.Content) (json.RawMessage, error) {
	blocks := make([]json.RawMessage, 0, len(contents))
	for _, content := range contents {
		if content.Kind == llmprotocol.ContentUnmodeled {
			if carried, kept := carriedBlockBytes(content, llmprotocol.AnthropicMessagesV1); kept {
				blocks = append(blocks, carried)
			}
			continue
		}
		if _, carrierOnly := reasoningDetailsOf(content); carrierOnly {
			// An OpenRouter reasoning_details array with no thinking text:
			// Anthropic has no block that holds it (cross-family replay is
			// router-infra#95), and an empty thinking block is not one to send.
			continue
		}
		block, err := encodeAnthropicContentBlock(content)
		if err != nil {
			return nil, err
		}
		encoded, err := json.Marshal(block)
		if err != nil {
			return nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "encode_wire", "wire request could not be encoded", err)
		}
		if carriedForTarget(content.Extensions, llmprotocol.AnthropicMessagesV1) {
			if encoded, err = mergeUnnamedMembersInto(encoded, content.Extensions); err != nil {
				return nil, err
			}
		}
		blocks = append(blocks, encoded)
	}
	return json.Marshal(blocks)
}

func encodeAnthropicContentBlock(content llmprotocol.Content) (anthropicContentWire, error) {
	switch content.Kind {
	case llmprotocol.ContentText:
		return anthropicContentWire{
			Type: "text", Text: content.Text, Citations: content.CitationsRaw,
			CacheControl: encodeAnthropicCacheControl(content.Cache),
		}, nil
	case llmprotocol.ContentReasoning:
		if content.Cache != nil {
			return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot attach cache_control to thinking content", nil)
		}
		return anthropicContentWire{Type: "thinking", Thinking: content.Text, Signature: content.Signature, CacheControl: encodeAnthropicCacheControl(content.Cache)}, nil
	case llmprotocol.ContentImage, llmprotocol.ContentFile:
		if content.Kind == llmprotocol.ContentFile && content.Detail != "" {
			return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "file_detail", "Anthropic Messages cannot encode file detail", nil)
		}
		block := encodeAnthropicMediaBlock(content)
		block.Citations = content.CitationsRaw
		block.CacheControl = encodeAnthropicCacheControl(content.Cache)
		return block, nil
	case llmprotocol.ContentToolCall:
		block, err := encodeAnthropicToolCallBlock(content.ToolCall)
		block.CacheControl = encodeAnthropicCacheControl(content.Cache)
		return block, err
	case llmprotocol.ContentToolResult:
		block, err := encodeAnthropicToolResultBlock(content.ToolResult)
		block.CacheControl = encodeAnthropicCacheControl(content.Cache)
		return block, err
	case llmprotocol.ContentRefusal:
		if content.Cache != nil {
			return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot attach cache_control to refusal content", nil)
		}
		return anthropicContentWire{Type: "text", Text: content.Text}, nil
	default:
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "content cannot be encoded as Anthropic Messages", nil)
	}
}

func encodeAnthropicMediaBlock(content llmprotocol.Content) anthropicContentWire {
	typeName := "image"
	if content.Kind == llmprotocol.ContentFile {
		typeName = "document"
	}
	sourceType := "base64"
	if content.URL != "" {
		sourceType = "url"
	} else if content.FileID != "" {
		sourceType = "file"
	}
	return anthropicContentWire{Type: typeName, Source: &anthropicMediaSourceWire{
		Type: sourceType, MediaType: content.MediaType, Data: content.Data,
		URL: content.URL, FileID: content.FileID,
	}}
}

// wholeJSONObject reports arguments that are one complete JSON object, the
// form a tool_use "input" holds. It is a structural check with no depth limit
// of its own: the engine validated the call against its active policy before
// encoding (ValidateResponse, ValidateRequest), so a second, fixed limit here
// could only disagree with that one and drop input the policy admitted.
func wholeJSONObject(arguments []byte) bool {
	trimmed := bytes.TrimSpace(arguments)
	return len(trimmed) > 0 && trimmed[0] == '{' && json.Valid(trimmed)
}

func encodeAnthropicToolCallBlock(call *llmprotocol.ToolCall) (anthropicContentWire, error) {
	if call == nil {
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_call", "tool call is invalid", nil)
	}
	arguments := json.RawMessage(call.Arguments)
	if call.Incomplete && !wholeJSONObject(arguments) {
		// A tool_use block Claude was cut off writing at max_tokens. A
		// non-streaming Messages response keeps the block, with "input": {}
		// rather than the partial arguments, beside stop_reason "max_tokens"
		// (recorded live from claude-opus-5, 2026-10). Keeping it is what a
		// client following Anthropic's documented handling looks for: a
		// max_tokens stop whose last block is a tool_use means an
		// incomplete call, retried with a higher max_tokens. Dropping the
		// block would hide that, and the partial arguments are no JSON
		// object for "input" to hold. A cut call whose arguments are a
		// whole object (a refused call, or one the provider already gave
		// as {}) keeps them: they are what the provider sent.
		arguments = json.RawMessage(`{}`)
	}
	if !json.Valid(arguments) {
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_arguments", "tool arguments must be JSON", nil)
	}
	return anthropicContentWire{
		Type: "tool_use", ID: call.ID, Name: llmprotocol.QualifiedToolName(call.Namespace, call.Name),
		Input: arguments, Caller: call.Caller,
	}, nil
}

func encodeAnthropicToolResultBlock(result *llmprotocol.ToolResult) (anthropicContentWire, error) {
	if result == nil {
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_result", "tool result is invalid", nil)
	}
	content, err := encodeAnthropicContent(result.Content)
	if err != nil {
		return anthropicContentWire{}, err
	}
	return anthropicContentWire{Type: "tool_result", ToolUseID: result.CallID, Content: content, IsError: result.IsError}, nil
}

func anthropicContentDiagnostics(contents []llmprotocol.Content, source llmprotocol.WireFormat, policy llmprotocol.Policy) (llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	appendCarriedBlockDrops(&diagnostics, contents, llmprotocol.AnthropicMessagesV1, policy)
	for _, content := range contents {
		// URL citations derived from Anthropic's own raw citations are not
		// lost: the raw ones are what this encoder writes.
		if len(content.Citations) > 0 && len(content.CitationsRaw) == 0 {
			if err := appendLossy(&diagnostics, policy, source, llmprotocol.AnthropicMessagesV1, "content.citations", "Messages cannot represent URL citations"); err != nil {
				return diagnostics, err
			}
		}
		if content.Kind == llmprotocol.ContentRefusal {
			if err := appendLossy(&diagnostics, policy, source, llmprotocol.AnthropicMessagesV1, "content.refusal", "Messages represents refusal as ordinary text"); err != nil {
				return diagnostics, err
			}
		}
		if content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil {
			nested, err := anthropicContentDiagnostics(content.ToolResult.Content, source, policy)
			diagnostics = appendDiagnostics(diagnostics, nested, policy.Limits.Diagnostics)
			if err != nil {
				return diagnostics, err
			}
		}
	}
	return diagnostics, nil
}
