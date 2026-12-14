// Copyright 2025-2026 vLLM Semantic Router.
// Modifications Copyright 2026 The Rayline Authors.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from vLLM Semantic Router
// (https://github.com/vllm-project/semantic-router) and modified by the
// Rayline Authors. See rayline-core/NOTICE.

package llmprotocol

type UnknownFieldPolicy string

const (
	UnknownReject UnknownFieldPolicy = "reject"
	// UnknownCapture accepts a member no wire struct names, wherever it sits.
	// A top-level member and a member nested inside a modelled struct are the
	// same class of fact: the client and the provider agree on something this
	// contract happens not to model, and the Router routes the conversation
	// rather than reading it. The member is carried back out to its own wire
	// format and dropped, with its path counted, by any other target.
	//
	// It relaxes exactly one rule. Malformed JSON, a duplicate key, a
	// non-canonical spelling of a member the struct does name, and every hard
	// limit still refuse the request.
	UnknownCapture            UnknownFieldPolicy = "capture"
	UnknownPreserveSameFormat UnknownFieldPolicy = "preserve_same_format"
	// UnknownDropUpstream is as strict as UnknownReject on the client
	// boundary and tolerant on the provider boundary: an upstream response
	// member the wire contract does not name is removed before decoding and
	// its path is reported. Only the engine's response leg derives it; no
	// configured policy may hold it, so a request is never decoded under it.
	UnknownDropUpstream UnknownFieldPolicy = "drop_upstream"
)

type LossyPolicy string

const (
	LossyReject              LossyPolicy = "reject"
	LossyAllowWithDiagnostic LossyPolicy = "allow_with_diagnostic"
)

type MissingIDPolicy string

const (
	MissingIDReject         MissingIDPolicy = "reject"
	MissingIDGenerateStable MissingIDPolicy = "generate_stable"
)

type SourcePreservationPolicy string

const (
	SourceDisabled          SourcePreservationPolicy = "disabled"
	SourceBoundedSameFormat SourcePreservationPolicy = "bounded_same_format"
)

type Policy struct {
	UnknownFields      UnknownFieldPolicy
	LossyFeatures      LossyPolicy
	MissingStableIDs   MissingIDPolicy
	SourcePreservation SourcePreservationPolicy
	Limits             Limits
	// PublishProviderCost has the encoders restate the charge an upstream
	// stated on its usage (ProviderCost) as OpenRouter spells it: usage.cost,
	// usage.is_byok and usage.cost_details. Only a Router whose client is its
	// own accounting front (routerProxy, which records the charge and strips
	// it) sets it; by default no client is ever shown a provider's charge.
	PublishProviderCost bool
}

type Limits struct {
	BodyBytes int
	// SourceEnvelopeBytes is deliberately independent from BodyBytes. Source
	// preservation is optional fidelity state and must never cause a second
	// copy of a large accepted request or response.
	SourceEnvelopeBytes  int
	ModelBytes           int
	Instructions         int
	Messages             int
	Candidates           int
	Alternatives         int
	OutputItems          int
	ContentBlocks        int
	Citations            int
	CitationURLBytes     int
	CitationTitleBytes   int
	JSONDepth            int
	ToolResultDepth      int
	Tools                int
	ToolNameBytes        int
	ToolDescriptionBytes int
	IdentifierBytes      int
	SchemaBytes          int
	MetadataBytes        int
	MetadataEntries      int
	MetadataKeyBytes     int
	MetadataValueBytes   int
	ToolArgumentsBytes   int
	ReasoningEffortBytes int
	StopSequences        int
	StopBytes            int
	TextBytes            int
	MediaReferenceBytes  int
	MediaDataBytes       int
	SSEFrameBytes        int
	UnfinishedArguments  int
	Events               int
	Diagnostics          int
}

// defaultToolNameBytes is the tool-name ceiling a refusal falls back to when
// the policy sets none, so refusal text stays bounded under every policy.
const defaultToolNameBytes = 1024

func DefaultPolicy() Policy {
	return Policy{
		UnknownFields: UnknownCapture, LossyFeatures: LossyReject,
		MissingStableIDs:   MissingIDGenerateStable,
		SourcePreservation: SourceBoundedSameFormat,
		Limits: Limits{
			BodyBytes: 64 << 20, SourceEnvelopeBytes: 256 << 10,
			ModelBytes: 1024, Instructions: 256, Messages: 4096, Candidates: 32,
			Alternatives: 32, OutputItems: 4096, ContentBlocks: 16_384,
			Citations: 256, CitationURLBytes: 16 << 10, CitationTitleBytes: 16 << 10,
			JSONDepth: 128, ToolResultDepth: 8,
			Tools: 1024, ToolNameBytes: defaultToolNameBytes, ToolDescriptionBytes: 1 << 20,
			IdentifierBytes: 1024, SchemaBytes: 4 << 20, MetadataBytes: 64 << 10,
			MetadataEntries: 256, MetadataKeyBytes: 256, MetadataValueBytes: 8 << 10,
			ToolArgumentsBytes: 4 << 20, ReasoningEffortBytes: 32,
			StopSequences: 16, StopBytes: 64 << 10, TextBytes: 16 << 20,
			MediaReferenceBytes: 16 << 10, MediaDataBytes: 48 << 20,
			SSEFrameBytes: 1 << 20, UnfinishedArguments: 4 << 20,
			Events: 1_000_000, Diagnostics: 64,
		},
	}
}

type DiagnosticAction string

const (
	DiagnosticDropped      DiagnosticAction = "dropped"
	DiagnosticApproximated DiagnosticAction = "approximated"
	DiagnosticGenerated    DiagnosticAction = "generated"
	DiagnosticTruncated    DiagnosticAction = "truncated"
)

type Diagnostic struct {
	Source WireFormat
	Target WireFormat
	Field  string
	Action DiagnosticAction
	Reason string
}

type Diagnostics []Diagnostic

// ResponseRenderContext is bounded request context that a response wire
// contract may echo. It is not model output and must never be retained as
// provider state.
type ResponseRenderContext struct {
	PreviousResponseID string
}

// Envelope is bounded, ephemeral wire fidelity and rendering state. It must
// never be serialized into logs, snapshots, YAML, or usage records.
type Envelope struct {
	Format         WireFormat
	Generation     uint64
	Request        []byte
	Response       []byte
	SourceStop     string
	ResponseRender ResponseRenderContext
	// ReplayDisabled forbids sending Request as the provider body. Request
	// still holds the client's bytes for reading what the client asked for;
	// it is set when the decoder rewrote them (a stripped Router signature),
	// so the bytes are no longer the client's to resend.
	ReplayDisabled bool
}

func (envelope Envelope) CanReplay(format WireFormat, generation uint64, policy Policy, response bool) bool {
	if policy.SourcePreservation != SourceBoundedSameFormat || envelope.Format != format ||
		envelope.Generation == 0 || envelope.Generation != generation || envelope.ReplayDisabled {
		return false
	}
	if response {
		if envelope.ResponseRender.PreviousResponseID != "" {
			return false
		}
		return len(envelope.Response) > 0
	}
	return len(envelope.Request) > 0
}
