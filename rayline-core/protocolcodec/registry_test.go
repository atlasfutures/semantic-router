// Copyright 2025-2026 vLLM Semantic Router.
// Modifications Copyright 2026 The Rayline Authors.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from vLLM Semantic Router
// (https://github.com/vllm-project/semantic-router) and modified by the
// Rayline Authors. See rayline-core/NOTICE.

package protocolcodec

import (
	"testing"

	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

func TestRegistryCapabilitiesForResolvesBuiltinFormats(t *testing.T) {
	registry := NewBuiltinRegistry()

	set, ok := registry.CapabilitiesFor(llmprotocol.OpenAIResponsesV1)
	if !ok {
		t.Fatalf("responses format did not resolve")
	}
	if !set.Supports(llmprotocol.CapabilityImageGeneration) {
		t.Fatalf("responses wire must advertise image_generation capability")
	}

	chat, ok := registry.CapabilitiesFor(llmprotocol.OpenAIChatV1)
	if !ok {
		t.Fatalf("chat format did not resolve")
	}
	if chat.Supports(llmprotocol.CapabilityImageGeneration) {
		t.Fatalf("chat wire must not advertise image_generation capability")
	}
}

func TestRegistryCapabilitiesForUnknownFormat(t *testing.T) {
	registry := NewBuiltinRegistry()
	if _, ok := registry.CapabilitiesFor(llmprotocol.WireFormat("no.such.format")); ok {
		t.Fatalf("unknown format must not resolve")
	}
}
