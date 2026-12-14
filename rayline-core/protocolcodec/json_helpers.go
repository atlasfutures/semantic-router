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
	"errors"
	"fmt"
	"io"
	"reflect"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"

	logging "github.com/atlasfutures/semantic-router/rayline-core/diagnostics"
	"github.com/atlasfutures/semantic-router/rayline-core/llmprotocol"
)

var (
	errDuplicateJSONField = errors.New("duplicate JSON field")
	errInvalidJSONUnicode = errors.New("invalid JSON Unicode escape")
	errTrailingJSON       = errors.New("trailing JSON document")
)

func decodeWire(body []byte, target any, policy llmprotocol.Policy) error {
	return decodeWireJSON(body, target, policy, true)
}

// decodeWireValue validates and decodes a nested client JSON value. Unlike a
// request envelope, a nested value may be an array or scalar. It still receives
// the same size, UTF-8, duplicate-key, depth, unknown-field, and trailing-data
// enforcement as the top-level document.
func decodeWireValue(body []byte, target any, policy llmprotocol.Policy) error {
	return decodeWireJSON(body, target, policy, false)
}

func decodeWireJSON(body []byte, target any, policy llmprotocol.Policy, requireObject bool) error {
	if err := validateClientJSONDocument(body, policy, requireObject); err != nil {
		return err
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	if rejectUnknownFields(body, policy) {
		if err := validateExactJSONFieldNames(body, reflect.TypeOf(target)); err != nil {
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_json", "request JSON contains a non-canonical field", err)
		}
		decoder.DisallowUnknownFields()
	} else if err := validateCanonicalJSONFieldNames(body, reflect.TypeOf(target), policy); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_json", "request JSON contains a non-canonical field", err)
	}
	if err := decoder.Decode(target); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_json", "request JSON is invalid", err)
	}
	if err := requireEOF(decoder); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "trailing_json", "request body contains trailing JSON", err)
	}
	return nil
}

func validateClientJSONDocument(body []byte, policy llmprotocol.Policy, requireObject bool) error {
	if len(body) == 0 || len(body) > policy.Limits.BodyBytes {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "body_limit", "request body is empty or exceeds the configured limit", nil)
	}
	if !utf8.Valid(body) {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_utf8", "request JSON is not valid UTF-8", nil)
	}
	if err := validateJSONUnicodeEscapes(body); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_unicode", "request JSON contains an unpaired Unicode surrogate", err)
	}
	if requireObject && !hasJSONObjectEnvelope(body) {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_json", "request body must be a JSON object", nil)
	}
	if err := validateNoDuplicateKeys(body, policy.Limits.JSONDepth); err != nil {
		if errors.Is(err, errDuplicateJSONField) {
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "duplicate_json_field", "JSON contains a duplicate field", err)
		}
		if errors.Is(err, errTrailingJSON) {
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "trailing_json", "request body contains trailing JSON", err)
		}
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_json", "request JSON is invalid", err)
	}
	return nil
}

func decodeProviderWire(body []byte, target any, policy llmprotocol.Policy) error {
	return decodeProviderJSON(body, target, policy, true)
}

// decodeProviderValue is the upstream counterpart to decodeWireValue. Provider
// response envelopes remain object-only, while their typed nested arrays and
// scalars use this path without weakening any other JSON validation.
func decodeProviderValue(body []byte, target any, policy llmprotocol.Policy) error {
	return decodeProviderJSON(body, target, policy, false)
}

func decodeProviderJSON(body []byte, target any, policy llmprotocol.Policy, requireObject bool) error {
	if err := validateProviderJSONDocument(body, policy, requireObject); err != nil {
		return err
	}
	if policy.UnknownFields == llmprotocol.UnknownCapture {
		// Accept-by-default is a client-boundary rule. A provider document has
		// no carrier to hold an unnamed member and no client contract to
		// re-emit it into, so the upstream leg keeps the strictness it had.
		// The engine asks for UnknownDropUpstream where it wants pruning.
		policy.UnknownFields = llmprotocol.UnknownReject
	}
	if policy.UnknownFields == llmprotocol.UnknownDropUpstream {
		pruned, dropped := pruneUnknownProviderFields(body, reflect.TypeOf(target))
		reportDroppedProviderFields(dropped)
		body = pruned
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	if rejectUnknownFields(body, policy) {
		if err := validateExactJSONFieldNames(body, reflect.TypeOf(target)); err != nil {
			return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_json", "upstream response JSON contains a non-canonical field", err)
		}
		decoder.DisallowUnknownFields()
	}
	if err := decoder.Decode(target); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_json", "upstream response JSON is invalid", err)
	}
	if err := requireEOF(decoder); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_trailing_json", "upstream response contains trailing JSON", err)
	}
	return nil
}

func validateProviderJSONDocument(body []byte, policy llmprotocol.Policy, requireObject bool) error {
	if len(body) == 0 || len(body) > policy.Limits.BodyBytes {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_body_limit", "upstream response is empty or too large", nil)
	}
	if !utf8.Valid(body) {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_utf8", "upstream response JSON is not valid UTF-8", nil)
	}
	if err := validateJSONUnicodeEscapes(body); err != nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_unicode", "upstream response JSON contains an unpaired Unicode surrogate", err)
	}
	if requireObject && !hasJSONObjectEnvelope(body) {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_json", "upstream response body must be a JSON object", nil)
	}
	if err := validateNoDuplicateKeys(body, policy.Limits.JSONDepth); err != nil {
		if errors.Is(err, errDuplicateJSONField) {
			return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_duplicate_json_field", "upstream response contains a duplicate field", err)
		}
		if errors.Is(err, errTrailingJSON) {
			return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_trailing_json", "upstream response contains trailing JSON", err)
		}
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_json", "upstream response JSON is invalid", err)
	}
	return nil
}

func hasJSONObjectEnvelope(body []byte) bool {
	trimmed := bytes.TrimSpace(body)
	return len(trimmed) > 0 && trimmed[0] == '{'
}

var jsonUnmarshalerType = reflect.TypeOf((*json.Unmarshaler)(nil)).Elem()

// encoding/json matches struct fields case-insensitively. JSON object member
// names are case-sensitive, and every supported wire schema publishes exact
// names, so accepting variants such as "messAges" would let malformed input
// bypass unknown-field rejection. Validate the concrete wire shape before the
// standard decoder runs. Dynamic maps and RawMessage fields remain open by
// design and are validated when a codec later decodes them into a typed union.
func validateExactJSONFieldNames(body []byte, targetType reflect.Type) error {
	return validateExactJSONValue(body, dereferenceJSONType(targetType))
}

func validateExactJSONValue(body []byte, targetType reflect.Type) error {
	if targetType == nil || bytes.Equal(bytes.TrimSpace(body), []byte("null")) ||
		reflect.PointerTo(targetType).Implements(jsonUnmarshalerType) {
		return nil
	}
	switch targetType.Kind() {
	case reflect.Struct:
		return validateExactJSONObject(body, targetType)
	case reflect.Slice, reflect.Array:
		return validateExactJSONArray(body, targetType)
	case reflect.Map, reflect.Interface:
		return nil
	}
	return nil
}

// validateCanonicalJSONFieldNames is the strictness that survives
// accept-by-default. A member the struct does not name at all is a member of a
// protocol that moved, and the request carries it. A member that differs from
// one the struct does name only in case is not that: Go's decoder matches it
// case-insensitively, so accepting it would silently write a value into a
// member under a spelling no contract states. Refusing it keeps a second
// spelling of "text" from overwriting text.
func validateCanonicalJSONFieldNames(body []byte, targetType reflect.Type, policy llmprotocol.Policy) error {
	if policy.UnknownFields != llmprotocol.UnknownCapture {
		return nil
	}
	return validateCanonicalJSONValue(body, dereferenceJSONType(targetType))
}

func validateCanonicalJSONValue(body []byte, targetType reflect.Type) error {
	if targetType == nil || bytes.Equal(bytes.TrimSpace(body), []byte("null")) ||
		reflect.PointerTo(targetType).Implements(jsonUnmarshalerType) {
		return nil
	}
	switch targetType.Kind() {
	case reflect.Struct:
		return validateCanonicalJSONObject(body, targetType)
	case reflect.Slice, reflect.Array:
		return validateCanonicalJSONArray(body, targetType)
	default:
		return nil
	}
}

func validateCanonicalJSONObject(body []byte, targetType reflect.Type) error {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(body, &object); err != nil {
		return err
	}
	fields := exactJSONStructFields(targetType)
	for name, value := range object {
		fieldType, found := fields[name]
		if !found {
			if canonical, folded := foldedJSONFieldName(fields, name); folded {
				return fmt.Errorf("field %q differs from %q only in case", name, canonical)
			}
			continue
		}
		if err := validateCanonicalJSONValue(value, dereferenceJSONType(fieldType)); err != nil {
			return fmt.Errorf("field %q: %w", name, err)
		}
	}
	return nil
}

func validateCanonicalJSONArray(body []byte, targetType reflect.Type) error {
	if targetType.Elem() == reflect.TypeOf(json.RawMessage{}) {
		return nil
	}
	var elements []json.RawMessage
	if err := json.Unmarshal(body, &elements); err != nil {
		return err
	}
	for index, element := range elements {
		if err := validateCanonicalJSONValue(element, dereferenceJSONType(targetType.Elem())); err != nil {
			return fmt.Errorf("element %d: %w", index, err)
		}
	}
	return nil
}

func foldedJSONFieldName(fields map[string]reflect.Type, name string) (string, bool) {
	for candidate := range fields {
		if strings.EqualFold(candidate, name) {
			return candidate, true
		}
	}
	return "", false
}

func validateExactJSONObject(body []byte, targetType reflect.Type) error {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(body, &object); err != nil {
		return err
	}
	fields := exactJSONStructFields(targetType)
	for name, value := range object {
		fieldType, found := fields[name]
		if !found {
			return fmt.Errorf("unknown field %q", name)
		}
		if err := validateExactJSONValue(value, dereferenceJSONType(fieldType)); err != nil {
			return fmt.Errorf("field %q: %w", name, err)
		}
	}
	return nil
}

func validateExactJSONArray(body []byte, targetType reflect.Type) error {
	if targetType.Elem() == reflect.TypeOf(json.RawMessage{}) {
		return nil
	}
	var elements []json.RawMessage
	if err := json.Unmarshal(body, &elements); err != nil {
		return err
	}
	for index, element := range elements {
		if err := validateExactJSONValue(element, dereferenceJSONType(targetType.Elem())); err != nil {
			return fmt.Errorf("element %d: %w", index, err)
		}
	}
	return nil
}

func exactJSONStructFields(targetType reflect.Type) map[string]reflect.Type {
	fields := make(map[string]reflect.Type)
	for index := 0; index < targetType.NumField(); index++ {
		field := targetType.Field(index)
		// encoding/json promotes the exported members of an embedded struct
		// even when the struct type itself is unexported; only an unexported
		// field that is not such an embedding is invisible to it.
		if field.PkgPath != "" && (!field.Anonymous || dereferenceJSONType(field.Type).Kind() != reflect.Struct) {
			continue
		}
		tag := field.Tag.Get("json")
		name := strings.Split(tag, ",")[0]
		if name == "-" {
			continue
		}
		if field.Anonymous && name == "" {
			embedded := dereferenceJSONType(field.Type)
			if embedded.Kind() == reflect.Struct {
				for embeddedName, embeddedType := range exactJSONStructFields(embedded) {
					fields[embeddedName] = embeddedType
				}
			}
			continue
		}
		if name == "" {
			name = field.Name
		}
		fields[name] = field.Type
	}
	return fields
}

func dereferenceJSONType(targetType reflect.Type) reflect.Type {
	for targetType != nil && targetType.Kind() == reflect.Pointer {
		targetType = targetType.Elem()
	}
	return targetType
}

// encoding/json replaces unpaired UTF-16 surrogates with U+FFFD. Translation
// must reject that malformed wire input instead of silently changing model
// text, identifiers, tool arguments, or signatures.
func validateJSONUnicodeEscapes(body []byte) error {
	insideString := false
	for index := 0; index < len(body); index++ {
		if body[index] == '"' {
			insideString = !insideString
			continue
		}
		if body[index] != '\\' || !insideString {
			continue
		}
		next, err := advanceJSONUnicodeEscape(body, index)
		if err != nil {
			return err
		}
		index = next
	}
	return nil
}

func advanceJSONUnicodeEscape(body []byte, index int) (int, error) {
	if index+1 >= len(body) {
		return index, nil
	}
	if body[index+1] != 'u' {
		return index + 1, nil
	}
	value, ok := decodeHexQuad(body, index+2)
	if !ok {
		return index, nil
	}
	if value >= 0xdc00 && value <= 0xdfff {
		return index, fmt.Errorf("%w: lone low surrogate", errInvalidJSONUnicode)
	}
	if value < 0xd800 || value > 0xdbff {
		return index + 5, nil
	}
	if !hasLowSurrogateEscape(body, index) {
		if surrogateEscapeCutAtEnd(body, index+6) {
			// The low surrogate's escape never arrived: the bytes stopped at
			// or inside it, which is what a cut leaves behind and what more
			// bytes would have completed. Anything else after a high
			// surrogate is simply wrong.
			return index, fmt.Errorf("%w: high surrogate cut off from its low surrogate: %w", errInvalidJSONUnicode, io.ErrUnexpectedEOF)
		}
		return index, fmt.Errorf("%w: high surrogate is not followed by a low surrogate", errInvalidJSONUnicode)
	}
	return index + 11, nil
}

// surrogateEscapeCutAtEnd reports whether the bytes from position on are a
// proper prefix of a \uXXXX escape: nothing, a backslash, a backslash and u, or
// fewer than four hex digits, with the buffer ending there.
func surrogateEscapeCutAtEnd(body []byte, position int) bool {
	rest := body[position:]
	if len(rest) >= 6 {
		return false
	}
	prefix := []byte(`\u`)
	for i, b := range rest {
		if i < 2 {
			if b != prefix[i] {
				return false
			}
			continue
		}
		if !isHexDigit(b) {
			return false
		}
	}
	return true
}

func isHexDigit(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F')
}

func hasLowSurrogateEscape(body []byte, index int) bool {
	if index+11 >= len(body) || body[index+6] != '\\' || body[index+7] != 'u' {
		return false
	}
	low, validLow := decodeHexQuad(body, index+8)
	return validLow && low >= 0xdc00 && low <= 0xdfff
}

func decodeHexQuad(body []byte, start int) (uint16, bool) {
	if start < 0 || start+4 > len(body) {
		return 0, false
	}
	var value uint16
	for _, character := range body[start : start+4] {
		value <<= 4
		switch {
		case character >= '0' && character <= '9':
			value += uint16(character - '0')
		case character >= 'a' && character <= 'f':
			value += uint16(character-'a') + 10
		case character >= 'A' && character <= 'F':
			value += uint16(character-'A') + 10
		default:
			return 0, false
		}
	}
	return value, true
}

// decodeProviderEventType validates the complete JSON envelope before reading
// only its discriminator. Stream codecs use this first so a known but
// unsupported union variant fails with a typed capability error rather than an
// unrelated unknown-field error from a supported-event wire struct.
func decodeProviderEventType(body []byte, fallback string, policy llmprotocol.Policy) (string, error) {
	var fields map[string]json.RawMessage
	if err := decodeProviderWire(body, &fields, policy); err != nil {
		return "", err
	}
	eventType := fallback
	if raw := fields["type"]; len(raw) > 0 {
		if err := json.Unmarshal(raw, &eventType); err != nil || eventType == "" {
			return "", llmprotocol.NewError(
				llmprotocol.ErrorUpstreamUnavailable,
				"invalid_upstream_event_type",
				"upstream stream event type is invalid",
				err,
			)
		}
	}
	if eventType == "" {
		return "", llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"missing_upstream_event_type",
			"upstream stream event type is missing",
			nil,
		)
	}
	if fallback != "" && fallback != eventType {
		return "", llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"upstream_event_type_mismatch",
			"SSE event name does not match its JSON event type",
			nil,
		)
	}
	return eventType, nil
}

// rejectUnknownFields governs both boundaries. UnknownDropUpstream is strict
// here as well: the provider document reaching this point has already had its
// unnamed members removed, so anything still unnamed is a client document and
// is refused exactly as before.
func rejectUnknownFields(body []byte, policy llmprotocol.Policy) bool {
	if policy.UnknownFields == llmprotocol.UnknownCapture {
		return false
	}
	if policy.UnknownFields == llmprotocol.UnknownReject ||
		policy.UnknownFields == llmprotocol.UnknownDropUpstream {
		return true
	}
	return policy.UnknownFields == llmprotocol.UnknownPreserveSameFormat &&
		(policy.SourcePreservation != llmprotocol.SourceBoundedSameFormat ||
			policy.Limits.SourceEnvelopeBytes <= 0 || len(body) > policy.Limits.SourceEnvelopeBytes)
}

func requireEOF(decoder *json.Decoder) error {
	var trailing any
	if err := decoder.Decode(&trailing); err != io.EOF {
		if err == nil {
			return fmt.Errorf("additional JSON document")
		}
		return err
	}
	return nil
}

func validateNoDuplicateKeys(body []byte, maximumDepth int) error {
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	if err := consumeJSONValue(decoder, 0, maximumDepth); err != nil {
		return err
	}
	if err := requireEOF(decoder); err != nil {
		return fmt.Errorf("%w: %w", errTrailingJSON, err)
	}
	return nil
}

// isJSONObject accepts exactly one top-level JSON object. Streamed tool
// arguments use the same configurable nesting and duplicate-key limits as the
// rest of the wire contract instead of relying on json.Valid's unbounded,
// shape-agnostic check.
func isJSONObject(body []byte, maximumDepth int) bool {
	return llmprotocol.ValidateJSONObject(body, maximumDepth) == nil
}

func consumeJSONValue(decoder *json.Decoder, depth, maximumDepth int) error {
	if maximumDepth <= 0 || depth > maximumDepth {
		return fmt.Errorf("JSON nesting exceeds the configured limit")
	}
	token, err := decoder.Token()
	if err != nil {
		return err
	}
	delimiter, ok := token.(json.Delim)
	if !ok {
		return nil
	}
	switch delimiter {
	case '{':
		return consumeJSONObject(decoder, depth, maximumDepth)
	case '[':
		return consumeJSONArray(decoder, depth, maximumDepth)
	default:
		return fmt.Errorf("unexpected delimiter %q", delimiter)
	}
}

func consumeJSONObject(decoder *json.Decoder, depth, maximumDepth int) error {
	seen := make(map[string]struct{})
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return err
		}
		key, ok := keyToken.(string)
		if !ok {
			return fmt.Errorf("object key is not a string")
		}
		// encoding/json matches struct fields case-insensitively after trying an
		// exact match. Reject case-folded collisions before decoding so a second
		// spelling cannot silently replace an authenticated or routed value.
		canonicalKey := strings.ToLower(key)
		if _, duplicate := seen[canonicalKey]; duplicate {
			return fmt.Errorf("%w %q", errDuplicateJSONField, key)
		}
		seen[canonicalKey] = struct{}{}
		if err := consumeJSONValue(decoder, depth+1, maximumDepth); err != nil {
			return err
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return unterminatedJSON("object", err)
	}
	return nil
}

// unterminatedJSON names a container the bytes did not close. When the bytes
// simply stopped, the error says so by wrapping io.ErrUnexpectedEOF: that is
// what a transport cut leaves behind, and a reader deciding whether a
// fragment is a cut must be able to tell it from a closing token that was
// wrong, which more bytes could never repair.
func unterminatedJSON(container string, cause error) error {
	if cause != nil && (errors.Is(cause, io.EOF) || errors.Is(cause, io.ErrUnexpectedEOF)) {
		return fmt.Errorf("unterminated %s: %w", container, io.ErrUnexpectedEOF)
	}
	return fmt.Errorf("unterminated %s", container)
}

func consumeJSONArray(decoder *json.Decoder, depth, maximumDepth int) error {
	for decoder.More() {
		if err := consumeJSONValue(decoder, depth+1, maximumDepth); err != nil {
			return err
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim(']') {
		return unterminatedJSON("array", err)
	}
	return nil
}

// requestEnvelope keeps the client's bytes for source replay and for reading
// what the client asked for. A body the Router stripped signatures from
// (stripRouterSignatures) is kept as stripped -- the client's bytes less the
// marker spans, so its intent reads the same -- but is never replayed.
func requestEnvelope(format llmprotocol.WireFormat, body []byte, generation uint64, policy llmprotocol.Policy, stripped bool) llmprotocol.Envelope {
	envelope := llmprotocol.Envelope{Format: format, Generation: generation, ReplayDisabled: stripped}
	if policy.SourcePreservation == llmprotocol.SourceBoundedSameFormat &&
		policy.Limits.SourceEnvelopeBytes > 0 && len(body) <= policy.Limits.SourceEnvelopeBytes {
		envelope.Request = append([]byte(nil), body...)
	}
	return envelope
}

func responseEnvelope(format llmprotocol.WireFormat, body []byte, generation uint64, stop string, policy llmprotocol.Policy) llmprotocol.Envelope {
	envelope := llmprotocol.Envelope{Format: format, Generation: generation, SourceStop: stop}
	if policy.SourcePreservation == llmprotocol.SourceBoundedSameFormat &&
		policy.Limits.SourceEnvelopeBytes > 0 && len(body) <= policy.Limits.SourceEnvelopeBytes {
		envelope.Response = append([]byte(nil), body...)
	}
	return envelope
}

func appendLossy(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source, target llmprotocol.WireFormat, field, reason string) error {
	if policy.LossyFeatures == llmprotocol.LossyReject {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "lossy_translation", "translation would lose "+field, nil)
	}
	if len(*diagnostics) < policy.Limits.Diagnostics {
		*diagnostics = append(*diagnostics, llmprotocol.Diagnostic{
			Source: source, Target: target, Field: field,
			Action: llmprotocol.DiagnosticApproximated, Reason: reason,
		})
	}
	return nil
}

// appendContextWindowStop records that a stop at the context window reached
// an OpenAI client as its length stop (Chat "length", Responses
// max_output_tokens). OpenAI names one length limit; a model the context
// window stopped was stopped by a length limit all the same, and may have
// been cut off mid-call, so the turn is told it was cut rather than refused
// as unrepresentable. The diagnostic keeps which limit it was.
func appendContextWindowStop(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source, target llmprotocol.WireFormat) {
	if len(*diagnostics) < policy.Limits.Diagnostics {
		*diagnostics = append(*diagnostics, llmprotocol.Diagnostic{
			Source: source, Target: target, Field: "response.stop_reason",
			Action: llmprotocol.DiagnosticApproximated,
			Reason: "the context window stop is sent as the target's output-limit stop",
		})
	}
}

func rejectUnsupportedRequestField(field string, value json.RawMessage) error {
	return rejectUnsupportedRequestFieldAt("", field, value)
}

// rejectUnsupportedRequestFieldAt is rejectUnsupportedRequestField for a field
// inside a repeated element. The category, code and client message are the
// same; the difference is the cause, which says which element the field sat
// on. The cause is the part that reaches the ingress_request_refused line, and
// a refused body is never stored, so it is the only record of where to look.
// An empty location keeps the plain form, which already names the field.
func rejectUnsupportedRequestFieldAt(location, field string, value json.RawMessage) error {
	trimmed := bytes.TrimSpace(value)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	return llmprotocol.NewFieldError(
		llmprotocol.ErrorUnsupportedFeature,
		"unsupported_"+strings.ReplaceAll(field, ".", "_"),
		"the protocol-neutral request contract does not support this member",
		location, field,
	)
}

func rejectUnsupportedRequestFields(fields map[string]json.RawMessage) error {
	return rejectUnsupportedRequestFieldsAt("", fields)
}

func rejectUnsupportedRequestFieldsAt(location string, fields map[string]json.RawMessage) error {
	names := make([]string, 0, len(fields))
	for name, value := range fields {
		trimmed := bytes.TrimSpace(value)
		if len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		return nil
	}
	return rejectUnsupportedRequestFieldAt(location, names[0], fields[names[0]])
}

// appendPresentationDrop records a client control the target wire format cannot
// carry and that changes only how an answer is presented, never what the model
// is asked. Losing one is the routable outcome: the turn still runs and the
// caller is told what was dropped. Controls that change the answer keep using
// appendLossy, which a strict policy can still turn into a refusal.
func appendPresentationDrop(
	diagnostics *llmprotocol.Diagnostics,
	policy llmprotocol.Policy,
	source, target llmprotocol.WireFormat,
	field, reason string,
) {
	*diagnostics = appendDiagnostics(*diagnostics, llmprotocol.Diagnostics{{
		Source: source, Target: target, Field: field,
		Action: llmprotocol.DiagnosticDropped, Reason: reason,
	}}, policy.Limits.Diagnostics)
}

// appendAccountingOmission records a representation-only omission. Semantic
// usage remains available to settlement even when a client format has no field
// for a detailed accounting bucket, so this never converts a successful
// backend response into a protocol failure.
func appendAccountingOmission(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source, target llmprotocol.WireFormat, field, reason string) {
	*diagnostics = appendDiagnostics(*diagnostics, llmprotocol.Diagnostics{{
		Source: source, Target: target, Field: field,
		Action: llmprotocol.DiagnosticDropped, Reason: reason,
	}}, policy.Limits.Diagnostics)
}

func appendProviderFieldOmission(
	diagnostics *llmprotocol.Diagnostics,
	policy llmprotocol.Policy,
	source llmprotocol.WireFormat,
	field,
	reason string,
) {
	*diagnostics = appendDiagnostics(*diagnostics, llmprotocol.Diagnostics{{
		Source: source, Field: field,
		Action: llmprotocol.DiagnosticDropped, Reason: reason,
	}}, policy.Limits.Diagnostics)
}

func appendProviderFieldOmissions(
	diagnostics *llmprotocol.Diagnostics,
	policy llmprotocol.Policy,
	source llmprotocol.WireFormat,
	fields map[string]bool,
	reason string,
) {
	names := make([]string, 0, len(fields))
	for name, present := range fields {
		if present {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	for _, name := range names {
		appendProviderFieldOmission(diagnostics, policy, source, name, reason)
	}
}

func canonicalRole(value string) (llmprotocol.Role, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "system":
		return llmprotocol.RoleSystem, nil
	case "developer":
		return llmprotocol.RoleDeveloper, nil
	case "user":
		return llmprotocol.RoleUser, nil
	case "assistant":
		return llmprotocol.RoleAssistant, nil
	case "tool":
		return llmprotocol.RoleTool, nil
	default:
		return "", llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_role", "message role is invalid", nil)
	}
}

func wireRole(role llmprotocol.Role) (string, error) {
	switch role {
	case llmprotocol.RoleSystem, llmprotocol.RoleDeveloper, llmprotocol.RoleUser, llmprotocol.RoleAssistant, llmprotocol.RoleTool:
		return string(role), nil
	default:
		return "", llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_role", "message role is invalid", nil)
	}
}

func authoritative(value int64) llmprotocol.TokenCount {
	return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageAuthoritative}
}

func unknownCount() llmprotocol.TokenCount {
	return llmprotocol.TokenCount{Provenance: llmprotocol.UsageUnknown}
}

func derived(value int64) llmprotocol.TokenCount {
	return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageDerived}
}

// reportedUnreconciledUsage keeps one line per distinct breakdown per process.
var reportedUnreconciledUsage sync.Map

// reportUnreconciledUsage names a usage breakdown whose parts cannot be true
// against the total beside them -- a provider reporting more reasoning tokens
// than completion tokens, say. The parts are then left unknown rather than
// derived, because a derived remainder would be negative and a zero would
// assert a split the provider never stated. The totals it did state are kept,
// and the response is served: the client asked for a completion, not for a
// breakdown. Only the field path is reported; no count and no content.
func reportUnreconciledUsage(path string) {
	if _, seen := reportedUnreconciledUsage.LoadOrStore(path, struct{}{}); seen {
		return
	}
	logging.ComponentWarnEvent("protocolcodec", "upstream_usage_unreconciled", map[string]interface{}{
		"field": path,
	})
}

func tokenValue(value llmprotocol.TokenCount) int64 {
	if value.Value == nil {
		return 0
	}
	return *value.Value
}

func decodeDataURL(raw string) (mediaType, data string, ok bool) {
	if !strings.HasPrefix(raw, "data:") {
		return "", "", false
	}
	header, data, found := strings.Cut(strings.TrimPrefix(raw, "data:"), ",")
	if !found || data == "" || !strings.HasSuffix(strings.ToLower(header), ";base64") {
		return "", "", false
	}
	mediaType = header[:len(header)-len(";base64")]
	if strings.TrimSpace(mediaType) == "" {
		return "", "", false
	}
	return mediaType, data, true
}

func marshalWire(value any) ([]byte, error) {
	body, err := json.Marshal(value)
	if err != nil {
		return nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "encode_wire", "wire response could not be encoded", err)
	}
	return body, nil
}

// requestedServiceTier is the service tier a client actually asked for, or
// nothing. "auto" is every source API's default -- the provider picks the
// tier, as it does when the member is absent -- and many clients send it on
// every request, so it asks for nothing: a translated request does not carry
// it, and a same-format request replayed verbatim carries it unchanged, where
// it means the same default. An explicit tier (flex, priority, scale,
// default, standard_only) asks for a cost or latency the neutral contract
// cannot promise, and stays refused.
func requestedServiceTier(raw json.RawMessage) json.RawMessage {
	var tier string
	if json.Unmarshal(raw, &tier) == nil && tier == "auto" {
		return nil
	}
	return raw
}

// decodeInputCacheLegs sets the cache legs an OpenAI-shaped usage details
// object reported, out of an input total. Without cached_tokens nothing about
// the cache was reported: every input leg stays unknown, never 0. With it, an
// omitted cache_write_tokens is 0: neither schema bills a write separately
// unless it says so (OpenRouter omits a zero write), so its absence beside a
// reported read is the upstream's statement that nothing was written. Legs
// that do not fit in the input are reported unreconciled and left unknown.
func decodeInputCacheLegs(usage *llmprotocol.Usage, input int64, cached *int64, cacheWrite *int64, field string) {
	if cached == nil {
		return
	}
	read, write := *cached, int64(0)
	if cacheWrite != nil {
		write = *cacheWrite
	}
	if read < 0 || write < 0 || input < read || write > input-read {
		reportUnreconciledUsage(field)
		return
	}
	usage.InputCacheRead = authoritative(read)
	usage.InputCacheWrite = authoritative(write)
	usage.InputUncached = derived(input - read - write)
}

func int64Pointer(value int64) *int64 {
	return &value
}

func nonzeroPointer(value int64) *int64 {
	if value == 0 {
		return nil
	}
	return &value
}
