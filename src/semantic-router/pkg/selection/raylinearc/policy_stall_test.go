package raylinearc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"strings"
	"sync"
	"testing"
	"time"
)

// The behaviours a fake container shows a decide.
const (
	stallNone      = iota
	stallBody      // reads none of the body: the upload stalls mid-way
	stallSlowBody  // reads the body slowly, then answers
	stallHold      // reads the body, then holds the answer for hold
	stallFirstByte // reads the body, then never answers
	stallGone      // answers Modal's 502 for a container that is gone
	stallMismatch  // refuses a delta (session_mismatch), holds a full decide for hold
)

// stallModalServer is a sessioned Modal Server over HTTP/2 whose containers
// can stall a decide's upload or its answer. Its per-stream receive window is
// small, so a body the handler does not read blocks the client's write, as a
// body an ingress proxy does not pass on does.
type stallModalServer struct {
	server  *httptest.Server
	body    []byte
	release chan struct{}

	mu         sync.Mutex
	sessions   map[string]int // token -> container
	behaviour  map[int]int
	hold       time.Duration
	nextID     int
	containers int
	starts     int
	terminates int
	newConns   int
	// arrived counts the decides that reached each token, answered or not.
	arrived map[string]int
	// http1 records a decide that did not arrive over HTTP/2.
	http1 int
}

func newStallModalServer(t *testing.T, containers int) *stallModalServer {
	t.Helper()
	fake := &stallModalServer{
		body: readPolicyFixture(t, "decision_response.v1.json"), release: make(chan struct{}),
		sessions: map[string]int{}, behaviour: map[int]int{}, arrived: map[string]int{}, containers: containers,
	}
	fake.server = httptest.NewUnstartedServer(http.HandlerFunc(fake.serve))
	fake.server.EnableHTTP2 = true
	fake.server.Config.HTTP2 = &http.HTTP2Config{
		MaxReceiveBufferPerStream: 64 << 10, MaxReceiveBufferPerConnection: 1 << 20,
	}
	fake.server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			fake.mu.Lock()
			fake.newConns++
			fake.mu.Unlock()
		}
	}
	fake.server.StartTLS()
	t.Cleanup(fake.server.Close)
	t.Cleanup(func() { close(fake.release) })
	return fake
}

func (fake *stallModalServer) serve(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case policySessionStartPath:
		fake.mu.Lock()
		fake.starts++
		fake.nextID++
		container := fake.nextID % fake.containers
		token := fmt.Sprintf("tok.%04d.secret-material", fake.nextID)
		fake.sessions[token] = container
		fake.mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]string{"session_id": fmt.Sprintf("sd-%04d", fake.nextID), "token": token})
		return
	case policySessionTerminatePath:
		fake.mu.Lock()
		fake.terminates++
		delete(fake.sessions, r.Header.Get("x-modal-server-session-token"))
		fake.mu.Unlock()
		w.WriteHeader(http.StatusOK)
		return
	}
	token := strings.TrimPrefix(r.Header.Get("Modal-Authorization"), "Bearer ")
	fake.mu.Lock()
	container, live := fake.sessions[token]
	fake.arrived[token]++
	if r.ProtoMajor != 2 {
		fake.http1++
	}
	behaviour, hold := fake.behaviour[container], fake.hold
	fake.mu.Unlock()
	if !live {
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte("Unknown or expired session"))
		return
	}
	wait := func(d time.Duration) bool {
		timer := time.NewTimer(d)
		defer timer.Stop()
		select {
		case <-timer.C:
			return true
		case <-r.Context().Done():
		case <-fake.release:
		}
		return false
	}
	switch behaviour {
	case stallGone:
		w.WriteHeader(http.StatusBadGateway)
		return
	case stallMismatch:
		payload, _ := io.ReadAll(r.Body)
		if strings.Contains(string(payload), `"turn_delta"`) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"unsupported_request","detail":{"reason":"session_mismatch"}}`))
			return
		}
		if wait(hold) {
			_, _ = w.Write(fake.body)
		}
		return
	case stallBody:
		wait(time.Hour)
		return
	case stallSlowBody:
		chunk := make([]byte, 16<<10)
		for {
			if _, err := r.Body.Read(chunk); err != nil {
				break
			}
			if !wait(5 * time.Millisecond) {
				return
			}
		}
	default:
		_, _ = io.Copy(io.Discard, r.Body)
	}
	switch behaviour {
	case stallFirstByte:
		wait(time.Hour)
		return
	case stallHold:
		if !wait(hold) {
			return
		}
	}
	_, _ = w.Write(fake.body)
}

func (fake *stallModalServer) set(container, behaviour int) {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	fake.behaviour[container] = behaviour
}

func (fake *stallModalServer) containerOf(session PolicySession) int {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	if container, live := fake.sessions[session.Token]; live {
		return container
	}
	return -1
}

func (fake *stallModalServer) arrivals(session PolicySession) int {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	return fake.arrived[session.Token]
}

func (fake *stallModalServer) counts() (starts, terminates, newConns, http1 int) {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	return fake.starts, fake.terminates, fake.newConns, fake.http1
}

// stallBackend is a session backend on the fake, its client trusting the
// fake's certificate, with the given stall limits and total timeout.
func stallBackend(t *testing.T, fake *stallModalServer, limits policyStallLimits, total time.Duration) *PolicySessionBackend {
	t.Helper()
	client := NewPolicyServiceClient(PolicyServiceConfig{
		BaseURL: fake.server.URL, ModalKey: fakeModalKey, ModalSecret: fakeModalSecret, TotalTimeout: total,
	})
	trusted := fake.server.Client().Transport.(*http.Transport).TLSClientConfig.Clone()
	client.http.Transport.(*http.Transport).TLSClientConfig = trusted
	backend, err := NewPolicySessionBackend(client, PolicySessionConfig{
		IdleTimeout: 900 * time.Second, StartTimeout: time.Second, ReplacedGrace: time.Millisecond,
		StallBodyWriteTimeout: limits.bodyWrite, StallFirstByteTimeout: limits.firstByte,
		StallFirstByteDeltaTimeout: limits.firstByteDelta,
	})
	if err != nil {
		t.Fatal(err)
	}
	// A test opts in to the size-scaled first-byte bound through limits;
	// otherwise its bound is flat, whatever the body.
	backend.stall.firstBytePerMB = limits.firstBytePerMB
	return backend
}

// bigDecisionRequest is a decide whose body (about 2 MiB) is far larger than
// the fake's receive window, so an unread upload blocks the client's write.
func bigDecisionRequest(t *testing.T) PolicyDecisionRequest {
	t.Helper()
	request := sessionDecisionRequest(t)
	text := strings.Repeat("x", 2<<20)
	request.Request.Messages = json.RawMessage(`[{"role":"user","content":"` + text + `"}]`)
	return request
}

// stallTurn binds a turn, records its stall events and decides.
func stallTurn(
	t *testing.T,
	backend *PolicySessionBackend,
	persisted *PolicySession,
	request PolicyDecisionRequest,
) (*PolicySessionBinding, []PolicyStallEvent, *PolicyDecisionResponse, error) {
	t.Helper()
	binding := backend.Bind(persisted, false)
	var events []PolicyStallEvent
	binding.OnStall(func(stalled PolicyStallEvent) { events = append(events, stalled) })
	response, err := binding.Decide(context.Background(), request)
	return binding, events, response, err
}

// stallPersisted is the session a first, healthy turn left the episode on.
func stallPersisted(t *testing.T, fake *stallModalServer, backend *PolicySessionBackend) PolicySession {
	t.Helper()
	binding, _, _, err := stallTurn(t, backend, nil, sessionDecisionRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	session, _ := binding.Session()
	return *session
}

var testStallLimits = policyStallLimits{bodyWrite: 300 * time.Millisecond, firstByte: 2 * time.Second}

// (a) A decide whose upload stalls on the episode's container is cut at the
// body-write deadline and answered on a new session on another container,
// over HTTP/2, within the same turn; one stall line says so.
func TestPolicyStallBodyWriteMovesToAFreshSession(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, testStallLimits, 5*time.Second)
	persisted := stallPersisted(t, fake, backend)
	old := fake.containerOf(persisted)
	fake.set(old, stallBody)

	began := time.Now()
	turn, events, response, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t))
	elapsed := time.Since(began)
	if err != nil || response == nil {
		t.Fatalf("the stalled turn was not recovered: %v", err)
	}
	moved, changed := turn.Session()
	if !changed || moved == nil || *moved == persisted || fake.containerOf(*moved) == old {
		t.Fatal("the retry did not land on a new session on another container")
	}
	if reason, _ := turn.MoveReason(); reason != "stall_body_write" {
		t.Fatalf("move reason %q", reason)
	}
	if len(events) != 1 {
		t.Fatalf("%d stall events, want 1", len(events))
	}
	stalled := events[0]
	if stalled.Phase != PolicyStallPhaseBodyWrite || !stalled.Retried || stalled.Outcome != PolicyStallRecovered ||
		stalled.BodyBytes < 2<<20 || stalled.SentBytes <= 0 || stalled.SentBytes >= stalled.BodyBytes {
		t.Fatalf("stall event %+v", stalled)
	}
	if stalled.ElapsedMillis < 250 || elapsed > 3*time.Second {
		t.Fatalf("cut after %.0f ms, turn took %s", stalled.ElapsedMillis, elapsed)
	}
	if !backend.suspect.has(persisted) {
		t.Fatal("the stalled session is not suspect")
	}
	starts, terminates, _, http1 := fake.counts()
	if starts != 2 || terminates != 0 || http1 != 0 {
		t.Fatalf("starts %d terminates %d http1 %d: want 2, 0 before the commit, 0", starts, terminates, http1)
	}
}

// A decide whose body arrives but whose answer never does is cut at the
// first-byte deadline and moved the same way.
func TestPolicyStallFirstByteMovesToAFreshSession(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, policyStallLimits{bodyWrite: 300 * time.Millisecond, firstByte: 500 * time.Millisecond}, 5*time.Second)
	persisted := stallPersisted(t, fake, backend)
	fake.set(fake.containerOf(persisted), stallFirstByte)

	turn, events, _, err := stallTurn(t, backend, &persisted, sessionDecisionRequest(t))
	if err != nil {
		t.Fatalf("the stalled turn was not recovered: %v", err)
	}
	if moved, changed := turn.Session(); !changed || *moved == persisted {
		t.Fatal("the turn did not move")
	}
	if len(events) != 1 || events[0].Phase != PolicyStallPhaseFirstByte || events[0].Outcome != PolicyStallRecovered ||
		events[0].SentBytes != events[0].BodyBytes {
		t.Fatalf("stall events %+v", events)
	}
}

// (b) A slow upload that finishes within the body-write deadline is answered
// on the episode's session, with no stall and no retry.
func TestPolicyStallSlowBodyWithinTheDeadlineIsNotCut(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, policyStallLimits{bodyWrite: 3 * time.Second, firstByte: 2 * time.Second}, 10*time.Second)
	persisted := stallPersisted(t, fake, backend)
	fake.set(fake.containerOf(persisted), stallSlowBody)

	began := time.Now()
	turn, events, _, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	// 2 MiB read 16 KiB at a time, 5 ms apart: the upload took a while.
	if time.Since(began) < 500*time.Millisecond {
		t.Fatalf("the upload took %s: the body was not read slowly", time.Since(began))
	}
	if _, changed := turn.Session(); changed || len(events) != 0 {
		t.Fatalf("a slow body within the deadline moved the turn (events %+v)", events)
	}
	if starts, _, _, _ := fake.counts(); starts != 1 {
		t.Fatalf("starts = %d, want 1", starts)
	}
}

// (c) A decide whose body arrives at once and whose work then runs well past
// the body-write deadline is not cut: that deadline ends at the written
// body, and the first-byte one is larger.
func TestPolicyStallLongDecideAfterAFastBodyIsNotCut(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, policyStallLimits{bodyWrite: 200 * time.Millisecond, firstByte: 3 * time.Second}, 10*time.Second)
	persisted := stallPersisted(t, fake, backend)
	fake.set(fake.containerOf(persisted), stallHold)
	fake.mu.Lock()
	fake.hold = 1200 * time.Millisecond
	fake.mu.Unlock()

	turn, events, response, err := stallTurn(t, backend, &persisted, sessionDecisionRequest(t))
	if err != nil || response == nil {
		t.Fatalf("a long decide was cut: %v", err)
	}
	if _, changed := turn.Session(); changed || len(events) != 0 {
		t.Fatalf("a long decide moved the turn (events %+v)", events)
	}
	if response.HTTPTiming == nil || response.HTTPTiming.FirstByteMillis < 1200 {
		t.Fatalf("timing %+v: the decide was not held", response.HTTPTiming)
	}
}

// (d) The stalled session is never sent another request: not by the rest of
// the turn (its later calls go to the new session), and not by a later turn
// that still reads it as the episode's (it is suspect, so that turn moves
// before any call). The new session serves on.
func TestPolicyStallNeverReusesTheStalledSession(t *testing.T) {
	fake := newStallModalServer(t, 3)
	backend := stallBackend(t, fake, testStallLimits, 5*time.Second)
	persisted := stallPersisted(t, fake, backend)
	fake.set(fake.containerOf(persisted), stallBody)

	turn, _, _, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	stalledCalls := fake.arrivals(persisted) // the first turn's and the stalled one
	// The rest of the turn: a busy retry or a delta re-sent in full.
	if _, err := turn.Decide(context.Background(), sessionDecisionRequest(t)); err != nil {
		t.Fatal(err)
	}
	// A turn on another path that read the episode before the commit.
	late, _, _, err := stallTurn(t, backend, &persisted, sessionDecisionRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	if reason, _ := late.MoveReason(); reason != "suspect" {
		t.Fatalf("the late turn moved for %q, want suspect", reason)
	}
	// The committed session takes the next turn.
	current, _ := turn.Session()
	if _, _, _, err := stallTurn(t, backend, current, sessionDecisionRequest(t)); err != nil {
		t.Fatal(err)
	}
	if got := fake.arrivals(persisted); got != stalledCalls || got != 2 {
		t.Fatalf("the stalled session got %d decides, want 2 (none after the stall)", got)
	}
	if fake.arrivals(*current) != 3 {
		t.Fatalf("the new session got %d decides, want 3", fake.arrivals(*current))
	}
}

// (e) Fail closed: a stall with no move left fails the turn as a timeout,
// with no decision, the stall recorded and no retry; the stalled session is
// suspect and asked nothing more. A stalled session the turn started itself
// is ended at once (nothing records it); a recorded one is kept until a
// commit replaces it.
func TestPolicyStallFailsClosed(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, testStallLimits, 5*time.Second)
	persisted := stallPersisted(t, fake, backend)
	fake.set(0, stallBody)
	fake.set(1, stallBody)

	turn, events, response, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t))
	var failure *PolicyServiceError
	if response != nil || !errors.As(err, &failure) || failure.Class != "timeout" || failure.Stall == nil {
		t.Fatalf("response %v err %v (%+v): want no decision and a stalled timeout", response, err, failure)
	}
	// One line per stalled attempt: the first (retried, the retry failed)
	// and the retry's own (failed closed: no move left).
	if len(events) != 2 || !events[0].Retried || events[0].Outcome != PolicyStallRetryFailed || events[0].RetryClass != "timeout" ||
		events[1].Retried || events[1].Outcome != PolicyStallFailedClosed || events[1].Phase != PolicyStallPhaseBodyWrite {
		t.Fatalf("stall events %+v", events)
	}
	retried, _ := turn.Session()
	if !backend.suspect.has(persisted) || !backend.suspect.has(*retried) {
		t.Fatal("a stalled session is not suspect")
	}
	// The turn's one move is spent: a further decide fails closed on the
	// retried session and starts nothing.
	// Nothing more reaches the stalled replacement either: not a decide
	// (even once its container would answer), not an append.
	before, beforeRetried := fake.arrivals(persisted), fake.arrivals(*retried)
	fake.set(0, stallNone)
	fake.set(1, stallNone)
	_, err = turn.Decide(context.Background(), sessionDecisionRequest(t))
	if PolicyStallOf(err) == nil {
		t.Fatalf("err = %v, want the stall", err)
	}
	if _, err := turn.Append(context.Background(), PolicyAppendRequest{}); PolicyStallOf(err) == nil {
		t.Fatalf("append err = %v, want the stall", err)
	}
	if fake.arrivals(persisted) != before || fake.arrivals(*retried) != beforeRetried || beforeRetried != 1 {
		t.Fatalf("stalled sessions asked again: episode %d -> %d, replacement %d -> %d",
			before, fake.arrivals(persisted), beforeRetried, fake.arrivals(*retried))
	}
	if len(events) != 2 {
		t.Fatalf("a refused call logged a stall: %+v", events)
	}
	if starts, terminates, _, _ := fake.counts(); starts != 2 || terminates != 0 {
		t.Fatalf("starts %d terminates %d: want 2 and 0", starts, terminates)
	}
	// The failed turn ends what it started; the recorded session stays the
	// episode's (suspect, so its next turn moves) until a commit replaces it.
	turn.EndUnrecorded(context.Background())
	if fake.containerOf(*retried) != -1 || fake.containerOf(persisted) == -1 {
		t.Fatal("the failed turn did not end its own session, or ended the recorded one")
	}

	// A new episode whose first session stalls: the turn moves, and ends the
	// stalled one it started (no state records it).
	fake.set(0, stallNone)
	fake.set(1, stallNone)
	first := backend.Bind(nil, false)
	if _, err := first.Decide(context.Background(), sessionDecisionRequest(t)); err != nil {
		t.Fatal(err)
	}
	started, _ := first.Session()
	fake.set(fake.containerOf(*started), stallBody)
	if _, err := first.Decide(context.Background(), bigDecisionRequest(t)); err != nil {
		t.Fatalf("a new episode's stall was not recovered: %v", err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for fake.containerOf(*started) != -1 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if fake.containerOf(*started) != -1 {
		t.Fatal("the stalled session the turn started was not ended")
	}
}

// (f) The retry is made once, within what is left of the first attempt's
// total timeout: a retry that runs long is cut when the first attempt's
// budget ends, not a full timeout later; and a stall that leaves too little
// time is not retried at all.
func TestPolicyStallRetryIsOnceAndWithinTheBudget(t *testing.T) {
	fake := newStallModalServer(t, 2)
	total := 3 * time.Second
	backend := stallBackend(t, fake, policyStallLimits{bodyWrite: 300 * time.Millisecond, firstByte: 2900 * time.Millisecond}, total)
	persisted := stallPersisted(t, fake, backend)
	old := fake.containerOf(persisted)
	fake.set(old, stallBody)
	fake.set(1-old, stallHold)
	fake.mu.Lock()
	fake.hold = time.Minute
	fake.mu.Unlock()

	began := time.Now()
	turn, events, _, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t))
	elapsed := time.Since(began)
	var failure *PolicyServiceError
	if !errors.As(err, &failure) || failure.Class != "timeout" {
		t.Fatalf("err = %v (%+v), want a timeout", err, failure)
	}
	if elapsed < total-200*time.Millisecond || elapsed > total+150*time.Millisecond {
		t.Fatalf("the turn took %s: the retry did not end with the first attempt's %s budget", elapsed, total)
	}
	if len(events) != 1 || events[0].Outcome != PolicyStallRetryFailed {
		t.Fatalf("stall events %+v", events)
	}
	retried, _ := turn.Session()
	if starts, _, _, _ := fake.counts(); starts != 2 || fake.arrivals(persisted) != 2 || fake.arrivals(*retried) != 1 {
		t.Fatalf("starts %d, stalled %d, retried %d: want one retry", starts, fake.arrivals(persisted), fake.arrivals(*retried))
	}

	// A first-byte stall that ends with less than the retry minimum left
	// fails closed without a retry.
	fake.set(0, stallFirstByte)
	fake.set(1, stallFirstByte)
	short := stallBackend(t, fake, policyStallLimits{bodyWrite: 300 * time.Millisecond, firstByte: 1500 * time.Millisecond}, 2*time.Second)
	before, _, _, _ := fake.counts()
	_, events, _, err = stallTurn(t, short, nil, sessionDecisionRequest(t))
	if PolicyStallOf(err) == nil || len(events) != 1 || events[0].Retried || events[0].Outcome != PolicyStallFailedClosed {
		t.Fatalf("err %v events %+v: want a stall failed closed without a retry", err, events)
	}
	if after, _, _, _ := fake.counts(); after != before+1 {
		t.Fatalf("starts went %d -> %d: a retry was started without the time for it", before, after)
	}
}

// The retry dials a connection of its own: it never waits behind the one
// the stalled upload is on.
func TestPolicyStallRetryUsesAFreshConnection(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, testStallLimits, 5*time.Second)
	persisted := stallPersisted(t, fake, backend)
	fake.set(fake.containerOf(persisted), stallBody)
	_, _, conns, _ := fake.counts()
	if _, _, _, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t)); err != nil {
		t.Fatal(err)
	}
	if _, _, after, _ := fake.counts(); after != conns+1 {
		t.Fatalf("connections %d -> %d, want one new one for the retry", conns, after)
	}
}

// Only a decide on an episode's session is watched, not the shared client.
func TestPolicyStallLimitsOnlyOnEpisodeSessions(t *testing.T) {
	fake := newStallModalServer(t, 1)
	backend := stallBackend(t, fake, testStallLimits, 5*time.Second)
	if backend.client.stall.watched() {
		t.Fatal("the backend's shared client is watched")
	}
	if !backend.client.withStallLimits(backend.stall).stall.watched() {
		t.Fatal("an episode decide is not watched")
	}
	defaults := stallBackend(t, fake, policyStallLimits{}, 60*time.Second)
	if defaults.stall.bodyWrite != DefaultPolicyStallBodyWriteTimeout || defaults.stall.firstByte != DefaultPolicyStallFirstByteTimeout ||
		defaults.stall.firstByteDelta != DefaultPolicyStallFirstByteDeltaTimeout {
		t.Fatalf("defaults %+v", defaults.stall)
	}
	transport := backend.client.http.Transport.(*http.Transport)
	if transport.HTTP2 == nil || transport.HTTP2.SendPingTimeout <= 0 || transport.HTTP2.PingTimeout <= 0 ||
		transport.HTTP2.WriteByteTimeout <= 0 {
		t.Fatalf("HTTP/2 health checks are not set: %+v", transport.HTTP2)
	}
}

// stallRoundTripper is a transport that reports the connection and the
// written body to the trace, then waits for the watch's cut before it acts:
// it answers anyway (an answer racing the cut), or cancels the caller first.
type stallRoundTripper struct {
	body        []byte
	afterCut    func()
	answerAfter bool
	arrivals    int
}

func (rt *stallRoundTripper) RoundTrip(request *http.Request) (*http.Response, error) {
	rt.arrivals++
	if request.Body != nil {
		_, _ = io.Copy(io.Discard, request.Body)
	}
	trace := httptrace.ContextClientTrace(request.Context())
	trace.GotConn(httptrace.GotConnInfo{})
	trace.WroteRequest(httptrace.WroteRequestInfo{})
	<-request.Context().Done()
	if rt.afterCut != nil {
		rt.afterCut()
	}
	if !rt.answerAfter {
		return nil, request.Context().Err()
	}
	return &http.Response{
		StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(bytes.NewReader(rt.body)), Request: request,
	}, nil
}

func roundTripperBackend(t *testing.T, rt http.RoundTripper) *PolicySessionBackend {
	t.Helper()
	client := NewPolicyServiceClient(PolicyServiceConfig{
		BaseURL: "https://policy.invalid", ModalKey: fakeModalKey, ModalSecret: fakeModalSecret, TotalTimeout: 5 * time.Second,
	})
	client.http = &http.Client{Transport: rt}
	backend, err := NewPolicySessionBackend(client, PolicySessionConfig{
		IdleTimeout: 900 * time.Second, StartTimeout: time.Second,
		StallBodyWriteTimeout: time.Second, StallFirstByteTimeout: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	return backend
}

// An answer that races the cut in is dropped: the cut is what the turn acts
// on (the session is left and suspect), so the attempt fails as the stall.
func TestPolicyStallCutWinsOverARacingAnswer(t *testing.T) {
	rt := &stallRoundTripper{body: readPolicyFixture(t, "decision_response.v1.json"), answerAfter: true}
	backend := roundTripperBackend(t, rt)
	client := backend.client.withStallLimits(backend.stall).WithSessionToken("tok.1")
	response, err := client.Decide(context.Background(), sessionDecisionRequest(t))
	stalled := PolicyStallOf(err)
	if response != nil || stalled == nil || stalled.Phase != PolicyStallPhaseFirstByte {
		t.Fatalf("response %v err %v: want the first-byte stall and no decision", response, err)
	}
}

// A caller that goes away just after the cut does not undo it: the session
// the client found stalled is suspect all the same.
func TestPolicyStallIsSuspectThoughTheCallerLeft(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	rt := &stallRoundTripper{afterCut: cancel}
	backend := roundTripperBackend(t, rt)
	persisted := PolicySession{ID: "sd-1", Token: "tok.1"}
	turn := backend.Bind(&persisted, false)
	var events []PolicyStallEvent
	turn.OnStall(func(stalled PolicyStallEvent) { events = append(events, stalled) })
	_, err := turn.Decide(ctx, sessionDecisionRequest(t))
	if PolicyStallOf(err) == nil || !backend.suspect.has(persisted) {
		t.Fatalf("err %v suspect %t: a stall cut before the caller left must make the session suspect",
			err, backend.suspect.has(persisted))
	}
	if len(events) != 1 || events[0].Retried || events[0].Outcome != PolicyStallFailedClosed || rt.arrivals != 1 {
		t.Fatalf("events %+v arrivals %d: want one stall failed closed, no retry", events, rt.arrivals)
	}
}

// A deadline the watch has replaced cuts nothing, even if its timer fired
// just as the next phase was armed.
func TestPolicyStallReplacedDeadlineCutsNothing(t *testing.T) {
	_, watch := watchPolicyStall(context.Background(), policyStallLimits{bodyWrite: time.Hour, firstByte: time.Hour}, 1)
	watch.arm(PolicyStallPhaseBodyWrite, time.Hour)
	expired := watch.generation
	watch.arm(PolicyStallPhaseFirstByte, time.Hour)
	watch.cut(PolicyStallPhaseBodyWrite, expired)
	if stalled := watch.stop(); stalled != nil {
		t.Fatalf("a replaced deadline cut the attempt: %+v", stalled)
	}
}

// A first response byte reported before the written request ends the watch:
// the late write arms no deadline.
func TestPolicyStallFirstByteIsLatched(t *testing.T) {
	_, watch := watchPolicyStall(context.Background(), policyStallLimits{bodyWrite: time.Hour, firstByte: time.Millisecond}, 1)
	watch.arm(PolicyStallPhaseBodyWrite, time.Hour)
	watch.answer()
	watch.arm(PolicyStallPhaseFirstByte, time.Millisecond)
	time.Sleep(30 * time.Millisecond)
	if stalled := watch.stop(); stalled != nil {
		t.Fatalf("a write reported after the answer armed a deadline: %+v", stalled)
	}
}

// A stall on the session a turn moved to for another reason (its own was
// gone) fails the turn closed, and has its line.
func TestPolicyStallAfterAMoveIsReported(t *testing.T) {
	fake := newStallModalServer(t, 2)
	backend := stallBackend(t, fake, testStallLimits, 5*time.Second)
	persisted := stallPersisted(t, fake, backend)
	old := fake.containerOf(persisted)
	fake.set(old, stallGone)
	fake.set(1-old, stallBody)
	_, events, _, err := stallTurn(t, backend, &persisted, bigDecisionRequest(t))
	if PolicyStallOf(err) == nil {
		t.Fatalf("err = %v, want the stall", err)
	}
	if len(events) != 1 || events[0].Outcome != PolicyStallFailedClosed || events[0].MoveReason != PolicySessionGoneClass {
		t.Fatalf("stall events %+v", events)
	}
}

// deltaDecisionRequest is a delta decide: a shell and the messages after a
// staged turn.
func deltaDecisionRequest(t *testing.T) PolicyDecisionRequest {
	t.Helper()
	request := sessionDecisionRequest(t)
	request.Request = PolicyClientRequest{Shell: PolicyShellMessages, System: json.RawMessage(`[]`), Tools: json.RawMessage(`[]`)}
	request.TurnDelta = &PolicyTurnDelta{
		BasePrefixDigest: strings.Repeat("a", 64), Messages: []json.RawMessage{json.RawMessage(`{"role":"user","content":"next"}`)},
	}
	return request
}

// The stall the ingress shows: the client writes the whole body at once,
// and the answer does not begin. The first-byte deadline cuts it (the
// write deadline never fires: the body was written in milliseconds), and
// the turn recovers on a fresh session. A delta decide, which encodes only
// its new messages, is cut at its own, shorter bound; a full decide held as
// long is not.
func TestPolicyStallHeldAnswerAfterAnImmediateWrite(t *testing.T) {
	fake := newStallModalServer(t, 2)
	limits := policyStallLimits{bodyWrite: 300 * time.Millisecond, firstByte: 3 * time.Second, firstByteDelta: 500 * time.Millisecond}
	backend := stallBackend(t, fake, limits, 10*time.Second)
	persisted := stallPersisted(t, fake, backend)
	old := fake.containerOf(persisted)
	fake.set(old, stallHold)
	fake.mu.Lock()
	fake.hold = 1500 * time.Millisecond
	fake.mu.Unlock()

	turn, events, response, err := stallTurn(t, backend, &persisted, deltaDecisionRequest(t))
	if err != nil || response == nil {
		t.Fatalf("the held delta was not recovered: %v", err)
	}
	if moved, changed := turn.Session(); !changed || fake.containerOf(*moved) == old {
		t.Fatal("the held delta did not move to a fresh session on another container")
	}
	if len(events) != 1 {
		t.Fatalf("stall events %+v", events)
	}
	stalled := events[0]
	if stalled.Phase != PolicyStallPhaseFirstByte || stalled.Outcome != PolicyStallRecovered || !stalled.Retried ||
		stalled.SentBytes != stalled.BodyBytes || stalled.ElapsedMillis < 450 || stalled.ElapsedMillis > 1200 {
		t.Fatalf("stall %+v: want a first-byte cut near the delta bound after the whole body was written", stalled)
	}

	// A full decide held as long is within its own bound: not cut.
	again := stallPersisted(t, fake, backend)
	fake.set(fake.containerOf(again), stallHold)
	full, fullEvents, response, err := stallTurn(t, backend, &again, sessionDecisionRequest(t))
	if err != nil || response == nil || len(fullEvents) != 0 {
		t.Fatalf("a full decide within its bound was cut: %v %+v", err, fullEvents)
	}
	if _, changed := full.Session(); changed {
		t.Fatal("a full decide within its bound moved")
	}
	if response.HTTPTiming.WroteMillis > 100 || response.HTTPTiming.FirstByteMillis < 1400 {
		t.Fatalf("timing %+v: want an immediate write and a held answer", response.HTTPTiming)
	}
}

// The cut sets its cause before anything else can end the attempt: an
// answer whose exchange ends (stop) while the cut is under way still fails
// as the stall.
func TestPolicyStallCauseIsSetBeforeTheAttemptCanEnd(t *testing.T) {
	ctx, watch := watchPolicyStall(context.Background(), policyStallLimits{firstByte: time.Hour}, 1)
	stopped := make(chan *PolicyStallEvent, 1)
	watch.testCutting = func() {
		// The exchange ends just now, as an answer racing the cut would.
		go func() { stopped <- watch.stop() }()
		time.Sleep(20 * time.Millisecond)
	}
	watch.arm(PolicyStallPhaseFirstByte, time.Hour)
	watch.cut(PolicyStallPhaseFirstByte, watch.generation)
	stalled := <-stopped
	var cut *errPolicyStall
	if stalled == nil || !errors.As(context.Cause(ctx), &cut) {
		t.Fatalf("stall %+v cause %v: the ending exchange hid the cut", stalled, context.Cause(ctx))
	}
	// A caller that cancelled first keeps its cause: no stall is recorded.
	parent, cancel := context.WithCancel(context.Background())
	_, watch = watchPolicyStall(parent, policyStallLimits{firstByte: time.Hour}, 1)
	watch.arm(PolicyStallPhaseFirstByte, time.Hour)
	cancel()
	watch.cut(PolicyStallPhaseFirstByte, watch.generation)
	if stalled := watch.stop(); stalled != nil {
		t.Fatalf("a cut after the caller left recorded a stall: %+v", stalled)
	}
}

// A stalled delta retried on a fresh session that holds no staged turn is
// refused (session_mismatch), and the caller re-sends it in full. That
// re-send stays within the stalled attempt's budget and on a connection of
// its own: it does not start a new total timeout.
func TestPolicyStallDeltaFallbackKeepsTheBudget(t *testing.T) {
	fake := newStallModalServer(t, 2)
	total := 3 * time.Second
	limits := policyStallLimits{bodyWrite: 300 * time.Millisecond, firstByte: 2900 * time.Millisecond, firstByteDelta: 500 * time.Millisecond}
	backend := stallBackend(t, fake, limits, total)
	persisted := stallPersisted(t, fake, backend)
	old := fake.containerOf(persisted)
	fake.set(old, stallFirstByte)
	fake.set(1-old, stallMismatch)
	fake.mu.Lock()
	fake.hold = time.Minute
	fake.mu.Unlock()
	_, _, conns, _ := fake.counts()

	began := time.Now()
	turn, events, _, err := stallTurn(t, backend, &persisted, deltaDecisionRequest(t))
	var failure *PolicyServiceError
	if !errors.As(err, &failure) || failure.Class != PolicySessionMismatchClass {
		t.Fatalf("err = %v, want the retry's session_mismatch", err)
	}
	if len(events) != 1 || events[0].Outcome != PolicyStallRetryFailed || events[0].RetryClass != PolicySessionMismatchClass {
		t.Fatalf("stall events %+v", events)
	}
	// The caller's fallback: the turn in full, on the turn's new session.
	_, err = turn.Decide(context.Background(), sessionDecisionRequest(t))
	elapsed := time.Since(began)
	if !errors.As(err, &failure) || failure.Class != "timeout" {
		t.Fatalf("err = %v, want the budget's timeout", err)
	}
	if elapsed > total+200*time.Millisecond {
		t.Fatalf("the turn took %s: the full re-send outlived the stalled attempt's %s budget", elapsed, total)
	}
	if _, _, after, _ := fake.counts(); after != conns+2 {
		t.Fatalf("connections %d -> %d: want one of its own for the retry and one for the re-send", conns, after)
	}
}

// sizedDecisionRequest is a full decide whose body is about size bytes.
func sizedDecisionRequest(t *testing.T, size int) PolicyDecisionRequest {
	t.Helper()
	request := sessionDecisionRequest(t)
	request.Request.Messages = json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("x", size) + `"}]`)
	return request
}

// contextDeltaRequest is a delta decide (a small body) on an episode whose
// full context is contextBytes.
func contextDeltaRequest(t *testing.T, contextBytes int64) PolicyDecisionRequest {
	t.Helper()
	request := deltaDecisionRequest(t)
	request.ContextBytes = contextBytes
	return request
}

// The production stall limits, with every duration a twentieth of its own:
// first-byte bounds of 1.25 s (full, 25 s) and 0.5 s (delta, 10 s), 1.25 s
// per MB of context past the first (25 s).
var scaledStallLimits = policyStallLimits{
	bodyWrite: time.Second, firstByte: 1250 * time.Millisecond, firstByteDelta: 500 * time.Millisecond,
	firstBytePerMB: 1250 * time.Millisecond,
}

// Every decide's first-byte bound grows with the episode's full context: a
// full decide's body is that context, a delta decide declares it. A bound
// that reaches the attempt's deadline is left to it.
func TestPolicyStallFirstByteScalesWithTheContext(t *testing.T) {
	limits := policyStallLimits{
		bodyWrite: DefaultPolicyStallBodyWriteTimeout, firstByte: DefaultPolicyStallFirstByteTimeout,
		firstByteDelta: DefaultPolicyStallFirstByteDeltaTimeout, firstBytePerMB: policyStallFirstBytePerMB,
	}
	full := limits.forRequest(sessionDecisionRequest(t))
	delta := func(contextBytes int64) policyStallLimits {
		return limits.forRequest(contextDeltaRequest(t, contextBytes))
	}
	for _, tc := range []struct {
		name      string
		limits    policyStallLimits
		body      int64
		remaining time.Duration
		want      time.Duration
	}{
		{"small full decide keeps the flat bound", full, 100_000, time.Minute, 25 * time.Second},
		{"1 MB full decide meets the flat bound", full, 1_000_000, time.Minute, 25 * time.Second},
		{"340k-token full decide (1.4 MB)", full, 1_400_000, time.Minute, 35 * time.Second},
		{"2 MB full decide", full, 2_000_000, time.Minute, 50 * time.Second},
		{"740k-token full decide is left to the total", full, 3_000_000, time.Minute, 0},
		{"no deadline", full, 3_000_000, 0, 75 * time.Second},
		{"small delta context keeps the delta bound", delta(500_000), 4_000, time.Minute, 10 * time.Second},
		{"undeclared delta context is its body", delta(0), 4_000, time.Minute, 10 * time.Second},
		{"340k-token delta context (1.4 MB)", delta(1_400_000), 4_000, time.Minute, 20 * time.Second},
		{"340k-token delta context (1.7 MB)", delta(1_700_000), 4_000, time.Minute, 27500 * time.Millisecond},
		{"622k-token delta context (2.8 MB)", delta(2_800_000), 4_000, time.Minute, 55 * time.Second},
		{"740k-token delta context (3 MB)", delta(3_000_000), 4_000, 2 * time.Minute, 60 * time.Second},
		{"740k-token delta context is left to the total", delta(3_000_000), 4_000, time.Minute, 0},
		{"a retry's shorter budget", full, 2_000_000, 35 * time.Second, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.limits.firstByteFor(tc.body, tc.remaining); got != tc.want {
				t.Fatalf("firstByteFor(%d, %s) = %s, want %s", tc.body, tc.remaining, got, tc.want)
			}
		})
	}
	lower := full
	lower.firstByte = 5 * time.Second
	if lower.firstByteFor(900_000, time.Minute) != 5*time.Second || lower.firstByteFor(2_000_000, time.Minute) != 30*time.Second {
		t.Fatal("a lower configured bound does not cover the first MB and scale from there")
	}
	client := PolicyClientRequest{
		System: json.RawMessage(`"sys"`), Tools: json.RawMessage(`[]`), Messages: json.RawMessage(`[{"a":1}]`),
	}
	if got := client.ContextBytes(); got != int64(len(`"sys"`)+len(`[]`)+len(`[{"a":1}]`)) {
		t.Fatalf("chat context bytes %d", got)
	}
	instructions := "be brief"
	responses := PolicyClientRequest{Input: []json.RawMessage{json.RawMessage(`{"x":1}`)}, Instructions: &instructions}
	if got := responses.ContextBytes(); got != int64(len(`{"x":1}`)+len(instructions)) {
		t.Fatalf("responses context bytes %d", got)
	}
	backend, err := NewPolicySessionBackend(NewPolicyServiceClient(PolicyServiceConfig{
		BaseURL: "https://policy.example", ModalKey: fakeModalKey, ModalSecret: fakeModalSecret, TotalTimeout: time.Minute,
	}), PolicySessionConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if backend.stall.firstBytePerMB != policyStallFirstBytePerMB {
		t.Fatalf("a backend does not scale by default: %+v", backend.stall)
	}
}

// The context size is never sent: a delta decide's body is as it was.
func TestPolicyStallContextBytesStayOffTheWire(t *testing.T) {
	request := deltaDecisionRequest(t)
	plain, err := EncodePolicyDecisionRequest(request)
	if err != nil {
		t.Fatal(err)
	}
	request.ContextBytes = 3_000_000
	declared, err := EncodePolicyDecisionRequest(request)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(plain, declared) {
		t.Fatal("ContextBytes changed the decide body")
	}
}

// A large decide that is slow but working is not cut (production limits,
// scaled 1:20). A 4 MB create answered after 30 s of a 60 s total is bounded
// by the total alone; a 2 MB one is watched at its scaled 50 s, past the flat
// 25 s, and answers at 30 s. A delta decide on a 340k-token context (1.4 MB)
// that rebuilds and answers after 15 s is watched at 20 s, not 10.
func TestPolicyStallLargeContextDecideIsNotCut(t *testing.T) {
	for _, tc := range []struct {
		name    string
		request func(*testing.T) PolicyDecisionRequest
		hold    time.Duration
	}{
		{"4 MB full", func(t *testing.T) PolicyDecisionRequest { return sizedDecisionRequest(t, 4_000_000) }, 1500 * time.Millisecond},
		{"2 MB full", func(t *testing.T) PolicyDecisionRequest { return sizedDecisionRequest(t, 2_000_000) }, 1500 * time.Millisecond},
		{"delta on a 1.4 MB context", func(t *testing.T) PolicyDecisionRequest { return contextDeltaRequest(t, 1_400_000) }, 750 * time.Millisecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fake := newStallModalServer(t, 2)
			backend := stallBackend(t, fake, scaledStallLimits, 3*time.Second)
			persisted := stallPersisted(t, fake, backend)
			fake.set(fake.containerOf(persisted), stallHold)
			fake.mu.Lock()
			fake.hold = tc.hold
			fake.mu.Unlock()

			turn, events, response, err := stallTurn(t, backend, &persisted, tc.request(t))
			if err != nil || response == nil {
				t.Fatalf("a slow large decide failed: %v (events %+v)", err, events)
			}
			if _, changed := turn.Session(); changed || len(events) != 0 {
				t.Fatalf("a slow large decide moved the turn (events %+v)", events)
			}
			if response.HTTPTiming == nil || response.HTTPTiming.FirstByteMillis < float64(tc.hold.Milliseconds()) {
				t.Fatalf("timing %+v: the decide was not held", response.HTTPTiming)
			}
		})
	}
}

// Scaling does not hide a stall (production limits, scaled 1:20): a delta
// decide on a small context held for 12 s is cut at its 10 s bound, a small
// full decide at 25 s, both recovered on a fresh session; a stalled 2 MB
// full decide is cut at its scaled 50 s, too late for a retry.
func TestPolicyStallScaledBoundStillCuts(t *testing.T) {
	for _, tc := range []struct {
		name     string
		request  func(*testing.T) PolicyDecisionRequest
		total    time.Duration
		low      float64
		high     float64
		outcome  string
		behavior int
	}{
		{"small delta held 12 s", func(t *testing.T) PolicyDecisionRequest { return contextDeltaRequest(t, 200_000) },
			5 * time.Second, 450, 600, PolicyStallRecovered, stallHold},
		{"small full", func(t *testing.T) PolicyDecisionRequest { return sessionDecisionRequest(t) },
			5 * time.Second, 1200, 1800, PolicyStallRecovered, stallFirstByte},
		{"2 MB full", func(t *testing.T) PolicyDecisionRequest { return sizedDecisionRequest(t, 2_000_000) },
			4 * time.Second, 2450, 3200, PolicyStallFailedClosed, stallFirstByte},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fake := newStallModalServer(t, 2)
			backend := stallBackend(t, fake, scaledStallLimits, tc.total)
			persisted := stallPersisted(t, fake, backend)
			fake.set(fake.containerOf(persisted), tc.behavior)
			fake.mu.Lock()
			fake.hold = 600 * time.Millisecond
			fake.mu.Unlock()

			_, events, _, err := stallTurn(t, backend, &persisted, tc.request(t))
			if (tc.outcome == PolicyStallRecovered) != (err == nil) {
				t.Fatalf("outcome %s, err %v", tc.outcome, err)
			}
			if len(events) != 1 || events[0].Phase != PolicyStallPhaseFirstByte || events[0].Outcome != tc.outcome ||
				events[0].ElapsedMillis < tc.low || events[0].ElapsedMillis > tc.high {
				t.Fatalf("stall events %+v, want one %s cut in [%.0f, %.0f] ms", events, tc.outcome, tc.low, tc.high)
			}
		})
	}
}
