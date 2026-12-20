/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package raylinearc

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http/httptrace"
	"sync"
	"sync/atomic"
	"time"
)

// A policy service behind an ingress proxy can stall one request's upload:
// the proxy takes the request but its body reaches the container late (or
// never), while the same container keeps serving other requests. The service
// reads the whole body before it touches any episode state, so a decide
// whose body never fully arrived is never processed; one that arrives late is
// processed late, after its caller gave up.
//
// A sessioned decide is therefore watched in two phases, each with its own
// deadline:
//   - first byte, the detector that matters: from the written body until the
//     first response byte. A proxy takes a whole body at once (the client's
//     write completes in milliseconds) and may still hand it to the container
//     tens of seconds later, so a stall shows here. The service answers only
//     once the decide is done, so the phase also holds the decide's own work,
//     and its bound depends on the request: a delta decide extends a staged
//     turn and encodes only the new messages, while a full decide rebuilds
//     the whole conversation, which takes longer the larger it is. A delta
//     decide can rebuild from its first token too (its staged turn was
//     evicted, or the turn moved), and its small body says nothing of that.
//     Every decide's bound therefore grows with the size of the episode's
//     full context (firstByteFor).
//   - body write, a cheap guard: from the moment the request has a connection
//     until the transport has written the whole body. Under HTTP/2 flow
//     control a body the far side is not taking blocks here.
//
// A stalled attempt is cut and fails closed. Its session may still receive
// the body and advance, so it is never asked again: the binding moves the turn
// to a new session, once (PolicySessionBinding.Decide).
const (
	// PolicyStallPhaseBodyWrite is a request body the transport could not
	// finish writing in time.
	PolicyStallPhaseBodyWrite = "body_write"
	// PolicyStallPhaseFirstByte is a written request that got no response
	// byte in time.
	PolicyStallPhaseFirstByte = "first_byte"

	// DefaultPolicyStallBodyWriteTimeout bounds the body write. A decide's
	// body is written in well under a second when the far side takes it.
	DefaultPolicyStallBodyWriteTimeout = 8 * time.Second
	// DefaultPolicyStallFirstByteTimeout bounds the wait for the answer to a
	// full decide once its body is written, for a context up to 1 MB (larger
	// ones scale, policyStallFirstBytePerMB). It is set well above a full
	// rebuild at that size (about 10 s at 330k tokens), and low enough that
	// a retry on a fresh session, which needs that rebuild too, fits in the
	// rest of a 60 s budget.
	DefaultPolicyStallFirstByteTimeout = 25 * time.Second
	// DefaultPolicyStallFirstByteDeltaTimeout is the same bound for a delta
	// decide (turn_delta), which encodes only the messages after its staged
	// turn: well under a second when served. A delta the service cannot
	// extend is refused at once (session_mismatch), not rebuilt.
	DefaultPolicyStallFirstByteDeltaTimeout = 10 * time.Second
	// policyStallFirstBytePerMB scales a decide's first-byte bound with the
	// size of the episode's full context (the client request in full, for a
	// delta decide too): the configured bound (full or delta) covers the
	// first MB (10^6 bytes, policyStallFirstByteFlatBytes), and each MB past
	// it adds perMB. A conversation takes about 0.4 to 0.5 MB per 100k
	// tokens. Measured full rebuilds, on full and on delta decides alike:
	// 341k and 349k tokens in 11.3 and 12.5 s, 622k in 31 s (a delta
	// decide), a 736k-token create in 43 s. At 25 s per MB a 340k context
	// (about 1.4 to 1.7 MB) gets 20 to 27.5 s as a delta decide and 35 to
	// 42.5 s in full, and a 740k one (about 3 to 3.7 MB) 60 s or more either
	// way, which is the whole of a 60 s total. Images add bytes without
	// tokens, which only adds time.
	policyStallFirstBytePerMB     = 25 * time.Second
	policyStallFirstByteFlatBytes = 1_000_000
	// policyStallRetryMinBudget is the least time a stall retry must have
	// left: a session start and a decide. With less, the turn fails closed
	// on the stall rather than send a decide that cannot finish.
	policyStallRetryMinBudget = 2 * time.Second
)

// Outcomes of a stall, as its log line names them.
const (
	// PolicyStallRecovered is a stall whose retry on a new session answered.
	PolicyStallRecovered = "recovered"
	// PolicyStallRetryFailed is a stall whose retry failed too.
	PolicyStallRetryFailed = "retry_failed"
	// PolicyStallFailedClosed is a stall the turn did not retry: its one
	// move was spent, its caller had gone, or too little time was left.
	PolicyStallFailedClosed = "failed_closed"
)

// policyStallLimits are a decide's per-attempt stall deadlines; zero is
// unwatched.
type policyStallLimits struct {
	bodyWrite time.Duration
	firstByte time.Duration
	// firstByteDelta replaces firstByte for a delta decide (forRequest).
	firstByteDelta time.Duration
	// firstBytePerMB, when set, raises the first-byte bound with the size of
	// the episode's full context (firstByteFor). Zero keeps the flat bound.
	firstBytePerMB time.Duration
	// contextBytes is the episode's full context size a decide declared
	// (PolicyDecisionRequest.ContextBytes; forRequest).
	contextBytes int64
}

// forRequest is the limits one decide is watched with: a delta decide's
// first byte is based on firstByteDelta when set, and either kind scales on
// the episode's full context. A delta refused and re-sent in full is a full
// decide; the retry on a new session sends the same request, and so gets
// the same bound.
func (limits policyStallLimits) forRequest(request PolicyDecisionRequest) policyStallLimits {
	if request.TurnDelta != nil && limits.firstByteDelta > 0 {
		limits.firstByte = limits.firstByteDelta
	}
	limits.contextBytes = request.ContextBytes
	return limits
}

// firstByteFor is the first-byte bound of a decide whose body is bodyBytes,
// armed with remaining left before the attempt's own deadline (no deadline:
// remaining <= 0): the configured bound, plus firstBytePerMB for each MB of
// the episode's full context past the first. That context is the larger of
// the body and the size the request declared (a delta decide's body holds
// only its new messages). A scaled bound that reaches the deadline arms
// nothing: the attempt is then bounded by its total timeout alone (a
// context that large is rare, and a retry would have no time to repeat it
// anyway).
func (limits policyStallLimits) firstByteFor(bodyBytes int64, remaining time.Duration) time.Duration {
	bound := limits.firstByte
	size := max(bodyBytes, limits.contextBytes)
	if limits.firstByte <= 0 || limits.firstBytePerMB <= 0 || size <= policyStallFirstByteFlatBytes {
		return bound
	}
	extra := float64(size-policyStallFirstByteFlatBytes) / 1e6
	scaled := bound + time.Duration(float64(limits.firstBytePerMB)*extra)
	if remaining > 0 && scaled >= remaining {
		return 0
	}
	return scaled
}

func (limits policyStallLimits) watched() bool {
	return limits.bodyWrite > 0 || limits.firstByte > 0
}

// errPolicyStall is the cancel cause of a cut attempt.
type errPolicyStall struct{ phase string }

func (err *errPolicyStall) Error() string { return "policy service " + err.phase + " stall" }

// PolicyStallEvent is one stalled decide, for its one log line. It carries
// no session token and no body content.
type PolicyStallEvent struct {
	Phase string
	// ElapsedMillis is the stalled attempt's time from its start to its cut.
	ElapsedMillis float64
	// BodyBytes is the request body's size; SentBytes how much of it the
	// transport had taken when the attempt was cut (at least what reached
	// the socket, at most the whole body).
	BodyBytes int64
	SentBytes int64
	// Retried reports a new session started for the retry, and Outcome what
	// came of the stall; RetryClass is the retry's failure class, if any.
	Retried    bool
	Outcome    string
	RetryClass string
	// MoveReason is the turn's move reason after the stall.
	MoveReason string
}

// policyStallWatch cuts one attempt that stalls: it arms the body-write
// deadline once the request has a connection, the first-byte deadline once
// the body is written, and disarms on the first response byte.
type policyStallWatch struct {
	limits policyStallLimits
	ctx    context.Context
	cancel context.CancelCauseFunc
	start  time.Time
	// testCutting, when set, runs inside cut between recording the stall and
	// cancelling with its cause (tests only).
	testCutting func()

	mu      sync.Mutex
	timer   *time.Timer
	stalled *PolicyStallEvent
	done    bool
	// generation names the armed deadline: a timer that fired just as it
	// was replaced finds a newer generation and cuts nothing.
	generation uint64
	// answered latches the first response byte: the trace may report it
	// before the written request, which must then arm nothing.
	answered bool
	sent     *atomic.Int64
	total    int64
}

// watchPolicyStall attaches a stall watch to ctx. The returned context is
// cancelled, with an *errPolicyStall cause, when a phase overruns.
func watchPolicyStall(
	ctx context.Context,
	limits policyStallLimits,
	bodyBytes int64,
) (context.Context, *policyStallWatch) {
	ctx, cancel := context.WithCancelCause(ctx)
	watch := &policyStallWatch{
		limits: limits, ctx: ctx, cancel: cancel, start: time.Now(), sent: &atomic.Int64{}, total: bodyBytes,
	}
	trace := &httptrace.ClientTrace{
		GotConn: func(httptrace.GotConnInfo) {
			watch.arm(PolicyStallPhaseBodyWrite, limits.bodyWrite)
		},
		WroteRequest: func(httptrace.WroteRequestInfo) {
			var remaining time.Duration
			if deadline, ok := ctx.Deadline(); ok {
				remaining = max(time.Until(deadline), time.Nanosecond)
			}
			watch.arm(PolicyStallPhaseFirstByte, limits.firstByteFor(bodyBytes, remaining))
		},
		GotFirstResponseByte: func() { watch.answer() },
	}
	return httptrace.WithClientTrace(ctx, trace), watch
}

// arm replaces the running deadline with one for phase (none for zero).
func (watch *policyStallWatch) arm(phase string, limit time.Duration) {
	watch.mu.Lock()
	defer watch.mu.Unlock()
	if watch.done || watch.stalled != nil || watch.answered {
		return
	}
	watch.disarm()
	if phase == "" || limit <= 0 {
		return
	}
	generation := watch.generation
	watch.timer = time.AfterFunc(limit, func() { watch.cut(phase, generation) })
}

// answer latches the first response byte and disarms the watch.
func (watch *policyStallWatch) answer() {
	watch.mu.Lock()
	defer watch.mu.Unlock()
	watch.answered = true
	watch.disarm()
}

// disarm stops the running deadline and retires its generation; the caller
// holds mu.
func (watch *policyStallWatch) disarm() {
	if watch.timer != nil {
		watch.timer.Stop()
		watch.timer = nil
	}
	watch.generation++
}

func (watch *policyStallWatch) cut(phase string, generation uint64) {
	watch.mu.Lock()
	if watch.done || watch.stalled != nil || watch.answered || generation != watch.generation {
		watch.mu.Unlock()
		return
	}
	defer watch.mu.Unlock()
	stalled := &PolicyStallEvent{
		Phase:         phase,
		ElapsedMillis: sinceMillis(watch.start, time.Now()),
		BodyBytes:     watch.total,
		SentBytes:     watch.sent.Load(),
	}
	if watch.testCutting != nil {
		watch.testCutting()
	}
	// The cause is set under the lock, so stop (which takes it) never
	// cancels first and hides the stall. A caller that cancelled first keeps
	// its cause, and then there is no stall: the attempt ended on the caller.
	watch.cancel(&errPolicyStall{phase: phase})
	var cut *errPolicyStall
	if errors.As(context.Cause(watch.ctx), &cut) {
		watch.stalled = stalled
	}
}

// stop disarms the watch once the exchange is over and reports its stall,
// nil for none.
func (watch *policyStallWatch) stop() *PolicyStallEvent {
	watch.mu.Lock()
	defer watch.mu.Unlock()
	watch.done = true
	watch.disarm()
	watch.cancel(nil)
	if watch.stalled == nil {
		return nil
	}
	stalled := *watch.stalled
	return &stalled
}

// body counts the bytes the transport reads from a request body.
// A rewind (GetBody) starts the count again.
func (watch *policyStallWatch) body(payload []byte) io.ReadCloser {
	watch.sent.Store(0)
	return &countingBody{reader: bytes.NewReader(payload), sent: watch.sent}
}

type countingBody struct {
	reader io.Reader
	sent   *atomic.Int64
}

func (body *countingBody) Read(buffer []byte) (int, error) {
	read, err := body.reader.Read(buffer)
	body.sent.Add(int64(read))
	return read, err
}

func (*countingBody) Close() error { return nil }

// PolicyStallOf is the stall a decide failed on, nil for any other outcome.
func PolicyStallOf(err error) *PolicyStallEvent {
	var failure *PolicyServiceError
	if !errors.As(err, &failure) || failure.Stall == nil {
		return nil
	}
	stalled := *failure.Stall
	return &stalled
}
