package extproc

import (
	"context"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/raylinearc"
)

// policyDecider is what a turn's decide calls go through: the cell's one
// policy-service client, or the turn's binding to the episode's replica.
type policyDecider interface {
	Decide(context.Context, raylinearc.PolicyDecisionRequest) (*raylinearc.PolicyDecisionResponse, error)
}

// policyReplicaReprobeInterval is how often a replica that failed its
// readiness check is checked again.
const policyReplicaReprobeInterval = 30 * time.Second

// newRaylineARCPolicyServicePool builds the replica pool of a cell that
// configures policy_service.replicas.
func newRaylineARCPolicyServicePool(
	policy *config.RaylineARCPolicyServiceConfig,
	clientFor func(string) *raylinearc.PolicyServiceClient,
) (*raylinearc.PolicyServicePool, error) {
	replicas := make([]raylinearc.PolicyServiceReplica, 0, len(policy.Replicas))
	for _, configured := range policy.Replicas {
		replicas = append(replicas, raylinearc.PolicyServiceReplica{
			ID:     configured.ID,
			State:  raylinearc.EncoderReplicaState(configured.State),
			Client: clientFor(configured.BaseURL),
		})
	}
	return raylinearc.NewPolicyServicePool(replicas, raylinearc.PolicyServicePoolConfig{
		SchemaVersion:          policy.Failover.SchemaVersion,
		UnavailableStatusCodes: append([]int(nil), policy.Failover.UnavailableStatusCodes...),
		UnavailableCooldown:    time.Duration(policy.Failover.UnavailableCooldownSeconds) * time.Second,
		MaxRemaps:              policy.Failover.MaxRemaps,
	})
}

// policyServiceMode reports whether the cell decides through a policy
// service, one client or a replica pool.
func (armed *raylineARCArmedComponents) policyServiceMode() bool {
	return armed != nil && (armed.policy != nil || armed.policyPool != nil || armed.policySessions != nil)
}

// policyDeciderFor is the turn's decider. With replicas it is a binding to
// the episode's owner: the replica the episode state persisted (the state's
// encoder owner, which in this mode names the policy replica holding the
// episode's retained encoder session), else the rendezvous choice. The
// binding is returned so the turn can record where it was decided; the
// episode commit persists that owner. A side call commits nothing, so it
// reads the owner but never moves it. Without replicas it is the cell's one
// client and the binding is nil.
func (armed *raylineARCArmedComponents) policyDeciderFor(
	episodeIDHash string,
	state *raylinearc.EpisodeState,
) (policyDecider, *raylinearc.PolicyServiceBinding) {
	if armed.policyPool == nil {
		return armed.policy, nil
	}
	affinity := raylinearc.EncoderAffinity{}
	if state != nil {
		affinity.Owner = state.EncoderOwner
		affinity.Visited = state.EncoderVisitedOwners
	}
	binding := armed.policyPool.Bind(episodeIDHash, affinity)
	return binding, binding
}

// recordPolicyReplica puts the replica this turn was decided on into its
// trace: the selection log's replica index, attempts and failover, and the
// owner and visited set the episode commit persists (never logged). A turn
// decided without replicas is unchanged.
func recordPolicyReplica(trace *selection.RaylineARCTrace, binding *raylinearc.PolicyServiceBinding) {
	if trace == nil || binding == nil {
		return
	}
	var routed raylinearc.EncoderResult
	binding.Annotate(&routed)
	if routed.ReplicaID == "" {
		return
	}
	trace.EncoderReplicaID = routed.ReplicaID
	trace.EncoderReplicaIndex = routed.ReplicaIndex
	trace.EncoderAttempts = routed.ReplicaAttempts
	trace.EncoderFailover = routed.ReplicaFailover
	trace.EncoderVisitedReplicaIDs = routed.VisitedReplicaIDs
}

// policySessionBindingFor is the turn's binding to the episode's Modal
// session on a sessioned policy Server, nil for any other cell. A side call
// (or a throwaway lookup, which the caller passes as one) commits nothing, so
// its binding is ephemeral: it decides on the episode's
// session when there is one and never records one; a session it had to start
// is ended once the call is done. A zdr turn is ephemeral too, and never
// decides on the episode's session: it starts one of its own, which its
// release clears and ends. Its decide names an episode of its own too
// (policyServiceEpisode), so even on a container
// that holds the episode's standard-mode state the two never meet.
func (armed *raylineARCArmedComponents) policySessionBindingFor(
	state *raylinearc.EpisodeState,
	sideCall bool,
	ephemeral bool,
) *raylinearc.PolicySessionBinding {
	if armed == nil || armed.policySessions == nil {
		return nil
	}
	if ephemeral {
		return armed.policySessions.BindPrivate()
	}
	var persisted *raylinearc.PolicySession
	if state != nil {
		persisted = state.PolicySession
	}
	return armed.policySessions.Bind(persisted, sideCall)
}

// reportPolicyStalls logs one line per decide the turn's session binding cut
// on a stall (policy service ingress stall): the phase, how long it ran, how
// much of the body the transport had taken, whether the turn moved to a new
// session and what came of it. No token and no body content.
func reportPolicyStalls(binding *raylinearc.PolicySessionBinding, requestID, episodeIDHash string) {
	binding.OnStall(func(stalled raylinearc.PolicyStallEvent) {
		fields := map[string]interface{}{
			"request_id": requestID, "episode_id_hash": episodeIDHash,
			"phase": stalled.Phase, "elapsed_ms": stalled.ElapsedMillis,
			"body_bytes": stalled.BodyBytes, "body_bytes_sent": stalled.SentBytes,
			"retried": stalled.Retried, "outcome": stalled.Outcome,
		}
		if stalled.RetryClass != "" {
			fields["retry_class"] = stalled.RetryClass
		}
		if stalled.MoveReason != "" {
			fields["move_reason"] = stalled.MoveReason
		}
		logging.ComponentWarnEvent("extproc", "rayline_arc_policy_decide_stalled", fields)
	})
}

// recordPolicySession puts the session this turn was decided on into its
// trace, for the episode commit to persist (never logged), and logs a turn
// that had to leave a session that was gone. A turn without sessions changes
// nothing, except that it drops a session the state still holds.
func recordPolicySession(
	trace *selection.RaylineARCTrace,
	binding *raylinearc.PolicySessionBinding,
	state *raylinearc.EpisodeState,
	episodeIDHash string,
) {
	if trace == nil {
		return
	}
	if binding == nil {
		// A cell without sessions drops one its episode still holds (sessions
		// were turned off), so the record returns to its earlier schema.
		trace.PolicySessionCleared = state != nil && state.PolicySession != nil
		return
	}
	trace.PolicySessions, trace.PolicySessionMoved = binding.Sessions()
	if session, changed := binding.Session(); changed {
		trace.PolicySession = session
		trace.PolicySessionBinding = binding
	}
	if trace.PolicySessionMoved {
		fields := map[string]interface{}{
			"episode_id_hash": episodeIDHash,
			"sessions":        trace.PolicySessions,
		}
		// Why it moved, so a new answer that moves turns is named on its
		// first hit.
		if reason, code := binding.MoveReason(); reason != "" {
			fields["reason"] = reason
			if code != "" {
				fields["upstream_error"] = code
			}
		}
		logging.ComponentWarnEvent("extproc", "rayline_arc_policy_session_moved", fields)
	}
}
