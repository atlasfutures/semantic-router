package config

import (
	"fmt"
	"strings"
)

const (
	defaultRaylineARCPolicySessionIdleSeconds  = 900
	defaultRaylineARCPolicySessionStartSeconds = 10
	maxRaylineARCPolicySessionIdleSeconds      = 24 * 60 * 60
	maxRaylineARCPolicySessionStartSeconds     = 60
	maxRaylineARCPolicySessionsPerCaller       = 100000
)

// RaylineARCPolicySessionsConfig selects a policy service deployed as a Modal
// Server with sticky sessions (@modal.sessioned): base_url is the Server's
// URL, and each episode holds one Modal session, persisted with its episode
// state, so its turns reach the one container that keeps its retained
// encoder session while the Server autoscales. Absent or disabled, the cell
// calls base_url (or its replicas) as before.
type RaylineARCPolicySessionsConfig struct {
	Enabled bool `yaml:"enabled,omitempty"`
	// MaxNewSessionsPerCaller bounds the new sessions one caller (the
	// gateway's x-rayline-caller) may open in a rolling 10 minutes, counted
	// in the episode store. A turn past it is decided one-shot on the cell's
	// shared overflow session and opens none; a turn on a session its episode
	// already holds is never counted. Zero or absent: no budget.
	MaxNewSessionsPerCaller int `yaml:"max_new_sessions_per_caller,omitempty"`
	// IdleTimeoutSeconds is how long Modal keeps a session without a request
	// in flight; zero selects 900, the episode store's shipped idle TTL.
	IdleTimeoutSeconds int `yaml:"idle_timeout_seconds,omitempty"`
	// StartTimeoutSeconds bounds a session start; zero selects 10. Modal
	// queues a start for capacity for minutes, so a turn whose start lapses
	// fails closed instead of waiting.
	StartTimeoutSeconds int `yaml:"start_timeout_seconds,omitempty"`
	// StallBodyWriteTimeoutSeconds bounds, per decide attempt, the write of
	// its request body once it has a connection; zero selects 8. A decide
	// past it is cut and moved, once, to a new session (the stalled one may
	// still receive the body, so it is never asked again).
	StallBodyWriteTimeoutSeconds int `yaml:"stall_body_write_timeout_seconds,omitempty"`
	// StallFirstByteTimeoutSeconds bounds, per full decide attempt, the wait
	// for the first response byte once the body is written, which includes
	// the decide's own work (a full rebuild at worst); zero selects 25. Past
	// it the decide is cut and moved as for a body-write stall. This is the
	// bound that catches a body the ingress holds back after the client has
	// written it. It covers the first MB of the episode's full context;
	// each MB past it adds 25 s, as a larger conversation takes longer to
	// rebuild.
	StallFirstByteTimeoutSeconds int `yaml:"stall_first_byte_timeout_seconds,omitempty"`
	// StallFirstByteDeltaTimeoutSeconds is the same bound for a delta decide
	// (turn_delta), which encodes only the new messages; zero selects 10. It
	// scales with the full context as the full bound does: a delta decide
	// may rebuild its conversation too.
	StallFirstByteDeltaTimeoutSeconds int `yaml:"stall_first_byte_delta_timeout_seconds,omitempty"`
}

// EffectiveIdleTimeoutSeconds is the session idle timeout in force.
func (cfg RaylineARCPolicySessionsConfig) EffectiveIdleTimeoutSeconds() int {
	if cfg.IdleTimeoutSeconds <= 0 {
		return defaultRaylineARCPolicySessionIdleSeconds
	}
	return cfg.IdleTimeoutSeconds
}

// EffectiveStartTimeoutSeconds is the session start bound in force.
func (cfg RaylineARCPolicySessionsConfig) EffectiveStartTimeoutSeconds() int {
	if cfg.StartTimeoutSeconds <= 0 {
		return defaultRaylineARCPolicySessionStartSeconds
	}
	return cfg.StartTimeoutSeconds
}

// validateRaylineARCPolicySessions accepts sessions only on a single
// base_url with the Modal proxy key (a session start is refused without
// it). Sessions and replicas are exclusive: a sessioned Server autoscales
// itself, so it is one URL. Settings without enabled are refused rather
// than ignored.
func validateRaylineARCPolicySessions(cfg *RaylineARCPolicyServiceConfig) error {
	sessions := cfg.Sessions
	if !sessions.Enabled {
		if sessions.IdleTimeoutSeconds != 0 || sessions.StartTimeoutSeconds != 0 || sessions.MaxNewSessionsPerCaller != 0 ||
			sessions.StallBodyWriteTimeoutSeconds != 0 || sessions.StallFirstByteTimeoutSeconds != 0 ||
			sessions.StallFirstByteDeltaTimeoutSeconds != 0 {
			return fmt.Errorf("sessions settings require sessions.enabled")
		}
		return nil
	}
	if len(cfg.Replicas) != 0 || strings.TrimSpace(cfg.BaseURL) == "" {
		return fmt.Errorf("sessions require base_url and no replicas")
	}
	if cfg.ModalKeyEnv == "" || cfg.ModalSecretEnv == "" {
		return fmt.Errorf("sessions require modal_key_env and modal_secret_env")
	}
	if sessions.IdleTimeoutSeconds < 0 || sessions.IdleTimeoutSeconds > maxRaylineARCPolicySessionIdleSeconds {
		return fmt.Errorf("sessions.idle_timeout_seconds must be between 1 and %d", maxRaylineARCPolicySessionIdleSeconds)
	}
	if sessions.StartTimeoutSeconds < 0 || sessions.StartTimeoutSeconds > maxRaylineARCPolicySessionStartSeconds {
		return fmt.Errorf("sessions.start_timeout_seconds must be between 1 and %d", maxRaylineARCPolicySessionStartSeconds)
	}
	if sessions.MaxNewSessionsPerCaller < 0 || sessions.MaxNewSessionsPerCaller > maxRaylineARCPolicySessionsPerCaller {
		return fmt.Errorf("sessions.max_new_sessions_per_caller must be between 0 and %d", maxRaylineARCPolicySessionsPerCaller)
	}
	if sessions.StallBodyWriteTimeoutSeconds < 0 || sessions.StallBodyWriteTimeoutSeconds > cfg.TotalTimeoutSeconds {
		return fmt.Errorf("sessions.stall_body_write_timeout_seconds must be between 0 and total_timeout_seconds")
	}
	if sessions.StallFirstByteTimeoutSeconds < 0 || sessions.StallFirstByteTimeoutSeconds > cfg.TotalTimeoutSeconds {
		return fmt.Errorf("sessions.stall_first_byte_timeout_seconds must be between 0 and total_timeout_seconds")
	}
	if sessions.StallFirstByteDeltaTimeoutSeconds < 0 || sessions.StallFirstByteDeltaTimeoutSeconds > cfg.TotalTimeoutSeconds {
		return fmt.Errorf("sessions.stall_first_byte_delta_timeout_seconds must be between 0 and total_timeout_seconds")
	}
	return nil
}
