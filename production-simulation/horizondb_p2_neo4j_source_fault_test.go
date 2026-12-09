//go:build linux || darwin

package simulation_test

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/internal/pipeline"
)

const (
	p2Neo4jSourceFaultName = "Neo4j source container stop/start"
	p2Neo4jSourceFaultExit = 79
	p2Neo4jSourceFloor     = 40
	p2Neo4jSourceCeiling   = 45
	p2Neo4jSourceFaultWait = 10 * time.Minute
)

type p2Neo4jSourceFault struct {
	source    p2Neo4jAdmission
	admission p2Neo4jRecoveryAdmission
	digest    string
}

type p2Neo4jSourceArm struct {
	Job        string    `json:"jobId"`
	Approval   string    `json:"recoveryAdmissionSha256"`
	Host       string    `json:"sourceHost"`
	Container  string    `json:"containerId"`
	Started    time.Time `json:"containerStartedAtUtc"`
	Armed      time.Time `json:"armedAtUtc"`
	Rows       int64     `json:"committedRows"`
	Next       uint64    `json:"nextBatch"`
	Token      string    `json:"checkpoint"`
	Config     string    `json:"jobConfigSha256"`
	Generation int64     `json:"generation"`
}

type p2Neo4jSourceExit struct {
	Job    string    `json:"jobId"`
	Arm    string    `json:"armSha256"`
	At     time.Time `json:"observedAtUtc"`
	Reason string    `json:"sourceProbeFailure"`
}

type p2Neo4jSourceRestart struct {
	Arm       string    `json:"armSha256"`
	Host      string    `json:"sourceHost"`
	StoppedID string    `json:"stoppedContainerId"`
	StartedID string    `json:"startedContainerId"`
	Original  time.Time `json:"originalContainerStartedAtUtc"`
	Stopping  time.Time `json:"stopSubmittedAtUtc"`
	Stopped   time.Time `json:"stoppedAtUtc"`
	Starting  time.Time `json:"startSubmittedAtUtc"`
	Started   time.Time `json:"containerStartedAtUtc"`
	Ready     time.Time `json:"verifiedAtUtc"`
}

func (a p2Neo4jSourceArm) validate(f p2Neo4jSourceFault, id string, now time.Time) error {
	if a.Job != id || a.Approval != f.digest || a.Host != f.source.worker()+"-source" ||
		a.Container != f.admission.Container || !a.Started.Equal(f.admission.ContainerStarted) ||
		a.Armed.Before(f.source.Starts) || a.Armed.Before(a.Started) || a.Armed.After(now) ||
		now.Sub(a.Armed) >= p2Neo4jSourceFaultWait ||
		a.Rows < p2CSVBaseRows*p2Neo4jSourceFloor/100 || a.Rows >= p2CSVBaseRows*p2Neo4jSourceCeiling/100 ||
		a.Next <= 1 || a.Token == "" || !p1SHA.MatchString(a.Config) || a.Generation <= 0 {
		return errors.New("source interruption does not identify an eligible checkpoint on the original frozen container")
	}
	return nil
}

func (r p2Neo4jSourceRestart) validate(a p2Neo4jSourceArm, exit p2Neo4jSourceExit, armSHA string, now time.Time) error {
	if r.Arm != armSHA || exit.Arm != armSHA || exit.Job != a.Job || r.Host != a.Host ||
		r.StoppedID != a.Container || r.StartedID != a.Container || !r.Original.Equal(a.Started) ||
		r.Stopping.Before(a.Armed) || r.Stopped.Before(r.Stopping) || exit.At.Before(r.Stopping) ||
		r.Starting.Before(r.Stopped) || !r.Starting.After(exit.At) || r.Started.Before(r.Starting) ||
		r.Ready.Before(r.Started) || r.Ready.After(now) || now.Sub(a.Armed) >= p2Neo4jSourceFaultWait ||
		(exit.Reason != "connection-refused" && exit.Reason != "connection-reset") {
		return errors.New("require the original Neo4j container's correlated stop, observed source read failure, and subsequent start")
	}
	return nil
}

func (f p2Neo4jSourceFault) arm(t *testing.T, output, id string, job meta.Job, now time.Time) p2Neo4jSourceArm {
	t.Helper()
	arm := p2Neo4jSourceArm{
		Job: id, Approval: f.digest, Host: f.source.worker() + "-source", Container: f.admission.Container,
		Started: f.admission.ContainerStarted, Armed: now, Rows: job.CommittedRows, Next: job.NextBatchID,
		Token: job.ResumeToken, Config: job.ConfigFingerprint, Generation: job.GraphGenerationID,
	}
	if err := arm.validate(f, id, now); err != nil {
		t.Fatal(err)
	}
	p2PostgresSyncJSON(t, filepath.Join(output, "resume-source-arm.json"), arm)
	return arm
}

func (f p2Neo4jSourceFault) finish(t *testing.T, ctx context.Context, output string, arm p2Neo4jSourceArm, stored meta.Job, receipt map[string]any) time.Time {
	t.Helper()
	armSHA := p1FileSHA(t, filepath.Join(output, "resume-source-arm.json"))
	exitPath, restartPath := filepath.Join(output, "resume-source-exit.json"), filepath.Join(output, "resume-source-restart.json")
	requireP2Neo4jPrivateAdmission(t, exitPath)
	var exit p2Neo4jSourceExit
	p1ReadJSON(t, exitPath, &exit)
	until, stop := context.WithDeadline(ctx, arm.Armed.Add(p2Neo4jSourceFaultWait))
	defer stop()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		if _, err := os.Lstat(restartPath); err == nil {
			break
		} else if !errors.Is(err, os.ErrNotExist) {
			t.Fatal(err)
		}
		select {
		case <-until.Done():
			t.Fatalf("no independent source restart proof before cutoff: %v", until.Err())
		case <-ticker.C:
		}
	}
	requireP2Neo4jPrivateAdmission(t, restartPath)
	var restart p2Neo4jSourceRestart
	p1ReadJSON(t, restartPath, &restart)
	if err := restart.validate(arm, exit, armSHA, time.Now()); err != nil {
		t.Fatal(err)
	}
	if err := verifyP2Neo4jTLS(until, f.source); err != nil {
		failP1Neo4j(t, "original restarted Neo4j source identity", err)
	}
	if stored.ID != arm.Job || stored.GraphGenerationID != arm.Generation || stored.ConfigFingerprint != arm.Config ||
		stored.Status != meta.JobFailed || stored.RejectedRows != 0 || stored.SourceRejectedRows != 0 ||
		(stored.NextBatchID == arm.Next && (stored.CommittedRows != arm.Rows || stored.ResumeToken != arm.Token)) {
		t.Fatal("source interruption changed the original job, graph generation or configuration")
	}
	receipt["fault"] = p2Neo4jSourceFaultName
	receipt["committedBeforeInterruption"] = arm.Rows
	receipt["injectedAtUtc"], receipt["restoredAtUtc"] = restart.Stopping, restart.Started
	receipt["jobConfigSha256"] = arm.Config
	receipt["sourceArmSha256"], receipt["sourceExitSha256"], receipt["sourceRestartSha256"] = armSHA, p1FileSHA(t, exitPath), p1FileSHA(t, restartPath)
	return restart.Started
}

func (f p2Neo4jSourceFault) observeExit(t *testing.T, ctx context.Context, output, id string, loadErr error) {
	t.Helper()
	reason := p2Neo4jSourceProbeFailure(ctx, f.source.address(), loadErr)
	if reason == "" {
		return
	}
	path := filepath.Join(output, "resume-source-arm.json")
	requireP2Neo4jPrivateAdmission(t, path)
	var arm p2Neo4jSourceArm
	p1ReadJSON(t, path, &arm)
	if err := arm.validate(f, id, time.Now()); err != nil {
		t.Fatal(err)
	}
	p2PostgresSyncJSON(t, filepath.Join(output, "resume-source-exit.json"),
		p2Neo4jSourceExit{Job: id, Arm: p1FileSHA(t, path), At: time.Now().UTC(), Reason: reason})
	os.Exit(p2Neo4jSourceFaultExit)
}

func p2Neo4jSourceProbeFailure(ctx context.Context, address string, loadErr error) string {
	var read *pipeline.Error
	if !errors.As(loadErr, &read) || read.Class != pipeline.ErrorSource || read.Operation != "read source" ||
		errors.Is(loadErr, context.Canceled) || errors.Is(loadErr, context.DeadlineExceeded) || ctx.Err() != nil {
		return ""
	}
	dialer := net.Dialer{Timeout: 5 * time.Second}
	conn, err := dialer.DialContext(ctx, "tcp", address)
	if err == nil {
		conn.Close()
		return ""
	}
	switch {
	case errors.Is(err, syscall.ECONNREFUSED):
		return "connection-refused"
	case errors.Is(err, syscall.ECONNRESET):
		return "connection-reset"
	default:
		return ""
	}
}

func TestHorizonDBP2Neo4jSourceRecoveryProbeRequiresAnActualDisconnect(t *testing.T) {
	socket, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer socket.Close()
	address := socket.Addr().String()
	sourceRead := &pipeline.Error{Class: pipeline.ErrorSource, Operation: "read source", Err: errors.New("source failed")}
	if reason := p2Neo4jSourceProbeFailure(t.Context(), address, sourceRead); reason != "" {
		t.Fatalf("reachable source was credited as down: %s", reason)
	}
	if err := socket.Close(); err != nil {
		t.Fatal(err)
	}
	if reason := p2Neo4jSourceProbeFailure(t.Context(), address, sourceRead); reason != "connection-refused" {
		t.Fatalf("source read failure on a closed port did not match: %s", reason)
	}
	for _, notSourceRead := range []error{
		errors.New("target failed"),
		&pipeline.Error{Class: pipeline.ErrorSource, Operation: "read source", Err: context.Canceled},
	} {
		if reason := p2Neo4jSourceProbeFailure(t.Context(), address, notSourceRead); reason != "" {
			t.Fatalf("unrelated failure was credited for a closed port: %s", reason)
		}
	}
}

func TestHorizonDBP2Neo4jSourceRecoveryAdmission(t *testing.T) {
	now := time.Date(2026, 12, 1, 5, 0, 0, 0, time.UTC)
	lease := "00000000-0000-0000-0000-000000000001"
	source := p2Neo4jAdmission{Lease: lease, Source: "neo4j44", Starts: now.Add(-time.Hour), Deadline: now.Add(time.Hour)}
	writer := strings.Repeat("a", 64)
	approval := p2Neo4jRecoveryAdmission{
		Format: "agefreighter-horizondb-p2-neo4j-source-recovery-v1", Source: "neo4j44",
		Lease: lease, Writer: writer, Container: strings.Repeat("b", 64), ContainerStarted: now.Add(-time.Minute),
	}
	if err := approval.validate(source, writer, p2Neo4jSourceRecovery); err != nil {
		t.Fatal(err)
	}
	if err := approval.validate(source, writer, p2Neo4jProcessRecovery); err == nil {
		t.Fatal("source approval enabled process termination")
	}
	for _, invalid := range []struct {
		name string
		edit func(*p2Neo4jRecoveryAdmission, *p2Neo4jAdmission)
	}{
		{"wrong route", func(_ *p2Neo4jRecoveryAdmission, a *p2Neo4jAdmission) { a.Source = "neo4j526" }},
		{"container alias", func(a *p2Neo4jRecoveryAdmission, _ *p2Neo4jAdmission) { a.Container = "neo4j" }},
		{"prior container incarnation", func(a *p2Neo4jRecoveryAdmission, s *p2Neo4jAdmission) {
			a.ContainerStarted = s.Starts.Add(-time.Second)
		}},
	} {
		t.Run(invalid.name, func(t *testing.T) {
			a, s := approval, source
			invalid.edit(&a, &s)
			if err := a.validate(s, writer, p2Neo4jSourceRecovery); err == nil {
				t.Fatal("out-of-scope source recovery admitted")
			}
		})
	}
}

func TestHorizonDBP2Neo4jSourceRecoveryRequiresOriginalContainerAndCheckpoint(t *testing.T) {
	at := time.Date(2026, 12, 1, 5, 0, 0, 0, time.UTC)
	id := "00000000-0000-0000-0000-000000000001"
	sha, container, config := strings.Repeat("a", 64), strings.Repeat("b", 64), strings.Repeat("c", 64)
	source := p2Neo4jAdmission{Wave: "20261201-w01", Source: "neo4j44", Major: 17, Starts: at.Add(-time.Hour)}
	f := p2Neo4jSourceFault{source, p2Neo4jRecoveryAdmission{Container: container, ContainerStarted: at.Add(-time.Minute)}, sha}
	arm := p2Neo4jSourceArm{
		Job: id, Approval: sha, Host: source.worker() + "-source", Container: container, Started: f.admission.ContainerStarted,
		Armed: at, Rows: 22_400_000, Next: 1121, Token: "original", Config: config, Generation: 7,
	}
	exit := p2Neo4jSourceExit{Job: id, Arm: sha, At: at.Add(15 * time.Second), Reason: "connection-refused"}
	restart := p2Neo4jSourceRestart{
		Arm: sha, Host: arm.Host, StoppedID: container, StartedID: container, Original: arm.Started,
		Stopping: at.Add(time.Second), Stopped: at.Add(10 * time.Second),
		Starting: at.Add(30 * time.Second), Started: at.Add(40 * time.Second), Ready: at.Add(time.Minute),
	}
	now := at.Add(2 * time.Minute)
	if err := arm.validate(f, id, now); err != nil {
		t.Fatal(err)
	}
	if err := restart.validate(arm, exit, sha, now); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		edit func(*p2Neo4jSourceRestart, *p2Neo4jSourceExit)
	}{
		{"foreign source", func(r *p2Neo4jSourceRestart, _ *p2Neo4jSourceExit) { r.Host += "-other" }},
		{"new container", func(r *p2Neo4jSourceRestart, _ *p2Neo4jSourceExit) { r.StartedID = sha }},
		{"started before outage proof", func(r *p2Neo4jSourceRestart, e *p2Neo4jSourceExit) { r.Starting = e.At }},
		{"TLS error is not downtime", func(_ *p2Neo4jSourceRestart, e *p2Neo4jSourceExit) { e.Reason = "certificate-mismatch" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, e := restart, exit
			tc.edit(&r, &e)
			if err := r.validate(arm, e, sha, now); err == nil {
				t.Fatal("unqualified container restart admitted")
			}
		})
	}
	fault := p2Neo4jFault{
		JobID: id, Fault: p2Neo4jSourceFaultName, Injected: restart.Stopping, Restored: restart.Started,
		BeforeCut: arm.Rows, Rows: arm.Rows, Next: arm.Next, Checkpoint: arm.Token, Generation: arm.Generation, Config: config,
		SourceArm: sha, SourceExit: sha, SourceProof: sha,
	}
	job := meta.Job{ID: id, Status: meta.JobFailed, CommittedRows: fault.Rows, NextBatchID: fault.Next,
		ResumeToken: fault.Checkpoint, GraphGenerationID: fault.Generation, ConfigFingerprint: config}
	if err := fault.validate(source, id, job, now, p2Neo4jSourceRecovery); err != nil {
		t.Fatal(err)
	}
	if err := fault.validate(source, id, job, restart.Started.Add(15*time.Minute), p2Neo4jSourceRecovery); err == nil {
		t.Fatal("source resume accepted at the fifteen-minute deadline")
	}
	job.ConfigFingerprint = sha
	if err := fault.validate(source, id, job, now, p2Neo4jSourceRecovery); err == nil {
		t.Fatal("source resume accepted a different job configuration")
	}
}
