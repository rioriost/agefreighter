------------------------------- MODULE Runner -------------------------------
EXTENDS Naturals, FiniteSets

Ops == {"op1", "op2"}
Boots == {"boot1", "boot2"}
RunnerPhases == {"none", "provisioned", "terminated"}
OpPhases == {"none", "submitted", "running", "finished", "failed"}
OpActions == {"none", "assess", "migrate", "inspect-resume", "resume"}

VARIABLES
  runnerPhase,
  bootId,
  leaseHolder,
  opPhase,
  opAction,
  opBoot,
  opReportSealed,
  resumeVerified,
  receiptsVerified,
  storageDeleted

vars == <<
  runnerPhase,
  bootId,
  leaseHolder,
  opPhase,
  opAction,
  opBoot,
  opReportSealed,
  resumeVerified,
  receiptsVerified,
  storageDeleted
>>

Init ==
  /\ runnerPhase = "none"
  /\ bootId = "boot1"
  /\ leaseHolder = "none"
  /\ opPhase = [o \in Ops |-> "none"]
  /\ opAction = [o \in Ops |-> "none"]
  /\ opBoot = [o \in Ops |-> "none"]
  /\ opReportSealed = [o \in Ops |-> FALSE]
  /\ resumeVerified = FALSE
  /\ receiptsVerified = FALSE
  /\ storageDeleted = FALSE

ProvisionRunner ==
  /\ runnerPhase = "none"
  /\ runnerPhase' = "provisioned"
  /\ UNCHANGED <<bootId, leaseHolder, opPhase, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified, storageDeleted>>

RebootRunner ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = "none"
  /\ bootId = "boot1"
  /\ bootId' = "boot2"
  /\ UNCHANGED <<runnerPhase, leaseHolder, opPhase, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified, storageDeleted>>

DispatchAssess(o) ==
  /\ runnerPhase = "provisioned"
  /\ storageDeleted = FALSE
  /\ leaseHolder = "none"
  /\ \A other \in Ops : opPhase[other] \notin {"submitted", "running"}
  /\ opPhase[o] = "none"
  /\ opPhase' = [opPhase EXCEPT ![o] = "submitted"]
  /\ opAction' = [opAction EXCEPT ![o] = "assess"]
  /\ opBoot' = [opBoot EXCEPT ![o] = bootId]
  /\ receiptsVerified' = FALSE
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opReportSealed, resumeVerified, storageDeleted>>

DispatchMigrate(o) ==
  /\ runnerPhase = "provisioned"
  /\ storageDeleted = FALSE
  /\ leaseHolder = "none"
  /\ \A other \in Ops : opPhase[other] \notin {"submitted", "running"}
  /\ \A other \in Ops : opAction[other] \notin {"migrate", "resume"}
  /\ opPhase[o] = "none"
  /\ opPhase' = [opPhase EXCEPT ![o] = "submitted"]
  /\ opAction' = [opAction EXCEPT ![o] = "migrate"]
  /\ opBoot' = [opBoot EXCEPT ![o] = bootId]
  /\ receiptsVerified' = FALSE
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opReportSealed, resumeVerified, storageDeleted>>

StartWorkerAcquireLease(o) ==
  /\ runnerPhase = "provisioned"
  /\ storageDeleted = FALSE
  /\ leaseHolder = "none"
  /\ opPhase[o] = "submitted"
  /\ opBoot[o] = bootId
  /\ leaseHolder' = o
  /\ opPhase' = [opPhase EXCEPT ![o] = "running"]
  /\ UNCHANGED <<runnerPhase, bootId, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified, storageDeleted>>

RejectStaleBootSubmittedOp(o) ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = "none"
  /\ opPhase[o] = "submitted"
  /\ opBoot[o] /= bootId
  /\ opPhase' = [opPhase EXCEPT ![o] = "failed"]
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified, storageDeleted>>

CompleteWorkerWithSealedReport(o) ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = o
  /\ opPhase[o] = "running"
  /\ opBoot[o] = bootId
  /\ leaseHolder' = "none"
  /\ opPhase' = [opPhase EXCEPT ![o] = "finished"]
  /\ opReportSealed' = [opReportSealed EXCEPT ![o] = TRUE]
  /\ UNCHANGED <<runnerPhase, bootId, opAction, opBoot, resumeVerified, receiptsVerified, storageDeleted>>

FailWorkerReleaseLease(o) ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = o
  /\ opPhase[o] = "running"
  /\ leaseHolder' = "none"
  /\ opPhase' = [opPhase EXCEPT ![o] = "failed"]
  /\ UNCHANGED <<runnerPhase, bootId, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified, storageDeleted>>

InspectResumeVerify ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = "none"
  /\ \E o \in Ops : opAction[o] = "migrate" /\ opPhase[o] = "failed"
  /\ resumeVerified' = TRUE
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opPhase, opAction, opBoot, opReportSealed, receiptsVerified, storageDeleted>>

DispatchResume(o) ==
  /\ runnerPhase = "provisioned"
  /\ storageDeleted = FALSE
  /\ leaseHolder = "none"
  /\ resumeVerified = TRUE
  /\ \A other \in Ops : opPhase[other] \notin {"submitted", "running"}
  /\ \E prev \in Ops : prev /= o /\ opAction[prev] = "migrate" /\ opPhase[prev] = "failed"
  /\ opPhase[o] = "none"
  /\ opPhase' = [opPhase EXCEPT ![o] = "submitted"]
  /\ opAction' = [opAction EXCEPT ![o] = "resume"]
  /\ opBoot' = [opBoot EXCEPT ![o] = bootId]
  /\ receiptsVerified' = FALSE
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opReportSealed, resumeVerified, storageDeleted>>

VerifyReceipts ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = "none"
  /\ \A o \in Ops : opPhase[o] \notin {"submitted", "running"}
  /\ \E o \in Ops : opPhase[o] = "finished" /\ opReportSealed[o] = TRUE
  /\ receiptsVerified' = TRUE
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opPhase, opAction, opBoot, opReportSealed, resumeVerified, storageDeleted>>

DeleteStorageAfterReceipts ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = "none"
  /\ \A o \in Ops : opPhase[o] \notin {"submitted", "running"}
  /\ receiptsVerified = TRUE
  /\ storageDeleted = FALSE
  /\ storageDeleted' = TRUE
  /\ UNCHANGED <<runnerPhase, bootId, leaseHolder, opPhase, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified>>

TerminateRunnerAfterReceipts ==
  /\ runnerPhase = "provisioned"
  /\ leaseHolder = "none"
  /\ \A o \in Ops : opPhase[o] \notin {"submitted", "running"}
  /\ receiptsVerified = TRUE
  /\ runnerPhase' = "terminated"
  /\ UNCHANGED <<bootId, leaseHolder, opPhase, opAction, opBoot, opReportSealed, resumeVerified, receiptsVerified, storageDeleted>>

StutterWhenTerminated ==
  /\ runnerPhase = "terminated"
  /\ UNCHANGED vars

Next ==
  \/ ProvisionRunner
  \/ RebootRunner
  \/ \E o \in Ops : DispatchAssess(o)
  \/ \E o \in Ops : DispatchMigrate(o)
  \/ \E o \in Ops : StartWorkerAcquireLease(o)
  \/ \E o \in Ops : RejectStaleBootSubmittedOp(o)
  \/ \E o \in Ops : CompleteWorkerWithSealedReport(o)
  \/ \E o \in Ops : FailWorkerReleaseLease(o)
  \/ InspectResumeVerify
  \/ \E o \in Ops : DispatchResume(o)
  \/ VerifyReceipts
  \/ DeleteStorageAfterReceipts
  \/ TerminateRunnerAfterReceipts
  \/ StutterWhenTerminated

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ runnerPhase \in RunnerPhases
  /\ bootId \in Boots
  /\ leaseHolder \in (Ops \cup {"none"})
  /\ opPhase \in [Ops -> OpPhases]
  /\ opAction \in [Ops -> OpActions]
  /\ opBoot \in [Ops -> (Boots \cup {"none"})]
  /\ opReportSealed \in [Ops -> BOOLEAN]
  /\ resumeVerified \in BOOLEAN
  /\ receiptsVerified \in BOOLEAN
  /\ storageDeleted \in BOOLEAN

SingleActiveLease ==
  /\ Cardinality({o \in Ops : opPhase[o] = "running"}) <= 1
  /\ \A o \in Ops : (opPhase[o] = "running") <=> (leaseHolder = o)

BootBindingPreserved ==
  \A o \in Ops :
    (opPhase[o] \in {"submitted", "running", "finished", "failed"}) => (opBoot[o] \in Boots)

ResumeRequiresVerifiedInspection ==
  \A o \in Ops :
    (opAction[o] = "resume") =>
      /\ resumeVerified = TRUE
      /\ \E prev \in Ops : prev /= o /\ opAction[prev] = "migrate" /\ opPhase[prev] = "failed"

ReceiptVerifiedBeforeTeardown ==
  /\ (storageDeleted = TRUE) => (receiptsVerified = TRUE /\ leaseHolder = "none")
  /\ (runnerPhase = "terminated") => (receiptsVerified = TRUE /\ leaseHolder = "none")

TerminalEvidenceImmutable ==
  \A o \in Ops :
    (opReportSealed[o] = TRUE) => (opPhase[o] = "finished")

=============================================================================
