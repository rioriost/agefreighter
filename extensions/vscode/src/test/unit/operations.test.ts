import assert from "node:assert/strict";
import test from "node:test";
import {
  buildReadArguments,
  buildTerminalArguments,
  isConnectedReadOperation,
  isReadOperation,
  readOperations,
  requiresJobId,
  terminalOperations,
  validateJobId
} from "../../core/operations";

const job = "/workspace/jobs/migration file.yaml";
const id = "11111111-2222-4333-8444-555555555555";

test("read commands preserve paths as individual arguments across all operations", () => {
  assert.deepEqual(buildReadArguments("validate", job), [
    "validate", "--format", "json", job
  ]);
  assert.deepEqual(buildReadArguments("plan", job), [
    "plan", job
  ]);
  assert.deepEqual(buildReadArguments("profile", job), [
    "profile", "--format", "json", job
  ]);
  assert.deepEqual(buildReadArguments("doctor", job), [
    "doctor", "--format", "json", "--target", job
  ]);
  assert.deepEqual(buildReadArguments("status", job, id), [
    "status", "--target", job, id
  ]);
  assert.deepEqual(buildReadArguments("report", job, id), [
    "report", "--format", "json", "--target", job, id
  ]);
  assert.deepEqual(buildReadArguments("optimize", job), [
    "optimize", "--format", "json", "--target", job
  ]);
});

test("terminal commands preserve paths as individual arguments across all operations", () => {
  assert.deepEqual(buildTerminalArguments("load", job), ["load", job]);
  assert.deepEqual(buildTerminalArguments("resume", job, id), [
    "resume", "--job", job, id
  ]);
  assert.deepEqual(buildTerminalArguments("verify", job, id), [
    "verify", "--target", job, id
  ]);
  assert.deepEqual(buildTerminalArguments("cleanup", job, id), [
    "cleanup", "--target", job, id
  ]);
});

test("requiresJobId classifies read and terminal operations accurately", () => {
  for (const op of ["status", "report", "resume", "verify", "cleanup"] as const) {
    assert.equal(requiresJobId(op), true, `expected ${op} to require jobId`);
  }
  for (const op of ["validate", "plan", "profile", "doctor", "optimize", "load"] as const) {
    assert.equal(requiresJobId(op), false, `expected ${op} not to require jobId`);
  }
});

test("isReadOperation validates read operation literals", () => {
  for (const op of readOperations) {
    assert.equal(isReadOperation(op), true);
  }
  for (const op of terminalOperations) {
    assert.equal(isReadOperation(op), false);
  }
  assert.equal(isReadOperation(123), false);
  assert.equal(isReadOperation(null), false);
  assert.equal(isReadOperation("unknown"), false);
});

test("durable job IDs are strict UUIDs and trim surrounding whitespace", () => {
  assert.equal(validateJobId(`  ${id}  `), id);
  assert.throws(() => validateJobId("$(touch unsafe)"), /A valid durable AGEFreighter job UUID is required\./);
  assert.throws(() => validateJobId(""), /A valid durable AGEFreighter job UUID is required\./);
  assert.throws(() => validateJobId(undefined), /A valid durable AGEFreighter job UUID is required\./);
  assert.throws(() => validateJobId(`prefix-${id}`), /A valid durable AGEFreighter job UUID is required\./);
  assert.throws(() => validateJobId(`${id}-suffix`), /A valid durable AGEFreighter job UUID is required\./);
});

test("static validation and planning do not connect", () => {
  assert.equal(isConnectedReadOperation("validate"), false);
  assert.equal(isConnectedReadOperation("plan"), false);
  assert.equal(isConnectedReadOperation("profile"), true);
  assert.equal(isConnectedReadOperation("doctor"), true);
  assert.equal(isConnectedReadOperation("status"), true);
  assert.equal(isConnectedReadOperation("report"), true);
  assert.equal(isConnectedReadOperation("optimize"), true);
});
