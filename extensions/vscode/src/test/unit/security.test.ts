import assert from "node:assert/strict";
import test from "node:test";
import { redactForModel, redactText } from "../../core/security";

test("redacts sensitive keys recursively", () => {
  const result = redactForModel({
    job: "safe",
    source: {
      connection: "postgres://user:password@example/db",
      queryText: "MATCH (n) RETURN n",
      count: 3
    },
    token: "abc"
  });
  assert.deepEqual(result, {
    job: "safe",
    source: {
      connection: "[redacted]",
      queryText: "[redacted]",
      count: 3
    },
    token: "[redacted]"
  });
});

test("redacts URL credentials and bounds text at exact maxLength", () => {
  assert.equal(
    redactText("failed postgres://alice:hunter2@example.test/db"),
    "failed postgres://[redacted]@example.test/db"
  );
  assert.equal(redactText("xxxx", 4), "xxxx");
  assert.equal(redactText("xxxxx", 4), "xxxx\n[truncated]");
});

test("handles cycles, arrays, null, depth limits, and exact byte bounds in redactForModel", () => {
  const cyclic: Record<string, unknown> = {
    empty: null,
    items: ["postgres://u:p@host/db", "second", "third"],
    nested: { level2: { level3: "too-deep" } }
  };
  cyclic.self = cyclic;

  const bounded = redactForModel(cyclic, {
    maxDepth: 2,
    maxArrayItems: 2,
    maxStringLength: 100,
    maxSerializedBytes: 4096
  });

  assert.deepEqual(bounded, {
    empty: null,
    items: ["postgres://[redacted]@host/db", "second", "[1 more items]"],
    nested: { level2: { level3: "[depth limit]" } },
    self: "[cycle]"
  });

  const exactPayload = { a: "12" };
  const exactBytes = Buffer.byteLength(JSON.stringify(exactPayload), "utf8");
  assert.deepEqual(
    redactForModel(exactPayload, {
      maxDepth: 2,
      maxArrayItems: 2,
      maxStringLength: 10,
      maxSerializedBytes: exactBytes
    }),
    exactPayload
  );
});

test("replaces oversized model evidence", () => {
  const result = redactForModel({ safe: "x".repeat(100) }, {
    maxDepth: 2,
    maxArrayItems: 2,
    maxStringLength: 100,
    maxSerializedBytes: 10
  });
  assert.deepEqual(result, {
    truncated: true,
    reason: "Bounded AGEFreighter evidence exceeded the model context limit. Open the full local report in VS Code."
  });
});
