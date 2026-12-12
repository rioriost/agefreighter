import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import fc from "fast-check";
import { validateJobId } from "../../core/operations";
import { escapeHTML } from "../../core/report";
import {
  ReportRejectionError,
  reportManifest,
  verifyReportBytes
} from "../../core/runnerBlob";
import { redactForModel, redactText } from "../../core/security";

const validOperationUUID = "11111111-1111-4111-8111-111111111111";

test("fast-check property: verifyReportBytes preserves exact UTF-8 JSON and rejects any byte or length mutation", () => {
  fc.assert(
    fc.property(
      fc.dictionary(
        fc.stringMatching(/^[a-zA-Z0-9_]{1,16}$/),
        fc.oneof(fc.string({ maxLength: 64 }), fc.integer(), fc.boolean())
      ),
      fc.integer({ min: 0, max: 255 }),
      (obj, xorMask) => {
        const rawText = JSON.stringify(obj);
        const bytes = Buffer.from(rawText, "utf8");
        const sha256 = createHash("sha256").update(bytes).digest("hex");
        const manifest = reportManifest({
          operation: validOperationUUID,
          sha256,
          bytes: bytes.byteLength
        });

        assert.equal(verifyReportBytes(bytes, manifest), rawText);

        // Mutating expected length by +1 must always fail closed with "length"
        assert.throws(
          () =>
            verifyReportBytes(bytes, {
              ...manifest,
              bytes: manifest.bytes + 1
            }),
          (err: unknown) =>
            err instanceof ReportRejectionError && err.category === "length"
        );

        // Flipping any byte with non-zero mask must always fail closed with "sha256"
        const mask = xorMask === 0 ? 1 : xorMask;
        const mutated = Buffer.from(bytes);
        mutated[0] = (mutated[0] ?? 0) ^ mask;
        assert.throws(
          () => verifyReportBytes(mutated, manifest),
          (err: unknown) =>
            err instanceof ReportRejectionError && err.category === "sha256"
        );
      }
    ),
    { numRuns: 100 }
  );
});

test("fast-check property: redactText and redactForModel scrub URL credentials and sensitive keys", () => {
  fc.assert(
    fc.property(
      fc.constantFrom("postgresql", "postgres", "neo4j+s", "bolt+s", "https"),
      fc.stringMatching(/^[a-zA-Z0-9._-]{1,16}$/),
      fc.stringMatching(/^[a-zA-Z0-9!#$%^&*()_+=-]{8,24}$/),
      fc.stringMatching(/^[a-z0-9-]{3,20}\.example\.com$/),
      (scheme, user, password, host) => {
        const url = `${scheme}://${user}:${password}@${host}:5432/agefreighter`;
        const scrubbed = redactText(url);
        assert.equal(scrubbed.includes(password), false);
        assert.equal(scrubbed.includes(`${scheme}://[redacted]@${host}`), true);

        const modelObj = redactForModel({
          safeField: "ok",
          targetDsn: url,
          sourcePassword: password,
          nested: {
            connectionUri: url
          }
        }) as Record<string, unknown>;

        const serialized = JSON.stringify(modelObj);
        assert.equal(serialized.includes(password), false);
        assert.equal(modelObj.targetDsn, "[redacted]");
        assert.equal(modelObj.sourcePassword, "[redacted]");
      }
    ),
    { numRuns: 100 }
  );
});

test("fast-check property: validateJobId rejects non-UUID traversal or injection strings", () => {
  fc.assert(
    fc.property(
      fc.string({ minLength: 1, maxLength: 80 }).filter(
        (s) =>
          !/^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(
            s.trim()
          )
      ),
      (invalidId) => {
        assert.throws(() => validateJobId(invalidId), /UUID/);
      }
    ),
    { numRuns: 100 }
  );
});

test("fast-check property: escapeHTML leaves no unescaped HTML metacharacters", () => {
  fc.assert(
    fc.property(fc.string({ maxLength: 200 }), (raw) => {
      const escaped = escapeHTML(raw);
      assert.equal(/[<>'"]/.test(escaped), false);
      assert.equal(/&(?!(?:amp|lt|gt|quot|#39);)/.test(escaped), false);
    }),
    { numRuns: 100 }
  );
});
