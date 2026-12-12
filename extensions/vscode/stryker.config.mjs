export default {
  cleanTempDir: "always",
  testRunner: "command",
  commandRunner: {
    command:
      "npx tsx --test src/test/unit/operations.test.ts src/test/unit/report.test.ts src/test/unit/security.test.ts src/test/unit/runnerProperty.test.ts"
  },
  mutate: [
    "src/core/operations.ts",
    "src/core/report.ts",
    "src/core/security.ts"
  ],
  reporters: ["clear-text", "progress"],
  thresholds: {
    high: 85,
    low: 75,
    break: 75
  },
  concurrency: 4,
  timeoutMS: 30000
};
