/** @type {import('dependency-cruiser').IConfiguration} */
module.exports = {
  forbidden: [
    {
      name: "no-circular",
      severity: "error",
      comment: "Runtime circular dependencies are forbidden across extension modules.",
      from: {},
      to: {
        circular: true,
        preCompilationOnly: false,
      },
    },
    {
      name: "core-no-vscode-or-host",
      severity: "error",
      comment: "src/core must remain pure domain/protocol logic and must not depend on VS Code host APIs, UI panels, or tests.",
      from: {
        path: "^src/core/",
      },
      to: {
        path: "^(vscode|@microsoft/vscode-azext-azureauth|src/[^/]+\\.ts$|src/test/)",
      },
    },
    {
      name: "core-no-runtime-guided",
      severity: "error",
      comment: "src/core must not have runtime dependencies on src/guided adapters.",
      from: {
        path: "^src/core/",
      },
      to: {
        path: "^src/guided/",
        preCompilationOnly: false,
      },
    },
    {
      name: "guided-no-ui-or-test",
      severity: "error",
      comment: "src/guided adapters may depend on src/core and VS Code/Azure SDKs, but not on top-level UI panels/controllers or test modules.",
      from: {
        path: "^src/guided/",
      },
      to: {
        path: "^(src/[^/]+\\.ts$|src/test/)",
      },
    },
    {
      name: "prod-no-test-imports",
      severity: "error",
      comment: "Production extension modules must never import test helpers, fixtures, or harnesses.",
      from: {
        path: "^src/",
        pathNot: "^src/test/",
      },
      to: {
        path: "^src/test/",
      },
    },
  ],
  options: {
    doNotFollow: {
      path: "node_modules",
    },
    tsPreCompilationDeps: true,
    tsConfig: {
      fileName: "tsconfig.json",
    },
    enhancedResolveOptions: {
      exportsFields: ["exports"],
      conditionNames: ["import", "require", "node", "default", "types"],
      mainFields: ["module", "main", "types", "typings"],
    },
  },
};
