import eslint from "@eslint/js";
import tseslint from "typescript-eslint";

export default tseslint.config(
  {
    ignores: ["dist/**", "out-test/**", "node_modules/**", "scripts/**"],
  },
  eslint.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ["src/**/*.ts"],
    languageOptions: {
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
    rules: {
      "@typescript-eslint/no-floating-promises": [
        "error",
        {
          allowForKnownSafeCalls: [
            {
              from: "package",
              name: ["test", "describe", "it"],
              package: "node:test",
            },
          ],
        },
      ],
      "@typescript-eslint/no-misused-promises": [
        "error",
        {
          checksVoidReturn: {
            attributes: false,
            properties: false,
          },
        },
      ],
      "@typescript-eslint/no-unused-vars": [
        "error",
        {
          argsIgnorePattern: "^_",
          varsIgnorePattern: "^_",
          caughtErrorsIgnorePattern: "^_",
        },
      ],
      "@typescript-eslint/no-explicit-any": "off",
      "no-control-regex": "off",
      "no-empty": ["error", { allowEmptyCatch: false }],
      "no-useless-assignment": "off",
      "prefer-const": ["error", { destructuring: "all" }],
      "preserve-caught-error": "off",
    },
  },
  {
    files: ["src/core/**/*.ts"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          paths: [
            {
              name: "vscode",
              message: "Core modules must remain independent of the VS Code host API.",
            },
          ],
          patterns: [
            {
              group: ["../test/*", "../test/**", "./test/*", "./test/**"],
              message: "Production modules must not import test fixtures or helpers.",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["src/*.ts", "src/guided/**/*.ts"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: ["../test/*", "../test/**", "./test/*", "./test/**"],
              message: "Production modules must not import test fixtures or helpers.",
            },
          ],
        },
      ],
    },
  }
);
