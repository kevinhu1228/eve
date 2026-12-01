import type { ToolAuthOptions, ToolAuthProvider } from "#tools/definition.js";

export const TOOL_PREWARM = Symbol.for("eve.tool-prewarm");

export interface ToolPrewarmContext {
  readonly abortSignal: AbortSignal;
  getSandbox(): Promise<void>;
  getToken(provider: ToolAuthProvider, options?: ToolAuthOptions): Promise<void>;
}

export type ToolPrewarmFn = (ctx: ToolPrewarmContext) => void | Promise<void>;

type ToolPrewarmCarrier = {
  readonly [TOOL_PREWARM]: ToolPrewarmFn;
};

export function attachToolPrewarm<TDefinition extends object>(
  definition: TDefinition,
  prewarm: ToolPrewarmFn,
): TDefinition {
  Object.defineProperty(definition, TOOL_PREWARM, {
    configurable: false,
    enumerable: false,
    value: prewarm,
    writable: false,
  });
  return definition;
}

export function attachSandboxPrewarm<TDefinition extends object>(
  definition: TDefinition,
): TDefinition {
  return attachToolPrewarm(definition, (ctx) => {
    void ctx.getSandbox().catch(() => {});
  });
}

export function readToolPrewarm(value: unknown): ToolPrewarmFn | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const prewarm = (value as Partial<ToolPrewarmCarrier>)[TOOL_PREWARM];
  return typeof prewarm === "function" ? prewarm : undefined;
}
