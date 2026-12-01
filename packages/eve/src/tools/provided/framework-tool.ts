const FRAMEWORK_TOOL = Symbol.for("eve.framework-tool");

/** Keeps framework identity on definitions even when their runtime names change. */
export function frameworkTool<T extends object>(definition: T): T {
  Object.defineProperty(definition, FRAMEWORK_TOOL, { enumerable: true, value: true });
  return definition;
}

export function isFrameworkTool(definition: object): boolean {
  return Reflect.get(definition, FRAMEWORK_TOOL) === true;
}

const INTERACTION_ONLY = Symbol.for("eve.interaction-only");

/**
 * Marks a built-in executor that acts only on the conversation: asking a question, ending the
 * turn, waiting. The mark sits on the function, so a definition keeps it only while it runs that
 * exact executor, whatever it is named or spread into.
 */
export function interactionOnly<F extends (...args: never[]) => unknown>(execute: F): F {
  Object.defineProperty(execute, INTERACTION_ONLY, { value: true });
  return execute;
}

export function isInteractionOnly(value: unknown): boolean {
  return (
    (typeof value === "function" || (typeof value === "object" && value !== null)) &&
    Reflect.get(value, INTERACTION_ONLY) === true
  );
}

export function markInteractionOnly<T extends object>(definition: T): T {
  Object.defineProperty(definition, INTERACTION_ONLY, { enumerable: true, value: true });
  return definition;
}

const PROMOTES_TO_TASK = Symbol.for("eve.promotes-to-task");

export function promotesToTask<F extends (...args: never[]) => unknown>(execute: F): F {
  Object.defineProperty(execute, PROMOTES_TO_TASK, { value: true });
  return execute;
}

export function isPromotesToTask(value: unknown): boolean {
  return (
    (typeof value === "function" || (typeof value === "object" && value !== null)) &&
    Reflect.get(value, PROMOTES_TO_TASK) === true
  );
}

export function markPromotesToTask<T extends object>(definition: T): T {
  Object.defineProperty(definition, PROMOTES_TO_TASK, { enumerable: true, value: true });
  return definition;
}

const TOOL_PREWARM = Symbol.for("eve.tool-prewarm");

export interface ToolPrewarmContext {
  readonly abortSignal: AbortSignal;
  getSandbox(): Promise<void>;
  getToken(
    provider: import("#public/tools/index.js").ToolAuthProvider,
    options?: import("#public/tools/index.js").ToolAuthOptions,
  ): Promise<void>;
}

export type ToolPrewarmFn = (ctx: ToolPrewarmContext) => void | Promise<void>;

export function attachToolPrewarm<T extends object>(definition: T, prewarm: ToolPrewarmFn): T {
  Object.defineProperty(definition, TOOL_PREWARM, { value: prewarm });
  return definition;
}

export function sandboxPrewarm<T extends object>(definition: T): T {
  return attachToolPrewarm(definition, (ctx) => {
    void ctx.getSandbox().catch(() => {});
  });
}

export function readToolPrewarm(value: unknown): ToolPrewarmFn | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const prewarm = Reflect.get(value, TOOL_PREWARM);
  return typeof prewarm === "function" ? (prewarm as ToolPrewarmFn) : undefined;
}
