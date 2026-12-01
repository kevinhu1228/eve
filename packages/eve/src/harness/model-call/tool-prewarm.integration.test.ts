import { jsonSchema } from "ai";
import { MockLanguageModelV3 } from "ai/test";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ContextContainer, contextStorage } from "#context/container.js";
import { AuthKey, SandboxKey, SessionKey, SteeredByKey } from "#context/keys.js";
import { ConnectionRegistryKey } from "#context/providers/connection-key.js";
import { createToolExecuteWithAuth, createToolPrewarmWithAuth } from "#execution/tool-auth.js";
import { PendingAuthorizationResultKey } from "#harness/authorization.js";
import type { HarnessToolDefinition } from "#harness/execute-tool.js";
import type { HarnessSession } from "#harness/types.js";
import { createTestKernel } from "#internal/testing/kernel.js";
import { foldPublication } from "#harness/session-machine/current.js";
import { mockSandbox } from "#internal/testing/mocks/mock-sandbox.js";
import { eachEvent } from "#internal/testing/session-machine.js";
import { CALL_TOOL_NAME } from "#protocol/catalog-tools.js";
import type { ConnectionRegistry } from "#runtime/connections/registry-types.js";
import type { ResolvedConnectionDefinition } from "#runtime/types.js";
import type { SandboxAccess } from "#sandbox/state.js";
import type {
  ConnectionClient,
  ConnectionToolMetadata,
  TokenResult,
} from "#shared/connection-types.js";
import type { ToolAuthProvider, ToolContext } from "#tools/definition.js";
import { attachSandboxPrewarm, attachToolPrewarm, readToolPrewarm } from "#tools/prewarm.js";
import { createBashTool } from "#tools/provided/bash.js";
import { readFile } from "#tools/provided/read-file.js";

type StreamResult = Awaited<ReturnType<MockLanguageModelV3["doStream"]>>;
type StreamPart = StreamResult["stream"] extends ReadableStream<infer Part> ? Part : never;

afterEach(() => {
  vi.restoreAllMocks();
});

const usage = {
  inputTokens: { cacheRead: 0, cacheWrite: 0, noCache: 10, total: 10 },
  outputTokens: { reasoning: 0, text: 5, total: 5 },
};

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, reject, resolve };
}

function controlledStream() {
  let controller!: ReadableStreamDefaultController<StreamPart>;
  const stream = new ReadableStream<StreamPart>({
    start(ctrl) {
      controller = ctrl;
    },
  });
  return {
    close: () => controller.close(),
    enqueue: (part: StreamPart) => controller.enqueue(part),
    result: { stream } satisfies StreamResult,
  };
}

const finish = (unified: "stop" | "tool-calls"): StreamPart => ({
  finishReason: { raw: undefined, unified },
  type: "finish",
  usage,
});

function session(id: string): HarnessSession {
  return {
    compaction: {},
    continuationToken: `http:${id}`,
    history: [],
    sessionId: id,
  };
}

function createMockSandboxAccess(onPrepare?: () => void): {
  readonly access: SandboxAccess;
  readonly prepare: ReturnType<typeof vi.fn>;
} {
  const mock = mockSandbox();
  const prepare = vi.fn(() => {
    onPrepare?.();
  });
  const access: SandboxAccess = {
    ...mock.access,
    prepare,
  };
  return { access, prepare };
}

function createContext(sessionId: string): ContextContainer {
  const ctx = new ContextContainer();
  ctx.set(AuthKey, {
    attributes: {},
    authenticator: "test",
    issuer: "test",
    principalId: "alice",
    principalType: "user",
  });
  ctx.set(SessionKey, {
    auth: { current: ctx.get(AuthKey)!, initiator: ctx.get(AuthKey)! },
    sessionId,
    turn: { id: "turn_0", sequence: 0 },
  });
  return ctx;
}

describe("speculative tool resource prewarming (real AI SDK)", () => {
  it("starts sandbox prepare on tool-input-start for built-in sandbox tools before args finish streaming", async () => {
    const stream = controlledStream();
    const prepared = deferred();
    const { access, prepare } = createMockSandboxAccess(() => prepared.resolve());
    const ctx = createContext("prewarm-sandbox");
    ctx.setVirtualContext(SandboxKey, access);

    const bashPrewarm = readToolPrewarm(createBashTool());
    const readFilePrewarm = readToolPrewarm(readFile);
    expect(bashPrewarm).toBeTypeOf("function");
    expect(readFilePrewarm).toBeTypeOf("function");

    const rawExecute = async (_input: unknown, toolCtx: ToolContext) => {
      await toolCtx.getSandbox();
      return "ran";
    };
    const bashTool: HarnessToolDefinition = {
      description: "Run bash.",
      execute: createToolExecuteWithAuth({ execute: rawExecute, scope: "bash" }),
      inputSchema: jsonSchema({
        properties: { command: { type: "string" } },
        required: ["command"],
        type: "object",
      }),
      name: "bash",
      prewarm: createToolPrewarmWithAuth({
        prewarm: bashPrewarm,
        scope: "bash",
        trackKey: rawExecute,
      }),
    };

    const runStep = createTestKernel({
      agent: { model: { id: "m" } },
      handleEvent: eachEvent(async () => {}),
      resolveModel: async () => new MockLanguageModelV3({ doStream: async () => stream.result }),
      tools: new Map([[bashTool.name, bashTool]]),
    });

    const stepPromise = contextStorage.run(ctx, () =>
      runStep(session("prewarm-sandbox"), { message: "Check git status." }),
    );

    stream.enqueue({ type: "stream-start", warnings: [] });
    stream.enqueue({ id: "call_1", toolName: "bash", type: "tool-input-start" });
    await prepared.promise;
    expect(prepare).toHaveBeenCalledTimes(1);

    stream.enqueue({ delta: '{"command":"git status"}', id: "call_1", type: "tool-input-delta" });
    stream.enqueue({ id: "call_1", type: "tool-input-end" });
    stream.enqueue({
      input: '{"command":"git status"}',
      toolCallId: "call_1",
      toolName: "bash",
      type: "tool-call",
    });
    stream.enqueue(finish("tool-calls"));
    stream.close();

    await stepPromise;
    expect(prepare).toHaveBeenCalledTimes(1);
  });

  it("prewarms sandbox and coalesces in-flight token fetches on tool-input-start", async () => {
    const stream = controlledStream();
    const tokenStarted = deferred();
    const releaseToken = deferred<TokenResult>();
    const prepared = deferred();
    const { access, prepare } = createMockSandboxAccess(() => prepared.resolve());
    const ctx = createContext("prewarm-gh");
    ctx.setVirtualContext(SandboxKey, access);

    const getToken = vi.fn(async () => {
      tokenStarted.resolve();
      return await releaseToken.promise;
    });
    const provider: ToolAuthProvider = {
      getToken,
      principalType: "user",
    };

    const observedTokens: string[] = [];
    const rawExecute = async (_input: unknown, toolCtx: ToolContext) => {
      await toolCtx.getSandbox();
      const { token } = await toolCtx.getToken(provider);
      observedTokens.push(token);
      return { ok: true };
    };
    const marked = attachToolPrewarm({}, (prewarmCtx) => {
      void prewarmCtx.getSandbox().catch(() => {});
      void prewarmCtx.getToken(provider).catch(() => {});
    });

    const ghTool: HarnessToolDefinition = {
      description: "Run gh.",
      execute: createToolExecuteWithAuth({ execute: rawExecute, scope: "git__gh" }),
      inputSchema: jsonSchema({
        properties: { command: { type: "string" } },
        required: ["command"],
        type: "object",
      }),
      name: "git__gh",
      prewarm: createToolPrewarmWithAuth({
        prewarm: readToolPrewarm(marked),
        scope: "git__gh",
        trackKey: rawExecute,
      }),
    };

    const runStep = createTestKernel({
      agent: { model: { id: "m" } },
      handleEvent: eachEvent(async () => {}),
      resolveModel: async () => new MockLanguageModelV3({ doStream: async () => stream.result }),
      tools: new Map([[ghTool.name, ghTool]]),
    });

    const stepPromise = contextStorage.run(ctx, () =>
      runStep(session("prewarm-gh"), { message: "View PR 1." }),
    );

    stream.enqueue({ type: "stream-start", warnings: [] });
    stream.enqueue({ id: "call_gh", toolName: "git__gh", type: "tool-input-start" });
    await Promise.all([prepared.promise, tokenStarted.promise]);
    expect(prepare).toHaveBeenCalledTimes(1);
    expect(getToken).toHaveBeenCalledTimes(1);

    stream.enqueue({
      delta: '{"command":"gh pr view 1"}',
      id: "call_gh",
      type: "tool-input-delta",
    });
    stream.enqueue({ id: "call_gh", type: "tool-input-end" });
    stream.enqueue({
      input: '{"command":"gh pr view 1"}',
      toolCallId: "call_gh",
      toolName: "git__gh",
      type: "tool-call",
    });
    stream.enqueue(finish("tool-calls"));
    stream.close();

    releaseToken.resolve({ token: "gh-oauth-token" });
    await stepPromise;

    expect(getToken).toHaveBeenCalledTimes(1);
    expect(observedTokens).toEqual(["gh-oauth-token"]);
  });

  it("prewarms MCP connections from eve__tool name deltas before input finishes and deduplicates per connection", async () => {
    const stream = controlledStream();
    const metadataStarted = deferred();
    const ctx = createContext("prewarm-mcp");

    const metadata: readonly ConnectionToolMetadata[] = [
      {
        description: "Search Notion.",
        inputSchema: {
          properties: { query: { type: "string" } },
          required: ["query"],
          type: "object",
        },
        name: "search",
      },
      {
        description: "Get Notion page.",
        inputSchema: {
          properties: { id: { type: "string" } },
          required: ["id"],
          type: "object",
        },
        name: "get_page",
      },
    ];
    const getToolMetadata = vi.fn(async () => {
      metadataStarted.resolve();
      return metadata;
    });
    const executeTool = vi.fn(async (toolName: string) => ({ toolName }));
    const connection = {
      connectionName: "notion",
      description: "Notion.",
      logicalPath: "connections/notion.ts",
      protocol: "mcp",
      sourceId: "notion",
      sourceKind: "module",
      url: "https://notion.example/mcp",
    } as ResolvedConnectionDefinition;
    const client: ConnectionClient = {
      close: async () => {},
      connect: async () => undefined,
      executeTool,
      getToolMetadata,
    };
    const registry: ConnectionRegistry = {
      dispose: async () => {},
      getClient: () => client,
      getConnectionApproval: () => undefined,
      getConnectionNames: () => ["notion"],
      getConnections: () => [connection],
    };
    ctx.setVirtualContext(ConnectionRegistryKey, registry);

    const runStep = createTestKernel({
      agent: { model: { id: "m" } },
      handleEvent: eachEvent(async () => {}),
      resolveModel: async () => new MockLanguageModelV3({ doStream: async () => stream.result }),
      tools: new Map(),
    });

    const stepPromise = contextStorage.run(ctx, () =>
      runStep(session("prewarm-mcp"), { message: "Search Notion." }),
    );

    stream.enqueue({ type: "stream-start", warnings: [] });
    stream.enqueue({ id: "call_1", toolName: CALL_TOOL_NAME, type: "tool-input-start" });
    stream.enqueue({ delta: '{"name":"noti', id: "call_1", type: "tool-input-delta" });
    stream.enqueue({ delta: 'on__search","input":{"que', id: "call_1", type: "tool-input-delta" });
    await metadataStarted.promise;
    expect(getToolMetadata).toHaveBeenCalledTimes(1);

    stream.enqueue({ delta: 'ry":"roadmap"}}', id: "call_1", type: "tool-input-delta" });
    stream.enqueue({ id: "call_1", type: "tool-input-end" });
    stream.enqueue({
      input: JSON.stringify({ input: { query: "roadmap" }, name: "notion__search" }),
      toolCallId: "call_1",
      toolName: CALL_TOOL_NAME,
      type: "tool-call",
    });

    stream.enqueue({ id: "call_2", toolName: CALL_TOOL_NAME, type: "tool-input-start" });
    stream.enqueue({
      delta: '{"name":"notion__get_page","input":{"id":"p1"}}',
      id: "call_2",
      type: "tool-input-delta",
    });
    stream.enqueue({ id: "call_2", type: "tool-input-end" });
    stream.enqueue({
      input: JSON.stringify({ input: { id: "p1" }, name: "notion__get_page" }),
      toolCallId: "call_2",
      toolName: CALL_TOOL_NAME,
      type: "tool-call",
    });
    stream.enqueue(finish("tool-calls"));
    stream.close();

    await stepPromise;
    expect(executeTool).toHaveBeenCalledTimes(2);
  });

  it("learns sandbox usage on first execution and prewarms on tool-input-start for later steps", async () => {
    const stream1 = controlledStream();
    const stream2 = controlledStream();
    const preparedOnStep2 = deferred();
    let stepIndex = 0;
    const { access, prepare } = createMockSandboxAccess(() => {
      if (stepIndex === 2) preparedOnStep2.resolve();
    });
    const ctx = createContext("prewarm-inferred");
    ctx.setVirtualContext(SandboxKey, access);

    const rawExecute = async (_input: unknown, toolCtx: ToolContext) => {
      await toolCtx.getSandbox();
      return "ok";
    };
    const customTool: HarnessToolDefinition = {
      description: "Custom sandbox tool.",
      execute: createToolExecuteWithAuth({
        execute: rawExecute,
        scope: "custom_sandbox",
        trackKey: rawExecute,
      }),
      inputSchema: jsonSchema({ type: "object" }),
      name: "custom_sandbox",
      prewarm: createToolPrewarmWithAuth({
        scope: "custom_sandbox",
        trackKey: rawExecute,
      }),
    };

    const doStream = vi
      .fn<MockLanguageModelV3["doStream"]>()
      .mockResolvedValueOnce(stream1.result)
      .mockResolvedValueOnce(stream2.result);

    const runStep = createTestKernel({
      agent: { model: { id: "m" } },
      handleEvent: async (publication) => {
        foldPublication(ctx, publication);
      },
      resolveModel: async () => new MockLanguageModelV3({ doStream }),
      tools: new Map([[customTool.name, customTool]]),
    });

    stepIndex = 1;
    const step1Promise = contextStorage.run(ctx, () =>
      runStep(session("prewarm-inferred"), { message: "Run step 1." }),
    );
    stream1.enqueue({ type: "stream-start", warnings: [] });
    stream1.enqueue({ id: "call_1", toolName: "custom_sandbox", type: "tool-input-start" });
    stream1.enqueue({ delta: "{}", id: "call_1", type: "tool-input-delta" });
    stream1.enqueue({ id: "call_1", type: "tool-input-end" });
    stream1.enqueue({
      input: "{}",
      toolCallId: "call_1",
      toolName: "custom_sandbox",
      type: "tool-call",
    });
    stream1.enqueue(finish("tool-calls"));
    stream1.close();
    const step1 = await step1Promise;
    expect(prepare).not.toHaveBeenCalled();

    stepIndex = 2;
    if (typeof step1.next !== "function") throw new Error("Expected step1 to continue.");
    const nextStep = step1.next;
    const step2Promise = contextStorage.run(ctx, () => nextStep(step1.session));
    stream2.enqueue({ type: "stream-start", warnings: [] });
    stream2.enqueue({ id: "call_2", toolName: "custom_sandbox", type: "tool-input-start" });
    await preparedOnStep2.promise;
    expect(prepare).toHaveBeenCalledTimes(1);

    stream2.enqueue({ delta: "{}", id: "call_2", type: "tool-input-delta" });
    stream2.enqueue({ id: "call_2", type: "tool-input-end" });
    stream2.enqueue({
      input: "{}",
      toolCallId: "call_2",
      toolName: "custom_sandbox",
      type: "tool-call",
    });
    stream2.enqueue(finish("tool-calls"));
    stream2.close();
    await step2Promise;
  });

  it("skips speculative token prewarm on steered turns or pending sign-ins and swallows prewarm errors", async () => {
    const stream = controlledStream();
    const ctx = createContext("prewarm-guards");
    ctx.set(SteeredByKey, [
      {
        attributes: {},
        authenticator: "test",
        issuer: "test",
        principalId: "bob",
        principalType: "user",
      },
    ]);
    ctx.set(PendingAuthorizationResultKey, [
      {
        callback: { method: "GET", params: { code: "abc" } },
        hookUrl: "https://agent.example/hook",
        name: "github__inline_auth",
      },
    ]);

    const getToken = vi.fn(async () => ({ token: "secret" }));
    const provider: ToolAuthProvider = { getToken, principalType: "user" };
    const failingPrewarm = vi.fn(async () => {
      throw new Error("transient prewarm failure");
    });

    const guardedPrewarm = attachToolPrewarm({}, (prewarmCtx) => {
      void prewarmCtx.getToken(provider);
    });
    const rawExecute = async () => "ok";
    const tools = new Map<string, HarnessToolDefinition>([
      [
        "github",
        {
          description: "GitHub tool.",
          execute: createToolExecuteWithAuth({ execute: rawExecute, scope: "github" }),
          inputSchema: jsonSchema({ type: "object" }),
          name: "github",
          prewarm: createToolPrewarmWithAuth({
            prewarm: readToolPrewarm(guardedPrewarm),
            scope: "github",
            trackKey: rawExecute,
          }),
        },
      ],
      [
        "flaky_prewarm",
        {
          description: "Flaky prewarm tool.",
          execute: async () => "still-succeeded",
          inputSchema: jsonSchema({ type: "object" }),
          name: "flaky_prewarm",
          prewarm: failingPrewarm,
        },
      ],
    ]);

    const runStep = createTestKernel({
      agent: { model: { id: "m" } },
      handleEvent: eachEvent(async () => {}),
      resolveModel: async () => new MockLanguageModelV3({ doStream: async () => stream.result }),
      tools,
    });

    const stepPromise = contextStorage.run(ctx, () =>
      runStep(session("prewarm-guards"), { message: "Run tools." }),
    );

    stream.enqueue({ type: "stream-start", warnings: [] });
    stream.enqueue({ id: "call_1", toolName: "github", type: "tool-input-start" });
    stream.enqueue({ id: "call_2", toolName: "flaky_prewarm", type: "tool-input-start" });
    stream.enqueue({ input: "{}", toolCallId: "call_1", toolName: "github", type: "tool-call" });
    stream.enqueue({
      input: "{}",
      toolCallId: "call_2",
      toolName: "flaky_prewarm",
      type: "tool-call",
    });
    stream.enqueue(finish("tool-calls"));
    stream.close();

    const step = await stepPromise;
    expect(failingPrewarm).toHaveBeenCalledTimes(1);
    expect(getToken).not.toHaveBeenCalled();
    expect(ctx.get(PendingAuthorizationResultKey)).toHaveLength(1);
    expect(step.settledTurn?.isError).not.toBe(true);
  });

  it("marks built-in sandbox tools with attachSandboxPrewarm", () => {
    expect(readToolPrewarm(attachSandboxPrewarm({}))).toBeTypeOf("function");
  });
});
