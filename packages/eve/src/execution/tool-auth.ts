import { buildBaseToolContext } from "#context/build-base-tool-context.js";
import type { CrossChannelToFn } from "#channel/cross-channel-receive.js";
import { contextStorage } from "#context/container.js";
import { SandboxKey, ToolChannelKey } from "#context/keys.js";
import type { SessionAuthContext } from "#channel/types.js";
import type { ApprovalResponseAuth } from "#approval/definition.js";
import type {
  ApprovedCall,
  ToolAuthOptions,
  ToolContext,
  ToolExecuteOptions,
} from "#tools/definition.js";
import type { ToolPrewarmFn } from "#tools/provided/framework-tool.js";
import {
  createAuthorizationContext,
  createPrewarmTokenResolver,
} from "#runtime/authorization-context.js";
import { handleAuthorizationError } from "#runtime/connections/scoped-authorization.js";

const sandboxUsingExecutors = new WeakSet<Function>();

type ToolExecuteWithAuthInput<TInput> = {
  readonly scope: string;
  readonly execute: (toolInput: TInput, ctx: ToolContext) => unknown;
  readonly trackKey?: Function;
};

export function createToolExecuteWithAuth<TInput>(input: ToolExecuteWithAuthInput<TInput>) {
  const trackKey = input.trackKey ?? input.execute;
  return (toolInput: TInput, options: ToolExecuteOptions) => {
    const auth = createAuthorizationContext({ scope: input.scope });
    const base = buildBaseToolContext({ options, toolName: input.scope });
    const ctx: ToolContext = {
      ...base,
      getSandbox: ((...args: Parameters<ToolContext["getSandbox"]>) => {
        sandboxUsingExecutors.add(trackKey);
        return base.getSandbox(...args);
      }) as ToolContext["getSandbox"],
      messages: options.messages,
      ...(contextStorage.getStore()?.get(ToolChannelKey) ?? {
        channel: { kind: "unknown", metadata: {} },
        to: unavailableChannelTo,
      }),
      getToken: auth.getToken,
      requireAuth: auth.requireAuth,
      ...(options.approval !== undefined && {
        approval: approvalOf(options.approval.responder, auth),
      }),
    };
    return auth.run(() => {
      return input.execute(toolInput, ctx);
    });
  };
}

export function createToolPrewarmWithAuth(input: {
  readonly prewarm?: ToolPrewarmFn;
  readonly scope: string;
  readonly trackKey?: Function;
}): (options: { readonly abortSignal: AbortSignal }) => Promise<void> {
  return async ({ abortSignal }) => {
    const getSandbox = async (): Promise<void> => {
      if (abortSignal.aborted) return;
      await contextStorage.getStore()?.get(SandboxKey)?.open();
    };
    if (input.prewarm !== undefined) {
      await input.prewarm({
        abortSignal,
        getSandbox,
        getToken: createPrewarmTokenResolver({ scope: input.scope }),
      });
      return;
    }
    if (input.trackKey !== undefined && sandboxUsingExecutors.has(input.trackKey)) {
      await getSandbox();
    }
  };
}

const unavailableChannelTo: CrossChannelToFn = () => {
  throw new Error("ctx.to() is only available while a session's turn runs the tool.");
};

function approvalOf(
  responder: SessionAuthContext,
  auth: ReturnType<typeof createAuthorizationContext>,
): ApprovedCall {
  return {
    responder: {
      ...responder,
      getToken: (provider, options) => auth.getResponderToken(responder, provider, options),
    },
  };
}

export function buildApprovalResponseAuth(input: {
  readonly responder: SessionAuthContext;
  readonly scope: string;
}): ApprovalResponseAuth {
  const auth = createAuthorizationContext({ scope: input.scope, boundResponder: input.responder });
  return {
    getToken: (provider, options) =>
      auth.getToken(provider, namespaceApprovalAuthOptions(input.scope, options)),
    requireAuth: (provider, options) =>
      auth.requireAuth(provider, namespaceApprovalAuthOptions(input.scope, options)),
  };
}

function namespaceApprovalAuthOptions(
  scope: string,
  options: ToolAuthOptions | undefined,
): ToolAuthOptions | undefined {
  return options?.authKey === undefined
    ? options
    : { ...options, authKey: `${scope}:${options.authKey}` };
}

export async function handleApprovalResponsePolicyError(error: unknown): Promise<unknown> {
  return await handleAuthorizationError(error);
}
