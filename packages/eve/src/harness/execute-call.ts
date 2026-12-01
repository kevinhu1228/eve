import type { ModelMessage, TextStreamPart, ToolSet } from "ai";

import type { HarnessStepResult } from "#harness/step-hooks.js";
import type { CallResolver, ResolvedCall, ToolCallLike } from "#harness/types.js";
import { CALL_TOOL_NAME, SKILL_TOOL_NAME } from "#protocol/catalog-tools.js";
import type { ToolExecuteOptions } from "#tools/definition.js";

export function historyCallNames(messages: readonly ModelMessage[]): ReadonlyMap<string, string> {
  const names = new Map<string, string>();
  for (const message of messages) {
    if (message.role !== "assistant" || !Array.isArray(message.content)) continue;
    for (const part of message.content) {
      if (part.type === "tool-call") names.set(part.toolCallId, part.toolName);
    }
  }
  return names;
}

export function runEntryCall(
  resolved: ResolvedCall<ToolCallLike>,
  options: ToolExecuteOptions,
): unknown {
  const { call, definition } = resolved;
  if (definition.execute === undefined) throw new Error(`"${call.toolName}" cannot run.`);
  return definition.execute(call.input, options);
}

type StepFields = { readonly [K in keyof Required<HarnessStepResult>]: HarnessStepResult[K] };

export function toEntryStep<T extends ModelMessage>(
  step: HarnessStepResult,
  responseMessages: readonly T[],
  resolve: CallResolver,
): readonly [HarnessStepResult, T[]] {
  const entryStep: StepFields = {
    approvalRequests: step.approvalRequests,
    policyApprovals: step.policyApprovals,
    promotedTasks: step.promotedTasks,
    callId: step.callId,
    content: (step.content ?? []).map((part) => toEntryPart(part, resolve)),
    finishReason: step.finishReason,
    invalidInputToolCallIds: step.invalidInputToolCallIds,
    providerMetadata: step.providerMetadata,
    response: step.response,
    signIns: step.signIns,
    text: step.text,
    toolCalls: (step.toolCalls ?? []).map((toolCall) => entryCallOf(toolCall, resolve)),
    toolResults: (step.toolResults ?? []).map((toolResult) => entryCallOf(toolResult, resolve)),
    usage: step.usage,
  };
  return [entryStep, [...responseMessages]];
}

const MAX_PREWARM_INPUT_BUFFER_CHARS = 512;

export function extractTopLevelStringField(
  jsonPrefix: string,
  fieldName: string,
): string | undefined {
  let depth = 0;
  let i = 0;
  let expectKey = false;
  let awaitingColon = false;
  let awaitingTargetValue = false;

  const readString = (
    start: number,
  ): { readonly end: number; readonly value: string } | undefined => {
    let j = start + 1;
    while (j < jsonPrefix.length) {
      const ch = jsonPrefix[j]!;
      if (ch === "\\") {
        j += 2;
        continue;
      }
      if (ch === '"') {
        try {
          const parsed: unknown = JSON.parse(jsonPrefix.slice(start, j + 1));
          return typeof parsed === "string" ? { end: j + 1, value: parsed } : undefined;
        } catch {
          return undefined;
        }
      }
      j += 1;
    }
    return undefined;
  };

  while (i < jsonPrefix.length) {
    const ch = jsonPrefix[i]!;
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
      i += 1;
      continue;
    }
    if (ch === '"') {
      const str = readString(i);
      if (str === undefined) return undefined;
      if (depth === 1) {
        if (expectKey) {
          expectKey = false;
          awaitingColon = true;
          awaitingTargetValue = str.value === fieldName;
        } else if (awaitingTargetValue) {
          return str.value;
        }
      }
      i = str.end;
      continue;
    }
    if (ch === "{") {
      depth += 1;
      if (depth === 1) expectKey = true;
      else awaitingTargetValue = false;
      i += 1;
      continue;
    }
    if (ch === "}") {
      depth -= 1;
      if (depth <= 0) return undefined;
      awaitingColon = false;
      awaitingTargetValue = false;
      i += 1;
      continue;
    }
    if (ch === "[") {
      depth += 1;
      awaitingTargetValue = false;
      i += 1;
      continue;
    }
    if (ch === "]") {
      depth -= 1;
      i += 1;
      continue;
    }
    if (depth === 1) {
      if (ch === ":" && awaitingColon) {
        awaitingColon = false;
      } else if (ch === ",") {
        expectKey = true;
        awaitingColon = false;
        awaitingTargetValue = false;
      } else if (awaitingTargetValue) {
        awaitingTargetValue = false;
      }
    }
    i += 1;
  }
  return undefined;
}

export async function* toEntryStream(
  stream: AsyncIterable<TextStreamPart<ToolSet>>,
  resolve: CallResolver,
  onToolInputTarget?: (toolName: string) => void,
): AsyncIterable<TextStreamPart<ToolSet>> {
  const executeInputs = new Set<string>();
  const catalogInputBuffers = new Map<string, string>();
  for await (const part of stream) {
    if (part.type === "tool-input-start") {
      if (part.toolName === CALL_TOOL_NAME || part.toolName === SKILL_TOOL_NAME) {
        executeInputs.add(part.id);
        if (part.toolName === CALL_TOOL_NAME && onToolInputTarget !== undefined) {
          catalogInputBuffers.set(part.id, "");
        }
        continue;
      }
      if (part.providerExecuted !== true) {
        onToolInputTarget?.(part.toolName);
      }
    }
    if (part.type === "tool-input-delta" && executeInputs.has(part.id)) {
      const existing = catalogInputBuffers.get(part.id);
      if (existing !== undefined && existing.length < MAX_PREWARM_INPUT_BUFFER_CHARS) {
        const next =
          existing + part.delta.slice(0, MAX_PREWARM_INPUT_BUFFER_CHARS - existing.length);
        const targetName = extractTopLevelStringField(next, "name");
        if (targetName !== undefined) {
          catalogInputBuffers.delete(part.id);
          onToolInputTarget?.(targetName);
        } else {
          catalogInputBuffers.set(part.id, next);
        }
      }
      continue;
    }
    if (part.type === "tool-input-end" && executeInputs.delete(part.id)) {
      catalogInputBuffers.delete(part.id);
      continue;
    }
    if (part.type === "tool-call") {
      catalogInputBuffers.delete(part.toolCallId);
    }
    yield toEntryPart(part, resolve);
  }
}

function entryCallOf<T extends ToolCallLike>(toolCall: T, resolve: CallResolver): T {
  return resolve(toolCall)?.call ?? toolCall;
}

function toEntryPart<P extends { readonly type: string }>(part: P, resolve: CallResolver): P {
  switch (part.type) {
    case "tool-call":
    case "tool-result":
    case "tool-error":
      return entryCallOf(part as P & ToolCallLike, resolve);
    case "tool-approval-request": {
      const request = part as P & { readonly toolCall?: ToolCallLike };
      if (request.toolCall === undefined) return part;
      return { ...request, toolCall: entryCallOf(request.toolCall, resolve) };
    }
    default:
      return part;
  }
}
