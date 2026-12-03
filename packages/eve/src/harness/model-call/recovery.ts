import { createLogger } from "#internal/logging.js";
import type { ImageHydrationOptions } from "#harness/attachment-staging.js";
import { INLINE_IMAGE_MAX_SIDE_PX } from "#internal/attachments/sandbox-refs.js";
import {
  EmptyModelResponseError,
  extractImageRejection,
  extractMaxOutputTokensRejection,
  extractUnsupportedProviderToolTypes,
  isNoOutputGeneratedError,
} from "#harness/model-call/errors.js";
import type { HarnessStepResult } from "#harness/step-hooks.js";
import { resolveAssistantStepText } from "#harness/messages.js";
import { resolveFrameworkToolFromUpstreamType } from "#harness/provider-tools.js";

import type { ModelCallOptions } from "./call.js";

const log = createLogger("harness.tool-loop");

const MAX_EMPTY_RESPONSE_RETRIES = 3;
export const DEFAULT_MAX_OUTPUT_TOKENS = 32_768;
const MIN_MAX_OUTPUT_TOKENS = 4_096;
const OUTPUT_WINDOW_HEADROOM_TOKENS = 4_096;

const REJECTED_IMAGE_NOTE =
  "The model provider rejected an image, so some images were replaced by their sandbox paths or omitted. Continue without viewing them, or resize or convert a sandbox copy if needed.";

export function resolveMaxOutputTokens(
  contextWindowTokens: number | undefined,
  estimatedInputTokens: number,
  override: number | null | undefined,
  defaultTarget = DEFAULT_MAX_OUTPUT_TOKENS,
): number | undefined {
  if (override === null) return undefined;
  const target = override === undefined ? defaultTarget : Math.min(override, defaultTarget);
  if (contextWindowTokens === undefined || contextWindowTokens <= 0) {
    return target;
  }
  const windowCap = Math.max(MIN_MAX_OUTPUT_TOKENS, Math.floor(contextWindowTokens / 4));
  const available = contextWindowTokens - estimatedInputTokens;
  if (available <= 0) {
    return Math.max(1, Math.min(target, MIN_MAX_OUTPUT_TOKENS, contextWindowTokens));
  }
  const preferred = available - OUTPUT_WINDOW_HEADROOM_TOKENS;
  const headroomCap =
    preferred >= MIN_MAX_OUTPUT_TOKENS ? preferred : Math.min(MIN_MAX_OUTPUT_TOKENS, available);
  return Math.max(1, Math.min(target, windowCap, headroomCap, contextWindowTokens));
}

export function nextMaxOutputTokensOverride(
  error: unknown,
  currentOverride: number | null | undefined,
  attemptedMaxOutputTokens: number | undefined,
): { readonly next: number | null; readonly maxAllowed?: number } | undefined {
  if (currentOverride === null) return undefined;
  const rejection = extractMaxOutputTokensRejection(error);
  if (rejection === undefined) return undefined;
  const { maxAllowed } = rejection;
  const next =
    maxAllowed !== undefined &&
    (attemptedMaxOutputTokens === undefined || maxAllowed < attemptedMaxOutputTokens) &&
    maxAllowed !== currentOverride
      ? maxAllowed
      : null;
  return {
    next,
    ...(maxAllowed !== undefined && { maxAllowed }),
  };
}

export function nextImageFallback(
  error: unknown,
  current: ImageHydrationOptions | undefined,
): ImageHydrationOptions | undefined {
  if (current?.omitImages === "all") return undefined;
  const rejection = extractImageRejection(error);
  if (rejection === undefined) return undefined;
  if (rejection.kind === "too-many") {
    return { ...current, omitImages: "all" };
  }
  if (rejection.kind === "dimensions" && rejection.maxSidePx !== undefined) {
    const currentCap = current?.maxImageSidePx ?? INLINE_IMAGE_MAX_SIDE_PX;
    if (rejection.maxSidePx < currentCap) {
      return { ...current, maxImageSidePx: rejection.maxSidePx };
    }
  }
  if (current?.omitImages === undefined) {
    return { ...current, omitImages: "unverified" };
  }
  return { ...current, omitImages: "all" };
}

export function recoverModelCall(
  error: unknown,
  options: ModelCallOptions,
  diagnostics: {
    readonly attemptedMaxOutputTokens?: number;
    readonly sessionId: string;
    readonly turnId: string;
  },
): ModelCallOptions | undefined {
  if (options.retryReason === undefined) {
    const unsupportedTypes = extractUnsupportedProviderToolTypes(error);
    const newlyDisabled = [
      ...new Set(
        unsupportedTypes.flatMap((type) => resolveFrameworkToolFromUpstreamType(type) ?? []),
      ),
    ].filter((name) => !options.disabledProviderTools?.has(name));
    if (newlyDisabled.length > 0) {
      const disabled = [...new Set([...(options.disabledProviderTools ?? []), ...newlyDisabled])];
      log.warn("disabling unsupported provider tool(s); retrying step once", {
        ...diagnostics,
        disabled,
        upstreamTypes: unsupportedTypes,
      });
      return {
        ...options,
        disabledProviderTools: new Set(disabled),
        extraSystemNote: options.extraSystemNote?.includes(REJECTED_IMAGE_NOTE)
          ? appendNote(buildDisabledToolNote(disabled), REJECTED_IMAGE_NOTE)
          : buildDisabledToolNote(disabled),
      };
    }
  }
  const maxOutputAdjustment = nextMaxOutputTokensOverride(
    error,
    options.maxOutputTokensOverride,
    diagnostics.attemptedMaxOutputTokens,
  );
  if (maxOutputAdjustment !== undefined) {
    log.warn("provider rejected maxOutputTokens; retrying step with adjusted cap", {
      ...diagnostics,
      maxAllowed: maxOutputAdjustment.next,
    });
    return {
      ...options,
      maxOutputTokensOverride: maxOutputAdjustment.next,
    };
  }
  const imageFallback = nextImageFallback(error, options.imageFallback);
  if (imageFallback !== undefined) {
    log.warn("provider rejected image input; retrying step with reduced inline images", {
      ...diagnostics,
      ...imageFallback,
    });
    return {
      ...options,
      extraSystemNote: options.extraSystemNote?.includes(REJECTED_IMAGE_NOTE)
        ? options.extraSystemNote
        : appendNote(options.extraSystemNote, REJECTED_IMAGE_NOTE),
      imageFallback,
    };
  }
  if (!(error instanceof EmptyModelResponseError)) return undefined;
  const attempts = options.emptyResponseAttempts ?? 0;
  if (attempts >= MAX_EMPTY_RESPONSE_RETRIES) return undefined;
  log.warn("empty model response; reissuing the model call", {
    ...diagnostics,
    attempt: attempts + 1,
    finishReason: error.finishReason,
  });
  return {
    ...options,
    emptyResponseAttempts: attempts + 1,
    ...(error.finishReason === "length" && { reasoningOverride: "low" as const }),
    retryReason: "empty-response",
    trailingUserNote: buildEmptyResponseNudge(error),
  };
}

function appendNote(base: string | undefined, note: string): string {
  return base === undefined ? note : `${base}\n\n${note}`;
}

function buildDisabledToolNote(toolNames: readonly string[]): string {
  const list = toolNames.join(", ");
  const noun = toolNames.length === 1 ? "tool is" : "tools are";
  return (
    `The following ${noun} not available with the current model and ` +
    `has been removed: ${list}. Proceed using the remaining tools or your ` +
    `training knowledge.`
  );
}

function buildEmptyResponseNudge(error: EmptyModelResponseError): string {
  const tail = error.reasoningTail?.trim();
  if (error.finishReason === "length" && tail) {
    return (
      "Your previous step hit the output length limit while reasoning before emitting a tool call or reply. " +
      "Where your reasoning left off:\n" +
      `${tail}\n` +
      "Take your next concrete tool call or give your final answer immediately without repeating your earlier analysis. " +
      "Do not repeat writes or other side effects that already completed. Do not mention this notice."
    );
  }
  if (tail) {
    return (
      "Your previous reply had reasoning but no message and no tool call, so nothing was delivered. " +
      "Where your reasoning left off:\n" +
      `${tail}\n` +
      "Act on it now with a tool call or final answer. " +
      "Do not repeat writes or other side effects that already completed. Do not mention this notice."
    );
  }
  return EMPTY_RESPONSE_NUDGE;
}

export function isEmptyModelResponse(step: HarnessStepResult): boolean {
  return (
    step.toolCalls.length === 0 &&
    step.toolResults.length === 0 &&
    resolveAssistantStepText(step.response.messages, step.text) === null
  );
}

export function rethrowNoOutputAsEmptyResponse(error: unknown): never {
  if (isNoOutputGeneratedError(error)) {
    throw new EmptyModelResponseError({ cause: error });
  }
  throw error;
}

const EMPTY_RESPONSE_NUDGE =
  "Your previous reply was empty and was not delivered. Continue the current user request. Reuse completed results when they satisfy the request. If existing results are stale or insufficient, use the appropriate read tools to get fresh results. Do not repeat writes or other side effects that already completed. Do not mention this notice.";
