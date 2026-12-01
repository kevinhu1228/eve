import { describe, expect, it, vi } from "vitest";

import { ContextContainer, contextStorage } from "#context/container.js";
import { AuthKey } from "#context/keys.js";
import {
  evictScopedToken,
  resolveAuthorizationCallbackUrl,
  resolveScopedToken,
  stampChallengeDisplayName,
} from "#runtime/connections/scoped-authorization.js";
import type { AuthorizationDefinition, TokenResult } from "#shared/connection-types.js";

function interactiveAuth(
  input: { displayName?: string; connector?: string } = {},
): AuthorizationDefinition {
  const auth: AuthorizationDefinition = {
    principalType: "user",
    async getToken(): Promise<TokenResult> {
      return { token: "tok" };
    },
    async startAuthorization() {
      return { challenge: { url: "https://idp.example/auth" } };
    },
    async completeAuthorization(): Promise<TokenResult> {
      return { token: "fresh" };
    },
  };
  if (input.displayName === undefined && input.connector === undefined) return auth;
  const overrides: {
    displayName?: AuthorizationDefinition["displayName"];
    vercelConnect?: NonNullable<AuthorizationDefinition["vercelConnect"]>;
  } = {};
  if (input.connector !== undefined) {
    overrides.vercelConnect = { connector: input.connector };
  }
  if (input.displayName !== undefined) {
    overrides.displayName = input.displayName;
  }
  return { ...auth, ...overrides };
}

describe("stampChallengeDisplayName", () => {
  it("prefers the definition-level displayName over the strategy's", () => {
    const challenge = { displayName: "Strategy Default", url: "https://idp.example/auth" };

    expect(
      stampChallengeDisplayName(challenge, interactiveAuth({ displayName: "Salesforce" })),
    ).toEqual({
      displayName: "Salesforce",
      url: "https://idp.example/auth",
    });
  });

  it("keeps the strategy-stamped displayName when the definition has none", () => {
    const challenge = { displayName: "Salesforce", url: "https://idp.example/auth" };

    expect(stampChallengeDisplayName(challenge, interactiveAuth())).toBe(challenge);
  });

  it("returns the same challenge object when nothing resolves", () => {
    const challenge = { url: "https://idp.example/auth" };

    expect(stampChallengeDisplayName(challenge, interactiveAuth())).toBe(challenge);
  });
});

describe("resolveAuthorizationCallbackUrl", () => {
  it.each([
    [
      "http://127.0.0.1:2000/eve/v1/connections/notion/callback/wrun_123%3Aauth",
      "http://localhost:2000/eve/v1/connections/notion/callback/wrun_123%3Aauth",
    ],
    [
      "http://[::1]:2000/eve/v1/connections/notion/callback/wrun_123%3Aauth",
      "http://localhost:2000/eve/v1/connections/notion/callback/wrun_123%3Aauth",
    ],
  ])("uses localhost for a Vercel Connect callback at %s", (callbackUrl, expectedUrl) => {
    expect(
      resolveAuthorizationCallbackUrl({
        authorization: interactiveAuth({ connector: "mcp.notion.com/notion" }),
        callbackUrl,
      }),
    ).toBe(expectedUrl);
  });

  it("preserves a custom authorization callback URL", () => {
    const callbackUrl = "http://127.0.0.1:2000/callback";

    expect(resolveAuthorizationCallbackUrl({ authorization: interactiveAuth(), callbackUrl })).toBe(
      callbackUrl,
    );
  });

  it("preserves an HTTPS Vercel Connect callback URL", () => {
    const callbackUrl = "https://agent.example.com/callback";

    expect(
      resolveAuthorizationCallbackUrl({
        authorization: interactiveAuth({ connector: "mcp.notion.com/notion" }),
        callbackUrl,
      }),
    ).toBe(callbackUrl);
  });
});

describe("resolveScopedToken single-flight", () => {
  it("coalesces concurrent in-flight token fetches in the same context and clears on eviction", async () => {
    let releaseFirst!: (result: TokenResult) => void;
    const first = new Promise<TokenResult>((resolve) => {
      releaseFirst = resolve;
    });
    const getToken = vi
      .fn<AuthorizationDefinition["getToken"]>()
      .mockReturnValueOnce(first)
      .mockResolvedValueOnce({ token: "second" });

    const ctx = new ContextContainer();
    ctx.set(AuthKey, {
      attributes: {},
      authenticator: "test",
      issuer: "test",
      principalId: "user-1",
      principalType: "user",
    });

    const scoped = {
      authorization: { getToken, principalType: "user" as const },
      connection: { url: "https://api.example" },
      scope: "github",
    };

    await contextStorage.run(ctx, async () => {
      const p1 = resolveScopedToken(scoped);
      const p2 = resolveScopedToken(scoped);
      releaseFirst({ token: "first" });
      await expect(Promise.all([p1, p2])).resolves.toEqual([
        { token: "first" },
        { token: "first" },
      ]);
      expect(getToken).toHaveBeenCalledTimes(1);

      await evictScopedToken(scoped);
      await expect(resolveScopedToken(scoped)).resolves.toEqual({ token: "second" });
      expect(getToken).toHaveBeenCalledTimes(2);
    });
  });

  it("does not re-cache an in-flight token that was evicted before resolving, and retries after failure", async () => {
    let releaseStale!: (result: TokenResult) => void;
    const stale = new Promise<TokenResult>((resolve) => {
      releaseStale = resolve;
    });
    let rejectFailed!: (error: Error) => void;
    const failed = new Promise<TokenResult>((_resolve, reject) => {
      rejectFailed = reject;
    });
    const getToken = vi
      .fn<AuthorizationDefinition["getToken"]>()
      .mockReturnValueOnce(stale)
      .mockReturnValueOnce(failed)
      .mockResolvedValueOnce({ token: "fresh" });

    const ctx = new ContextContainer();
    ctx.set(AuthKey, {
      attributes: {},
      authenticator: "test",
      issuer: "test",
      principalId: "user-2",
      principalType: "user",
    });

    const scoped = {
      authorization: { getToken, principalType: "user" as const },
      connection: { url: "https://api.example" },
      scope: "github",
    };

    await contextStorage.run(ctx, async () => {
      const stalePromise = resolveScopedToken(scoped);
      await evictScopedToken(scoped);
      releaseStale({ token: "stale" });
      await expect(stalePromise).resolves.toEqual({ token: "stale" });

      const joined1 = resolveScopedToken(scoped);
      const joined2 = resolveScopedToken(scoped);
      rejectFailed(new Error("transient OAuth error"));
      await expect(joined1).rejects.toThrow("transient OAuth error");
      await expect(joined2).rejects.toThrow("transient OAuth error");

      await expect(resolveScopedToken(scoped)).resolves.toEqual({ token: "fresh" });
      expect(getToken).toHaveBeenCalledTimes(3);
    });
  });
});
