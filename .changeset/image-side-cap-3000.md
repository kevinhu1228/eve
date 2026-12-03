---
"eve": patch
---

Recover automatically when a model provider rejects oversized or invalid images in a request instead of terminating the session.

When a provider rejects an image-bearing request (for example Anthropic's 3000-pixel per-side limit on requests with more than 20 images, oversized `toolOutputPart.fileUrl` images, or image-count limits), eve retries the step with reduced inline images: sandbox-staged images over the reported pixel limit fall back to their `Attached file <path>` label while smaller images stay inlined, and unverified or remaining images degrade to text notes if the rejection persists. The learned per-model pixel cap is cached on the session for subsequent steps, keeping the global 8000-pixel inline cap intact for providers and sessions that do not hit the limit.
