---
"eve": patch
---

Start auto-approved inline tool calls eagerly as each `tool-call` arrives in the model stream instead of waiting for stream completion.

Tools that require human approval, are denied by policy, declare `endsTurn`, promote to background tasks, or run as workflow tools continue to wait for stream completion. When a model attempt fails mid-stream after an eager tool has already started, eve waits for the in-flight call to settle and commits its call and result into history so retries do not repeat the side effect.
