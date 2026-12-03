---
"eve": patch
---

Sessions no longer end permanently when a model provider rejects an image, such as Anthropic's 3000-pixel limit on requests with more than 20 images. eve retries the step with oversized images as sandbox paths, omits the rest if the provider still rejects them, tells the model, and remembers the learned pixel limit for that model.
