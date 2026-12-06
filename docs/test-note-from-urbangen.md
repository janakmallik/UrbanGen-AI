---
title: "test-note-from-urbangen: Six episodes of evaluation bugs, and how external references caught every one: Lessons from UrbanGen-AI"
date: 2025-11-02
summary: "test-note-from-urbangen: Six episodes of evaluation bugs, and how external references caught every one. Six episodes of evaluation bugs, and how external references caught every one. Six episodes of evaluation bugs, and how external references caught every one."
author: Janak Mallik
state: publish
---

# Lessons from UrbanGen-AI 11

Content goes here. Copy from your existing `docs/lessons.md` if you want, or write a shorter version.

Six episodes of evaluation bugs, and how external references caught every one. Every audit correction in this project came from asking "does this number reproduce something we already know?" or "does this API actually exist?"

## Lessons from UrbanGen-AI 12
The common failure mode across all six was plausible-looking numbers that nobody verified against an external ground truth. A classifier trained on sharp images was not a valid evaluator for blurry generated content. A robustness report evaluated a checkpoint on a different input distribution than its training pipeline. A label-noise detector flagged a third of everything — which meant it was measuring difficulty, not noise.

### Lessons from UrbanGen-AI 13
For the full postmortem with code references and outputs, see [docs/lessons.md](https://github.com/janakmallik/UrbanGen-AI/blob/main/docs/lessons.md).
