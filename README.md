# MicroGPT Lab

A reading-first explanation of [Andrej Karpathy’s MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/), with working examples. The introduction explains next-token prediction, attention, gradients, and sampling before the interactive chapters. Those chapters use a real tiny GPT: tokenization, attention inspection, a small backpropagation graph, CPU training, and token-by-token generation.

## Run

Requires Node.js 20.19+ (or 22.12+).

```sh
npm install
npm run dev
```

Production:

```sh
npm run build
npm start
```

The production server listens on `0.0.0.0:3000`; set `PORT` to change it. It serves only the built `dist/` directory. No API keys, database, Python runtime, or GPU are required. `npm test` checks the actual gradients and model behavior. No pre-commit hooks are configured.

## What is real?

- `src/engine.js` is a JavaScript scalar-autograd port of the original: token/position embeddings, RMSNorm, multi-head causal attention, residuals, ReLU MLP, cross-entropy, Adam, and autoregressive sampling. No ML library or pre-recorded training animation.
- Training/inference run on **the visitor’s CPU**, in `src/worker.js`, keeping the UI responsive. Custom text is not sent to a server. There is no service worker (Devin Apps do not support them).
- The bundled 4,192-parameter starter was actually trained in this session’s CPU sandbox for 1,000 steps in about 19.7 seconds. `public/starter.json` includes provenance, weights, optimizer state, RNG state, dataset, and the real loss history. The chart shows a 20-step moving average of document training loss, not validation performance.
- `public/names.txt` contains the original 32,033-name corpus from the pinned makemore revision `988aa59`. Each non-empty line is a document. Documents longer than the context window are truncated during training, as in the original.
- You can train on the full names corpus or your own newline-delimited text, change the model shape, train/pause/step, inspect actual attention and probabilities, adjust temperature, and import/export checkpoints.
- Changes to dataset and architecture apply only when resetting. Model changes are **not autosaved**; export before closing/reloading.
- JavaScript uses a seeded xorshift PRNG, not Python’s RNG. The architecture/algorithm are faithful; exact losses and samples are not expected to match the article. The port uses a forward-ordered autograd tape instead of dynamically topologically sorting each training graph.
- This is a tiny document generator, not a chatbot. The default context is 16 characters/tokens. It has no factual knowledge or instruction-following ability.

## CPU / GPU

**0 GB VRAM is required.** The original dependency-free Python also uses CPU. A normal laptop CPU can run it; timing varies by implementation, CPU, and document length. Float32 storage for 4,192 weights alone is about 16.4 KiB, but scalar graph objects, gradients, optimizer buffers, and runtime use considerably more system RAM.

Download the unmodified 200-line original at `/microgpt.py`, or visit [the original source](https://karpathy.ai/microgpt.html). `python3 microgpt.py` runs it and downloads the names corpus if `input.txt` is absent.

## Reproduce the starter

```sh
npm run train -- 1000
```

This intentionally overwrites `public/starter.json` with a new checkpoint. The training script uses CPU and prints measured timing and samples. The bundled starter makes the website immediately usable without waiting for a new training run.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/engine.js` | Scalar autodiff and real GPT |
| `src/worker.js` | Background training/inference protocol |
| `src/main.jsx` | Introduction and six explanatory chapters with working examples |
| `src/styles.css` | Responsive editorial layout and semantic design tokens |
| `src/engine.test.js` | Numerical gradients, attention, training, checkpoint tests |
| `scripts/serve.mjs` | Dependency-free production HTTP server |
| `scripts/train.mjs` | Reproducible starter training |
| `vendor/devin-ds-kit.tgz` | Self-contained Devin UI components |

The App is deployed from this session’s production server. It wakes on visits while the session is available; archiving/ending the managing session takes it offline until restored or redeployed. It is not a permanent external cloud deployment.

## Credits

MicroGPT and its educational framing are by Andrej Karpathy. This is an independent interactive companion, not an official Karpathy project. See `THIRD_PARTY.md` for source and dependency notices.
