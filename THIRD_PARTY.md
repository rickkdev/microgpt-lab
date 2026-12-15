# Third-party sources and notices

## MicroGPT

The original algorithm, 200-line Python program, and educational concepts are by **Andrej Karpathy**:

- Essay: https://karpathy.github.io/2026/02/12/microgpt/
- Source: https://karpathy.ai/microgpt.html
- Gist linked by the author: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95

`public/microgpt.py` is the unmodified Python source extracted from the author's source page on December 15, 2026. `src/engine.js` is an attributed JavaScript port. The original source retains its author's attribution. No separate license for the standalone MicroGPT snippet was asserted or verified here; the MIT notice below applies to the makemore corpus/source repository, not a claim about all linked projects.

This website is an independent learning companion; it is not affiliated with or endorsed by Andrej Karpathy. Guide text is newly written, with short attributed algorithm snippets and pseudocode, not a verbatim republication of the essay.

## Names corpus (makemore)

`public/names.txt` is bundled from:
https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt

License: https://github.com/karpathy/makemore/blob/master/LICENSE

MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## UI and runtime

- React / React DOM: MIT (notices in their npm packages).
- Lucide React icons: ISC (notice in its npm package).
- Vite: MIT (notice in its npm package).
- `@devin/ds-kit`: supplied by the Devin environment and bundled in `vendor/` for reproducible installs; its package metadata/notices are retained in the archive.
