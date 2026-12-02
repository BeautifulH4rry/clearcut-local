# ClearCut Local

**Try it: https://clearcut-local.pages.dev/** — free, no sign-up.

![ClearCut Local](public/og.png)

Loop around an object with your mouse — local AI does the rest.

- **Keep** — keeps only the object you circled, everything else becomes transparent.
- **Erase** — removes the object you circled and fills the hole with matching background.

Everything runs in your browser (WebAssembly). Images are never uploaded.
The only network traffic besides the app itself is an anonymous, cookie-free page-view beacon
(Cloudflare Web Analytics).

## Development

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # static site in dist/
```

AI models live in `public/models/` (split into ≤20 MiB parts for Cloudflare Pages).
To download them again: `node scripts/fetch-models.mjs`.

## Deploy (Cloudflare Pages)

Every push to `main` is built and deployed by GitHub Actions (`.github/workflows/deploy.yml`).
It needs the repository secret `CLOUDFLARE_API_TOKEN` (permission: Account → Cloudflare Pages → Edit)
and the repository variable `CLOUDFLARE_ACCOUNT_ID`.

Manual deploy: `npm run build && npx wrangler pages deploy dist --project-name clearcut-local --branch main`

`public/_headers` sets the cross-origin isolation headers needed for multi-threaded WASM.

## Credits

- [SAM 2.1 hiera-tiny](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX) — Meta, Apache-2.0 (object segmentation)
- [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) — Picsart AI Research, MIT (inpainting)
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) — Microsoft, MIT

## License

MIT (app code). The AI models keep their own licenses listed above.
