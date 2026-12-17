# Pass Rush in a Phone Booth

For Vercel, keep the repository root (`./`) as the Root Directory. The root vercel.json builds web/dist with access to the shared fonts in assets/fonts.

Cloudflare Pages settings

- Root Directory: `web`
- Build Command: `npm run build`
- Output Directory: `dist`

For GitHub Pages, publish the contents of `web/dist` with a Pages artifact workflow. Relative asset URLs support project sites and custom domains.

Run `npm install` and `npm run dev` for local development. Run `npm run sync-data` whenever the repository's research bundle changes.
