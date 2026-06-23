# Personal site — Wong Chi Fong (黃子峰)

Research & engineering homepage. Deep learning · large-model AI / agents ·
quantitative trading. Built with [Astro](https://astro.build).

## Develop

```bash
npm install
npm run dev      # http://localhost:4321
npm run build    # outputs to ./dist
npm run preview  # preview the production build
```

## Editing content

Everything is data-driven — no need to touch layout code for routine updates:

| What                | Where                       |
| ------------------- | --------------------------- |
| Name, links, bio    | `src/data/site.ts`          |
| Publications        | `src/data/research.ts`      |
| Projects            | `src/data/projects.ts`      |
| Experience / CV     | `src/data/experience.ts`    |
| Blog posts          | `src/content/blog/*.md`     |
| CV PDF              | `public/CV_*.pdf`           |

A new blog post is just a Markdown file in `src/content/blog/` with frontmatter:

```yaml
---
title: "Post title"
description: "One-line summary."
date: 2026-06-08
category: "LLM / Agents"   # Deep Learning | LLM / Agents | Quant | Notes
draft: false
---
```

## Deploy to GitHub Pages

1. Create a repo. **Two options:**
   - **User site** named `chifongwong-coder.github.io` → keep `base: '/'`
     in `astro.config.mjs` (default). Site serves at the root domain.
   - **Project site** (any repo name, e.g. `my_site`) → set
     `base: '/my_site'` and `site: 'https://chifongwong-coder.github.io'`
     in `astro.config.mjs`.
2. Push to `main`. The included workflow (`.github/workflows/deploy.yml`)
   builds and deploys automatically.
3. In the repo: **Settings → Pages → Build and deployment → Source =
   GitHub Actions**.

### Custom domain (later)

Add a `public/CNAME` file containing your domain (e.g. `chifong.dev`), set
`site` in `astro.config.mjs` to that domain with `base: '/'`, and point your
DNS at GitHub Pages.
