// @ts-check
import { defineConfig } from 'astro/config';

// https://astro.build/config
export default defineConfig({
  // If you deploy to a USER page repo named `chifongwong-coder.github.io`,
  // keep `base: '/'`. If you deploy to a PROJECT repo (e.g. `my_site`),
  // set `base: '/my_site'` and update `site` accordingly.
  site: 'https://chifongwong-coder.github.io',
  base: '/',
  trailingSlash: 'ignore',
  markdown: {
    shikiConfig: {
      theme: 'github-dark-dimmed',
      wrap: true,
    },
  },
});
