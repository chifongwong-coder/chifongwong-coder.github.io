// Central site configuration — edit your identity, links, and taglines here.
export const site = {
  name: 'Wong Chi Fong',
  nameZh: '黃子峰',
  role: 'Independent Researcher & Engineer',
  tagline:
    'Building agentic AI systems and quantitative trading infrastructure — bridging deep-learning research and production engineering.',
  email: 'wongchifong0223@gmail.com',
  location: 'China',
  cvFile: 'CV_Wongchifong2606.pdf',
  // Live data endpoint for the daily-returns module. Default: same-origin file
  // (updates on each deploy). For TRUE independent / minute-level updates without
  // rebuilding, point this at an externally-updatable URL — e.g. a GitHub raw /
  // Gist URL, a Cloudflare Worker, or a Google-Sheet-as-JSON. The fetched JSON
  // must match the shape of public/data/returns.json.
  returnsEndpoint: `${import.meta.env.BASE_URL}data/returns.json`,
  links: {
    github: 'https://github.com/chifongwong-coder',
    linkedin: 'https://www.linkedin.com/in/chi-fong-wong',
    scholar: '', // add your Google Scholar profile URL when ready
    email: 'mailto:wongchifong0223@gmail.com',
  },
};

// Three pillars shown on the home page.
export const focusAreas = [
  {
    title: 'Deep Learning',
    blurb:
      'Generative models (cGAN/cVAE/EBM), controllable generation, NAS, metric learning, and the probabilistic foundations underneath.',
    icon: '◆',
  },
  {
    title: 'Large-Model AI / Agents',
    blurb:
      'MLLM post-training (SFT/GRPO), agent systems — tool orchestration, memory, retrieval, planning, safety & sandboxing.',
    icon: '◇',
  },
  {
    title: 'Quantitative Trading',
    blurb:
      'Agent-aware backtesting, event-driven simulation, latency & fee modeling, portfolio and risk analytics.',
    icon: '◈',
  },
];
