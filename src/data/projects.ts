export type Project = {
  slug: string;
  name: string;
  tagline: string;
  description: string;
  stack: string[];
  status: 'active' | 'research' | 'archived';
  links?: { label: string; url: string }[];
  // Primary call-to-action on the detail page — a live demo / running product.
  demoUrl?: string;
  demoLabel?: string;
  // Longer feature bullets shown on the project's detail sub-page.
  details?: string[];
  featured?: boolean;
};

export const projects: Project[] = [
  {
    slug: 'llamagent',
    name: 'LlamAgent',
    tagline: 'A modular AI agent framework',
    description:
      'Pluggable tools, memory, retrieval, planning, safety, sandboxing, and child / multi-agent support — exposed across CLI, Web UI, and API interfaces. Already used to design and ship a real product end-to-end: the Markdown Studio Chrome extension.',
    stack: ['Python', 'LLM', 'LiteLLM', 'RAG', 'Agents'],
    status: 'active',
    featured: true,
    demoUrl: '/projects/llamagent/demo',
    demoLabel: 'Open interactive demo',
    details: [
      'Pluggable tool system with sandboxed execution.',
      'Memory and retrieval (RAG) with planning / reflection loops.',
      'Child and multi-agent orchestration.',
      'One core exposed across CLI, Web UI, and API interfaces.',
      'Used end-to-end to design and ship Markdown Studio.',
    ],
    links: [{ label: 'GitHub', url: 'https://github.com/chifongwong-coder' }],
  },
  {
    slug: 'aiphaforge',
    name: 'AIphaForge',
    tagline: 'Agent-aware quantitative backtesting engine',
    description:
      'Vectorized and event-driven execution, hook-based agent integration, latency simulation, multi-market fee models, and 30+ performance/risk metrics for LLM- or agent-driven trading workflows.',
    stack: ['Python', 'Backtesting', 'Event-driven', 'Quant', 'Risk Analytics'],
    status: 'active',
    featured: true,
    demoUrl: '/projects/aiphaforge/demo',
    demoLabel: 'Open interactive demo',
    details: [
      'Vectorized and event-driven execution engines.',
      'Hook-based integration for LLM- and agent-driven strategies.',
      'Latency simulation and multi-market fee models.',
      '30+ performance and risk metrics.',
    ],
    links: [{ label: 'GitHub', url: 'https://github.com/chifongwong-coder/AIphaForge' }],
  },
  {
    slug: 'markdown-studio',
    name: 'Markdown Studio',
    tagline: 'Built with LlamAgent · live on the Chrome Web Store',
    description:
      'A browser-based Markdown editor with live preview, math, diagrams, and PDF / .docx export. Designed and built end-to-end with my LlamAgent framework — a shipped product proving the agent stack works.',
    stack: ['Built with LlamAgent', 'Chrome Extension', 'TypeScript', 'KaTeX', 'Mermaid'],
    status: 'active',
    featured: true,
    demoUrl:
      'https://chromewebstore.google.com/detail/markdown-studio/ieijpdcopbfedgjgghiopkenlklbkbok',
    demoLabel: 'Try it on the Chrome Web Store',
    details: [
      'Split-pane live preview with KaTeX math, Mermaid diagrams, and GFM tables.',
      'Inline comments on rendered Markdown.',
      'Export to PDF or .docx with editable OMML equations.',
      'Privacy-first: no data ever leaves the browser.',
      'Designed and built end-to-end with the LlamAgent framework.',
    ],
  },
  {
    slug: 'nas-platform',
    name: 'Neural Architecture Search Platform',
    tagline: 'Modular NAS infrastructure',
    description:
      'A NAS platform that cleanly decouples search space, search algorithm, and evaluation, making it easy to compose and benchmark new architecture-search methods.',
    stack: ['PyTorch', 'AutoML', 'NAS'],
    status: 'research',
    demoUrl: '/projects/nas-platform/demo',
    demoLabel: 'Open interactive demo',
    details: [
      'Cleanly decouples search space, search algorithm, and evaluation.',
      'Compose and benchmark new architecture-search methods quickly.',
      'Swap any one part without touching the other two.',
    ],
  },
];
