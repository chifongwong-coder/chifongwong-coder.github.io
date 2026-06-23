export type Role = {
  org: string;
  title: string;
  period: string;
  highlights: string[];
};

export const experience: Role[] = [
  {
    org: 'Independent Developer',
    title: 'Founder / Researcher',
    period: '2026.04 – Present',
    highlights: [
      'Building LlamAgent — a modular AI agent framework (pluggable tools, memory, retrieval, planning, and sandboxing across CLI, Web UI, and API), validated end-to-end by building Markdown Studio, a lightweight Markdown editor now live on the Chrome Web Store.',
      'Building AIphaForge — an agent-aware quantitative backtesting engine with vectorized/event-driven execution, latency simulation, multi-market fee models, and 30+ performance/risk metrics.',
    ],
  },
  {
    org: 'OKX',
    title: 'Staff Engineer',
    period: '2025.09 – 2026.03',
    highlights: [
      'Designed eKYC liveness detection using Qwen3-VL trained via SFT and GRPO, reaching performance comparable to lightweight models on PAD, deepfake, and color-flashing detection.',
    ],
  },
  {
    org: 'Ant Group',
    title: 'Senior Algorithm Engineer',
    period: '2024.12 – 2025.08',
    highlights: [
      'Built AIGC image detection with an MLLM (Qwen2.5-VL) trained via GRPO, lifting unseen-dataset generalization (TPR/FPR) from ~50–60% to ~90%.',
      'Designed Flux.1-generated CAPTCHA defenses against MLLM attackers (GPT-4.5, Gemini 2.0, Qwen2.5-VL), driving attack success rate from ~80% down to ~10%; published as a Chinese patent.',
    ],
  },
  {
    org: 'SenseTime',
    title: 'Intern / Algorithm Researcher',
    period: '2022.02 – 2024.11',
    highlights: [
      'Worked on the Miaohua backend model implementation and controllable generation systems.',
      'Designed a multi-condition mixing ControlNet for controllable generation, improving aesthetics on the internal benchmark (45% → 73%) and reducing condition-conflict cases.',
      'Accelerated generation via LCM and dynamic layer-wise LoRA merging, cutting latency by ~90% and ~30% respectively.',
    ],
  },
  {
    org: 'Iluvatar CoreX',
    title: 'Algorithm Scientist',
    period: '2018.08 – 2019.07',
    highlights: [
      'Implemented engineering algorithms on the company\'s in-house GPU architecture.',
    ],
  },
];

export const education = [
  { org: 'Tsinghua University', detail: 'M.S., Computer Science and Engineering', period: '2019.09 – 2022.07' },
  { org: 'Nanjing University', detail: 'B.E., Software Engineering', period: '2014.09 – 2018.07' },
];
