// Publications. `me` marks how to render your authorship.
//   role: 'first'  -> first author (bolded)
//   role: 'co'     -> co-author
// Set `status` to 'under-review' for in-submission work.
export type Paper = {
  title: string;
  venue: string;
  year: number;
  role: 'first' | 'co';
  status?: 'published' | 'under-review';
  authors?: string;
  links?: { label: string; url: string }[];
  summary?: string;
  tags?: string[];
};

export const papers: Paper[] = [
  {
    title: 'Branch-Aware Diagnostics for Generative Probability Paths',
    venue: 'Journal of Machine Learning Research (JMLR)',
    year: 2026,
    role: 'first',
    status: 'under-review',
    summary:
      'Studies how score- and flow-based generative models behave on multi-valued ' +
      'targets where several semantic branches stay compatible with the same ' +
      'intermediate state. Introduces branch-variance decomposition (BVD) to split ' +
      'the irreducible variance floor into within-branch uncertainty and ' +
      'between-branch semantic switching, and proposes it as a diagnostic for ' +
      'coupling choice. On synthetic data and CIFAR-10 it recovers hidden ' +
      'conditions and predicts velocity errors in trained Flow-Matching models.',
    links: [
      {
        label: 'Preprint · Zenodo (DOI)',
        url: 'https://doi.org/10.5281/zenodo.20631163',
      },
      {
        label: 'Code · GitHub',
        url: 'https://github.com/chifongwong-coder/branch-variance-decomposition',
      },
    ],
    tags: [
      'Flow Matching',
      'Diffusion Models',
      'Generative Modeling',
      'Optimal Transport',
    ],
  },
  {
    title:
      'AutoLoss-GMS: Searching Generalized Margin-based Softmax Loss Function for Person Re-identification',
    venue: 'CVPR',
    year: 2022,
    role: 'co',
    status: 'published',
    summary:
      'Automated search over generalized margin-based softmax loss functions for person re-identification.',
    links: [
      {
        label: 'CVPR 2022 · pp. 4734–4743',
        url: 'https://openaccess.thecvf.com/content/CVPR2022/html/Gu_AutoLoss-GMS_Searching_Generalized_Margin-Based_Softmax_Loss_Function_for_Person_Re-Identification_CVPR_2022_paper.html',
      },
    ],
    tags: ['Metric Learning', 'AutoML', 'ReID'],
  },
  {
    title:
      'Online learning offloading framework for heterogeneous mobile edge computing system',
    venue: 'Journal of Parallel and Distributed Computing',
    year: 2019,
    role: 'co',
    status: 'published',
    summary:
      'An online-learning framework for computation offloading in heterogeneous mobile edge computing.',
    links: [
      {
        label: 'JPDC, vol. 128, pp. 167–183',
        url: 'https://doi.org/10.1016/j.jpdc.2019.02.003',
      },
    ],
    tags: ['Edge Computing', 'Online Learning'],
  },
  {
    title:
      'A load-aware resource allocation and task scheduling for the emerging cloudlet system',
    venue: 'Future Generation Computer Systems',
    year: 2018,
    role: 'co',
    status: 'published',
    summary:
      'Load-aware resource allocation and task scheduling strategy for cloudlet systems.',
    links: [
      {
        label: 'FGCS, vol. 87, pp. 438–456',
        url: 'https://doi.org/10.1016/j.future.2018.04.084',
      },
    ],
    tags: ['Scheduling', 'Cloud Systems'],
  },
];
