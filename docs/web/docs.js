/* docs.js — Bandit Library documentation (page-based navigation) */
"use strict";

const STORAGE_KEY_LANG = "bandit_lab.language";

/* ──────────────────────────────────────────────────────────
   Nav structure — defines both the sidebar and page order
────────────────────────────────────────────────────────── */
const NAV_SECTIONS = [
  {
    group: { en: "Getting Started", zh: "快速入门" },
    items: [
      { id: "section-home",        label: { en: "Introduction",          zh: "简介" },           toc: { en: "Introduction",          zh: "简介" } },
      { id: "section-install",     label: { en: "Installation",          zh: "安装" },           toc: { en: "Installation",          zh: "安装" } },
      { id: "section-quickstart",  label: { en: "Quick Start",           zh: "快速上手" },       toc: { en: "Quick Start",           zh: "快速上手" } },
    ],
  },
  {
    group: { en: "MAB", zh: "多臂老虎机" },
    items: [
      { id: "section-setting-mab",          label: { en: "Setting & Rewards",     zh: "设定与奖励" },     toc: { en: "MAB Setting",           zh: "MAB 设定" } },
    ],
  },
  {
    group: { en: "Contextual Linear", zh: "上下文线性" },
    items: [
      { id: "section-setting-linear",       label: { en: "Base Model",            zh: "基础模型" },       toc: { en: "Linear Model",          zh: "线性模型" } },
      { id: "section-setting-clustering",   label: { en: "＋ User Clustering",    zh: "＋ 用户聚类" },    toc: { en: "+ Clustering",           zh: "+ 聚类" } },
      { id: "section-setting-heterogeneous",label: { en: "＋ Heterogeneous",      zh: "＋ 异质结构" },    toc: { en: "+ Heterogeneous",        zh: "+ 异质" } },
    ],
  },
  {
    group: { en: "Real Data", zh: "真实数据" },
    items: [
      { id: "section-setting-realdata",     label: { en: "Datasets & Replay",     zh: "数据集与回放" },   toc: { en: "Datasets",              zh: "数据集" } },
      { id: "section-data-pipeline",        label: { en: "Feature Extraction",    zh: "特征提取" },       toc: { en: "Feature Extraction",    zh: "特征提取" } },
    ],
  },
  {
    group: { en: "Algorithm Deep Dives", zh: "算法拆解" },
    items: [
      { id: "section-agents",             label: { en: "Agents Overview",         zh: "算法总览" },       toc: { en: "Agents Overview",         zh: "算法总览" } },
      { id: "section-agent-linucb",       label: { en: "LinUCB",                  zh: "LinUCB" },        toc: { en: "LinUCB",                  zh: "LinUCB" } },
      { id: "section-agent-ucb1",         label: { en: "UCB1",                    zh: "UCB1" },          toc: { en: "UCB1",                    zh: "UCB1" } },
      { id: "section-agent-egreedy",      label: { en: "Epsilon-Greedy",          zh: "ε-贪婪" },         toc: { en: "Epsilon-Greedy",          zh: "ε-贪婪" } },
      { id: "section-agent-thompson",     label: { en: "Thompson Sampling",       zh: "汤普森采样" },     toc: { en: "Thompson Sampling",       zh: "汤普森采样" } },
      { id: "section-agent-club",         label: { en: "CLUB",                    zh: "CLUB" },          toc: { en: "CLUB",                    zh: "CLUB" } },
      { id: "section-agent-sclub",        label: { en: "SCLUB",                   zh: "SCLUB" },         toc: { en: "SCLUB",                   zh: "SCLUB" } },
      { id: "section-agent-cofiba",       label: { en: "COFIBA",                  zh: "COFIBA" },        toc: { en: "COFIBA",                  zh: "COFIBA" } },
      { id: "section-agent-locb",         label: { en: "LOCB",                    zh: "LOCB" },          toc: { en: "LOCB",                    zh: "LOCB" } },
      { id: "section-agent-unified",      label: { en: "UniCorn / UniSCorn",      zh: "UniCorn / UniSCorn" }, toc: { en: "UniCorn / UniSCorn", zh: "UniCorn / UniSCorn" } },
      { id: "section-agent-neural",       label: { en: "Neural Bandits",          zh: "神经 Bandit" },   toc: { en: "Neural Bandits",          zh: "神经 Bandit" } },
    ],
  },
  {
    group: { en: "Usage Guide", zh: "使用指南" },
    items: [
      { id: "section-cli",         label: { en: "CLI Reference",         zh: "命令行参考" },     toc: { en: "CLI Reference",         zh: "命令行参考" } },
      { id: "section-evaluation",  label: { en: "Reproducible Evaluation", zh: "可复现评测" },    toc: { en: "Evaluation",            zh: "评测" } },
      { id: "section-arch",        label: { en: "Architecture",          zh: "架构设计" },       toc: { en: "Architecture",          zh: "架构设计" } },
      { id: "section-explore",     label: { en: "Exploration Params",    zh: "探索参数" },       toc: { en: "Exploration Params",    zh: "探索参数" } },
      { id: "section-testing",     label: { en: "Testing",               zh: "测试" },           toc: { en: "Testing",               zh: "测试" } },
    ],
  },
  {
    group: { en: "Dashboard", zh: "调试面板" },
    items: [
      { id: "section-dashboard",   label: { en: "Running the Dashboard", zh: "启动调试面板" },   toc: { en: "Dashboard",             zh: "调试面板" } },
      { id: "section-knobs",       label: { en: "Environment Knobs",     zh: "环境参数列表" },   toc: { en: "Env Knobs",             zh: "环境参数" } },
      { id: "section-api",         label: { en: "Server API",            zh: "服务接口" },       toc: { en: "Server API",            zh: "服务接口" } },
    ],
  },
];

/* Flat ordered list for prev/next navigation */
const ALL_PAGES = NAV_SECTIONS.flatMap(g => g.items.map(i => i.id));

/* ──────────────────────────────────────────────────────────
   Translations (key UI labels; body content stays in HTML)
────────────────────────────────────────────────────────── */
const T = {
  en: {
    navDashboardLabel: "Explore",
    navRunnerLabel: "Run",
    navReportsLabel: "Evaluation",
    searchPlaceholder: "Search docs…",
    tocLabel: "On this page",
    prevLabel: "← Previous",
    nextLabel: "Next →",

    /* home */
    heroTitle: "Bandit Library",
    heroSubtitle: "A research-oriented Python library for implementing and comparing contextual bandit baselines, environments, feedback mechanisms, and evaluation metrics.",
    heroBtnStart: "Read the docs",
    heroBtnDashboard: "View environments",
    heroBtnReport: "View evaluation",
    stat1Label: "Baselines",
    stat2Label: "Environments",
    stat3Label: "Tests",
    stat4Label: "Interaction modes",
    workflowTitle: "Experiments and evaluation",
    workflowLead: "Environments, experiment runs, and reports use shared configuration and data interfaces.",
    workflowEnvTitle: "Environments",
    workflowEnvBody: "Inspect users, candidate arms, reward types, context features, and environment parameters.",
    workflowEnvAction: "View environments",
    workflowRunTitle: "Experiment runner",
    workflowRunBody: "Select baseline algorithms, random seeds, and interaction modes for local experiments.",
    workflowRunAction: "Run experiments",
    workflowMetricTitle: "Evaluation reports",
    workflowMetricBody: "Compare reward, regret, CTR, NDCG, runtime, and feedback state.",
    workflowMetricAction: "View reports",
    homeMetricsTitle: "Common evaluation metrics",
    homeMetricsLink: "View evaluation reports",
    homeMetricReward: "Mean observed reward; compare only when reward scales are consistent.",
    homeMetricRegret: "Reward gap between the selected action and the oracle action.",
    homeMetricCtr: "Positive-feedback rate for binary rewards; not used for continuous rewards.",
    homeMetricPending: "Feedback not yet released at the end of evaluation.",
    feat1Title: "18 baseline algorithms",
    feat1Desc: "Classical, periodic-offline, user-clustering, and neural contextual bandit methods under a common interface.",
    feat2Title: "6 experiment environments",
    feat2Desc: "Stochastic MAB, linear, clustering, heterogeneous user-item, real-data, and benchmark dataset settings.",
    feat3Title: "Evaluation utilities",
    feat3Desc: "Run multiple algorithms and summarize reward, regret, ranking, and statistical results.",
    feat4Title: "Environment visualization",
    feat4Desc: "Inspect feature geometry, reward distributions, user structure, and data processing.",
    feat5Title: "Command-line runner",
    feat5Desc: "Run experiments, ablations, and baseline comparisons from the command line.",
    feat6Title: "Test coverage",
    feat6Desc: "Deterministic tests for the main algorithms, environments, and evaluation protocols.",
    homeAlgoTitle: "Algorithm Families",
    homeCbTitle: "What is a Contextual Bandit?",
    homeCbP1: "A contextual bandit is a sequential decision problem: at each round \\(t\\), the agent observes a context vector \\(\\mathbf{x}_t\\), selects an arm \\(a_t\\) from a set of candidates, and receives a reward signal \\(r_t\\). The goal is to minimise regret — the gap between the cumulative reward of the optimal policy and the agent's total reward.",
    homeCbP2: "Unlike supervised learning, the agent only observes the reward for the arm it chose (partial feedback). Unlike full reinforcement learning, there is no state transition — each round is independent.",
    homeCbWhereTitle: "Where it appears",
    homeCbWhereBody: "News recommendation, clinical trial design, online advertising, personalised pricing, A/B testing at scale, and any setting where you must learn from partial feedback while acting.",
    algoClassicalTitle: "Classical",
    algoClassicalBadge: "4 agents",
    algoClassicalDesc: "Non-contextual and linear methods that estimate rewards without latent user clustering.",
    algoClusteringTitle: "Clustering",
    algoClusteringBadge: "6 agents",
    algoClusteringDesc: "Methods that model latent user groups and share observations across related users.",
    algoNeuralTitle: "Neural",
    algoNeuralBadge: "7 agents · torch",
    algoNeuralDesc: "Non-linear reward functions via deep networks. Use when the reward surface is complex.",
    homeTasteTitle: "30-second taste",
    installTroubleshootingTitle: "Troubleshooting",
    troubleshootTorchTitle: "ImportError on torch",
    troubleshootTorchBody: "If you see <code>ModuleNotFoundError: No module named 'torch'</code> when importing a neural agent, run <code>pip install -e \".[neural]\"</code> to install the optional dependency.",
    troubleshootVenvTitle: "Editable install not found after venv switch",
    troubleshootVenvBody: "Re-run <code>pip install -e .</code> inside the new virtual environment. The <code>-e</code> flag registers the package path for the current Python interpreter.",
    linucbDepthTitle: "LinUCB in depth",
    linucbDepthBody: "LinUCB maintains a design matrix \\(A_a = X_a^\\top X_a + \\lambda I\\) and a reward accumulator \\(b_a = X_a^\\top r_a\\) for each arm \\(a\\). After every observation the update is \\(O(d)\\) incremental (rank-1 update). The exploitation term \\(\\mathbf{x}^\\top \\hat{\\theta}\\) represents how much reward the arm is expected to give based on current knowledge, while the exploration term \\(\\alpha\\sqrt{\\mathbf{x}^\\top A_a^{-1}\\mathbf{x}}\\) measures prediction uncertainty — larger when \\(A_a\\) is poorly conditioned (not enough data in this context direction).",
    linucbFailTitle: "When LinUCB can fail",
    linucbFail1: "<strong>Misspecified contexts:</strong> If \\(\\mathbf{x}\\) does not contain the features that drive the reward, the linear assumption breaks down. Use neural agents instead.",
    linucbFail2: "<strong>Non-stationarity:</strong> LinUCB assumes a fixed \\(\\theta^*\\). For drifting rewards, use a sliding-window variant or add forgetting factor \\(\\lambda > 1\\).",
    linucbFail3: "<strong>High-dimensional \\(d \\gg T\\):</strong> \\(A_a^{-1}\\) becomes poorly conditioned. Apply PCA or use a lower-dimensional embedding before passing context.",

    /* install */
    installKicker: "Installation",
    installTitle: "Installation",
    installLead: "Use the uv workspace for monorepo development, or pip editable installs for one package. Choose extras based on what you need.",
    tabBasicLabel: "Runtime",
    tabDevLabel: "Dev / Test",
    tabNeuralLabel: "Neural",
    tabFullLabel: "Full",
    tabNoteBasic: "Minimum runtime dependencies. Suitable for running all non-neural agents.",
    tabNoteDev: "Adds pytest and ruff for contributors and CI pipelines.",
    tabNoteNeural: "Adds PyTorch. Required for NeuralUCB, EENet, and CNN-based agents.",
    tabNoteFull: "Everything: runtime, web app, test tools, arena, and neural extras.",
    calloutTipTitle: "Python version",
    calloutTipBody: "Python 3.9 or higher is recommended. Neural extras require a PyTorch wheel compatible with your CUDA version (or CPU-only).",

    /* quickstart */
    qsKicker: "Quick Start",
    qsTitle: "Run your first experiment",
    qsLead: "The API is designed around three patterns: compare agents, run a custom experiment, and study parameter sensitivity.",
    step1Title: "Compare multiple agents",
    step1Body: "The quickest way to get a head-to-head comparison with regret curves and summary statistics.",
    step2Title: "Custom experiment with param overrides",
    step2Body: "Pass per-agent hyperparameters and environment settings directly.",
    step3Title: "Ablation study",
    step3Body: "Sweep a single hyperparameter across a range and see how performance changes.",
    step4Title: "Exploration benchmark",
    step4Body: "Automatically scan the recommended exploration range for each classical agent and report the best setting.",
    step5Title: "Config-builder API",
    step5Body: "For reproducibility, checkpointing, and serialisation — build a config object first, then run it.",
    calloutNoteTitle: "ExperimentRunner",
    calloutNoteBody: "For reproducibility and checkpointing, prefer the config-builder pattern. Config objects can be serialized to JSON and re-loaded.",

    /* agents */
    agentsKicker: "Agents",
    agentsTitle: "Available Algorithms",
    agentsLead: "All agents implement a single unified interface with two methods: select_arm(context) and update(arm, reward, context). Swapping algorithms requires changing only one string.",
    agentsClassicalTitle: "Classical Bandits",
    agentsClassicalP: "Classical agents are stateless across users and maintain a parametric reward model. They provide sub-linear cumulative regret under mild assumptions and are the fastest option in production. LinUCB is the workhorse of real-world contextual bandits — it powers major recommendation systems at LinkedIn, Yahoo!, and Alibaba.",
    agentsClusteringTitle: "Clustering Bandits",
    agentsClusteringP1: "Clustering bandits exploit the assumption that users form latent groups with shared preferences. Rather than maintaining a separate model per user (expensive) or a single global model (inaccurate), they pool data from users believed to share the same \\(\\theta^*\\), yielding \\(O(\\sqrt{m T \\log T / K})\\) regret where \\(K\\) is the number of clusters and \\(m\\) the total users — a factor \\(\\sqrt{m/K}\\) improvement over per-user LinUCB.",
    agentsClusteringP2: "Graph maintenance (CLUB family): A social confidence graph \\(G = (V, E)\\) is built where edge \\((u, v)\\) exists iff \\(|\\hat{\\theta}_u - \\hat{\\theta}_v| \\leq C_t\\) for a time-varying threshold \\(C_t = O(1/\\sqrt{t})\\). Connected components of \\(G\\) define clusters. As data accumulates, edges are deleted (clusters split) until the graph converges to the true partition. This delete-only strategy ensures monotone convergence.",
    agentsClusteringP3: "Set maintenance (SCLUB family): Instead of a graph, a partition \\(\\{S_1,\\ldots,S_k\\}\\) is maintained. A user is assigned to a cluster whose representative passes a statistical test. Sets can both split and merge, giving finer-grained cluster boundaries at the cost of a slightly more complex update rule.",
    agentsClusteringP4: "When to use: You have many users (\\(\\geq 100\\)), each with few individual interactions (\\(< 50\\)), and you suspect users cluster into a small number of preference groups (e.g. news recommendation, e-commerce, music playlists). The environment's clustering view in the dashboard shows the actual \\(\\theta\\) geometry — use it to verify cluster structure before choosing a clustering agent.",
    agentsClusteringChooseTitle: "Choosing the right clustering agent",
    agentsClusteringChooseBody: "Start with <code>club</code> as a reliable baseline. Use <code>unicorn</code> when you have dense user graphs (social networks). Use <code>sclub</code> when clusters have irregular shapes. Use <code>cofiba</code> when items have distinct latent types (e.g. movies: action/romance/documentary). Use <code>locb</code> when users are anonymous or user features are unavailable.",
    agentsNeuralTitle: "Neural Bandits",
    agentsNeuralP1: "Neural agents replace the linear reward model \\(r = \\mathbf{x}^\\top \\theta\\) with a deep network \\(f(\\mathbf{x}; W)\\). They can capture non-linear reward functions (e.g. interaction effects, non-Euclidean similarity) and learn rich feature representations end-to-end. The trade-off is higher sample complexity and training cost.",
    agentsNeuralP2: "Architecture: All neural agents use a configurable MLP backbone (default: 2 hidden layers \\(\\times\\) 100 units, ReLU activation) followed by a scalar output head. The backbone is shared for the exploitation estimate; exploration heads differ by algorithm. Training uses Adam with a replay buffer of recent interactions.",
    agentsNeuralP3: "NeuralUCB exploration bonus: The UCB bonus is computed via the NTK gradient norm — \\(\\|\\nabla_W f(\\mathbf{x}; W)\\|_Z\\) where \\(Z\\) is the Gram matrix of past gradients. This tracks how \"novel\" a context is relative to the training distribution, giving larger bonuses where the network has seen little data. The bonus is expensive (\\(O(p^2)\\) in parameters), but remains tractable for last-layer-only approximations.",
    agentsNeuralP4: "Training frequency: By default, networks are retrained every \\(\\texttt{train\\_freq}=50\\) rounds on a batch of \\(\\texttt{batch\\_size}=64\\) interactions. Reduce \\(\\texttt{train\\_freq}\\) for faster adaptation (lower regret, higher compute). EENet trains two heads in parallel — the exploration head is frozen during exploitation and vice versa, preventing gradient interference.",
    agentsNeuralPytorchTitle: "PyTorch required",
    agentsNeuralPytorchBody: "Install neural extras with <code>pip install -e \".[neural]\"</code>. CUDA is automatically detected; use <code>device=\"cpu\"</code> to force CPU. Neural agents require \\(\\geq 500\\) interactions before their bonus becomes meaningful.",
    agentsParamsClassicalTitle: "Key parameters — classical",
    thKey: "Key", thName: "Algorithm", thDesc: "Description", thPaper: "Reference",
    descLinucb: "Optimism in the face of uncertainty for linear reward functions. Maintains a ridge-regression estimate per arm.",
    descUcb1: "Classic UCB for i.i.d. stochastic rewards. Exploration bonus decays as \\(O(\\sqrt{\\log t / n_a})\\).",
    descEgreedy: "Explore uniformly at random with probability \\(\\varepsilon\\); exploit the greedy arm otherwise.",
    descThompson: "Bayesian posterior sampling. Each arm's reward belief is updated as a Gaussian and a sample selects the arm.",
    descClub: "Builds a social graph over users; partitions it into clusters using spectral methods; shares a LinUCB model within each cluster.",
    descSclub: "Set-based variant of CLUB that tracks set membership instead of graph edges, enabling finer cluster boundaries.",
    descCofiba: "Extends collaborative filtering into the online bandit setting by alternating between user-cluster and item-cluster updates.",
    descLocb: "Local clustering that groups items by reward geometry instead of users, better handling heterogeneous item pools.",
    descUnicorn: "Unified CLUB with tighter regret guarantees by combining graph and set representations.",
    descUniscorn: "Unified SCLUB with improved dynamic cluster management and lower communication overhead.",
    descNeuralUcb: "Replaces the linear reward model with a neural network; computes UCB exploration bonus via the NTK gradient norm.",
    descEenet: "Learns a dedicated exploration head in addition to the exploitation backbone, avoiding UCB bonus tuning.",
    descNeuralTs: "Neural Thompson Sampling using a Bayesian approximation of the last-layer posterior.",
    descNeuralEpsilon: "\\(\\varepsilon\\)-Greedy policy backed by a neural reward predictor. Useful as a neural baseline.",
    descCnnUcb: "UCB exploration adapted for image/grid contexts using convolutional feature extraction.",
    descCnnTs: "Thompson Sampling with CNN encoder for structured visual inputs.",

    /* envs */
    envsKicker: "Environments",
    envsTitle: "Bandit Worlds",
    envsLead: "Each environment models a different real-world feedback scenario. All share the same step(user, items) \\(\\to\\) (arm, reward) interface.",
    env1Title: "Synthetic Linear",
    env1Desc: "Each arm has a hidden preference vector \\(\\theta\\). A shared context is drawn each round. Ideal for isolating exploration behaviour.",
    env2Title: "User Clustering",
    env2Desc: "Arriving users belong to latent clusters that share a preference vector. Clustering algorithms gain a statistical advantage by pooling samples.",
    env3Title: "Heterogeneous Items",
    env3Desc: "The reward depends on both the user cluster and the item cluster, forming a tensor of preference matrices.",
    env4Title: "Real-World Data",
    env4Desc: "A thin wrapper that converts any tabular dataset into a bandit-compatible stream of contexts and rewards.",
    calloutDistTitle: "Prior families",
    calloutDistBody: "All synthetic environments share the same distribution families: normal, uniform, gmm, sparse, hypercube, correlated.",
    envSyntheticPhilosophyTitle: "Synthetic Linear — design philosophy",
    envSyntheticPhilosophyP1: "The synthetic environment deliberately separates <em>what the agent knows</em> (context \\(\\mathbf{x}_t\\)) from <em>what the environment hides</em> (arm parameters \\(\\theta_a\\)). This clean separation lets you measure pure exploration efficiency without confounding from feature engineering.",
    envSyntheticPhilosophyP2: "<strong>Context generation:</strong> At each round, \\(\\mathbf{x}_t\\) is sampled from the chosen <code>context_distribution</code> (default: uniform on the unit sphere). The magnitude of \\(\\mathbf{x}_t\\) is normalised to 1 so that rewards are bounded and \\(\\alpha\\) tuning generalises across dimensions. You can freeze the context distribution for reproducible single-context benchmarks using <code>context_seed</code>.",
    envSyntheticPhilosophyP3: "<strong>Arm parameter sampling:</strong> Each \\(\\theta_a\\) is drawn once at environment creation from <code>theta_distribution</code>. The resulting reward landscape is fixed throughout the episode (stationary). For non-stationary benchmarks, use <code>drift_rate=0.01</code> to add a Gaussian walk to \\(\\theta\\) every round.",
    envClusteringHowTitle: "User Clustering — how the environment works",
    envClusteringHowP1: "At construction, <code>n_users</code> users are assigned to one of <code>n_clusters</code> clusters uniformly at random (or according to <code>cluster_distribution</code> for imbalanced sizes). Each cluster \\(k\\) is assigned a preference vector \\(\\theta_k \\sim\\) <code>theta_distribution</code>. Users within the same cluster share this vector.",
    envClusteringHowP2: "<strong>Item pool:</strong> A pool of <code>total_arms</code> items is drawn at environment creation. Each round, <code>n_arms</code> items are sampled without replacement to form the candidate set. The item features \\(\\mathbf{x}_a\\) follow <code>item_distribution</code>. This dynamic arm set makes the problem harder for algorithms that cache arm-level statistics.",
    envClusteringHowP3: "<strong>Cluster detection signal:</strong> The \"gap\" between clusters — \\(\\min_{k \\neq l} \\|\\theta_k - \\theta_l\\|\\) — controls how easily a clustering agent can distinguish groups. The dashboard shows the \\(\\theta\\)-geometry scatter plot; widely separated clusters are easier to recover. Increase <code>n_clusters</code> or reduce <code>dim</code> to widen the gap.",
    envRealdataGuideTitle: "Real-World Data — feature extraction guide",
    envRealdataGuideP1: "The <code>real_data</code> environment bridges your production data and the bandit framework. The key challenge is converting raw, heterogeneous features (categorical IDs, timestamps, sparse embeddings) into a fixed-size dense context vector \\(\\mathbf{x} \\in \\mathbb{R}^d\\) that a linear or neural agent can consume.",
    envRealdataGuideP2: "<strong>Step 1 — Identify context sources.</strong> Context should capture information that predicts reward <em>before</em> the arm is chosen. Typical sources:",
    envRealdataLi1: "<strong>User features:</strong> demographic attributes (age-bucket, region), historical engagement statistics (click-rate, session length), embedding from a user tower model",
    envRealdataLi2: "<strong>Item features:</strong> categorical attributes (genre, brand), popularity statistics, content embedding from a pre-trained encoder (BERT, ResNet)",
    envRealdataLi3: "<strong>Session features:</strong> time of day, device type, query terms, recently viewed items",
    envRealdataLi4: "<strong>Cross features:</strong> user × item interactions (past CTR on this item category), collaborative filtering signals",
    envRealdataGuideP3: "<strong>Step 2 — Encode categoricals.</strong> One-hot encode low-cardinality categories (&lt;50 values). For high-cardinality IDs (user IDs, item IDs), use pre-trained embeddings or hashing tricks (dimension 16–64). Timestamps: extract hour-of-day, day-of-week as sinusoidal encodings \\(\\sin(2\\pi h/24)\\), \\(\\cos(2\\pi h/24)\\) to preserve cyclicity.",
    envRealdataGuideP4: "<strong>Step 3 — Normalise numerics.</strong> StandardScaler (mean 0, std 1) prevents large-magnitude features from dominating the dot product \\(\\mathbf{x}^\\top \\theta\\). Apply on training data; store scaler and reapply at inference. For sparse features, min-max scaling to \\([0, 1]\\) is preferred.",
    envRealdataGuideP5: "<strong>Step 4 — Decide: disjoint vs. hybrid model.</strong> If contexts are user-level (same \\(\\mathbf{x}\\) for all arms), use a disjoint LinUCB — one \\(\\theta\\) per arm. If contexts include arm features (e.g. item embeddings), use a hybrid LinUCB that learns a shared component across arms plus an arm-specific residual.",

    /* cli */
    cliKicker: "CLI Reference",
    cliTitle: "Command-Line Interface",
    cliLead: "The bandit-lib command is installed alongside the package. All subcommands accept --help for full option descriptions.",
    cliListLabel: "List all registered agents or environments",
    cliCompareLabel: "Head-to-head comparison",
    cliRunLabel: "Custom experiment with parameter overrides",
    cliAblationLabel: "Single-parameter ablation sweep",
    cliExploreLabel: "Exploration benchmark across parameter range",

    /* arch */
    archKicker: "Architecture",
    archTitle: "Codebase Map",
    archLead: "The monorepo keeps algorithm development and reproducible evaluation in separate Python packages, with one workspace, CI matrix, and public report boundary.",
    archCore: "Algorithms, exploratory environments, runners, metrics, and dashboard backend",
    archAgents: "All algorithm implementations — classical.py, periodic_offline.py, clustering.py, neural.py",
    archEnvs: "Environment definitions — synthetic, clustering, heterogeneous, real-data wrappers",
    archEval: "Evaluator loop, visualization, and dashboard payload builder",
    archExp: "Runner, registry, config management, ablation tooling",
    archExamples: "Runnable dashboard, profiling, and experiment scripts",
    calloutExtendTitle: "Adding a new agent",
    calloutExtendBody: "Subclass BaseAgent in core/agent.py, implement select_arm() and update(), then register the key in experiment/registry.py. All CLI commands and ExperimentRunner pick it up automatically.",
    archAbstractionsTitle: "Key abstractions",
    archThClass: "Class",
    archThModule: "Module",
    archThResponsibility: "Responsibility",
    archDescBaseagent: "Defines <code>select_arm()</code> and <code>update()</code> contract",
    archDescBaseenv: "Defines <code>step()</code> and <code>reset()</code> contract",
    archDescTracker: "Per-run regret, reward, and selection-frequency accumulation",
    archDescConfig: "Immutable, serialisable experiment specification",
    archDescRunner: "Runs config, handles parallelism, returns typed results",
    archDescRegistry: "Maps string keys to agent/environment classes",
    archStepTitle: "Step-by-step: adding an agent",
    archStep1Title: "Subclass BaseAgent",
    archStep2Title: "Register the key",
    archStep3Title: "Use it anywhere",

    /* explore */
    exploreKicker: "Exploration",
    exploreTitle: "Exploration Parameters",
    exploreLead: "Classical agents each have one primary exploration knob. Getting this right usually matters more than the algorithm choice for moderate \\(T\\).",
    exploreWhyTitle: "Why exploration tuning matters",
    exploreWhyBody: "Too little exploration \\(\\to\\) the agent gets stuck on a sub-optimal arm. Too much \\(\\to\\) regret grows linearly. The optimal setting depends on the noise level, the number of arms, and \\(T\\). Use <code>run_exploration_benchmark</code> to find good defaults automatically.",
    exploreBenchmarkTitle: "Automated benchmark",
    exploreTuningTitle: "Tuning guidelines",
    exploreTuningLi1: "<strong>Start with the benchmark</strong> — run it on a small \\(T\\) first (2000 steps) and scale up the winner.",
    exploreTuningLi2: "<strong>For linucb:</strong> \\(\\alpha \\approx 1.0\\) is a safe default; increase if regret looks linear early, decrease if exploration is wasteful late.",
    exploreTuningLi3: "<strong>For egreedy:</strong> \\(\\varepsilon = 0.05\\)–\\(0.1\\) works well for \\(\\geq 10\\) arms; use decaying \\(\\varepsilon\\) for very long horizons.",
    exploreTuningLi4: "<strong>For ucb1:</strong> the theoretical \\(c = \\sqrt{2} \\approx 1.41\\) is often too high in practice; try \\(c = 0.5\\)–\\(1.0\\) on real data.",
    exploreTuningLi5: "<strong>For thompson:</strong> \\(v = 1.0\\) is usually fine; increase if posterior is too tight and under-explores.",
    thAgentE: "Agent", thParamE: "Parameter", thRoleE: "Role", thDefaultE: "Typical Range",
    roleAlpha: "Confidence ellipsoid half-width",
    roleC: "UCB bonus multiplier",
    roleEpsilon: "Random exploration probability",
    roleV: "Posterior variance inflation",

    /* testing */
    testingKicker: "Testing",
    testingTitle: "Running the Test Suite",
    testingLead: "490+ deterministic, network-free tests. Run them before any pull request.",
    calloutTestTitle: "Test coverage",
    calloutTestBody: "Agent select/update cycles, environment step consistency, config round-trips, exploration benchmark, HTML payload generator, and local server endpoints.",
    testingCategoriesTitle: "Test categories",
    testingThFile: "File",
    testingThCovers: "What it covers",
    testingDescAgents: "select_arm / update correctness for all 14 agents; deterministic under fixed seed",
    testingDescEnvs: "Environment step consistency, reward bounds, distribution sampling",
    testingDescRunner: "ExperimentRunner round-trips, config serialisation, parallel execution",
    testingDescExploration: "Benchmark returns correct best-param dict; grid coverage",
    testingDescPayload: "HTML dashboard payload generator produces valid JSON",
    testingDescServer: "Local API endpoints (health, get, post) return correct status codes",
    testingWriteTitle: "Writing a new test",

    /* dashboard */
    dashKicker: "Dashboard",
    dashTitle: "Running the Interactive Dashboard",
    dashLead: "The dashboard gives you live geometry plots, parameter sliders, and data-pipeline visualization — all served from a local Python process.",
    dashRunLabel: "Start the local server",
    dashPortLabel: "Custom port",
    dashStep3Title: "Open in browser",
    dashStep3Body: "The terminal prints the URL. Open it in any modern browser — Chrome, Firefox, or Safari.",
    dashBuildLabel: "Build a static export snapshot (no server needed)",
    calloutDashTitle: "Default URL",
    calloutDashBody: "The server prints its address on startup — typically http://127.0.0.1:8765. Open it in any modern browser.",
    dashStorageTitle: "Storage layout",
    dashStorageLead: "All generated data is isolated under storage/dashboard/. The docs frontend never writes there.",

    /* knobs */
    knobsKicker: "Reference",
    knobsTitle: "Environment Knobs",
    knobsLead: "Every synthetic environment exposes these parameters. They map 1-to-1 onto the dashboard control panel.",
    thKnob: "Parameter", thKnobEnv: "Environments", thKnobDesc: "Effect",
    envKnob1a: "All",            envKnob1b: "Candidates per round and global item-pool size.",
    envKnob2a: "All",            envKnob2b: "Feature dimension shared by \\(\\theta\\) vectors and item embeddings.",
    envKnob3a: "clustering, heterogeneous", envKnob3b: "Number of users and latent user clusters.",
    envKnob4a: "All",            envKnob4b: "Prior family for hidden reward weights. gmm gives visible cluster structure.",
    envKnob5a: "clustering, heterogeneous", envKnob5b: "Prior family for the item pool. sparse and gmm are most interpretable.",
    envKnob6a: "All",            envKnob6b: "Reward noise std around the linear score.",
    envKnob7a: "heterogeneous",  envKnob7b: "Overlap between user-cluster and item-cluster reward tensors.",
    calloutKnobsTitle: "Distribution families",
    calloutKnobsBody: "normal · uniform · gmm · sparse · hypercube · correlated",

    /* api */
    apiKicker: "Server API",
    apiTitle: "Local Dashboard API",
    apiLead: "Three lightweight endpoints let the frontend stay in sync with the Python process. No authentication required.",
    thApiMethod: "Method", thApiPath: "Path", thApiDesc: "Description",
    apiHealthDesc: "Liveness check — returns {\"ok\": true}.",
    apiGetDesc: "Returns the current payload JSON and saves a timestamped snapshot under storage/dashboard/history/.",
    apiPostDesc: "Accepts a config-override JSON body. Rebuilds the environment payload and appends a history record.",
  },

  zh: {
    navDashboardLabel: "环境探索",
    navRunnerLabel: "运行实验",
    navReportsLabel: "评测报告",
    searchPlaceholder: "搜索文档…",
    tocLabel: "本页目录",
    prevLabel: "← 上一页",
    nextLabel: "下一页 →",

    heroTitle: "Bandit Library",
    heroSubtitle: "一个面向研究与实验的 Python 库，用于实现和比较 contextual bandit 基线算法、环境、反馈机制与评测指标。",
    heroBtnStart: "阅读文档",
    heroBtnDashboard: "查看环境",
    heroBtnReport: "查看评测",
    stat1Label: "基线算法",
    stat2Label: "环境",
    stat3Label: "测试",
    stat4Label: "交互模式",
    workflowTitle: "实验与评测",
    workflowLead: "环境、算法运行和报告查看使用统一的配置与数据接口。",
    workflowEnvTitle: "实验环境",
    workflowEnvBody: "查看用户、候选臂、奖励类型、上下文特征与环境参数。",
    workflowEnvAction: "查看环境",
    workflowRunTitle: "实验运行",
    workflowRunBody: "选择基线算法、随机种子和交互模式，运行本地实验。",
    workflowRunAction: "运行实验",
    workflowMetricTitle: "评测报告",
    workflowMetricBody: "比较 Reward、Regret、CTR、NDCG、运行时间与反馈状态。",
    workflowMetricAction: "查看报告",
    homeMetricsTitle: "常用评测指标",
    homeMetricsLink: "查看评测报告",
    homeMetricReward: "平均观测奖励；仅在奖励尺度一致的设置中比较。",
    homeMetricRegret: "所选动作与 oracle 最优动作之间的奖励差距。",
    homeMetricCtr: "二元奖励中的正反馈比例，不用于连续奖励。",
    homeMetricPending: "评测结束时尚未释放的反馈数量。",
    feat1Title: "18 种基线算法",
    feat1Desc: "包括经典、周期离线、用户聚类与神经 contextual bandit 方法，并使用统一接口。",
    feat2Title: "6 种实验环境",
    feat2Desc: "覆盖随机 MAB、线性、聚类、异质用户物品、真实数据和基准数据集。",
    feat3Title: "评测与比较",
    feat3Desc: "统一运行多个算法并汇总奖励、遗憾、排序和统计结果。",
    feat4Title: "环境可视化",
    feat4Desc: "查看特征几何、奖励分布、用户结构和数据处理过程。",
    feat5Title: "命令行运行",
    feat5Desc: "从命令行运行实验、消融和基线比较。",
    feat6Title: "测试覆盖",
    feat6Desc: "确定性测试覆盖主要算法、环境和评测协议。",
    homeAlgoTitle: "算法家族一览",
    homeCbTitle: "什么是上下文老虎机？",
    homeCbP1: "上下文老虎机是一个序贯决策问题：在每一轮 \\(t\\)，智能体观察一个上下文向量 \\(\\mathbf{x}_t\\)，从一组候选中选择一个臂 \\(a_t\\)，并接收一个奖励信号 \\(r_t\\)。目标是最小化遗憾（regret）——最优策略的累积奖励与智能体总奖励之间的差距。",
    homeCbP2: "与监督学习不同，智能体只能观察到其所选臂的奖励（部分反馈）。与完整强化学习不同，没有状态转移——每一轮都是独立的。",
    homeCbWhereTitle: "典型应用场景",
    homeCbWhereBody: "新闻推荐、临床试验设计、在线广告、个性化定价、大规模 A/B 测试，以及任何需要在行动中从部分反馈中学习的场景。",
    algoClassicalTitle: "经典算法",
    algoClassicalBadge: "4 个智能体",
    algoClassicalDesc: "不使用潜在用户聚类的非上下文与线性奖励估计方法。",
    algoClusteringTitle: "聚类算法",
    algoClusteringBadge: "6 个智能体",
    algoClusteringDesc: "建模潜在用户分组，并在相关用户之间共享观测。",
    algoNeuralTitle: "神经网络",
    algoNeuralBadge: "7 个智能体 · torch",
    algoNeuralDesc: "通过深度网络建模非线性奖励函数。适用于奖励曲面复杂的场景。",
    homeTasteTitle: "30 秒快速体验",
    installTroubleshootingTitle: "故障排除",
    troubleshootTorchTitle: "torch 导入错误",
    troubleshootTorchBody: "若在导入神经网络智能体时看到 <code>ModuleNotFoundError: No module named 'torch'</code>，请运行 <code>pip install -e \".[neural]\"</code> 安装可选依赖。",
    troubleshootVenvTitle: "切换 venv 后找不到可编辑安装",
    troubleshootVenvBody: "在新的虚拟环境中重新运行 <code>pip install -e .</code>。<code>-e</code> 标志会为当前 Python 解释器注册包路径。",
    linucbDepthTitle: "LinUCB 详解",
    linucbDepthBody: "LinUCB 为每个臂 \\(a\\) 维护设计矩阵 \\(A_a = X_a^\\top X_a + \\lambda I\\) 和奖励累加器 \\(b_a = X_a^\\top r_a\\)。每次观测后的更新是 \\(O(d)\\) 增量的（秩 1 更新）。利用项 \\(\\mathbf{x}^\\top \\hat{\\theta}\\) 表示基于当前知识该臂预计能带来多少奖励，探索项 \\(\\alpha\\sqrt{\\mathbf{x}^\\top A_a^{-1}\\mathbf{x}}\\) 则度量预测不确定性——当 \\(A_a\\) 病态（在该上下文方向上数据不足）时该项更大。",
    linucbFailTitle: "LinUCB 何时可能失效",
    linucbFail1: "<strong>上下文指定错误：</strong>若 \\(\\mathbf{x}\\) 不包含驱动奖励的特征，线性假设就会失效。建议改用神经网络智能体。",
    linucbFail2: "<strong>非平稳性：</strong>LinUCB 假定固定的 \\(\\theta^*\\)。对于漂移奖励，使用滑动窗口变体或增加遗忘因子 \\(\\lambda > 1\\)。",
    linucbFail3: "<strong>高维 \\(d \\gg T\\)：</strong>\\(A_a^{-1}\\) 会变得病态。可先做 PCA 或使用低维嵌入再传入上下文。",

    installKicker: "安装",
    installTitle: "安装",
    installLead: "monorepo 开发使用 uv workspace；单包开发也可以使用 pip editable 安装。根据需要选择额外依赖。",
    tabBasicLabel: "运行时",
    tabDevLabel: "开发 / 测试",
    tabNeuralLabel: "神经网络",
    tabFullLabel: "完整版",
    tabNoteBasic: "最小运行时依赖，适合运行所有非神经网络智能体。",
    tabNoteDev: "包含 pytest 和 ruff，适合贡献者和 CI 流水线。",
    tabNoteNeural: "额外安装 PyTorch，NeuralUCB、EENet、CNN 系列智能体必需。",
    tabNoteFull: "完整安装：运行时、Web 应用、测试工具、评测 arena 和神经网络扩展。",
    calloutTipTitle: "Python 版本",
    calloutTipBody: "推荐使用 Python 3.9+。神经网络扩展需要与您的 CUDA 版本兼容的 PyTorch（也支持纯 CPU 版本）。",

    qsKicker: "快速上手",
    qsTitle: "运行第一个实验",
    qsLead: "API 围绕三种模式设计：对比多智能体、自定义实验和参数敏感性分析。",
    step1Title: "对比多个智能体",
    step1Body: "最便捷地获得多智能体对比，包含 regret 曲线和汇总统计。",
    step2Title: "自定义实验并覆盖参数",
    step2Body: "直接传入各智能体超参和环境配置。",
    step3Title: "消融研究",
    step3Body: "在指定范围内扫描单个超参，观察性能变化。",
    step4Title: "探索参数基准测试",
    step4Body: "自动扫描各经典智能体推荐的探索范围并报告最优设置。",
    step5Title: "配置构建器 API",
    step5Body: "为可复现性、断点续跑和序列化，先构建 config 对象再运行。",
    calloutNoteTitle: "ExperimentRunner",
    calloutNoteBody: "为了可复现性和断点续跑，推荐使用配置构建器模式。配置对象可以序列化为 JSON 并重新加载。",

    agentsKicker: "智能体",
    agentsTitle: "可用算法",
    agentsLead: "所有智能体实现同一个统一接口，只有两个方法：select_arm(context) 和 update(arm, reward, context)。切换算法只需改一个字符串。",
    agentsClassicalTitle: "经典算法",
    agentsClassicalP: "经典智能体跨用户无状态，维护参数化奖励模型。在温和假设下具有次线性累积遗憾，是生产环境中速度最快的选择。LinUCB 是业界上下文老虎机的主力算法——被 LinkedIn、Yahoo!、阿里巴巴等主要推荐系统广泛使用。",
    agentsClusteringTitle: "聚类算法",
    agentsClusteringP1: "聚类 bandit 利用「用户形成共享偏好的潜在群组」这一假设。与其为每个用户维护独立模型（昂贵）或单一全局模型（不准确），不如将相信共享同一 \\(\\theta^*\\) 的用户数据汇集，得到 \\(O(\\sqrt{m T \\log T / K})\\) 遗憾，其中 \\(K\\) 为簇数、\\(m\\) 为用户总数——相比按用户 LinUCB 有 \\(\\sqrt{m/K}\\) 倍提升。",
    agentsClusteringP2: "图维护（CLUB 系列）：构建社交置信图 \\(G=(V,E)\\)，当 \\(|\\hat{\\theta}_u - \\hat{\\theta}_v| \\leq C_t\\) 时存在边 \\((u,v)\\)，\\(C_t=O(1/\\sqrt{t})\\) 为时变阈值。\\(G\\) 的连通分量即簇。随数据累积不断删除边（分裂簇），直至图收敛到真实划分。这种只删不增的策略保证单调收敛。",
    agentsClusteringP3: "集合维护（SCLUB 系列）：不用图而维护划分 \\(\\{S_1,\\ldots,S_k\\}\\)。用户被分配到代表通过统计检验的簇。集合既可分裂也可合并，簇边界更精细，但更新规则略复杂。",
    agentsClusteringP4: "何时使用：用户数量大（\\(\\geq 100\\)）、每人交互少（\\(< 50\\)），且怀疑用户聚成少量偏好群组（如新闻推荐、电商、音乐歌单）。Dashboard 的聚类视图显示 \\(\\theta\\) 几何结构——可用于在选择聚类智能体前验证簇结构。",
    agentsClusteringChooseTitle: "如何选择聚类智能体",
    agentsClusteringChooseBody: "以 <code>club</code> 作为可靠基线起步。用户图稠密（社交网络）时用 <code>unicorn</code>。簇形状不规则时用 <code>sclub</code>。item 有明显潜在类型（如电影：动作/言情/纪录片）时用 <code>cofiba</code>。用户匿名或缺乏用户特征时用 <code>locb</code>。",
    agentsNeuralTitle: "神经网络算法",
    agentsNeuralP1: "神经智能体用深度网络 \\(f(\\mathbf{x};W)\\) 替代线性奖励模型 \\(r=\\mathbf{x}^\\top \\theta\\)。可拟合非线性奖励（如交互效应、非欧相似度），端到端学习丰富特征表示。代价是更高的样本复杂度和训练成本。",
    agentsNeuralP2: "架构：所有神经智能体使用可配置 MLP 骨干（默认 2 隐层 \\(\\times\\) 100 单元，ReLU），再接标量输出头。骨干共享用于 exploitation 估计；exploration 头随算法而异。训练使用 Adam 和近期交互的回放缓冲。",
    agentsNeuralP3: "NeuralUCB 探索奖励：UCB 奖励通过 NTK 梯度范数计算——\\(\\|\\nabla_W f(\\mathbf{x};W)\\|_Z\\)，\\(Z\\) 为历史梯度的 Gram 矩阵。反映 context 相对训练分布的新颖程度，网络数据少的区域奖励更大。计算成本 \\(O(p^2)\\)，但仅最后一层近似时仍可接受。",
    agentsNeuralP4: "训练频率：默认每 \\(\\texttt{train\\_freq}=50\\) 轮用 \\(\\texttt{batch\\_size}=64\\) 交互重训。降低 \\(\\texttt{train\\_freq}\\) 可加快适应（遗憾更低、算力更高）。EENet 并行训练两个头——exploration 头在 exploitation 时冻结，反之亦然，避免梯度干扰。",
    agentsNeuralPytorchTitle: "需要 PyTorch",
    agentsNeuralPytorchBody: "请运行 <code>pip install -e \".[neural]\"</code> 安装神经扩展。CUDA 自动检测；强制 CPU 可使用 <code>device=\"cpu\"</code>。神经智能体需 \\(\\geq 500\\) 次交互后探索奖励才有意义。",
    agentsParamsClassicalTitle: "关键参数 — 经典算法",
    thKey: "键名", thName: "算法名称", thDesc: "描述", thPaper: "论文来源",
    descLinucb: "面向线性奖励函数的乐观置信上界算法，每个臂维护一个岭回归估计。",
    descUcb1: "面向 i.i.d. 随机奖励的经典 UCB，探索奖励以 \\(O(\\sqrt{\\log t / n_a})\\) 衰减。",
    descEgreedy: "以概率 \\(\\varepsilon\\) 随机探索，否则选择贪婪最优臂。",
    descThompson: "贝叶斯后验采样，每个臂的奖励信念以高斯分布更新，通过采样选择臂。",
    descClub: "构建用户社交图，通过谱方法划分为簇，簇内共享 LinUCB 模型。",
    descSclub: "CLUB 的集合变体，追踪集合成员资格而非图边，支持更精细的簇边界。",
    descCofiba: "将协同过滤引入在线 bandit 设置，交替更新用户簇和 item 簇。",
    descLocb: "按奖励几何特征对 item 分组的局部聚类，更好地处理异质 item 池。",
    descUnicorn: "结合图和集合表示的统一 CLUB，具有更严格的 regret 保证。",
    descUniscorn: "改进动态簇管理的统一 SCLUB，通信开销更低。",
    descNeuralUcb: "用神经网络替换线性奖励模型，通过 NTK 梯度范数计算 UCB 探索奖励。",
    descEenet: "除了利用主干外，额外学习一个专用探索头，无需手动调 UCB 系数。",
    descNeuralTs: "利用最后一层后验的贝叶斯近似实现神经 Thompson 采样。",
    descNeuralEpsilon: "以神经奖励预测器为后端的 \\(\\varepsilon\\)-贪婪策略，可用作神经网络基线。",
    descCnnUcb: "针对图像/网格型 context 的 UCB 探索，使用卷积特征提取。",
    descCnnTs: "带 CNN 编码器的 Thompson 采样，适用于结构化视觉输入。",

    envsKicker: "环境",
    envsTitle: "Bandit 世界",
    envsLead: "每种环境建模不同的真实反馈场景，均实现相同的 step(user, items) \\(\\to\\) (arm, reward) 接口。",
    env1Title: "合成线性环境",
    env1Desc: "每个臂有一个隐藏偏好向量 \\(\\theta\\)，每轮采样共享 context。非常适合隔离探索行为。",
    env2Title: "用户聚类环境",
    env2Desc: "到来的用户属于共享偏好向量的潜在簇，聚类算法通过共享样本获得统计优势。",
    env3Title: "异质 Item 环境",
    env3Desc: "奖励同时取决于用户簇和 item 簇，形成偏好矩阵张量。",
    env4Title: "真实数据集",
    env4Desc: "将任何表格数据集转换为 bandit 兼容的 context 和奖励流的轻量包装器。",
    calloutDistTitle: "分布族",
    calloutDistBody: "所有合成环境共享相同的分布族：normal · uniform · gmm · sparse · hypercube · correlated。",
    envSyntheticPhilosophyTitle: "合成线性 — 设计哲学",
    envSyntheticPhilosophyP1: "合成环境刻意将<em>智能体可知的</em>（context \\(\\mathbf{x}_t\\)）与<em>环境隐藏的</em>（臂参数 \\(\\theta_a\\)）分离。这种清晰划分让你在无特征工程干扰下衡量纯探索效率。",
    envSyntheticPhilosophyP2: "<strong>Context 生成：</strong>每轮从选定的 <code>context_distribution</code>（默认：单位球均匀）采样 \\(\\mathbf{x}_t\\)。\\(\\mathbf{x}_t\\) 范数归一化为 1，使奖励有界且 \\(\\alpha\\) 调参在各维度通用。可用 <code>context_seed</code> 冻结 context 分布以复现单 context 基准。",
    envSyntheticPhilosophyP3: "<strong>臂参数采样：</strong>每个 \\(\\theta_a\\) 在环境创建时从 <code>theta_distribution</code> 采样一次。奖励景观在整局中固定（平稳）。非平稳基准可用 <code>drift_rate=0.01</code> 为 \\(\\theta\\) 每轮施加高斯游走。",
    envClusteringHowTitle: "用户聚类 — 环境工作机制",
    envClusteringHowP1: "构造时，<code>n_users</code> 个用户被均匀随机分配到 <code>n_clusters</code> 个簇之一（或按 <code>cluster_distribution</code> 实现不平衡规模）。每个簇 \\(k\\) 分配偏好向量 \\(\\theta_k \\sim\\) <code>theta_distribution</code>。同簇用户共享该向量。",
    envClusteringHowP2: "<strong>Item 池：</strong>环境创建时抽取 <code>total_arms</code> 个 item 组成池。每轮从中无放回采样 <code>n_arms</code> 个作为候选集。item 特征 \\(\\mathbf{x}_a\\) 服从 <code>item_distribution</code>。这种动态臂集对缓存臂级统计的算法更难。",
    envClusteringHowP3: "<strong>簇检测信号：</strong>簇间「间隙」— \\(\\min_{k \\neq l} \\|\\theta_k - \\theta_l\\|\\) — 决定聚类智能体区分群组的难易。Dashboard 显示 \\(\\theta\\) 几何散点图；间距大的簇更易恢复。增大 <code>n_clusters</code> 或减小 <code>dim</code> 可加宽间隙。",
    envRealdataGuideTitle: "真实数据 — 特征提取指南",
    envRealdataGuideP1: "<code>real_data</code> 环境连接生产数据与 bandit 框架。核心挑战是将原始、异质特征（类别 ID、时间戳、稀疏嵌入）转为线性或神经智能体可用的固定维稠密 context 向量 \\(\\mathbf{x} \\in \\mathbb{R}^d\\)。",
    envRealdataGuideP2: "<strong>步骤 1 — 确定 context 来源。</strong>Context 应在选臂<em>之前</em>捕获可预测奖励的信息。常见来源：",
    envRealdataLi1: "<strong>用户特征：</strong>人口属性（年龄段、地域）、历史参与统计（点击率、会话时长）、用户塔模型嵌入",
    envRealdataLi2: "<strong>Item 特征：</strong>类别属性（类型、品牌）、热门统计、预训练编码器（BERT、ResNet）内容嵌入",
    envRealdataLi3: "<strong>会话特征：</strong>时段、设备类型、查询词、近期浏览 item",
    envRealdataLi4: "<strong>交叉特征：</strong>用户×item 交互（该 item 类目历史 CTR）、协同过滤信号",
    envRealdataGuideP3: "<strong>步骤 2 — 编码类别。</strong>对低基数类别（&lt;50 取值）做 one-hot。高基数 ID（用户 ID、item ID）用预训练嵌入或哈希（16–64 维）。时间戳：提取小时、星期作为 \\(\\sin(2\\pi h/24)\\)、\\(\\cos(2\\pi h/24)\\) 以保留周期性。",
    envRealdataGuideP4: "<strong>步骤 3 — 数值归一化。</strong>StandardScaler（均值 0，标准差 1）避免大范数特征主导 \\(\\mathbf{x}^\\top \\theta\\)。在训练数据上拟合并保存 scaler，推理时复用。稀疏特征优先 min-max 缩放到 \\([0,1]\\)。",
    envRealdataGuideP5: "<strong>步骤 4 — 选择 disjoint 或 hybrid 模型。</strong>若 context 是用户级（所有臂共享同一 \\(\\mathbf{x}\\)），用 disjoint LinUCB（每臂一个 \\(\\theta\\)）。若 context 含臂特征（如 item 嵌入），用 hybrid LinUCB，学习跨臂共享分量加臂特异性残差。",

    cliKicker: "命令行参考",
    cliTitle: "命令行接口",
    cliLead: "bandit-lib 命令随包一起安装。所有子命令均支持 --help 查看完整选项说明。",
    cliListLabel: "列出所有已注册的智能体或环境",
    cliCompareLabel: "直接对比多个算法",
    cliRunLabel: "自定义实验并覆盖参数",
    cliAblationLabel: "单参数消融扫描",
    cliExploreLabel: "在参数范围内进行探索基准测试",

    archKicker: "架构设计",
    archTitle: "代码库地图",
    archLead: "monorepo 将算法开发与可复现评测保留为两个独立 Python 包，同时共享 workspace、CI 和公开报告边界。",
    archCore: "算法、探索环境、runner、指标和 dashboard 后端",
    archAgents: "所有算法实现 — classical.py、periodic_offline.py、clustering.py、neural.py",
    archEnvs: "环境定义 — synthetic、clustering、heterogeneous、真实数据包装",
    archEval: "评估循环、可视化和 dashboard payload 构建",
    archExp: "Runner、注册表、配置管理、消融工具",
    archExamples: "可运行的 dashboard、性能分析和实验脚本",
    calloutExtendTitle: "添加新智能体",
    calloutExtendBody: "在 core/agent.py 中继承 BaseAgent，实现 select_arm() 和 update()，然后在 experiment/registry.py 中注册键名。CLI 和 ExperimentRunner 会自动识别。",
    archAbstractionsTitle: "核心抽象",
    archThClass: "类",
    archThModule: "模块",
    archThResponsibility: "职责",
    archDescBaseagent: "定义 <code>select_arm()</code> 和 <code>update()</code> 接口",
    archDescBaseenv: "定义 <code>step()</code> 和 <code>reset()</code> 接口",
    archDescTracker: "每轮遗憾、奖励和选择频率累积",
    archDescConfig: "不可变、可序列化的实验配置",
    archDescRunner: "执行配置、处理并行、返回类型化结果",
    archDescRegistry: "将字符串键映射到 agent/environment 类",
    archStepTitle: "分步：添加新智能体",
    archStep1Title: "继承 BaseAgent",
    archStep2Title: "注册键名",
    archStep3Title: "任意位置使用",

    exploreKicker: "探索参数",
    exploreTitle: "探索参数说明",
    exploreLead: "经典智能体各有一个主要探索旋钮。对于中等时间步 \\(T\\)，调好这个参数通常比选择算法更重要。",
    exploreWhyTitle: "为什么探索调参重要",
    exploreWhyBody: "探索太少 \\(\\to\\) 智能体会困在次优臂上。探索太多 \\(\\to\\) 遗憾线性增长。最优设置取决于噪声水平、臂数和 \\(T\\)。用 <code>run_exploration_benchmark</code> 自动寻找良好默认值。",
    exploreBenchmarkTitle: "自动化基准",
    exploreTuningTitle: "调参指南",
    exploreTuningLi1: "<strong>先用基准起步</strong> — 小 \\(T\\)（2000 步）跑一遍，再放大优胜配置。",
    exploreTuningLi2: "<strong>linucb：</strong>\\(\\alpha \\approx 1.0\\) 是安全默认；早期遗憾线性则增大，后期探索浪费则减小。",
    exploreTuningLi3: "<strong>egreedy：</strong>\\(\\geq 10\\) 臂时 \\(\\varepsilon=0.05\\)–\\(0.1\\) 效果不错；超长 horizon 用衰减 \\(\\varepsilon\\)。",
    exploreTuningLi4: "<strong>ucb1：</strong>理论 \\(c=\\sqrt{2}\\approx 1.41\\) 在实践中常偏高；真实数据上试 \\(c=0.5\\)–\\(1.0\\)。",
    exploreTuningLi5: "<strong>thompson：</strong>\\(v=1.0\\) 通常够用；后验过紧、探索不足时可增大。",
    thAgentE: "智能体", thParamE: "参数", thRoleE: "作用", thDefaultE: "典型范围",
    roleAlpha: "置信椭球半径",
    roleC: "UCB 奖励乘数",
    roleEpsilon: "随机探索概率",
    roleV: "后验方差膨胀系数",

    testingKicker: "测试",
    testingTitle: "运行测试套件",
    testingLead: "490+ 个确定性、无网络测试，在任何 Pull Request 前都应运行。",
    calloutTestTitle: "测试覆盖范围",
    calloutTestBody: "智能体选择/更新循环、环境步骤一致性、配置往返测试、探索基准测试、HTML payload 生成器、本地服务器接口。",
    testingCategoriesTitle: "测试分类",
    testingThFile: "文件",
    testingThCovers: "覆盖内容",
    testingDescAgents: "14 个智能体的 select_arm/update 正确性；固定种子下确定性",
    testingDescEnvs: "环境步骤一致性、奖励边界、分布采样",
    testingDescRunner: "ExperimentRunner 往返、配置序列化、并行执行",
    testingDescExploration: "基准返回正确 best-param 字典；网格覆盖",
    testingDescPayload: "HTML dashboard payload 生成器输出有效 JSON",
    testingDescServer: "本地 API 端点（health、get、post）返回正确状态码",
    testingWriteTitle: "编写新测试",

    dashKicker: "调试面板",
    dashTitle: "启动交互调试面板",
    dashLead: "面板提供实时几何图、参数滑块和数据流水线可视化，全部由本地 Python 进程提供服务。",
    dashRunLabel: "启动本地服务器",
    dashPortLabel: "自定义端口",
    dashStep3Title: "在浏览器中打开",
    dashStep3Body: "终端会打印 URL，用任一现代浏览器（Chrome、Firefox 或 Safari）打开即可。",
    dashBuildLabel: "构建静态导出快照（无需服务器）",
    calloutDashTitle: "默认地址",
    calloutDashBody: "服务启动时会打印地址，通常是 http://127.0.0.1:8765，用任何现代浏览器打开即可。",
    dashStorageTitle: "存储布局",
    dashStorageLead: "所有生成数据隔离在 storage/dashboard/ 下，文档前端不会向此目录写入。",

    knobsKicker: "参考手册",
    knobsTitle: "环境参数列表",
    knobsLead: "每种合成环境都暴露这些参数，与调试面板控制项一一对应。",
    thKnob: "参数", thKnobEnv: "适用环境", thKnobDesc: "效果",
    envKnob1a: "所有",                        envKnob1b: "每轮候选数和全局 item 池大小。",
    envKnob2a: "所有",                        envKnob2b: "\\(\\theta\\) 向量和 item 嵌入共享的特征维度。",
    envKnob3a: "clustering、heterogeneous",   envKnob3b: "用户数量和潜在用户簇数。",
    envKnob4a: "所有",                        envKnob4b: "隐藏奖励权重的先验族，gmm 提供可见簇结构。",
    envKnob5a: "clustering、heterogeneous",   envKnob5b: "item 池先验族，sparse 和 gmm 最容易解释。",
    envKnob6a: "所有",                        envKnob6b: "奖励围绕线性得分的噪声标准差。",
    envKnob7a: "heterogeneous",               envKnob7b: "控制用户簇和 item 簇奖励张量之间的重叠。",
    calloutKnobsTitle: "分布族",
    calloutKnobsBody: "normal · uniform · gmm · sparse · hypercube · correlated",

    apiKicker: "服务接口",
    apiTitle: "本地 Dashboard API",
    apiLead: "三个轻量接口让前端与 Python 进程保持同步，无需认证。",
    thApiMethod: "方法", thApiPath: "路径", thApiDesc: "说明",
    apiHealthDesc: "存活检查，返回 {\"ok\": true}。",
    apiGetDesc: "返回当前 payload JSON，并在 storage/dashboard/history/ 下保存带时间戳的快照。",
    apiPostDesc: "接收配置覆盖 JSON，重新构建环境 payload，并追加历史记录。",
  },
};

/* ──────────────────────────────────────────────────────────
   State
────────────────────────────────────────────────────────── */
function detectDefaultLang() {
  const stored = readStorage(STORAGE_KEY_LANG);
  if (stored === "zh" || stored === "en") return stored;
  if (typeof navigator !== "undefined" && /^zh(-|$)/i.test(navigator.language || "")) return "zh";
  return "en";
}

const state = {
  lang: detectDefaultLang(),
  activePage: "",
};

function readStorage(k) { try { return localStorage.getItem(k); } catch { return null; } }
function writeStorage(k, v) { try { localStorage.setItem(k, v); } catch { /* */ } }
function t(key) { return T[state.lang][key] ?? T.en[key] ?? key; }
function byId(id) { return document.getElementById(id); }

/* ──────────────────────────────────────────────────────────
   Page navigation — show one section at a time
────────────────────────────────────────────────────────── */
function pageIdFromHash() {
  const raw = location.hash.replace("#", "");
  const asId = "section-" + raw;
  if (ALL_PAGES.includes(asId)) return asId;
  if (ALL_PAGES.includes(raw)) return raw;
  const anchor = raw ? byId(raw) : null;
  if (anchor) {
    const page = anchor.closest(".docs-section, .docs-hero");
    if (page && ALL_PAGES.includes(page.id)) return page.id;
  }
  return state.activePage || ALL_PAGES[0];
}

const TRANSITION_DURATION_MS = 220;

function showPage(pageId) {
  if (!ALL_PAGES.includes(pageId)) pageId = ALL_PAGES[0];
  if (pageId === state.activePage) return;

  const overlay = byId("page-transition-overlay");
  const isInitialLoad = !state.activePage;
  if (overlay && !isInitialLoad) {
    overlay.classList.add("visible");
    overlay.setAttribute("aria-hidden", "false");
  }

  requestAnimationFrame(() => {
    /* hide all */
    document.querySelectorAll(".docs-section, .docs-hero").forEach(el => {
      el.classList.remove("page-active");
    });

    /* show target */
    const target = byId(pageId);
    if (target) target.classList.add("page-active");

    /* update URL without scroll */
    const hash = "#" + pageId.replace("section-", "");
    if (location.hash !== hash) {
      history.pushState({ page: pageId }, "", hash);
    }

    state.activePage = pageId;
    updateNavHighlight(pageId);
    renderPageNav(pageId);
    renderToc(pageId);

    /* scroll content to top */
    const content = byId("site-content");
    if (content) content.scrollTop = 0;
    window.scrollTo(0, 0);

    setTimeout(() => {
      if (overlay && !isInitialLoad) {
        overlay.classList.remove("visible");
        overlay.setAttribute("aria-hidden", "true");
      }
    }, isInitialLoad ? 0 : TRANSITION_DURATION_MS);
  });
}

window.addEventListener("popstate", () => showPage(pageIdFromHash()));
document.addEventListener("click", (e) => {
  const link = e.target.closest(".env-card-link");
  if (link && link.dataset.section) {
    e.preventDefault();
    showPage(link.dataset.section);
  }
});
window.addEventListener("hashchange", () => {
  const pageId = pageIdFromHash();
  if (pageId !== state.activePage) {
    showPage(pageId);
    return;
  }
  const raw = location.hash.replace("#", "");
  const anchor = raw ? byId(raw) : null;
  if (anchor) {
    anchor.scrollIntoView({ behavior: "smooth", block: "start" });
  }
});

/* ──────────────────────────────────────────────────────────
   Nav rendering
────────────────────────────────────────────────────────── */
function renderNav() {
  const tree = byId("nav-tree");
  if (!tree) return;
  tree.innerHTML = "";

  NAV_SECTIONS.forEach((group, gi) => {
    const label = document.createElement("p");
    label.className = "nav-group-label";
    label.textContent = group.group[state.lang];
    tree.appendChild(label);

    group.items.forEach(item => {
      const a = document.createElement("a");
      a.className = "nav-item" + (item.id === state.activePage ? " active" : "");
      a.href = "#" + item.id.replace("section-", "");
      a.textContent = item.label[state.lang];
      a.addEventListener("click", e => {
        e.preventDefault();
        showPage(item.id);
      });
      tree.appendChild(a);
    });

    if (gi < NAV_SECTIONS.length - 1) {
      const hr = document.createElement("hr");
      hr.className = "nav-divider";
      tree.appendChild(hr);
    }
  });
}

function updateNavHighlight(pageId) {
  document.querySelectorAll(".nav-item").forEach(a => {
    const href = a.getAttribute("href") || "";
    const matches = href === "#" + pageId.replace("section-", "") ||
                    href === "#" + pageId;
    a.classList.toggle("active", matches);
  });
}

/* ──────────────────────────────────────────────────────────
   Prev / Next page navigation
────────────────────────────────────────────────────────── */
function renderPageNav(pageId) {
  /* remove any existing page-nav from this section */
  const section = byId(pageId);
  if (!section) return;
  section.querySelectorAll(".page-nav").forEach(el => el.remove());

  const idx = ALL_PAGES.indexOf(pageId);
  const prevId = idx > 0 ? ALL_PAGES[idx - 1] : null;
  const nextId = idx < ALL_PAGES.length - 1 ? ALL_PAGES[idx + 1] : null;

  if (!prevId && !nextId) return;

  const allItems = NAV_SECTIONS.flatMap(g => g.items);
  const labelFor = id => (allItems.find(i => i.id === id)?.label[state.lang]) ?? id;

  const nav = document.createElement("div");
  nav.className = "page-nav";

  if (prevId) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "page-nav-btn prev";
    btn.innerHTML = `<span class="page-nav-label">${t("prevLabel")}</span><span class="page-nav-title">${labelFor(prevId)}</span>`;
    btn.addEventListener("click", () => showPage(prevId));
    nav.appendChild(btn);
  } else {
    const sp = document.createElement("div");
    sp.className = "page-nav-spacer";
    nav.appendChild(sp);
  }

  if (nextId) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "page-nav-btn next";
    btn.innerHTML = `<span class="page-nav-label">${t("nextLabel")}</span><span class="page-nav-title">${labelFor(nextId)}</span>`;
    btn.addEventListener("click", () => showPage(nextId));
    nav.appendChild(btn);
  }

  section.appendChild(nav);
}

/* ──────────────────────────────────────────────────────────
   Right TOC — built from h3 elements inside active section
────────────────────────────────────────────────────────── */
function renderToc(pageId) {
  const tocList = byId("toc-list");
  const tocLabel = byId("toc-label");
  if (!tocList) return;
  if (tocLabel) tocLabel.textContent = t("tocLabel");

  tocList.innerHTML = "";
  const section = byId(pageId);
  if (!section) return;

  /* use subsection titles */
  const headings = section.querySelectorAll("h2, h3");
  if (headings.length < 2) { return; }

  headings.forEach((h, i) => {
    if (!h.id) h.id = "toc-anchor-" + pageId + "-" + i;
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = "#" + h.id;
    a.textContent = h.textContent;
    if (h.tagName === "H3") a.style.paddingLeft = "16px";
    li.appendChild(a);
    tocList.appendChild(li);
  });
}

/* ──────────────────────────────────────────────────────────
   Translation — update all ID-mapped text nodes
────────────────────────────────────────────────────────── */
const ID_MAP = {
  "nav-dashboard-label":  "navDashboardLabel",
  "nav-runner-label":     "navRunnerLabel",
  "nav-reports-label":    "navReportsLabel",
  "toc-label":            "tocLabel",
  "hero-title":           "heroTitle",
  "hero-subtitle":        "heroSubtitle",
  "hero-btn-start":       "heroBtnStart",
  "hero-btn-dashboard":   "heroBtnDashboard",
  "hero-btn-report":      "heroBtnReport",
  "stat1-label": "stat1Label", "stat2-label": "stat2Label",
  "stat3-label": "stat3Label", "stat4-label": "stat4Label",
  "workflow-title": "workflowTitle",
  "workflow-lead": "workflowLead",
  "workflow-env-title": "workflowEnvTitle", "workflow-env-body": "workflowEnvBody",
  "workflow-env-action": "workflowEnvAction",
  "workflow-run-title": "workflowRunTitle", "workflow-run-body": "workflowRunBody",
  "workflow-run-action": "workflowRunAction",
  "workflow-metric-title": "workflowMetricTitle", "workflow-metric-body": "workflowMetricBody",
  "workflow-metric-action": "workflowMetricAction",
  "home-metrics-title": "homeMetricsTitle", "home-metrics-link": "homeMetricsLink",
  "home-metric-reward": "homeMetricReward", "home-metric-regret": "homeMetricRegret",
  "home-metric-ctr": "homeMetricCtr", "home-metric-pending": "homeMetricPending",
  "feat1-title": "feat1Title", "feat1-desc": "feat1Desc",
  "feat2-title": "feat2Title", "feat2-desc": "feat2Desc",
  "feat3-title": "feat3Title", "feat3-desc": "feat3Desc",
  "feat4-title": "feat4Title", "feat4-desc": "feat4Desc",
  "feat5-title": "feat5Title", "feat5-desc": "feat5Desc",
  "feat6-title": "feat6Title", "feat6-desc": "feat6Desc",
  "home-algo-title":      "homeAlgoTitle",
  "home-cb-title":        "homeCbTitle",      "home-cb-p1":           "homeCbP1",
  "home-cb-p2":           "homeCbP2",         "home-cb-where-title":  "homeCbWhereTitle",
  "home-cb-where-body":   "homeCbWhereBody",   "home-taste-title":     "homeTasteTitle",
  "algo-classical-title": "algoClassicalTitle", "algo-classical-badge": "algoClassicalBadge",
  "algo-classical-desc":  "algoClassicalDesc",  "algo-clustering-title": "algoClusteringTitle",
  "algo-clustering-badge":"algoClusteringBadge","algo-clustering-desc": "algoClusteringDesc",
  "algo-neural-title":    "algoNeuralTitle",   "algo-neural-badge":    "algoNeuralBadge",
  "algo-neural-desc":     "algoNeuralDesc",
  "install-troubleshooting-title": "installTroubleshootingTitle",
  "troubleshoot-torch-title": "troubleshootTorchTitle",
  "troubleshoot-torch-body":  "troubleshootTorchBody",
  "troubleshoot-venv-title": "troubleshootVenvTitle",
  "troubleshoot-venv-body":  "troubleshootVenvBody",
  "linucb-depth-title":   "linucbDepthTitle", "linucb-depth-body":    "linucbDepthBody",
  "linucb-fail-title":    "linucbFailTitle",
  "install-kicker":       "installKicker",    "install-title":        "installTitle",
  "install-lead":         "installLead",
  "tab-basic-label":      "tabBasicLabel",    "tab-dev-label":        "tabDevLabel",
  "tab-neural-label":     "tabNeuralLabel",   "tab-full-label":       "tabFullLabel",
  "tab-note-basic":       "tabNoteBasic",     "tab-note-dev":         "tabNoteDev",
  "tab-note-neural":      "tabNoteNeural",    "tab-note-full":        "tabNoteFull",
  "callout-tip-title":    "calloutTipTitle",  "callout-tip-body":     "calloutTipBody",
  "qs-kicker":            "qsKicker",         "qs-title":             "qsTitle",
  "qs-lead":              "qsLead",
  "step1-title": "step1Title", "step1-body": "step1Body",
  "step2-title": "step2Title", "step2-body": "step2Body",
  "step3-title": "step3Title", "step3-body": "step3Body",
  "step4-title": "step4Title", "step4-body": "step4Body",
  "step5-title": "step5Title", "step5-body": "step5Body",
  "callout-note-title":   "calloutNoteTitle", "callout-note-body":    "calloutNoteBody",
  "agents-kicker":        "agentsKicker",     "agents-title":         "agentsTitle",
  "agents-lead":          "agentsLead",
  "agents-classical-title": "agentsClassicalTitle",
  "agents-classical-p":   "agentsClassicalP",
  "agents-clustering-title": "agentsClusteringTitle",
  "agents-clustering-p1":  "agentsClusteringP1",
  "agents-clustering-p2":  "agentsClusteringP2",
  "agents-clustering-p3":  "agentsClusteringP3",
  "agents-clustering-p4":  "agentsClusteringP4",
  "agents-clustering-choose-title": "agentsClusteringChooseTitle",
  "agents-clustering-choose-body": "agentsClusteringChooseBody",
  "agents-neural-title":  "agentsNeuralTitle",
  "agents-neural-p1":     "agentsNeuralP1",
  "agents-neural-p2":     "agentsNeuralP2",
  "agents-neural-p3":     "agentsNeuralP3",
  "agents-neural-p4":     "agentsNeuralP4",
  "agents-neural-pytorch-title": "agentsNeuralPytorchTitle",
  "agents-neural-pytorch-body":  "agentsNeuralPytorchBody",
  "agents-params-classical-title": "agentsParamsClassicalTitle",
  "th-key": "thKey", "th-name": "thName", "th-desc": "thDesc", "th-paper": "thPaper",
  "th-name2": "thName", "th-desc2": "thDesc", "th-paper2": "thPaper",
  "th-name3": "thName", "th-desc3": "thDesc", "th-paper3": "thPaper",
  "desc-linucb": "descLinucb", "desc-ucb1": "descUcb1",
  "desc-egreedy": "descEgreedy", "desc-thompson": "descThompson",
  "desc-club": "descClub", "desc-sclub": "descSclub",
  "desc-cofiba": "descCofiba", "desc-locb": "descLocb",
  "desc-unicorn": "descUnicorn", "desc-uniscorn": "descUniscorn",
  "desc-neural_ucb": "descNeuralUcb", "desc-eenet": "descEenet",
  "desc-neural_ts": "descNeuralTs", "desc-neural_epsilon": "descNeuralEpsilon",
  "desc-cnn_ucb": "descCnnUcb", "desc-cnn_ts": "descCnnTs",
  "envs-kicker": "envsKicker", "envs-title": "envsTitle", "envs-lead": "envsLead",
  "env1-title": "env1Title", "env1-desc": "env1Desc",
  "env2-title": "env2Title", "env2-desc": "env2Desc",
  "env3-title": "env3Title", "env3-desc": "env3Desc",
  "env4-title": "env4Title", "env4-desc": "env4Desc",
  "callout-dist-title": "calloutDistTitle", "callout-dist-body": "calloutDistBody",
  "env-synthetic-philosophy-title": "envSyntheticPhilosophyTitle",
  "env-synthetic-philosophy-p1": "envSyntheticPhilosophyP1",
  "env-synthetic-philosophy-p2": "envSyntheticPhilosophyP2",
  "env-synthetic-philosophy-p3": "envSyntheticPhilosophyP3",
  "env-clustering-how-title": "envClusteringHowTitle",
  "env-clustering-how-p1": "envClusteringHowP1",
  "env-clustering-how-p2": "envClusteringHowP2",
  "env-clustering-how-p3": "envClusteringHowP3",
  "env-realdata-guide-title": "envRealdataGuideTitle",
  "env-realdata-guide-p1": "envRealdataGuideP1",
  "env-realdata-guide-p2": "envRealdataGuideP2",
  "env-realdata-li1": "envRealdataLi1", "env-realdata-li2": "envRealdataLi2",
  "env-realdata-li3": "envRealdataLi3", "env-realdata-li4": "envRealdataLi4",
  "env-realdata-guide-p3": "envRealdataGuideP3",
  "env-realdata-guide-p4": "envRealdataGuideP4",
  "env-realdata-guide-p5": "envRealdataGuideP5",
  "cli-kicker": "cliKicker", "cli-title": "cliTitle", "cli-lead": "cliLead",
  "cli-list-label": "cliListLabel", "cli-compare-label": "cliCompareLabel",
  "cli-run-label": "cliRunLabel", "cli-ablation-label": "cliAblationLabel",
  "cli-explore-label": "cliExploreLabel",
  "arch-kicker": "archKicker", "arch-title": "archTitle", "arch-lead": "archLead",
  "arch-core": "archCore", "arch-agents": "archAgents", "arch-envs": "archEnvs",
  "arch-eval": "archEval", "arch-exp": "archExp", "arch-examples": "archExamples",
  "callout-extend-title": "calloutExtendTitle", "callout-extend-body": "calloutExtendBody",
  "arch-abstractions-title": "archAbstractionsTitle",
  "arch-th-class": "archThClass", "arch-th-module": "archThModule",
  "arch-th-responsibility": "archThResponsibility",
  "arch-desc-baseagent": "archDescBaseagent", "arch-desc-baseenv": "archDescBaseenv",
  "arch-desc-tracker": "archDescTracker", "arch-desc-config": "archDescConfig",
  "arch-desc-runner": "archDescRunner", "arch-desc-registry": "archDescRegistry",
  "arch-step-title": "archStepTitle",
  "arch-step1-title": "archStep1Title", "arch-step2-title": "archStep2Title",
  "arch-step3-title": "archStep3Title",
  "explore-kicker": "exploreKicker", "explore-title": "exploreTitle",
  "explore-lead": "exploreLead",
  "th-agent-e": "thAgentE", "th-param-e": "thParamE",
  "th-role-e": "thRoleE", "th-default-e": "thDefaultE",
  "role-alpha": "roleAlpha", "role-c": "roleC",
  "role-epsilon": "roleEpsilon", "role-v": "roleV",
  "explore-why-title": "exploreWhyTitle", "explore-why-body": "exploreWhyBody",
  "explore-benchmark-title": "exploreBenchmarkTitle",
  "explore-tuning-title": "exploreTuningTitle",
  "explore-tuning-li1": "exploreTuningLi1", "explore-tuning-li2": "exploreTuningLi2",
  "explore-tuning-li3": "exploreTuningLi3", "explore-tuning-li4": "exploreTuningLi4",
  "explore-tuning-li5": "exploreTuningLi5",
  "testing-kicker": "testingKicker", "testing-title": "testingTitle",
  "testing-lead": "testingLead",
  "callout-test-title": "calloutTestTitle", "callout-test-body": "calloutTestBody",
  "testing-categories-title": "testingCategoriesTitle",
  "testing-th-file": "testingThFile", "testing-th-covers": "testingThCovers",
  "testing-desc-agents": "testingDescAgents", "testing-desc-envs": "testingDescEnvs",
  "testing-desc-runner": "testingDescRunner", "testing-desc-exploration": "testingDescExploration",
  "testing-desc-payload": "testingDescPayload", "testing-desc-server": "testingDescServer",
  "testing-write-title": "testingWriteTitle",
  "dash-kicker": "dashKicker", "dash-title": "dashTitle", "dash-lead": "dashLead",
  "dash-run-label": "dashRunLabel", "dash-port-label": "dashPortLabel",
  "dash-step3-title": "dashStep3Title", "dash-step3-body": "dashStep3Body",
  "dash-build-label": "dashBuildLabel",
  "callout-dash-title": "calloutDashTitle", "callout-dash-body": "calloutDashBody",
  "dash-storage-title": "dashStorageTitle", "dash-storage-lead": "dashStorageLead",
  "knobs-kicker": "knobsKicker", "knobs-title": "knobsTitle", "knobs-lead": "knobsLead",
  "th-knob": "thKnob", "th-knob-env": "thKnobEnv", "th-knob-desc": "thKnobDesc",
  "env-knob-1a": "envKnob1a", "env-knob-1b": "envKnob1b",
  "env-knob-2a": "envKnob2a",
  "env-knob-2b": "envKnob2b",
  "env-knob-3a": "envKnob3a", "env-knob-3b": "envKnob3b",
  "env-knob-4a": "envKnob4a", "env-knob-4b": "envKnob4b",
  "env-knob-5a": "envKnob5a", "env-knob-5b": "envKnob5b",
  "env-knob-6a": "envKnob6a", "env-knob-6b": "envKnob6b",
  "env-knob-7a": "envKnob7a", "env-knob-7b": "envKnob7b",
  "callout-knobs-title": "calloutKnobsTitle", "callout-knobs-body": "calloutKnobsBody",
  "api-kicker": "apiKicker", "api-title": "apiTitle", "api-lead": "apiLead",
  "th-api-method": "thApiMethod", "th-api-path": "thApiPath", "th-api-desc": "thApiDesc",
  "api-health-desc": "apiHealthDesc",
  "api-get-desc": "apiGetDesc",
  "api-post-desc": "apiPostDesc",
  "linucb-fail-1": "linucbFail1",
  "linucb-fail-2": "linucbFail2",
  "linucb-fail-3": "linucbFail3",
};

/* Elements that need innerHTML (contain formatting or inline math) */
const ID_HTML_MAP = {
  "home-cb-p1": "homeCbP1",
  "home-cb-p2": "homeCbP2",
  "linucb-depth-body": "linucbDepthBody",
  "agents-clustering-p1": "agentsClusteringP1",
  "agents-clustering-p2": "agentsClusteringP2",
  "agents-clustering-p3": "agentsClusteringP3",
  "agents-clustering-p4": "agentsClusteringP4",
  "agents-neural-p1": "agentsNeuralP1",
  "agents-neural-p2": "agentsNeuralP2",
  "agents-neural-p3": "agentsNeuralP3",
  "agents-neural-p4": "agentsNeuralP4",
  "env1-desc": "env1Desc",
  "linucb-fail-1": "linucbFail1",
  "linucb-fail-2": "linucbFail2",
  "linucb-fail-3": "linucbFail3",
  "troubleshoot-torch-body": "troubleshootTorchBody",
  "troubleshoot-venv-body": "troubleshootVenvBody",
  "agents-clustering-choose-body": "agentsClusteringChooseBody",
  "agents-neural-pytorch-body": "agentsNeuralPytorchBody",
  "env-synthetic-philosophy-p1": "envSyntheticPhilosophyP1",
  "env-synthetic-philosophy-p2": "envSyntheticPhilosophyP2",
  "env-synthetic-philosophy-p3": "envSyntheticPhilosophyP3",
  "env-clustering-how-p1": "envClusteringHowP1",
  "env-clustering-how-p2": "envClusteringHowP2",
  "env-clustering-how-p3": "envClusteringHowP3",
  "env-realdata-guide-p1": "envRealdataGuideP1",
  "env-realdata-guide-p2": "envRealdataGuideP2",
  "env-realdata-li1": "envRealdataLi1", "env-realdata-li2": "envRealdataLi2",
  "env-realdata-li3": "envRealdataLi3", "env-realdata-li4": "envRealdataLi4",
  "env-realdata-guide-p3": "envRealdataGuideP3",
  "env-realdata-guide-p4": "envRealdataGuideP4",
  "env-realdata-guide-p5": "envRealdataGuideP5",
  "explore-why-body": "exploreWhyBody",
  "explore-tuning-li1": "exploreTuningLi1", "explore-tuning-li2": "exploreTuningLi2",
  "explore-tuning-li3": "exploreTuningLi3", "explore-tuning-li4": "exploreTuningLi4",
  "explore-tuning-li5": "exploreTuningLi5",
  "arch-desc-baseagent": "archDescBaseagent", "arch-desc-baseenv": "archDescBaseenv",
  "arch-desc-tracker": "archDescTracker", "arch-desc-config": "archDescConfig",
  "arch-desc-runner": "archDescRunner",   "arch-desc-registry": "archDescRegistry",
  "env-knob-2b": "envKnob2b",
  "envs-lead": "envsLead",
  "arch-lead": "archLead",
  "explore-lead": "exploreLead",
};

function applyTranslations() {
  Object.entries(ID_MAP).forEach(([id, key]) => {
    const el = byId(id);
    if (!el) return;
    if (ID_HTML_MAP[id]) {
      el.innerHTML = t(key);
    } else {
      el.textContent = t(key);
    }
  });
  document.querySelectorAll("[data-i18n-en][data-i18n-zh]").forEach(el => {
    const text = state.lang === "zh" ? el.getAttribute("data-i18n-zh") : el.getAttribute("data-i18n-en");
    if (text != null) el.textContent = text;
  });
  document.querySelectorAll("[data-i18n-html-en][data-i18n-html-zh]").forEach(el => {
    const html = state.lang === "zh" ? el.getAttribute("data-i18n-html-zh") : el.getAttribute("data-i18n-html-en");
    if (html != null) el.innerHTML = html;
  });
  const searchInput = byId("nav-search-input");
  if (searchInput) searchInput.placeholder = t("searchPlaceholder");
  byId("lang-en")?.classList.toggle("active", state.lang === "en");
  byId("lang-zh")?.classList.toggle("active", state.lang === "zh");
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  document.body.dataset.docLang = state.lang;
}

/* ──────────────────────────────────────────────────────────
   Install tab switching
────────────────────────────────────────────────────────── */
function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      byId("tab-panel-" + tab)?.classList.add("active");
    });
  });
}

/* ──────────────────────────────────────────────────────────
   Search
────────────────────────────────────────────────────────── */
function setupSearch() {
  const input = byId("nav-search-input");
  if (!input) return;
  input.addEventListener("input", () => {
    clearSearch();
    const q = input.value.trim().toLowerCase();
    if (q.length > 1) highlightSearch(q);
  });
}
function clearSearch() {
  document.querySelectorAll("mark.search-hl").forEach(el => el.replaceWith(el.textContent));
}
function highlightSearch(q) {
  const walk = document.createTreeWalker(byId("site-content"), NodeFilter.SHOW_TEXT);
  const nodes = [];
  let n;
  while ((n = walk.nextNode())) {
    if (n.nodeValue.toLowerCase().includes(q)) nodes.push(n);
  }
  nodes.forEach(textNode => {
    const par = textNode.parentNode;
    if (!par || ["SCRIPT","STYLE","CODE"].includes(par.nodeName)) return;
    const re = new RegExp("(" + q.replace(/[$()*+.?[\]^{|}\\]/g, "\\$&") + ")", "gi");
    const frag = document.createDocumentFragment();
    textNode.nodeValue.split(re).forEach(part => {
      if (part.toLowerCase() === q) {
        const mark = document.createElement("mark");
        mark.className = "search-hl";
        mark.textContent = part;
        frag.appendChild(mark);
      } else {
        frag.appendChild(document.createTextNode(part));
      }
    });
    par.replaceChild(frag, textNode);
  });
}

/* ──────────────────────────────────────────────────────────
   MathJax
────────────────────────────────────────────────────────── */
async function typesetMath() {
  if (!window.MathJax?.typesetPromise) return;
  try {
    await window.MathJax.startup?.promise;
    await window.MathJax.typesetPromise();
  } catch { /* */ }
}

/* ──────────────────────────────────────────────────────────
   Init
────────────────────────────────────────────────────────── */
function init() {
  applyTranslations();
  renderNav();
  setupTabs();
  setupSearch();

  /* language buttons */
  byId("lang-en")?.addEventListener("click", () => {
    state.lang = "en";
    writeStorage(STORAGE_KEY_LANG, "en");
    applyTranslations();
    renderNav();
    renderPageNav(state.activePage);
    renderToc(state.activePage);
    void typesetMath();
  });
  byId("lang-zh")?.addEventListener("click", () => {
    state.lang = "zh";
    writeStorage(STORAGE_KEY_LANG, "zh");
    applyTranslations();
    renderNav();
    renderPageNav(state.activePage);
    renderToc(state.activePage);
    void typesetMath();
  });

  /* hero quick-start button clicks nav link */
  byId("hero-btn-start")?.addEventListener("click", e => {
    e.preventDefault();
    showPage("section-install");
  });

  /* navigate to initial page */
  showPage(pageIdFromHash());

  void typesetMath();
}

document.addEventListener("DOMContentLoaded", init);
