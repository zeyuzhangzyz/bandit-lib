const PALETTE = ["#f07d62", "#f5c36b", "#46c5b7", "#8fd5ff", "#c59dff", "#ff9fb2"];
const STORAGE_KEYS = {
  language: "bandit_lab.language",
};
const HAS_STATIC_PAYLOAD = Boolean(window.BANDIT_LAB_DATA);
const HAS_SERVER_ORIGIN = ["http:", "https:"].includes(window.location.protocol);

const UI_TEXT = {
  en: {
    navigation: "Navigation",
    environment: "Environment",
    environmentParams: "Environment params",
    activePriors: "Active priors",
    preset: "Preset",
    envControlTitle: "Switch and configure",
    seed: "Seed",
    apply: "Confirm Changes",
    reset: "Reset Defaults",
    generated: "Generated",
    server: "Server",
    storage: "Storage",
    currentEnvironment: "Environment",
    geometryTitle: "Distribution geometry",
    geometrySummary: "Theta and context distribution projections. 3D view supports drag rotation and wheel zoom.",
    primaryLayout: "Primary layout",
    secondaryLayout: "Secondary layout",
    projection2d: "2D Projection",
    projection3d: "3D Projection",
    interactionHint: "Drag to rotate, wheel to zoom",
    sampleCount: "Points",
    projection2dMethod: "2D method",
    projection3dMethod: "3D method",
    focusArms: "Focus labels",
    focusArmsPlaceholder: "e.g. [0, 3, 7]",
    focusArmsHint: "Use Python-list syntax like [0, 3, 7]. Only those indices will be annotated on the plots.",
    rewardModel: "Reward model",
    designNotes: "Problem formulation",
    configTitle: "Current environment config",
    rewardStructure: "Reward structure",
    similarity: "Similarity",
    pipeline: "Data pipeline",
    before: "Before",
    after: "After",
    algorithmDebugger: "Algorithm Debugger",
    algorithmDebuggerTitle: "Per-Arm Decision Analysis",
    algorithmDebuggerDesc: "Simulate how a bandit agent allocates pulls and forms its next decision.",
    agent: "Agent",
    resample: "Resample",
    rounds: "rounds",
    roundT: "Round T",
    focusUser: "Focus user",
    prevVisit: "Prev 1",
    nextVisit: "Next 1",
    prevVisitTen: "Prev 10",
    nextVisitTen: "Next 10",
    visitRound: "Visit round",
    noUserVisits: "No user-visit navigation for this environment.",
    visitMode: "Fixed user",
    roundMode: "Round jump",
    noFocusUser: "No user",
    ready: "Dashboard ready.",
    refreshing: "Refreshing dashboard...",
    resetting: "Resetting defaults...",
    resetDone: "Defaults restored.",
    connecting: "Connecting to local dashboard server...",
    offline: "Dashboard is running with fallback data.",
    runServerHint: "Run python scripts/run_web_dashboard.py to use live config updates.",
    staticApplyHint: "Static snapshot mode cannot recompute payloads. Open the dashboard through the local server instead.",
    noScatter: "No geometry data.",
    noBar: "No bar chart data.",
    noHeatmap: "No heatmap data.",
    noGeometry: "No geometry available for this environment.",
    noArmData: "No arm data for this environment.",
    jsonParsed: "JSON parsed. Click Apply Changes to refresh.",
    invalidJson: "Invalid JSON",
    docs: "Docs ->",
    dashboard: "Dashboard",
    status: "Status",
    formulaFallback: "MathJax is unavailable, so raw TeX is shown below.",
    score: "Decision score",
    estimate: "Estimate",
    auxiliary: "Auxiliary term",
    trueReward: "True reward",
    visits: "Visits",
    selectedArm: "Selected arm",
    totalVisits: "Total visits",
    arms: "Arms",
    maxScore: "Max score",
    selected: "Selected",
    decisionFormula: "Decision formula",
    plotSorted: "Per-arm score decomposition",
    plotVisits: "Per-arm visit counts",
    exploitExplain:
      "Blue shows exploitation from the current estimate. The lighter term is the algorithm-specific uncertainty or randomness scale. The dashed green reference is the true reward and is only visible in the debugger.",
    whyDiff:
      "Estimated reward can differ from the true reward because the agent only sees finite noisy samples. More pulls reduce that gap, but under-covered directions remain hard to identify.",
    code: "Code",
    codeTitle: "Config as Python",
    codeDesc: "Edit in the visual controls or directly here — both stay in sync.",
    codeCopy: "Copy",
    codeApply: "Apply from code",
    jsonTab: "JSON",
    pythonTab: "Python",
    savedConfigs: "-- Saved Configs --",
    presetLoad: "Load",
    presetSave: "Save",
    presetDelete: "Del",
    configImport: "Import",
    configExport: "Export",
    presetSavePrompt: "Save config as:",
    presetSaved: "Config saved",
    presetLoaded: "Config loaded",
    presetDeleted: "Config deleted",
    presetDeleteConfirm: "Delete this config?",
    importSuccess: "Config imported",
    exportSuccess: "Config exported",
    noPresetSelected: "Select a config first",
  },
  zh: {
    navigation: "导航",
    environment: "环境",
    environmentParams: "环境参数",
    activePriors: "当前先验",
    preset: "环境切换",
    envControlTitle: "切换与配置",
    seed: "随机种子",
    apply: "应用修改",
    reset: "恢复默认",
    generated: "生成时间",
    server: "服务地址",
    storage: "存储目录",
    currentEnvironment: "当前环境",
    geometryTitle: "分布几何结构",
    geometrySummary: "Theta 与 Context 分布投影。三维视图支持拖拽旋转和滚轮缩放。",
    primaryLayout: "主布局",
    secondaryLayout: "次布局",
    projection2d: "二维投影",
    projection3d: "三维投影",
    interactionHint: "拖拽旋转，滚轮缩放",
    sampleCount: "采样点数",
    projection2dMethod: "二维方法",
    projection3dMethod: "三维方法",
    rewardModel: "奖励模型",
    designNotes: "问题形式化",
    configTitle: "当前环境配置",
    rewardStructure: "奖励结构",
    similarity: "相似度",
    pipeline: "数据流水线",
    before: "处理前",
    after: "处理后",
    algorithmDebugger: "算法调试器",
    algorithmDebuggerTitle: "逐臂决策分析",
    algorithmDebuggerDesc: "模拟 bandit 算法如何分配拉臂次数，并形成下一次决策。",
    agent: "算法",
    resample: "重新采样",
    rounds: "轮",
    roundT: "轮次 T",
    ready: "面板已就绪。",
    refreshing: "正在刷新面板...",
    resetting: "正在恢复默认配置...",
    resetDone: "默认配置已恢复。",
    connecting: "正在连接本地 dashboard 服务...",
    offline: "当前使用离线回退数据。",
    runServerHint: "运行 python scripts/run_web_dashboard.py 可启用实时配置刷新。",
    staticApplyHint: "静态快照模式下无法实时重算。请通过本地 dashboard 服务打开页面。",
    noScatter: "暂无几何数据。",
    noBar: "暂无柱状图数据。",
    noHeatmap: "暂无热力图数据。",
    noGeometry: "当前环境没有可展示的几何数据。",
    noArmData: "当前环境没有 arm 数据。",
    jsonParsed: "JSON 已解析，点击应用修改即可刷新。",
    invalidJson: "JSON 格式错误",
    docs: "文档 ->",
    dashboard: "调试面板",
    status: "状态",
    formulaFallback: "当前无法使用 MathJax，因此下面展示原始 TeX。",
    score: "决策分数",
    estimate: "估计值",
    auxiliary: "辅助项",
    trueReward: "真实奖励",
    visits: "访问次数",
    selectedArm: "当前选中",
    totalVisits: "累计访问",
    arms: "臂数",
    maxScore: "最高分数",
    selected: "已选中",
    decisionFormula: "决策公式",
    plotSorted: "各臂分数拆解",
    plotVisits: "各臂访问次数",
    exploitExplain:
      "蓝色表示利用项，浅色部分表示算法对应的不确定性或随机项，绿色虚线是真实奖励，仅在调试器中可见。",
    whyDiff:
      "估计奖励和真实奖励不一样，是因为智能体只看到了有限且带噪声的样本。访问次数越多，误差通常越小，但覆盖不足的方向仍然难学。",
    code: "代码",
    codeTitle: "配置即代码",
    codeDesc: "在可视化控件或此处直接编辑均可，两侧实时同步。",
    codeCopy: "复制",
    codeApply: "从代码应用",
    jsonTab: "JSON",
    pythonTab: "Python",
    savedConfigs: "-- 已保存配置 --",
    presetLoad: "加载",
    presetSave: "保存",
    presetDelete: "删除",
    configImport: "导入",
    configExport: "导出",
    presetSavePrompt: "保存配置为:",
    presetSaved: "配置已保存",
    presetLoaded: "配置已加载",
    presetDeleted: "配置已删除",
    presetDeleteConfirm: "确定删除此配置?",
    importSuccess: "配置已导入",
    exportSuccess: "配置已导出",
    noPresetSelected: "请先选择一个配置",
  },
};

Object.assign(UI_TEXT.en, {
  focusArms: "Focus labels",
  focusArmsPlaceholder: "e.g. [0, 3, 7]",
  focusArmsHint: "Use Python-list syntax like [0, 3, 7]. Only those indices will be annotated on the plots.",
});

Object.assign(UI_TEXT.zh, {
  focusArms: "聚焦编号",
  focusArmsPlaceholder: "例如 [0, 3, 7]",
  focusArmsHint: "按 Python list 语法输入，例如 [0, 3, 7]，只给这些编号加标号。",
  focusUser: "聚焦用户",
  prevVisit: "上次访问",
  nextVisit: "下次访问",
  visitRound: "访问轮次",
  noUserVisits: "当前环境没有用户访问轮次导航。",
});

Object.assign(UI_TEXT.zh, {
  focusArms: "聚焦编号",
  focusArmsPlaceholder: "例如 [0, 3, 7]",
  focusArmsHint: "按 Python list 语法输入，例如 [0, 3, 7]，只给这些编号加标号。",
  focusUser: "聚焦用户",
  prevVisit: "前1次",
  nextVisit: "后1次",
  prevVisitTen: "前10次",
  nextVisitTen: "后10次",
  visitRound: "访问轮次",
  noUserVisits: "当前环境没有用户访问轮次导航。",
  visitMode: "固定用户",
  roundMode: "通用轮次",
  noFocusUser: "当前环境无用户",
});

Object.assign(UI_TEXT.zh, {
  apply: "确认更改",
});

const ENV_LABELS = {
  mab: { en: "Basic MAB", zh: "基础 MAB" },
  contextual: { en: "Contextual Linear", zh: "上下文线性" },
  real_data: { en: "Real Data", zh: "真实数据" },
};

const FIELD_LABELS = {
  n_arms: { en: "Arms", zh: "臂数" },
  dim: { en: "Dimension", zh: "维度" },
  reward_distribution: { en: "Reward distribution", zh: "奖励分布" },
  mean_distribution: { en: "Mean distribution", zh: "均值分布" },
  mean_distribution_params: { en: "Mean params (JSON)", zh: "均值参数 (JSON)" },
  noise_std: { en: "Noise", zh: "噪声" },
  theta_distribution: { en: "Theta distribution", zh: "Theta 分布" },
  theta_distribution_params: { en: "Theta params (JSON)", zh: "Theta 参数 (JSON)" },
  context_distribution: { en: "Context distribution", zh: "Context 分布" },
  context_distribution_params: { en: "Context params (JSON)", zh: "Context 参数 (JSON)" },
  arrival: { en: "User arrival", zh: "用户到达" },
  arrival_params: { en: "Arrival params (JSON)", zh: "到达参数 (JSON)" },
  data_source: { en: "Data source", zh: "数据源" },
  data_dir: { en: "Data dir", zh: "数据目录" },
  feedback_type: { en: "Feedback", zh: "反馈类型" },
  k_core: { en: "Interaction k-core", zh: "交互 k-core" },
  amazon_category: { en: "Amazon category", zh: "Amazon 类目" },
  kuairec_matrix: { en: "KuaiRec matrix", zh: "KuaiRec 矩阵" },
  ratings_path: { en: "Ratings CSV", zh: "评分文件" },
  movies_path: { en: "Movies CSV", zh: "电影信息" },
  n_users: { en: "Users", zh: "用户数" },
  n_clusters: { en: "User clusters", zh: "用户簇数" },
  total_arms: { en: "Item pool", zh: "Item 池" },
  item_distribution: { en: "Item distribution", zh: "Item 分布" },
  item_distribution_params: { en: "Item params (JSON)", zh: "Item 参数 (JSON)" },
  n_user_clusters: { en: "User clusters", zh: "用户簇数" },
  n_item_clusters: { en: "Item clusters", zh: "Item 簇数" },
  partial_agreement: { en: "Partial agreement", zh: "部分一致" },
  decomposition_method: { en: "Decomposition", zh: "分解方法" },
  target_dim: { en: "Target dimension", zh: "目标维度" },
  n_items: { en: "Items", zh: "物品数" },
  feature_mode: { en: "Feature mode", zh: "特征模式" },
  frequency: { en: "Frequency (from data)", zh: "频率（来自数据）" },
  preset: { en: "Preset", zh: "预设" },
  total_arms: { en: "Item pool size", zh: "物品池大小" },
  drift_type: { en: "Non-stationarity", zh: "非平稳性" },
  drift_rate: { en: "Drift rate", zh: "漂移速率" },
};

const SECTION_ITEMS = [
  { id: "explorer-environment", label: { en: "Setting", zh: "问题设定" }, hint: { en: "Reward model and environment config", zh: "奖励模型与环境配置" } },
  { id: "code-panel", label: { en: "Code", zh: "代码" }, hint: { en: "Config as Python code — edit visually or in code", zh: "配置即代码，可视化与代码双向同步" } },
  { id: "explorer-geometry", label: { en: "Theta & Context", zh: "Theta 与 Context" }, hint: { en: "Distribution config and geometry views", zh: "分布配置与几何可视化" } },
  { id: "algo-debugger", label: { en: "Debugger", zh: "算法调试" }, hint: { en: "Per-arm decision simulation", zh: "逐臂决策仿真" } },
  { id: "explorer-reward", label: { en: "Reward", zh: "奖励结构" }, hint: { en: "Expected rewards and similarity", zh: "期望奖励与相似度" } },
  { id: "explorer-experiment", label: { en: "Experiment", zh: "实验" }, hint: { en: "Run bandit comparison", zh: "运行 bandit 对比实验" } },
  { id: "explorer-pipeline", label: { en: "Pipeline", zh: "数据流水线" }, hint: { en: "Load → transform → output", zh: "加载 → 变换 → 输出" } },
];

const GEOMETRY_COPY = {
  mab: {
    title: { en: "Arm Rewards and Dummy Context", zh: "Arm 奖励与 Dummy Context" },
    summary: {
      en: "Basic MAB has no informative context. The left view is arm reward structure, and the right view is the dummy context returned every round.",
      zh: "基础 MAB 没有真实可区分的 context。左侧是 arm 奖励结构，右侧是每轮返回的 dummy context。",
    },
    scatterTitles: {
      one: { en: "Arm Mean Layout", zh: "Arm Mean 布局" },
      two: { en: "Dummy Context Layout", zh: "Dummy Context 布局" },
    },
  },
  contextual: {
    title: { en: "Theta and Context Geometry", zh: "Theta 与 Context 几何" },
    summary: {
      en: "Theta represents hidden preferences (per-arm or per-user-cluster). Context is the feature vector presented each round. Switch presets to see single-user or multi-user (clustering) variants.",
      zh: "Theta 代表隐藏偏好（每个 arm 或每个用户簇）。Context 是每轮呈现的特征向量。切换预设可查看单用户或多用户（聚类）变体。",
    },
    scatterTitles: {
      one: { en: "Theta Layout", zh: "Theta 布局" },
      two: { en: "Context / Item Layout", zh: "Context / Item 布局" },
    },
  },
  real_data: {
    title: { en: "Real Data / MovieLens / Yelp / Last.fm", zh: "真实数据 / MovieLens / Yelp / Last.fm" },
    summary: {
      en: "Prepare MovieLens, Yelp, or Last.fm interactions, then run the same bandit loop on their user and item features.",
      zh: "提取 MovieLens、Yelp 或 Last.fm 交互，再把同一套 bandit 流程跑在用户和 item 特征上。",
    },
    scatterTitles: {
      one: { en: "User Feature Cloud", zh: "用户特征云图" },
      two: { en: "Item Feature Cloud", zh: "Item 特征云图" },
    },
  },
};

const EXPLORER_FORMULAS = {
  mab: {
    equation: String.raw`r_t(a)=\mu_a+\varepsilon_t,\qquad a^\star=\arg\max_a \mu_a`,
    notes: {
      en: [
        "No informative context is present. Each arm has a fixed mean reward.",
        "Use this environment as the cleanest baseline for classical MAB algorithms.",
      ],
      zh: [
        "这里没有有效 context，每个 arm 只有固定均值奖励。",
        "它是经典 MAB 算法最干净的对照环境。",
      ],
    },
  },
  contextual: {
    equation: String.raw`r_t(a)=\mathbf{x}_{t,a}^\top\theta_a+\varepsilon_t,\qquad a_t^\star=\arg\max_a \mathbf{x}_{t,a}^\top\theta_a`,
    notes: {
      en: [
        "Single-user: each arm has its own theta; context is shared across arms.",
        "Multi-user (clustering preset): theta is per user-cluster; items are sampled from a pool each round.",
        "Switch the preset to explore different structural assumptions.",
      ],
      zh: [
        "单用户：每个 arm 有自己的 theta；context 在所有 arm 间共享。",
        "多用户（聚类预设）：theta 按用户簇分配；每轮从物品池采样候选集。",
        "切换预设可探索不同的结构假设。",
      ],
    },
  },
  real_data: {
    equation: String.raw`r_t(a)=f(u_t, i_{t,a})+\varepsilon_t,\qquad a_t^\star=\arg\max_a f(u_t, i_{t,a})`,
    notes: {
      en: [
        "Features come from MovieLens, Yelp, or Last.fm training interactions.",
        "Switch between precomputed features and re-decomposition to compare representations.",
      ],
      zh: [
        "特征来自 MovieLens、Yelp 或 Last.fm 的训练交互。",
        "在预计算特征和重新分解之间切换，对比不同表示方法的效果。",
      ],
    },
  },
};

const PROJECTION_OPTIONS_2D = {
  pca: { en: "PCA", zh: "PCA" },
  axis: { en: "First dims", zh: "前两维" },
  random: { en: "Random projection", zh: "随机投影" },
};

const PROJECTION_OPTIONS_3D = {
  pca: { en: "PCA-3D", zh: "PCA-3D" },
  axis: { en: "First dims", zh: "前三维" },
  random: { en: "Random projection", zh: "随机投影" },
};

const DISTRIBUTION_I18N = {
  "Uniform Cube": {
    title: { en: "Uniform Cube", zh: "Uniform Cube / 均匀立方体" },
    summary: {
      en: "Sample from U(-1, 1) and project to the unit sphere.",
      zh: "先从 U(-1, 1) 均匀采样，再投影到单位球面上。",
    },
  },
  "Gaussian Mixture": {
    title: { en: "Gaussian Mixture", zh: "Gaussian Mixture / 高斯混合" },
    summary: {
      en: "Draw points from several Gaussian components, then normalize.",
      zh: "先从多个高斯成分中采样，再做归一化，适合形成多团结构。",
    },
  },
  "Sparse Axes": {
    title: { en: "Sparse Axes", zh: "Sparse Axes / 稀疏坐标轴" },
    summary: {
      en: "Activate only a few dimensions so structure concentrates on sparse directions.",
      zh: "只激活少数维度，让结构集中在稀疏方向上。",
    },
  },
  "Correlated Cloud": {
    title: { en: "Correlated Cloud", zh: "Correlated Cloud / 相关云团" },
    summary: {
      en: "Generate correlated coordinates so nearby dimensions co-vary.",
      zh: "生成带相关性的坐标，让不同维度一起变化。",
    },
  },
};

const ALGORITHM_SCHEMA = {
  linucb: {
    label: { en: "LinUCB", zh: "LinUCB" },
    params: [{ key: "alpha", label: { en: "Exploration alpha", zh: "探索系数 alpha" }, min: 0.1, max: 5.0, step: 0.1, value: 1.0 }],
    formula: String.raw`\[a^*=\arg\max_a\left[\mathbf{x}_t^\top\hat{\theta}_a+\alpha\sqrt{\mathbf{x}_t^\top A_a^{-1}\mathbf{x}_t}\right]\]`,
  },
  ucb1: {
    label: { en: "UCB1", zh: "UCB1" },
    params: [{ key: "c", label: { en: "Confidence scale c", zh: "置信系数 c" }, min: 0.1, max: 5.0, step: 0.1, value: 1.0 }],
    formula: String.raw`\[a^*=\arg\max_a\left[\hat{\mu}_a+c\sqrt{\frac{\ln t}{n_a}}\right]\]`,
  },
  egreedy: {
    label: { en: "Epsilon-Greedy", zh: "Epsilon-Greedy" },
    params: [{ key: "epsilon", label: { en: "Exploration epsilon", zh: "探索概率 epsilon" }, min: 0.01, max: 0.5, step: 0.01, value: 0.1 }],
    formula: String.raw`\[a^*=\begin{cases}\text{uniform random} & \text{w.p. }\epsilon \\ \arg\max_a\hat{\mu}_a & \text{w.p. }1-\epsilon\end{cases}\]`,
  },
  thompson: {
    label: { en: "Thompson Sampling", zh: "Thompson Sampling" },
    params: [{ key: "v", label: { en: "Posterior scale v", zh: "后验尺度 v" }, min: 0.1, max: 3.0, step: 0.1, value: 1.0 }],
    formula: String.raw`\[\tilde{\mu}_a\sim\mathcal{N}\left(\hat{\mu}_a,\frac{v^2}{n_a}\right),\qquad a^*=\arg\max_a \tilde{\mu}_a\]`,
  },
};

const state = {
  language: readStorage(STORAGE_KEYS.language) === "zh" ? "zh" : "en",
  payload: window.BANDIT_LAB_DATA || null,
  config: null,
  defaultConfig: null,
  selectedEnv: "contextual",
  geometryPrefs: {},
  geometryViews: {},
  geometryData: {},
  algoDebugSeed: 31415,
  algo: {
    selected: "linucb",
    focusUser: null,
    params: Object.fromEntries(
      Object.entries(ALGORITHM_SCHEMA).map(([name, schema]) => [name, Object.fromEntries(schema.params.map((param) => [param.key, param.value]))])
    ),
  },
};

function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch (error) {
    return null;
  }
}

function writeStorage(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch (error) {
    return null;
  }
  return value;
}

function byId(id) {
  return document.getElementById(id);
}

function deepClone(value) {
  return JSON.parse(JSON.stringify(value));
}

function pickText(value) {
  if (value == null) return "";
  if (typeof value === "object" && !Array.isArray(value) && ("en" in value || "zh" in value)) {
    return value[state.language] || value.en || value.zh || "";
  }
  return String(value);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatDate(value) {
  if (!value) return "...";
  try {
    return new Intl.DateTimeFormat(state.language === "zh" ? "zh-CN" : "en-US", {
      dateStyle: "medium",
      timeStyle: "short",
    }).format(new Date(value));
  } catch (error) {
    return String(value);
  }
}

function formatValue(value) {
  if (typeof value === "number") {
    if (Number.isInteger(value)) return String(value);
    return value.toFixed(3);
  }
  if (typeof value === "boolean") return value ? "true" : "false";
  return String(value);
}

function setStatus(message, isError = false) {
  const node = byId("control-status");
  if (node) node.textContent = message;
  document.body.classList.toggle("dash-error", Boolean(isError));
  document.body.classList.toggle("dash-online", !isError);
}

async function typesetMath() {
  if (window.MathJax && typeof window.MathJax.typesetPromise === "function") {
    await window.MathJax.typesetPromise();
  }
}

function colorForGroup(group) {
  const value = Number(group);
  const index = Number.isFinite(value) ? Math.abs(value) % PALETTE.length : 0;
  return PALETTE[index];
}

function scaleDomain(values, paddingFraction = 0.1) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (min === max) return [min - 1, max + 1];
  const pad = (max - min) * paddingFraction;
  return [min - pad, max + pad];
}

function buildFallbackPayload() {
  return {
    generated_at: new Date().toISOString(),
    distribution_catalog: {},
    overview: {
      title: { en: "Bandit Dashboard", zh: "Bandit 调试面板" },
      subtitle: { en: UI_TEXT.en.runServerHint, zh: UI_TEXT.zh.runServerHint },
    },
    controls: {
      schema: {},
      selected_env: "contextual",
      config: {
        seed: 7,
        selected_env: "contextual",
        environments: { contextual: {} },
      },
    },
    environments: {},
    pipeline: { title: { en: "Data Pipeline", zh: "数据流水线" }, steps: [], scatters: [], final_summary: {} },
  };
}

async function requestPayload(config) {
  const options = config
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(config) }
    : { method: "GET", headers: { "Cache-Control": "no-store" } };
  const response = await fetch("/api/payload", options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed with status ${response.status}`);
  }
  return payload;
}

async function requestStory(config) {
  const response = await fetch("/api/story", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `Request failed with status ${response.status}`);
  }
  return data; // {env, story}
}

function envFromHash() {
  const hash = (window.location.hash || "").replace(/^#/, "");
  return hash || null;
}

function updateStaticLabels() {
  const text = UI_TEXT[state.language];
  const mapping = {
    "menu-kicker": text.navigation,
    "meta-label": text.status,
    "generated-label": text.generated,
    "server-label": text.server,
    "storage-label": text.storage,
    "current-env-label": text.currentEnvironment,
    "env-kicker": text.environment,
    "env-control-title": text.envControlTitle,
    "env-dropdown-label": text.preset,
    "seed-label": text.seed,
    "controls-kicker": text.environmentParams,
    "dist-kicker": text.activePriors,
    "narrative-kicker": text.environment,
    "formula-kicker": text.rewardModel,
    "formula-title": text.rewardModel,
    "env-story-kicker": text.designNotes,
    "env-story-title": text.designNotes,
    "notes-kicker": text.designNotes,
    "notes-title": text.designNotes,
    "params-kicker": text.environment,
    "params-title": text.configTitle,
    "reward-kicker": text.rewardStructure,
    "similarity-kicker": text.similarity,
    "pipeline-kicker": text.pipeline,
    "before-kicker": text.before,
    "after-kicker": text.after,
    "algo-debugger-kicker": text.algorithmDebugger,
    "algo-debugger-title": text.algorithmDebuggerTitle,
    "algo-debugger-desc": text.algorithmDebuggerDesc,
    "algo-agent-label": text.agent,
    "algo-stepper-label": text.roundT,
    "algo-rounds-label": text.rounds,
    "geometry-title": text.geometryTitle,
    "geometry-summary": text.geometrySummary,
    "geometry-primary-kicker": text.primaryLayout,
    "secondary-kicker": text.secondaryLayout,
    "scatter-one-2d-heading": text.projection2d,
    "scatter-two-2d-heading": text.projection2d,
    "scatter-one-3d-heading": text.projection3d,
    "scatter-two-3d-heading": text.projection3d,
    "scatter-one-3d-hint": text.interactionHint,
    "scatter-two-3d-hint": text.interactionHint,
    "code-kicker": text.code,
    "code-title": text.codeTitle,
    "code-desc": text.codeDesc,
  };
  Object.entries(mapping).forEach(([id, value]) => {
    const node = byId(id);
    if (node) node.textContent = value;
  });
  if (byId("apply-config")) byId("apply-config").textContent = text.apply;
  if (byId("reset-config")) byId("reset-config").textContent = text.reset;
  if (byId("dash-back-link")) byId("dash-back-link").textContent = text.docs;
  if (byId("dash-page-title")) byId("dash-page-title").textContent = text.dashboard;
  if (byId("algo-resample-btn")) byId("algo-resample-btn").textContent = text.resample;
  if (byId("code-copy-btn")) byId("code-copy-btn").textContent = text.codeCopy;
  if (byId("code-apply-btn")) byId("code-apply-btn").textContent = text.codeApply;
  if (byId("code-tab-python")) byId("code-tab-python").textContent = text.pythonTab;
  if (byId("code-tab-json")) byId("code-tab-json").textContent = text.jsonTab;
  if (byId("preset-load-btn")) byId("preset-load-btn").textContent = text.presetLoad;
  if (byId("preset-save-btn")) byId("preset-save-btn").textContent = text.presetSave;
  if (byId("preset-delete-btn")) byId("preset-delete-btn").textContent = text.presetDelete;
  if (byId("config-import-btn")) byId("config-import-btn").textContent = text.configImport;
  if (byId("config-export-btn")) byId("config-export-btn").textContent = text.configExport;
  // Refresh preset select default option text
  const presetSelect = byId("preset-select");
  if (presetSelect && presetSelect.options[0]) presetSelect.options[0].textContent = text.savedConfigs;
  byId("lang-en")?.classList.toggle("active", state.language === "en");
  byId("lang-zh")?.classList.toggle("active", state.language === "zh");
}

function renderSectionMenu() {
  const mount = byId("section-menu");
  if (!mount) return;
  mount.innerHTML = "";
  SECTION_ITEMS.forEach((section) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "section-button";
    button.title = pickText(section.hint);
    button.innerHTML = `<strong>${escapeHtml(pickText(section.label))}</strong>`;
    button.addEventListener("click", () => {
      byId(section.id)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    mount.appendChild(button);
  });
}

function renderMeta() {
  const payload = state.payload || buildFallbackPayload();
  byId("generated-at").textContent = formatDate(payload.generated_at);
  byId("active-env-label").textContent = pickText(ENV_LABELS[state.selectedEnv] || { en: state.selectedEnv, zh: state.selectedEnv });
  const origin = window.location.origin && window.location.origin !== "null" ? window.location.origin : "static file";
  byId("server-origin").textContent = origin;
  byId("storage-root").textContent = payload.storage_root || "storage/dashboard";
}

function renderEnvironmentSelector() {
  const select = byId("env-selector");
  if (!select) return;
  const environments = Object.keys((state.payload || {}).environments || {});
  select.innerHTML = "";
  environments.forEach((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = pickText(ENV_LABELS[name] || { en: name, zh: name });
    option.selected = name === state.selectedEnv;
    select.appendChild(option);
  });
}

const PRIOR_ROLES = [
  { key: "theta_distribution", paramsKey: "theta_distribution_params", label: { en: "Theta prior", zh: "Theta 先验" } },
  { key: "context_distribution", paramsKey: "context_distribution_params", label: { en: "Context prior", zh: "Context 先验" } },
  { key: "item_distribution", paramsKey: "item_distribution_params", label: { en: "Item prior", zh: "Item 先验" } },
];

function defaultDistributionParams(catalog, distName) {
  const meta = (catalog || {})[distName] || {};
  return deepClone(meta.default_params || {});
}

function geometryPriorTargets(envKey) {
  if (envKey === "contextual") {
    const config = (((state.config || {}).environments || {}).contextual) || {};
    const multiUser = (parseInt(config.n_users) || 1) > 1;
    if (multiUser) {
      return { "scatter-one-prior": "theta_distribution", "scatter-two-prior": "item_distribution" };
    }
    return { "scatter-one-prior": "theta_distribution", "scatter-two-prior": "context_distribution" };
  }
  if (envKey === "real_data") {
    const config = (((state.config || {}).environments || {}).real_data) || {};
    if (config.data_source === "synthetic") {
      return { "scatter-one-prior": "theta_distribution", "scatter-two-prior": "item_distribution" };
    }
    return {};
  }
  return {};
}

function buildPriorEditor(role, config, catalog) {
  const distName = config[role.key];
  if (!distName) return null;

  const meta = catalog[distName] || {};
  const localized = DISTRIBUTION_I18N[meta.title || distName] || {};
  const title = pickText(localized.title || { en: meta.title || distName, zh: `${meta.title || distName}` });
  const summary = pickText(localized.summary || { en: meta.summary || "", zh: meta.summary || "" });
  const params = config[role.paramsKey] || {};

  const card = document.createElement("div");
  card.className = "catalog-chip";

  const head = document.createElement("div");
  head.className = "catalog-chip-head";

  const labelWrap = document.createElement("div");
  labelWrap.className = "catalog-chip-label";

  const roleTag = document.createElement("span");
  roleTag.className = "catalog-chip-role";
  roleTag.textContent = pickText(role.label);

  const titleNode = document.createElement("strong");
  titleNode.className = "catalog-chip-title";
  titleNode.textContent = title;

  const help = document.createElement("button");
  help.type = "button";
  help.className = "catalog-help";
  help.textContent = "?";
  help.setAttribute("aria-expanded", "false");
  help.setAttribute("aria-label", state.language === "zh" ? "展开说明" : "Show explanation");

  labelWrap.appendChild(roleTag);
  labelWrap.appendChild(titleNode);
  head.appendChild(labelWrap);
  head.appendChild(help);
  card.appendChild(head);

  const summaryNode = document.createElement("div");
  summaryNode.className = "catalog-chip-summary";
  summaryNode.hidden = true;
  summaryNode.textContent = summary || meta.summary || "";
  card.appendChild(summaryNode);

  const editor = document.createElement("div");
  editor.className = "catalog-chip-editor";

  const selectField = document.createElement("label");
  selectField.className = "catalog-editor-field";
  const selectLabel = document.createElement("span");
  selectLabel.textContent = state.language === "zh" ? "分布选择" : "Distribution";
  const select = document.createElement("select");
  select.className = "field-select catalog-select";
  Object.entries(catalog)
    .sort(([left], [right]) => left.localeCompare(right))
    .forEach(([optionValue, optionMeta]) => {
      const option = document.createElement("option");
      const optionLocalized = DISTRIBUTION_I18N[optionMeta.title || optionValue] || {};
      option.value = optionValue;
      option.textContent = pickText(optionLocalized.title || { en: optionMeta.title || optionValue, zh: `${optionMeta.title || optionValue}` });
      option.selected = optionValue === distName;
      select.appendChild(option);
    });
  select.addEventListener("change", () => {
    state.config.environments[state.selectedEnv][role.key] = select.value;
    state.config.environments[state.selectedEnv][role.paramsKey] = defaultDistributionParams(catalog, select.value);
    setStatus(state.language === "zh" ? "已切换分布并载入默认参数" : "Distribution changed and default params loaded.");
    renderDistributionCatalog();
  });
  selectField.appendChild(selectLabel);
  selectField.appendChild(select);

  const jsonField = document.createElement("label");
  jsonField.className = "catalog-editor-field";
  const jsonLabel = document.createElement("span");
  jsonLabel.textContent = state.language === "zh" ? "参数 JSON" : "Params JSON";
  const textarea = document.createElement("textarea");
  textarea.className = "field-json catalog-json";
  textarea.rows = 3;
  textarea.value = JSON.stringify(params, null, 2);
  textarea.addEventListener("change", () => {
    try {
      state.config.environments[state.selectedEnv][role.paramsKey] = JSON.parse(textarea.value || "{}");
      setStatus(UI_TEXT[state.language].jsonParsed);
      renderDistributionCatalog();
    } catch (error) {
      setStatus(`${UI_TEXT[state.language].invalidJson}: ${role.paramsKey}`, true);
    }
  });
  jsonField.appendChild(jsonLabel);
  jsonField.appendChild(textarea);

  editor.appendChild(selectField);
  editor.appendChild(jsonField);
  card.appendChild(editor);

  help.addEventListener("click", () => {
    const expanded = help.getAttribute("aria-expanded") === "true";
    help.setAttribute("aria-expanded", expanded ? "false" : "true");
    summaryNode.hidden = expanded;
  });

  return card;
}

function renderDistributionCatalog() {
  const mount = byId("distribution-catalog");
  if (!mount) return;
  mount.innerHTML = "";
  const config = (((state.config || {}).environments || {})[state.selectedEnv]) || {};
  const catalog = (state.payload || {}).distribution_catalog || {};
  [
    { key: "theta_distribution", paramsKey: "theta_distribution_params", label: { en: "Theta prior", zh: "Theta 先验" } },
    { key: "context_distribution", paramsKey: "context_distribution_params", label: { en: "Context prior", zh: "Context 先验" } },
    { key: "item_distribution", paramsKey: "item_distribution_params", label: { en: "Item prior", zh: "Item 先验" } },
  ].forEach((role) => {
    const distName = config[role.key];
    if (!distName) return;
    const meta = catalog[distName] || {};
    const localized = DISTRIBUTION_I18N[meta.title || distName] || {};
    const title = pickText(localized.title || { en: meta.title || distName, zh: `${meta.title || distName}` });
    const summary = pickText(localized.summary || { en: meta.summary || "", zh: meta.summary || "" });
    const card = document.createElement("div");
    card.className = "catalog-chip";
    const params = config[role.paramsKey];
    card.innerHTML = `
      <div class="catalog-chip-head">
        <div class="catalog-chip-label">
          <span class="catalog-chip-role">${escapeHtml(pickText(role.label))}</span>
          <strong class="catalog-chip-title">${escapeHtml(title)}</strong>
        </div>
        <span class="catalog-help" title="${escapeHtml(summary || meta.summary || "")}">?</span>
      </div>
      ${params && Object.keys(params).length ? `<small class="catalog-chip-params">${escapeHtml(JSON.stringify(params))}</small>` : ""}
    `;
    mount.appendChild(card);
  });
}

function createField(field, value, envKey) {
  const wrap = document.createElement("label");
  wrap.className = "field-block";
  const label = document.createElement("span");
  label.textContent = pickText(FIELD_LABELS[field.key] || { en: field.label || field.key, zh: field.label || field.key });
  wrap.appendChild(label);

  if (field.type === "checkbox") {
    wrap.className = "field-block field-block--wide checkbox-row";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(value);
    input.addEventListener("change", () => {
      state.config.environments[envKey][field.key] = input.checked;
    });
    wrap.appendChild(input);
    return wrap;
  }

  if (field.type === "select") {
    const select = document.createElement("select");
    select.className = "field-select";
    (field.options || []).forEach((optionValue) => {
      const option = document.createElement("option");
      option.value = optionValue;
      option.textContent = optionValue;
      option.selected = optionValue === value;
      select.appendChild(option);
    });
    select.addEventListener("change", () => {
      state.config.environments[envKey][field.key] = select.value;
      // Apply preset values when preset changes
      if (field.key === "preset" && select.value !== "custom") {
        const presets = (state.payload || {}).presets || {};
        const presetValues = presets[select.value];
        if (presetValues) {
          Object.assign(state.config.environments[envKey], presetValues);
          state.config.environments[envKey].preset = select.value;
        }
      }
      renderControls();
      renderDistributionCatalog();
    });
    wrap.appendChild(select);
    return wrap;
  }

  if (field.type === "json") {
    wrap.classList.add("field-block--wide");
    const textarea = document.createElement("textarea");
    textarea.className = "field-json";
    textarea.rows = 4;
    textarea.value = JSON.stringify(value || {}, null, 2);
    textarea.addEventListener("change", () => {
      try {
        state.config.environments[envKey][field.key] = JSON.parse(textarea.value || "{}");
        setStatus(UI_TEXT[state.language].jsonParsed);
        renderDistributionCatalog();
      } catch (error) {
        setStatus(`${UI_TEXT[state.language].invalidJson}: ${field.key}`, true);
      }
    });
    wrap.appendChild(textarea);
    return wrap;
  }

  const input = document.createElement("input");
  input.className = "field-input";
  input.type = field.type === "number" ? "number" : "text";
  if (field.min !== undefined) input.min = field.min;
  if (field.max !== undefined) input.max = field.max;
  if (field.step !== undefined) input.step = field.step;
  input.value = value ?? "";
  input.addEventListener("change", () => {
    state.config.environments[envKey][field.key] = field.type === "number" ? Number(input.value) : input.value;
  });
  wrap.appendChild(input);
  return wrap;
}

function renderDistributionCatalog() {
  const mount = byId("distribution-catalog");
  if (!mount) return;
  mount.innerHTML = "";
  const config = (((state.config || {}).environments || {})[state.selectedEnv]) || {};
  const catalog = (state.payload || {}).distribution_catalog || {};

  PRIOR_ROLES.forEach((role) => {
    const distName = config[role.key];
    if (!distName) return;

    const meta = catalog[distName] || {};
    const localized = DISTRIBUTION_I18N[meta.title || distName] || {};
    const title = pickText(localized.title || { en: meta.title || distName, zh: `${meta.title || distName}` });
    const summary = pickText(localized.summary || { en: meta.summary || "", zh: meta.summary || "" });
    const params = config[role.paramsKey] || {};

    const card = document.createElement("div");
    card.className = "catalog-chip";

    const head = document.createElement("div");
    head.className = "catalog-chip-head";

    const labelWrap = document.createElement("div");
    labelWrap.className = "catalog-chip-label";

    const roleTag = document.createElement("span");
    roleTag.className = "catalog-chip-role";
    roleTag.textContent = pickText(role.label);

    const titleNode = document.createElement("strong");
    titleNode.className = "catalog-chip-title";
    titleNode.textContent = title;

    const help = document.createElement("button");
    help.type = "button";
    help.className = "catalog-help";
    help.textContent = "?";
    help.setAttribute("aria-expanded", "false");
    help.setAttribute("aria-label", state.language === "zh" ? "展开说明" : "Show explanation");

    labelWrap.appendChild(roleTag);
    labelWrap.appendChild(titleNode);
    head.appendChild(labelWrap);
    head.appendChild(help);
    card.appendChild(head);

    const summaryNode = document.createElement("div");
    summaryNode.className = "catalog-chip-summary";
    summaryNode.hidden = true;
    summaryNode.textContent = summary || meta.summary || "";
    card.appendChild(summaryNode);

    const editor = document.createElement("div");
    editor.className = "catalog-chip-editor";

    const selectField = document.createElement("label");
    selectField.className = "catalog-editor-field";
    const selectLabel = document.createElement("span");
    selectLabel.textContent = state.language === "zh" ? "分布选择" : "Distribution";
    const select = document.createElement("select");
    select.className = "field-select catalog-select";
    Object.entries(catalog)
      .sort(([left], [right]) => left.localeCompare(right))
      .forEach(([optionValue, optionMeta]) => {
        const option = document.createElement("option");
        const optionLocalized = DISTRIBUTION_I18N[optionMeta.title || optionValue] || {};
        option.value = optionValue;
        option.textContent = pickText(optionLocalized.title || { en: optionMeta.title || optionValue, zh: `${optionMeta.title || optionValue}` });
        option.selected = optionValue === distName;
        select.appendChild(option);
      });
    select.addEventListener("change", () => {
      state.config.environments[state.selectedEnv][role.key] = select.value;
      state.config.environments[state.selectedEnv][role.paramsKey] = defaultDistributionParams(catalog, select.value);
      setStatus(state.language === "zh" ? "已切换分布并载入默认参数" : "Distribution changed and default params loaded.");
      renderDistributionCatalog();
    });
    selectField.appendChild(selectLabel);
    selectField.appendChild(select);

    const jsonField = document.createElement("label");
    jsonField.className = "catalog-editor-field";
    const jsonLabel = document.createElement("span");
    jsonLabel.textContent = state.language === "zh" ? "参数 JSON" : "Params JSON";
    const textarea = document.createElement("textarea");
    textarea.className = "field-json catalog-json";
    textarea.rows = 3;
    textarea.value = JSON.stringify(params, null, 2);
    textarea.addEventListener("change", () => {
      try {
        state.config.environments[state.selectedEnv][role.paramsKey] = JSON.parse(textarea.value || "{}");
        setStatus(UI_TEXT[state.language].jsonParsed);
        renderDistributionCatalog();
      } catch (error) {
        setStatus(`${UI_TEXT[state.language].invalidJson}: ${role.paramsKey}`, true);
      }
    });
    jsonField.appendChild(jsonLabel);
    jsonField.appendChild(textarea);

    editor.appendChild(selectField);
    editor.appendChild(jsonField);
    card.appendChild(editor);

    help.addEventListener("click", () => {
      const expanded = help.getAttribute("aria-expanded") === "true";
      help.setAttribute("aria-expanded", expanded ? "false" : "true");
      summaryNode.hidden = expanded;
    });

    mount.appendChild(card);
  });
}

function shouldShowField(field, envConfig) {
  const condition = field.show_when;
  if (!condition) return true;
  const passes = Object.entries(condition).every(([key, allowed]) => {
    const current = envConfig[key];
    return Array.isArray(allowed) ? allowed.includes(current) : current === allowed;
  });
  if (!passes) return false;
  // Extra: hide decomposition/target_dim when precomputed mode for npy sources
  if ((field.key === "decomposition_method" || field.key === "target_dim") &&
      envConfig.feature_mode === "precomputed" &&
      ["movielens_npy", "yelp_npy"].includes(envConfig.data_source)) {
    return false;
  }
  return true;
}

function renderControls() {
  const mount = byId("dynamic-controls");
  if (!mount) return;
  byId("global-seed").value = String((state.config || {}).seed ?? "");
  mount.innerHTML = "";
  const schema = (((state.payload || {}).controls || {}).schema || {})[state.selectedEnv] || [];
  const envConfig = (((state.config || {}).environments || {})[state.selectedEnv]) || {};
  const hiddenKeys = new Set(PRIOR_ROLES.flatMap((role) => [role.key, role.paramsKey]));
  schema
    .filter((field) => !hiddenKeys.has(field.key) && shouldShowField(field, envConfig))
    .forEach((field) => {
      const el = createField(field, envConfig[field.key], state.selectedEnv);
      mount.appendChild(el);
    });
  renderCodePanel();
}

function renderDistributionCatalog() {
  const mount = byId("distribution-catalog");
  if (mount) mount.innerHTML = "";

  ["scatter-one-prior", "scatter-two-prior"].forEach((id) => {
    const slot = byId(id);
    if (slot) slot.innerHTML = "";
  });

  const config = (((state.config || {}).environments || {})[state.selectedEnv]) || {};
  const catalog = (state.payload || {}).distribution_catalog || {};
  const targets = geometryPriorTargets(state.selectedEnv);

  Object.entries(targets).forEach(([mountId, roleKey]) => {
    const role = PRIOR_ROLES.find((item) => item.key === roleKey);
    const slot = byId(mountId);
    if (!role || !slot) return;
    const card = buildPriorEditor(role, config, catalog);
    if (card) slot.appendChild(card);
  });
}

function renderList(mountId, values) {
  const mount = byId(mountId);
  if (!mount) return;
  mount.innerHTML = "";
  values.forEach((value) => {
    const item = document.createElement("li");
    item.innerHTML = pickText(value);
    mount.appendChild(item);
  });
}

function pointIndexFromLabel(label) {
  const match = String(label || "").match(/(\d+)(?!.*\d)/);
  return match ? Number(match[1]) : null;
}

function pointShortLabel(point) {
  const index = pointIndexFromLabel(point?.label);
  return index == null ? String(point?.label || "") : String(index);
}

function parseFocusQuery(query) {
  const raw = String(query || "").trim();
  if (!raw) return new Set();
  const normalized = raw.startsWith("[") && raw.endsWith("]") ? raw.slice(1, -1) : raw;
  return new Set(
    normalized
      .split(/[\s,，]+/)
      .map((token) => token.trim())
      .filter(Boolean)
      .map((token) => token.replace(/,$/, ""))
      .map((token) => Number(token))
      .filter((value) => Number.isInteger(value) && value >= 0)
  );
}

function focusLabelsForPoints(points, focusSet) {
  if (!focusSet?.size) return [];
  return points
    .filter((point) => focusSet.has(pointIndexFromLabel(point.label)))
    .map((point) => point.label);
}

function renderFormulaBlock(environmentKey, environmentData) {
  const formula = EXPLORER_FORMULAS[environmentKey];
  const formulaBlock = byId("formula-block");
  const notesBlock = byId("formula-notes");
  if (!formula || !formulaBlock || !notesBlock) return;
  const mathSupported = Boolean(window.MathJax && typeof window.MathJax.typesetPromise === "function");
  formulaBlock.innerHTML = mathSupported
    ? `<div class="formula-surface">\\[${formula.equation}\\]</div>`
    : `<div class="formula-surface"><p class="formula-fallback">${escapeHtml(UI_TEXT[state.language].formulaFallback)}</p><pre class="formula-raw">${escapeHtml(
        formula.equation
      )}</pre></div>`;
  const notes = [...formula.notes[state.language]];
  const params = environmentData.params || {};
  ["theta_distribution", "context_distribution", "item_distribution"].forEach((key) => {
    if (params[key]) notes.push(`${key}: ${params[key]}`);
  });
  notesBlock.innerHTML = notes.map((note) => `<div class="formula-note">${escapeHtml(note)}</div>`).join("");
}

function renderScatterPlot(mountId, points, legend, emptyText, options = {}) {
  const mount = byId(mountId);
  if (!mount) return;
  if (!points || !points.length) {
    mount.innerHTML = `<div class="plot-empty">${escapeHtml(emptyText || UI_TEXT[state.language].noScatter)}</div>`;
    return;
  }
  const focusSet = options.focusSet || new Set();
  const width = 980;
  const height = 430;
  const pad = 38;
  const xs = points.map((point) => Number(point.x) || 0);
  const ys = points.map((point) => Number(point.y) || 0);
  const [minX, maxX] = scaleDomain(xs);
  const [minY, maxY] = scaleDomain(ys);
  const projectX = (value) => pad + ((value - minX) / (maxX - minX || 1)) * (width - pad * 2);
  const projectY = (value) => height - pad - ((value - minY) / (maxY - minY || 1)) * (height - pad * 2);
  const dots = points
    .map((point) => {
      const label = `${point.label}: (${Number(point.x).toFixed(2)}, ${Number(point.y).toFixed(2)})`;
      const highlighted = focusSet.has(pointIndexFromLabel(point.label));
      const cx = projectX(point.x).toFixed(2);
      const cy = projectY(point.y).toFixed(2);
      return `
        <g>
          <circle cx="${cx}" cy="${cy}" r="${highlighted ? "7.2" : "5.2"}" fill="${colorForGroup(point.group)}" fill-opacity="0.92" ${
            highlighted ? 'stroke="rgba(255,255,255,0.95)" stroke-width="1.8"' : ""
          }>
            <title>${escapeHtml(label)}</title>
          </circle>
          ${highlighted ? `<text x="${Number(cx) + 8}" y="${Number(cy) - 8}" fill="rgba(255,255,255,0.96)" font-size="13" font-weight="700">${escapeHtml(pointShortLabel(point))}</text>` : ""}
        </g>
      `;
    })
    .join("");
  const legendHtml =
    options.showLegend === false
      ? ""
      : Object.entries(legend || {})
          .map(
            ([group, label]) =>
              `<span class="legend-pill" style="border:1px solid ${colorForGroup(group)}55;color:${colorForGroup(group)}">${escapeHtml(label)}</span>`
          )
          .join("");
  mount.innerHTML = `
    <svg class="scatter-svg" viewBox="0 0 ${width} ${height}" role="img">
      <rect x="0" y="0" width="${width}" height="${height}" rx="20" fill="rgba(6, 18, 29, 0.95)"></rect>
      <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}" stroke="rgba(255,255,255,0.14)" stroke-width="1.4"></line>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${height - pad}" stroke="rgba(255,255,255,0.14)" stroke-width="1.4"></line>
      ${dots}
    </svg>
    ${legendHtml ? `<div class="plot-caption">${legendHtml}</div>` : ""}
  `;
}

function buildGeometryPoints(scatter, dimension, method, sampleSize) {
  const geometry = scatter?.geometry;
  if (!geometry) return [];
  const key = dimension === 3 ? "projection_3d" : "projection_2d";
  return (geometry[key]?.[method] || []).slice(0, sampleSize);
}

function supports3DGeometry(geometry) {
  return Boolean(geometry?.supports_3d && Object.keys(geometry?.projection_3d || {}).length);
}

function ensureGeometryPref(slot, geometry) {
  if (!geometry) return null;
  if (!state.geometryPrefs[slot]) {
    state.geometryPrefs[slot] = {
      sampleSize: geometry.default_sample_size || geometry.point_count || 0,
      projection2d: "pca",
      projection3d: "pca",
      focusQuery: "",
    };
  }
  const pref = state.geometryPrefs[slot];
  const options = geometry.sample_options || [];
  if (!options.includes(pref.sampleSize)) pref.sampleSize = geometry.default_sample_size || options[options.length - 1] || 0;
  if (!(pref.projection2d in (geometry.projection_2d || {}))) pref.projection2d = "pca";
  if (supports3DGeometry(geometry)) {
    if (!(pref.projection3d in (geometry.projection_3d || {}))) pref.projection3d = "pca";
  } else {
    pref.projection3d = null;
  }
  return pref;
}

function renderGeometryToolbar(slot, scatter) {
  const mount = byId(`${slot}-toolbar`);
  if (!mount) return;
  const geometry = scatter?.geometry;
  mount.innerHTML = "";
  if (!geometry) {
    mount.innerHTML = `<p class="geometry-plot-note">${escapeHtml(UI_TEXT[state.language].noGeometry)}</p>`;
    return;
  }
  const pref = ensureGeometryPref(slot, geometry);
  const fields = [
    {
      label: UI_TEXT[state.language].sampleCount,
      value: pref.sampleSize,
      options: geometry.sample_options || [],
      onChange: (value) => {
        pref.sampleSize = Number(value);
        renderGeometryCard(slot, scatter);
      },
    },
    {
      label: UI_TEXT[state.language].projection2dMethod,
      value: pref.projection2d,
      options: Object.keys(geometry.projection_2d || {}),
      labelMap: PROJECTION_OPTIONS_2D,
      onChange: (value) => {
        pref.projection2d = value;
        renderGeometryCard(slot, scatter);
      },
    },
  ];
  if (supports3DGeometry(geometry)) {
    fields.push({
      label: UI_TEXT[state.language].projection3dMethod,
      value: pref.projection3d,
      options: Object.keys(geometry.projection_3d || {}),
      labelMap: PROJECTION_OPTIONS_3D,
      onChange: (value) => {
        pref.projection3d = value;
        renderGeometryCard(slot, scatter);
      },
    });
  }
  fields.forEach((field) => {
    const wrap = document.createElement("label");
    wrap.className = "geometry-toolbar-field";
    const span = document.createElement("span");
    span.textContent = field.label;
    const select = document.createElement("select");
    select.className = "field-select";
    field.options.forEach((optionValue) => {
      const option = document.createElement("option");
      option.value = optionValue;
      option.textContent = pickText(field.labelMap?.[optionValue] || { en: optionValue, zh: optionValue });
      option.selected = String(optionValue) === String(field.value);
      select.appendChild(option);
    });
    select.addEventListener("change", () => field.onChange(select.value));
    wrap.appendChild(span);
    wrap.appendChild(select);
    mount.appendChild(wrap);
  });

  const focusWrap = document.createElement("label");
  focusWrap.className = "geometry-toolbar-field geometry-toolbar-field--wide";
  const focusLabelRow = document.createElement("div");
  focusLabelRow.className = "geometry-toolbar-label";
  const focusLabel = document.createElement("span");
  focusLabel.textContent = UI_TEXT[state.language].focusArms;
  const focusHelp = document.createElement("span");
  focusHelp.className = "geometry-help";
  focusHelp.textContent = "?";
  focusHelp.title = UI_TEXT[state.language].focusArmsHint;
  const focusInput = document.createElement("input");
  focusInput.type = "text";
  focusInput.className = "geometry-focus-input";
  focusInput.placeholder = UI_TEXT[state.language].focusArmsPlaceholder;
  focusInput.value = pref.focusQuery || "";
  focusInput.title = UI_TEXT[state.language].focusArmsHint;
  const syncFocus = () => {
    pref.focusQuery = focusInput.value;
    renderGeometryCard(slot, scatter);
  };
  focusInput.addEventListener("change", syncFocus);
  focusInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") syncFocus();
  });
  focusLabelRow.appendChild(focusLabel);
  focusLabelRow.appendChild(focusHelp);
  focusWrap.appendChild(focusLabelRow);
  focusWrap.appendChild(focusInput);
  mount.appendChild(focusWrap);
}

function get3DViewState(slot) {
  if (!state.geometryViews[slot]) state.geometryViews[slot] = { rotX: -0.55, rotY: 0.75, zoom: 1.15 };
  return state.geometryViews[slot];
}

function draw3DScatter(canvas, points, slot, options = {}) {
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * ratio));
  canvas.height = Math.max(1, Math.floor(rect.height * ratio));
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.fillStyle = "rgba(6, 18, 29, 0.96)";
  ctx.fillRect(0, 0, rect.width, rect.height);

  if (!points || !points.length) {
    ctx.fillStyle = "rgba(255,255,255,0.75)";
    ctx.font = "16px Segoe UI";
    ctx.fillText(UI_TEXT[state.language].noScatter, 20, 36);
    return;
  }

  const view = get3DViewState(slot);
  const centerX = rect.width / 2;
  const centerY = rect.height / 2;
  const xs = points.map((point) => Number(point.x) || 0);
  const ys = points.map((point) => Number(point.y) || 0);
  const zs = points.map((point) => Number(point.z) || 0);
  const meanX = xs.reduce((sum, value) => sum + value, 0) / xs.length;
  const meanY = ys.reduce((sum, value) => sum + value, 0) / ys.length;
  const meanZ = zs.reduce((sum, value) => sum + value, 0) / zs.length;
  const scale = Math.max(
    1e-6,
    ...points.map((point) =>
      Math.max(Math.abs((point.x || 0) - meanX), Math.abs((point.y || 0) - meanY), Math.abs((point.z || 0) - meanZ))
    )
  );
  const cosY = Math.cos(view.rotY);
  const sinY = Math.sin(view.rotY);
  const cosX = Math.cos(view.rotX);
  const sinX = Math.sin(view.rotX);
  const camera = 3.2;

  const rotated = points
    .map((point) => {
      const x0 = ((Number(point.x) || 0) - meanX) / scale;
      const y0 = ((Number(point.y) || 0) - meanY) / scale;
      const z0 = ((Number(point.z) || 0) - meanZ) / scale;
      const x1 = x0 * cosY + z0 * sinY;
      const z1 = -x0 * sinY + z0 * cosY;
      const y1 = y0 * cosX - z1 * sinX;
      const z2 = y0 * sinX + z1 * cosX;
      const perspective = view.zoom * (camera / (camera - z2));
      return {
        point,
        z: z2,
        x: centerX + x1 * perspective * rect.width * 0.22,
        y: centerY - y1 * perspective * rect.height * 0.22,
        radius: Math.max(2.2, 4.2 * perspective),
      };
    })
    .sort((a, b) => a.z - b.z);

  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(24, rect.height - 24);
  ctx.lineTo(rect.width - 24, rect.height - 24);
  ctx.moveTo(24, rect.height - 24);
  ctx.lineTo(24, 24);
  ctx.stroke();

  const focusSet = options.focusSet || new Set();
  rotated.forEach((item) => {
    const highlighted = focusSet.has(pointIndexFromLabel(item.point.label));
    ctx.beginPath();
    ctx.fillStyle = colorForGroup(item.point.group);
    ctx.globalAlpha = highlighted ? 0.96 : 0.78;
    ctx.arc(item.x, item.y, item.radius, 0, Math.PI * 2);
    ctx.fill();
    if (highlighted) {
      ctx.strokeStyle = "rgba(255,255,255,0.96)";
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ctx.fillStyle = "rgba(255,255,255,0.96)";
      ctx.font = "700 13px Segoe UI";
      ctx.fillText(pointShortLabel(item.point), item.x + item.radius + 6, item.y - item.radius - 4);
    }
    ctx.globalAlpha = 1;
  });
}

function redrawGeometry3D(slot, scatter = state.geometryData[slot]) {
  const canvas = byId(`${slot}-3d`);
  if (!canvas || !scatter?.geometry) return;
  const pref = ensureGeometryPref(slot, scatter.geometry);
  if (!pref || !supports3DGeometry(scatter.geometry) || !pref.projection3d) return;
  draw3DScatter(canvas, buildGeometryPoints(scatter, 3, pref.projection3d, pref.sampleSize), slot, {
    focusSet: parseFocusQuery(pref.focusQuery),
  });
}

function bind3DCanvas(slot) {
  const canvas = byId(`${slot}-3d`);
  if (!canvas || canvas.dataset.bound === "1") return;
  canvas.dataset.bound = "1";
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  let rafId = 0;
  const rerender = () => {
    if (rafId) return;
    rafId = window.requestAnimationFrame(() => {
      rafId = 0;
      redrawGeometry3D(slot);
    });
  };

  canvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    lastX = event.clientX;
    lastY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    const view = get3DViewState(slot);
    view.rotY += (event.clientX - lastX) * 0.01;
    view.rotX += (event.clientY - lastY) * 0.01;
    lastX = event.clientX;
    lastY = event.clientY;
    rerender();
  });
  ["pointerup", "pointerleave", "pointercancel"].forEach((name) => {
    canvas.addEventListener((name), (event) => {
      dragging = false;
      if (event.pointerId !== undefined && canvas.hasPointerCapture?.(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
      }
    });
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const view = get3DViewState(slot);
    view.zoom = Math.max(0.55, Math.min(2.5, view.zoom + (event.deltaY > 0 ? -0.08 : 0.08)));
    rerender();
  });
}

function renderGeometryCard(slot, scatter) {
  state.geometryData[slot] = scatter;
  renderGeometryToolbar(slot, scatter);
  const canvas = byId(`${slot}-3d`);
  const threeDPanel = canvas?.closest(".geometry-panel");
  if (!scatter?.geometry) {
    renderScatterPlot(`${slot}-2d`, [], {}, UI_TEXT[state.language].noGeometry);
    if (canvas) draw3DScatter(canvas, [], slot);
    if (threeDPanel) threeDPanel.hidden = false;
    if (byId(`${slot}-legend`)) byId(`${slot}-legend`).innerHTML = "";
    return;
  }
  const geometry = scatter.geometry;
  const pref = ensureGeometryPref(slot, geometry);
  const show3D = supports3DGeometry(geometry);
  const focusSet = parseFocusQuery(pref.focusQuery);
  const points2d = buildGeometryPoints(scatter, 2, pref.projection2d, pref.sampleSize);
  const points3d = show3D ? buildGeometryPoints(scatter, 3, pref.projection3d, pref.sampleSize) : [];
  if (threeDPanel) threeDPanel.hidden = !show3D;
  renderScatterPlot(
    `${slot}-2d`,
    points2d,
    geometry.legend,
    UI_TEXT[state.language].noGeometry,
    { focusSet, showLegend: false }
  );
  if (canvas && show3D) {
    bind3DCanvas(slot);
    draw3DScatter(canvas, points3d, slot, { focusSet });
  }
  if (byId(`${slot}-legend`)) {
    const focusedLabels = focusLabelsForPoints(show3D ? points3d : points2d, focusSet);
    byId(`${slot}-legend`).innerHTML = focusedLabels.length
      ? focusedLabels.map((label) => `<span class="geometry-focus-chip">${escapeHtml(label)}</span>`).join("")
      : `<p class="geometry-focus-empty">${escapeHtml(UI_TEXT[state.language].focusArmsHint)}</p>`;
  }
}

function renderBarChart(mountId, chart) {
  const mount = byId(mountId);
  if (!mount) return;
  if (!chart?.bars?.length) {
    mount.innerHTML = `<div class="plot-empty">${escapeHtml(UI_TEXT[state.language].noBar)}</div>`;
    return;
  }
  const maxAbs = Math.max(...chart.bars.map((bar) => Math.abs(bar.value)), 1e-6);
  mount.innerHTML = `
    <div class="bar-stack">
      ${chart.bars
        .map((bar, index) => {
          const width = (Math.abs(bar.value) / maxAbs) * 50;
          const positive = bar.value >= 0;
          return `
            <div class="bar-row">
              <div class="bar-label">${escapeHtml(bar.label)}</div>
              <div class="bar-track">
                <div class="bar-zero"></div>
                <div class="bar-fill ${positive ? "positive" : "negative"}" style="${
                  positive ? `left:50%;width:${width}%` : `left:${50 - width}%;width:${width}%`
                };background:${PALETTE[index % PALETTE.length]}"></div>
              </div>
              <div class="bar-value">${escapeHtml(formatValue(bar.value))}</div>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function heatColor(value, min, max) {
  const safeValue = Number.isFinite(value) ? value : 0;
  if (safeValue >= 0) {
    const ratio = safeValue / (max || 1);
    return `rgba(70, 197, 183, ${0.12 + ratio * 0.78})`;
  }
  const ratio = (0 - safeValue) / (0 - (min || -1) || 1);
  return `rgba(240, 125, 98, ${0.12 + ratio * 0.78})`;
}

function renderHeatmap(mountId, heatmap) {
  const mount = byId(mountId);
  if (!mount) return;
  if (!heatmap?.values?.length) {
    mount.innerHTML = `<div class="plot-empty">${escapeHtml(UI_TEXT[state.language].noHeatmap)}</div>`;
    return;
  }
  const flat = heatmap.values.flat();
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  const header = `
    <div class="heatmap-row" style="--cols:${heatmap.cols.length}">
      <div class="heatmap-label"></div>
      ${heatmap.cols.map((col) => `<div class="heatmap-label">${escapeHtml(col)}</div>`).join("")}
    </div>
  `;
  const rows = heatmap.values
    .map(
      (row, rowIndex) => `
      <div class="heatmap-row" style="--cols:${heatmap.cols.length}">
        <div class="heatmap-label">${escapeHtml(heatmap.rows[rowIndex])}</div>
        ${row
          .map(
            (value) =>
              `<div class="heatmap-cell" style="background:${heatColor(value, min, max)}">${escapeHtml(Number(value).toFixed(2))}</div>`
          )
          .join("")}
      </div>`
    )
    .join("");
  mount.innerHTML = `<div class="heatmap-table">${header}${rows}</div>`;
}

function renderSummaryPills(mountId, summary) {
  const mount = byId(mountId);
  if (!mount) return;
  mount.innerHTML = "";
  Object.entries(summary || {}).forEach(([key, value]) => {
    const card = document.createElement("div");
    card.className = "summary-pill";
    card.innerHTML = `<span>${escapeHtml(key.replaceAll("_", " "))}</span><strong>${escapeHtml(formatValue(value))}</strong>`;
    mount.appendChild(card);
  });
}

const PIPELINE_METRIC_LABELS = {
  sampled_items: { en: "sampled", zh: "采样点" },
  total_items: { en: "items", zh: "物品数" },
  item_dim: { en: "item dim", zh: "物品维度" },
  n_users: { en: "users", zh: "用户数" },
  n_interactions: { en: "interactions", zh: "交互数" },
};

function titleCaseToken(value) {
  return String(value || "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function compactPipelineValue(value) {
  if (value == null) return "";
  const rendered = typeof value === "object" ? JSON.stringify(value) : formatValue(value);
  return rendered.length > 34 ? `${rendered.slice(0, 31)}...` : rendered;
}

function pipelineStageLabel(stage, index) {
  if (state.language === "zh") {
    return stage === "load" ? `加载 ${index + 1}` : `变换 ${index + 1}`;
  }
  return `${stage || "step"} ${index + 1}`;
}

function pipelineStepNote(step) {
  if (state.language === "zh") {
    return step.stage === "load" ? "生成原始 bundle，并记录初始统计。" : "应用一次纯变换，并对输出 bundle 重新做摘要。";
  }
  return step.stage === "load"
    ? "Build the raw bundle and snapshot its starting statistics."
    : "Apply one pure transform and summarize the resulting bundle again.";
}

function pipelineKeyMetrics(summary) {
  const keys = ["n_users", "n_items", "user_dim", "item_dim", "n_interactions"];
  return keys
    .filter((key) => key in (summary || {}))
    .map((key) => {
      const label = state.language === "zh" ? titleCaseToken(key).replace("N ", "") : key.replaceAll("_", " ");
      return `<span class="pipe-mini-pill"><strong>${escapeHtml(formatValue(summary[key]))}</strong><span>${escapeHtml(label)}</span></span>`;
    })
    .join("");
}

function renderPipelineScatter(mountId, scatter, tone) {
  const mount = byId(mountId);
  if (!mount) return;
  const points = scatter?.points || [];
  if (!points.length) {
    mount.innerHTML = `<div class="plot-empty">${escapeHtml(UI_TEXT[state.language].noScatter)}</div>`;
    return;
  }

  const width = 920;
  const height = 350;
  const padX = 52;
  const padY = 34;
  const xs = points.map((point) => Number(point.x) || 0);
  const ys = points.map((point) => Number(point.y) || 0);
  const [minX, maxX] = scaleDomain(xs, 0.14);
  const [minY, maxY] = scaleDomain(ys, 0.14);
  const projectX = (value) => padX + ((value - minX) / (maxX - minX || 1)) * (width - padX * 2);
  const projectY = (value) => height - padY - ((value - minY) / (maxY - minY || 1)) * (height - padY * 2);
  const toneColor = tone === "after" ? "#c94c1e" : "#0a8a7e";
  const toneFill = tone === "after" ? "rgba(201, 76, 30, 0.14)" : "rgba(10, 138, 126, 0.14)";
  const centroidX = xs.reduce((sum, value) => sum + value, 0) / xs.length;
  const centroidY = ys.reduce((sum, value) => sum + value, 0) / ys.length;
  const zeroX = minX <= 0 && maxX >= 0 ? projectX(0) : null;
  const zeroY = minY <= 0 && maxY >= 0 ? projectY(0) : null;

  const gridLinesX = Array.from({ length: 5 }, (_, index) => {
    const x = padX + ((width - padX * 2) / 4) * index;
    return `<line x1="${x}" y1="${padY}" x2="${x}" y2="${height - padY}" class="pipeline-grid-line"></line>`;
  }).join("");
  const gridLinesY = Array.from({ length: 5 }, (_, index) => {
    const y = padY + ((height - padY * 2) / 4) * index;
    return `<line x1="${padX}" y1="${y}" x2="${width - padX}" y2="${y}" class="pipeline-grid-line"></line>`;
  }).join("");

  const dots = points
    .map((point) => {
      const cx = projectX(point.x).toFixed(2);
      const cy = projectY(point.y).toFixed(2);
      const label = `${point.label}: (${Number(point.x).toFixed(2)}, ${Number(point.y).toFixed(2)})`;
      return `
        <g>
          <circle cx="${cx}" cy="${cy}" r="7.2" fill="${toneFill}"></circle>
          <circle cx="${cx}" cy="${cy}" r="3.3" fill="${toneColor}" fill-opacity="0.92">
            <title>${escapeHtml(label)}</title>
          </circle>
        </g>
      `;
    })
    .join("");

  const statsHtml = Object.entries(scatter?.stats || {})
    .map(([key, value]) => {
      const label = pickText(PIPELINE_METRIC_LABELS[key] || { en: key.replaceAll("_", " "), zh: key.replaceAll("_", " ") });
      return `<span class="pipeline-stat-pill"><strong>${escapeHtml(formatValue(value))}</strong><span>${escapeHtml(label)}</span></span>`;
    })
    .join("");

  const legendText = Object.values(scatter?.legend || {})[0] || "";
  const note =
    tone === "after"
      ? pickText({ en: "Final item geometry after the complete transform chain.", zh: "完整变换链结束后的 Item 几何结构。" })
      : pickText({ en: "Raw item geometry before any transform is applied.", zh: "任何变换生效之前的原始 Item 几何结构。" });

  mount.innerHTML = `
    <div class="pipeline-visual-meta">${statsHtml}</div>
    <div class="pipeline-plot-shell">
      <svg class="pipeline-scatter-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(pickText(scatter?.title))}">
        <rect x="0" y="0" width="${width}" height="${height}" rx="22" class="pipeline-plot-bg"></rect>
        ${gridLinesX}
        ${gridLinesY}
        ${zeroX === null ? "" : `<line x1="${zeroX}" y1="${padY}" x2="${zeroX}" y2="${height - padY}" class="pipeline-zero-line"></line>`}
        ${zeroY === null ? "" : `<line x1="${padX}" y1="${zeroY}" x2="${width - padX}" y2="${zeroY}" class="pipeline-zero-line"></line>`}
        <rect x="${padX}" y="${padY}" width="${width - padX * 2}" height="${height - padY * 2}" rx="18" class="pipeline-frame-line"></rect>
        ${dots}
        <circle cx="${projectX(centroidX).toFixed(2)}" cy="${projectY(centroidY).toFixed(2)}" r="8.5" class="pipeline-centroid-ring"></circle>
        <circle cx="${projectX(centroidX).toFixed(2)}" cy="${projectY(centroidY).toFixed(2)}" r="3.2" fill="${toneColor}"></circle>
        <text x="${padX}" y="20" class="pipeline-axis-label">PC2</text>
        <text x="${width - padX}" y="${height - 10}" text-anchor="end" class="pipeline-axis-label">PC1</text>
      </svg>
    </div>
    <div class="pipeline-visual-foot">
      <div class="pipeline-visual-copy">
        <p>${escapeHtml(note)}</p>
        <small>${escapeHtml(legendText)}</small>
      </div>
    </div>
  `;
}

function renderPipeline() {
  const pipeline = (state.payload || {}).pipeline || {};
  byId("pipeline-title").textContent = pickText(pipeline.title);
  byId("pipeline-summary").textContent = pickText(pipeline.summary);
  const explainMount = byId("pipeline-explain");
  if (explainMount) {
    explainMount.innerHTML = (pipeline.explanation || [])
      .map((item) => `<li>${escapeHtml(pickText(item))}</li>`)
      .join("");
  }
  renderSummaryPills("pipeline-final-summary", pipeline.final_summary || {});

  const stepsMount = byId("pipeline-steps");
  stepsMount.innerHTML = "";
  const steps = pipeline.steps || [];
  steps.forEach((step, index) => {
    if (index > 0) {
      const arrow = document.createElement("div");
      arrow.className = "pipeline-step-arrow";
      arrow.innerHTML = "\u25BC";
      stepsMount.appendChild(arrow);
    }
    const card = document.createElement("article");
    card.className = "pipeline-step";
    card.dataset.stage = step.stage || "step";
    const kwargs = Object.entries(step.kwargs || {})
      .map(([key, value]) => `<span class="pipe-arg-pill"><strong>${escapeHtml(titleCaseToken(key))}</strong><span>${escapeHtml(compactPipelineValue(value))}</span></span>`)
      .join("");
    const metrics = pipelineKeyMetrics(step.summary || {});
    const shapeChange = step.summary
      ? `<span class="pipe-shape-badge">${step.summary.n_users || "?"}u \u00d7 ${step.summary.n_items || "?"}i \u00d7 ${step.summary.item_dim || "?"}d</span>`
      : "";
    card.innerHTML = `
      <div class="pipe-step-top">
        <span class="pipe-step-index">${String(index + 1).padStart(2, "0")}</span>
        <div class="pipe-step-header">
          <span class="pipe-step-stage">${escapeHtml(pipelineStageLabel(step.stage, index))}${shapeChange}</span>
          <span class="pipe-step-name">${escapeHtml(titleCaseToken(step.name || ""))}</span>
        </div>
      </div>
      ${metrics ? `<div class="pipe-step-metrics">${metrics}</div>` : ""}
      ${kwargs ? `<div class="pipe-section"><p class="pipe-section-label">${escapeHtml(state.language === "zh" ? "关键参数" : "Key params")}</p><div class="pipe-arg-list">${kwargs}</div></div>` : ""}
    `;
    stepsMount.appendChild(card);
  });

  const scatterOne = (pipeline.scatters || [])[0];
  const scatterTwo = (pipeline.scatters || [])[1];
  byId("pipeline-scatter-one-title").textContent = pickText(scatterOne?.title);
  byId("pipeline-scatter-two-title").textContent = pickText(scatterTwo?.title);
  renderPipelineScatter("pipeline-scatter-one", scatterOne, "before");
  renderPipelineScatter("pipeline-scatter-two", scatterTwo, "after");
}

function renderExplorer() {
  const env = ((state.payload || {}).environments || {})[state.selectedEnv];
  if (!env) return;
  byId("env-title").textContent = pickText(env.title);
  byId("env-tagline").innerHTML = pickText(env.tagline);
  byId("env-summary").innerHTML = pickText(env.summary);
  renderFormulaBlock(state.selectedEnv, env);
  renderList("flow-list", env.flow || []);
  renderList("notes-list", env.notes || []);

  const scatterOne = (env.scatters || [])[0];
  const scatterTwo = (env.scatters || [])[1];
  const bar = (env.bars || [])[0];
  const heatmap = (env.heatmaps || [])[0];
  const geometryCopy = GEOMETRY_COPY[state.selectedEnv] || {};
  const scatterTitles = geometryCopy.scatterTitles || {};

  if (byId("geometry-title")) byId("geometry-title").textContent = pickText(geometryCopy.title || { en: UI_TEXT.en.geometryTitle, zh: UI_TEXT.zh.geometryTitle });
  if (byId("geometry-summary")) {
    byId("geometry-summary").textContent = pickText(geometryCopy.summary || { en: UI_TEXT.en.geometrySummary, zh: UI_TEXT.zh.geometrySummary });
  }

  byId("scatter-one-title").textContent = pickText(scatterTitles.one || scatterOne?.title);
  byId("scatter-two-title").textContent = pickText(scatterTitles.two || scatterTwo?.title);
  byId("bar-title").textContent = pickText(bar?.title);
  byId("heatmap-title").textContent = pickText(heatmap?.title);

  renderGeometryCard("scatter-one", scatterOne);
  renderGeometryCard("scatter-two", scatterTwo);
  renderBarChart("bar-chart", bar);
  renderHeatmap("heatmap", heatmap);
  byId("param-dump").textContent = JSON.stringify(env.params || {}, null, 2);
}

function mulberry32(seed) {
  let value = seed | 0;
  return function () {
    value = (value + 0x6d2b79f5) | 0;
    let t = Math.imul(value ^ (value >>> 15), 1 | value);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function argmax(array) {
  return array.reduce((best, value, index) => (value > array[best] ? index : best), 0);
}

function currentAlgoParams() {
  return state.algo.params[state.algo.selected] || {};
}

function simulateAgentState(trueRewards, T, agentType, params, rng) {
  const n = trueRewards.length;
  const counts = new Array(n).fill(1);
  const sums = trueRewards.map((reward) => reward + (rng() - 0.5) * 0.12);

  for (let t = n + 1; t <= Math.max(T, n + 1); t += 1) {
    let scores = [];
    if (agentType === "egreedy") {
      if (rng() < params.epsilon) {
        const arm = Math.floor(rng() * n);
        counts[arm] += 1;
        sums[arm] += trueRewards[arm] + (rng() - 0.5) * 0.25;
        continue;
      }
      scores = counts.map((count, index) => sums[index] / count);
    } else if (agentType === "thompson") {
      scores = counts.map((count, index) => {
        const mean = sums[index] / count;
        const scale = params.v / Math.sqrt(count);
        return mean + scale * (rng() * 2 - 1) * 0.8;
      });
    } else {
      const coef = agentType === "linucb" ? params.alpha : params.c;
      scores = counts.map((count, index) => sums[index] / count + coef * Math.sqrt(Math.log(t) / count));
    }
    const arm = argmax(scores);
    counts[arm] += 1;
    sums[arm] += trueRewards[arm] + (rng() - 0.5) * 0.28;
  }

  const estimates = counts.map((count, index) => sums[index] / count);
  const auxiliary = counts.map((count) => {
    if (agentType === "egreedy") return params.epsilon;
    if (agentType === "thompson") return params.v / Math.sqrt(count);
    return (agentType === "linucb" ? params.alpha : params.c) * Math.sqrt(Math.log(Math.max(T, 2)) / count);
  });
  const scores = estimates.map((estimate, index) => (agentType === "egreedy" ? estimate : estimate + auxiliary[index]));
  return { counts, estimates, auxiliary, scores };
}

function renderAlgorithmParameterControls() {
  const mount = byId("algo-parameter-controls");
  if (!mount) return;
  const schema = ALGORITHM_SCHEMA[state.algo.selected];
  mount.innerHTML = "";
  schema.params.forEach((param) => {
    const card = document.createElement("div");
    card.className = "algo-param-card";
    const currentValue = state.algo.params[state.algo.selected][param.key];
    card.innerHTML = `
      <label>
        <span>${escapeHtml(pickText(param.label))}</span>
        <strong>${escapeHtml(Number(currentValue).toFixed(param.step < 0.1 ? 2 : 1))}</strong>
      </label>
      <input type="range" min="${param.min}" max="${param.max}" step="${param.step}" value="${currentValue}">
      <div class="algo-param-meta">
        <span>${escapeHtml(`${param.min} - ${param.max}`)}</span>
        <input class="field-input" type="number" min="${param.min}" max="${param.max}" step="${param.step}" value="${currentValue}">
      </div>
    `;
    const range = card.querySelector('input[type="range"]');
    const number = card.querySelector('input[type="number"]');
    const title = card.querySelector("strong");
    const sync = (value) => {
      const numeric = Math.max(param.min, Math.min(param.max, Number(value)));
      state.algo.params[state.algo.selected][param.key] = numeric;
      range.value = String(numeric);
      number.value = String(numeric);
      title.textContent = Number(numeric).toFixed(param.step < 0.1 ? 2 : 1);
      renderAlgorithmDebugger();
    };
    range.addEventListener("input", () => sync(range.value));
    number.addEventListener("change", () => sync(number.value));
    mount.appendChild(card);
  });
}

function renderAlgorithmCharts(chartLeft, chartRight, order, counts, estimates, auxiliary, scores, trueRewards, selected) {
  const text = UI_TEXT[state.language];
  const display = order.slice(0, Math.min(order.length, 24));
  const width = 480;
  const height = 210;
  const padLeft = 28;
  const padRight = 8;
  const padTop = 24;
  const padBottom = 34;
  const chartWidth = width - padLeft - padRight;
  const chartHeight = height - padTop - padBottom;
  const barWidth = Math.max(5, Math.min(24, chartWidth / display.length - 3));
  const maxScore = Math.max(...scores, ...trueRewards, 0.01) * 1.12;
  const posX = (index) => padLeft + (index + 0.5) * (chartWidth / display.length);
  const posY = (value) => padTop + chartHeight - (Math.max(0, value) / maxScore) * chartHeight;

  const scoreBars = display
    .map((armIndex, i) => {
      const cx = posX(i);
      const isSelected = armIndex === selected;
      return `
        <g>
          ${isSelected ? `<rect x="${cx - barWidth / 2 - 2}" y="${padTop - 3}" width="${barWidth + 4}" height="${chartHeight + 6}" rx="4" fill="rgba(201,76,30,.08)"></rect>` : ""}
          <rect x="${cx - barWidth / 2}" y="${posY(estimates[armIndex])}" width="${barWidth}" height="${(Math.max(0, estimates[armIndex]) / maxScore) * chartHeight}" fill="#0969da" opacity="0.78" rx="2"></rect>
          <rect x="${cx - barWidth / 2}" y="${posY(estimates[armIndex] + auxiliary[armIndex])}" width="${barWidth}" height="${(Math.max(0, auxiliary[armIndex]) / maxScore) * chartHeight}" fill="#54aeff" opacity="0.58" rx="2"></rect>
          <line x1="${cx - barWidth / 2 + 1}" x2="${cx + barWidth / 2 - 1}" y1="${posY(trueRewards[armIndex])}" y2="${posY(trueRewards[armIndex])}" stroke="#2da44e" stroke-width="1.5" stroke-dasharray="3,2"></line>
          <text x="${cx}" y="${height - 14}" text-anchor="middle" font-size="8" fill="#adb5bd" font-family="monospace">${armIndex + 1}</text>
        </g>
      `;
    })
    .join("");

  chartLeft.innerHTML = `
    <p style="font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:#868e96;margin:0 0 6px">${escapeHtml(text.plotSorted)}</p>
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;display:block">
      ${scoreBars}
      <line x1="${padLeft}" y1="${padTop}" x2="${padLeft}" y2="${padTop + chartHeight}" stroke="#e9ecef"></line>
      <line x1="${padLeft}" y1="${padTop + chartHeight}" x2="${width - padRight}" y2="${padTop + chartHeight}" stroke="#e9ecef"></line>
    </svg>
  `;

  const width2 = 300;
  const chartWidth2 = width2 - padLeft - padRight;
  const barWidth2 = Math.max(5, Math.min(18, chartWidth2 / display.length - 3));
  const maxVisits = Math.max(...counts, 1);
  const posX2 = (index) => padLeft + (index + 0.5) * (chartWidth2 / display.length);
  const posY2 = (value) => padTop + chartHeight - (value / maxVisits) * chartHeight;

  chartRight.innerHTML = `
    <p style="font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:#868e96;margin:0 0 6px">${escapeHtml(text.plotVisits)}</p>
    <svg viewBox="0 0 ${width2} ${height}" style="width:100%;display:block">
      ${display
        .map((armIndex, i) => {
          const cx = posX2(i);
          return `
            <rect x="${cx - barWidth2 / 2}" y="${posY2(counts[armIndex])}" width="${barWidth2}" height="${(counts[armIndex] / maxVisits) * chartHeight}" fill="${
              armIndex === selected ? "#c94c1e" : "#0969da"
            }" opacity="${armIndex === selected ? "0.85" : "0.55"}" rx="2"></rect>
            <text x="${cx}" y="${height - 14}" text-anchor="middle" font-size="8" fill="#adb5bd" font-family="monospace">${armIndex + 1}</text>
          `;
        })
        .join("")}
      <line x1="${padLeft}" y1="${padTop}" x2="${padLeft}" y2="${padTop + chartHeight}" stroke="#e9ecef"></line>
      <line x1="${padLeft}" y1="${padTop + chartHeight}" x2="${width2 - padRight}" y2="${padTop + chartHeight}" stroke="#e9ecef"></line>
    </svg>
  `;
}

function nearestVisit(visits, T, direction) {
  if (!visits?.length) return null;
  if (direction < 0) {
    let candidate = null;
    visits.forEach((round) => {
      if (round < T) candidate = round;
    });
    return candidate ?? visits[0];
  }
  const next = visits.find((round) => round > T);
  return next ?? visits[visits.length - 1];
}

function visitJump(visits, T, offset) {
  if (!visits?.length || !Number.isInteger(offset) || offset === 0) return null;
  const exactIndex = visits.indexOf(T);
  let targetIndex = 0;

  if (exactIndex >= 0) {
    targetIndex = exactIndex + offset;
  } else if (offset > 0) {
    const startIndex = visits.findIndex((round) => round > T);
    if (startIndex < 0) return visits[visits.length - 1];
    targetIndex = startIndex + offset - 1;
  } else {
    let startIndex = -1;
    visits.forEach((round, index) => {
      if (round < T) startIndex = index;
    });
    if (startIndex < 0) return visits[0];
    targetIndex = startIndex + offset + 1;
  }

  targetIndex = Math.max(0, Math.min(visits.length - 1, targetIndex));
  return visits[targetIndex];
}

function setAlgoRound(value) {
  const input = byId("algo-t-input");
  if (!input) return;
  input.value = String(Math.max(1, Math.min(9999, Number(value) || 1)));
}

function ensureDebuggerInfo(debuggerInfo) {
  if (debuggerInfo?.visits_by_user?.length) return debuggerInfo;
  const maxRounds = Math.max(1, Math.min(9999, Number(debuggerInfo?.max_rounds) || 9999));
  return {
    mode: "single_user",
    selected_user: 0,
    max_rounds: maxRounds,
    visits_by_user: [Array.from({ length: maxRounds }, (_, index) => index + 1)],
  };
}

function renderAlgoUserNavigator(debuggerInfo, T) {
  const mount = byId("algo-user-nav");
  if (!mount) return;
  const text = UI_TEXT[state.language];
  const normalizedDebugger = ensureDebuggerInfo(debuggerInfo);
  const visitsByUser = normalizedDebugger.visits_by_user || [];
  const hasUserVisits = visitsByUser.length > 0;
  if (hasUserVisits && (!Number.isInteger(state.algo.focusUser) || state.algo.focusUser < 0 || state.algo.focusUser >= visitsByUser.length)) {
    state.algo.focusUser = Number.isInteger(normalizedDebugger.selected_user) ? normalizedDebugger.selected_user : 0;
  }
  const currentVisits = hasUserVisits ? (visitsByUser[state.algo.focusUser] || []) : [];
  const prevVisit = hasUserVisits ? visitJump(currentVisits, T, -1) : Math.max(1, T - 1);
  const nextVisit = hasUserVisits ? visitJump(currentVisits, T, +1) : Math.min(9999, T + 1);
  const prevTenVisit = hasUserVisits ? visitJump(currentVisits, T, -10) : Math.max(1, T - 10);
  const nextTenVisit = hasUserVisits ? visitJump(currentVisits, T, +10) : Math.min(9999, T + 10);
  const displayRound = hasUserVisits ? (currentVisits.includes(T) ? T : nextVisit ?? prevVisit ?? "-") : T;
  const userSelectOptions = visitsByUser
    .map((visits, userId) => `<option value="${userId}" ${userId === state.algo.focusUser ? "selected" : ""}>user ${userId} (${visits.length})</option>`)
    .join("");
  const modeText = text.visitMode || text.focusUser;

  mount.innerHTML = `
    <div class="algo-user-nav-row">
      <div class="algo-toolbar-group">
        <label for="algo-user-select">${escapeHtml(text.focusUser)}</label>
        <select id="algo-user-select" class="field-select">
          ${userSelectOptions}
        </select>
      </div>
      <button type="button" class="algo-step-btn" id="algo-user-prev-10">${escapeHtml(text.prevVisitTen || "-10")}</button>
      <button type="button" class="algo-step-btn" id="algo-user-prev">${escapeHtml(text.prevVisit)}</button>
      <button type="button" class="algo-step-btn" id="algo-user-next">${escapeHtml(text.nextVisit)}</button>
      <button type="button" class="algo-step-btn" id="algo-user-next-10">${escapeHtml(text.nextVisitTen || "+10")}</button>
      <div class="algo-user-visit-pill">
        <span>${escapeHtml(modeText)} · ${escapeHtml(text.visitRound)}</span>
        <strong>${escapeHtml(String(displayRound))}</strong>
      </div>
    </div>
  `;

  byId("algo-user-select")?.addEventListener("change", (event) => {
    state.algo.focusUser = Number(event.target.value);
    renderAlgorithmDebugger();
  });
  byId("algo-user-prev-10")?.addEventListener("click", () => {
    if (prevTenVisit == null) return;
    setAlgoRound(prevTenVisit);
    renderAlgorithmDebugger();
  });
  byId("algo-user-prev")?.addEventListener("click", () => {
    if (prevVisit == null) return;
    setAlgoRound(prevVisit);
    renderAlgorithmDebugger();
  });
  byId("algo-user-next")?.addEventListener("click", () => {
    if (nextVisit == null) return;
    setAlgoRound(nextVisit);
    renderAlgorithmDebugger();
  });
  byId("algo-user-next-10")?.addEventListener("click", () => {
    if (nextTenVisit == null) return;
    setAlgoRound(nextTenVisit);
    renderAlgorithmDebugger();
  });
}

function renderAlgoUserNavigator(debuggerInfo, T) {
  const mount = byId("algo-user-nav");
  if (!mount) return;
  const text = UI_TEXT[state.language];
  const normalizedDebugger = ensureDebuggerInfo(debuggerInfo);
  const visitsByUser = normalizedDebugger.visits_by_user || [];
  if (!visitsByUser.length) {
    mount.innerHTML = "";
    return;
  }

  if (!Number.isInteger(state.algo.focusUser) || state.algo.focusUser < 0 || state.algo.focusUser >= visitsByUser.length) {
    state.algo.focusUser = Number.isInteger(normalizedDebugger.selected_user) ? normalizedDebugger.selected_user : 0;
  }

  const currentVisits = visitsByUser[state.algo.focusUser] || [];
  const prevVisit = visitJump(currentVisits, T, -1);
  const nextVisit = visitJump(currentVisits, T, +1);
  const prevTenVisit = visitJump(currentVisits, T, -10);
  const nextTenVisit = visitJump(currentVisits, T, +10);
  const displayRound = currentVisits.includes(T) ? T : nextVisit ?? prevVisit ?? "-";
  const userSelectOptions = visitsByUser
    .map((visits, userId) => `<option value="${userId}" ${userId === state.algo.focusUser ? "selected" : ""}>user ${userId} (${visits.length})</option>`)
    .join("");
  const modeText = text.visitMode || text.focusUser;

  mount.innerHTML = `
    <div class="algo-user-nav-row">
      <div class="algo-toolbar-group">
        <label for="algo-user-select">${escapeHtml(text.focusUser)}</label>
        <select id="algo-user-select" class="field-select">
          ${userSelectOptions}
        </select>
      </div>
      <button type="button" class="algo-step-btn" id="algo-user-prev-10">${escapeHtml(text.prevVisitTen || "-10")}</button>
      <button type="button" class="algo-step-btn" id="algo-user-prev">${escapeHtml(text.prevVisit)}</button>
      <button type="button" class="algo-step-btn" id="algo-user-next">${escapeHtml(text.nextVisit)}</button>
      <button type="button" class="algo-step-btn" id="algo-user-next-10">${escapeHtml(text.nextVisitTen || "+10")}</button>
      <div class="algo-user-visit-pill">
        <span>${escapeHtml(modeText)} / ${escapeHtml(text.visitRound)}</span>
        <strong>${escapeHtml(String(displayRound))}</strong>
      </div>
    </div>
  `;

  byId("algo-user-select")?.addEventListener("change", (event) => {
    state.algo.focusUser = Number(event.target.value);
    renderAlgorithmDebugger();
  });
  byId("algo-user-prev-10")?.addEventListener("click", () => {
    if (prevTenVisit == null) return;
    setAlgoRound(prevTenVisit);
    renderAlgorithmDebugger();
  });
  byId("algo-user-prev")?.addEventListener("click", () => {
    if (prevVisit == null) return;
    setAlgoRound(prevVisit);
    renderAlgorithmDebugger();
  });
  byId("algo-user-next")?.addEventListener("click", () => {
    if (nextVisit == null) return;
    setAlgoRound(nextVisit);
    renderAlgorithmDebugger();
  });
  byId("algo-user-next-10")?.addEventListener("click", () => {
    if (nextTenVisit == null) return;
    setAlgoRound(nextTenVisit);
    renderAlgorithmDebugger();
  });
}

function renderAlgorithmDebugger() {
  renderAlgorithmParameterControls();
  const env = ((state.payload || {}).environments || {})[state.selectedEnv];
  const bars = (env?.bars || [])[0]?.bars || [];
  const tableWrap = byId("algo-table-wrap");
  const chartLeft = byId("algo-chart-left");
  const chartRight = byId("algo-chart-right");
  const formulaWrap = byId("algo-formula-wrap");

  if (!bars.length) {
    tableWrap.innerHTML = `<p class="plot-empty" style="padding:18px;text-align:center">${escapeHtml(UI_TEXT[state.language].noArmData)}</p>`;
    chartLeft.innerHTML = "";
    chartRight.innerHTML = "";
    formulaWrap.innerHTML = "";
    return;
  }

  const rawValues = bars.map((bar) => Number(bar.value) || 0);
  const minValue = Math.min(0, ...rawValues);
  const maxValue = Math.max(...rawValues, 0.01);
  const normalize = (value) => (value - minValue) / (maxValue - minValue || 1);
  const trueRewards = rawValues.map(normalize);
  const labels = bars.map((bar) => bar.label || "?");
  const T = Math.max(1, Math.min(9999, Number(byId("algo-t-input")?.value || 500)));
  renderAlgoUserNavigator(env?.debugger, T);
  const { counts, estimates, auxiliary, scores } = simulateAgentState(trueRewards, T, state.algo.selected, currentAlgoParams(), mulberry32(state.algoDebugSeed));
  const selected = argmax(scores);
  const order = [...Array(scores.length).keys()].sort((a, b) => scores[b] - scores[a]);
  const text = UI_TEXT[state.language];

  tableWrap.innerHTML = `
    <div class="algo-stats-row">
      <div class="algo-stat"><span>${escapeHtml(text.roundT)}</span><strong>${T}</strong></div>
      <div class="algo-stat"><span>${escapeHtml(text.arms)}</span><strong>${labels.length}</strong></div>
      <div class="algo-stat"><span>${escapeHtml(text.totalVisits)}</span><strong>${counts.reduce((sum, value) => sum + value, 0)}</strong></div>
      <div class="algo-stat"><span>${escapeHtml(text.selectedArm)}</span><strong style="color:var(--accent-coral)">${escapeHtml(labels[selected])}</strong></div>
      <div class="algo-stat"><span>${escapeHtml(text.maxScore)}</span><strong>${scores[selected].toFixed(3)}</strong></div>
    </div>
    <div class="algo-table-container">
      <table class="algo-debug-table">
        <thead>
          <tr>
            <th>Arm</th>
            <th>${escapeHtml(text.visits)}</th>
            <th>${escapeHtml(text.trueReward)}</th>
            <th>${escapeHtml(text.estimate)}</th>
            <th>${escapeHtml(text.auxiliary)}</th>
            <th>${escapeHtml(text.score)}</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          ${order
            .slice(0, Math.min(labels.length, 30))
            .map((index) => {
              const isSelected = index === selected;
              return `
                <tr class="${isSelected ? "algo-row-selected" : ""}">
                  <td><span class="algo-arm-label">${escapeHtml(labels[index])}</span></td>
                  <td class="algo-td-num">${counts[index]}</td>
                  <td class="algo-td-num algo-true-r">${rawValues[index].toFixed(3)}</td>
                  <td class="algo-td-bar"><div class="algo-mini-bar-wrap"><div class="algo-mini-bar algo-bar-estimate" style="width:${Math.max(0, Math.min(100, estimates[index] * 100))}%"></div><span class="algo-bar-val">${estimates[index].toFixed(3)}</span></div></td>
                  <td class="algo-td-bar"><div class="algo-mini-bar-wrap"><div class="algo-mini-bar algo-bar-bonus" style="width:${Math.max(0, Math.min(100, auxiliary[index] * 100))}%"></div><span class="algo-bar-val">${auxiliary[index].toFixed(3)}</span></div></td>
                  <td class="algo-td-bar"><div class="algo-mini-bar-wrap"><div class="algo-mini-bar ${isSelected ? "algo-bar-selected" : "algo-bar-score"}" style="width:${Math.max(0, Math.min(100, scores[index] * 100))}%"></div><span class="algo-bar-val">${scores[index].toFixed(3)}</span></div></td>
                  <td>${isSelected ? `<span class="algo-selected-badge">${escapeHtml(text.selected)}</span>` : ""}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;

  renderAlgorithmCharts(chartLeft, chartRight, order, counts, estimates, auxiliary, scores, trueRewards, selected);
  const schema = ALGORITHM_SCHEMA[state.algo.selected];
  formulaWrap.innerHTML = `
    <div class="algo-formula-box">
      <p class="algo-formula-label">${escapeHtml(text.decisionFormula)} - ${escapeHtml(pickText(schema.label))}</p>
      <div class="algo-formula-math">${schema.formula}</div>
      <p class="algo-formula-note">${escapeHtml(text.exploitExplain)}</p>
      <p class="algo-formula-why">${escapeHtml(text.whyDiff)}</p>
    </div>
  `;
  void typesetMath();
}

function renderPayload(payload, setDefaults = false) {
  state.payload = payload || buildFallbackPayload();
  if (setDefaults || !state.defaultConfig) state.defaultConfig = deepClone(state.payload.controls.config);
  state.config = deepClone(state.payload.controls.config);
  const hashEnv = envFromHash();
  const envNames = Object.keys((state.payload || {}).environments || {});
  state.selectedEnv = hashEnv && envNames.includes(hashEnv) ? hashEnv : state.config.selected_env || envNames[0] || "contextual";
  state.config.selected_env = state.selectedEnv;
  if (window.location.hash !== `#${state.selectedEnv}`) {
    window.history.replaceState({ env: state.selectedEnv }, "", `${window.location.pathname || "dashboard.html"}#${state.selectedEnv}`);
  }
  renderAll();
}

/* ── Experiment runner ─────────────────────────────────── */
function renderExpLineChart(mountId, curvesObj, yLabel) {
  const mount = byId(mountId);
  if (!mount) return;
  const agents = Object.keys(curvesObj);
  if (!agents.length) { mount.innerHTML = "<p>No data</p>"; return; }
  const width = 580, height = 300, pad = { l: 60, r: 20, t: 20, b: 40 };
  const pw = width - pad.l - pad.r, ph = height - pad.t - pad.b;
  let maxY = 0, maxX = 0;
  agents.forEach((a) => {
    const arr = curvesObj[a];
    if (arr.length > maxX) maxX = arr.length;
    arr.forEach((v) => { if (v > maxY) maxY = v; });
  });
  if (maxY === 0) maxY = 1;
  const sx = (i) => pad.l + (i / (maxX || 1)) * pw;
  const sy = (v) => pad.t + ph - (v / maxY) * ph;
  const paths = agents.map((a, idx) => {
    const arr = curvesObj[a];
    // Subsample to max 200 points for performance
    const step = Math.max(1, Math.floor(arr.length / 200));
    const pts = arr.filter((_, i) => i % step === 0 || i === arr.length - 1);
    const d = pts.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i * step).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
    return `<path d="${d}" fill="none" stroke="${PALETTE[idx % PALETTE.length]}" stroke-width="2" opacity="0.85"/>`;
  }).join("");
  const legend = agents.map((a, idx) =>
    `<span style="display:inline-flex;align-items:center;gap:4px;margin-right:12px;font-size:.78rem">` +
    `<span style="width:12px;height:3px;background:${PALETTE[idx % PALETTE.length]};border-radius:1px"></span>${escapeHtml(a)}</span>`
  ).join("");
  // Y-axis ticks
  const yTicks = Array.from({ length: 5 }, (_, i) => {
    const v = (maxY / 4) * i;
    const y = sy(v);
    return `<line x1="${pad.l}" y1="${y}" x2="${pad.l + pw}" y2="${y}" stroke="#e5e7eb" stroke-width="1"/>` +
           `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" fill="#6b7280" font-size="10">${v >= 1000 ? (v / 1000).toFixed(1) + "k" : Math.round(v)}</text>`;
  }).join("");
  mount.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-height:320px">
      <rect width="${width}" height="${height}" fill="#fafbfc" rx="8"/>
      ${yTicks}
      <text x="${pad.l - 8}" y="${pad.t - 6}" text-anchor="end" fill="#9ca3af" font-size="10">${escapeHtml(yLabel)}</text>
      <text x="${pad.l + pw}" y="${height - 6}" text-anchor="end" fill="#9ca3af" font-size="10">step</text>
      ${paths}
    </svg>
    <div style="padding:6px 0 0">${legend}</div>`;
}

async function runExperiment() {
  const btn = byId("run-experiment-btn");
  const status = byId("experiment-status");
  const plots = byId("experiment-plots");
  const summary = byId("experiment-summary");
  if (!btn || !status) return;

  const agents = byId("exp-agents").value.split(",").map((s) => s.trim()).filter(Boolean);
  const n_steps = Number(byId("exp-steps").value) || 2000;
  const n_runs = Number(byId("exp-runs").value) || 3;
  const envConfig = ((state.config || {}).environments || {})[state.selectedEnv] || {};
  const envKey = state.selectedEnv === "contextual" ? (envConfig.preset === "clustering" ? "clustering" : envConfig.preset === "heterogeneous" ? "heterogeneous" : "synthetic") : state.selectedEnv;

  btn.disabled = true;
  btn.textContent = "Running...";
  status.style.display = "block";
  status.textContent = `Running ${agents.length} agents x ${n_runs} runs x ${n_steps} steps...`;
  if (plots) plots.style.display = "none";
  if (summary) summary.style.display = "none";

  try {
    const resp = await fetch("/api/run_sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agents, env: envKey, n_steps, n_runs, env_params: envConfig }),
    });
    const data = await resp.json();
    if (data.error) { status.textContent = "Error: " + data.error; return; }

    // Render charts
    if (plots) plots.style.display = "";
    const regretCurves = {}, rewardCurves = {};
    Object.entries(data.curves || {}).forEach(([agent, c]) => {
      if (c.cumulative_regret?.length) regretCurves[agent] = c.cumulative_regret;
      if (c.cumulative_reward?.length) rewardCurves[agent] = c.cumulative_reward;
    });
    renderExpLineChart("exp-regret-chart", regretCurves, "cum. regret");
    renderExpLineChart("exp-reward-chart", rewardCurves, "cum. reward");

    // Summary table
    if (summary) {
      const rows = Object.entries(data.curves || {}).map(([agent, c]) =>
        `<tr><td>${escapeHtml(agent)}</td><td>${(c.final_regret || 0).toFixed(1)}</td><td>${(c.final_reward || 0).toFixed(1)}</td><td>${(c.elapsed || 0).toFixed(2)}s</td></tr>`
      ).join("");
      summary.innerHTML = `<table class="agent-table" style="margin-top:12px"><thead><tr><th>Agent</th><th>Regret</th><th>Reward</th><th>Time</th></tr></thead><tbody>${rows}</tbody></table>`;
      summary.style.display = "";
    }
    status.textContent = `Done (${data.n_steps} steps x ${data.n_runs} runs)`;
  } catch (e) {
    status.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "Run";
  }
}

function renderAll() {
  updateStaticLabels();
  renderSectionMenu();
  renderMeta();
  renderEnvironmentSelector();
  renderControls();
  renderDistributionCatalog();
  renderCodePanel();
  renderExplorer();
  renderPipeline();
  renderAlgorithmDebugger();
  void typesetMath();
}

async function applyChanges() {
  if (!HAS_SERVER_ORIGIN) {
    setStatus(UI_TEXT[state.language].staticApplyHint, true);
    return;
  }
  const overlay = byId("dash-transition-overlay");
  overlay?.classList.add("visible");
  setStatus(UI_TEXT[state.language].refreshing);
  state.config.selected_env = state.selectedEnv;
  try {
    // Fetch only the story for the selected env — ~4× smaller payload,
    // and only the explorer section needs re-rendering.
    const { env, story } = await requestStory(state.config);
    if (state.payload?.environments && env !== "pipeline") {
      state.payload.environments[env] = story;
      renderExplorer();
      renderCodePanel();
    } else if (env === "pipeline" && state.payload) {
      state.payload.pipeline = story;
      renderPipeline();
    }
    setStatus(UI_TEXT[state.language].ready);
  } catch (error) {
    setStatus(error.message || String(error), true);
  } finally {
    overlay?.classList.remove("visible");
  }
}

function resetDefaults() {
  setStatus(UI_TEXT[state.language].resetting);
  state.config = deepClone(state.defaultConfig);
  state.selectedEnv = state.config.selected_env || "contextual";
  renderAll();
  setStatus(UI_TEXT[state.language].resetDone);
}

function installEvents() {
  byId("lang-en")?.addEventListener("click", () => {
    state.language = "en";
    writeStorage(STORAGE_KEYS.language, "en");
    renderAll();
  });
  byId("lang-zh")?.addEventListener("click", () => {
    state.language = "zh";
    writeStorage(STORAGE_KEYS.language, "zh");
    renderAll();
  });
  byId("env-selector")?.addEventListener("change", (event) => {
    state.selectedEnv = event.target.value;
    state.config.selected_env = state.selectedEnv;
    window.history.replaceState({ env: state.selectedEnv }, "", `${window.location.pathname || "dashboard.html"}#${state.selectedEnv}`);
    renderMeta();
    renderControls();
    renderDistributionCatalog();
    renderExplorer();
    renderAlgorithmDebugger();
  });
  byId("global-seed")?.addEventListener("change", (event) => {
    state.config.seed = Number(event.target.value);
  });
  byId("apply-config")?.addEventListener("click", () => {
    void applyChanges();
  });
  byId("reset-config")?.addEventListener("click", resetDefaults);
  byId("run-experiment-btn")?.addEventListener("click", () => { void runExperiment(); });
  byId("algo-agent-select")?.addEventListener("change", (event) => {
    state.algo.selected = event.target.value;
    renderAlgorithmDebugger();
  });
  byId("algo-resample-btn")?.addEventListener("click", () => {
    state.algoDebugSeed = (Math.random() * 999983 + 1) | 0;
    renderAlgorithmDebugger();
  });
  byId("algo-t-input")?.addEventListener("change", () => renderAlgorithmDebugger());
  document.querySelectorAll("[data-delta]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = byId("algo-t-input");
      const current = Math.max(1, Math.min(9999, Number(input.value || 500)));
      input.value = String(Math.max(1, Math.min(9999, current + Number(button.dataset.delta || 0))));
      renderAlgorithmDebugger();
    });
  });
  byId("algo-step-reset")?.addEventListener("click", () => {
    byId("algo-t-input").value = "1";
    renderAlgorithmDebugger();
  });
  byId("algo-step-max")?.addEventListener("click", () => {
    byId("algo-t-input").value = "9999";
    renderAlgorithmDebugger();
  });
  window.addEventListener("hashchange", () => {
    const hashEnv = envFromHash();
    const envNames = Object.keys((state.payload || {}).environments || {});
    if (hashEnv && envNames.includes(hashEnv)) {
      state.selectedEnv = hashEnv;
      state.config.selected_env = hashEnv;
      renderAll();
    }
  });
  window.addEventListener("resize", () => renderExplorer());
}

async function bootstrap() {
  installEvents();
  initCodePanel();
  initConfigManager();
  setStatus(UI_TEXT[state.language].connecting);
  try {
    if (HAS_SERVER_ORIGIN) {
      try {
        const payload = await requestPayload();
        renderPayload(payload, true);
        setStatus(UI_TEXT[state.language].ready);
        return;
      } catch (error) {
        if (HAS_STATIC_PAYLOAD) {
          renderPayload(state.payload, true);
          setStatus(`${UI_TEXT[state.language].offline} ${UI_TEXT[state.language].runServerHint}`, true);
          return;
        }
        renderPayload(buildFallbackPayload(), true);
        setStatus(`${UI_TEXT[state.language].offline} ${UI_TEXT[state.language].runServerHint}`, true);
        return;
      }
    }
    if (HAS_STATIC_PAYLOAD) {
      renderPayload(state.payload, true);
      setStatus(`${UI_TEXT[state.language].ready} ${UI_TEXT[state.language].runServerHint}`);
      return;
    }
    renderPayload(buildFallbackPayload(), true);
    setStatus(`${UI_TEXT[state.language].offline} ${UI_TEXT[state.language].runServerHint}`, true);
  } finally {
    byId('dash-transition-overlay')?.classList.remove('visible');
  }
}

// ── Code Panel ────────────────────────────────────────────────────────────

const ENV_CLASS_MAP = {
  contextual:    { cls: 'SyntheticLinearEnv',   module: 'bandit_lib.envs' },
  mab:           { cls: 'StochasticMABEnv',      module: 'bandit_lib.envs' },
  clustering:    { cls: 'ClusteringBanditEnv',   module: 'bandit_lib.envs' },
  heterogeneous: { cls: 'HeterogeneousItemEnv',  module: 'bandit_lib.envs' },
  real_data:     { cls: 'RealDataEnv',           module: 'bandit_lib.envs' },
};

let _cmEditor = null;       // CodeMirror instance (Python)
let _jsonEditor = null;     // CodeMirror instance (JSON)
let _cmLock   = false;      // prevent re-entrancy between UI→code and code→UI
let _activeTab = 'python';  // 'python' or 'json'

function _formatPyValue(v) {
  if (v === null || v === undefined) return 'None';
  if (typeof v === 'boolean')        return v ? 'True' : 'False';
  if (typeof v === 'number')         return String(v);
  if (typeof v === 'string')         return JSON.stringify(v);
  if (Array.isArray(v))              return '[' + v.map(_formatPyValue).join(', ') + ']';
  if (typeof v === 'object') {
    const entries = Object.entries(v);
    if (!entries.length) return '{}';
    const inner = entries.map(([k, val]) => `        "${k}": ${_formatPyValue(val)}`).join(',\n');
    return `{\n${inner},\n    }`;
  }
  return String(v);
}

const _SKIP_KEYS = new Set(['preset']);

function generateEnvCode() {
  const env    = state.selectedEnv;
  const cfg    = ((state.config || {}).environments || {})[env] || {};
  const seed   = (state.config || {}).seed ?? 42;
  const info   = ENV_CLASS_MAP[env] || { cls: 'Env', module: 'bandit_lib.envs' };

  const lines = Object.entries({ ...cfg, seed })
    .filter(([k]) => !_SKIP_KEYS.has(k))
    .map(([k, v]) => `    ${k}=${_formatPyValue(v)},`)
    .join('\n');

  return `from ${info.module} import ${info.cls}\n\nenv = ${info.cls}(\n${lines}\n)\n`;
}

// ── Python kwargs parser ─────────────────────────────────────────
function _parsePyVal(str, pos) {
  while (pos < str.length && str[pos] === ' ') pos++;
  const ch = str[pos];

  // String
  if (ch === '"' || ch === "'") {
    let end = pos + 1;
    while (end < str.length && str[end] !== ch) { if (str[end] === '\\') end++; end++; }
    return [str.slice(pos + 1, end), end + 1];
  }

  // Dict / list — find balanced brackets
  if (ch === '{' || ch === '[') {
    const close = ch === '{' ? '}' : ']';
    let depth = 0, end = pos;
    while (end < str.length) {
      if (str[end] === ch || str[end] === '[' || str[end] === '{') depth++;
      else if (str[end] === close || str[end] === ']' || str[end] === '}') { depth--; if (!depth) { end++; break; } }
      end++;
    }
    const raw = str.slice(pos, end)
      .replace(/'/g, '"')
      .replace(/\bTrue\b/g, 'true')
      .replace(/\bFalse\b/g, 'false')
      .replace(/\bNone\b/g, 'null');
    try { return [JSON.parse(raw), end]; } catch { return [ch === '{' ? {} : [], end]; }
  }

  // Number
  const numM = str.slice(pos).match(/^-?[\d]+(?:\.[\d]+)?(?:[eE][+-]?[\d]+)?/);
  if (numM) return [parseFloat(numM[0]), pos + numM[0].length];

  // Keyword
  const kwM = str.slice(pos).match(/^(True|False|None)/);
  if (kwM) {
    const v = kwM[1] === 'True' ? true : kwM[1] === 'False' ? false : null;
    return [v, pos + kwM[1].length];
  }

  // Fallback: scan to comma/paren
  let end = pos;
  while (end < str.length && str[end] !== ',' && str[end] !== ')') end++;
  return [str.slice(pos, end).trim(), end];
}

function parseEnvCode(code) {
  const start = code.indexOf('(');
  if (start < 0) return null;
  let depth = 0, end = start;
  for (let i = start; i < code.length; i++) {
    if (code[i] === '(') depth++;
    else if (code[i] === ')') { depth--; if (!depth) { end = i; break; } }
  }
  const body = code.slice(start + 1, end);

  const result = {};
  let pos = 0;
  while (pos < body.length) {
    while (pos < body.length && /[\s,\n]/.test(body[pos])) pos++;
    if (pos >= body.length) break;
    const keyM = body.slice(pos).match(/^([a-zA-Z_]\w*)\s*=/);
    if (!keyM) break;
    const key = keyM[1];
    pos += keyM[0].length;
    const [value, next] = _parsePyVal(body, pos);
    result[key] = value;
    pos = next;
  }
  return result;
}

function applyCodeToState(code) {
  const kwargs = parseEnvCode(code);
  if (!kwargs || !state.config) return false;

  const env = state.selectedEnv;
  if (!state.config.environments) state.config.environments = {};
  if (!state.config.environments[env]) state.config.environments[env] = {};

  if ('seed' in kwargs) { state.config.seed = kwargs.seed; delete kwargs.seed; }
  Object.assign(state.config.environments[env], kwargs);
  return true;
}

// ── Render / init ────────────────────────────────────────────────
function updateCodePreview() {
  const el   = byId('code-preview');
  if (!el) return;
  const env  = state.selectedEnv;
  const cfg  = ((state.config || {}).environments || {})[env] || {};
  const info = ENV_CLASS_MAP[env] || { cls: 'Env', module: 'bandit_lib.envs' };
  const preview = Object.entries(cfg)
    .filter(([k, v]) => !_SKIP_KEYS.has(k) && typeof v !== 'object')
    .slice(0, 4)
    .map(([k, v]) => `${k}=${typeof v === 'string' ? JSON.stringify(v) : v}`)
    .join(', ');
  el.textContent = `# ${info.cls}(${preview}…)`;
}

function generateFullConfigJson() {
  if (!state.config) return '{}';
  return JSON.stringify(state.config, null, 2);
}

function applyJsonToState(jsonStr) {
  try {
    const parsed = JSON.parse(jsonStr);
    if (typeof parsed !== 'object' || parsed === null) return false;
    // Deep merge into state.config
    state.config = parsed;
    if (parsed.selected_env) state.selectedEnv = parsed.selected_env;
    return true;
  } catch { return false; }
}

function renderCodePanel() {
  if (_cmLock) return;
  _cmLock = true;
  if (_cmEditor) _cmEditor.setValue(generateEnvCode());
  if (_jsonEditor) _jsonEditor.setValue(generateFullConfigJson());
  _cmLock = false;
  updateCodePreview();
  const accordion = byId('code-accordion');
  if (accordion?.classList.contains('open')) {
    if (_activeTab === 'python' && _cmEditor) _cmEditor.refresh();
    if (_activeTab === 'json' && _jsonEditor) _jsonEditor.refresh();
  }
}

function _switchCodeTab(tab) {
  _activeTab = tab;
  const pyWrap = byId('code-editor-wrap');
  const jsonWrap = byId('json-editor-wrap');
  const pyTab = byId('code-tab-python');
  const jsonTab = byId('code-tab-json');
  if (tab === 'python') {
    if (pyWrap) pyWrap.style.display = '';
    if (jsonWrap) jsonWrap.style.display = 'none';
    pyTab?.classList.add('active');
    jsonTab?.classList.remove('active');
    // Sync: JSON → state → Python
    if (_jsonEditor && !_cmLock) {
      _cmLock = true;
      applyJsonToState(_jsonEditor.getValue());
      if (_cmEditor) _cmEditor.setValue(generateEnvCode());
      _cmLock = false;
    }
    setTimeout(() => _cmEditor?.refresh(), 50);
  } else {
    if (pyWrap) pyWrap.style.display = 'none';
    if (jsonWrap) jsonWrap.style.display = '';
    pyTab?.classList.remove('active');
    jsonTab?.classList.add('active');
    // Sync: Python → state → JSON
    _cmLock = true;
    if (_jsonEditor) _jsonEditor.setValue(generateFullConfigJson());
    _cmLock = false;
    setTimeout(() => _jsonEditor?.refresh(), 50);
  }
  updateCodePreview();
}

function initCodePanel() {
  const wrap = byId('code-editor-wrap');
  if (!wrap || !window.CodeMirror) return;

  // ── Python editor ──────────────────────────────────────────
  _cmEditor = CodeMirror(wrap, {
    value: '',
    mode: 'python',
    lineNumbers: true,
    lineWrapping: false,
    indentUnit: 4,
    tabSize: 4,
    viewportMargin: Infinity,
    extraKeys: { Tab: (cm) => cm.replaceSelection('    ', 'end') },
  });

  // ── JSON editor ────────────────────────────────────────────
  const jsonWrap = byId('json-editor-wrap');
  if (jsonWrap) {
    _jsonEditor = CodeMirror(jsonWrap, {
      value: '{}',
      mode: { name: 'javascript', json: true },
      lineNumbers: true,
      lineWrapping: false,
      indentUnit: 2,
      tabSize: 2,
      viewportMargin: Infinity,
      extraKeys: { Tab: (cm) => cm.replaceSelection('  ', 'end') },
    });
  }

  // ── Tab switcher ──────────────────────────────────────────
  byId('code-tab-python')?.addEventListener('click', (e) => { e.stopPropagation(); _switchCodeTab('python'); });
  byId('code-tab-json')?.addEventListener('click', (e) => { e.stopPropagation(); _switchCodeTab('json'); });

  // ── Accordion open / close ───────────────────────────────────
  const accordion = byId('code-accordion');

  function openAccordion() {
    accordion?.classList.add('open');
    setTimeout(() => {
      if (_activeTab === 'python') _cmEditor?.refresh();
      else _jsonEditor?.refresh();
    }, 360);
  }
  function closeAccordion() {
    accordion?.classList.remove('open');
  }

  byId('code-trigger')?.addEventListener('click', (e) => {
    if (e.target.closest('#code-copy-btn') || e.target.closest('.code-tab-switcher')) return;
    accordion?.classList.contains('open') ? closeAccordion() : openAccordion();
  });

  document.addEventListener('click', (e) => {
    if (accordion?.classList.contains('open') && !accordion.contains(e.target)) {
      closeAccordion();
    }
  });

  // ── Python editor → UI  (debounced) ──────────────────────
  let _debounce = null;
  _cmEditor.on('change', (cm, change) => {
    if (_cmLock) return;
    if (change.origin === 'setValue') return;
    clearTimeout(_debounce);
    _debounce = setTimeout(() => {
      const ok  = applyCodeToState(cm.getValue());
      const msg = byId('code-sync-msg');
      if (msg) {
        msg.textContent = ok ? '\u2713 Synced' : '\u26A0 Parse error';
        msg.style.color  = ok ? 'var(--accent-sea)' : '#c0392b';
        if (ok) {
          _cmLock = true;
          renderControls();
          renderDistributionCatalog();
          updateCodePreview();
          if (_jsonEditor) _jsonEditor.setValue(generateFullConfigJson());
          _cmLock = false;
          setTimeout(() => { if (msg) msg.textContent = ''; }, 2000);
        }
      }
    }, 600);
  });

  // ── JSON editor → UI  (debounced) ──────────────────────────
  let _jsonDebounce = null;
  if (_jsonEditor) {
    _jsonEditor.on('change', (cm, change) => {
      if (_cmLock) return;
      if (change.origin === 'setValue') return;
      clearTimeout(_jsonDebounce);
      _jsonDebounce = setTimeout(() => {
        const ok = applyJsonToState(cm.getValue());
        const msg = byId('code-sync-msg');
        if (msg) {
          msg.textContent = ok ? '\u2713 Synced' : '\u26A0 Invalid JSON';
          msg.style.color  = ok ? 'var(--accent-sea)' : '#c0392b';
          if (ok) {
            _cmLock = true;
            renderControls();
            renderDistributionCatalog();
            updateCodePreview();
            if (_cmEditor) _cmEditor.setValue(generateEnvCode());
            _cmLock = false;
            setTimeout(() => { if (msg) msg.textContent = ''; }, 2000);
          }
        }
      }, 600);
    });
  }

  // ── Copy button ──────────────────────────────────────────────
  byId('code-copy-btn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const text = _activeTab === 'python' ? _cmEditor.getValue() : (_jsonEditor ? _jsonEditor.getValue() : '');
    navigator.clipboard?.writeText(text).then(() => {
      const btn = byId('code-copy-btn');
      if (!btn) return;
      const prev = btn.textContent;
      btn.textContent = '\u2713 Copied!';
      setTimeout(() => { btn.textContent = prev; }, 1500);
    });
  });

  // ── Apply from code button (immediate) ──────────────────────
  byId('code-apply-btn')?.addEventListener('click', () => {
    let ok;
    if (_activeTab === 'python') {
      ok = applyCodeToState(_cmEditor.getValue());
    } else {
      ok = _jsonEditor ? applyJsonToState(_jsonEditor.getValue()) : false;
    }
    const msg = byId('code-sync-msg');
    if (msg) {
      msg.textContent = ok ? '\u2713 Applied' : '\u26A0 Parse error';
      msg.style.color  = ok ? 'var(--accent-sea)' : '#c0392b';
      setTimeout(() => { if (msg) msg.textContent = ''; }, 2000);
    }
    if (ok) renderAll();
  });
}


// ── Config Preset Management ────────────────────────────────────────────

async function _fetchPresetList() {
  if (!HAS_SERVER_ORIGIN) return [];
  try {
    const resp = await fetch('/api/configs');
    const data = await resp.json();
    return data.presets || [];
  } catch { return []; }
}

async function _refreshPresetSelect() {
  const select = byId('preset-select');
  if (!select) return;
  const text = UI_TEXT[state.language];
  const presets = await _fetchPresetList();
  const prev = select.value;
  select.innerHTML = '';
  const defaultOpt = document.createElement('option');
  defaultOpt.value = '';
  defaultOpt.textContent = text.savedConfigs;
  select.appendChild(defaultOpt);
  presets.forEach((p) => {
    const opt = document.createElement('option');
    opt.value = p.name;
    opt.textContent = p.description ? `${p.name} - ${p.description}` : p.name;
    select.appendChild(opt);
  });
  // Restore previous selection if still exists
  if (prev && [...select.options].some(o => o.value === prev)) select.value = prev;
}

function initConfigManager() {
  const text = UI_TEXT[state.language];

  // Load button
  byId('preset-load-btn')?.addEventListener('click', async () => {
    const name = byId('preset-select')?.value;
    if (!name) { setStatus(text.noPresetSelected, true); return; }
    try {
      const resp = await fetch(`/api/configs/${encodeURIComponent(name)}`);
      const data = await resp.json();
      if (data.error) { setStatus(data.error, true); return; }
      state.config = data.config;
      if (data.config.selected_env) state.selectedEnv = data.config.selected_env;
      renderAll();
      setStatus(`${text.presetLoaded}: ${name}`);
    } catch (e) { setStatus(String(e), true); }
  });

  // Save button
  byId('preset-save-btn')?.addEventListener('click', async () => {
    const existingName = byId('preset-select')?.value;
    const name = prompt(text.presetSavePrompt, existingName || '');
    if (!name || !name.trim()) return;
    try {
      const resp = await fetch(`/api/configs/${encodeURIComponent(name.trim())}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: state.config, description: '' }),
      });
      const data = await resp.json();
      if (data.error) { setStatus(data.error, true); return; }
      setStatus(`${text.presetSaved}: ${name.trim()}`);
      await _refreshPresetSelect();
      byId('preset-select').value = name.trim();
    } catch (e) { setStatus(String(e), true); }
  });

  // Delete button
  byId('preset-delete-btn')?.addEventListener('click', async () => {
    const name = byId('preset-select')?.value;
    if (!name) { setStatus(text.noPresetSelected, true); return; }
    if (!confirm(`${text.presetDeleteConfirm}\n${name}`)) return;
    try {
      const resp = await fetch(`/api/configs/${encodeURIComponent(name)}`, { method: 'DELETE' });
      const data = await resp.json();
      if (data.error) { setStatus(data.error, true); return; }
      setStatus(`${text.presetDeleted}: ${name}`);
      await _refreshPresetSelect();
    } catch (e) { setStatus(String(e), true); }
  });

  // Export button
  byId('config-export-btn')?.addEventListener('click', () => {
    const json = JSON.stringify(state.config, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const envName = state.selectedEnv || 'config';
    a.download = `bandit_config_${envName}_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setStatus(text.exportSuccess);
  });

  // Import button + file input
  const fileInput = byId('config-file-input');
  byId('config-import-btn')?.addEventListener('click', () => {
    fileInput?.click();
  });
  fileInput?.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const parsed = JSON.parse(ev.target.result);
        state.config = parsed;
        if (parsed.selected_env) state.selectedEnv = parsed.selected_env;
        renderAll();
        setStatus(`${text.importSuccess}: ${file.name}`);
      } catch (err) {
        setStatus(`Import error: ${err.message}`, true);
      }
    };
    reader.readAsText(file);
    fileInput.value = '';  // allow re-importing same file
  });

  // Initial population
  void _refreshPresetSelect();
}

void bootstrap();
