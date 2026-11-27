/* Bandit Library benchmark report workspace — zero-dependency, browser-only. */
"use strict";

const STORAGE_KEY_LANG = "bandit_lab.language";

const COPY = {
  zh: {
    pageTitle: "评测报告 — Bandit Library",
    brandSubtitle: "基线算法与实验评测",
    navDocs: "文档",
    navExplorer: "环境探索",
    navRunner: "运行实验",
    navReports: "评测报告",
    heroEyebrow: "BANDIT EVALUATION",
    heroTitle: "Bandit 实验报告",
    heroSubtitle: "读取标准评测报告，比较基线算法、实验环境、交互模式和反馈指标。报告仅在本地浏览器中解析。",
    importKicker: "REPORT INPUT",
    importTitle: "载入评测报告",
    importCompactTitle: "更换评测报告",
    importHelp: "支持 arena_index.json、framework_smoke_summary.json、benchmark_report.json 和 significance.json。",
    chooseFile: "选择 JSON",
    loadDemo: "示例报告",
    primerEyebrow: "METRICS",
    primerTitle: "常用评测指标",
    primerSubtitle: "指标的适用范围取决于奖励与反馈类型；“—”表示该指标不适用。",
    metricReward: "平均观测奖励。仅应在奖励尺度一致的设置中比较。",
    metricRegret: "所选动作与 oracle 最优动作之间的奖励差距，越低越好。",
    metricRanking: "最优臂命中率与 top-1 排序质量，用于评价动作选择。",
    metricCtr: "二元奖励中的正反馈比例；不用于连续奖励或一般矩阵评分。",
    metricPending: "评测结束时尚未释放的反馈数量，用于检查延迟反馈流程。",
    footerCopy: "Bandit 基线、环境与评测报告",
    invalidJson: "无法读取 JSON：{message}",
    unknownJson: "未识别的 JSON 结构。请使用 Arena 索引、benchmark_report、framework_smoke_summary 或 significance 文件。",
    significanceLoaded: "显著性结果已载入；当报告包含多个算法时会自动应用。",
    connectivityTitle: "框架连通性报告",
    connectivitySubtitle: "汇总环境、交互模式、选臂接口和反馈接口的执行结果。随机策略仅用于检查框架连通性。",
    benchmarkTitle: "Bandit 基线评测",
    benchmarkSubtitle: "汇总累积奖励、累积遗憾、学习曲线、排名和统计检验。",
    arenaTitle: "Arena 结果对比",
    arenaSubtitle: "每个 Arena 固定数据、奖励、交互协议、种子与资源约束，只比较同一协议内的算法。",
    arenaOverview: "Arena 索引",
    arenaOverviewHint: "记录按 setting、protocol 和 candidate 的稳定标识组织；当前表格显示每个算法配置的最新记录。",
    settings: "实验设置",
    protocols: "评测协议",
    records: "运行记录",
    candidates: "算法配置",
    allDatasets: "全部数据集",
    allFeedback: "全部反馈类型",
    allInteractionModes: "全部交互模式",
    feedback: "反馈类型",
    protocol: "协议",
    paretoTitle: "质量–效率 Pareto 图",
    paretoHint: "纵轴为主质量指标；横轴越小越好。点大小表示峰值 RSS，深色描边表示三目标 Pareto 前沿。",
    xAxis: "横轴",
    interactionTime: "交互耗时 (s)",
    endToEndTime: "端到端耗时 (s)",
    peakMemory: "峰值 RSS (MiB)",
    memoryDelta: "RSS 增量 (MiB)",
    quality: "主质量指标",
    frontier: "Pareto 前沿",
    frontier2d: "二维",
    frontier3d: "三目标",
    complete: "完整",
    partial: "部分完成",
    controlledResources: "资源受控",
    controlledResourcesBody: "该协议来自逐算法、逐 seed 的 Docker 隔离运行；时间与内存可在本协议内比较。",
    uncontrolledResources: "资源未受控",
    uncontrolledResourcesBody: "该协议来自本地共享进程或旧报告。质量结果仍可查看，但时间和内存不应作为正式横向结论。",
    evaluationSemantics: "评测语义",
    evaluationSemanticsHint: "说明奖励、候选集、遗憾和聚类指标的实际定义；仅应直接比较语义一致的记录。",
    evaluationType: "评测类型",
    expectedObservedReward: "期望奖励 → 观测反馈",
    candidateGeneration: "候选集",
    regretComparator: "遗憾与比较基准",
    clusterLabels: "真实聚类标签",
    pairedStreams: "配对数据流",
    pairingVerified: "已验证一致",
    pairingMismatch: "数据流不一致",
    pairingUnavailable: "未验证",
    pairingSingleAgent: "单算法，不适用",
    labelsAvailable: "可用",
    labelsUnavailable: "不可用",
    semanticsUnknown: "未记录",
    noArenaMatch: "当前筛选下没有 Arena 协议。",
    missingMemoryNote: "缺少内存的旧记录保留在表格中，但不参与包含内存的 Pareto 前沿。",
    metricEfficiency: "算法交互耗时与端到端耗时，以及单次隔离运行的峰值 RSS。效率只在相同协议与资源约束内比较。",
    source: "来源",
    demoSource: "示例数据",
    loadedSource: "本地报告",
    passed: "通过",
    failed: "失败",
    policy: "策略",
    users: "用户",
    arms: "候选臂",
    seeds: "种子",
    delivery: "反馈释放",
    period: "周期",
    dataset: "数据集",
    agents: "算法数",
    runs: "重复运行",
    steps: "步数",
    rounds: "轮数",
    mode: "交互模式",
    contract: "契约",
    timestamp: "时间",
    acceptance: "连通性验收",
    acceptanceHint: "汇总场景、种子运行、原生任务集和待释放反馈。",
    scenarios: "场景",
    seedRuns: "种子运行",
    nativeTaskSets: "原生任务集",
    pendingFeedback: "待释放反馈",
    envMode: "环境 × 交互模式",
    envModeHint: "每格显示实际执行路径以及“选择 → 反馈”接口。点击单元格可筛选下方结果。",
    environment: "环境",
    step: "单事件 Step",
    task_set: "任务集 Task set",
    round: "多到达 Round",
    missing: "缺失",
    released: "已释放",
    pending: "待释放",
    healthyTitle: "连通性检查通过",
    healthyBody: "全部场景通过；原生任务集使用批量接口，评测结束时没有待释放反馈。",
    attentionTitle: "连通性检查未完全通过",
    attentionBody: "检查失败单元格、错误信息或非零待释放反馈。",
    metricCompare: "指标对比",
    metricCompareHint: "可按环境和交互模式筛选。不同环境的奖励尺度可能不同。",
    search: "搜索",
    searchPlaceholder: "环境、反馈或执行路径…",
    allEnvs: "全部环境",
    allModes: "全部模式",
    metricDirectionUp: "越高越好",
    metricDirectionDown: "越低越好",
    metricDirectionZero: "应为 0",
    noMetricData: "当前筛选范围内没有适用的指标数据。",
    scenarioDetails: "场景明细",
    scenarioDetailsHint: "“—”表示该反馈类型不适用，而不是计算失败。",
    filtered: "显示 {shown} / {total} 个场景",
    interactions: "交互数",
    avgReward: "平均奖励",
    avgRegret: "平均遗憾",
    hitRate: "命中率",
    ctr: "CTR",
    ndcg: "NDCG@1",
    time: "耗时 (s)",
    summary: "结果总览",
    summaryHint: "按平均累积遗憾从低到高排序。",
    agent: "算法",
    cumulativeRegret: "累积遗憾",
    cumulativeReward: "累积奖励",
    clusterRecovery: "聚类恢复质量",
    clusterHint: "ARI/F1 对聚类标签置换不敏感；1.0 表示完全恢复，约 0 表示接近随机。",
    rankings: "多视角排名",
    significance: "两两显著性",
    significanceNeedTwo: "至少需要两个算法才能进行两两显著性检验。",
    significanceUnavailable: "报告中没有逐种子样本，也未载入 significance.json。",
    curveRegret: "累积遗憾曲线",
    curveReward: "单轮奖励曲线",
    curveHint: "阴影表示跨种子的 ±1 标准差；横轴单位为{unit}。",
    interactionUnit: "交互",
    roundUnit: "逻辑轮",
    bestNote: "菱形标记当前报告中平均累积遗憾最低的算法。",
    singleNote: "当前报告只包含一个算法。",
    feedbackBinary: "二元 Bernoulli",
    feedbackContinuous: "连续奖励",
    feedbackMatrix: "矩阵奖励",
  },
  en: {
    pageTitle: "Evaluation Reports — Bandit Library",
    brandSubtitle: "Baselines and experiment evaluation",
    navDocs: "Docs",
    navExplorer: "Explore",
    navRunner: "Run",
    navReports: "Evaluation",
    heroEyebrow: "BANDIT EVALUATION",
    heroTitle: "Bandit experiment reports",
    heroSubtitle: "Load a standard evaluation report to compare baselines, environments, interaction modes, and feedback metrics. Reports are parsed locally in the browser.",
    importKicker: "REPORT INPUT",
    importTitle: "Load an evaluation report",
    importCompactTitle: "Replace the evaluation report",
    importHelp: "Accepts arena_index.json, framework_smoke_summary.json, benchmark_report.json, and significance.json.",
    chooseFile: "Choose JSON",
    loadDemo: "Example report",
    primerEyebrow: "METRICS",
    primerTitle: "Evaluation metrics",
    primerSubtitle: "Metric applicability depends on reward and feedback type; a dash means not applicable.",
    metricReward: "Mean observed reward. Compare only when reward scales are consistent.",
    metricRegret: "Reward gap between the selected action and the oracle action; lower is better.",
    metricRanking: "Optimal-arm hit rate and top-one ranking quality for evaluating action selection.",
    metricCtr: "Positive-feedback rate for binary rewards; not used for continuous rewards or general rating matrices.",
    metricPending: "Feedback not yet released at the end of evaluation, used to check delayed-feedback execution.",
    footerCopy: "Bandit baselines, environments, and evaluation reports",
    invalidJson: "Could not read JSON: {message}",
    unknownJson: "Unrecognized JSON structure. Use an Arena index, benchmark report, framework smoke summary, or significance file.",
    significanceLoaded: "Significance results loaded and will be applied to multi-agent reports.",
    connectivityTitle: "Framework connectivity report",
    connectivitySubtitle: "Summarizes execution across environments, interaction modes, selection APIs, and feedback APIs. The random policy is used only for connectivity checks.",
    benchmarkTitle: "Bandit baseline evaluation",
    benchmarkSubtitle: "Summarizes cumulative reward, cumulative regret, learning curves, rankings, and statistical tests.",
    arenaTitle: "Arena comparison",
    arenaSubtitle: "Each Arena fixes data, reward, interaction protocol, seeds, and resource limits; algorithms are compared only within that protocol.",
    arenaOverview: "Arena index",
    arenaOverviewHint: "Records use stable setting, protocol, and candidate identities; the table shows the latest record for each algorithm configuration.",
    settings: "Settings",
    protocols: "Protocols",
    records: "Run records",
    candidates: "Candidates",
    allDatasets: "All datasets",
    allFeedback: "All feedback types",
    allInteractionModes: "All interaction modes",
    feedback: "Feedback",
    protocol: "Protocol",
    paretoTitle: "Quality–efficiency Pareto plot",
    paretoHint: "The y-axis is the primary quality metric and lower x is better. Bubble size is peak RSS; a dark outline marks the three-objective Pareto frontier.",
    xAxis: "X axis",
    interactionTime: "Interaction time (s)",
    endToEndTime: "End-to-end time (s)",
    peakMemory: "Peak RSS (MiB)",
    memoryDelta: "RSS delta (MiB)",
    quality: "Primary quality",
    frontier: "Pareto frontier",
    frontier2d: "2D",
    frontier3d: "Three objectives",
    complete: "Complete",
    partial: "Partial",
    controlledResources: "Controlled resources",
    controlledResourcesBody: "This protocol uses one Docker-isolated run per algorithm and seed; time and memory are comparable within the protocol.",
    uncontrolledResources: "Uncontrolled resources",
    uncontrolledResourcesBody: "This protocol came from a shared local process or a legacy report. Quality remains visible, but time and memory should not support formal comparisons.",
    evaluationSemantics: "Evaluation semantics",
    evaluationSemanticsHint: "Defines rewards, candidates, regret, and cluster metrics. Compare records directly only when these semantics agree.",
    evaluationType: "Evaluation type",
    expectedObservedReward: "Expected reward → observed feedback",
    candidateGeneration: "Candidate set",
    regretComparator: "Regret and comparator",
    clusterLabels: "Ground-truth cluster labels",
    pairedStreams: "Paired streams",
    pairingVerified: "Verified identical",
    pairingMismatch: "Stream mismatch",
    pairingUnavailable: "Not verified",
    pairingSingleAgent: "Single agent; not applicable",
    labelsAvailable: "Available",
    labelsUnavailable: "Unavailable",
    semanticsUnknown: "Not recorded",
    noArenaMatch: "No Arena protocol matches the current filters.",
    missingMemoryNote: "Legacy records without memory remain in the table but are excluded from memory-aware Pareto frontiers.",
    metricEfficiency: "Algorithm interaction and end-to-end time, plus peak RSS from each isolated run. Compare efficiency only under the same protocol and resource limits.",
    source: "Source",
    demoSource: "Example data",
    loadedSource: "Local report",
    passed: "Passed",
    failed: "Failed",
    policy: "Policy",
    users: "Users",
    arms: "Arms",
    seeds: "Seeds",
    delivery: "Delivery",
    period: "Period",
    dataset: "Dataset",
    agents: "Agents",
    runs: "Runs",
    steps: "Steps",
    rounds: "Rounds",
    mode: "Mode",
    contract: "Contract",
    timestamp: "Timestamp",
    acceptance: "Connectivity acceptance",
    acceptanceHint: "Summary of scenarios, seed-runs, native task sets, and pending feedback.",
    scenarios: "Scenarios",
    seedRuns: "Seed-runs",
    nativeTaskSets: "Native task sets",
    pendingFeedback: "Pending feedback",
    envMode: "Environment × interaction mode",
    envModeHint: "Each cell shows the observed execution path and selection → feedback API. Click a cell to filter the results below.",
    environment: "Environment",
    step: "Single-event step",
    task_set: "Task set",
    round: "Multi-arrival round",
    missing: "Missing",
    released: "Released",
    pending: "Pending",
    healthyTitle: "Connectivity checks passed",
    healthyBody: "Every scenario passed, native task sets used batch APIs, and no feedback remained pending at the end of evaluation.",
    attentionTitle: "Connectivity checks did not fully pass",
    attentionBody: "Inspect failed cells, error messages, or non-zero pending feedback.",
    metricCompare: "Metric comparison",
    metricCompareHint: "Filter by environment and interaction mode. Reward scales may differ across environments.",
    search: "Search",
    searchPlaceholder: "Environment, feedback, or execution path…",
    allEnvs: "All environments",
    allModes: "All modes",
    metricDirectionUp: "Higher is better",
    metricDirectionDown: "Lower is better",
    metricDirectionZero: "Should be zero",
    noMetricData: "No applicable metric data in the current filter.",
    scenarioDetails: "Scenario details",
    scenarioDetailsHint: "A dash means the metric does not apply to this feedback type.",
    filtered: "Showing {shown} / {total} scenarios",
    interactions: "Interactions",
    avgReward: "Avg reward",
    avgRegret: "Avg regret",
    hitRate: "Hit rate",
    ctr: "CTR",
    ndcg: "NDCG@1",
    time: "Time (s)",
    summary: "Result summary",
    summaryHint: "Sorted by mean cumulative regret from low to high.",
    agent: "Agent",
    cumulativeRegret: "Cumulative regret",
    cumulativeReward: "Cumulative reward",
    clusterRecovery: "Cluster recovery quality",
    clusterHint: "ARI/F1 are permutation-invariant; 1.0 is perfect recovery and roughly 0 is chance.",
    rankings: "Rankings by perspective",
    significance: "Pairwise significance",
    significanceNeedTwo: "At least two agents are required for pairwise significance.",
    significanceUnavailable: "No per-seed samples in the report and no significance.json loaded.",
    curveRegret: "Cumulative regret curve",
    curveReward: "Reward curve",
    curveHint: "Shaded band is ±1 standard deviation across seeds; x-axis unit is {unit}.",
    interactionUnit: "interaction",
    roundUnit: "logical round",
    bestNote: "The diamond marks the lowest mean cumulative regret in this report.",
    singleNote: "This report contains one agent.",
    feedbackBinary: "Binary Bernoulli",
    feedbackContinuous: "Continuous reward",
    feedbackMatrix: "Matrix reward",
  },
};

const METRICS = [
  { key: "mean_reward", label: "avgReward", direction: "up", digits: 3 },
  { key: "mean_regret", label: "avgRegret", direction: "down", digits: 3 },
  { key: "hit_rate", label: "hitRate", direction: "up", digits: 3 },
  { key: "ctr", label: "ctr", direction: "up", digits: 3 },
  { key: "ndcg_at_1", label: "ndcg", direction: "up", digits: 3 },
  { key: "total_seconds", label: "time", direction: "down", digits: 4 },
  { key: "mean_feedback_pending_end", label: "pendingFeedback", direction: "zero", digits: 0 },
];

const COLORS = ["#3d6fc2", "#187d74", "#df6845", "#b7791f", "#8056a8", "#2b8993", "#c95678", "#788790"];

const state = {
  lang: detectDefaultLang(),
  report: null,
  smoke: null,
  arena: null,
  significance: null,
  sourceName: "",
  demo: false,
  metric: "mean_reward",
  filters: { search: "", environment: "", mode: "" },
  arenaProtocol: "",
  arenaFilters: {
    dataset: "",
    feedback: "",
    mode: "",
    xMetric: "interaction_seconds",
  },
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const drop = $("#drop");
const fileInput = $("#file");
const content = $("#content");
const message = $("#message");

function readStorage(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function writeStorage(key, value) {
  try { localStorage.setItem(key, value); } catch { /* device-local preference only */ }
}

function detectDefaultLang() {
  const stored = readStorage(STORAGE_KEY_LANG);
  if (stored === "zh" || stored === "en") return stored;
  return /^zh(-|$)/i.test(navigator.language || "") ? "zh" : "en";
}

function tr(key, replacements = {}) {
  let text = COPY[state.lang][key] ?? COPY.en[key] ?? key;
  for (const [name, value] of Object.entries(replacements)) {
    text = text.replaceAll(`{${name}}`, String(value));
  }
  return text;
}

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, char => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
  })[char]);
}

function get(object, path, fallback = undefined) {
  const result = path.split(".").reduce(
    (value, key) => (value && value[key] != null ? value[key] : undefined),
    object,
  );
  return result ?? fallback;
}

function scalar(value) {
  return value && typeof value === "object" && "mean" in value ? value.mean : value;
}

function finite(value) {
  const raw = scalar(value);
  if (raw == null || raw === "") return null;
  const number = Number(raw);
  return Number.isFinite(number) ? number : null;
}

function fmt(value, digits = 2) {
  const number = finite(value);
  return number == null ? "—" : number.toFixed(digits);
}

function applyStaticTranslations() {
  $$('[data-i18n]').forEach(element => {
    element.textContent = tr(element.dataset.i18n);
  });
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  document.title = tr("pageTitle");
  $("#lang-zh").classList.toggle("active", state.lang === "zh");
  $("#lang-en").classList.toggle("active", state.lang === "en");
  const importTitle = $("#drop h2");
  if (importTitle) importTitle.textContent = tr(state.report || state.smoke || state.arena ? "importCompactTitle" : "importTitle");
}

function showMessage(text, type = "info") {
  message.textContent = text;
  message.className = `message visible ${type}`;
}

function clearMessage() {
  message.textContent = "";
  message.className = "message";
}

function compactImporter() {
  drop.classList.toggle("compact", Boolean(state.report || state.smoke || state.arena));
}

async function loadFiles(fileList) {
  clearMessage();
  let recognized = false;
  for (const file of [...fileList]) {
    let data;
    try {
      data = JSON.parse(await file.text());
    } catch (error) {
      showMessage(tr("invalidJson", { message: error.message }), "error");
      continue;
    }
    if (data.schema_version === "bandit-arena/v1" && Array.isArray(data.arenas)) {
      state.arena = data;
      state.smoke = null;
      state.report = null;
      state.sourceName = file.name;
      state.demo = false;
      state.arenaProtocol = "";
      recognized = true;
    } else if (Array.isArray(data.scenarios)) {
      state.smoke = data;
      state.report = null;
      state.arena = null;
      state.sourceName = file.name;
      state.demo = false;
      recognized = true;
    } else if (data.results) {
      state.report = data;
      state.smoke = null;
      state.arena = null;
      state.sourceName = file.name;
      state.demo = false;
      recognized = true;
    } else if (Array.isArray(data.pairs) && Array.isArray(data.ranking)) {
      state.significance = data;
      showMessage(tr("significanceLoaded"));
      recognized = true;
    }
  }
  if (!recognized) showMessage(tr("unknownJson"), "error");
  if (recognized) {
    render();
    focusReport();
  }
  fileInput.value = "";
}

function buildDemoSmoke() {
  const modes = ["step", "task_set", "round"];
  const specs = [
    ["mab", "binary (Bernoulli)", [0.354, 0.417, 0.338], [0.421, 0.417, 0.444], [0.299, 0.306, 0.260], true],
    ["synthetic", "continuous (Gaussian, unclipped)", [0.484, 0.450, 0.508], [0.310, 0.346, 0.311], [0.229, 0.215, 0.273], false],
    ["clustering", "binary (Bernoulli)", [0.681, 0.750, 0.678], [0.015, 0.019, 0.013], [0.292, 0.243, 0.275], true],
    ["heterogeneous", "continuous (Gaussian, clipped)", [0.554, 0.542, 0.544], [0.261, 0.271, 0.261], [0.243, 0.271, 0.255], false],
    ["real_data", "matrix", [0.813, 0.814, 0.818], [0.078, 0.077, 0.077], [0.194, 0.250, 0.267], false],
    ["bandit_dataset", "matrix", [0.374, 0.379, 0.345], [0.526, 0.521, 0.555], [0.299, 0.306, 0.260], false],
  ];
  const scenarios = [];
  for (const [environment, feedback, rewards, regrets, hits, binary] of specs) {
    modes.forEach((mode, index) => {
      scenarios.push({
        status: "passed",
        environment,
        feedback,
        mode,
        horizon: mode === "step" ? 48 : mode === "task_set" ? 12 : 24,
        mean_interactions: mode === "round" ? 51.333 : 48,
        mean_reward: rewards[index],
        mean_regret: regrets[index],
        hit_rate: hits[index],
        ctr: binary ? rewards[index] : null,
        ndcg_at_1: binary ? rewards[index] : Math.min(1, rewards[index] + 0.10),
        total_seconds: 0.003 + index * 0.002,
        execution_path: mode === "step" ? "scalar" : mode === "task_set" ? "native_batch" : "round_multi_arrival",
        selection_api: mode === "task_set" ? "select_arms" : "select_arm",
        feedback_api: mode === "step" ? "update" : mode === "task_set" ? "update_interactions" : "update_batch",
        mean_feedback_released: mode === "round" ? 51.333 : null,
        mean_feedback_pending_end: mode === "round" ? 0 : null,
        error: "",
      });
    });
  }
  return {
    meta: {
      agent: "_framework_uniform_random",
      environments: specs.map(spec => spec[0]),
      modes,
      seeds: [0, 1, 2],
      n_users: 4,
      n_arms: 4,
      round_feedback: { delivery: "periodic", period: 4 },
    },
    scenarios,
  };
}

function buildDemoArena() {
  const specs = [
    ["periodic_offline", 0.180, 0.72, 0.78, 61],
    ["linucb", 0.140, 1.90, 2.02, 83],
    ["club", 0.100, 3.30, 3.52, 124],
    ["sclub", 0.085, 4.40, 4.69, 142],
    ["egreedy", 0.240, 1.20, 1.27, 65],
  ];
  const points = specs.map(([agent, regret, interaction, endToEnd, memory], index) => ({
    run_id: `run_demo_${index}`,
    candidate_id: `candidate_demo_${agent}`,
    agent,
    agent_params: {},
    status: "completed",
    completed_runs: 5,
    requested_runs: 5,
    quality: { name: "avg_regret", direction: "minimize", value: { mean: regret, std: regret * 0.08 } },
    efficiency: {
      interaction_seconds: { mean: interaction, std: interaction * 0.04 },
      algorithm_end_to_end_seconds: { mean: endToEnd, std: endToEnd * 0.04 },
      peak_rss_mib: { mean: memory, std: memory * 0.03 },
      peak_rss_delta_mib: { mean: memory - 48, std: 1.2 },
    },
    timestamp: "2026-08-04T12:00:00+00:00",
    source_report: "arena_demo.json",
    failures: [],
  }));
  const frontier = points.filter(point => point.agent !== "egreedy").map(point => point.run_id);
  return {
    schema_version: "bandit-arena/v1",
    generated_at: "2026-08-04T12:00:00+00:00",
    summary: { n_settings: 1, n_arenas: 1, n_records: points.length, n_candidates: points.length },
    arenas: [{
      setting_id: "setting_demo_linear_continuous",
      protocol_id: "protocol_demo_controlled",
      setting: {
        dataset: { name: "synthetic", n_users: 50, n_items: 500, dim: 20 },
        reward: { feedback_type: "continuous", reward_mode: "continuous" },
        interaction: { mode: "task_set" },
        evaluation_spec_schema_version: "bandit-evaluation-spec/v1",
        evaluation_type: "simulation",
        semantic_identity_included: true,
        reward_spec: {
          expected_reward_mode: "user_parameter_dot_candidate_context",
          observed_reward_mode: "gaussian_noise_after_linear_score",
          regret_definition: "pseudo",
          comparator: "best_expected_reward_in_offered_menu",
        },
        candidate_spec: {
          policy: "fresh_iid_menu",
          scope: "interaction",
          source: "synthetic_context_distribution",
        },
        cluster_spec: {
          labels_available: true,
          label_source: "generated_user_cluster_ids",
        },
      },
      protocol: {
        evaluation: { horizon: 5000, horizon_unit: "logical_rounds", n_runs: 5, seeds: [0, 1, 2, 3, 4] },
        resources: { mode: "docker", isolation: "agent_seed", cpus: 2, memory_limit: "4g", omp_num_threads: 1, image: "bandit-eval:demo", efficiency_comparable: true },
        stream_verification: {
          schema_version: "bandit-exogenous-stream/v1",
          pairing_verified: true,
          paired_consistent: true,
          unavailable_reason: null,
        },
      },
      primary_metric: { name: "avg_regret", direction: "minimize", value: null },
      records: points,
      points,
      pareto: {
        quality_time: frontier,
        quality_end_to_end: frontier,
        quality_memory: frontier,
        quality_time_memory: frontier,
      },
    }],
  };
}

function loadDemo() {
  state.arena = buildDemoArena();
  state.smoke = null;
  state.report = null;
  state.sourceName = "arena_index.demo.json";
  state.demo = true;
  state.filters = { search: "", environment: "", mode: "" };
  state.arenaFilters = { dataset: "", feedback: "", mode: "", xMetric: "interaction_seconds" };
  state.arenaProtocol = "";
  state.metric = "mean_reward";
  clearMessage();
  render();
  focusReport();
}

function focusReport() {
  requestAnimationFrame(() => content.scrollIntoView({ behavior: "smooth", block: "start" }));
}

function sourcePill() {
  return `<span class="source-pill${state.demo ? " demo" : ""}">${esc(tr(state.demo ? "demoSource" : "loadedSource"))}: <b>${esc(state.sourceName || "JSON")}</b></span>`;
}

function metaPill(label, value) {
  return value == null || value === "" ? "" : `<span class="meta-pill">${esc(label)}: <b>${esc(value)}</b></span>`;
}

function reportBanner(titleKey, subtitleKey, metaHtml, passed = null) {
  const status = passed == null ? "" : `<span class="status-chip ${passed ? "passed" : "failed"}">${esc(tr(passed ? "passed" : "failed"))}</span>`;
  return `<section class="report-banner">
    <div>
      <div class="source-row">${sourcePill()}${status}</div>
      <h2>${esc(tr(titleKey))}</h2>
      <p>${esc(tr(subtitleKey))}</p>
      <div class="report-meta">${metaHtml}</div>
    </div>
    <button class="button button-secondary" id="replace-report" type="button">${esc(tr("chooseFile"))}</button>
  </section>`;
}

function render() {
  applyStaticTranslations();
  compactImporter();
  if (state.arena) renderArenaIndex(state.arena);
  else if (state.smoke) renderSmokeSummary(state.smoke);
  else if (state.report) renderBenchmarkReport(state.report);
  else content.innerHTML = "";
}

function uniqueSorted(values) {
  return [...new Set(values.filter(value => value != null && value !== ""))]
    .sort((a, b) => String(a).localeCompare(String(b)));
}

function arenaDataset(arena) {
  return String(get(arena, "setting.dataset.name", "unknown"));
}

function arenaFeedback(arena) {
  return String(get(arena, "setting.reward.feedback_type", "unspecified"));
}

function arenaMode(arena) {
  return String(get(arena, "setting.interaction.mode", "step"));
}

function arenaProtocolLabel(arena) {
  const runs = get(arena, "protocol.evaluation.n_runs", "—");
  const shortId = String(arena.protocol_id || "").replace(/^protocol_/, "").slice(0, 8);
  return `${arenaDataset(arena)} · ${feedbackLabel(arenaFeedback(arena))} · ${modeLabel(arenaMode(arena))} · ${runs}× · ${shortId}`;
}

function evaluationTypeLabel(value) {
  const labels = {
    simulation: { zh: "纯仿真", en: "Simulation" },
    semi_synthetic: { zh: "半合成", en: "Semi-synthetic" },
    direct_replay: { zh: "直接回放", en: "Direct replay" },
    legacy: { zh: "旧报告", en: "Legacy report" },
    unknown: { zh: "未知", en: "Unknown" },
  };
  return labels[value]?.[state.lang] ?? value ?? tr("semanticsUnknown");
}

function semanticValue(value) {
  return value == null || value === "" || value === "unknown"
    ? tr("semanticsUnknown")
    : String(value);
}

function streamVerificationLabel(stream) {
  if (!stream) return tr("pairingUnavailable");
  if (stream.pairing_verified === true) return tr("pairingVerified");
  if (stream.paired_consistent === false) return tr("pairingMismatch");
  if (stream.unavailable_reason === "requires_at_least_two_agents") return tr("pairingSingleAgent");
  return tr("pairingUnavailable");
}

function evaluationSemanticsPanel(container) {
  const setting = container.setting || {};
  const reward = setting.reward_spec || {};
  const candidates = setting.candidate_spec || {};
  const clusters = setting.cluster_spec || {};
  const stream = get(container, "protocol.stream_verification", null);
  const labels = clusters.labels_available === true
    ? tr("labelsAvailable")
    : clusters.labels_available === false
      ? tr("labelsUnavailable")
      : tr("semanticsUnknown");
  const schema = setting.evaluation_spec_schema_version || setting.schema_version || "legacy";
  return `<section class="panel protocol-spec-panel">
    <div class="panel-head"><div><p class="eyebrow">SEMANTICS</p><h2>${esc(tr("evaluationSemantics"))}</h2></div><p>${esc(tr("evaluationSemanticsHint"))}<br><code>${esc(schema)}</code></p></div>
    <div class="stat-grid">
      ${arenaStat(tr("evaluationType"), evaluationTypeLabel(setting.evaluation_type))}
      ${arenaStat(tr("expectedObservedReward"), `${semanticValue(reward.expected_reward_mode)} → ${semanticValue(reward.observed_reward_mode)}`)}
      ${arenaStat(tr("candidateGeneration"), semanticValue(candidates.policy), [candidates.scope, candidates.source].filter(Boolean).join(" · "))}
      ${arenaStat(tr("regretComparator"), semanticValue(reward.regret_definition), semanticValue(reward.comparator))}
      ${arenaStat(tr("clusterLabels"), labels, semanticValue(clusters.label_source))}
      ${arenaStat(tr("pairedStreams"), streamVerificationLabel(stream), semanticValue(stream?.unavailable_reason))}
    </div>
  </section>`;
}

function arenaFilterOptions(values, selected, allLabel, label = value => value) {
  return `<option value="">${esc(allLabel)}</option>${values.map(value => `<option value="${esc(value)}"${selected === value ? " selected" : ""}>${esc(label(value))}</option>`).join("")}`;
}

function filteredArenas(index) {
  return (index.arenas || []).filter(arena => {
    if (state.arenaFilters.dataset && arenaDataset(arena) !== state.arenaFilters.dataset) return false;
    if (state.arenaFilters.feedback && arenaFeedback(arena) !== state.arenaFilters.feedback) return false;
    if (state.arenaFilters.mode && arenaMode(arena) !== state.arenaFilters.mode) return false;
    return true;
  });
}

function arenaStat(label, value, note = "") {
  return `<article class="stat"><span>${esc(label)}</span><strong>${esc(value)}</strong><span class="note">${esc(note)}</span></article>`;
}

function renderArenaIndex(index) {
  const arenas = Array.isArray(index.arenas) ? index.arenas : [];
  const datasets = uniqueSorted(arenas.map(arenaDataset));
  const feedback = uniqueSorted(arenas.map(arenaFeedback));
  const modes = uniqueSorted(arenas.map(arenaMode));
  const matching = filteredArenas(index);
  if (!matching.some(arena => arena.protocol_id === state.arenaProtocol)) {
    state.arenaProtocol = matching[0]?.protocol_id || "";
  }
  const selected = matching.find(arena => arena.protocol_id === state.arenaProtocol) || null;
  const summary = index.summary || {};
  const bannerMeta = metaPill("schema", index.schema_version) +
    metaPill(tr("timestamp"), index.generated_at);
  const filterPanel = `<section class="panel arena-index-panel">
    <div class="panel-head"><div><p class="eyebrow">ARENA INDEX</p><h2>${esc(tr("arenaOverview"))}</h2></div><p>${esc(tr("arenaOverviewHint"))}</p></div>
    <div class="stat-grid">
      ${arenaStat(tr("settings"), summary.n_settings ?? 0, "setting_id")}
      ${arenaStat(tr("protocols"), summary.n_arenas ?? arenas.length, "protocol_id")}
      ${arenaStat(tr("records"), summary.n_records ?? 0, "run_id")}
      ${arenaStat(tr("candidates"), summary.n_candidates ?? 0, "candidate_id")}
    </div>
    <div class="filter-bar arena-filter-bar">
      <div class="filter-field"><label for="arena-filter-dataset">${esc(tr("dataset"))}</label><select id="arena-filter-dataset">${arenaFilterOptions(datasets, state.arenaFilters.dataset, tr("allDatasets"))}</select></div>
      <div class="filter-field"><label for="arena-filter-feedback">${esc(tr("feedback"))}</label><select id="arena-filter-feedback">${arenaFilterOptions(feedback, state.arenaFilters.feedback, tr("allFeedback"), feedbackLabel)}</select></div>
      <div class="filter-field"><label for="arena-filter-mode">${esc(tr("mode"))}</label><select id="arena-filter-mode">${arenaFilterOptions(modes, state.arenaFilters.mode, tr("allInteractionModes"), modeLabel)}</select></div>
      <div class="filter-field"><label for="arena-filter-protocol">${esc(tr("protocol"))}</label><select id="arena-filter-protocol">${matching.map(arena => `<option value="${esc(arena.protocol_id)}"${state.arenaProtocol === arena.protocol_id ? " selected" : ""}>${esc(arenaProtocolLabel(arena))}</option>`).join("")}</select></div>
    </div>
  </section>`;

  if (!selected) {
    content.innerHTML = reportBanner("arenaTitle", "arenaSubtitle", bannerMeta) + filterPanel +
      `<div class="empty-state">${esc(tr("noArenaMatch"))}</div>`;
    bindCommonControls();
    bindArenaControls(index);
    return;
  }

  const resources = get(selected, "protocol.resources", {});
  const controlled = resources.efficiency_comparable === true && resources.isolation === "agent_seed";
  const resourceMeta = [
    `${resources.cpus ?? "—"} CPU`,
    resources.memory_limit || "—",
    `OMP ${resources.omp_num_threads ?? "—"}`,
    resources.image || resources.mode || "—",
  ].join(" · ");
  const quality = selected.primary_metric || {};
  const points = Array.isArray(selected.points) ? selected.points : [];
  const missingMemory = points.filter(point => finite(get(point, "efficiency.peak_rss_mib.mean")) == null).length;

  content.innerHTML = reportBanner("arenaTitle", "arenaSubtitle", bannerMeta) + filterPanel +
    evaluationSemanticsPanel(selected) +
    `<div class="insight ${controlled ? "" : "warn"}">
      <span class="insight-mark">${controlled ? "✓" : "!"}</span>
      <div><strong>${esc(tr(controlled ? "controlledResources" : "uncontrolledResources"))}</strong><p>${esc(tr(controlled ? "controlledResourcesBody" : "uncontrolledResourcesBody"))} ${esc(resourceMeta)}</p></div>
    </div>` +
    arenaParetoPanel(selected, quality, points) + arenaTablePanel(selected, quality, points, missingMemory);
  bindCommonControls();
  bindArenaControls(index);
  drawArenaPareto(selected);
}

function arenaXAxisSpec() {
  const specs = {
    interaction_seconds: {
      path: "efficiency.interaction_seconds.mean",
      label: "interactionTime",
      pareto: "quality_time",
    },
    algorithm_end_to_end_seconds: {
      path: "efficiency.algorithm_end_to_end_seconds.mean",
      label: "endToEndTime",
      pareto: "quality_end_to_end",
    },
    peak_rss_mib: {
      path: "efficiency.peak_rss_mib.mean",
      label: "peakMemory",
      pareto: "quality_memory",
    },
  };
  return specs[state.arenaFilters.xMetric] || specs.interaction_seconds;
}

function arenaParetoPanel(arena, quality, points) {
  const xSpec = arenaXAxisSpec();
  const agents = uniqueSorted(points.map(point => point.agent));
  const legend = agents.map((agent, index) => `<span><i style="background:${colorFor(index)}"></i>${esc(agent)}</span>`).join("");
  const xLabels = {
    interaction_seconds: "interactionTime",
    algorithm_end_to_end_seconds: "endToEndTime",
    peak_rss_mib: "peakMemory",
  };
  return `<section class="panel">
    <div class="panel-head"><div><p class="eyebrow">PARETO</p><h2>${esc(tr("paretoTitle"))}</h2></div><p>${esc(tr("paretoHint"))}</p></div>
    <div class="arena-chart-controls">
      <div class="filter-field"><label for="arena-x-metric">${esc(tr("xAxis"))}</label><select id="arena-x-metric">
        ${["interaction_seconds", "algorithm_end_to_end_seconds", "peak_rss_mib"].map(key => `<option value="${key}"${state.arenaFilters.xMetric === key ? " selected" : ""}>${esc(tr(xLabels[key]))}</option>`).join("")}
      </select></div>
      <div class="arena-axis-note"><b>${esc(quality.name || tr("quality"))}</b><span>${esc(quality.direction === "maximize" ? tr("metricDirectionUp") : tr("metricDirectionDown"))} · ${esc(tr(xSpec.label))}: ${esc(tr("metricDirectionDown"))}</span></div>
    </div>
    <svg class="chart-svg arena-pareto-svg" id="arena-pareto" role="img" aria-label="${esc(tr("paretoTitle"))}"></svg>
    <div class="legend">${legend}<span class="frontier-legend"><i></i>${esc(tr("frontier3d"))}</span></div>
  </section>`;
}

function arenaMeanStd(summary, digits = 3) {
  if (finite(summary?.mean) == null) return "—";
  const std = finite(summary?.std);
  return std == null ? fmt(summary.mean, digits) : `${fmt(summary.mean, digits)} ± ${fmt(std, digits)}`;
}

function arenaTablePanel(arena, quality, points, missingMemory) {
  const twoDimensional = new Set(get(arena, `pareto.${arenaXAxisSpec().pareto}`, []));
  const threeDimensional = new Set(get(arena, "pareto.quality_time_memory", []));
  const body = points.map(point => {
    const complete = point.status === "completed";
    const fronts = `${twoDimensional.has(point.run_id) ? `<span class="frontier-chip">${esc(tr("frontier2d"))}</span>` : ""}${threeDimensional.has(point.run_id) ? `<span class="frontier-chip strong">${esc(tr("frontier3d"))}</span>` : ""}` || "—";
    return `<tr>
      <td><strong>${esc(point.agent)}</strong><span class="env-key">${esc(String(point.candidate_id || "").replace(/^candidate_/, ""))}</span></td>
      <td>${arenaMeanStd(get(point, "quality.value"), 4)}</td>
      <td>${arenaMeanStd(get(point, "efficiency.interaction_seconds"), 3)}</td>
      <td>${arenaMeanStd(get(point, "efficiency.algorithm_end_to_end_seconds"), 3)}</td>
      <td>${arenaMeanStd(get(point, "efficiency.peak_rss_mib"), 1)}</td>
      <td>${arenaMeanStd(get(point, "efficiency.peak_rss_delta_mib"), 1)}</td>
      <td>${fronts}</td>
      <td><span class="status-chip ${complete ? "passed" : "failed"}">${esc(tr(complete ? "complete" : "partial"))} ${esc(`${point.completed_runs}/${point.requested_runs}`)}</span></td>
    </tr>`;
  }).join("");
  const note = missingMemory ? `<div class="note">${esc(tr("missingMemoryNote"))} (${missingMemory})</div>` : "";
  return `<section class="panel">
    <div class="panel-head"><div><p class="eyebrow">RESULTS</p><h2>${esc(arenaDataset(arena))} · ${esc(feedbackLabel(arenaFeedback(arena)))}</h2></div><p><code>${esc(arena.protocol_id)}</code><br>${esc(quality.name || tr("quality"))}</p></div>
    <div class="table-wrap"><table class="arena-table"><thead><tr>
      <th>${esc(tr("agent"))}</th><th>${esc(tr("quality"))} (mean±std)</th><th>${esc(tr("interactionTime"))}</th><th>${esc(tr("endToEndTime"))}</th><th>${esc(tr("peakMemory"))}</th><th>${esc(tr("memoryDelta"))}</th><th>${esc(tr("frontier"))}</th><th>Status</th>
    </tr></thead><tbody>${body}</tbody></table></div>${note}
  </section>`;
}

function bindArenaControls(index) {
  const bindings = [
    ["#arena-filter-dataset", "dataset", true],
    ["#arena-filter-feedback", "feedback", true],
    ["#arena-filter-mode", "mode", true],
    ["#arena-x-metric", "xMetric", false],
  ];
  bindings.forEach(([selector, key, resetProtocol]) => {
    $(selector)?.addEventListener("change", event => {
      state.arenaFilters[key] = event.target.value;
      if (resetProtocol) state.arenaProtocol = "";
      renderArenaIndex(index);
    });
  });
  $("#arena-filter-protocol")?.addEventListener("change", event => {
    state.arenaProtocol = event.target.value;
    renderArenaIndex(index);
  });
}

function drawArenaPareto(arena) {
  const svg = document.getElementById("arena-pareto");
  if (!svg) return;
  const xSpec = arenaXAxisSpec();
  const points = (arena.points || []).map((point, index) => ({
    point,
    index,
    x: finite(get(point, xSpec.path)),
    y: finite(get(point, "quality.value.mean")),
    memory: finite(get(point, "efficiency.peak_rss_mib.mean")),
  })).filter(item => item.x != null && item.y != null);
  if (!points.length) {
    svg.outerHTML = `<div class="empty-state">${esc(tr("noMetricData"))}</div>`;
    return;
  }
  const width = svg.clientWidth || 980;
  const height = 380;
  const padding = { left: 72, right: 26, top: 24, bottom: 52 };
  const xValues = points.map(item => item.x);
  const yValues = points.map(item => item.y);
  let xMin = Math.min(...xValues);
  let xMax = Math.max(...xValues);
  let yMin = Math.min(...yValues);
  let yMax = Math.max(...yValues);
  if (xMin === xMax) { xMin -= Math.max(1, Math.abs(xMin) * 0.1); xMax += Math.max(1, Math.abs(xMax) * 0.1); }
  if (yMin === yMax) { yMin -= Math.max(0.1, Math.abs(yMin) * 0.1); yMax += Math.max(0.1, Math.abs(yMax) * 0.1); }
  const xPad = (xMax - xMin) * 0.06;
  const yPad = (yMax - yMin) * 0.09;
  xMin -= xPad; xMax += xPad; yMin -= yPad; yMax += yPad;
  const x = value => padding.left + (value - xMin) / (xMax - xMin) * (width - padding.left - padding.right);
  const y = value => height - padding.bottom - (value - yMin) / (yMax - yMin) * (height - padding.top - padding.bottom);
  const agents = uniqueSorted(points.map(item => item.point.agent));
  const color = agent => colorFor(agents.indexOf(agent));
  const front2d = new Set(get(arena, `pareto.${xSpec.pareto}`, []));
  const front3d = new Set(get(arena, "pareto.quality_time_memory", []));
  const memoryValues = points.map(item => item.memory).filter(value => value != null);
  const memoryMin = memoryValues.length ? Math.min(...memoryValues) : 0;
  const memoryMax = memoryValues.length ? Math.max(...memoryValues) : 0;
  const radius = value => value == null ? 6 : memoryMax === memoryMin ? 9 : 6 + 8 * Math.sqrt((value - memoryMin) / (memoryMax - memoryMin));
  let markup = `<rect x="0" y="0" width="${width}" height="${height}" fill="transparent"/>`;
  for (let grid = 0; grid <= 4; grid += 1) {
    const xValue = xMin + (xMax - xMin) * grid / 4;
    const yValue = yMin + (yMax - yMin) * grid / 4;
    markup += `<line x1="${x(xValue)}" y1="${padding.top}" x2="${x(xValue)}" y2="${height - padding.bottom}" stroke="#e7ebe6"/>`;
    markup += `<line x1="${padding.left}" y1="${y(yValue)}" x2="${width - padding.right}" y2="${y(yValue)}" stroke="#e7ebe6"/>`;
    markup += `<text x="${x(xValue)}" y="${height - 25}" fill="#788790" font-size="10" text-anchor="middle">${xValue.toPrecision(3)}</text>`;
    markup += `<text x="${padding.left - 10}" y="${y(yValue) + 4}" fill="#788790" font-size="10" text-anchor="end">${yValue.toPrecision(3)}</text>`;
  }
  const frontier = points.filter(item => front2d.has(item.point.run_id)).sort((a, b) => a.x - b.x);
  if (frontier.length > 1) {
    markup += `<path d="${frontier.map((item, index) => `${index ? "L" : "M"} ${x(item.x)} ${y(item.y)}`).join(" ")}" fill="none" stroke="#102638" stroke-width="1.5" stroke-dasharray="5 4" opacity=".55"/>`;
  }
  points.forEach(item => {
    const strong = front3d.has(item.point.run_id);
    markup += `<circle cx="${x(item.x)}" cy="${y(item.y)}" r="${radius(item.memory)}" fill="${color(item.point.agent)}" fill-opacity=".78" stroke="${strong ? "#102638" : "#ffffff"}" stroke-width="${strong ? 3 : 1.5}"><title>${esc(item.point.agent)} · ${esc(get(item.point, "quality.name", "quality"))}=${esc(fmt(item.y, 4))} · ${esc(tr(xSpec.label))}=${esc(fmt(item.x, 3))} · RSS=${esc(fmt(item.memory, 1))} MiB</title></circle>`;
  });
  markup += `<text x="${(padding.left + width - padding.right) / 2}" y="${height - 7}" fill="#4c5d69" font-size="11" text-anchor="middle">${esc(tr(xSpec.label))} ↓</text>`;
  markup += `<text x="17" y="${height / 2}" fill="#4c5d69" font-size="11" text-anchor="middle" transform="rotate(-90 17 ${height / 2})">${esc(get(arena, "primary_metric.name", tr("quality")))}</text>`;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = markup;
}

function environmentLabel(key) {
  const labels = {
    mab: { zh: "随机多臂老虎机", en: "Stochastic MAB" },
    synthetic: { zh: "合成线性环境", en: "Synthetic linear" },
    clustering: { zh: "用户聚类环境", en: "User clustering" },
    heterogeneous: { zh: "异质用户-物品", en: "Heterogeneous user-item" },
    real_data: { zh: "真实数据环境", en: "Real data" },
    bandit_dataset: { zh: "基准数据集", en: "Benchmark dataset" },
  };
  return labels[key]?.[state.lang] ?? key;
}

function modeLabel(mode) {
  return tr(mode);
}

function feedbackLabel(feedback) {
  const text = String(feedback || "");
  if (/binary|bernoulli/i.test(text)) return tr("feedbackBinary");
  if (/continuous|gaussian/i.test(text)) return tr("feedbackContinuous");
  if (/matrix/i.test(text)) return tr("feedbackMatrix");
  return text;
}

function renderSmokeSummary(smoke) {
  const meta = smoke.meta || {};
  const scenarios = Array.isArray(smoke.scenarios) ? smoke.scenarios : [];
  const environments = meta.environments || [...new Set(scenarios.map(row => row.environment))];
  const modes = meta.modes || ["step", "task_set", "round"];
  const passed = scenarios.filter(row => row.status === "passed").length;
  const taskRows = scenarios.filter(row => row.mode === "task_set");
  const native = taskRows.filter(row => row.status === "passed" && row.execution_path === "native_batch" && row.selection_api === "select_arms" && row.feedback_api === "update_interactions").length;
  const roundRows = scenarios.filter(row => row.mode === "round");
  const pending = roundRows.reduce((sum, row) => sum + Number(row.mean_feedback_pending_end || 0), 0);
  const seedCount = Array.isArray(meta.seeds) ? meta.seeds.length : 0;
  const allPassed = scenarios.length > 0 && passed === scenarios.length;
  const allNative = taskRows.length > 0 && native === taskRows.length;
  const noPending = roundRows.length > 0 && pending === 0;
  const healthy = allPassed && allNative && noPending;

  const bannerMeta = metaPill(tr("policy"), meta.agent) +
    metaPill(tr("users"), meta.n_users) + metaPill(tr("arms"), meta.n_arms) +
    metaPill(tr("seeds"), seedCount) + metaPill(tr("delivery"), get(meta, "round_feedback.delivery")) +
    metaPill(tr("period"), get(meta, "round_feedback.period"));

  content.innerHTML = reportBanner("connectivityTitle", "connectivitySubtitle", bannerMeta, healthy) +
    `<section class="panel">
      <div class="panel-head"><div><p class="eyebrow">STATUS</p><h2>${esc(tr("acceptance"))}</h2></div><p>${esc(tr("acceptanceHint"))}</p></div>
      <div class="stat-grid">
        ${smokeStat(tr("scenarios"), `${passed}/${scenarios.length}`, "environment × mode", allPassed)}
        ${smokeStat(tr("seedRuns"), scenarios.length * seedCount, `${seedCount} deterministic seeds`, allPassed)}
        ${smokeStat(tr("nativeTaskSets"), `${native}/${taskRows.length}`, "select_arms → update_interactions", allNative)}
        ${smokeStat(tr("pendingFeedback"), fmt(pending, 0), "after periodic release", noPending)}
      </div>
    </section>
    <div class="insight">
      <span class="insight-mark">${healthy ? "✓" : "!"}</span>
      <div><strong>${esc(tr(healthy ? "healthyTitle" : "attentionTitle"))}</strong><p>${esc(tr(healthy ? "healthyBody" : "attentionBody"))}</p></div>
    </div>
    ${renderConnectivityMatrix(environments, modes, scenarios)}
    ${renderMetricWorkspace(environments, modes, scenarios)}
    ${renderScenarioPanel(scenarios)}`;

  bindCommonControls();
  bindSmokeControls(scenarios);
  updateSmokeViews(scenarios);
}

function smokeStat(label, value, note, good) {
  return `<article class="stat${good ? " good" : " warn"}"><span>${esc(label)}</span><strong>${esc(value)}</strong><span class="note">${esc(note)}</span></article>`;
}

function renderConnectivityMatrix(environments, modes, scenarios) {
  let rows = "";
  for (const environment of environments) {
    const envRows = scenarios.filter(row => row.environment === environment);
    rows += `<tr><td><span class="env-name">${esc(environmentLabel(environment))}</span><span class="env-key">${esc(environment)} · ${esc(feedbackLabel(envRows[0]?.feedback))}</span></td>`;
    for (const mode of modes) {
      rows += `<td>${smokeCell(envRows.find(row => row.mode === mode))}</td>`;
    }
    rows += "</tr>";
  }
  return `<section class="panel">
    <div class="panel-head"><div><p class="eyebrow">PROTOCOL</p><h2>${esc(tr("envMode"))}</h2></div><p>${esc(tr("envModeHint"))}</p></div>
    <div class="table-wrap"><table class="matrix"><thead><tr><th>${esc(tr("environment"))}</th>${modes.map(mode => `<th>${esc(modeLabel(mode))}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>
  </section>`;
}

function smokeCell(row) {
  if (!row) return `<div class="matrix-cell missing"><span class="status failed">${esc(tr("missing"))}</span></div>`;
  const passed = row.status === "passed";
  const release = row.mode === "round" ? `<div class="api">${esc(tr("released"))} ${fmt(row.mean_feedback_released, 0)} · ${esc(tr("pending"))} ${fmt(row.mean_feedback_pending_end, 0)}</div>` : "";
  const error = !passed && row.error ? `<div class="api">${esc(row.error)}</div>` : "";
  return `<div class="matrix-cell ${passed ? "passed" : "failed"}" data-env="${esc(row.environment)}" data-mode="${esc(row.mode)}" tabindex="0" role="button">
    <span class="status ${passed ? "passed" : "failed"}">${esc(tr(passed ? "passed" : "failed"))}</span>
    <div class="path">${esc(row.execution_path || "scalar")}</div>
    <div class="api">${esc(row.selection_api || "—")} → ${esc(row.feedback_api || "—")}</div>${release}${error}
  </div>`;
}

function renderMetricWorkspace(environments, modes) {
  return `<section class="panel" id="metric-browser">
    <div class="panel-head"><div><p class="eyebrow">COMPARE</p><h2>${esc(tr("metricCompare"))}</h2></div><p>${esc(tr("metricCompareHint"))}</p></div>
    <div class="filter-bar">
      <div class="filter-field"><label for="filter-search">${esc(tr("search"))}</label><input id="filter-search" type="search" placeholder="${esc(tr("searchPlaceholder"))}" value="${esc(state.filters.search)}"></div>
      <div class="filter-field"><label for="filter-env">${esc(tr("environment"))}</label><select id="filter-env"><option value="">${esc(tr("allEnvs"))}</option>${environments.map(env => `<option value="${esc(env)}"${state.filters.environment === env ? " selected" : ""}>${esc(environmentLabel(env))}</option>`).join("")}</select></div>
      <div class="filter-field"><label for="filter-mode">${esc(tr("mode"))}</label><select id="filter-mode"><option value="">${esc(tr("allModes"))}</option>${modes.map(mode => `<option value="${esc(mode)}"${state.filters.mode === mode ? " selected" : ""}>${esc(modeLabel(mode))}</option>`).join("")}</select></div>
    </div>
    <div class="metric-tabs" role="tablist">${METRICS.map(metric => `<button class="metric-tab${state.metric === metric.key ? " active" : ""}" data-metric="${metric.key}" role="tab" aria-selected="${state.metric === metric.key}">${esc(tr(metric.label))}</button>`).join("")}</div>
    <div class="metric-chart-head"><strong id="metric-chart-title"></strong><span id="metric-direction"></span></div>
    <div class="metric-chart" id="metric-chart"></div>
  </section>`;
}

function renderScenarioPanel(scenarios) {
  return `<section class="panel">
    <div class="panel-head"><div><p class="eyebrow">DETAILS</p><h2>${esc(tr("scenarioDetails"))}</h2></div><div><p>${esc(tr("scenarioDetailsHint"))}</p><span class="filtered-count" id="filtered-count"></span></div></div>
    <div class="table-wrap"><table class="scenario-table"><thead><tr>
      <th>${esc(tr("environment"))}</th><th>${esc(tr("interactions"))}</th><th>${esc(tr("avgReward"))}</th><th>${esc(tr("avgRegret"))}</th><th>${esc(tr("hitRate"))}</th><th>${esc(tr("ctr"))}</th><th>${esc(tr("ndcg"))}</th><th>${esc(tr("released"))}</th><th>${esc(tr("pending"))}</th><th>${esc(tr("time"))}</th>
    </tr></thead><tbody id="scenario-body"></tbody></table></div>
  </section>`;
}

function bindSmokeControls(scenarios) {
  $("#filter-search")?.addEventListener("input", event => {
    state.filters.search = event.target.value;
    updateSmokeViews(scenarios);
  });
  $("#filter-env")?.addEventListener("change", event => {
    state.filters.environment = event.target.value;
    updateSmokeViews(scenarios);
  });
  $("#filter-mode")?.addEventListener("change", event => {
    state.filters.mode = event.target.value;
    updateSmokeViews(scenarios);
  });
  $$(".metric-tab").forEach(button => button.addEventListener("click", () => {
    state.metric = button.dataset.metric;
    $$(".metric-tab").forEach(item => {
      const active = item === button;
      item.classList.toggle("active", active);
      item.setAttribute("aria-selected", String(active));
    });
    updateSmokeViews(scenarios);
  }));
  $$(".matrix-cell[data-env]").forEach(cell => {
    const activate = () => {
      state.filters.environment = cell.dataset.env;
      state.filters.mode = cell.dataset.mode;
      $("#filter-env").value = state.filters.environment;
      $("#filter-mode").value = state.filters.mode;
      updateSmokeViews(scenarios);
      $("#metric-browser").scrollIntoView({ behavior: "smooth", block: "start" });
    };
    cell.addEventListener("click", activate);
    cell.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); activate(); }
    });
  });
}

function filteredScenarios(scenarios) {
  const query = state.filters.search.trim().toLowerCase();
  return scenarios.filter(row => {
    if (state.filters.environment && row.environment !== state.filters.environment) return false;
    if (state.filters.mode && row.mode !== state.filters.mode) return false;
    if (!query) return true;
    return [row.environment, environmentLabel(row.environment), row.feedback, row.execution_path, row.selection_api, row.feedback_api]
      .some(value => String(value || "").toLowerCase().includes(query));
  });
}

function updateSmokeViews(scenarios) {
  const rows = filteredScenarios(scenarios);
  renderMetricChart(rows);
  const tbody = $("#scenario-body");
  if (tbody) tbody.innerHTML = rows.map(scenarioRow).join("");
  const count = $("#filtered-count");
  if (count) count.textContent = tr("filtered", { shown: rows.length, total: scenarios.length });
}

function renderMetricChart(rows) {
  const metric = METRICS.find(item => item.key === state.metric) || METRICS[0];
  const applicable = rows.map(row => ({ row, value: finite(row[metric.key]) })).filter(item => item.value != null);
  const chart = $("#metric-chart");
  const title = $("#metric-chart-title");
  const direction = $("#metric-direction");
  if (title) title.textContent = tr(metric.label);
  if (direction) direction.textContent = tr(metric.direction === "up" ? "metricDirectionUp" : metric.direction === "down" ? "metricDirectionDown" : "metricDirectionZero");
  if (!chart) return;
  if (!applicable.length) {
    chart.innerHTML = `<div class="empty-state">${esc(tr("noMetricData"))}</div>`;
    return;
  }
  const values = applicable.map(item => item.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  chart.innerHTML = applicable.map(({ row, value }) => {
    const ratio = max === min ? 0.68 : 0.12 + 0.88 * ((value - min) / (max - min));
    return `<div class="metric-row">
      <div class="metric-label"><strong>${esc(environmentLabel(row.environment))}</strong><span>${esc(modeLabel(row.mode))}</span></div>
      <div class="metric-track"><div class="metric-fill${metric.direction !== "up" ? " lower" : ""}" style="width:${(ratio * 100).toFixed(1)}%"></div></div>
      <div class="metric-value">${fmt(value, metric.digits)}</div>
    </div>`;
  }).join("");
}

function scenarioRow(row) {
  const pending = finite(row.mean_feedback_pending_end);
  return `<tr>
    <td class="scenario-name"><strong>${esc(environmentLabel(row.environment))}</strong><span>${esc(modeLabel(row.mode))} · ${esc(feedbackLabel(row.feedback))}</span></td>
    <td>${fmt(row.mean_interactions, 0)}</td><td>${fmt(row.mean_reward, 3)}</td><td>${fmt(row.mean_regret, 3)}</td><td>${fmt(row.hit_rate, 3)}</td><td>${fmt(row.ctr, 3)}</td><td>${fmt(row.ndcg_at_1, 3)}</td><td>${fmt(row.mean_feedback_released, 0)}</td><td class="${pending === 0 ? "num-good" : pending != null ? "num-warn" : ""}">${fmt(row.mean_feedback_pending_end, 0)}</td><td>${fmt(row.total_seconds, 4)}</td>
  </tr>`;
}

function meanStd(result, key) {
  const mean = get(result, `${key}.mean`);
  const std = get(result, `${key}.std`);
  return mean == null ? null : { mean, std };
}

function renderBenchmarkReport(report) {
  const meta = report.meta || {};
  const results = report.results || {};
  const agents = meta.agents || Object.keys(results);
  const horizonLabel = meta.mode === "step" ? tr("steps") : tr("rounds");
  const useRoundCurves = ["task_set", "round"].includes(meta.mode);
  const hasCurve = key => agents.some(agent => get(results[agent], `${key}.mean`));
  const regretRound = useRoundCurves && hasCurve("round_regret_curve");
  const rewardRound = useRoundCurves && hasCurve("round_reward_curve");
  const regretKey = regretRound ? "round_regret_curve" : "regret_curve";
  const rewardKey = rewardRound ? "round_reward_curve" : "reward_curve";
  const regretUnit = regretRound ? tr("roundUnit") : tr("interactionUnit");
  const rewardUnit = rewardRound ? tr("roundUnit") : tr("interactionUnit");
  const bannerMeta = metaPill(tr("dataset"), meta.dataset) + metaPill(tr("agents"), agents.length) +
    metaPill(tr("runs"), meta.n_runs) + metaPill(horizonLabel, meta.n_steps) +
    metaPill(tr("mode"), meta.mode) + metaPill(tr("contract"), meta.contract_version) +
    metaPill(tr("timestamp"), meta.timestamp);

  const evaluationSpec = meta.evaluation_spec || {
    schema_version: "legacy",
    evaluation_type: "legacy",
    reward_spec: {},
    candidate_spec: {},
    cluster_spec: {},
  };
  const semanticContainer = {
    setting: {
      ...evaluationSpec,
      evaluation_spec_schema_version: evaluationSpec.schema_version,
    },
    protocol: { stream_verification: meta.stream_digests },
  };
  content.innerHTML = reportBanner("benchmarkTitle", "benchmarkSubtitle", bannerMeta) +
    evaluationSemanticsPanel(semanticContainer) +
    summaryPanel(agents, results) +
    curvePanel(agents, results, regretKey, "curveRegret", "svg-regret", regretUnit) +
    curvePanel(agents, results, rewardKey, "curveReward", "svg-reward", rewardUnit) +
    clusterPanel(agents, results) + rankingPanel(report.rankings || {}) + significancePanel(agents, results);
  bindCommonControls();
  drawCurve(agents, results, regretKey, "svg-regret", regretUnit);
  drawCurve(agents, results, rewardKey, "svg-reward", rewardUnit);
}

function bindCommonControls() {
  $("#replace-report")?.addEventListener("click", () => fileInput.click());
}

function summaryPanel(agents, results) {
  const rows = agents.map(agent => {
    const result = results[agent] || {};
    return {
      agent,
      regret: meanStd(result, "cumulative_regret"),
      reward: meanStd(result, "cumulative_reward"),
      ari: get(result, "perspectives.cluster_accuracy.final_ari"),
      f1: get(result, "perspectives.cluster_accuracy.final_f1"),
      time: get(result, "time.total_seconds_mean") ?? get(result, "time.total_seconds"),
    };
  }).sort((a, b) => (finite(a.regret?.mean) ?? Infinity) - (finite(b.regret?.mean) ?? Infinity));
  const best = rows.length > 1 ? rows[0].agent : null;
  const body = rows.map(row => `<tr>
    <td class="${row.agent === best ? "best" : ""}">${esc(row.agent)}${row.agent === best ? " ◇" : ""}</td>
    <td>${row.regret ? `${fmt(row.regret.mean, 2)} ± ${fmt(row.regret.std, 2)}` : "—"}</td>
    <td>${row.reward ? `${fmt(row.reward.mean, 2)} ± ${fmt(row.reward.std, 2)}` : "—"}</td>
    <td>${fmt(row.ari, 3)}</td><td>${fmt(row.f1, 3)}</td><td>${fmt(row.time, 3)}</td>
  </tr>`).join("");
  return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">OVERVIEW</p><h2>${esc(tr("summary"))}</h2></div><p>${esc(tr("summaryHint"))}</p></div>
    <div class="table-wrap"><table class="summary-table"><thead><tr><th>${esc(tr("agent"))}</th><th>${esc(tr("cumulativeRegret"))} (mean±std)</th><th>${esc(tr("cumulativeReward"))}</th><th>ARI</th><th>F1</th><th>${esc(tr("time"))}</th></tr></thead><tbody>${body}</tbody></table></div>
    <div class="note">${esc(tr(rows.length > 1 ? "bestNote" : "singleNote"))}</div></section>`;
}

function clusterPanel(agents, results) {
  const available = agents.filter(agent => finite(get(results[agent], "perspectives.cluster_accuracy.final_ari")) != null);
  if (!available.length) return "";
  const ari = agent => finite(get(results[agent], "perspectives.cluster_accuracy.final_ari")) ?? 0;
  const body = available.sort((a, b) => ari(b) - ari(a)).map(agent => {
    const cluster = get(results[agent], "perspectives.cluster_accuracy", {});
    return `<tr><td>${esc(agent)}</td><td>${fmt(cluster.final_ari, 3)}</td><td>${fmt(cluster.final_f1, 3)}</td><td>${fmt(cluster.final_accuracy, 3)}</td></tr>`;
  }).join("");
  return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">CLUSTER</p><h2>${esc(tr("clusterRecovery"))}</h2></div><p>${esc(tr("clusterHint"))}</p></div><div class="table-wrap"><table><thead><tr><th>${esc(tr("agent"))}</th><th>ARI</th><th>F1</th><th>Accuracy</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
}

function rankingPanel(rankings) {
  const keys = Object.keys(rankings);
  if (!keys.length) return "";
  const cards = keys.map(key => `<article class="rank-card"><h3>${esc(key)}</h3><table><tbody>${rankings[key].map(item => `<tr><td>${esc(item.rank)}. ${esc(item.agent)}</td><td>${fmt(item.score, 3)}</td></tr>`).join("")}</tbody></table></article>`).join("");
  return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">RANKING</p><h2>${esc(tr("rankings"))}</h2></div></div><div class="rank-grid">${cards}</div></section>`;
}

function curvePanel(agents, results, key, titleKey, id, unit) {
  if (!agents.some(agent => get(results[agent], `${key}.mean`))) return "";
  const legend = agents.map((agent, index) => get(results[agent], `${key}.mean`) ? `<span><i style="background:${colorFor(index)}"></i>${esc(agent)}</span>` : "").join("");
  return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">CURVE</p><h2>${esc(tr(titleKey))}</h2></div><p>${esc(tr("curveHint", { unit }))}</p></div><svg class="chart-svg" id="${id}" role="img" aria-label="${esc(tr(titleKey))}"></svg><div class="legend">${legend}</div></section>`;
}

function colorFor(index) {
  return COLORS[index % COLORS.length];
}

function drawCurve(agents, results, key, id, unit) {
  const svg = document.getElementById(id);
  if (!svg) return;
  const width = svg.clientWidth || 900;
  const height = 320;
  const padding = { left: 58, right: 18, top: 18, bottom: 34 };
  const series = agents.map((agent, index) => ({ agent, index, mean: get(results[agent], `${key}.mean`), std: get(results[agent], `${key}.std`, []) })).filter(item => item.mean?.length);
  if (!series.length) return;
  const length = Math.max(...series.map(item => item.mean.length));
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const item of series) {
    item.mean.forEach((mean, index) => {
      const std = item.std[index] || 0;
      yMin = Math.min(yMin, mean - std);
      yMax = Math.max(yMax, mean + std);
    });
  }
  if (yMin === yMax) { yMin -= 1; yMax += 1; }
  const x = index => padding.left + (length <= 1 ? 0 : index / (length - 1) * (width - padding.left - padding.right));
  const y = value => height - padding.bottom - (value - yMin) / (yMax - yMin) * (height - padding.top - padding.bottom);
  const yDigits = Math.abs(yMax - yMin) < 1 ? 2 : Math.abs(yMax - yMin) < 10 ? 1 : 0;
  let markup = `<rect x="0" y="0" width="${width}" height="${height}" fill="transparent"/>`;
  for (let grid = 0; grid <= 4; grid += 1) {
    const value = yMin + (yMax - yMin) * grid / 4;
    const position = y(value);
    markup += `<line x1="${padding.left}" y1="${position}" x2="${width - padding.right}" y2="${position}" stroke="#dfe5df"/>`;
    markup += `<text x="${padding.left - 9}" y="${position + 4}" fill="#788790" font-size="10" text-anchor="end">${value.toFixed(yDigits)}</text>`;
  }
  markup += `<text x="${padding.left}" y="${height - 10}" fill="#788790" font-size="10">${esc(unit)} 1</text>`;
  markup += `<text x="${width - padding.right}" y="${height - 10}" fill="#788790" font-size="10" text-anchor="end">${length}</text>`;
  for (const item of series) {
    const color = colorFor(item.index);
    if (item.std?.length) {
      let upper = `M ${x(0)} ${y(item.mean[0] + (item.std[0] || 0))}`;
      let lower = "";
      for (let index = 1; index < item.mean.length; index += 1) upper += ` L ${x(index)} ${y(item.mean[index] + (item.std[index] || 0))}`;
      for (let index = item.mean.length - 1; index >= 0; index -= 1) lower += ` L ${x(index)} ${y(item.mean[index] - (item.std[index] || 0))}`;
      markup += `<path d="${upper}${lower} Z" fill="${color}" opacity="0.12"/>`;
    }
    let path = `M ${x(0)} ${y(item.mean[0])}`;
    for (let index = 1; index < item.mean.length; index += 1) path += ` L ${x(index)} ${y(item.mean[index])}`;
    markup += `<path d="${path}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
  }
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = markup;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const length = sorted.length;
  return length ? (length % 2 ? sorted[(length - 1) / 2] : (sorted[length / 2 - 1] + sorted[length / 2]) / 2) : NaN;
}

function cliffsDelta(a, b) {
  let greater = 0;
  let lower = 0;
  for (const x of a) for (const y of b) { if (x > y) greater += 1; else if (x < y) lower += 1; }
  return a.length && b.length ? (greater - lower) / (a.length * b.length) : 0;
}

function normalCdf(z) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const density = 0.3989423 * Math.exp(-z * z / 2);
  const probability = density * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - probability : probability;
}

function wilcoxonSignedRankP(a, b) {
  const differences = [];
  for (let index = 0; index < Math.min(a.length, b.length); index += 1) {
    const difference = a[index] - b[index];
    if (difference !== 0) differences.push(difference);
  }
  const length = differences.length;
  if (!length) return NaN;
  const absolute = differences.map(value => ({ value: Math.abs(value), sign: Math.sign(value) })).sort((x, y) => x.value - y.value);
  const ranks = new Array(length);
  for (let index = 0; index < length;) {
    let end = index;
    while (end < length && absolute[end].value === absolute[index].value) end += 1;
    const rank = (index + 1 + end) / 2;
    for (let cursor = index; cursor < end; cursor += 1) ranks[cursor] = rank;
    index = end;
  }
  let positive = 0;
  ranks.forEach((rank, index) => { if (absolute[index].sign > 0) positive += rank; });
  const mean = length * (length + 1) / 4;
  const variance = length * (length + 1) * (2 * length + 1) / 24;
  if (!variance) return 1;
  const z = (Math.abs(positive - mean) - 0.5) / Math.sqrt(variance);
  return Math.max(0, Math.min(1, 2 * (1 - normalCdf(z))));
}

function computeSignificance(agents, samplesByAgent, alpha = 0.05) {
  const names = agents.filter(agent => (samplesByAgent[agent] || []).length >= 2);
  const ranking = [...names].sort((a, b) => median(samplesByAgent[a]) - median(samplesByAgent[b]));
  const combinations = [];
  for (let i = 0; i < names.length; i += 1) for (let j = i + 1; j < names.length; j += 1) combinations.push([names[i], names[j]]);
  const pairs = combinations.map(([a, b]) => {
    const x = samplesByAgent[a];
    const y = samplesByAgent[b];
    const p = wilcoxonSignedRankP(x, y);
    const corrected = Number.isNaN(p) ? NaN : Math.min(1, p * combinations.length);
    const aMedian = median(x);
    const bMedian = median(y);
    return { a, b, better: aMedian < bMedian ? a : bMedian < aMedian ? b : "tie", p_value: p, p_corrected: corrected, significant: !Number.isNaN(corrected) && corrected < alpha, cliffs_delta: cliffsDelta(x, y) };
  });
  return { test: "wilcoxon (normal approx)", correction: "bonferroni", alpha, alpha_corrected: combinations.length ? alpha / combinations.length : alpha, n_comparisons: combinations.length, ranking, pairs };
}

function significancePanel(agents, results) {
  if (agents.length < 2) return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">STATISTICS</p><h2>${esc(tr("significance"))}</h2></div><p>${esc(tr("significanceNeedTwo"))}</p></div></section>`;
  let significance = state.significance;
  let sourceNote = "significance.json";
  if (!significance?.pairs) {
    const samples = {};
    agents.forEach(agent => {
      const values = get(results[agent], "_samples.cumulative_regret");
      if (values?.length >= 2) samples[agent] = values;
    });
    if (!Object.keys(samples).length) return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">STATISTICS</p><h2>${esc(tr("significance"))}</h2></div><p>${esc(tr("significanceUnavailable"))}</p></div></section>`;
    significance = computeSignificance(agents, samples);
    sourceNote = "in-browser paired Wilcoxon · normal approximation";
  }
  const pairs = [...significance.pairs].sort((a, b) => Number(b.significant) - Number(a.significant) || a.p_corrected - b.p_corrected);
  const body = pairs.map(pair => `<tr><td>${esc(pair.a)}</td><td>${esc(pair.b)}</td><td>${esc(pair.better)}</td><td>${fmt(pair.p_value, 4)}</td><td>${fmt(pair.p_corrected, 4)}</td><td class="${pair.significant ? "sig" : "nsig"}">${pair.significant ? "✓" : "—"}</td><td>${fmt(pair.cliffs_delta, 3)}</td></tr>`).join("");
  return `<section class="panel"><div class="panel-head"><div><p class="eyebrow">STATISTICS</p><h2>${esc(tr("significance"))}</h2></div><p>${esc(sourceNote)} · α=${fmt(significance.alpha, 3)}</p></div><div class="source-row"><span class="source-pill">${esc(significance.ranking.join(" › "))}</span></div><div class="table-wrap" style="margin-top:14px"><table><thead><tr><th>A</th><th>B</th><th>Better</th><th>p</th><th>p (corr.)</th><th>Sig.</th><th>Cliff's δ</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
}

function setupInteractions() {
  $("#choose-file").addEventListener("click", event => { event.stopPropagation(); fileInput.click(); });
  $("#load-demo").addEventListener("click", event => { event.stopPropagation(); loadDemo(); });
  drop.addEventListener("click", event => {
    if (!event.target.closest("button")) fileInput.click();
  });
  fileInput.addEventListener("change", event => {
    if (event.target.files?.length) void loadFiles(event.target.files);
  });
  ["dragenter", "dragover"].forEach(name => drop.addEventListener(name, event => {
    event.preventDefault();
    drop.classList.add("hover");
  }));
  ["dragleave", "drop"].forEach(name => drop.addEventListener(name, event => {
    event.preventDefault();
    drop.classList.remove("hover");
  }));
  drop.addEventListener("drop", event => {
    if (event.dataTransfer?.files?.length) void loadFiles(event.dataTransfer.files);
  });
  $("#lang-zh").addEventListener("click", () => setLanguage("zh"));
  $("#lang-en").addEventListener("click", () => setLanguage("en"));
}

function setLanguage(language) {
  state.lang = language;
  writeStorage(STORAGE_KEY_LANG, language);
  render();
}

function init() {
  applyStaticTranslations();
  setupInteractions();
}

document.addEventListener("DOMContentLoaded", init);
