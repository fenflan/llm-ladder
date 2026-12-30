# llm-ladder

**数据驱动的 LLM 能力天梯图生成器：一个 JSON 进，一个单文件 HTML 出。零依赖。**
**Data-driven LLM capability ladder generator: one JSON in, one self-contained HTML out. Zero dependencies.**

## 为什么做这个 / Why

复合指数会换版重校准：AA Intelligence Index v5.1 全体比 v5.0.1 下移约 3 分
（Fable 65→62），是尺子变了，不是模型变差。市面排行榜大多实时抓当前分、
不标口径，跨版比数字得出「模型变笨了」的假结论。

Composite indexes get recalibrated between versions (AA v5.1 sits ~3 points
below v5.0.1 for the same models). Most leaderboards scrape current scores
with no version pin, so cross-version comparisons manufacture fake
"models got dumber" headlines. llm-ladder pins the index name, version and
snapshot date into every dataset, **refuses to render mixed-version data**,
and prints the warning next to the numbers.

与同类的区别 / vs. alternatives: llm-value-rankings、effiq 做性价比实时榜；
crosshair-intelligence、llm-model-ranker 做多榜聚合；modelrank 是 CLI 查询。
它们回答「现在谁最强/最划算」；llm-ladder 回答「这张图用的哪把尺、哪一版、
能不能和上一张比」——给自己维护天梯图的人用的生成器，不是又一个排行榜站。

## 用法 / Usage

```bash
python3 llm_ladder.py data/ladder-2026-12-22.json -o ladder.html
python3 llm_ladder.py data/ladder-2026-12-22.json -o ladder.csv   # 或 --format json
```

打开 `ladder.html` 即可：多指标切换（综合/编码/人类偏好）、条长∝分数、
每行标与上一名的分差、噪声带内标「≈同档」、无分的模型不显示（不拿旧版凑数）。
同分按名称排序，与 JSON 里模型的书写顺序无关，快照 diff 只反映分数变化。
tier（S/A/B/C/D）按分数在指标 `scale` 内的位置分档，与条长同口径——
scale 下限非 0 的指标（如 Arena Elo 的 [1400, 1550]）不会全体挤进 S 档。

CSV/JSON 导出（`--format csv|json`，或由 `-o` 扩展名推断）：每个指标×模型一行
（排名/分数/与上一名分差/同档标记/tier），**每行都重复带指数名+版本+快照日期**——
裸分数列贴进表格正是跨版误比的来源，口径必须跟数字一起走；无分的模型不生成行。

## 数据格式 / Dataset format

```json
{
  "title": "LLM 天梯图",
  "index": {"name": "Artificial Analysis Intelligence Index",
            "version": "v5.1", "snapshot_date": "2026-12-22",
            "source": "...", "noise_band": 2, "notes": "勿跨版比…"},
  "metrics": {"aa_intelligence": {"label": "综合智能",
              "index_version": "v5.1", "scale": [0, 65]}},
  "models": [{"name": "Claude Opus 5.6", "family": "Anthropic",
              "generation": "new", "scores": {"aa_intelligence": 65},
              "cost_per_task_usd": 11.37,
              "price_in_per_mtok": 4, "price_out_per_mtok": 20}]
}
```

规则 / Rules enforced by the generator:

- `index.name/version/snapshot_date` 必填，缺一拒绝生成。
- 模型可带 `index_version` 标签；与数据集钉住的版本不一致直接报错拒绝。
  标签若出现须为非空字符串（`0`/`""`/`null` 等假值不绕过版本检查）；
  `scores` 若出现须为对象（`[]`/`0`/`false`/`null` 不当作「无分」吞掉，
  模型不会因此静默从所有指标消失——无分就整个省略 `scores` 键）。
- 每个指标必须标自己的 `index_version`（不同方向不同尺，不跨尺比）。
- 未知指标、重复模型名、非数字分数一律报错。JSON 里重复的键（如同一文件
  同时钉两个 `version`）也拒绝——不按「最后一个为准」静默渲染；文件不是
  合法 UTF-8 时同样给出清晰错误，不抛 traceback。
- 畸形数据在生成前统一以清晰错误拒绝，不带病渲染：`snapshot_date` 须为
  真实 ISO 日期（YYYY-MM-DD）；分数须为有限数字（bool/NaN/Inf 不算分）且
  落在指标声明的 `scale` 内（超出多半是笔误，不靠条长钳制掩盖）；`scale`
  须为 `[low, high]` 且 low < high；指标须有 `label`，指标键只许字母/数字/
  `-`/`_`（会嵌进页面 id 与点击处理）；`noise_band` 须为非负数；
  `generation` 只认 `new`/`cur`/`prev`。

示例数据 `data/ladder-2026-12-22.json` 为 AA v5.1 快照 24 个模型，
生成样例在 `examples/ladder-2026-12-22.html`。分数为第三方指数读数，
引用时请标注指数名+版本+日期。

## 测试 / Tests

```bash
python3 -m pytest tests -q   # or run the test functions directly
```

MIT License.
