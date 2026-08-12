# PL 光谱自动处理 (plpro)

自动处理**光致发光(Photoluminescence, PL)光谱**的工具:自动识别仪器导出文件的格式 → 基线扣除 → 归一化 → 自动寻峰 → 多峰拟合 → 提取峰位 / FWHM / 峰强 / 峰面积,支持**批量处理**与**浏览器交互界面**。

- **命令行批处理**:`python -m plpro <数据目录>` → 输出 PNG 图 + `summary.csv`
- **网页交互**:浏览器拖拽上传,交互式看图 + 结果表 + 一键下载汇总 CSV(完全离线)

## 特性

| 环节 | 说明 |
|---|---|
| 格式识别 | 自动识别分隔符(逗号/制表符/分号/空格)、小数符(含欧式逗号小数)、表头/注释行、x 轴单位(nm / eV / meV / cm⁻¹)、文件名温度(`300K` / `T300` / `@80K`) |
| 基线扣除 | 默认 **arPLS**(不对称重加权罚最小二乘),无需选背景区间;另有 `--baseline poly` 多项式基线 |
| 归一化 | 按峰强 / 按面积 / 不归一化 |
| 峰拟合 | 默认**真 Voigt**(精确 Faddeeva 型线,无 Pseudo-Voigt 的宽度简并),可选 Gaussian / Lorentzian / Pseudo-Voigt;自动从 `find_peaks` 播种,肩峰用残差再拟合补全 |
| 输出 | 峰位、FWHM、峰强、峰面积的拟合值与误差;每谱 PNG 图、归一化叠放图、`summary.csv`、`errors.csv` |

## 安装

环境要求:Python 3.10+。若无 pip,先安装:

```bash
python3 -m pip install -r requirements.txt          # 依赖: numpy scipy matplotlib flask plotly
python3 -m pip install -r requirements-dev.txt      # 测试: pytest(可选)
```

本项目根目录下的 `plpro/` 包可直接 `import`(在项目根目录运行即可),无需 `pip install -e .`。

> 无 pip 的机器(如本项目的开发机):`curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && python3 -m venv --without-pip .venv && .venv/bin/python /tmp/get-pip.py`,然后 `.venv/bin/pip install -r requirements.txt`。

## 快速体验

项目自带 `demo/` 目录(4 个合成谱,覆盖空格/逗号/欧式分号分隔、nm/eV 单位、`300K`/`@80K` 温度)。可直接用来试 CLI 或网页:

```bash
python3 -m plpro demo           # 批处理 demo,结果输出到 demo/output/
python3 webapp/app.py           # 打开 http://127.0.0.1:8000,把 demo/ 里文件拖进去
```

## 命令行用法

```bash
# 处理整个目录(默认输出到 <目录>/output/)
python -m plpro ./data

# 常用选项
python -m plpro ./data -o ./results \
    --model voigt \        # gauss | lorentz | pseudo-voigt
    --npeaks auto \        # auto 或具体峰数
    --normalize peak \     # peak | area | none
    --baseline arpls \     # arpls | poly(--background-region 配合)
    --baseline-lambda 1e5  # arPLS 平滑度(归一化尺度,默认 1e5)
    --xunit nm \           # 强制 x 轴单位
    --temperature 300      # 覆盖样品温度
```

输出:

- `output/*_baseline.png`、`output/*_fit.png`、`output/overlay.png`
- `output/summary.csv` — 每行一个峰:`filename, temperature_K, xunit, model, n_peaks, peak_idx, center, center_err, fwhm, fwhm_err, amplitude, amplitude_err, area, area_err, rmse, converged`
- `output/errors.csv` — 解析/拟合失败的文件与原因

## 网页用法

```bash
python3 webapp/app.py
# 浏览器打开 http://127.0.0.1:8000
```

- 拖拽或点击添加多个文件(或目录里的多个文件一次选入),设置处理选项,点「自动处理」
- 左侧文件列表点击切换单谱视图;下方三个交互图:原始+基线、多峰拟合分解、归一化叠放对比
- 底部表格列出每个峰的参数;「下载汇总 CSV」导出全部结果
- 上传文件**只在内存中处理,不落盘**;前端 `plotly.min.js` 已本地内置,全程离线可用

## 算法说明

- **格式嗅探**:枚举 `(分隔符, 小数符)` 候选配置逐个解析打分(能解析出的数据行占比 + 首列单调性 + 小数符证据),不靠字符猜测;无法区分时报错提示,绝不静默误读。
- **arPLS 基线**(Baek et al., *Analyst* 140, 250, 2015):迭代求解 `(W + λ·DᵀD)z = Wy`,权重由负残差的均值/标准差驱动的 logistic 函数给出,平滑且无需硬阈值。信号先归一化到 `[0,1]` 再迭代,λ 因此对所有文件量级可比(默认 `1e5`,`--baseline-lambda` 可调)。
- **Voigt FWHM**:Olivero–Longbothum 近似 `Γ_V ≈ 0.5346·Γ_L + √(0.2166·Γ_L² + Γ_G²)`。
- **误差传播**:`curve_fit` 协方差矩阵 → 峰位/峰强误差;FWHM/面积误差通过参数偏导传播;协方差奇异时误差记为 `NaN`。

## 已知限制(v1)

- **多列文件**(一行多个谱)只取前两列(第一列作 x,第二列作 y);转置布局(波长在表头行)会被检测为表头并提示。
- **肩峰分离度不足**时 `find_peaks` 可能漏峰,可用 `--npeaks N` 指定峰数(网页端填数字)。
- 欧式小数(`,` 作小数点)与逗号分隔同时出现且无表头时,可能需要改名或预处理。

## 测试

```bash
python3 -m pytest tests/ -v
```

测试使用确定性合成谱(已知背景 + 已知高斯峰 + 已知噪声),验证解析、基线、拟合参数恢复与 CLI 输出。
