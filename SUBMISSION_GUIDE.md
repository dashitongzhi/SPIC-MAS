# Paper 4 (`SPIC-MAS v3`) 投递操作与顶刊战略指南

> **现状总览**：除个人实名信息外，技术审稿修订、A100 全量验证（`results_v3/`）、`14` 页 `IEEEtran` 排版及开源仓全套材料已完备。  
> - **公开代码仓**：[`https://github.com/dashitongzhi/SPIC-MAS`](https://github.com/dashitongzhi/SPIC-MAS)  
> - **14 页 `IEEEtran` 终稿**：[`SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf`](SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf)  
> - **英文投稿信**：[`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md)  
> - **投稿系统复制粘贴库**：[`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)

---

## 一、投前 3 分钟个人填空清单（仅余这些 `TODO(PERSONAL_INFO)`）

在点击期刊系统 `Submit` 之前，全局搜索 `TODO(PERSONAL_INFO)`，只需替换以下 4 个文件中的个人信息：

1. **[`manuscript/main.tex`](manuscript/main.tex)**：
   - 第 `37–38` 行 `\markboth`：把 `[Author Surname]` 改为第一作者姓氏（若主投 *IEEE TCNS*，同步替换 `IEEE TRANSACTIONS ON AUTOMATIC CONTROL` 为目标期刊全称）。
   - 第 `46–49` 行 `\author` 与 `\thanks`：填写真实 `[Author Full Name]`、`[Grant / Funding Agency...]`（无基金则直接删掉该句 `\thanks`）、`[Department / School]`、`[University / Institution]`、`[City]`、`[Postal Code]`、`[Country]`、`[author@institution.edu]` 与 `[0000-0000-0000-0000]`。
2. **[`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md)**：
   - 替换第 `9` 行开头日期 `[TODO(PERSONAL_INFO): Date...]` 与第 `36–40` 行文末通讯作者姓名、职称/院系/单位、地址、邮箱和 ORCID。
3. **[`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)**：
   - 确认第 `42、44` 行基金资助声明与 CRediT 作者贡献列表。
4. **[`LICENSE`](LICENSE)**：
   - 将第 `3` 行 `Copyright (c) 2026 [TODO(PERSONAL_INFO): Author Full Name]` 替换为本人/课题组署名。

改完上述 4 处后，本地执行一次 PDF 重编译、全套一致性校验与推送即可直接上传投稿系统：
```sh
cd manuscript && tectonic --keep-logs main.tex && cp main.pdf ../SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf && cd ..
python3 -B src/verify_paper.py
git add -A && git commit -m "chore: populate author and affiliation metadata" && git push origin main
```

---

## 二、分层顶刊投递策略与工作区投稿顺序

| 优先级 | 目标期刊 | 定位与适配度 | 模板 / 页数限制 | 初审与送审要点 |
|---|---|---|---|---|
| **首选主冲 (1st)** | ***IEEE Transactions on Automatic Control* (IEEE TAC)** | 控制理论第一旗舰顶刊，极度看重严谨数学证明、$M$-矩阵理论深度与大规模网络化控制系统收敛界 | `IEEEtran` 双栏 `journal`；常规论文上限通常 12–16 页（当前 **14 页**含完整 Appendix A–E 证明） | Cover Letter 主打三点：1) Prop. 1(4) Perron 对称化正定 Lyapunov 算子 $\mathcal{S}_{\Xi}(\mathcal{P})\succ 0$；2) Thm. 2 **纯逐元素 $M$-矩阵弱次模比**（规避非对称 Löwner 序陷阱）；3) Thm. 1 加权 $\ell_\infty$ ISS、Thm. 3 五族鲁棒界与 $10^6$ 细胞级真实图闭环验证 |
| **同档主冲 (2nd)** | ***IEEE Transactions on Control of Network Systems* (IEEE TCNS)** | 与 Summers 等次模 Laplacian 选点、多智能体牵制控制经典文献完美契合 | `IEEEtran` 双栏 `journal`；常规 10–14 页（当前 **14 页**直接契合） | 突出无监督 CAF 间质枢纽发现（`25.32%`）、公平 $18\,\mu\text{m}$ 排斥基线与 `Primal-Only` 消融对比、`n=10` 独立切片精准 Wilcoxon BH-FDR ($q \le 9.77\times 10^{-4}$) |
| **生物医学交叉备选 (3rd)** | ***IEEE Transactions on Biomedical Engineering* (IEEE TBME)** | 生物医学工程与计算生物学顶刊，青睐千万级边空间组学工程转化价值 | `IEEEtran` 双栏 | 突出 $12$ 队列 $3{,}713{,}745$ 细胞跨癌种验证、`Block-SPIC-MAS` 三通路协同重编程（`48.43%` @ $E_u=0.0089$）及 `< 2 GB` 显存百万细胞实测 |

### 与工作区其他论文的投稿区隔与节奏建议
1. **Paper 4 (`SPIC-MAS`) vs. Paper 3 (`KGC-MPC`) / Paper 5 (`GRAM-UIO`) / Paper 7 (`PH-CCM`)**：
   - Paper 4 聚焦**空间拓扑多智能体有向图牵制选点**（$M$-矩阵预解式迹 + 加权 $\ell_\infty$ 收缩 + Kronecker 块 Woodbury + GPU Hutchinson–Jacobi 线性时间算法），与 Paper 3（Koopman Tube-MPC）、Paper 5（离散时间 UIO 观测器）、Paper 7（Port-Hamiltonian PAC-Bayes 收缩控制）在问题设定、定理、算法、数据和图表上 **100% 独立零重合**。
   - **错峰投递**：若 Paper 7 主攻 *IEEE TAC* / *Automatica*，可让 Paper 4 与 Paper 7 错期或分别主投 ***IEEE TCNS*** 与 ***IEEE TAC***（同一批期刊切忌同期扎堆同审稿人池）。

---

## 三、高频顶刊审稿质疑预判与量化回击口径

1. **Q：非对称 $M$-矩阵的最小实部特征值本身并无简单单调性，论文里的次模性与特征值稳定性如何自洽？**
   - *口径*：这正是 **v3 升级的核心理论突破**。正文同时给出两条严格路径：一是在优化目标上聚焦预解式调和裕度 $\mu_{\mathrm{res}}(\mathcal{P}) = (\frac{1}{N}\mathrm{Tr}(M(\mathcal{P})^{-1}))^{-1}$ 与总迹降 $F(\mathcal{P})$，在 **Theorem 2 / Appendix C** 中严格利用**逐元素非负 $M$-矩阵预解式恒等式** $R(\mathcal{A}) - R(\mathcal{A}_{j-1}) = g R(\mathcal{A}) D R(\mathcal{A}_{j-1}) \ge 0$ 证明显式弱次模下界 $\alpha_s \ge \frac{\eta(1+\eta+g)}{(1+\eta)(\eta+g)} > 0$（**完全不依赖非对称矩阵对的无效 Löwner 序**）；二是在光谱认证上用 Perron 左右主向量缩放构造对称正定 Lyapunov 算子 $\mathcal{S}_{\Xi}(\mathcal{P}) \succ 0$（**Proposition 1(4)**），并经 $80$-步固定种子预处理 LOBPCG 与精确稀疏 `eigsh` 在 $80$ 组图上实测比对，相对误差严格 `$0.000\% (<10^{-5})$`。
2. **Q：相比 `Out-Degree`，`SPIC-MAS` 的优势是否来自 $r_{\mathrm{ex}} = 18\,\mu\text{m}$ 空间排斥启发式，还是来自原始–对偶 Hutchinson 敏感度？**
   - *口径*：**Table II 与 Fig. 3(d) 组件消融给出了明确量化回答**。我们将完全相同的 $18\,\mu\text{m}$ 排斥机制赋予基线 **`Out-Degree (18 um)`** 与 **`CellChat (18 um)`**，并测试去掉伴随求解的 **`Primal-Only SPIC`**：在 $B=2\%$ 时，去掉伴随求解后 `Primal-Only SPIC` 的 $\mu_{\mathrm{res}}$ 跌至 `0.9132`，与 `Out-Degree (18 um)`（`0.9133`）几乎无异；唯有结合原始–对偶 $\widehat{d}_{2,v}$ 与 $18\,\mu\text{m}$ 排斥的完整 `SPIC-MAS` 才能达到 `0.9174`（$\lambda_{\min,\Xi}$ 于 $B=10\%$ 达 `0.1341` vs.\ `0.0967`），且在 $10/10$ 独立队列上统计显著胜出（$q_{\mathrm{BH}} = 9.77\times 10^{-4}$）。
3. **Q：为什么跨预算的 $p$ 值不再写 `1e-15`，而写成 $9.77 \times 10^{-4}$？**
   - *口径*：同一组织上的 $5$ 个预算（$0.5\%\text{--}10\%$）共享底层切片图，若按 $n=50$ 混合做 Wilcoxon 会构成统计伪重复（pseudo-replication）。我们在 `pinning_stats_v3.csv` 与正文全量改用严格独立的 **$n=10$ 肿瘤队列级精确单边 Wilcoxon 检验**（单侧 $n=10$ 的精确极值下界即 $2^{-10} \approx 9.77\times 10^{-4}$），对所有 $11$ 个对照基线取得 **$10/10$ 全胜**，统计口径无懈可击。
4. **Q：为什么三通路 `Block-SPIC-MAS` 的联合重编程率（`48.43%`）略低于 `Out-Degree (18 um)`（`49.14%`）？**
   - *口径*：已在 Section VI-D 与 Limitations 如实披露：`Out-Degree (18 um)` 凭借略高的控制能耗（$E_u = 0.0093$ vs.\ $0.0089$）换取 `0.71` 个百分点的无约束状态翻转；而 `Block-SPIC-MAS` 直接最小化耦合 Kronecker 预解式迹（Theorem 4），在保持与高能耗基线相近翻转率的同时实现了比 `Tumor-Core`（`0.0162`）低 $1.81\times$、且低于 `Out-Degree (18 um)` / `Grid` / `Random` 的控制能耗。
5. **Q：百万细胞规模实验是独立切片拼接还是物理连通流形？为何注明共享 GPU 利用率？**
   - *口径*：我们将 `Brain GBM`（$815{,}033$ 细胞）与空间邻接切分后的 `Colon v1` 边界切片（$184{,}967$ 细胞）以 $15\,\mu\text{m}$ 边界重叠缝合为**单一物理连通的百万细胞有向图**（实测跨接缝有向边 `3,975` 条，总计 `15,995,290` 条边），按距接缝中心径向递增截取 $10^4 \to 10^6$ 连通前缀。全部耗时与显存严格录自共享 A100（$99\%$ 多租户 SM 利用率、`19.6–22.9 GB` 并发显存）并在论文中诚实注明为保守延迟上界，单进程峰值 PyTorch 显存则精确锁定为 `1.95 GB`（标量）与 `3.12 GB`（三通路）。

---

## 四、PaperPlaza / ScholarOne 上传前核查表

- [ ] 已替换 `manuscript/main.tex`、`submission/COVER_LETTER_IEEE.md`、`submission/DECLARATIONS_AND_METADATA.md`、`LICENSE` 中全部 `TODO(PERSONAL_INFO)` / `[Author...]` 占位符。
- [ ] 已重新编译 `SPIC-MAS_Spatial_Pinning_Control_IEEE.pdf`（确认仍为 `14` 页、`0` Font / Overfull / Underfull 排版告警）并跑通 `PYTHONPATH=src python3 -B src/verify_paper.py`。
- [ ] 将 `submission/DECLARATIONS_AND_METADATA.md` 第 2 节纯文本摘要（`<= 250` 词）与第 3 节关键词直接粘入投稿系统。
- [ ] 上传 `14` 页 PDF 正文（或 `manuscript/main.tex` + `figures/` + `tables/` + `references.bib` 源码压缩包）、Cover Letter 与利益冲突/数据开源声明。
- [ ] 在系统确认 `https://github.com/dashitongzhi/SPIC-MAS` 链接可公开访问。
