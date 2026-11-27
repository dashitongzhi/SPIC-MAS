# Paper 4 逐公式精读与顶刊答辩指南 (`SPIC-MAS v3` & `Block-SPIC-MAS`)

**论文题目**：*Resolvent-Guided Spatial Pinning Control of Ligand–Receptor Multi-Agent Tumor Microenvironments at Million-Cell Scale*（**14 页 IEEE TAC / TCNS 顶刊终稿**）  
**公开仓库与投稿套件**：[`https://github.com/dashitongzhi/SPIC-MAS`](https://github.com/dashitongzhi/SPIC-MAS) ｜ [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md)  
**对应代码**：[`src/spic_mas.py`](src/spic_mas.py), [`src/run_spic_suite_v3.py`](src/run_spic_suite_v3.py), [`src/verify_paper.py`](src/verify_paper.py)  
**核心实验规模（`results_v3/`）**：12 份真实 10x Genomics Xenium 组织切片（10 癌症 + 2 健康对照），总计 **$N = 3{,}713{,}745$ 个单细胞**、**$58{,}983{,}598$ 条定向配体-受体（L--R）旁分泌有向边**；共享 **NVIDIA A100-SXM4-80GB GPU**（`PyTorch 2.14.1+cu130`, TF32, `3` 并发进程）统一参数（$\alpha=0.35, \beta=1.0, \eta=0.08, g=2.5, \Delta t=0.25$）全流程（10 癌种 × 5 预算 × 12 对比策略 × 10 随机种子 `42..51` + 11 项组件消融 + 5 族网络化鲁棒压测 + 3 通路 Kronecker + 缝合连通百万细胞缩放）总耗时 **7,588.94 秒**。

---

## 一、 为什么这项工作同时适合上交 816 面试与 *IEEE TAC / TCNS*？

Paper 4 将 371 万单细胞组织图谱严格建模为**有向非对称多智能体系统牵制控制（Pinning Control of Directed MAS）**，并在 `v3` 顶刊审稿升级中打通了全部理论闭环（Appendix A–E 完整自包含证明）：

1. **接地非奇异 $M$-矩阵与 Perron 对称化正定 Lyapunov 算子（Proposition 1）**：施加稀疏牵制集合 $\mathcal{P}$ 后，$M(\mathcal{P}) = (1+\eta)I - W_{\mathrm{LR}} + g D_{\mathcal{P}}$（$\eta = 0.08$）满足严格行对角占优、$\operatorname{Re}(\mu)\ge \eta$ 且 $M^{-1}\ge 0$；当 $\beta < \beta_{\mathrm{crit}} = (1+\eta)/\|W_{\mathrm{LR}}\|_\infty = 1.08$ 时稳态唯一。利用左右 Perron 预解向量 $v_0=M(\emptyset)^{-1}\mathbf{1}, u_0=M(\emptyset)^{-\top}\mathbf{1}$ 构造对角相似缩放 $\Xi=\mathrm{diag}(u_0/v_0)\succ 0$，**Prop. 1(4)** 严格证明 $\mathcal{L}_{\Xi}(\mathcal{P})v_0 > 0$ 与对称正定算子 $\mathcal{S}_{\Xi}(\mathcal{P}) \succ 0$ 存在性，提供严格实特征谱稳定性认证 $\lambda_{\min}(\mathcal{S}_{\Xi}(\mathcal{P}))$（并由 $80$-步固定种子预处理 LOBPCG 与精确 `eigsh` 在 $80$ 组图上验证相对误差 `<1e-5`）。
2. **加权 $\ell_\infty$ 全局收缩与 $L_\infty$ ISS（Theorem 1）**：以 $v(\mathcal{P}) = M_\alpha(\mathcal{P})^{-1}\mathbf{1} > 0$ 为权向量，当 $\beta \le 1$ 时严格满足 $\mu_{\infty,v}(J_{\mathcal{P}}(x)) \le -\alpha\beta / \|v(\mathcal{P})\|_\infty < 0$，保证有界 $L_\infty$ ISS 增益 $\gamma_{\mathrm{ISS}} = 35.61$，且在无扰动与 $\beta\|W_{\mathrm{LR}}\|_\infty \le 1$ 下使显式 Euler 态空间盒 `[-1.5, 1.5]^N` 保持前向不变。$T=10$ 全局 $\ell_\infty$ 收缩验证采用双独立均匀初始化 $x^{(1)}(0),x^{(2)}(0)\sim\mathrm{Unif}[-0.8,0.8]^N$（`seed=42`, $x_{\mathrm{ref}}=-0.55$, `steps=40`, $\Delta t=0.25$），实测收缩比达 **`0.1988`**（显著优过 `Out-Degree (18 um)` `0.3328` 与未牵制 `0.3521`）。
3. **纯逐元素 $M$-矩阵弱次模比与 GPU 原始–对偶神谕（Theorem 2）**：针对非对称矩阵不满足 Löwner 偏序的潜在陷阱，`v3` 版在 Appendix C 改用**纯逐元素非负预解式恒等式** $R(\mathcal{A}) - R(\mathcal{A}_{j-1}) = g R(\mathcal{A}) D R(\mathcal{A}_{j-1}) \ge 0$，严格证明地面预解式迹降满足弱次模下界 $\alpha_s \ge \frac{\eta(1+\eta+g)}{(1+\eta)(\eta+g)} > 0$（默认参数下 $\alpha_s \ge 0.1028$、最坏保证 $1-e^{-\alpha_s}\ge 9.77\%$，而 $N=1{,}200$ 切片实测保留精确 SM 迹降 **`91.86%`** @ $R=48$、**`92.84%`** @ $R=192$）。算法每轮配额精确对齐代码 $q_b = \min(\lceil k / \min(B_{\mathrm{rnd}}, k)\rceil, k - |\mathcal{P}|)$；阻尼 Jacobi（$\omega_{\mathrm{jac}}=0.90$, 收缩因子 $\rho_\omega \le 1 - \omega_{\mathrm{jac}}\eta/(1+\eta)=0.9333$, $K_{\mathrm{it}}=30$）在双边收缩与 Hanson–Wright（双线性型 $A'=M^{-\top}e_v e_v^\top M^{-1}$ 去对角线）集中界下复杂度为 $\mathcal{O}(|E|KR)$，实测相对误差 **`0.50% ± 0.41%`**。
4. **五族网络化控制鲁棒界（Theorem 3）与 3 通路 Kronecker 块 Woodbury（Theorem 4）**：建立 $\pm 30\%$ 边权不确定性（实测 $\|\Delta_W\|_\infty=0.2932$ 时，经验单胞迹偏移 $|\Delta\mathrm{Tr}/N|=0.00037$ 远低于保守解析上界 $3.6646$）、行归一化与非归一化丢边、50% 牵制节点失效及 20 $\mu$m 空间抖动下的解析边界，并推广至 $d=3$ 通路（Tumor EMT / Immune Exhaustion / CAF Stromal）Kronecker 算子及其 $3\times 3$ 块 Woodbury 迹更新（联合重编程指标 `reprog_joint` 定义为通道均值 $\bar{X}_i(0)>0 \to \bar{X}_i(T)<0$ 翻转比例）。

---

## 二、 逐公式精细拆解（与代码 `spic_mas.py` 一一对应）

### 1. 定向 $38$ 对 L--R 算子 `build_spatial_lr_operator`
对 $r_{\max}=50\,\mu\text{m}$ 内最多 $k_{\max}=16$ 个空间邻居 $j \in \mathcal{N}(i)$，按 $38$ 对加权配体–受体面板 $\mathcal{A}=\{(\ell_m,r_m,w_m)\}$：
$$\widetilde{W}_{ij} = \exp\!\left(-\frac{d_{ij}^2}{2\sigma^2}\right)\left[w_0 + \gamma_{\mathrm{LR}}\frac{1}{|\mathcal{A}_{\mathrm{act}}|}\sum_{m \in \mathcal{A}_{\mathrm{act}}}w_m\tilde{R}_{i,m}\tilde{L}_{j,m}\right], \qquad \sigma = 20\,\mu\text{m},\; w_0 = 0.2,\; \gamma_{\mathrm{LR}} = 2.5$$
按正行和归一化使 $\|W_{\mathrm{LR}}\|_\infty \le 1$，保持生物旁分泌方向非对称性（$W_{\mathrm{LR}}\neq W_{\mathrm{LR}}^\top$）。

### 2. 统一闭环动力学方程（$\alpha=0.35, \beta=1.0, \eta=0.08, g=2.5, \Delta t=0.25$，$T=35$ 步显式 Euler + `[-1.5, 1.5]` 态截断）
$$\dot{x}(t) = \alpha\big(W_{\mathrm{LR}}\tanh(\beta x(t)) - (1+\eta)x(t)\big) + g D_{\mathcal{P}}(x_{\mathrm{ref}}\mathbf{1} - x(t))$$
$$\dot{X}(t) = \alpha\big(W_{\mathrm{LR}}\tanh(\beta X(t))K^\top - (1+\eta)X(t)\big) + g D_{\mathcal{P}}(\mathbf{1}x_{\mathrm{ref},3}^\top - X(t))$$
健康对照基准取自 `Healthy Lung` + `Healthy Colon`（$x_{\mathrm{ref}} = -0.0732$，$x_{\mathrm{ref},3} = [-0.3857, -0.0244, -0.1325]^\top$），零癌症标签泄露；标量 `reprogrammed_frac` 统计 $x_i(0)>0$ 中翻转至 $x_i(T)<0$ 的比例，三通路能耗 $E_{u,\mathrm{blk}}$ 额外除以通道数 $d$（即 $\frac{1}{Nd}$）。终稿采用 T1 字体编码 + `microtype` 消除 `IEEEtran` 字体/Overfull/Underfull 排版告警（由 `src/verify_paper.py` 强制校验）。

### 3. 3 通路块 Woodbury 边际迹增益（Theorem 4）
$$\Delta_v \mathrm{Tr}\big(M_{\mathrm{blk}}(\mathcal{P})^{-1}\big) = \mathrm{Tr}\!\left(\Big(g^{-1}I_d + \widehat{D}_{1,v}\Big)^{-1}\widehat{D}_{2,v}\right)$$
其中 $\widehat{D}_{1,v} = \frac{1}{R}\sum_r Y_{v,:,r}Z_{v,:,r}^\top$（对称化加 $10^{-4}I_d$ 抖动抑制）、$\widehat{D}_{2,v} = \frac{1}{R}\sum_r Y_{v,:,r}\widetilde{Y}_{v,:,r}^\top$，并带 $r_{\mathrm{ex}} = 18\,\mu\text{m}$ 空间排斥。

---

## 三、 实测数据重点记忆卡片（全部源自 `results_v3/` CSV）

| 验证维度 | 实测结果（A100 `v3` 顶刊全量套件） |
|---|---|
| **图谱总规模** | 12 组织共 **$N = 3{,}713{,}745$ 细胞**、**$58{,}983{,}598$ 有向边**（10 癌症 + 2 健康对照） |
| **25% 空间留出检验** | 12 队列平均 Holdout $R^2 = \mathbf{0.1492}$ ($r=0.3860$)，优于 Spatial GCN Iso (`0.1417`)、GATv2 (`0.1239`)、Coord-Only (`0.0327`) |
| **10 癌 × 5 预算 × 12 策略** | 调和预解式裕度 $\mu_{\mathrm{res}}: 0.8903 \to \mathbf{1.0247}$，SPD Lyapunov $\lambda_{\min}(\mathcal{S}_{\Xi}): 0.0784 \to \mathbf{0.1341}$；**独立 $n=10$ 队列级精确 Wilcoxon BH-FDR 全部 $11$ 个对照基线 `10/10` 全胜**（$q_{\mathrm{BH}} \le \mathbf{9.77\times 10^{-4}}$） |
| **组件消融 (`B=2%`)** | 完整 `SPIC-MAS` ($\mu_{\mathrm{res}}=\mathbf{0.9174}$) 显著优于去伴随 `Primal-Only` (`0.9132`)、对称化 `SymResolvent` (`0.9171`)、`Out-Degree (18 um)` (`0.9133`) 与单轮 `Rounds=1` (`0.9131`) |
| **能量 Pareto 优势** | $B=10\%$ 相比 `Tumor-Core` 节省 **$3.23\times$** 能量（$E_u = 0.0341$ vs `0.1104`），跨队列均值节省 **$3.71\times$**，且以显著更低能耗击败 `Out-Degree (18 um)`（$0.0130$ vs `0.0136`, `10/10`, $q=2.69\times 10^{-3}$） |
| **无监督 CAF 枢纽发现** | $B=2\%$ 盲选 CAF 占比 **`25.32%`**（12 方法第一；Melanoma **`48.69%`**、Breast Rep2 **`46.94%`**、Breast Rep1 **`39.94%`**） |
| **五族网络鲁棒（4 器官×5 种子）** | $\pm 30\%$ 边噪保留 **`97.95%`** 稳定度（vs `Out-Degree 18um` `12.08%`、`Random` `0.68%`）；40% 行归一化丢边保留 **`99.72%`**；40% 非归一化丢边 $\lambda_{\min,\Xi}=\mathbf{0.4395}$；50% 丢针 $\mathbf{0.0800}$ (`95.05%`)；20 $\mu$m 抖动 $\mathbf{0.0807}$ (`95.93%`) |
| **3 通路 Kronecker（Theorem 4）** | `Block-SPIC-MAS` 联合重编程 **`48.43%`**（EMT `43.10%` / Imm `53.30%` / CAF `48.30%`）@ 最低活跃能耗 **`0.0089`**（低 `Tumor-Core` `1.81x`，亦低于 `Out-Degree 18um` `0.0093`） |
| **缝合连通 1M 细胞扩展** | `Brain GBM` + `Colon v1` 边界缝合单连通图（`15,995,290` 边，含 **`3,975` 条跨接缝边**），共享 A100（99% 负载）标量耗时 **`10.128 s`**（`1.95 GB`, $N^{0.92}$）、3 通路 **`11.846 s`**（`3.12 GB`, $N^{0.87}$）；LOBPCG vs `eigsh` 误差 **`0.000% (<1e-5)`** |

---

## 四、 审稿 & 面试核心问答摘要（详见 `SUBMISSION_GUIDE.md`）

1. **为什么跨预算 $q$ 值在 `v3` 从 $10^{-14}$ 改为 $9.77\times 10^{-4}$？**  
   同一组织切片上的 5 个预算共享底层拓扑图，混在一起算 $n=50$ 检验存在伪重复；改为严格独立的 **$n=10$ 切片队列级单侧精确 Wilcoxon 检验**后，$10/10$ 全胜对应的理论最小精确 $p$ 值即 $2^{-10} = 9.77\times 10^{-4}$，彻底杜绝统计审稿漏洞。
2. **如何证明改进不是仅靠 `18 um` 空间排斥启发式？**  
   `v3` 新增公平对照 `Out-Degree (18 um)` 与去伴随 `Primal-Only SPIC` 消融：实验证明去掉伴随求解 `M^{-\top}Z` 后，即使保留 `18 um` 排斥，`Primal-Only` 也直接跌回 `Out-Degree (18 um)` 水平（`0.9132` vs `0.9133`），证明原始–对偶预解式敏感度是核心驱动。
3. **三通路为何 `Out-Degree (18 um)` 翻转率（`49.14%`）比 `Block-SPIC-MAS`（`48.43%`）高 `0.71%`？**  
   `Out-Degree (18 um)` 以更高控制输入能量（$0.0093$ vs `0.0089`）换取极少量局部幅度翻转，而 `Block-SPIC-MAS` 严格优化耦合 Kronecker 预解式迹，在更低能耗下维持全局多轴同步重编程。
