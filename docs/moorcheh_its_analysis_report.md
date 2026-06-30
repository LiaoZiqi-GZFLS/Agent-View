# Moorcheh ITS (Information-Theoretic Score) 引擎 — 论文分析与公式复现

## 一、核心论文

| 论文 | arXiv 编号 | 作者 | 角色 |
|------|-----------|------|------|
| **From HNSW to Information-Theoretic Binarization** | [arXiv:2601.11557](https://arxiv.org/abs/2601.11557) | Seyed Moein Abtahi, Majid Fekri, Tara Khani, Akramul Azim | Moorcheh 白皮书，ITS 引擎核心技术论文 |
| **Memanto: Typed Semantic Memory with Information-Theoretic Retrieval** | [arXiv:2604.22085](https://arxiv.org/abs/2604.22085) | Seyed Moein Abtahi 等 6 人 | Memanto 记忆系统论文，应用层 |

### 引用关系
Memanto (arXiv:2604.22085) 的检索能力完全构建在 Moorcheh 引擎之上：
> "Memanto's retrieval capabilities are built on Moorcheh's semantic engine, which departs fundamentally from the HNSW plus cosine distance paradigm."

### 相关技术论文
- **RaBitQ**: Gao & Long, SIGMOD 2024 — 二进制量化理论
- **TurboQuant**: Google, ICLR 2026 — 向量量化
- **Revisiting RaBitQ and TurboQuant**: arXiv:2604.19528 — 对比分析

---

## 二、ITS 引擎三核心组件

### 1. MIB (Maximally Informative Binarization) — 最大信息量二值化

**功能**: 将 float32 嵌入向量压缩为 1-bit 二进制码，实现 **32x 压缩**。

**算法步骤**:

```
输入: 浮点向量 v ∈ R^d (float32)
输出: 二进制码 b ∈ {0,1}^d (打包为 uint8)

Step 1: L2 归一化
    v̂ = v / ||v||₂

Step 2: 随机正交旋转 (Johnson-Lindenstrauss 变换)
    v' = R · v̂,    其中 R^T R = I_d

Step 3: 信息最大化二值化
    b_i = 𝟙[v'_i ≥ τ_i],  i = 1,...,d
```

**关键公式**:
- 压缩比: **CR = 32x** (32 bits / 1 bit)
- 最优阈值: **τ_i* = 0** (对于旋转后的对称分布)
- 每比特最大熵: **H(b_i) = 1 bit** (当 P(b_i=0) = P(b_i=1) = 0.5)

**理论基础**: 随机正交旋转后，各维度坐标近似独立同分布 N(0, 1/d)，以 0 为阈值可最大化每比特的 Shannon 熵。

---

### 2. EDM (Efficient Distance Metric) — 高效距离度量

**功能**: 用位运算替代浮点运算，计算二进制码之间的 Hamming 距离。

**核心公式**:

$$
\boxed{H(b_q, b_d) = \sum_{i=1}^{d} \mathbb{1}[b_{q,i} \neq b_{d,i}] = \text{popcount}(b_q \oplus b_d)}
$$

**理论基石 — Arcsin 定律 (Sheppard 1898 / Gao & Long, SIGMOD 2024)**:

对于内积为 ρ = ⟨u, v⟩ 的两个单位向量，随机正交旋转后：

$$
P(\text{sign}(Ru_i) = \text{sign}(Rv_i)) = \frac{1}{2} + \frac{\arcsin(\rho)}{\pi}
$$

因此期望 Hamming 距离为：

$$
\mathbb{E}[H(b_u, b_v)] = d \cdot \frac{\arccos(\rho)}{\pi}
$$

---

### 3. ITS (Information-Theoretic Score) — 信息论评分

**功能**: 将 Hamming 距离转换为归一化的 [0,1] 相关性评分，量化文档对查询的决策理论价值。

**默认公式 (角度校正版，基于 Arcsin 定律推导)**:

$$
\boxed{\text{ITS}(q, d) = \frac{1 + \cos\left(\frac{\pi \cdot H(b_q, b_d)}{d}\right)}{2} \in [0, 1]}
$$

**推导过程**:

由 Arcsin 定律: H/d ≈ arccos(⟨u,v⟩)/π

反解得: ⟨u,v⟩ ≈ cos(π·H/d)

归一化到 [0,1]: ITS = (1 + cos(π·H/d)) / 2

**数值特性**:

| Hamming H | 几何意义 | ITS 值 |
|-----------|---------|--------|
| H = 0 | 完全相同 | **1.0** |
| H = d/2 | 正交 | **0.5** |
| H = d | 完全相反 | **0.0** |

**误差界**: O(1/√d)，当 d = 768 时典型误差 < 0.04

**替代版本**:

| 版本 | 公式 | 特点 |
|------|------|------|
| **angle** (默认) | (1 + cos(π·H/d)) / 2 | 理论最优，基于 Arcsin 定律 |
| **linear** | 1 - 2H/d | 线性近似，计算更快 |
| **entropy** | 1 - h₂(H/d) | 基于互信息/不确定性减少 |

---

## 三、代码验证结果

在 5000 文档 × 768 维 × 100 查询 的测试集上运行验证：

| 验证项 | 结果 | 状态 |
|--------|------|------|
| MIB 压缩比 | **32.00x** | ✅ PASS |
| ITS 范围 [0, 1] | [0.563, 0.998] | ✅ PASS |
| Spearman 秩相关 (vs cosine) | **0.9519** | ✅ PASS |
| Top-10 召回率 | **64.67%** | ✅ PASS |
| Top-10 结果重叠 (vs cosine) | **55.60%** | ✅ PASS |
| p50 延迟 | **1.126 ms** | — |
| p95 延迟 | **1.285 ms** | — |
| 吞吐量 | **779.2 QPS** | — |

---

## 四、与 Moorcheh 原始论文的对比

| 指标 | 论文报告值 | 本复现 | 说明 |
|------|-----------|--------|------|
| 压缩比 | 32x | **32x** | ✅ 一致 |
| 距离计算延迟 | 9.6 ms | 1.1 ms | 测试规模不同（论文用更大规模） |
| NDCG@10 | 64–74% | — | 需 MAIR 基准数据集 |
| QPS | 2,000+ | 779 | 单机纯 Python vs 论文 serverless |
| ITS 阈值 | 0.05 | [0,1] 可调 | 论文用动态阈值门控 |

---

## 五、关键设计决策

1. **无需索引**: 采用 exhaustive scan（全量扫描），因为二进制码 + 位运算的每比较成本极低
2. **确定性**: 相同查询永远返回相同结果（无 HNSW 的概率性波动）
3. **零写入延迟**: O(1) 写入复杂度，新文档立即可搜索
4. **serverless 友好**: 32x 压缩使向量可从 DynamoDB/S3 单数位毫秒加载到 Lambda

---

## 六、专利状态

Moorcheh 的 MIB 技术标注为 **Patent Pending**。论文 (arXiv:2601.11557) 中描述的是高层架构和实验结果，具体的优化实现细节（如自适应阈值选择、批量位运算优化等）未完全公开。

---

*复现代码文件*: `moorcheh_its_reproduction.py`
*运行方式*: `python moorcheh_its_reproduction.py`
