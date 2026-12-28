# 历史对拍资料｜七份 CSV 均不得作为定稿引用

这七份早期诊断原在 `audit/silicon/`，文件名与字节均保留。仅 `compare.py` 做历史差异回归时读取；主比较取 `../rebuilt/`，机制表取 `../b2/`。`../legacy/` 是原轮数上限下的独立重建，供敏感性分析。请勿将本目录输入制表或绘图脚本。

- `v03_B1_tau_before_after.csv`：FashionMNIST，α=0.5，2400 s，B/S，before = +0.3162，after = −0.3162。共同覆盖的点估计仍为 **−0.3162**。FedAvg 与 FedProx 的 step 均值同为 0.86474；3 对同序、6 对逆序、1 对仅时间轴并列，故 (3−6)/√90 < 0。正分母不能翻转符号。见 `../rebuilt/kendall_tie_pairs.csv`、`rank_audit.json` 与 `../../plots/fig2/values.csv` 的 tau / old 列。
- 同格历史 after 的自动检验值 0.4485 不用于正文。定稿的双侧标签置换比例为 76/120 = 0.6333，并列按排列重数计。它描述标签重排，与种子重抽的区间含义不同。
- 同格 after 的早期区间 [−0.8,+0.2] 改用共用索引得到 [−0.8,+0.4]；α=0.5、300 s 的 before / after 两格上端由 −0.2 改为 0。三项见 `../rebuilt/crosscheck.json` 的 `ci_differences_vs_silicon`。B/S 区间亦经 3125 个有序重抽核查。
- `v03_B1_table3_before_after.csv`：FashionMNIST α=0.5 的 STC，1800 s before 与 2400 s after 均为 3 胜 1 平 1 负。去平后有效 n=4，双侧符号检验值 0.625，旧值 1.0 不可引用。见 `sign_p_differences`。
