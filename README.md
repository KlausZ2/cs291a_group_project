# Gemma 3 270M 上的 OneRec 风格推荐实验

本目录实现了一个可复现的两阶段实验，覆盖 Beauty、Sports and Outdoors、Toys and Games：

1. 使用商品文本的冻结 Gemma embedding 做三层 Residual K-Means，得到共享的层级 Semantic ID（SID）。冲突组增加一枚消歧 token，保证 SID 与 ASIN 一一对应。
2. Itemic-text alignment 同时训练 `SID -> 商品描述` 和 `商品描述 -> SID`。Gemma 的 262,144 个原始词表行、18 层 Transformer 均冻结；只训练新增的 itemic embedding/output 行。
3. 推荐 SFT 使用相同的 alignment checkpoint 运行两个分支：
   - `no_lora`：仍只训练 itemic embedding/output 行；
   - `lora`：在上述参数之外，训练 attention 和 MLP 上的 LoRA。
4. 在每个域的合法 SID trie 上做 constrained beam search，报告 Recall@5/10/20、NDCG@5/10/20 和 MRR，以及三域宏平均。

Gemma 3 270M 的 input embedding 和 LM output projection 是 tied weights，所以新增 itemic 行同样保持 tied；在这个模型上两者是同一个可训练张量。checkpoint 仅包含新增行与可选 LoRA，不会覆盖 `gemma-3-270m-it/`。

## 数据切分

现有 `split_dataset.py` 使用 leave-one-out：训练序列排除最后两个交互，倒数第二个用于验证，最后一个用于测试。推荐 SFT 从训练序列构造所有 `prefix -> next item` 样本；测试历史由 train + valid 组成，不使用测试目标，避免交互泄漏。商品文本用于构造所有 catalog item 的 SID 和 alignment，这是推荐任务中可用的 side information。

## 运行

当前所需包都列在 `requirements-onerec.txt`。项目内置 LoRA，不依赖 PEFT。

```bash
bash run_onerec_experiments.sh
```

脚本使用已有的 SID catalog 和 `outputs/alignment/best`，启动时打印该 checkpoint
保存的 epoch 和 alignment 验证 loss。随后在完整训练集上分别训练 `rec_no_lora`
和 `rec_lora`，每组训练 3 个 epoch，再评估测试集。首次运行前可用下文的逐步命令
准备数据并训练 alignment checkpoint。

脚本默认检测并使用所有可见 GPU，通过 PyTorch DDP 分别运行两个 SFT 分支
和用户级评测。例如限定使用 4 张卡：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash run_onerec_experiments.sh
```

也可单独启动任一阶段：

```bash
torchrun --standalone --nproc_per_node=4 train_alignment.py
torchrun --standalone --nproc_per_node=4 train_recommender.py \
  --alignment-checkpoint outputs/alignment/best \
  --output-dir outputs/rec_lora --lora-rank 8
torchrun --standalone --nproc_per_node=4 evaluate_recommender.py \
  --checkpoints no_lora=outputs/rec_no_lora/best lora=outputs/rec_lora/best
```

训练脚本会根据 GPU 数自动计算 gradient accumulation，保持 alignment 的
全局 batch 为 16、推荐 SFT 的全局 batch 为 32。若每卡显存充足，可提高
`--batch-size`，但必须保持两个推荐分支的参数一致。

也可以逐步运行：

```bash
python extract_metadata.py
python prepare_onerec.py
python train_alignment.py

python train_recommender.py \
  --alignment-checkpoint outputs/alignment/best \
  --output-dir outputs/rec_no_lora \
  --lora-rank 0

python train_recommender.py \
  --alignment-checkpoint outputs/alignment/best \
  --output-dir outputs/rec_lora \
  --lora-rank 8 --lora-alpha 16

python evaluate_recommender.py \
  --checkpoints no_lora=outputs/rec_no_lora/best lora=outputs/rec_lora/best
```

最终比较表写入 `outputs/evaluation/comparison.md`，原始数值写入 `outputs/evaluation/metrics.json`。

## 小规模 smoke test

先用少量训练步验证环境和显存，再跑完整实验：

```bash
python train_alignment.py \
  --output-dir outputs/smoke_alignment \
  --max-steps 2 --eval-max-batches 2 --num-workers 0

python train_recommender.py \
  --alignment-checkpoint outputs/smoke_alignment/best \
  --output-dir outputs/smoke_no_lora \
  --lora-rank 0 --max-steps 2 \
  --max-train-examples-per-domain 32 \
  --max-valid-examples-per-domain 16 --eval-max-batches 2 --num-workers 0
```

完整 alignment 的文本输出需要对原始 262K 词表计算精确 softmax，因此默认 micro-batch 为 1、梯度累积为 16；推荐 SFT 的目标很短，默认 batch 为 4。显存不足时优先降低 batch，不要改动两个分支的有效 batch、训练样本或训练步数，否则比较不再公平。

## 12.2 联合优化实验

12.2 的 embedding-only 实验最后保存了第 4 轮，日志中的验证 loss 为 2.6702。用该权重对去重的 847 个验证商品复评，SID → 商品描述和描述 → SID 的逐 token 交叉熵分别为 3.0097 和 2.3316。全词表贪心预测完整 SID 命中 2/847。

```bash
bash run_alignment_12_02.sh --joint
```

脚本从 `weights/12_02_5epoch_align_only` 初始化商品 token，在 Gemma 各层 attention 和 MLP 中加入 rank 8 的 LoRA。Gemma 同时负责编码商品描述和自回归生成。可训练参数从 508,800 增至 2,407,296。独立的峰值学习率分别为 SID 行 `1e-4`、LoRA `2e-4`。默认每卡 batch 为 4，使用所有可见 GPU，训练 5 个联合 epoch。每轮完成后原子更新 `weights/12_02_5epoch_align_joint`，日志保存在 `outputs/12_02_5epoch_align_joint/train.log`。

训练保留双向、全词表的生成交叉熵。在描述 → SID 样本上，额外用描述提示末尾的隐藏状态预测三个语义码。每层用对应的 SID embedding 行作为候选，分别计算交叉熵。辅助损失在三层上取平均，在整个 batch 上按样本归一化，系数为 `0.1`。离线 catalog 提供固定标签，消歧码参与完整 SID 生成。

可选的两组对照使用相同的第 4 轮权重、数据、SID 学习率和更新步数。第一组继续只训练 SID 行，第二组加入 LoRA。将第二组与完整联合方案比较，可以检验辅助监督的增益。

```bash
LORA_RANK=0 CODE_LOSS_WEIGHT=0 RUN_SUFFIX=sid_control bash run_alignment_12_02.sh --joint
CODE_LOSS_WEIGHT=0 RUN_SUFFIX=lora_only bash run_alignment_12_02.sh --joint
```

训练日志的 `joint_objective` 包含辅助损失。启动时先评估联合训练的初始权重，此后每轮报告 `validation_loss`、`sid_to_text_nll`、`text_to_sid_nll` 和 `sid_exact_match`。从 12.3 起，对齐验证的总交叉熵按全部目标 token 数归一化，两个方向的 NLL 各按本方向的目标 token 数归一化。`sid_exact_match` 要求整条 SID 的每个位置都在全词表取最大值时命中。推荐 SFT 默认评估各域选定的全部验证用户，显式设置批次上限时从各域轮流取样。推荐 SFT 的 `--lora-rank 0` 会冻结并使用已学的适配器，`--lora-rank 8 --lora-alpha 16` 会继续训练它们。

## 方法对应关系

- OpenOneRec 的 itemic tokens：本实现为三层 Residual K-Means SID。
- Stage 1 Itemic-Text Alignment：双向 caption/SID alignment，冻结原模型。
- 推荐 SFT：chronological history SID 到 next-item SID。
- 对照变量：唯一变化是 LoRA rank 从 0 变为 8；初始化 alignment checkpoint、数据、seed、训练轮数和评测完全相同。

参考：

- [OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec)
- [OpenOneRec Technical Report](https://arxiv.org/abs/2512.24762)
- [OneRec-Think](https://arxiv.org/abs/2510.11639)
