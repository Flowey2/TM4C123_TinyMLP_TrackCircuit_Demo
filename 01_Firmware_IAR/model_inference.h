/*
 * Tiny MLP 推理接口（600 -> 16 -> 7）
 *
 * 不依赖 stdio，不使用动态内存。
 * 权重使用折叠归一化，见 model_weights_folded.h。
 * 调用者只需要提供 600 维原始输入，不需要自己归一化。
 */
#ifndef MODEL_INFERENCE_H
#define MODEL_INFERENCE_H

#ifdef __cplusplus
extern "C" {
#endif

#define MLP_INPUT_DIM   600
#define MLP_HIDDEN_DIM  16
#define MLP_OUTPUT_DIM  7

/* 前向传播：原始输入 -> 7 个 logits。 */
void mlp_forward(const float *x_raw, float logits[MLP_OUTPUT_DIM]);

/* 数值稳定的 softmax。 */
void mlp_softmax(const float *logits, float probs[MLP_OUTPUT_DIM]);

/* 前向 + softmax，返回类别 0..6；probs 可以为 NULL。 */
int mlp_predict(const float *x_raw, float probs[MLP_OUTPUT_DIM]);

/* energy = -logsumexp(logits)，越负越自信。 */
float mlp_energy(const float *logits);

/* 返回 7 个 logits 的最大下标。 */
int mlp_argmax(const float *logits);

#ifdef __cplusplus
}
#endif

#endif /* MODEL_INFERENCE_H */