/*
 * Tiny MLP 推理实现（600 -> 16 -> 7）
 *
 * 归一化已经折叠进第一层：
 *     W1F = W1 / std
 *     B1F = b1 - sum(W1 * mean / std)
 * 因此 C 代码可以直接用 600 维原始值，不需要额外的 x_norm[600] 缓冲，
 * 也不需要每次推理做 600 次除法。
 *
 * 本文件不依赖 stdio、malloc，也没有可变全局状态，适合 TM4C123GH6PM。
 */
#include "model_inference.h"
#include "model_weights_folded.h"

#include <math.h>

/* 返回 7 个 logits 中最大的下标（0..6）。 */
int mlp_argmax(const float *logits)
{
    int best = 0;
    for (int i = 1; i < MLP_OUTPUT_DIM; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

/*
 * 前向传播：原始 600 维 -> 7 个 logits。
 * 隐藏层 16 个神经元，激活函数 ReLU。
 */
void mlp_forward(const float *x_raw, float logits[MLP_OUTPUT_DIM])
{
    float hidden[MLP_HIDDEN_DIM];

    /* 第一层：hidden = ReLU(W1F * x_raw + B1F) */
    for (int o = 0; o < MLP_HIDDEN_DIM; ++o) {
        float s = B1F[o];
        const float *w = W1F[o];
        for (int i = 0; i < MLP_INPUT_DIM; ++i) {
            s += w[i] * x_raw[i];
        }
        hidden[o] = (s > 0.0f) ? s : 0.0f;
    }

    /* 第二层：logits = W2F * hidden + B2F */
    for (int o = 0; o < MLP_OUTPUT_DIM; ++o) {
        float s = B2F[o];
        const float *w = W2F[o];
        for (int i = 0; i < MLP_HIDDEN_DIM; ++i) {
            s += w[i] * hidden[i];
        }
        logits[o] = s;
    }
}

/*
 * 数值稳定的 softmax：
 *   先减去最大 logit，避免 expf 溢出，再归一化。
 */
void mlp_softmax(const float *logits, float probs[MLP_OUTPUT_DIM])
{
    float max_logit = logits[0];
    for (int i = 1; i < MLP_OUTPUT_DIM; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < MLP_OUTPUT_DIM; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < MLP_OUTPUT_DIM; ++i) {
        probs[i] *= inv_sum;
    }
}

/*
 * 前向 + softmax，返回类别下标。
 * probs 可以为 NULL，此时只返回类别。
 */
int mlp_predict(const float *x_raw, float probs[MLP_OUTPUT_DIM])
{
    float logits[MLP_OUTPUT_DIM];
    mlp_forward(x_raw, logits);
    if (probs != 0) {
        mlp_softmax(logits, probs);
    }
    return mlp_argmax(logits);
}

/*
 * energy = -logsumexp(logits)
 * 越负表示越自信；越接近 0 表示越接近决策边界。
 */
float mlp_energy(const float *logits)
{
    float max_logit = logits[0];
    for (int i = 1; i < MLP_OUTPUT_DIM; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < MLP_OUTPUT_DIM; ++i) {
        sum += expf(logits[i] - max_logit);
    }
    return -(logf(sum) + max_logit);
}