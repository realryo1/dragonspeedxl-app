#pragma once
// LoRA の合成（lora/LoraMixer.kt）の重い計算: 低 rank の和の切り詰め。Kotlin の LowRank.truncate と同じ計算を、NEON で行う（2026-11-16）。
namespace dsxl {

// ΔW = Σ_l b[l] ⊗ a[l]（a は r 行 × in_c、b は r 行 × out_c。どちらも行優先）を、rank k の最良近似に切り詰める。
// out_a（k × in_c）に単位ノルムで互いに直交する a の行、out_b（k × out_c）に b の列を、特異値の大きい順に書く。
// 戻り値は書いた成分の数（k 以下。ΔW の rank が小さいときは少ない）。
int LowRankTruncate(const float* a, const float* b, int r, int in_c, int out_c, int k, float* out_a, float* out_b);

}  // namespace dsxl
