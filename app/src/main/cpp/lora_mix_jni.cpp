// LoRA の合成の切り詰め（engine/lora_mix.h）を Kotlin（lora/NativeLora.kt）から呼ぶ口。
// 配列は写してから計算する（計算中に Java の配列を固定しない。合成は複数のスレッドから同時に呼ぶ）。
#include <jni.h>

#include <vector>

#include "engine/lora_mix.h"

extern "C" {

JNIEXPORT jboolean JNICALL Java_com_dragonspeedxl_app_lora_NativeLora_probe(JNIEnv*, jclass) { return JNI_TRUE; }

JNIEXPORT jint JNICALL Java_com_dragonspeedxl_app_lora_NativeLora_truncate(
    JNIEnv* env, jclass, jfloatArray ja, jfloatArray jb, jint r, jint in_c, jint out_c, jint k, jfloatArray jout_a, jfloatArray jout_b) {
  const size_t na = static_cast<size_t>(r) * in_c, nb = static_cast<size_t>(r) * out_c;
  if (r <= 0 || k <= 0 || env->GetArrayLength(ja) < static_cast<jsize>(na) || env->GetArrayLength(jb) < static_cast<jsize>(nb) ||
      env->GetArrayLength(jout_a) < k * in_c || env->GetArrayLength(jout_b) < k * out_c)
    return -2;
  std::vector<float> a(na), b(nb), oa(static_cast<size_t>(k) * in_c), ob(static_cast<size_t>(k) * out_c);
  env->GetFloatArrayRegion(ja, 0, static_cast<jsize>(na), a.data());
  env->GetFloatArrayRegion(jb, 0, static_cast<jsize>(nb), b.data());
  const int kk = dsxl::LowRankTruncate(a.data(), b.data(), r, in_c, out_c, k, oa.data(), ob.data());
  if (kk > 0) {
    env->SetFloatArrayRegion(jout_a, 0, kk * in_c, oa.data());
    env->SetFloatArrayRegion(jout_b, 0, kk * out_c, ob.data());
  }
  return kk;
}

}  // extern "C"
