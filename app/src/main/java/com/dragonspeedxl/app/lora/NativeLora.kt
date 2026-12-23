package com.dragonspeedxl.app.lora

/**
 * LoRA の合成の切り詰め（LowRank.truncate）の C++ 版（cpp/engine/lora_mix.cpp。NEON。2026-11-16）。
 * ネイティブのライブラリが読めないとき（PC の JVM のテスト）は ok が false で、Kotlin の実装を使う。
 */
internal object NativeLora {
    val ok: Boolean = runCatching { System.loadLibrary("dsxl_native"); probe() }.getOrDefault(false)

    @JvmStatic private external fun probe(): Boolean

    /** a は r × inC、b は r × outC（行優先）。outA（k × inC）と outB（k × outC）に書き、書いた成分の数を返す（負は失敗）。 */
    @JvmStatic external fun truncate(a: FloatArray, b: FloatArray, r: Int, inC: Int, outC: Int, k: Int, outA: FloatArray, outB: FloatArray): Int
}
