package com.dragonspeedxl.app.data

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.util.LruCache
import com.dragonspeedxl.app.engine.GenerationResult
import com.dragonspeedxl.app.engine.Orientation
import com.dragonspeedxl.app.engine.RefineRect
import com.dragonspeedxl.app.lora.LoraConverter
import com.dragonspeedxl.app.lora.LoraUse
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.io.IOException
import java.io.OutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

data class HistoryItem(
    val id: String,
    val prompt: String,
    val seed: Long,
    val orientation: Orientation,
    val hires: Boolean,
    val totalMillis: Long,
    val createdAt: Long,
    val baseSteps: Int = 2,
    val hiresSteps: Int = 4,
    val denoise: Double = 0.39,
    /** 表示用の印。"_half" は旧機能（UNet の変種）、"_draft" は速度優先（TAESD を最終画像にした）で生成した履歴。ふつうは空。 */
    val variant: String = "",
    /** 使った LoRA の名前（models/loras/<名前>.4g.bin）と強さ w（選んだ順）。空なら LoRA なし。流用のとき、LoRA の欄をこれに合わせる。 */
    val loras: List<LoraUse> = emptyList(),
    /** 細部リファインの結果なら、元の項目の id（空なら通常の生成）。 */
    val parentId: String = "",
    /** 細部リファインで描き直した領域（最終画像の画素。累積: 元の項目の領域のあとに、今回の領域が続く）と denoise。 */
    val detailRegions: List<RefineRect> = emptyList(),
    val detailDenoise: Double = 0.0,
) {
    /** 細部リファインを掛けた画像か */
    val detailed: Boolean get() = detailRegions.isNotEmpty()

    /** SSXL の webui と同じ形式のジョブ ID（16 進 10 桁。例 58e078900f）。id（作成時刻ミリ秒）の下位 40 ビット。 */
    val jobId: String get() = "%010x".format((id.toLongOrNull() ?: 0L) and 0xFFFFFFFFFFL)

    /** SSXL の kindBadge と同じ表記（BASE / HIRES） */
    val kind: String get() = if (hires) "HIRES" else "BASE"

    /** 履歴タイルのラベル。縦長・変種のときは付け足す（例: HIRES·縦·half）。 */
    val tileLabel: String get() = kind + (if (orientation == Orientation.PORTRAIT) "·縦" else "") + (if (variant.isEmpty()) "" else "·" + variant.trimStart('_')) +
        (if (detailed) "·細部" else "")
}

/** 履歴の取り込みの結果。added は足した件数、skipped は同じ id が既にあって飛ばした件数、noImage は画像が zip に無くて足さなかった件数。 */
data class ImportResult(val added: Int, val skipped: Int, val noImage: Int)

/** 生成履歴。画像は filesDir/history/<id>.png、メタデータは index.json（新しい順）。 */
class HistoryStore(context: Context) {
    private val appContext = context.applicationContext
    private val dir = File(appContext.filesDir, "history").apply { mkdirs() }
    private val index = File(dir, "index.json")
    private val lock = Any()   // index.json の読み書き（保存を裏で行うので、次のジョブの保存や削除と重なっても壊れないようにする）

    fun load(): List<HistoryItem> = synchronized(lock) {
        if (!index.exists()) return@synchronized emptyList()
        runCatching { parseItems(index.readText()) }.getOrDefault(emptyList())
    }

    /** index.json（一覧の JSON）を項目に読む。形が違えば例外。 */
    private fun parseItems(text: String): List<HistoryItem> {
        val arr = JSONArray(text)
        return (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            HistoryItem(
                id = o.getString("id"),
                prompt = o.getString("prompt"),
                seed = o.getLong("seed"),
                // 新しい版の向き（TALL など）は縦として読む。書き戻すときは元の値を残す（write）
                orientation = runCatching { Orientation.valueOf(o.getString("orientation")) }.getOrDefault(Orientation.PORTRAIT),
                hires = o.getBoolean("hires"),
                totalMillis = o.getLong("totalMillis"),
                createdAt = o.getLong("createdAt"),
                baseSteps = o.optInt("baseSteps", 2),
                hiresSteps = o.optInt("hiresSteps", 4),
                denoise = o.optDouble("denoise", 0.39),
                variant = o.optString("variant", ""),
                loras = parseLoras(o),
                parentId = o.optString("parentId", ""),
                detailRegions = parseRegions(o),
                detailDenoise = o.optDouble("detailDenoise", 0.0),
            )
        }
    }

    /** 細部リファインの領域（"detailRegions": [[x, y, w, h], …]）。無ければ空。 */
    private fun parseRegions(o: JSONObject): List<RefineRect> {
        val arr = o.optJSONArray("detailRegions") ?: return emptyList()
        return (0 until arr.length()).mapNotNull { i ->
            val r = arr.optJSONArray(i) ?: return@mapNotNull null
            if (r.length() != 4) null else RefineRect(r.getInt(0), r.getInt(1), r.getInt(2), r.getInt(3))
        }
    }

    /** 項目の LoRA。"loras"（[{name, strength}]）が無い古い履歴は、"lora" と "loraStrength"（1 つだけ）から読む。 */
    private fun parseLoras(o: JSONObject): List<LoraUse> {
        val arr = o.optJSONArray("loras")
        if (arr != null) return (0 until arr.length()).map { arr.getJSONObject(it) }.map { LoraUse(it.getString("name"), it.optDouble("strength", 1.0).toFloat()) }
        val name = o.optString("lora", "")
        return if (name.isEmpty()) emptyList() else listOf(LoraUse(name, o.optDouble("loraStrength", 0.0).toFloat()))
    }

    /** 生成開始時に決めるジョブ ID の元（作成時刻ミリ秒）。ステータス行の「Job #…」に先に出すため、add より前に払い出す。 */
    fun newId(): String = System.currentTimeMillis().toString()

    /** 履歴の項目をメモリ上で作るだけ（ディスクには書かない）。画像を先に表示し、保存は save で裏で行うため。 */
    fun itemFor(result: GenerationResult, id: String = newId()): HistoryItem = HistoryItem(
        id, result.request.prompt, result.request.seed, result.request.orientation,
        result.hiresDone, result.totalMillis, System.currentTimeMillis(),
        result.request.steps, if (result.hiresDone) result.request.hiresSteps else 0, result.request.hiresDenoise,   // Hires なしは 0 と記録する
        variant = if (result.request.draft) "_draft" else "",   // 速度優先（TAESD が最終画像）は、バッジとタイルのラベルに draft と出す
        loras = result.request.loras,
    )

    /**
     * 画像（PNG。1080p で重い）と index.json を書く。画像には生成情報（A1111 互換の parameters）を入れる。別スレッドで呼んでよい（排他あり）。
     * latent（Hires の最終 latent）があれば <id>.latent に保存する（細部リファインに使う）。
     */
    fun save(bitmap: Bitmap, item: HistoryItem, latent: FloatArray?) {
        File(dir, "${item.id}.png").writeBytes(PngInfo.embed(encodePng(bitmap), PngInfo.infotext(item)))   // 圧縮は排他の外（長いので、他の操作を待たせない）
        if (latent != null) runCatching { writeLatent(latentFile(item.id), latent, item.orientation) }
            .onFailure { android.util.Log.w("dsxl-history", "latent save failed: $it") }   // 無くても画像の保存は成り立つ（細部リファインができないだけ）
        synchronized(lock) { write(listOf(item) + load()) }
    }

    fun save(result: GenerationResult, item: HistoryItem) = save(result.bitmap, item, result.latent)

    fun add(result: GenerationResult, id: String = newId()): HistoryItem = itemFor(result, id).also { save(result, it) }

    fun delete(item: HistoryItem) = deleteAll(listOf(item))

    fun deleteAll(items: Collection<HistoryItem>) {
        val ids = items.map { it.id }.toSet()
        ids.forEach { File(dir, "$it.png").delete(); latentFile(it).delete() }
        synchronized(lock) { write(load().filterNot { it.id in ids }) }
    }

    // ---- 最終 latent（細部リファイン用）----
    // 形式: "DSXLLAT1"（8 バイト）、lh・lw（int32 LE）、4×lh×lw 個の fp16（LE）。縦 1080×1920 で約 260KB。
    // 書き出し（zip）には入れない（取り込んだ履歴には、細部リファインは掛けられない）。

    private fun latentFile(id: String) = File(dir, "$id.latent")

    /** この項目に、細部リファインに使う latent があるか。 */
    fun hasLatent(item: HistoryItem): Boolean = latentFile(item.id).isFile && runCatching {
        // 新しい版の項目（2:1 縦、×2）は latent の大きさがこの版の向きと合わないので、リファインの対象にしない
        val h = ByteArray(16)
        java.io.FileInputStream(latentFile(item.id)).use { s -> if (s.read(h) != 16) return@runCatching false }
        val b = java.nio.ByteBuffer.wrap(h).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        b.position(8)
        b.int == item.orientation.hiresH / 8 && b.int == item.orientation.hiresW / 8
    }.getOrDefault(false)

    /** 項目の latent（4×lh×lw）。無い・壊れているときは null。 */
    fun loadLatent(item: HistoryItem): FloatArray? = runCatching {
        val b = java.nio.ByteBuffer.wrap(latentFile(item.id).readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(8).also { b.get(it) }
        if (String(magic, Charsets.US_ASCII) != LATENT_MAGIC) return@runCatching null
        val lh = b.int; val lw = b.int
        val n = 4 * lh * lw
        if (lh <= 0 || lw <= 0 || b.remaining() != n * 2) return@runCatching null
        FloatArray(n) { android.util.Half.toFloat(b.short) }
    }.getOrNull()

    /** 元の項目の latent を、新しい項目へ写す（細部リファインの結果も、続けてリファインできるように）。 */
    fun copyLatent(from: HistoryItem, toId: String) {
        val src = latentFile(from.id)
        if (src.isFile) runCatching { src.copyTo(latentFile(toId), overwrite = true) }
    }

    private fun writeLatent(f: File, latent: FloatArray, o: Orientation) {
        val lh = o.hiresH / 8; val lw = o.hiresW / 8   // 縦 240×135、横 135×240
        require(latent.size == 4 * lh * lw) { "latent の大きさが想定外（${latent.size}）" }
        val b = java.nio.ByteBuffer.allocate(16 + latent.size * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        b.put(LATENT_MAGIC.toByteArray(Charsets.US_ASCII)).putInt(lh).putInt(lw)
        for (v in latent) b.putShort(android.util.Half.toHalf(v))
        val tmp = File(f.path + ".part")
        tmp.writeBytes(b.array())
        if (!tmp.renameTo(f)) { tmp.delete(); error("latent を保存できない") }
    }

    /** 一覧のサムネイルの覚え（キーは id・ファイルの時刻・縮小の大きさ）。ページを戻したり履歴を開き直したりしたときに、PNG を復号し直さない。 */
    private val thumbs = object : LruCache<String, Bitmap>(THUMB_CACHE_BYTES) {
        override fun sizeOf(key: String, value: Bitmap) = value.byteCount
    }

    /** 一覧のサムネイル（長辺が maxSide 以上になる 1/2^n の縮小）。同じファイルなら覚えたものを返す。別スレッドで呼んでよい。 */
    fun thumbnail(item: HistoryItem, maxSide: Int): Bitmap? {
        val key = "${item.id}@${File(dir, "${item.id}.png").lastModified()}/$maxSide"
        thumbs.get(key)?.let { return it }
        return loadBitmap(item, maxSide)?.also { thumbs.put(key, it) }
    }

    fun loadBitmap(item: HistoryItem, maxSide: Int = 0): Bitmap? {
        val f = File(dir, "${item.id}.png")
        if (!f.exists()) return null
        val opts = BitmapFactory.Options()
        if (maxSide > 0) {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(f.path, bounds)
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxSide) sample *= 2
            opts.inSampleSize = sample
        }
        return BitmapFactory.decodeFile(f.path, opts)
    }

    /** ギャラリー（Pictures/dragonspeedXL）へ保存。権限不要（MediaStore）。item があれば、履歴と同じ生成情報を入れる。 */
    fun saveToGallery(bitmap: Bitmap, name: String, item: HistoryItem?): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "$name.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/dragonspeedXL")
        }
        val resolver = appContext.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        val png = encodePng(bitmap).let { if (item == null) it else PngInfo.embed(it, PngInfo.infotext(item)) }
        resolver.openOutputStream(uri)?.use { it.write(png) }
        return uri
    }

    private fun encodePng(bitmap: Bitmap): ByteArray = ByteArrayOutputStream().also { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()

    private fun write(items: List<HistoryItem>) {
        // 新しい版が書いた項目の、この版が知らない値（hiresScale、TALL の向きなど）を消さないよう、元の index.json の値を引き継ぐ
        val old = HashMap<String, JSONObject>()
        runCatching {
            val a = JSONArray(index.readText())
            for (i in 0 until a.length()) a.getJSONObject(i).let { old[it.getString("id")] = it }
        }
        val arr = toJson(items, imagePath = false)
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val prev = old[o.getString("id")] ?: continue
            prev.keys().forEach { k -> if (!o.has(k)) o.put(k, prev.get(k)) }
            prev.optString("orientation").let { r -> if (r.isNotEmpty() && runCatching { Orientation.valueOf(r) }.isFailure) o.put("orientation", r) }
        }
        val tmp = File(index.path + ".part")
        tmp.writeText(arr.toString())
        if (!tmp.renameTo(index)) { index.writeText(arr.toString()); tmp.delete() }
    }

    /** 一覧の JSON。書き出しのときは、zip の中の画像の場所（images/<id>.png）も入れる。 */
    private fun toJson(items: List<HistoryItem>, imagePath: Boolean): JSONArray {
        val arr = JSONArray()
        items.forEach {
            val o = JSONObject()
                .put("id", it.id).put("prompt", it.prompt).put("seed", it.seed)
                .put("orientation", it.orientation.name).put("hires", it.hires)
                .put("totalMillis", it.totalMillis).put("createdAt", it.createdAt)
                .put("baseSteps", it.baseSteps).put("hiresSteps", it.hiresSteps).put("denoise", it.denoise).put("variant", it.variant)
                .put("loras", JSONArray().also { a -> it.loras.forEach { u -> a.put(JSONObject().put("name", u.name).put("strength", u.strength.toDouble())) } })
            if (it.detailed) {
                o.put("parentId", it.parentId).put("detailDenoise", it.detailDenoise)
                    .put("detailRegions", JSONArray().also { a -> it.detailRegions.forEach { r -> a.put(JSONArray().put(r.x).put(r.y).put(r.w).put(r.h)) } })
            }
            // 古い版のアプリでも読めるように、最初の LoRA を "lora" / "loraStrength" にも入れる
            it.loras.firstOrNull()?.let { u -> o.put("lora", u.name).put("loraStrength", u.strength.toDouble()) }
            if (imagePath && File(dir, "${it.id}.png").isFile) o.put("image", "images/${it.id}.png")
            arr.put(o)
        }
        return arr
    }

    /**
     * 履歴を zip に書き出す（画像と一覧）。
     * 中身: index.json（メタデータ。新しい順）と、images/<id>.png（各画像。PNG の中に生成情報が入っている）。
     * 画像が無い項目は、一覧には入れるが画像は入れない。onItem(済んだ枚数, 全体)。
     */
    fun exportZip(out: OutputStream, items: List<HistoryItem>, onItem: (Int, Int) -> Unit) {
        ZipOutputStream(out).use { zip ->
            zip.putNextEntry(ZipEntry("index.json"))
            zip.write(toJson(items, imagePath = true).toString(2).toByteArray(Charsets.UTF_8))
            zip.closeEntry()
            items.forEachIndexed { i, it ->
                val f = File(dir, "${it.id}.png")
                if (f.isFile) {
                    zip.putNextEntry(ZipEntry("images/${it.id}.png"))
                    f.inputStream().use { input -> input.copyTo(zip) }
                    zip.closeEntry()
                }
                onItem(i + 1, items.size)
            }
        }
    }

    /**
     * 書き出した zip（exportZip の形式）を読み込んで、履歴に足す。
     * 同じ id の項目は飛ばす（上書きしない）。画像が zip に無い項目は足さない。open は読み直せる入力（index.json を読んでから、画像を取る）。
     */
    fun importZip(open: () -> InputStream, onItem: (Int, Int) -> Unit): ImportResult {
        val items = open().use { raw ->
            ZipInputStream(raw).use { zip ->
                var found: List<HistoryItem>? = null
                generateSequence { zip.nextEntry }.forEach { e ->
                    if (e.name == "index.json") found = parseItems(readLimited(zip, MAX_INDEX_BYTES).toString(Charsets.UTF_8)).map(::safeLora)
                }
                found
            }
        } ?: throw IOException("index.json が zip に無い")
        val existing = load().map { it.id }.toSet()
        val candidates = items.filter { ID.matches(it.id) && it.id !in existing }
        val wantedIds = candidates.map { it.id }.toSet()
        val written = HashSet<String>()
        open().use { raw ->
            ZipInputStream(raw).use { zip ->
                generateSequence { zip.nextEntry }.forEach { e ->
                    val id = IMAGE.matchEntire(e.name)?.groupValues?.get(1) ?: return@forEach
                    if (id !in wantedIds) return@forEach
                    val f = File(dir, "$id.png")
                    val tmp = File(dir, "$id.png.part")
                    if (!copyLimited(zip, tmp, MAX_IMAGE_BYTES)) {   // 上限を超える画像は足さない（noImage に数える）
                        tmp.delete()
                        return@forEach
                    }
                    f.delete()
                    if (tmp.renameTo(f)) {
                        written.add(id)
                        onItem(written.size, wantedIds.size)
                    }
                }
            }
        }
        val added = candidates.filter { it.id in written }
        synchronized(lock) { write((added + load()).sortedByDescending { it.createdAt }) }
        return ImportResult(added = added.size, skipped = items.size - candidates.size, noImage = candidates.size - added.size)
    }

    /** 取り込んだ項目の LoRA 名を確かめる。LoRA の名前として使えない（区切り文字などを含む）ものは外す。 */
    private fun safeLora(item: HistoryItem): HistoryItem {
        if (item.loras.isEmpty()) return item
        val ok = item.loras.filter { runCatching { LoraConverter.checkName(it.name) }.isSuccess && it.strength.isFinite() }
        return if (ok.size == item.loras.size) item else item.copy(loras = ok)
    }

    /** zip の今のエントリを、上限まで読む。超えたら例外。 */
    private fun readLimited(input: InputStream, max: Int): ByteArray {
        val out = ByteArrayOutputStream()
        val buf = ByteArray(1 shl 16)
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            if (out.size() + n > max) throw IOException("index.json が大きすぎる（上限 ${max shr 20} MB）")
            out.write(buf, 0, n)
        }
        return out.toByteArray()
    }

    /** 入力を file へ書く。上限を超えたら止めて false（書きかけは呼び出し側が消す）。 */
    private fun copyLimited(input: InputStream, file: File, max: Long): Boolean {
        var total = 0L
        var ok = true
        val buf = ByteArray(1 shl 16)
        file.outputStream().use { out ->
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                total += n
                if (total > max) {
                    ok = false
                    break
                }
                out.write(buf, 0, n)
            }
        }
        return ok
    }

    private companion object {
        val ID = Regex("\\d+")
        val IMAGE = Regex("images/(\\d+)\\.png")
        const val LATENT_MAGIC = "DSXLLAT1"
        /** 取り込む zip の上限（一覧は数 MB もあれば十分。画像は 1080p の PNG より十分大きく取る）。 */
        const val MAX_INDEX_BYTES = 8 shl 20
        const val MAX_IMAGE_BYTES = 64L shl 20
        /** サムネイルの覚えの上限（1080p の 1/4 で 1 枚約 0.5MB。4×4 のページで約 3 ページ分） */
        const val THUMB_CACHE_BYTES = 24 shl 20
    }
}
