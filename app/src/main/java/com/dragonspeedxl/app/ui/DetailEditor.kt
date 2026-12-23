package com.dragonspeedxl.app.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.dragonspeedxl.app.engine.Orientation
import com.dragonspeedxl.app.engine.RefineRect
import com.dragonspeedxl.app.engine.refineMaxRegion
import kotlin.math.abs
import kotlin.math.roundToInt

/** 1 回に選べる領域の数（窓 1 枚で約 2 秒の見込み） */
private const val MAX_REGIONS = 8
/** これより小さい領域（画素）は、選ばなかったことにする（指が少し動いただけのとき） */
private const val MIN_REGION = 24

/**
 * 細部リファインの領域を選ぶ全画面。1 本指でなぞると矩形（最終画像の画素。窓に収まる大きさまで）、2 本指で拡大・移動、
 * 矩形をタップで消す。「実行」で onRun に矩形を渡す。見た目は全画面表示（FullscreenPreview）と同じ置き方（Fit ＋ 拡大・移動）。
 */
@Composable
fun DetailEditor(bitmap: Bitmap, orientation: Orientation, onCancel: () -> Unit, onRun: (List<RefineRect>) -> Unit) {
    Dialog(onDismissRequest = onCancel, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        val (maxW, maxH) = remember(orientation) { refineMaxRegion(orientation) }
        val rects = remember { mutableStateListOf<RefineRect>() }
        var current by remember { mutableStateOf<RefineRect?>(null) }
        var scale by remember { mutableFloatStateOf(1f) }
        var offset by remember { mutableStateOf(Offset.Zero) }
        var box by remember { mutableStateOf(IntSize.Zero) }
        val bw = bitmap.width.toFloat()
        val bh = bitmap.height.toFloat()

        // 等倍（Fit）で画像が画面に占める大きさ
        fun fitted(): Size {
            if (box.width == 0 || box.height == 0) return Size.Zero
            val cw = box.width.toFloat(); val ch = box.height.toFloat()
            return if (bw / bh > cw / ch) Size(cw, cw * bh / bw) else Size(ch * bw / bh, ch)
        }
        fun clamp(o: Offset, s: Float): Offset {
            val f = fitted()
            val mx = maxOf(0f, (f.width * s - box.width) / 2f); val my = maxOf(0f, (f.height * s - box.height) / 2f)
            return Offset(o.x.coerceIn(-mx, mx), o.y.coerceIn(-my, my))
        }
        // 画面の点 → 画像の画素（画像の外は端に寄せる）
        fun toImage(p: Offset): Offset {
            val f = fitted()
            if (f.width == 0f) return Offset.Zero
            val c = Offset(box.width / 2f, box.height / 2f)
            val q = (p - c - offset) / scale
            return Offset(((q.x + f.width / 2f) * bw / f.width).coerceIn(0f, bw), ((q.y + f.height / 2f) * bh / f.height).coerceIn(0f, bh))
        }
        // 画像の画素 → 画面の点
        fun toScreen(x: Float, y: Float): Offset {
            val f = fitted()
            val c = Offset(box.width / 2f, box.height / 2f)
            return c + offset + Offset((x * f.width / bw - f.width / 2f) * scale, (y * f.height / bh - f.height / 2f) * scale)
        }
        // なぞった 2 点から矩形を作る。始点を固定して、大きさを窓に収まる最大まで、位置を画像の中に収める
        fun rectOf(a: Offset, b: Offset): RefineRect {
            val w = abs(b.x - a.x).coerceAtMost(maxW.toFloat())
            val h = abs(b.y - a.y).coerceAtMost(maxH.toFloat())
            val x = (if (b.x >= a.x) a.x else a.x - w).coerceIn(0f, bw - w)
            val y = (if (b.y >= a.y) a.y else a.y - h).coerceIn(0f, bh - h)
            return RefineRect(x.roundToInt(), y.roundToInt(), w.roundToInt(), h.roundToInt())
        }

        val accent = MaterialTheme.colorScheme.primary
        val drafting = MaterialTheme.colorScheme.tertiary
        Column(Modifier.fillMaxSize().background(Color.Black)) {
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .onSizeChanged { box = it }
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            val start = toImage(down.position)
                            var drawing = true      // 1 本指のあいだは矩形を描く。2 本目が来たら拡大・移動に切り替え、描きかけは捨てる
                            var moved = false
                            var multi = false
                            while (true) {
                                val event = awaitPointerEvent()
                                val pressed = event.changes.filter { it.pressed }
                                if (pressed.isEmpty()) break
                                if (pressed.size >= 2) {
                                    multi = true
                                    drawing = false
                                    current = null
                                    val zoom = event.calculateZoom()
                                    val pan = event.calculatePan()
                                    val centroid = event.calculateCentroid()
                                    val c = Offset(box.width / 2f, box.height / 2f)
                                    val s = (scale * zoom).coerceIn(1f, 8f)
                                    val z = s / scale
                                    val rel = centroid - c
                                    scale = s
                                    offset = clamp(rel + pan - (rel - offset) * z, s)
                                    event.changes.forEach { it.consume() }
                                } else if (drawing) {
                                    val p = pressed[0].position
                                    if (!moved && (p - down.position).getDistance() > viewConfiguration.touchSlop) moved = true
                                    if (moved && rects.size < MAX_REGIONS) current = rectOf(start, toImage(p))
                                    pressed[0].consume()
                                }
                            }
                            val r = current
                            current = null
                            if (drawing && moved && r != null && r.w >= MIN_REGION && r.h >= MIN_REGION) {
                                rects.add(r)
                            } else if (!moved && !multi) {
                                // タップ: その点を含む矩形（後から足したもの）を消す
                                val i = rects.indexOfLast { start.x >= it.x && start.x <= it.x + it.w && start.y >= it.y && start.y <= it.y + it.h }
                                if (i >= 0) rects.removeAt(i)
                            }
                        }
                    },
            ) {
                Image(
                    bitmap.asImageBitmap(), contentDescription = "細部リファインの領域を選ぶ画像", contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize().graphicsLayer(scaleX = scale, scaleY = scale, translationX = offset.x, translationY = offset.y),
                )
                Canvas(Modifier.fillMaxSize()) {
                    val stroke = Stroke(width = 2.dp.toPx())
                    fun draw(r: RefineRect, color: Color) {
                        val a = toScreen(r.x.toFloat(), r.y.toFloat())
                        val b = toScreen((r.x + r.w).toFloat(), (r.y + r.h).toFloat())
                        val size = Size(b.x - a.x, b.y - a.y)
                        drawRect(color.copy(alpha = 0.22f), topLeft = a, size = size)
                        drawRect(color, topLeft = a, size = size, style = stroke)
                    }
                    rects.forEach { draw(it, accent) }
                    current?.let { draw(it, drafting) }
                }
            }
            Surface(color = MaterialTheme.colorScheme.surfaceContainer, contentColor = MaterialTheme.colorScheme.onSurface) {
                Column(Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        "1 本指でなぞって、線を整えたい所（顔・手など）を囲む。2 本指で拡大・移動、枠をタップで消す。" +
                            "1 枠は最大 ${maxW}×${maxH}、${MAX_REGIONS} 枠まで。1 枠につき約 2 秒。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    current?.let { Text("${it.w}×${it.h}", style = MaterialTheme.typography.labelMedium) }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TextButton(shape = AppShape, onClick = onCancel) { Text("キャンセル") }
                        Spacer(Modifier.weight(1f))
                        OutlinedButton(shape = AppShape, onClick = { rects.removeAt(rects.lastIndex) }, enabled = rects.isNotEmpty()) { Text("1 つ戻す") }
                        Button(shape = AppShape, onClick = { onRun(rects.toList()) }, enabled = rects.isNotEmpty()) {
                            Text(if (rects.isEmpty()) "実行" else "実行（${rects.size}）")
                        }
                    }
                }
            }
        }
    }
}
