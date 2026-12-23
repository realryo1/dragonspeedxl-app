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
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.dragonspeedxl.app.MainViewModel
import com.dragonspeedxl.app.data.HistoryItem
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * 履歴の 2 枚の比較（全画面）。左が A、右が B で、境界線を 1 本指でずらして見比べる（タップでもその位置へ動く）。
 * 2 本指で拡大・移動（2 枚に同じ拡大・移動をかけるので、同じ大きさの画像なら同じ場所を見比べられる）。
 */
@Composable
fun CompareViewer(vm: MainViewModel, a: HistoryItem, b: HistoryItem) {
    Dialog(onDismissRequest = { vm.closeCompare() }, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        val bmpA by produceState<Bitmap?>(null, a.id) { value = withContext(Dispatchers.IO) { vm.fullBitmap(a) } }
        val bmpB by produceState<Bitmap?>(null, b.id) { value = withContext(Dispatchers.IO) { vm.fullBitmap(b) } }
        var scale by remember { mutableFloatStateOf(1f) }
        var offset by remember { mutableStateOf(Offset.Zero) }
        var box by remember { mutableStateOf(IntSize.Zero) }
        var split by remember { mutableFloatStateOf(0.5f) }   // 境界線の位置（画面の幅に対する割合）

        // 等倍（Fit）で画像が画面に占める大きさ（A の縦横比で決める。移動の範囲に使う）
        fun fitted(): Size {
            val bm = bmpA ?: bmpB ?: return Size.Zero
            if (box.width == 0 || box.height == 0) return Size.Zero
            val bw = bm.width.toFloat(); val bh = bm.height.toFloat()
            val cw = box.width.toFloat(); val ch = box.height.toFloat()
            return if (bw / bh > cw / ch) Size(cw, cw * bh / bw) else Size(ch * bw / bh, ch)
        }
        fun clamp(o: Offset, s: Float): Offset {
            val f = fitted()
            val mx = maxOf(0f, (f.width * s - box.width) / 2f); val my = maxOf(0f, (f.height * s - box.height) / 2f)
            return Offset(o.x.coerceIn(-mx, mx), o.y.coerceIn(-my, my))
        }

        val line = MaterialTheme.colorScheme.primary
        Column(Modifier.fillMaxSize().background(Color.Black)) {
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .onSizeChanged { box = it }
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            if (box.width > 0) split = (down.position.x / box.width).coerceIn(0f, 1f)
                            var sliding = true   // 1 本指のあいだは境界線を動かす。2 本目が来たら拡大・移動に切り替える
                            while (true) {
                                val event = awaitPointerEvent()
                                val pressed = event.changes.filter { it.pressed }
                                if (pressed.isEmpty()) break
                                if (pressed.size >= 2) {
                                    sliding = false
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
                                } else if (sliding) {
                                    if (box.width > 0) split = (pressed[0].position.x / box.width).coerceIn(0f, 1f)
                                    pressed[0].consume()
                                }
                            }
                        }
                    },
            ) {
                val layer = Modifier.fillMaxSize().graphicsLayer(scaleX = scale, scaleY = scale, translationX = offset.x, translationY = offset.y)
                // B を下に全面、A を上に重ねて境界線の左だけ見せる（切り抜きは画面の座標。拡大・移動はその内側）
                bmpB?.let { Image(it.asImageBitmap(), contentDescription = "比較 B", contentScale = ContentScale.Fit, modifier = layer) }
                bmpA?.let {
                    Image(
                        it.asImageBitmap(), contentDescription = "比較 A", contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxSize()
                            .drawWithContent { clipRect(right = size.width * split) { this@drawWithContent.drawContent() } }
                            .graphicsLayer(scaleX = scale, scaleY = scale, translationX = offset.x, translationY = offset.y),
                    )
                }
                if (bmpA == null || bmpB == null) CircularProgressIndicator(Modifier.align(Alignment.Center))
                Canvas(Modifier.fillMaxSize()) {
                    val x = size.width * split
                    drawLine(Color.Black.copy(alpha = 0.5f), Offset(x, 0f), Offset(x, size.height), strokeWidth = 4.dp.toPx())
                    drawLine(line, Offset(x, 0f), Offset(x, size.height), strokeWidth = 2.dp.toPx())
                    drawCircle(line, radius = 10.dp.toPx(), center = Offset(x, size.height / 2f))
                }
                CompareTag("A", a, Modifier.align(Alignment.TopStart).padding(8.dp))
                CompareTag("B", b, Modifier.align(Alignment.TopEnd).padding(8.dp))
            }
            Surface(color = MaterialTheme.colorScheme.surfaceContainer, contentColor = MaterialTheme.colorScheme.onSurface) {
                Column(Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        "1 本指で境界線を動かす（左が A、右が B）。2 本指で拡大・移動。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(shape = AppShape, onClick = { vm.swapCompare() }) { Text("A ⇄ B") }
                        OutlinedButton(shape = AppShape, onClick = { scale = 1f; offset = Offset.Zero; split = 0.5f }) { Text("リセット") }
                        Spacer(Modifier.weight(1f))
                        Button(shape = AppShape, onClick = { vm.closeCompare() }) { Text("閉じる") }
                    }
                }
            }
        }
    }
}

/** 画像の上の見出し（A / B、ジョブ番号、種類）。 */
@Composable
private fun CompareTag(label: String, item: HistoryItem, modifier: Modifier = Modifier) {
    Text(
        "$label  #${item.jobId} · ${item.tileLabel}",
        style = MaterialTheme.typography.labelMedium,
        fontWeight = FontWeight.Bold,
        color = Color.White,
        modifier = modifier.clip(AppShape).background(Color.Black.copy(alpha = 0.6f)).padding(horizontal = 8.dp, vertical = 4.dp),
    )
}
