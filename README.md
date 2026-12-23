# dragonspeedXL

Snapdragon 端末の NPU（Hexagon HTP v81）と GPU（Adreno）だけで、**完全オフライン**で SDXL 画像を生成できる Android アプリです。  
Base 2 step ＋ Hires 4 step（LCM）の構成で高速に動作します。

- **対応端末**: Snapdragon 8 Elite Gen 5（SM8850 / arm64-v8a、Android 12 以降）  
  ※ 非対応の端末では初回起動時に警告が出ます（その起動中だけ続けることも可能）
- **モデル**: [`realryo1/dragonspeedxl-models`](https://huggingface.co/realryo1/dragonspeedxl-models)（約 7.6GB / CC BY-NC-SA 4.0）
- **変換スクリプト**: [`realryo1/dragonspeedxl-convert`](https://huggingface.co/realryo1/dragonspeedxl-convert)

## 生成速度（実測）

Snapdragon 8 Elite Gen 5（SM8850）での CLI 実測値です（Base 2 step ＋ Hires 4 step、2 枚目以降）。

| 向き・サイズ | 条件 | 時間 |
|---|---|---:|
| 縦（720×1280 → 1080×1920） | LoRA なし | 約 7.9 秒 |
| 縦（720×1280 → 1080×1920） | LoRA あり | 約 10 秒 |
| 横（1280×720 → 1920×1080） | LoRA なし | 約 12.5 秒 |

※ 初回はモデル読み込みが加わります（縦 12.1 秒 / 横 13.9 秒）。メモリ節約モード（既定オン）で向きを切り替えると約 2 秒の読み直しが入ります。

## はじめに

1. **Release** から最新の `app-release.apk` を入れて起動します。
2. 初回はモデル（約 7.6GB）のダウンロード画面が出ます。  
   アプリを閉じてもバックグラウンドで続き、途中で止めても次回は続きから再開します。
3. 完了したら **「ロード」** を押すと生成を始められます。

## 主な機能

- **画像生成**: 縦（720×1280 → 1080×1920）・横の両対応。生成中のリアルタイムプレビュー、速度優先モード（TAESD 出力）。
- **領域の細部リファイン**: 生成した画像の一部を範囲指定して描き直せます。
- **LoRA**: Civitai の URL やローカルファイルから端末内で取り込み・複数合成できます。
- **履歴・比較**: 生成画像は端末に保存され、2 枚を並べて比較できます。設定から zip での書き出し／読み込み（重複は上書きせずスキップ）にも対応しています。
- **保存**: 生成情報（プロンプト・seed など）入りの PNG として `Pictures/dragonspeedXL` に保存できます。
- **プライバシー**: パスワード／生体認証によるアプリロック（ロック中はタスク一覧を非表示）。

<details>
<summary>開発者・ビルド向け情報</summary>

### ビルド準備

QNN（Qualcomm AI Runtime）SDK 由来のファイルはリポジトリに含まれません。入手した SDK から以下を配置してください。

- **ヘッダー**: `third_party/qnn/include/`
- **ランタイム**（`app/src/main/jniLibs/arm64-v8a/`）:
  - `libQnnHtp.so`、`libQnnHtpV81Stub.so`、`libQnnSystem.so`、`libQnnGpu.so`（`lib/aarch64-android/`）
  - `libQnnHtpV81Skel.so`（`lib/hexagon-v81/unsigned/`）

使用バージョン: NDK `30.0.16248370` / CMake `4.1.2` / Gradle `8.9` / AGP `8.5.2` / JDK `17`

```sh
./gradlew assembleDebug        # APK ビルド（Windows は gradlew.bat）
./gradlew :app:installDebug    # USB 接続端末へインストール
./gradlew :app:installDltest   # 別アプリ（.dltest）としてインストール
```

> `AndroidManifest.xml` の `uses-native-library`（`libcdsprpc.so`、`libadsprpc.so`、`libOpenCL.so`）は QNN 初期化に必須です。

### CI（GitHub Actions）

`Actions` → `build-apk`（`workflow_dispatch`、入力なし）を手動実行すると、既存の `v<番号>` タグの最大 + 1 で署名済み `app-release.apk` を Pre-release として公開します。

必要な secrets: `DEPS_TOKEN`（非公開 `realryo1/dragonspeedxl-qnn-deps` 読み取り用）、`KEYSTORE_BASE64`、`KEYSTORE_PASSWORD`、`KEY_ALIAS`、`KEY_PASSWORD`

### 主な構成

- `app/src/main/java/com/dragonspeedxl/app/` — Kotlin / Jetpack Compose（Material 3）
  - `ui/`（画面・比較ビュー・領域リファイン）、`download/`（モデル取得・通知）、`data/`（履歴・PNG 情報）、`lora/`（変換・合成）、`engine/` / `prompt/` / `security/`
- `app/src/main/cpp/` — C++ エンジン（QNN / JNI、LoRA 合成の NEON 高速化）
- `app/src/main/assets/model_manifest.json` — モデル一覧と sha256

</details>

## ライセンス

ソースコードのライセンスは未定です。モデルおよび QNN SDK は、それぞれの利用条件に従ってください。
