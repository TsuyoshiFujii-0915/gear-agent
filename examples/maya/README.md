# Project Maya を Gear から使う

対象は Project Maya v1.1.56（`22fc101f2c109b7e7174c975ff3c2d8e9ce0a867`）です。公開版の Responses プロトコル層で生成した fixture を使い、Gear の JSON・SSE 通信をローカル HTTP で検証しました。実モデルによる回答品質、ツール選択の正確さ、Jev の効果、生成速度は未検証です。[対象版の Responses 仕様](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/docs/RESPONSES.md)

## 接続設定

[local.toml](local.toml) をコピーし、接続先に合わせて編集してください。例では `file_read` を有効にしています。

| 項目 | 設定方法 |
| --- | --- |
| `model.url` | 末尾の `/v1/responses` まで含む完全 URL。reverse proxy 経由ではパスの接頭辞も含めます。 |
| `model.model` | Maya にロードしたモデルの ID。診断で要求した ID、広告された ID、実ロード状態を確認します。 |
| `model.api_key_env` | サーバーに設定したキーを保持する環境変数名。例では `MAYA_API_KEY` を使います。認証なしのサーバーには空文字を指定します。 |
| `model.stream` | `true` で SSE、`false` で一括 JSON。どちらも同じ URL を使います。 |
| `model.reasoning_effort` / `model.max_output_tokens` | 例は `medium` と `512`。Gear は指定値を通常要求と summary にそのまま送り、省略した項目は送信しません。cap には reasoning も含まれます。 |
| `context_budget` | `context_window_tokens` を実ロード時のコンテキスト長に合わせます。自動圧縮で cap を指定する場合は `reserved_tokens >= max_output_tokens` が必要です。予約は Gear の入力予算に使われ、サーバーのロード容量は別に決まります。 |
| `runtime.model_timeout_seconds` / `model_stream_idle_timeout_seconds` | SSE の接続・書込み・接続プール待ちには前者、受信バイト間の無通信時間には後者を使います。JSON の読み取りにも前者が適用されます。 |

数値は設定例です。GLM 用テンプレートでは Maya が `minimal` を思考 off、`medium` を high、`xhigh` を max として解釈します。Gear の effort 設定で扱う値は `none`、`minimal`、`low`、`medium`、`high`、`xhigh` です。MiniMax 固有の `max` と DeepSeek の数値 effort は対象外です。[対象版の effort マッピング](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/serve/frontend.py#L162-L197)

設定例のモデル ID と URL を変更した後、次のコマンドで接続を確認できます。

```bash
uv run gear --config examples/maya/local.toml model check --profile maya
```

この診断はエンドポイントと `/health`、`/v1/models`、`/props` のメタデータを読み取ります。小さな推論も実行する場合だけ `--infer` を追加します。[診断 fixture と出典](../../tests/fixtures/model_check/README.md)

## 応答の読み方

- **本文が届くタイミング**　Maya は strict ツールを含む要求で、生成内容をスキーマ検証まで保留します。ツールを使わない通常回答でも、先に lifecycle と keep-alive だけが届くことがあります。コメントの受信で無通信時間の計測が再開し、最初の生成内容の計測は本文・思考・引数の到着を待ちます。ツールなしの手動 summary では本文が早く届く場合があります。[出力検証](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/serve/response_schema.py)
- **Reasoning と再開**　初期値の `reasoning_replay = "none"` は opaque 表現の再送を無効にします。思考量は effort で設定し、平文の `reasoning_text` は JSONL に保存して履歴で再送します。`encrypted` を明示した場合、同じ Responses エンドポイント・モデルのスコープ内でのみ blob を再利用します。Maya の `maya-r1:` は Base64 符号化で、機密性は保証されません。[Maya の履歴処理](https://github.com/mw00/project-maya/blob/22fc101f2c109b7e7174c975ff3c2d8e9ce0a867/serve/responses.py) · [Gear のスコープ設計](../../docs/decisions/0008-scope-encrypted-reasoning-replay.md)
- **統計**　fixture の表示は `PREFILL Unavailable │ DECODE Unavailable │ CACHE HIT 37.5% (3 tok)` です。分子はその要求の `usage.input_tokens_details.cached_tokens = 3`、分母は `usage.input_tokens = 8`。分母が 0 または欠測なら比率も利用できません。対象版の Responses は timings を返しません。`usage.input_tokens_details.cache_write_tokens` の報告値 0 はリクエストログに残りますが、Maya では固定値です。実測書込み数、サーバー全体の速度、VRAM expert hit、Responses 保存キャッシュとは区別します。[統計のフィールド対応](../../docs/decisions/0036-normalize-responses-statistics.md)

## 検証結果

| 確認した経路 | 結果 |
| --- | --- |
| Gear の全ツール定義 | ファイル・パッチ・shell・glob・grep と Web 各プロバイダーの定義を Maya の strict validator が受理。スキーマ検査で shell や Web API の実行は不要。 |
| JSON / SSE → AgentLoop → JSONL | 単一・複数呼び出し、ファイル書込み、ファイル欠落の tool error 後の継続、平文 reasoning と現在の入力の一意性を確認。 |
| `failed` / `incomplete` / terminal 前 EOF と切断 | 不成功の応答からツール・最終回答・summary checkpoint を採用せず、それ以前に成功した書込みを保持。 |
| 保留中の SSE | idle timeout より長く keep-alive が続いた後、UTF-8 と引数断片を受信して完了後に一度だけ実行。無通信 timeout、HTTP 本文の切断、terminal が欠落した EOF を区別。 |
| 再開・圧縮 | JSONL 再開、summary・選択 checkpoint 後の再開、スコープ変更時の opaque 除去を確認。自動 summary と Jev fallback の effort/cap は共通の生成設定テストで検証。 |
| 診断・ログ・表示 | 版固定のメタデータで読取り診断、要求単位の usage と欠測速度を既存のログ・3項目表示に接続。 |
| 実機・実モデル | 未検証。上の結果は GPU 不要の再現試験によるもの。 |

fixture の生成条件、不正な要求と応答の責任境界、再現コマンドは [Maya 互換性 fixture](../../tests/fixtures/maya/README.md) にあります。


実モデルで同じ履歴から提案・編集・再開を評価する手順と、各配置の実施状況を公開しています。[実験手順](evaluation.md) · [結果表](evaluation-results.md)
