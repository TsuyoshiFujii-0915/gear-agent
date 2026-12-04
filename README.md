# Gear Agent

Gear Agent は、Responses API 互換エンドポイントを使う最小構成の学習用コーディングエージェントです。
Codex の中核動作を理解しやすい Python コードとして表現することを目的にしています。

現在の実装は、対話型 TUI、非対話の単一タスク実行、モデル呼び出し、ツール実行、JSONL 形式のセッション保存、手動・自動の履歴コンパクションを備えています。

## 特徴

- モデル通信とツール実行は Python 標準ライブラリ中心の小さな実装
- Textual による対話型 TUI
- `uv` によるプロジェクト実行
- `gear` コマンドによる起動
- Responses API 互換の JSON / SSE HTTP POST
- OpenAI と LM Studio などの互換エンドポイントを設定で切り替え
- 関数ツール呼び出しを含むエージェントループ
- ファイル読み取り、ファイル書き込み、シェル実行、パッチ適用ツール
- Tavily / treg（TinyFish direct）/ DeepSeek / Firecrawl / Exa を独立に選べる Web 検索、Web ページ本文取得ツール。検索のみ RustXNG managed / external にも対応
- JSONL によるセッションイベント保存

## 必要なもの

- Python 3.11 以上
- uv
- Docker
- Responses API 互換エンドポイント

Docker は `shell` ツールで使います。

## セットアップ

依存関係を同期します。

```bash
uv sync
```

プロジェクトスコープの設定ファイルを作成します。

```bash
uv run gear init
```

ユーザースコープの設定ファイルを作成する場合は次を使います。

```bash
uv run gear init --scope user
```

## 設定

Strata の Qwen モデルを使う場合は、ローカル・Docker・SSH の構成別に接続先と検証手順を選べます。[Strata の導入と疎通確認](examples/strata/README.md)

Project Maya v1.1.56 の Responses 接続、strict ツール使用時の表示、GPU 不要の検証結果は [Maya の設定例と互換性](examples/maya/README.md) を参照してください。

設定ファイルは、カレントディレクトリから親ディレクトリへ向かって
プロジェクトスコープの `.gear/config.toml` を探索し、最初に見つかったものを読み込みます。
見つからない場合はユーザースコープの `~/.gear/config.toml` を読み込みます。

LM Studio など、API キーなしのローカル互換エンドポイントを使う例です。

```toml
[model]
url = "http://localhost:1234/v1/responses"
model = "local-model-id"
api_key_env = ""
reasoning_replay = "none"
stream = false

[tool]
shell_tool = true
file_read = true
file_write = true
apply_patch = true
glob = true
grep = true
web_search = false
web_fetch = false

[web_search]
api_key_env = "TAVILY_API_KEY"
search_depth = "basic"
max_results = 5
timeout_seconds = 20
include_answer = true
include_raw_content = false

[web_fetch]
api_key_env = "TAVILY_API_KEY"
extract_depth = "basic"
content_format = "markdown"
timeout_seconds = 20
include_images = false
include_favicon = true
max_content_chars = 20000

[runtime]
workdir = "."
session_dir = ".gear/sessions"
network = "disabled"
max_iterations = 8
model_timeout_seconds = 120
model_stream_idle_timeout_seconds = 60
```

OpenAI の Responses API を使う例です。`model` は利用可能なモデル ID に置き換えてください。

```toml
[model]
url = "https://api.openai.com/v1/responses"
model = "gpt-5.5"
api_key_env = "OPENAI_API_KEY"
reasoning_replay = "encrypted"
stream = true

[tool]
shell_tool = true
file_read = true
file_write = true
apply_patch = true
glob = true
grep = true
web_search = false
web_fetch = false

[web_search]
api_key_env = "TAVILY_API_KEY"
search_depth = "basic"
max_results = 5
timeout_seconds = 20
include_answer = true
include_raw_content = false

[web_fetch]
api_key_env = "TAVILY_API_KEY"
extract_depth = "basic"
content_format = "markdown"
timeout_seconds = 20
include_images = false
include_favicon = true
max_content_chars = 20000

[runtime]
workdir = "."
session_dir = ".gear/sessions"
network = "disabled"
max_iterations = 8
model_timeout_seconds = 120
model_stream_idle_timeout_seconds = 60
```

`api_key_env` が空文字の場合、認証ヘッダーは送信しません。
環境変数名が指定されているのに値が存在しない場合は、設定エラーとして起動時に失敗します。

`stream = true` は Responses API のtyped SSE eventsを逐次受信し、モデル層で完成済みの
Responses objectへ組み立ててからAgentLoopへ返します。`false` は従来のJSON responseを
使用します。既存設定との互換性のため、`stream` 欠落時は `false` です。
streamingを有効にする場合、`runtime.model_stream_idle_timeout_seconds` は必須です。
これはstream bytesを受信しない最大秒数で、接続・書き込み等に使う
`model_timeout_seconds` とは独立しています。途中切断、idle timeout、terminal errorから
non-stream requestへの自動再送は行いません。

OpenAI、Bearer token認証を受け付けるAzure OpenAI、LM Studio等で同じResponses SSE
event schemaが提供される場合はprovider固有分岐なしで処理します。未知の追加eventは無視しますが、`response.failed`、
`response.incomplete`、`error`、成功terminal前のEOFは明示的なエラーになります。

JSON / SSEとも、成功として利用する前に終了状態とerror情報を検証します。
`incomplete` は `response_incomplete`、`failed` または非nullの `error` は
`response_failed` として拒否します。`cancelled` / `queued` / `in_progress`、不明・不正型の
status、成功状態と矛盾する `incomplete_details` も拒否します。途中の文章を最終回答として
保存したり、不成功応答のツール呼び出しを実行したり、不完全な要約をcheckpointへ保存したり
しません。未完了応答は空回答向けの再試行にも進みません。
既存互換サーバー向けにJSONのstatus省略は維持しますが、`completed` を補いません。
SSEは引き続き明示的な `response.completed` と `status = "completed"` が必要です。
終了失敗の例外には固定メッセージと許可済みのcode/reasonのみを含め、providerの生のerror本文は含めません。

`reasoning_replay` は `none` または `encrypted` を指定します。
`none` は opaque な reasoning state を要求・再送しません。モデルのthinking停止や
平文 `reasoning_text` の除去を意味しません。`encrypted` は Responses リクエストへ
`include = ["reasoning.encrypted_content"]` 相当の指定を加え、opaqueなreasoning stateを
手動履歴で再送します。既存の設定との互換性のため、設定欠落時は `none` として
読み込みます。明示した未対応値は設定ロード時に失敗します。

`reasoning_effort` と `max_output_tokens` は任意の生成設定です。たとえば既存の
`[model]` に次を追加できます。値は設定例であり、Gearの新しいデフォルトではありません。

```toml
reasoning_effort = "medium"
max_output_tokens = 8192
```

`reasoning_effort` は `none / minimal / low / medium / high / xhigh` のいずれかを
指定します。指定時だけ Responses の `"reasoning": {"effort": "medium"}` の形で送り、
サーバーやモデルがすべての値を受け付けるとは保証しません。値の置換やモデル名からの
推定は行いません。`reasoning_replay` とは独立した設定で、replayの `none` はthinking停止を
意味しません。effortは推論量の指定であり、ハードなトークン上限・処理時間保証ではなく、
Gearの接続・stream idle timeoutも変更しません。

`max_output_tokens` は正の整数を指定し、同名のResponsesフィールドへ送ります。
bool・文字列・小数・0・負数は設定エラーです。上限には出力に加えて推論トークンも含まれます。
Strata固有の0/-1による無制限指定は使用できません。両設定とも省略時は `None` として扱い、
対応フィールドを送信しません。nullや空のreasoningオブジェクトも追加しません。
省略は生成量0を意味せず、サーバー既定値やモデル容量も推測しません。

JSON・SSE、通常回答・手動 `/compact`・自動要約・Jevの明示的なsummary fallbackは、
同じmodel設定を継承します。短い共通上限では要約も `incomplete` になり得ます。
その場合はcheckpointを保存せずエラーにし、fallbackも成功扱いにしません。
要約だけ上限を増大・解除したり、effortを変更したりする処理はありません。
これらの設定を送った要求がHTTP 400になった場合は、設定を確認・変更するための
安全な診断を返します。設定の除去・別値への変更による再試行やChat APIへの切り替えは行いません。
APIの詳細は [Responsesの推論トークンと出力上限](https://developers.openai.com/api/docs/guides/reasoning#controlling-costs)
を参照してください。

opaqueなstateは、protocol、credential を除いた設定 endpoint URL の SHA-256
identity、model ID が保存時と現在で完全一致する場合にだけ再利用されます。endpoint
または model を変更した場合や、scope
metadata を持たない旧JSONLセッションでは `encrypted_content` のみをモデル入力から除去し、
平文reasoning content / summary、メッセージ、ツール履歴は維持します。保存済みJSONL自体は変更しません。
scope検証の対象はopaqueフィールドであり、平文reasoningのモデル間互換性まで保証しません。
query はendpoint identityに含めますが、設定した API key を含むquery componentは
固定表現に置き換えてから計算します。そのため、Azure Responses API の `api-version`
のようなqueryは利用でき、credential の派生値はscope metadataに残りません。userinfoと
fragment を含むendpoint URLは、`encrypted` の場合は設定エラーとして拒否します。
この設定は OpenAI Responses API の
[`reasoning.encrypted_content`](https://developers.openai.com/api/reference/cli/resources/responses/methods/create)
に対応しています。

Strataでは専用adapterを追加せず、同じResponses経路を使用します。初期設定は次のように
`reasoning_replay = "none"` を基本とします。URLとmodel IDは稼働中の環境に合わせてください。

```toml
[model]
url = "http://localhost:8080/v1/responses"
model = "<served-model-id>"
api_key_env = ""
reasoning_replay = "none"
stream = false
```

確認範囲は [Strata v0.2.7のQwen系Responses実装](https://github.com/Niko1221/Strata/blob/v0.2.7/serve/responses.py)
と[公開仕様](https://github.com/Niko1221/Strata/blob/v0.2.7/docs/DETAILS.md#the-responses-api-and-codex-cli)
に基づく合成プロトコルfixtureです。GPU・実モデル・実APIキーによる接続検証ではなく、
他のエンジンやモデルファミリーの動作保証でもありません。テストはJSON/SSE、平文reasoningを
含む同一モデルでのツール往復・resume、scope付きopaque再送を対象にしています。
このStrata実装の `encrypted_content` はBase64表現で、暗号化や機密性を保証しません。
平文とopaqueの両方が返れば、`encrypted` 時の履歴には両方を保持し、両方をサイズ見積もりに含めます。
Gear側でBase64を復号したり、reasoningを最終回答に変換したりしません。
モデルや接続先を変更して検証する場合は新規セッションを基本にしてください。
Gearの `type = "function", name = "web_search"` はGear側で実行する通常のツールであり、
Strataが対応しないprovider-hostedな `type = "web_search"` とは別です。

`[tool]` はモデルへ公開するツールを明示的に制御します。すべてのキーは必須の真偽値です。
未定義のキー、欠けているキー、真偽値以外の値は設定エラーとして起動時に失敗します。

`web_search` と `web_fetch` は独立した `provider` を選択します。
主モデルの設定からは独立しています。現在実装されているプロバイダは両方とも
`tavily`、`treg`、`deepseek`、`firecrawl`、`exa` です。`web_search` は検索専用の
`rustxng`（native managed / external 接続）も選択できます。これら以外の provider は設定エラーになります。

```toml
[tool]
shell_tool = true
file_read = true
file_write = true
apply_patch = true
glob = true
grep = true
web_search = true
web_fetch = true

[web_search]
provider = "tavily"
api_key_env = "TAVILY_SEARCH_KEY"
max_results = 5
timeout_seconds = 20

[web_search.tavily]
search_depth = "basic"
include_answer = true
include_raw_content = false

[web_fetch]
provider = "tavily"
api_key_env = "TAVILY_FETCH_KEY"
timeout_seconds = 20
max_content_chars = 20000

[web_fetch.tavily]
extract_depth = "basic"
content_format = "markdown"
include_images = false
include_favicon = true
```

`api_key_env` は環境変数名です。上の例では `TAVILY_SEARCH_KEY` と
`TAVILY_FETCH_KEY` にキーを設定します。同じ `TAVILY_API_KEY` を両方で指定しても
構いません。APIキーの設定ファイルへの直書きはサポートしません。
有効な機能の設定とキーだけを要求し、無効な機能は通信しません。
`gear init` が生成する設定では、従来どおり両機能とも無効です。

既存のフラットな `[web_search]` / `[web_fetch]` 設定は変更せずに利用できます。
`provider` の省略は互換規則として `tavily` を意味します。新形式へ移行する場合は、
Tavily 固有項目をすべて各 `.tavily` テーブルへ移してください。
旧形式の固有項目と新テーブルの混在は、値が同じでも設定エラーです。
未知のprovider・キー、欠落した必須項目、不正な型・値域を明示的に拒否します。
暗黙のプロバイダ切替・再試行・fallbackはありません。

Tavily 検索の `max_results` は従来どおり 1〜20、`timeout_seconds` は1以上の整数です。
`search_depth` は `basic` / `advanced` / `fast` / `ultra-fast` を指定します。
取得の `timeout_seconds` は Tavily Extract の上限に合わせて 1〜60、
`max_content_chars` は1以上の整数です。`extract_depth` は `basic` / `advanced`、
`content_format` は `markdown` / `text` を指定します。上限を超えた設定を丸めません。
API仕様は [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search) と
[Tavily Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract) を参照してください。

モデルに公開する引数は `web_search(query)` / `web_fetch(url)` のままです。
検索の `content` はスニペット、`answer` は生成された回答、`raw_content` は抽出本文です。
取得の `content` はページ本文であり、生成された要約を本文として扱いません。
本文は外部データとしてツール結果に保存され、system/developer指示へ昇格しません。
取得結果の `requested_url` は元の入力、`url` はプロバイダが報告したURLです。
Tavily / Exa の応答から最終リダイレクト先を確定できないため、`final_url` は `null` です。
未報告の title / score / usage は `null` または欠落で表し、検索0件は正常な空配列です。
空本文・部分失敗・HTTP 200内のerror・不正JSON・本文上限超過はエラーになります。
無断の要約・切り詰めは行いません。RustXNG 検索の部分失敗と明示的な snippet 切り詰めは、
下記の専用契約に従います。

Web通信はホストから、Tavily 選択時は `https://api.tavily.com/search` または `/extract`、
Firecrawl 選択時は `https://api.firecrawl.dev/v2/search` または `/v2/scrape` へ送信します。
その他のプロバイダの送信先は、下記の各設定説明に記載しています。
検索語・取得URLを選択プロバイダへ渡すため、サービス側の料金が発生し得ます。
`runtime.network` はDocker shellのネットワーク制御であり、Webツール通信とは別です。
取得先は公開HTTP/HTTPS URLに限定し、userinfo・ローカルホスト・非公開IP・
非公開IPへ解決されるホストを送信前に拒否します。Gearから取得対象サイトへ任意の
ヘッダーやCookieを送る機能はありません。上流APIへの認証付きリクエストはredirectを
追跡しません。実際の取得はプロバイダが行うため、上流側のDNS再解決・redirect先の
アクセス制御はプロバイダにも依存します。

応答は最大8 MiBまで受信します。identity encodingを要求し、圧縮応答は明示的に拒否して
展開によるメモリ増加を防ぎます。エラーには生の上流本文や認証ヘッダーを含めません。
既存フィールドに加えて `provider` と `provider_metadata.<provider>.usage` を保存します。
usageは `{"unit": "credits", "value": 1}` のような配列で、未報告時は空配列です。
Tavily の `credits` は従来のフィールドにも残します。scoreはprovider固有の値であり、
共通確率として比較しません。credits / USD / tokensを合算・推定しません。
Exa の報告された USD 推定費用には `kind = "estimate"` を付け、実請求の usage と区別します。
headlessのrun metadataには有効providerを、trace/metricsには呼出しごとのprovider・
報告usageの単位・処理時間・成否を記録します。観測メトリクスにはqueryやページ本文を
コピーしません。APIキーはrepr・診断・run metadata・成果物から除外／秘匿します。
JSONL・Jev・要約・再開は既存のツール結果契約を利用します。

設計判断は [ADR 0023](docs/decisions/0023-select-web-providers-independently.md) と
[ADR 0024](docs/decisions/0024-bound-web-provider-http-and-url-inputs.md) に記録しています。
認証付きlive検証は、各プロバイダの実装Issueで別途実施します。

### RustXNG managed（Mac / Linux・検索のみ）

ローカル利用の推奨構成です。**配置済みのネイティブ実行ファイル**を絶対パスで指定します。
初回は `gear rustxng setup --binary /absolute/path/to/rustxng` で信頼する実行ファイルを登録し、
出力された設定例を使います。公式取得用の固定版は v0.26.0 です。2026-12-04 時点では
公式 release API が HTTP 404 を返すため、新規ダウンロードは利用できません。
起動後の診断は `gear --config gear.toml rustxng check` で実行できます。
既存の `[tool]` で `web_search = true` にします。
[ネイティブ導入・診断・環境別検証結果](docs/rustxng-setup.md)

```toml
[web_search]
provider = "rustxng"
max_results = 5
timeout_seconds = 20

[web_search.rustxng]
mode = "managed"
binary_path = "/absolute/path/to/rustxng"
startup_timeout_seconds = 30
idle_timeout_seconds = 600
# settings_path = "/absolute/path/to/rustxng-settings.toml"
# port = 29483
```

- `binary_path` は必須の絶対パスです。登録済みインストール先も指定できます。
  `settings_path` は任意の絶対パスで、最大1 MiBのTOMLを起動時に非公開領域へsnapshotします。
  TOML内部から参照するファイルも絶対パスにし、稼働中に変更しないでください。
- `startup_timeout_seconds` は1–300の整数、既定30秒です。lock待ち・起動・所有確認を
  単調時計の期限で制限します。準備失敗はタスク開始前に英語のエラーとして通知します。
- `idle_timeout_seconds` は非負の64-bit整数、既定600秒です。`0` は自動終了を無効化します。
  それ以外は `2 * timeout_seconds + 1` 以上が必要です。HTTPXのtimeoutは各通信段階の
  待ち時間なので、長時間動作する独自engineには十分長いidle値か明示的な0を選んでください。
  進行中要求のdrainはRustXNG自身のgraceful shutdownが担当します。
- `port` 省略時はOSから空きloopback portを取得します。自動選択のbind競合のみ最大3候補で
  試行します。明示port（1–65535）が使用中ならエラーにし、既存サービスは停止しません。
  `127.0.0.1` のbindとportをargv / `SEARXNG_BIND_ADDRESS` / `SEARXNG_PORT`へ明示するため、
  v0.26.0と後続版の既定portやCLI設定の差に依存しません。URLはConfigへ書き戻しません。

TUIの新規・resumeおよびheadlessの実行開始時に準備し、各検索の直前にも同じmanagerで
確認します。設定読取・provider生成・help・init・無効なresume・モデル接続診断では起動せず、
無効なタスク入力や既存run出力先も先に拒否します。準備では `/healthz` と `/config` のみを
確認し、試験検索や有料engine呼出しはしません。health成功は検索品質や上流の成功を保証しません。

同じユーザー・実行ファイルの内容・設定snapshot・有効環境・idle/port設定で共有します。
設定や実行ファイルの内容が変われば別identityとなり、既存プロセスをreloadしません。
**Gear終了やCtrl+Cでは共有サーバーを停止しません。** 最後のHTTP利用からnativeの
`RUSTXNG_IDLE_TIMEOUT`で終了し、次の起動/検索で排他制御下に復帰します。
定期health pollingは行いません。sleep復帰後も次の実利用で確認します。

stateは `$XDG_STATE_HOME/gear/rustxng`、未指定なら `$HOME/.local/state/gear/rustxng` です。
ディレクトリ0700・ファイル0600を検証し、atomicなstate、設定snapshot、秘密を含む環境比較情報、
診断用PID、URL、版、ログ場所を保存します。PIDやHTTPブランドだけで共有・停止を決めず、
子プロセスを所有する切り離されたsupervisorとの認証済み応答、OSのlifetime lock、
psutilによる当該子プロセスのlisten socket所有情報で確認します。
Gearが起動途中に終了してもsupervisorが準備を完了します。supervisorだけが強制終了され、
nativeが生存する場合は重複起動せず明示エラーにします。nativeのidle終了を待つか、idle=0なら
利用者が非公開stateを調査してください。壊れたstateも黙って上書きしません。

各identityの `run/server.log` と `run/server.log.1` は合計最大2 MiBで、再起動をまたいでも
増殖しません。query等を含み得るため全文を会話やIssueに貼らないでください。
異なる設定の古いidentityは自動削除しません。不要なら非稼働を確認してから除去できます。
ログや起動詳細を性能表示の3項目へ追加しません。

nativeへ引き継ぐ環境は `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY`（小文字形も対応）、
`SSL_CERT_FILE` / `SSL_CERT_DIR`（絶対パス・内容も共有判定）、`RUST_LOG`、`RUSTXNG_PROFILE`、
`SEARXNG_SECRET` / `SEARXNG_BASE_URL` / `SEARXNG_DEBUG` / `SEARXNG_ENABLE_METRICS` だけです。
その他のengine認証は明示TOMLに記述します。HOMEとcwdは管理領域、PATHはOS標準値です。
プロジェクト内のbinary/settingsやモデルの認証環境を自動探索・引継ぎしません。
managedは `base_url` とreverse proxy用 `api_key_env` を受け付けません。

検索前の確認後にnativeが終了する競合では、**HTTP送信前と判定できるConnectError /
ConnectTimeoutだけ**準備し直して1回再試行します。read/write失敗・一部応答・送信済み不明・
HTTP 429・CAPTCHA・上流障害・空結果では再検索/再起動しません。実行中の準備失敗はrecoverableな
既存tool errorとして返し、別providerへ切り替えません。

MacのApple Silicon / IntelでもLinuxでも、実行環境に合うバイナリが必要です。
Dev Container内はLinuxとして扱い、Linux binaryかホストへのexternalを使用してください。
Windows・Docker・別ホスト・既存の管理外RustXNGには下記externalを使います。
実行権限・形式/architecture・設定・port・readiness失敗を安全な分類で通知します。
OSが実行を拒否しても保護を無効化しません。内容digest一致はmacOSの署名/公証を意味しません。

### RustXNG external（検索のみ）

起動済みの RustXNG を `web_search` の provider として利用できます。native / Docker /
リモートのいずれも同じ接続設定です。Gear はサーバーの探索・起動・停止・更新、Docker 操作、
設定変更を行いません。明示セットアップは #52 の対象です。

既存設定の `[tool]` で `web_search = true` にし、`[web_search]` を次に置き換えます。
`web_fetch` は別に選択でき、RustXNG による本文取得は実装していません。

```toml
[web_search]
provider = "rustxng"
max_results = 5
timeout_seconds = 20
# Optional: only for a reverse proxy requiring Bearer authentication.
# api_key_env = "RUSTXNG_TOKEN"

[web_search.rustxng]
mode = "external"
base_url = "http://127.0.0.1:29483"
```

`mode` / `base_url` / `max_results` / `timeout_seconds` は必須です。この接続構成では `mode = "external"` を指定し、
件数は 1–200、タイムアウトは 1–300 秒です。タイムアウトは既存 HTTP provider と同じく
HTTPX の接続・読み込み・書き込み・接続プール待ちに適用します。
engine / language / safesearch 等は初版では設定として公開せず、未知の項目はエラーにします。
query の検索構文は RustXNG に渡すため、Gear は engine のアクセス制御を保証しません。

キーレスなら `api_key_env` を省略してください。Authorization ヘッダーを送信しません。
指定した場合は環境変数に空白・制御文字を含まない非空 ASCII トークンが必要です。
他 provider の必須キー条件は変わりません。API 接続先は利用者が固定し、HTTP(S) の
localhost / LAN も許可します。userinfo・query string・fragment を含む URL は拒否します。
秘密を path に埋め込まず、認証は環境変数を利用してください。
`https://search.example.com/rustxng/` のような reverse proxy の path prefix を保持します。
接続先とトークンはモデル用 schema、run description、エラー診断へ出力しません。

通常の要求は `<base_url>/search` への **form POST**
（`application/x-www-form-urlencoded`）で、次の4項目だけを送信します。

- `q`: query。日本語・`&`・`+`・改行を form encoding で保持します。
- `format=json`
- `max_results`: 設定件数
- `include_raw_content=0`

`full=1`、`/research`、MCP、URL による本文取得は使いません。上流から `raw_content`、
回答、スコア、巨大な内部 metadata が返ってもモデルへ転送しません。
キーレスでも **query は RustXNG とその上流検索エンジンへ送信されます**。
`runtime.network` は shell sandbox の設定であり、この通信を制御しません。
`[tool].web_search = false` なら設定の読み残しがあっても接続せず、キー・実行ファイル・Docker は不要です。

結果順を維持し、`query` / `results[].url` / nullable `title` / snippet の `content` へ正規化します。
snippet は全文や検証済み回答ではありません。URL は 2048 文字以内の公開 HTTP(S) URL を
構文検査し、不正な scheme・userinfo・制御文字・不正 port などは応答エラーにします。
URL 自体を切り詰めることはなく、検索結果への DNS 問い合わせも行いません。
既存 `web_fetch` の private address / DNS 検査は維持します。

モデル向け title は500文字、snippet は4000文字までです。制御文字（改行・タブ以外）を除き、
HTML 記号をエスケープした後に上限を適用します。query は JSON の ASCII エスケープ表現で
16 KiB 以内、結果全体は provider / usage を含め `json.dumps(..., ensure_ascii=True)` で
64 KiB 以内です。全体上限では末尾の結果から除去します。
`provider_metadata.rustxng.truncated` は件数・title・snippet・metadata のいずれかを
切り詰めた場合に `true` になります。engine 表示名は括弧・日本語などの Unicode を受け付け、
制御文字を除去して HTML 記号をエスケープします。エスケープ後に64文字を超える名前、
または制御文字除去後に表示内容が残らない名前は一覧から省略し、障害情報では `engine = null` にします。
名前の省略・制御文字除去も `truncated = true` で示し、検索結果と `degraded`・障害分類は保持します。
engine 一覧と障害一覧は各32件までです。文字列以外・空白だけの名前は不正応答として拒否します。

`provider_metadata.rustxng.degraded` はエンジン障害を伴う検索で `true` になり、
`unresponsive_engines` に engine 名・固定分類の reason・suspended を記録します。
任意の上流エラー文は転送しません。正常な0件は空の `results`、0件かつ障害ありは
`rustxng_search_unavailable` です。返却情報だけで全エンジン失敗とは断定しません。
Timeout / CAPTCHA / rate limit 等は上流エンジンの状態として扱い、サーバー停止とは同一視しません。
usage が未報告のため `usage = []` となり、実測ゼロ課金を生成しません。

HTTP 応答は既存の **8 MiB** 制限を、Content-Length とストリーム読み込みの両方で検査します。
redirect・他 provider への fallback は行いません。externalはretryも行いません。managedの
未送信接続失敗だけは上記の1回再試行に従います。TLS 検証は有効です。
3xx / 401 / 403 / 429 / 5xx、HTML、壊れた JSON、不正な型、過大応答は構造化 tool error になります。
認証・接続先・query・上流レスポンス本文を例外文にコピーしません。

契約の確認基準は [RustXNG v0.26.0 handlers](https://github.com/sahenjp/RustXNG/blob/v0.26.0/src/web/handlers.rs)
と [JSON serializer](https://github.com/sahenjp/RustXNG/blob/v0.26.0/src/web/feeds.rs) です。
公開 v0.26.0 の既定ポートは8888ですが、後続 commit
`188f778e0acf460dbdf5010413f3f0aac6877d14` の
[導入手順](https://github.com/sahenjp/RustXNG/blob/188f778e0acf460dbdf5010413f3f0aac6877d14/docs/AGENT-SETUP.md)
は29483を使用します。上の設定例のポートを推測で流用せず、運用者が `rustxng --version`、
起動設定、必要なら対象サーバーの `/config` の `version` を確認し、実際の接続先を設定してください。
externalではGearは確認のための自動 probe も行いません。
[監査文書](https://github.com/sahenjp/RustXNG/blob/188f778e0acf460dbdf5010413f3f0aac6877d14/docs/AUDIT-2026-11-02.md)
は旧 commit の調査であり、稼働版の修正済み保証として扱いません。
通常テストはローカル fixture による契約検証です。実バイナリと Docker を使った結果は
[検証表](docs/rustxng-setup.md#検証記録)に記載しています。

### Exa Search / Contents

`[web_search]` と `[web_fetch]` の `provider` は独立に選択できます。
未指定は既存設定との互換性のため Tavily です。`provider = "tavily"` の明示も可能です。
検索だけ Exa、取得だけ Tavily、またはその逆でも、主モデルの設定を変更する必要はありません。
`gear init` は従来どおり Web ツールを無効にします。

[Exa Dashboard](https://dashboard.exa.ai/) で取得した API キーを、`api_key_env` に指定する
環境変数（例: `EXA_API_KEY`）へ設定してください。キーを TOML、チャット、Issue、PR に
貼り付けないでください。主モデルのキーとは別に解決し、無効な機能のキーは要求しません。

既存の `[tool]` で `web_search = true` / `web_fetch = true` を指定し、対応する設定テーブルを
以下へ置き換えます。Tavily 専用項目を残したり、同じテーブルを重複させたりしないでください。

```toml
[web_search]
provider = "exa"
api_key_env = "EXA_API_KEY"
max_results = 5
timeout_seconds = 20
max_content_chars = 20000
max_response_bytes = 1000000

[web_search.exa]
search_type = "auto"
content = "highlights"
include_domains = []
exclude_domains = []

[web_fetch]
provider = "exa"
api_key_env = "EXA_API_KEY"
timeout_seconds = 20
max_content_chars = 20000
max_response_bytes = 1000000

[web_fetch.exa]
livecrawl_timeout_ms = 10000
# Optional: omit to use Exa's default cache policy.
max_age_hours = 24
```

Exa 固有項目は `.exa` サブテーブルに置きます。検索の `search_type` と `content` の省略時は
それぞれ `auto` と `highlights` です。初版の検索 type は `auto` のみ対応し、件数は 1〜100 件です。
2026-10-29 に確認した仕様では `fast` / `instant` は legacy 扱いです。本実装ではこれらを含む
未対応 type を設定エラーにし、別 type へ置換しません。詳細は [Search 仕様](https://exa.ai/docs/reference/search) を参照してください。

`content = "highlights"` は短い抜粋を要求します。`content = "text"` は
`contents.text.maxCharacters` に `max_content_chars` を指定して本文を要求します。
結果の `content` は抜粋、`raw_content` は本文で、未報告は `null` です。
`provider_metadata.exa` 内の `highlights` と生成 `summary` も別々に保持し、本文として扱いません。
抜粋や title の欠落、検索 0 件は正常です。受信後の無断の切り詰めや再要約は行いません。

`include_domains` / `exclude_domains` は明示的な配列で、空配列は絞り込みなしです。
ホスト名、`*.example.com`、`example.com/docs` 形式を各 1200 件まで指定できます。
query はそのまま送信し、他社と同じ `site:` 演算子互換性は保証しません。
日付フィルター、deep 系、生成 Answer、サイト全体の subpages 自動取得は公開していません。

Contents は検索を前提とせず、単一 URL と `text: true` を送信します。結果は Exa が抽出した
テキストであり、HTML や Markdown への変換はしません。`requested_url`、返却された `url`、
provider の `id` を区別し、URL 単位の失敗、対応不明、本文欠落・空白・上限超過をエラーにします。
返却形式と鮮度の詳細は [Contents 仕様](https://exa.ai/docs/reference/get-contents) を参照してください。

| `max_age_hours` | 意味 |
| --- | --- |
| 省略 | Exa の既定: キャッシュがあれば利用し、なければ live 取得 |
| `-1` | cache-only |
| `0` | 新規取得を要求 |
| `1`〜`720` | 許容キャッシュ年齢（時間） |

成功は「今この瞬間のページ」を意味しません。`provider_metadata.exa.source` は応答で
報告された値のみを保存し、未報告は `null` です。deprecated な `livecrawl` は送りません。
`livecrawl_timeout_ms` は必須のミリ秒値（1〜90000）で、HTTP の `timeout_seconds` を
ミリ秒換算した値より小さくします。HTTP timeout は接続・読み取り等の待機上限であり、総実行時間ではありません。

件数、検索 type、content 要求は費用に影響し得ます。[料金](https://exa.ai/pricing) と
Dashboard の残高を利用時点で確認してください。応答の `costDollars` は
`provider_metadata.exa.estimated_cost_dollars` に provider 報告の **USD 推定値** として保存します。
実請求、credits、主モデルの tokens とは合算せず、未報告は `null` です。
報告された total がある場合は、共通の `usage` に
`{"unit": "USD", "value": 0.001, "kind": "estimate"}` のような形で記録し、trace/metrics にも渡します。
total が未報告なら空配列とし、内訳の合算や 0 での補完はしません。

通信先は `https://api.exa.ai/search` / `contents` です。ホスト側の通信であり、Docker shell の
`runtime.network` とは独立しています。取得 URL は http/https に限定し、userinfo、localhost、
非公開 IP リテラル等を拒否します。共通の URL 検証で DNS 解決も行い、非公開 IP へ解決される
ホストや解決失敗を送信前に拒否します。実際のページ取得は Exa が行うため、provider 側の
DNS 再解決・redirect 先の検証は Exa にも依存します。
API 認証リクエストの redirect、自動 retry、別 provider への fallback は行いません。
HTTP 応答は `max_response_bytes` 以下に制限し、圧縮応答を拒否して展開時の過大な受信も防ぎます。
本文上限は正の整数、受信上限は 1〜8388608 バイト（共通の 8 MiB 上限以下）が必須です。
重複 JSON キーは曖昧な応答として拒否します。上流の生エラー本文は履歴や主モデルへ渡しません。

実装検証はモック HTTP で実施しました。`EXA_API_KEY` 未設定のため、認証付きの実 API 疎通、
検索品質、実費用は未確認です。Exa は #31 の共通ツール・provider factory・HTTP・URL 検証・観測基盤を利用します。
統合方針は [ADR 0027](docs/decisions/0027-integrate-exa-with-web-provider-foundation.md)、
推定費用の扱いは [ADR 0028](docs/decisions/0028-distinguish-web-cost-estimates-from-usage.md) に記載しています。

### Firecrawl Cloud v2

[Firecrawl](https://www.firecrawl.dev/) でアカウントを作成し、dashboard で API キーを
発行して、有効な credit 枠・残高を用意してください。キーを実行環境の
`FIRECRAWL_API_KEY` に設定します。キーはチャット・Issue・PR・設定ファイルへ貼らないでください。
上の `[tool]` で必要な Web ツールを有効にし、対応する設定テーブルを次の例へ置き換えます。
検索だけ Tavily、取得だけ Firecrawl の組み合わせも利用できます。

```toml
[web_search]
provider = "firecrawl"
api_key_env = "FIRECRAWL_API_KEY"
max_results = 5
timeout_seconds = 20

[web_search.firecrawl]
highlights = false

[web_fetch]
provider = "firecrawl"
api_key_env = "FIRECRAWL_API_KEY"
timeout_seconds = 20
max_content_chars = 20000

[web_fetch.firecrawl]
only_main_content = true
max_age_ms = 172800000
wait_for_ms = 0
proxy = "basic"
store_in_cache = false
```

固有オプションは `.firecrawl` 内にだけ指定でき、省略時は上の値を使います。
Tavily の固有設定を残したまま provider だけ変更すると設定エラーになります。
検索件数は 1〜100、query は最大500文字です。Search は `sources: ["web"]` のみを
指定し、`scrapeOptions` を付けません。必要なページを `web_fetch` で別途取得します。
`highlights = false` なら検索結果の `content` は description/snippet、true なら
クエリに関連する highlights です。各結果の `firecrawl.content_kind` に区別を記録し、
どちらも本文全体とは扱いません。検索だけで全ページの取得費用を追加しません。

両ツールの `timeout_seconds` は 2〜301秒です。API の `timeout` は
`(timeout_seconds - 1) * 1000` ミリ秒とし、HTTP 待機に1秒の余裕を設けます。
HTTPX の待機は各ネットワーク操作のタイムアウトであり、呼出し全体の実時間上限ではありません。
`wait_for_ms` は 0〜60000、かつ API timeout 未満です。
`max_age_ms` は0以上の許容キャッシュ年齢で、既定は2日です。常に新規取得を要求するには
0を指定します。`store_in_cache = false` は新たなキャッシュ保存を抑制しますが、
既存キャッシュの利用禁止や全経路の Zero Data Retention を保証しません。

Scrape は `formats: ["markdown"]`、`skipTlsVerification: false`、`parsers: []`、
`onlyCleanContent: false` を明示します。API 接続の証明書検証も有効です。
初版は公開 Web ページの Markdown 本文に限定し、PDF・画像解析、base64、crawl/map/batch、
スクリーンショット、browser actions、ログイン、Cookie、LLM による summary/JSON 抽出、
self-host は対象外です。PDF は `parsers: []` でも base64 取得として課金され得ますが、
Gear は本文として返さずエラーにします。対応する content type は HTML/XHTML・plain text・Markdown
です。metadata の型不正・取得先の error/失敗 status・空本文・上限超過もエラーにします。

`proxy` は basic が既定で、enhanced / auto は明示設定で選択できます。
auto は Firecrawl 内部で basic から enhanced へ再試行し得ます。
Gear 自身の自動再試行・別 provider への fallback はありません。
検索と各ページの Scrape は別課金です。2026-10-29 確認の
[公式 OpenAPI](https://docs.firecrawl.dev/api-reference/v2-openapi.json) は enhanced に追加料金なしと
記載しており、Issue #35 作成時の調査と異なります。PDF 解析や追加処理の credit は別途発生し得るため、
利用時の [料金](https://www.firecrawl.dev/pricing) を確認してください。
Gear は料金を推定せず、Search の `creditsUsed` と Scrape の `data.metadata.creditsUsed` が
報告された場合だけ credit 単位で記録します。欠落時は `credits = null`、usage は空配列です。

取得結果は `requested_url` と metadata の `sourceURL` / `url` を区別します。
`final_url` は metadata.url がある場合のみ設定し、URL metadata がない場合は
共通の `url` を要求URLとして明示的に扱います。任意 metadata の欠落は null とし、
title が配列なら改行で連結します。選択した metadata は `firecrawl`、usage は
`provider_metadata.firecrawl.usage` に保存します。provider warning は生の文面をコピーせず、
固定の安全な診断に変換します。

詳細は [Search](https://docs.firecrawl.dev/api-reference/endpoint/search)、
[Scrape](https://docs.firecrawl.dev/api-reference/endpoint/scrape)、
[ADR 0025](docs/decisions/0025-firecrawl-cloud-v2-policy.md) を参照してください。
本実装ではモック HTTP による契約テストを実施済みです。実装環境にキーがないため、
認証疎通・実サイトの取得成功率・実消費 credit は未確認です。

### DeepSeek Search / Fetch

検索・本文取得にはそれぞれ独立して `provider = "deepseek"` を選べます。
主モデルの設定を変える必要はなく、片方を Tavily のまま使うこともできます。
`[tool]` で使う機能を有効にし、対応する Web 設定テーブルを次のように置き換えます。

```toml
[web_search]
provider = "deepseek"
api_key_env = "DEEPSEEK_API_KEY"
max_results = 5
timeout_seconds = 20
[web_search.deepseek]
need_content = false

[web_fetch]
provider = "deepseek"
api_key_env = "DEEPSEEK_API_KEY"
timeout_seconds = 20
max_content_chars = 20000
[web_fetch.deepseek]
content_format = "markdown"
```

[DeepSeek Platform](https://platform.deepseek.com/) で API キーを作成し、必要な残高を用意したうえで、
ローカルの環境変数 `DEEPSEEK_API_KEY` に設定してください。キーは設定ファイル・Issue・PR に記載しません。
`api_key_env` は変更可能で、検索と取得に別のキーを指定できます。主モデルのキーは自動共用しません。
無効な Web 機能のキーは要求しません。

通信先は `POST https://api.deepseek.com/v1/tools/search` と
`POST https://api.deepseek.com/v1/tools/fetch` です。専用 SDK・MCP・DeepSeek チャットモデルを経由せず、
ホスト上の HTTP クライアントから直接接続します。`runtime.network` は Docker shell の設定なので、
Web ツールの通信を止める場合は `[tool]` の該当機能を無効にしてください。

- Search: `max_results` は 1〜50。query は空白のみ不可、Unicode 1〜128 文字で、
  日本語・絵文字も文字数で検証します。`site:`、引用句、`lang:`、日付指定等の検索式はそのまま送ります。
  切り詰め・分割はしません。`need_content` の省略時は `false` です。
  snippet は短い `content` と `snippet`、生成要約は `summary`、ページ本文だけが `raw_content` になります。
  本文未取得は null、検索 0 件は正常です。0〜3 の `rerank_score` は `metadata.deepseek` に保存し、
  共通 `score` は null にします。Tavily の score や Jev の確率とは比較しません。
  詳細: [Search schema](https://api-docs.deepseek.com/api/search/)。
- Fetch: 公開 HTTP(S) URL のみ、host 必須、8192 文字以内、username/password 不可。
  Markdown 専用で、`content_format = "text"` は設定エラーです。空 title は許容し、
  空本文・不正本文・`max_content_chars` 超過はエラーにします。要求した URL を保持し、
  redirect 後の URL は推測しません。取得先への認証・Cookie・任意ヘッダー転送機能はありません。
  詳細: [Fetch schema](https://api-docs.deepseek.com/api/fetch/)。

受信 JSON は 8 MiB までです。圧縮応答と API の redirect は拒否し、自動 retry・provider fallback は行いません。
401 はキー、402 は残高の確認が必要です。403 は安全ポリシーによる拒否、Fetch の 404 は取得可能な本文なし、
429 は rate limit として分類します。生エラー本文は履歴・主モデルへ渡しません。

2026-10-29 確認の[公式ガイド](https://api-docs.deepseek.com/guides/search/)では、
通常料金は Search / Fetch とも成功 1,000 リクエストあたり $0.75 です。
空検索・失敗・timeout は課金対象外で、`count` は 1 リクエストの料金を増やしません。
アカウント単位の上限は Search 100 QPS、Fetch 25 QPS で、Fetch には取得先ドメイン単位の上限もあります。
複数キーの割当は合算されます。Claude Code / Codex 等のサーバー側ツールに対する期間限定条件を、
この直接 REST 経路に適用しません。API は usage を返さないため、実課金の記録は生成しません。

結果フィールドの意味は [ADR 0025](docs/decisions/0025-deepseek-search-result-semantics.md) に記録しています。

認証疎通の状態: モック HTTP で検証済み。作業環境にキーが未設定のため、実アカウントによる
Search / Fetch の返却内容・品質・速度は未確認です。

### treg / TinyFish direct

検索・取得をそれぞれ `provider = "treg"` に設定できます。Tavily との混在も可能です。
**TinyFish 個別の provider キーは通常不要ですが、treg token は必要です。**
`api_key_env = "TREG_TOKEN"` で環境変数を指定し、identity token の組織は
`[web_search.treg]` / `[web_fetch.treg]` の `org` に明示します。per-org token では
`org` を省略します。認証は `X-Treg-Token` で、CLI の設定ファイルを自動取得しません。

初版は `tinyfish.web.search` / `tinyfish.web.fetch` の直接 endpoint に固定しています。
有料 fallback があり得る `treg.web.search` / `treg.web.extract` の routed 経路は
利用しません。2026-10-29 に公式 catalog の無料価格を確認し、呼び出し前にも毎回
確認します。費用上限 header は 0 を指定し、報告課金の不一致はエラーにします。
料金変更や BYOK の vendor 側請求まで含めた永続的な無料保証ではありません。
未報告課金は `null` のまま保持します。

検索件数はローカル上限で、自動ページング・本文取得はしません。取得は単一 URL の
Markdown で、TTL（秒）と URL timeout（ミリ秒）を明示設定します。
利用者の token による認証疎通は未確認です。設定例、送信先、価格確認の制約は
[treg Web access ガイド](docs/treg-web-access.md) を参照してください。

## コンテキスト予算と自動コンパクション

既存設定との互換性のため、`[context_budget]` がない場合は自動コンパクションを
無効にします。`gear init` も `auto_compaction = false` を明示して生成します。
無効時は、従来どおりの入力・イベント・送信動作を維持します。

有効にするには、使用するモデルのコンテキスト上限と、出力・推論用に確保する
トークン数を設定してください。以下の数値は設定例であり、特定モデルの仕様ではありません。

```toml
[context_budget]
auto_compaction = true
context_window_tokens = 128000
reserved_tokens = 16000
max_input_tokens = 80000
```

| キー | 意味 |
| --- | --- |
| `auto_compaction` | 自動要約と予算超過時の送信停止を有効にする真偽値。テーブルがある場合は必須。 |
| `context_window_tokens` | モデルのコンテキスト上限。正の整数で、有効時は必須。モデル名から推測しません。 |
| `reserved_tokens` | 出力・推論用の余裕。0以上かつ上限未満の整数で、有効時は必須。APIの出力上限設定は変更しません。 |
| `max_input_tokens` | 自動要約を開始する入力予算。省略時は上限から予約分を引いた値。指定時はその値以下の正の整数。 |

未知のキーや不正な型・範囲は起動時の設定エラーです。無効時は容量を未指定にできます。
`reserved_tokens` を無効時に省略すると0とし、`max_input_tokens` の省略は上記の計算規則を
使います。これらは既存設定を維持するための明示的な規則で、容量不明のモデルに上限値を
割り当てるものではありません。

`auto_compaction = true` と明示的な `model.max_output_tokens` を併用するときは、
`reserved_tokens >= max_output_tokens` が必須です。予約量が小さければ送信前に設定エラーにし、
予約量や上限を自動変更しません。上限未指定では予約量との比較は行わず、サーバー側の
既定生成量をカバーできると推測しません。

各モデル反復の直前に、アダプターへ渡す実際の入力・指示・ツール定義を
`ContextBudgetManager` が計測します。基本指示、現在のリポジトリ指示、
履歴・チェックポイント、実際に再送する推論情報、ツール呼び出しと結果、
現在のユーザー入力、最終回答を促す再試行指示を含みます。
過去のツール結果は従来の履歴短縮処理後に計上し、同じターン内の結果は従来どおり全文を計上します。

初期の `ByteTokenEstimator` は、各成分を空白なしのJSONにしたUTF-8バイト数を
1バイト＝1トークンとして数え、25%を加えて切り上げます。さらにリクエストの枠組み用に
256トークンを加算します。安全側の見積もりであり、未知のトークナイザーや暗号化された
状態の実際の消費量を保証するものではありません。外部トークナイザーへの通信や、
前回レスポンスのusageを次回入力サイズとして使う処理はありません。
見積もり方式と容量判定は `TokenEstimator` インターフェースで分離しています。
明示した生成設定のJSONフィールドも、実送信と共通の表現を同じ推定器で計測し、
`request_overhead` に加算します。この入力オーバーヘッドは出力・推論用の
`reserved_headroom` とは別です。設定未指定では従来の見積もりを維持します。
有効設定metadataと `run.json.model` の `reasoning_effort` / `max_output_tokens` は、
省略をnull、明示値をその値として記録します。これは送信する設定の記録であり、providerが
受理・実行した証拠やusageではありません。認証情報は記録しません。

入力予算を超えると、その反復で一度だけ既存のテキスト要約を行います。
最新チェックポイント以降の有効なセッション内容を要約し、現在のユーザー入力を
そのまま残して入力を再構築します。再試行用指示と最新のリポジトリ指示も反映して
再計測し、まだ超過していれば `context_budget_exceeded` エラーで送信を止めます。
要約対象には現在のユーザー入力も含まれるため、要約内の目標と末尾のユーザー入力が
意味的に重複する場合があります。現在の要求を逐語的に保持するための挙動であり、
予算計測には両方を含めます。評価時にもこのコンテキスト構成を前提にしてください。
要約自体のリクエストも「上限 − 予約分」に収まる必要があります。ツール結果などで
急激に増大し、要約リクエストも収まらない場合は送信せず失敗します。
`max_input_tokens` を低めに設定すると、テキスト要約の追加情報に使える余裕が増えます。

自動要約も `compaction_summary` チェックポイントを保存し、`trigger = "automatic"` で
識別できます。元のJSONLは書き換えず、チェックポイント以前の暗号化推論状態は再送しません。
`gear resume` も起動時の有効な設定で同じ予算判定を行います。
手動の `/compact` は従来どおり明示的な要約コマンドとして利用できます。

有効時は `ContextBudgetEvaluated` イベントで、反復番号、判定段階
（`before` / `compaction` / `after`）、成分別見積もり、入力上限、予約分、
自動要約の発動と予算エラーを取得できます。合計入力見積もりは予約分を含まず、
予約分を差し引いた入力上限と比較します。診断にはコンテキスト本文を含めず、
ストリーム断片ごとの保存も行いません。現在のTUIは診断を受信しますが、表示を追加しません。
`ReasoningReplayEvaluated` は予算判定が完了した後、モデルへの送信直前に通知します。
自動要約で破棄された候補の推論再利用数は通知せず、再構築した入力の診断で置き換えます。
予算エラーで送信しない場合も、その候補の再利用を通知しません。

## 使い方

通常起動します。

```bash
uv run gear
```

保存済みセッションを完全なセッション ID または一意な短縮 prefix で再開できます。
TUI に表示される先頭 8 文字も、一意であれば利用できます。

```bash
uv run gear resume 12345678
uv run gear resume 12345678-1234-5678-1234-567812345678
```

有効な `session_dir` で最後に更新されたセッションを再開する場合は、次を使います。

```bash
uv run gear resume --latest
```

設定ファイルや実行時設定は CLI オプションで一時的に上書きできます。

```bash
uv run gear --config custom.toml
uv run gear --workdir ../target-project --network enabled
uv run gear --max-iterations 4 --model-timeout-seconds 30
uv run gear --session-dir ../sessions resume --latest
```

### モデル接続を診断する

`gear model check` は通常起動と同じ順序で設定を探索します。モデル接続・タイムアウト・コンテキスト予算を読み取り、Docker、ツール、Web/Jev の API キー、セッションを使わずに実行できます。

```bash
uv run gear model check
uv run gear --config strata.toml model check --profile strata
uv run gear --config maya.toml model check --profile maya --infer --deadline-seconds 90 --json
```

既定では設定の完全な `model.url` に HEAD を送ります。405 / 501 は HTTP 応答を受信できたことを示し、POST の認証や Responses 互換性は未検証です。`--profile strata` または `--profile maya` では、さらに同じ origin・パス prefix の `/health`、`/v1/models`、`/props` に GET を送ります。例えば `/strata/v1/responses` の health は `/strata/health` です。URL にクエリがある場合や末尾が `/v1/responses` でない場合は metadata の取得を省略します。HTTP リダイレクトは追跡せず、HTTPS では証明書を検証します。

`--infer` は HEAD を固定の短い入力による Responses POST 1 回に置き換えます。**API 使用量・計算資源を消費し、サーバーの設定によってはモデルがロードされます。** 設定された JSON / SSE 経路と reasoning effort を使い、出力上限をこの呼び出しに限って最大 32 トークンにします。設定上限や自動圧縮の予約が小さければその範囲に収めます。プロジェクトのファイル・履歴・ツールは送信しません。上限到達による `response_incomplete` もそのまま返し、再試行は行いません。

`runtime.model_timeout_seconds` は接続・書き込み・プール待機（非ストリームでは読み取りも）、`runtime.model_stream_idle_timeout_seconds` は SSE の受信バイト間の待機に適用されます。prefill 中の heartbeat は idle を解除できますが、完了の証拠にはなりません。`--deadline-seconds` は診断全体のネットワーク待機を制限します（既定 60 秒）。ツール往復・長文・resume はこの短い推論の検証対象外です。

`--json` は標準出力に `schema_version: 1` の JSON オブジェクトを 1 件返します。

| フィールド | 読み方 |
| --- | --- |
| `settings` | 要求モデル、設定上限、予約、生成設定、タイムアウト（秒）。 |
| `endpoint` / `metadata` | リクエストごとの接続・HTTP ステータス・認証結果。`request_allowed` はそのリクエストの 2xx、`denied` は 401 / 403。metadata の 404 / 405 / 501 は `unavailable`。 |
| `server` | サーバー報告のモデル ID・ロード状態・実行時 context・ツール対応の申告。文字列の別名はあり得ます。未報告の数値・フラグは `null`、ロード状態は `unknown`。 |
| `inference` | `not_run`、`succeeded`、`failed`。実行時の形式・出力上限、取得できた終了状態・usage・経過秒数、失敗種別を返します。互換 JSON 応答で終了状態が省略された場合は `terminal_status: null` です。 |
| `warnings` / `error` | モデル名や context の差などの注意、または診断を実行できなかった原因。設定エラー時はバージョンと `error` のみ返します。 |

終了コードは **0** が実施したチェックの成功（注意・任意 metadata 未提供を含む）、**1** が診断失敗または設定エラー、**2** が CLI 引数エラーです。metadata だけの成功は推論可能性を保証しません。レポートには URL、Bearer、provider のエラー本文、モデルの応答本文、テンプレートやモデルファイルパスを含めません。

### 非対話で1タスクを実行する

`run` は新規セッションで1回のユーザーターンを実行します。モデルのツール呼び出しは、
最終回答またはエラーになるまで通常の `AgentLoop` 内で続きます。

```bash
uv run gear run --prompt "Fix the failing test"
uv run gear run --prompt-file task.md
uv run gear --workdir ../target-project --max-iterations 12 run --prompt-file task.md
uv run gear --config custom.toml --session-dir ../sessions --model-timeout-seconds 60 run --prompt "Explain this project"
```

`--prompt` と `--prompt-file` はどちらか一方が必須です。ファイルはUTF-8として読み、
空白だけのタスクは拒否します。設定・実行時オプションは従来どおり `run` の前に置きます。
設定探索、相対パスの基準（起動ディレクトリ）、workspace境界、Docker shellとnetwork設定、
有効なツール、モデルadapter、AGENTS.md、context budgetと自動compactionはTUIと共通です。
`model.stream = true` も利用でき、Textualや対話イベントループは起動しません。

出力の契約は次のとおりです。

- 成功時のstdout: 確定した最終回答を1回だけ出力し、改行を1つ付加します。
- stderr: 実行前に `session_id=<UUID>` を1行出力します。失敗時はさらに
  `{"error":{"type":"...","origin":"...","message":"..."}}` のJSON診断を出します。
- 進捗、推論、streamの途中テキストは出力しません。進捗は常に無効なのでquiet指定は不要です。
- 失敗時のstdoutは空です。部分実行後にタスク全体を自動再試行しません。

| 終了コード | 意味 |
| --- | --- |
| 0 | 最終回答を得て正常終了 |
| 1 | 設定、promptファイル、実行環境、ローカルI/Oのエラー |
| 2 | CLI引数のエラー（入力の未指定・重複など） |
| 3 | 実行中のモデル、agent、tool、repository context、context budgetの構造化エラー |

回復可能なtoolエラーは通常どおりモデルに返し、訂正して完了できれば成功です。
中断時は通常のプロセス中断動作に従います。

```bash
uv run gear run --prompt-file task.md > answer.txt 2> run.log
```

履歴は通常の `session_dir/<UUID>.jsonl` に保存され、`gear resume <UUID>` でTUIから
再開できます。診断は認証情報を伏せ、任意のレスポンス本文を含むerror detailsは出しません。
実行中の構造化エラーは、同じ診断内容を既存の `turn_error` として一度だけ保存し、
再開時にも停止理由を表示します。失敗の記録自体を書き込めない場合は、元のタスクエラーと
終了コードを維持し、stderrのJSONに `persistence_error` を追加します。
回答とセッション内のタスク・モデル・tool本文には、通常の保存・出力ルールが適用されます。

Pythonからは `gear_agent.headless.run_task` の `RunResult` と `RunSpec` で、
モデル名・credentialを除いたendpoint fingerprint、adapterとcapabilities、workspace、
tool設定、runtime制限、context budget、prompt source、session IDを参照できます。
API keyと生のendpoint URLはこのmetadataに含めません。ベンチマーク用artifactファイルの
生成やheadless resumeはこのコマンドの対象外です。

### 対話中の操作

Shell tool の Docker image はコード側で `python:3.11-slim` に固定しています。

対話中に使えるコマンドです。

```text
/compact
/quit
/exit
```

`/compact` は現在のセッション履歴をモデルへ送り、継続用の要約を `.gear/sessions` に保存します。

## モデル要求ごとの統計

TUI の入力欄の直上には、直近の通常のモデル要求 1 回の結果が表示されます。

```text
PREFILL 2.0k tok/s │ DECODE 72.4 tok/s │ CACHE HIT 80.0% (16.0k tok)
```

| 項目 | 意味 |
| --- | --- |
| PREFILL | 新しい入力トークンを処理した速度。サーバーの報告値、またはサーバーの処理数と所要時間から求めた値（tok/s）。 |
| DECODE | 出力トークンを生成した速度。サーバーが報告した値（tok/s）。 |
| CACHE HIT | 同じ要求の全入力トークンのうち、キャッシュから読み出したトークンの割合。括弧内は読み出し数。 |

速度を報告しない接続先でも、キャッシュの統計は個別に表示されます。

```text
PREFILL Unavailable │ DECODE Unavailable │ CACHE HIT 80.0% (16.0k tok)
```

通常要求の開始で 3 欄とも `Pending` になり、終了時に更新されます。成功時に欠測・不正・
算出不能の項目は `Unavailable` です。読み出し数だけ分かる場合は `Unavailable (16.0k tok)`、
明示的に 0 で入力数が正なら `0.0% (0 tok)` と表示します。失敗・取消・切断・未完了で
終了した場合は 3 欄とも `Interrupted` です。ツール実行、要約、Jev の採点中と最終回答後は
表示を保持します。次の通常要求の開始までは値は変わりません。

新規セッションは `—` で始まります。再開時は同じセッション・モデル・接続先について、
終了記録がある通常要求のうち、開始時刻が最新のものを表示します。接続先やモデルを変更し、
対応する記録がなければ `—` です。通常要求の統計ログがない旧セッションに応答履歴が
ある場合は `Unavailable` になります。プロセス強制終了などで終了記録が残らなかった要求は
復元できません。ログには終了時だけ書き込むため、再開時に `Pending` が残ることはありません。

TUI と `gear run` は、通常要求・手動要約・自動要約・Jev の要約フォールバックの終了時に、
`<runtime.session_dir>/<session-id>.requests.ndjson` へ 1 行ずつ追記します。
各行の `request_id` で、UI の開始・終了通知と headless の成果物を照合できます。
セッション再開後も同じファイルに追記されます。会話の復元と要約には従来の履歴を使います。
別プロセスが統計ログをロックしている場合、その要求の追記は行わず、要求 ID 付きの
`request_log_write_failed` を通知してツール処理や回答の確定を続けます。

`statistics` にはサーバー報告のトークン数、キャッシュ、prefill/decode の計数・時間・速度と、
各値の単位・取得元・導出式・欠測理由が入ります。`client` は Gear の単調時計による秒数です。
`total` は要求全体、`first_content` は本文・reasoning・ツール引数の最初の非空の内容、
`first_answer` は最初の非空の回答文の到着までを表します。`basis` で delta と
終端スナップショットを識別できます。ネットワークやプロキシによる遅延も到着時間に含まれます。

非ストリーミングの到着時間は `null`（`non_streaming`）、ツール呼び出しのみで成功した場合の
`first_answer` は `null`（`not_applicable`）です。失敗時も受信済みの終端統計を保持し、
終端報告を受け取る前に終了した場合は `statistics_reason` に `interrupted_before_report` を記録します。
旧ログにない値は未計測として扱います。[要求ログのスキーマと計測境界](docs/decisions/0038-record-model-request-lifecycle.md)

## 評価実行の成果物

`gear run` は実行ごとに `<workspace>/.gear/runs/<run-id>/` を作成し、
設定・結果の `run.json`、計測値の `metrics.json`、独立したセッション履歴
`events.jsonl`、成功時の `final.txt`、Git 状態と追跡済みファイルの差分を保存します。
実行 ID はセッション ID と独立しています。保存先を指定する例です。

```bash
uv run gear run --prompt-file task.txt --run-dir ../results/case-001
```

`--run-dir` は今回の実行専用ディレクトリです。既存の保存先は上書きしません。
`run.json` の `status` が `success` または `failure` のとき記録が完了しています。
`running` のままの記録は未完了です。実行に失敗した場合も履歴と計測値を保存し、
モデルの途中出力を最終回答にはしません。

使用量の未報告項目は `null` とし、モデル要求・ツール実行時間は単調時計で計測します。
自動コンパクションのモデル要求も計測対象です。Git の差分は開始時 HEAD 基準なので、
開始時に未コミット変更があれば既存の変更も含みます。秘密情報を除去した設定・診断を
保存しますが、会話のコピーには既存仕様の暗号化 reasoning state が残ることがあります。
詳細は [成果物のスキーマと制約](docs/run-artifacts.md) を参照してください。

## ツール

モデルには次の関数ツールを渡します。

| ツール        | 役割                                                                      |
| ------------- | ------------------------------------------------------------------------- |
| `shell`       | Docker コンテナ内でシェルコマンドを実行します。`shell_tool` で制御します。 |
| `file_read`   | ワークスペース内の UTF-8 テキストファイルを読み取ります。                 |
| `file_write`  | ワークスペース内の既存親ディレクトリ配下へ UTF-8 テキストを書き込みます。 |
| `apply_patch` | ワークスペース内に unified diff パッチを適用します。                      |
| `glob`        | ワークスペース内のファイルとディレクトリを glob パターンで検索します。    |
| `grep`        | ワークスペース内の UTF-8 テキストファイルを正規表現で検索します。         |
| `web_search`  | 選択した Tavily / treg / DeepSeek / Firecrawl / Exa で Web 検索します。`web_search` で制御します。 |
| `web_fetch`   | 選択した Tavily / treg / DeepSeek / Firecrawl / Exa で URL 本文を取得します。`web_fetch` で制御します。 |

ファイル操作とパッチ適用は、ワークスペース外のパスを明示的に拒否します。
ファイル検索ツールも、ワークスペース外のパスを明示的に拒否します。

## リポジトリの指示（AGENTS.md）

Gear は、設定と `--workdir` を反映したワークスペースを探索の境界として、
ルートの `AGENTS.md` を毎回のエージェントリクエストに含めます。
ワークスペースより上のディレクトリは探索しません。

ツール実行後は、次の情報から確認できるパスについて、ルートから対象ディレクトリまでの
`AGENTS.md` を次のリクエストに追加します。

| ツール | 指示の適用範囲を決める情報 |
| --- | --- |
| `file_read` / `file_write` | 結果の `path` が指すファイルの親ディレクトリ |
| `apply_patch` | 結果の `changed_files` に含まれる各ファイルの親ディレクトリ |
| `glob` | 結果に含まれるディレクトリ、またはファイルの親ディレクトリ |
| `grep` | 結果に含まれる一致ファイルの親ディレクトリ |
| `shell` | 実行した呼び出しの `workdir`（非ゼロ終了・タイムアウトを含む） |

たとえば `backend/src/service.py` を読み取った後は、存在するものに限り
`AGENTS.md` → `backend/AGENTS.md` → `backend/src/AGENTS.md` の順に含めます。
重複は除去し、浅い階層から深い階層へ、同じ深さではワークスペース相対パス順に並べます。
各指示は自身のディレクトリ配下にだけ適用され、同じ範囲では深い階層を優先します。

構造化された `error` を返したツールや未実行の呼び出しは範囲に加えません。
シェルのコマンド本文・標準出力・検索で返されなかったパスからは範囲を推測しません。
一度確認した範囲はセッション中保持し、`/compact` 後や再開時も元のツール履歴から復元します。
各ツールは実行時に確定した実体のディレクトリを、ワークスペース相対パスの
`resolved_scope_paths` として結果へ保存します。元のリンクが後で付け替え・削除されても、
過去の操作に対応する範囲は変わりません。保存された実体のディレクトリ自体が
シンボリックリンクに置き換わった場合は、別の指示へ転送せず明示的なエラーにします。
最初のリクエストや未知のパスに直接行う編集には、そのパスの深い階層の指示はまだ含まれません。

指示は UTF-8 の通常ファイルで、**1ファイル32 KiB、合計128 KiB** までです
（ファイル内容のバイト数、上限値を含む）。超過時は切り詰めずにエラーとします。
文字コード不正、権限エラー、ワークスペース外への参照も明示的なエラーとなります。
内部を指すものも含め、`AGENTS.md` 自体のシンボリックリンクは拒否します。
対象パスの内部シンボリックリンクは実体のパスへ解決し、その階層の指示を適用します。
指示ファイルが存在しない場合や、以前参照したディレクトリが削除済みの場合は正常に扱います。

Gear 本来の指示の後に、相対 `path`・`scope` を持つ `repository_instructions` ブロックを
追加します。本文と属性を XML エスケープし、区切りを明確にします。
各リクエストで再読み込みするため、実行中の作成・変更・削除も次のリクエストに反映されます。
指示の自動読み込みはチャットやセッションイベントに保存せず、API レスポンスが返す
リクエスト由来の `instructions` フィールドも保存対象から除外します。
ツールによる明示的な読み書きやモデルの応答は、従来どおり履歴に残ります。
既存セッションの移行は不要です。`resolved_scope_paths` のない旧形式の結果に限り、
元のパスを現在のワークスペースで解決します。旧形式には実行時の実体が記録されていないため、
当時のリンク先は復元できません。フィールドが存在する場合は空配列も有効な記録として扱い、
不正な値ではエラーとし、旧形式の処理には切り替えません。
`/compact` 自体は従来の要約専用指示を使用します。

## ディレクトリ構成

```text
.
|-- docs/
|   |-- PLAN.md
|   `-- decisions/
|-- src/
|   `-- gear_agent/
|       |-- __init__.py
|       |-- agent/
|       |   |-- compaction.py
|       |   |-- events.py
|       |   |-- history.py
|       |   `-- loop.py
|       |-- cli.py
|       |-- config.py
|       |-- errors.py
|       |-- repository.py
|       |-- model/
|       |   |-- client.py
|       |   |-- events.py
|       |   |-- responses.py
|       |   |-- streaming.py
|       |   `-- transport.py
|       |-- store/
|       |   |-- base.py
|       |   |-- jsonl.py
|       |   `-- memory.py
|       |-- tools/
|       |   |-- base.py
|       |   |-- configured.py
|       |   |-- filesystem.py
|       |   |-- filesystem_search.py
|       |   |-- patch.py
|       |   |-- registry.py
|       |   |-- runtimes.py
|       |   |-- shell.py
|       |   |-- web_fetch.py
|       |   |-- web_search.py
|       |   `-- validation.py
|       |-- tui.py
|       `-- tui_app.py
|-- tests/
|-- pyproject.toml
`-- uv.lock
```

`cli.py` と `config.py` は入口として読みやすいようにパッケージ直下へ残し、
エージェント実行、モデル通信、ツール、保存処理は責務ごとに分けています。

## テスト

`pytest` で `unittest` 形式を含む全テストを実行します。

```bash
uv run pytest -q
```

## 設計方針

- Responses API 互換エンドポイントへ、指定された URL、モデル、入力を明示的に送信します。
- `model.stream` によりnon-stream JSONとSSE streamingを明示的に選択します。
- streamingでもAgentLoopには1つのcanonical completed responseだけを返します。
- プロバイダごとの互換差分を自動吸収しません。
- Responses API で失敗した場合に Chat Completions API へ切り替えません。
- Docker が使えない場合にローカル実行へ暗黙フォールバックしません。
- 設定やレスポンス形状の不備は、原因と発生元を含む明示的なエラーとして扱います。

## 関連資料

- `docs/PLAN.md`: プロジェクトの目的、範囲、初期アーキテクチャ
- `docs/decisions/`: 採用済みの設計判断
- OpenAI Responses API: https://platform.openai.com/docs/api-reference/responses/create

### 実験的な Jev 選択圧縮

自動圧縮の既定は従来どおり `summary`（テキスト要約）です。`jev` を選ぶと、
TypeSafe の Jev が過去の完了済みツール呼び出しについて「呼び出しを覚えておく必要」
と「結果全文を保持する必要」を別々の Noul 質問で判定します。結果が必要なら両方を
そのまま保持し、呼び出しだけ必要なら結果を短いプレビューに置き換え、両方不要なら
呼び出しと結果を対で除去します。残る内容は原文でも、選択と切り詰めは**情報を失う処理**です。

```toml
# 既存の [context_budget] セクションで自動圧縮とモデル容量を設定してください。
[compaction]
strategy = "jev"
fallback = "summary" # 明示的に指定。省略時は "none"（失敗を通知）

[compaction.jev]
model = "jev-1.13.0" # バージョン固定。latest / preview は使用不可
api_key_env = "TYPESAFE_API_KEY"
timeout_seconds = 10
keep_threshold = 0.3 # 省略時も0.3。有効範囲内で変更可能
preserve_recent_turns = 1
truncate_chars = 160
max_state_tokens = 25000
max_request_tokens = 30000
batch_size = 32 # 1バッチの呼び出し数。各呼び出しに2質問
```

```sh
export TYPESAFE_API_KEY='your-typesafe-api-key'
```

`model` と `api_key_env` は必須です。それ以外の Jev 設定は上記が既定値です。
`keep_threshold` は有限の数値で `0 < keep_threshold <= 1` の範囲を指定できます。
Jev 応答後にローカルで `score >= keep_threshold` を判定するため、0.3ちょうども保持対象です。
低い値ほど保持しやすく、高い値ほど除外・短縮しやすくなります。保護対象は閾値によらず保持します。
明示した値（0.2、0.35、0.7など）は常に優先され、既存の設定ファイルは書き換えません。
以前の既定値による動作を維持する場合は `keep_threshold = 0.2` を明示してください。
当面の既定値0.3は単一課題の比較結果を踏まえた選択であり、すべてのタスクでの最適性や
圧縮後の品質を保証するものではありません。
`preserve_recent_turns` は現在のターンに加えて保護する直前のターン数です。
`strategy = "summary"` に戻す場合は `[compaction.jev]` を削除し、`fallback = "none"`
にしてください。`[compaction]` 全体を省略した旧設定も引き続き動作します。
手動の `/compact` は従来どおり明示的なテキスト要約を行います。

Jev へは、現在の依頼を含むユーザー・アシスタントの文章、以前の要約、ツール名、
最大1000文字の引数、成功/エラーの区分、結果の文字数を送信します。
**ツール結果本文や推論項目（暗号化された推論を含む）は送信しません。**
会話や引数に含まれるソースコード・パス・機密情報は外部サービスへ送られ得るため、
このデータ共有を許容するセッションで有効にしてください。認証キーは環境変数から読み、
チェックポイントや診断へ書き込みません。実装は公式 Python SDK を使用します。

初版の候補は `file_read` / `glob` / `grep` / `web_search` / `web_fetch` の完了済み履歴です。
現在のターンと直近のターン、未完了・失敗したターン、エラー結果、書き込み・パッチ・
シェル・未知のツールは保護します。ユーザー発言や通常のアシスタント発言は削除候補にしません。
現在の推論・ツール実行チェーンと最終回答を促す再試行指示はそのまま保持します。

元の JSONL は追記専用です。選別結果は `compaction_selective` チェックポイントに保存し、
再開・再圧縮は最新の有効な履歴を使います。削除済みの呼び出しは復活せず、
現在のユーザー入力も重複しません。暗号化推論には従来のエンドポイント・モデルの
再送スコープを適用します。保存前に履歴の対応関係と再生の一致を検証し、
ツール定義・リポジトリ指示・現在のターンを含む実際のリクエストを再計測します。

Jev の state とバッチ全体には主モデルと独立した上限を適用します。
主モデルと同じ保守的なUTF-8バイトベースの推定を使うため、実トークン数より早く
上限に達する場合があります。state上限25000、リクエスト上限30000は増やせません。
文脈を暗黙に削って上限に合わせる処理やSDKの自動リトライは行いません。
タイムアウト、不正な応答、上限超過、候補なし、検証失敗、削減不足では
選別チェックポイントを保存しません。`fallback = "summary"` の場合だけ、元の有効履歴から
従来の要約を一度試みます。要約用リクエストや要約後のリクエストも予算に入らなければ、
従来の `context_budget_exceeded` エラーになります。

headless 実行の `run.json` の `compaction.jev.policy` には、既定値・上書き値を問わず
実際の有効閾値を記録します。`events.jsonl` の `compaction_strategy` および `metrics.json` の
`context.strategies` で、方式、Jevバージョン、候補/保護件数、保持/切り詰め/除去件数、
圧縮前後の推定入力、削減率、バッチ数、Jev所要時間、報告された利用量、
フォールバック理由・結果を確認できます。会話・ツール本文やプロバイダーのエラー本文は
診断に含めず、Jev利用量は主モデル利用量と分けて記録します。

設計は [ADR-0022](docs/decisions/0022-select-semantic-history-with-append-only-checkpoints.md)、
外部仕様は [TypeSafe Python SDK](https://docs.typesafe.ai/sdk/python)、
[モデル仕様](https://docs.typesafe.ai/models)、参考実装は
[fast-jev-compaction](https://github.com/tamaratran/fast-jev-compaction) を参照してください。
