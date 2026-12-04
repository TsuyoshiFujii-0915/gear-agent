# RustXNG を Gear の検索に使う

Mac または Linux でローカル起動する場合は managed、既に稼働しているサーバーには
external を選びます。どちらも Gear の Web Search 用です。Web Fetch は別に選択できます。
RustXNG を選ばない場合、この導入も Docker も不要です。

## 初回セットアップ

Gear がインストールされていれば次のコマンドを使えます。リポジトリからは
`uv sync --locked` の後、各コマンドの先頭に `uv run` を付けます。
セットアップと診断はモデル・Jev・検索 API のキー、GPU、Docker を要求しません。

```sh
gear rustxng setup --binary /absolute/path/to/rustxng
gear rustxng setup --version v0.26.0
```

1 行目は信頼する既存の実行ファイルを登録します。OS・CPU の形式、実行権限、
5 秒以内の `--version` 応答、SHA-256 を確認します。実行ファイルを元の場所に保ち、
出所を `user-supplied` として記録します。使用中のファイルはその場で更新せず、
次の版は別パスに配置して登録してください。

2 行目は固定版を公式から取得する別の入口です。**2026-12-04 の実測では公式 release
API が HTTP 404 を返し、新規取得は停止します。** 既存バイナリの登録や、確認済みの
外部サーバーへの接続は利用できます。通常の `gear` 起動と診断は取得・更新を行いません。

| 実行環境 | v0.26.0 の Gear 選択資産 | 固定 SHA-256 |
| --- | --- | --- |
| Apple Silicon Mac | `aarch64-apple-darwin` | `80328ce8a280958a98fa13550cce49a0b3632cd99a8053de741023e8bc0b83a2` |
| Intel Mac | `x86_64-apple-darwin` | `0bc72fe47ae82b91e19b2e9a290de061e487816855e984020921f72996cc9abf` |
| Linux x86_64 | `x86_64-unknown-linux-musl`（静的ビルド） | `250c75f2bb623c99065087b06d40550cd802b48c7ada265e2d7448bbf1d7f839` |
| Linux ARM64 | この版のリリース資産なし | 該当なし |

Rosetta で x86_64 Python が動く場合も `sysctl.proc_translated` を確認して Apple Silicon
向けを選びます。判定エラー時は `uname -m` と `/usr/sbin/sysctl -in sysctl.proc_translated`
を確認してください。Linux の静的 musl 版は glibc を要求しません。別配布の
v0.26.0 GNU 版のビルド基準は glibc 2.35 です。Dev Container で動かす Gear はコンテナ内の
Linux を判定します。[公開時の資産一覧](https://github.com/sahenjp/RustXNG/releases/expanded_assets/v0.26.0)

公式取得は一覧と各ファイルそれぞれに 120 秒の期限を設け、リダイレクトと HTTP ヘッダー待ちも含めて計測します。
同一タグの release listing、正確なファイル名の `.sha256` と Gear 内の固定値を
照合し、LICENSE・NOTICE も検証してから実行します。同一配布元の checksum は整合性の
確認です。独立した署名・macOS 公証は別途確認が必要です。実行が拒否された場合は
セットアップが表示する errno または終了コードを確認し、macOS では
`spctl --assess --type execute -vv /absolute/path/to/rustxng` で判定理由を確認してください。

配置先は `$XDG_DATA_HOME/gear/rustxng`、未指定なら `~/.local/share/gear/rustxng` です。
公式資産は `v0.26.0/<target>/` に一括配置し、同じ内容なら再利用します。既存バイナリは
`registered/` に manifest のみ作成します。どちらも版・target・checksum・binary path・
設定例を表示します。既存 Config は利用者が編集します。

対応する資産がない環境で source build を選ぶ場合は、利用者が信頼する上流 Git 履歴を用意し、
専用 checkout で以下を実行します。Rust/C ビルド環境が必要です。上流監査では Rust 1.99.1
を使用し、1.85 では一部依存をビルドできなかったと報告しています。

```sh
git checkout --detach fef998b69cc1882a9258a7f2cba59bf77793d729
cargo build --locked --release --bin rustxng
gear rustxng setup --binary "$PWD/target/release/rustxng"
```

## Managed での起動と診断

既存 `[tool]` の `web_search` を `true` にし、setup が表示した絶対パスを設定します。
診断だけなら以下の 2 テーブルで足ります。通常の Gear 起動には従来のモデル・runtime 設定も必要です。

```toml
[web_search]
provider = "rustxng"
max_results = 5
timeout_seconds = 20

[web_search.rustxng]
mode = "managed"
binary_path = "/absolute/path/to/rustxng"
idle_timeout_seconds = 600
```

`settings_path` を省略すると、そのバイナリに組み込まれたデフォルト設定を使用します。
v0.26.0 は TOML 断片を取り込む際に省略フィールドの設定値も変更し得ます。カスタマイズは
同じ commit の完全な `settings.toml` のコピーを編集し、その絶対パスを指定してください。

```sh
gear --config /absolute/path/to/gear.toml
gear --config /absolute/path/to/gear.toml rustxng check
gear --config /absolute/path/to/gear.toml rustxng check --search-query "tokio runtime documentation"
```

最初のコマンドで Gear を起動し、別端末で 2 行目を実行します。同じ入力の Gear は
同一ユーザーのサーバーを共有します。一方の終了後も他方は利用できます。無通信が続くと
RustXNG が終了し、次回の通常起動または検索が復帰させます。`check` は未起動・期限切れ
のサービスを起動しません。起動中の診断は HTTP アクセスになるため idle 時間を更新します。

診断は managed の実行ファイル・所有状態、`/healthz`、`/config` の識別結果を順に表示します。
各診断 GET の期限は `timeout_seconds` で、接続開始からヘッダー・本文の受信までに適用されます。
v0.26.0 の `/config` は検索形式を返しません。3 行目だけが本番 provider で query を送り、
JSON 検索を最大 5 件・本文なしで確認します。キーレスでも選択された上流に検索語が届きます。
0 件、結果を伴うエンジン障害、0 件かつ障害、HTTP 429 は区別して表示します。

managed の state は `$XDG_STATE_HOME/gear/rustxng`、未指定なら `~/.local/state/gear/rustxng`
です。起動失敗時は診断で示す identity の `run/server.log` と `server.log.1` を手元で調べます。
版・バイナリ・設定・有効なプロキシ環境が異なると別の state を参照します。生ログや
`state.json` は共有しないでください。[共有・ログ・idle の詳細](../README.md#rustxng-managedmac--linux検索のみ)

## External と Dev Container

稼働中の native / Docker / リモートサーバーには、同じ `[web_search]` と次の接続設定を使います。
ローカル Docker では運用者が例として `-p 127.0.0.1:8888:8888` を指定して起動します。
Gear は external サーバーの起動・停止・更新を行いません。

```toml
[web_search.rustxng]
mode = "external"
base_url = "http://127.0.0.1:8888"
```

Mac 上の Gear にとって `127.0.0.1` は Mac を指し、Dev Container 内ではそのコンテナ自身を
指します。Docker Desktop でホストへの経路を構成した場合の候補は
`http://host.docker.internal:8888` です。ホストで loopback のみに bind したサービスへの
到達性は構成ごとに確認してください。コンテナ同士であれば明示的な private Docker network と
サービス名も使えます。接続のために LAN 全体へ自動公開する処理はありません。
外部プロキシの bearer token は既存の `[web_search].api_key_env` から渡せます。
診断表示は proxy path や認証情報を省略します。

## 検証記録

検証日は 2026-12-04。Gear の実装 commit は `ed49063a20dbeb22aec90e61998db1ae2d7f8d7c`、
統合ベースは `464c4d0`（#50 / #51 統合後）。
RustXNG の固定タグ v0.26.0 は `fef998b69cc1882a9258a7f2cba59bf77793d729`。
後続 main `188f778e0acf460dbdf5010413f3f0aac6877d14` の ARM64 対応や修正をこの版に含めていません。
監査対象はこの固定タグと同じ commit で、本文・画像プロキシの接続先制限、応答サイズ、
research のレート制限等に指摘があります。評価範囲はローカルの検索連携です。
[上流監査](https://github.com/sahenjp/RustXNG/blob/188f778e0acf460dbdf5010413f3f0aac6877d14/docs/AUDIT-2026-11-02.md)

| 環境 | 実施内容と結果 | 未確認・制限 |
| --- | --- | --- |
| Apple Silicon Mac、macOS 15.6 arm64 | ネイティブ fixture をコンパイルして登録、偽 release の検証、ローカル HTTP とプロセス fixture で共有・検索・idle 復帰を試験 | 公式配布は 404。Mac 版 RustXNG 実行と sleep 復帰は未測定 |
| Intel Mac | x86_64 と Rosetta を分ける target 選択を自動テスト | Intel 実機は未使用。起動・共有・検索は未測定 |
| Linux x86_64 | Apple Silicon 上の Docker Desktop、Linux 6.10.14-linuxkit、amd64 エミュレーション。実バイナリを登録し、2 つの Gear TUI を同時起動して共有。一方を強制終了した後と両方が終了した後に同じ endpoint を診断でき、idle 終了後の検索で新世代が起動 | 物理 x86_64 機と musl 配布資産は未測定。擬似端末の Ctrl+D では終了を確認できず、親喪失の試験には SIGKILL を使用 |
| Docker external | 公式 v0.26.0 amd64 イメージを loopback のみに公開。Mac の Gear から health と製品識別に成功し、診断終了後もコンテナは稼働 | `/config` に formats なし。公開検索エンジンへの検索は未実施 |
| 自動テスト（macOS / Linux CI） | HTTP fixture と native fixture で checksum・競合、read-only 診断、部分失敗・0 件・429、共有・idle の契約を検証 | 公式 release の入手可能性や検索結果の品質は検証範囲外 |

実バイナリは `ghcr.io/sahenjp/rustxng:0.26.0` の linux/amd64 manifest
`sha256:4981715b2b1b74da622e28ef9cfd2e040bccc84a56827d1507ff551f55adaf70` 由来です。
イメージの revision ラベルは `bd0d08c9674ecb2ba27f33fe87eb76121d93a7a8`、
バイナリ SHA-256 は `5cdc4c6ef748895a05dc0965d62529f54df63ebff97a44a13aeac989a6f59e17`。
CLI と HTTP の版はともに 0.26.0 でした。これは表の release 資産とは別のビルドです。

Linux の managed 実測では、完全な同版設定の engine 一覧を loopback の JSON fixture 1 件に
置き換え、外部ネットワークを切断しました。`timeout_seconds=1`、`idle_timeout_seconds=5`、
`max_results=5`。所有ロック解放を待ち、本番 provider で `fixture documentation` を 1 回検索して
1 件を取得しました。初回の固定 8 秒待ちでは同世代が残りました。上流は約 5 秒間隔で
idle を判定するため、経過秒数だけで終了を判定できません。
