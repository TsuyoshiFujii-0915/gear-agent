# Maya 実モデル評価

実モデル評価は未完了です。今回実行した試験と未実施の理由は[結果表](evaluation-results.md)にあります。

## 実行前に固定する条件

初回の対象は GLM-5.3-Flash、Maya-S、Linux NVIDIA の 1 構成とします。Maya の調査基準は v1.1.56、Gear は `7c9d8f3` です。実行には、対象 pack を実際にロードした隔離サーバーを用意します。[対象リリースのモデル一覧](https://github.com/mw00/project-maya/tree/v1.1.56)

次の項目を実験ごとの非公開記録に残してください。接続経路や cache 条件を変えた場合は別の記録にします。

| 項目 | 記録する値 |
| --- | --- |
| サーバー | Maya の版、実 commit、dirty、engine/backend、OS、GPU/VRAM、RAM、コンテナを使う場合は image とポート対応 |
| ロード | 実ロード ID、配布 revision、pack/量子化、template の識別子とハッシュ、実 context、読み取り診断の時刻 |
| モデル設定 | sampling、seed または非対応、thinking budget、loop guard、drafting/Turbo、同時実行数。主比較ではサーバー設定を固定。GLM の `medium` は対象版のテンプレートで high に対応 |
| Gear | commit/dirty、クライアント OS、接続方式、JSON/SSE、effort、出力 cap、replay、予算・予約、反復・HTTP・idle・全体期限、Jev 版・閾値・API 回数上限 |
| 実験計画 | 対象課題、反復数、条件順、cache 状態をどう確認したか、試行の開始終了時刻、未実施・中断の理由 |

同じサーバーに対して、まず Linux の loopback、次に Mac から専用の SSH 転送を使います。Linux 側は設定の URL を `http://127.0.0.1:8080/v1/responses` にし、Mac 側は例のポート 18080 を使用します。サーバーの実際の待受ポートに合わせてください。

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 maya-eval-host
```

Gear のルートで新しい非公開ディレクトリを作り、[評価設定](evaluation.toml)をコピーします。サーバーのキーは `MAYA_API_KEY`、Jev のキーは `TYPESAFE_API_KEY` で渡します。Jev を使わない作業には、コピーから `[compaction]` と `[compaction.jev]` の両テーブルを取り除いた設定を使えます。実モデルの準備は管理者が明示的に行います。

```sh
umask 077
exp="test_outputs/maya-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$exp/workspace" "$exp/sessions"
cp examples/maya/evaluation.toml "$exp/gear.toml"
printf '%s\n' 'MAYA-47' > "$exp/workspace/ticket.txt"
```

コピーのモデル ID・URL・context を設定し、新規セッションから開始します。次の一度の読取り診断で、要求 ID、広告 ID、実ロード状態、実容量を照合します。応答が情報を省く場合は、管理者のロード記録で補い、食い違えば試行を開始する前に記録します。

```sh
uv run gear --config "$exp/gear.toml" model check --profile maya --json \
  --deadline-seconds 30 > "$exp/model-check.json"
```

## 通常回答・tool 往復・再開

設定を次のように分け、JSON 用コピーの `model.stream` だけを `false` にします。

```sh
cp "$exp/gear.toml" "$exp/json.toml"
cp "$exp/gear.toml" "$exp/sse.toml"
```

各モードで、新規 session の最初の回答と、実ファイルを読んだ回答をそれぞれ採取します。以下の `timeout` は GNU coreutils のコマンドです。Mac ではインストール済みの `gtimeout` を使います。以下はそれぞれ 1 回の実推論を許可した場合の例です。

```sh
timeout 300 uv run gear --config "$exp/json.toml" --workdir "$exp/workspace" --session-dir "$exp/sessions" \
  run --run-dir "$exp/json-answer" --prompt 'Reply with exactly READY.'
timeout 300 uv run gear --config "$exp/json.toml" --workdir "$exp/workspace" --session-dir "$exp/sessions" \
  run --run-dir "$exp/json-read" --prompt 'Use file_read on ticket.txt. Return only its ticket ID. Do not edit.'
```

SSE では設定と出力名を変え、`READY` と `MAYA-47`、実際の `file_read`、対応する tool result とその後の最終回答を確認します。各 `run.json` と `metrics.json` を保管します。完了した読取りの stderr の session ID を指定して同じモデルで再開し、「先ほどの ticket ID を再読せず返して」と依頼します。

```sh
uv run gear --config "$exp/json.toml" --workdir "$exp/workspace" --session-dir "$exp/sessions" resume SESSION_ID
```

## 同一履歴から最後まで継続する

初回は同じ Maya で #27 の架空の調査を一度だけ生成します。同じ調査を保存した `--source-run` があれば再利用できます。生成は 2 ターン、例の設定では最大 12 agent 要求、全体 300 秒です。元の JSONL には未回答の依頼が既に 1 件あります。

```sh
uv run python -m examples.continuation_matrix source --allow-model \
  --config "$exp/gear.toml" --output "$exp/source" --deadline-seconds 300

for scenario in proposal edit; do
  uv run python -m examples.continuation_matrix measure --config "$exp/gear.toml" \
    --source-run "$exp/source" --scenario "$scenario" > "$exp/estimate-$scenario.json"
done
```

`measure` は通信を行わず、現在の依頼・instructions・全 tool schema・生成設定を含む入力と、summary 用入力を別々に見積もります。`agent_tokens` と `summary_tokens` が実容量から予約を引いた値に収まることを確認します。summary/Jev の trigger は元の入力を下回る値を事前登録します。容量に収まらない場合は比較不能として残します。Jev の候補を再計測して収まらなければ、その試行は失敗です。

編集試験では事前に Docker とローカルの `python:3.11-slim` を用意し、image ID または digest を記録します。試験中の pull は無効です。公開 tool の `test_retry` は編集後の即時成功を試します。評価側は別の読取り専用コンテナで公開 API、即時成功、上限 1、3 回目成功・失敗、4 回目までの指数バックオフ、他例外、非正の上限を検証します。提案のみの試行には `file_read` だけを公開します。

```sh
for scenario in proposal edit; do
  uv run python -m examples.continuation_matrix compare --allow-model --allow-jev \
    --config "$exp/gear.toml" --source-run "$exp/source" --scenario "$scenario" \
    --conditions none summary jev --repetitions 3 --deadline-seconds 300 \
    --max-jev-requests 2 --output "$exp/quality-$scenario"
done
```

各課題は 3 条件 × 3 回、全体で 18 試行です。上記の設定では 1 試行最大 6 agent 要求、各反復で追加 summary は最大 1 要求、1 要求の出力は最大 2048 tokens、Jev は 1 試行最大 2 バッチです。2 課題の主比較に対する Jev の上限は計 12 バッチです。各試行の 300 秒には評価器も含みます。期限に達すると worker とその子プロセスを停止し、その試行の評価用 Docker コンテナを削除します。停止・回収にかかった時間も台帳の実時間に含め、期限超過した行と残りの未開始行を残します。上限を変えた再実行は新しい計画・出力で記録します。

Jev は主比較で毎回採点します。同じ実測スコアを固定する追加試験では、同じ課題で得た Jev 試行の `jev-requests.json` を `--recorded-scores PATH --conditions jev --max-jev-requests 0` で指定し、`--allow-jev` は省きます。モデル版・state・質問が一致するバッチだけが使われ、過去の usage は新規消費に加算されません。運用時の fallback 試験は別ディレクトリで `--conditions jev-fallback --repetitions 1` とします。`route=summary_fallback` を Jev 単独成功に含めず、Jev が成功した回では fallback 未観測と記録します。

## 結果の採点と cache 試験

- `trials.json` は事前に全行を確保し、実行順、課題、圧縮経路、失敗・未開始を含めて記録します。`settings.json` の元履歴・依頼・workspace・instructions・schema ハッシュを条件間で照合します。
- `final.txt` と独立テストの各結果 `oracle.json` を確認します。提案は `needs_review` です。両方の境界条件の修正、上記の全テスト、API・バックオフ維持、文書調査を再開していないことを採点し、合否と根拠を記入します。最終文が得られても採点前には成功件数に含めません。
- `metrics.json` の budget の before/after、strategy、採用 checkpoint、後続 agent 要求、最終結果を順に照合します。再読ファイルごとの回数は `result.json`、実行秒数は同じ call ID の tool 記録にあります。保護された直近チケット・過去の説明・再読結果により回復した場合は分けて記述します。
- cache 試験は品質比較と別の出力にして、同一履歴・設定で上の条件を循環順に実行します。各要求の `statistics.cached_tokens` と `input_tokens`、その対の `cache_hit_ratio`、`client.total` を残します。分母 0・欠測は理由付きで未測定、報告されたキャッシュ 0 は実測値として区別します。
- `cache state=unknown` から開始します。別の隔離 slot で未使用 prefix が確認できた場合のみ cold、既知の同一 prefix を事前に処理した場合のみ warm とします。準備要求も件数・予算に含めます。順番だけで warm/cold を断定しません。永続 slot/checkpoint、expert profile、OS page cache は別欄とし、利用者のキャッシュの削除は不要です。
- strict 検証を有効にしたまま、既存のサーバーログまたは許可された専用テスト接続の受信記録で最初の keep-alive、Gear の `client.first_content`、`first_answer`、terminal を区別します。keep-alive 未観測ならその旨を記録します。HTTP JSON にはストリーム到着時刻がありません。サーバー報告 timings がなければ PREFILL/DECODE は Unavailable、`cache_write_tokens=0` は対象版の固定報告値です。GUI の速度・VRAM の hit・Responses 保存用キャッシュは集計対象外です。

## 待ち行列・通信断・再起動

専用サーバーと専用転送で操作します。1 ケースあたり 300 秒、各クライアントは 1 ターン、設定の反復・出力上限を使います。

| ケース | 操作と判定 |
| --- | --- |
| 待ち行列 | 別々の run-dir/session で 2 つの Gear を起動。A に長めの回答を依頼し、A の実行中に B から strict な読取りを 1 回だけ送る。サーバーの待機記録、B の HTTP 受信・keep-alive、最初の内容、terminal を時刻で照合。待機列に入った証跡がなければ「混雑未再現」とする。両方に外側の期限を設定する。 |
| 通信断 | 許可された編集課題の専用転送を、要求送信後・terminal 受信前に手動停止。EOF・idle timeout・failed・incomplete を記録し、不完全な応答に対応する tool 実行・最終回答が増えていないことを JSONL とファイルで照合。既に完了した書込みの回数も記録する。 |
| サーバー停止・再開 | 隔離サーバーで管理者が停止・再開し、読取り診断で同じ ID/pack/context を再確認。完了ターンの session ID を指定して明示的に resume。不明な送信は自動再送せず、未完の call/result があれば診断と元の履歴を保存して終了。 |
| HTTP 400 / 503 | run のエラー種別、HTTP ステータス、診断時のロード情報、schema と入力推定、管理者の同時刻ログを記録。schema/設定不一致・容量・未ロード・busy・転送障害を、証拠があるものだけに帰属させる。 |

公開する結果は合成データの採点・集計と、機密を含まない条件に限ります。JSONL・採点 state/質問・reasoning・raw HTTP・ローカル設定は非公開出力に保持します。不具合は、版・条件・最短の合成入力・期待値・実際の終端状態を添えて個別に追跡します。
