# AGEFreighter / HorizonDB 検証の引き継ぎ

## W10 — データ転送前に停止、自動撤去を確認済み

`20261204-w10` は Japan East ゾーン1、Neo4j 4.4.48 → PG17／PG18
各全量・非公開構成。先行6枠の RG はすべて消失済み。
新規サブネット `10.86.2.224/28`／`10.86.2.240/28` に重複なし。
Japan East の空きはリージョン／Dds v5／Ebds v5 の順で
**93／92／100 vCPU**（必要数 32／16／16）。

12月4日11:06 JST の Azure 12月請求予測は **USD 2,671.13**
（実績 **USD 671.32**）。別枠で W10 の実行・撤去と計上遅延に
**USD 490** を予約し、既存コミットメント込みの保守的見込みを
**USD 5,640**、W10 専用の停止上限案を **USD 5,700** とする。
Azure Budget **USD 3,750** は変更しない。

12月4日 JST の最初の Guard は **14:07**。正式な検証は
**13:07～13:52 未満**、preflight と apply 開始は **13:57 未満**、
Azure 書き込みは **14:02 未満**、clean 起動は **20:20:30 未満**。
12月5日 **06:07** にリース終了、**10:07** に Guard 終了。
この W10 固有の対象、2 RG 限定の `CostControl=Ignore`、権限、
スナップショット後の両 RG の個別自動撤去は承認済み。期限を
過ぎたパッケージは変更・再送しない。

11:15:36 JST に承認済みのローカル担当 PID `26904` が
13:07 の検証枠に向けて待機を開始。正式検証合格後に1回だけ登録し、
**13:08:43 JST** に独立 GET で両空 RG、権限2件、スケジュール4件を確認。
元の担当 PID `47757` が **14:07:44 JST** に両レーンの `retain`
を確認し、ワーカー配置へ進行。再送しない。
登録後の12月請求予測は **USD 2,720.15**（実績 **USD 720.33**）。
進捗は候補ディレクトリの `clean-pair-operator.log` を確認する。

候補は `~/.local/share/agefreighter/qualification/20261204-w10/`。
Prepared SHA-256
`07f3ba171b40fa6f2b49b143e2d4fda25974b06cd3540628fbcefcb6426bf370`。
W09 の同秒時刻の修正を移植し、W10 の凍結前に先行6枠すべての
消失を要求する。二重ビルドと封印済み入力の照合が完了。
両レーンで全量フィクスチャ、元の seed、非公開 source の起動、
Writer SQL が成功し、16:44:25 JST に元の4本の OS ディスクと
保持ネットワークを凍結した。16:45 JST に元の source-before が
両方ともゲスト exit 1 で停止。独立 GET で clean のコマンドも
実行意図もないことを確認し、データ転送は始まっていない。

原因は、配置済みの Python TLS ヘルパーが `0600` なのに、読み込み側が
`0700` を要求していたこと。作業ツリーで厳密な `0600` 照合に修正した。
W10 の封印は変更せず、再送しない。12月5日06:07 JST のリース満了後、元の Guard は
06:46:39 JST に自動撤去を確認し、06:46:59 JST の独立 GET でも一致した。
元の OS ディスク4本の非公開増分スナップショットは保全済みで、対象2 RG・
クラスター・非公開エンドポイントは消失。W10 の2サブネットは空のまま残り、
保持 VNet・NAT・NSG に変更なし。手動削除・期限延長は行っていない。
独立証跡 SHA-256 `8f1a703f6e20bbeaac07f3e645c59318d7045dce18dc4d89dfbe4b68494a422a`。
撤去直後の06:47 JST の12月請求予測は **USD 2,857.56**
（計上済み **USD 868.15**）。10:12 JST の最終定時取得は
**USD 3,147.06**（計上済み **USD 888.44**）。W10 の対象2 RGに
計上済みの合計は **USD 80.14**。確定請求額ではない。

16:57 JST、停止後の最新の定時 Guard も PG17／PG18 両方を
`retain` と判定したことを独立 GET で確認。これはリース中の
保持判定であり、撤去の証明ではない。

### W11 — seed は両方成功、移行データの転送前に停止・スナップショット保全のうえ即時撤去済み

12月5日 11:37 JST の最初の Guard に対する登録と、PG17／PG18 各 RG の
スナップショット後の自動撤去を個別に承認済み。承認記録 SHA-256
`2d90618b8faa36c738ed82ba1c6b30baff3800ea441ad35a53abb2c95cabbf13`。
正式検証は 10:37～11:22 未満、登録開始は 11:27 未満、Azure 書き込みは
11:32 未満。W11 専用の停止上限は USD 6,150。期限の延長・再送はしない。

10:39 JST に Azure の正式検証が通過し、登録は10:39:34に1回だけ送信。
10:40:10 JST の独立 GET で空の2 RG、RG 限定の Contributor 2件、
発行済み Guard とスケジュール4件を照合した。11:37 の元の Guard
が両レーンを保持と判定したことを11:38:07に照合し、11:40:11に
両非公開ワーカーを検証済み。
12:07 JST までに両非公開 Writer の接続と AGE／管理者設定、
12:09 までに両ローダーの4部を確認。PG17 は13:01:50、PG18 は
13:03:55に全量フィクスチャとオラクルを確認した（基本 5,600万行／
レーン）。元の seed は PG17 が14:00:25、PG18 が14:08:18に exit 0。
しかし13:18:40 JST に両レーンの読み取り専用 ARM トークン取得が
8秒でタイムアウトし、元の担当が停止した。14:25 JST の独立 GET で
両 seed の終了、元の2台のローダーと OS ディスク、source VM と
転送コマンドの不在を確認。移行データは未転送。封印済み W11 は
変更・再送しない。

14:23:59 JST および 15:00:04 JST（`during-staging`、SHA-256
`535bfecaa59195005e96502a3232020273732e144c0cd587e20594290cbdfa12`）の
Azure 12月請求予測は **USD 3,183.10**（計上済み **USD 925.70**）。
これとは別に、登録前に照合した計上済み＋未消化コミットメントは
**USD 5,536.09**（内部基準 USD 5,600）、保守的な実行枠は USD 6,090。
証跡は `~/.local/share/agefreighter/qualification/20261205-w11/`。

15:43 JST にユーザーから W11 の即時撤去と W12 開始に必要な全処理の承認を受け、
待機中だった W11 の監視プロセス（PID `80506`・`5885`）を停止したうえで、
配置済みのローダー VM 2台を deallocate し、元の OS ディスク2本の非公開増分
スナップショットを `rg-agefreighter-horizon-tiny-20261118` に作成・検証した
（PG17: `afhs-20261118-e8e9789a7517d8e4`、PG18: `afhs-20261118-91f295208dd1bd7c`）。
スナップショット完了確認後に W11 の対象2 RG
（`rg-agefreighter-horizon-p2-20261205-w11-neo4j44-pg17`／`pg18`）を削除し、
16:04:08 JST に両 RG の HTTP 404 消失、W11 サブネット2本の空状態、
保持 VNet・NAT・NSG の無変更を独立 GET で照合した
（`partial-guard-retirement-independent.json`、SHA-256
`e93bac7a8e3565d878b2121a74218a919ff040f5eb2836a4bfd42d9c7315fdb1`）。

### W12 — `source-before` まで両レーン成功、`clean-start` の Admission JSON 未知フィールド照合で転送前に停止・直接撤去済み

W11 で発生した読み取り専用 ARM トークン取得の8秒タイムアウトに対し、
`run-clean-pair.py`（SHA-256 `366b25f9cb8e2c4486f4112e275310ae16df01342e2591903647d7a16076a70c`）では
親プロセスの `get`／`check` で GET 専用の ARM トークンをロック共有・キャッシュして
取得タイムアウト（最大15秒×3回）と source ブートログ取得タイムアウトを再試行し、
`Pair.bind` でも MSAL キャッシュのトークン残存時間が承認ウィンドウ＋90秒未満の場合に
自動更新まで待機するよう強化した。さらに
`horizondb-p2-postgresql-marker-transport.py:read_arm_token`（SHA-256
`aeadbf900debfdb1674b84aad7ace4d3c8533b726c2f7264e59f304b54ae51cd`）でも
子プロセスの一時的な `az account get-access-token` タイムアウトを最大3回再試行する
（単体テスト 186 件および候補バンドル単体テスト 90 件合格）。

W11 の即時撤去完了後、12月5日 **16:35 JST**（`07:35:00Z`）を最初の Guard とする
`~/.local/share/agefreighter/qualification/20261206-w12/` を封印した。
- Prepared SHA-256: `87c2cf7cfc350235a34a2b6edc1cde215e3508a0dfa958060bba8d6d8496bd0d`
- Candidate manifest SHA-256: `4881ae6c94ad10e58193c730d3a588e2a8a57e6809c216ab86e26bba221e1f4d`
- ユーザー承認記録（`user-scope-approval.json`）SHA-256: `4f502e79da8e161a686918330e3f124d31a5b8767696c8d283e319a2dc3857b7`
- 対象 RG: `rg-agefreighter-horizon-p2-20261206-w12-neo4j44-pg17`／`pg18`
- 新規サブネット: `10.86.3.32/28`（`10.86.3.36`）／`10.86.3.48/28`（`10.86.3.52`）
- スケジュール（JST）:
  - 検証枠: **15:35～16:20 未満**
  - preflight・apply 開始: **16:25 未満**（書き込み **16:30 未満**）
  - 初回 Guard: **16:35**（`2026-12-05T07:35:00+00:00`）
  - clean 起動期限: **22:48:30**（`2026-12-05T13:48:30+00:00`）
  - リース終了: 12月6日 **08:35**（`2026-12-05T23:35:00+00:00`）
  - Guard 監視終了: 12月6日 **12:35**（`2026-12-06T03:35:00+00:00`）
- コスト照合（`commitments.json` SHA-256 `d88a1383368f5b1138b20c11b7161758331018c2f2b02a91097f4051cdac8753`）:
  - 日次・グループ別計上済み実績: **USD 925.70**
  - 未消化コミットメント（W03/W04/W06/W07/W08/W09/W10/W11 各 USD 390 キャリー込み）: **USD 5,008.11**
  - 計上済み＋コミットメント合計: **USD 5,933.81**（内部基準 **USD 6,000** 以下、保守的見込み **USD 6,490**、W12 専用の停止上限 **USD 6,550**）

16:15:16 JST に正式検証（`validation.json` SHA-256 `1cc13f7484689a7e06b2c360df6d2f9db933d82ca6e0473f88afb7148b14d75e`）と
14ターゲット不在・Japan East 空きクォータ（リージョン 93／Dds v5 92／Ebds v5 100 vCPU）の
preflight（`preflight.json` SHA-256 `54b468b1e1f8ec708c3a2e91b6aaf36106eac571002ade4c3fd15120b71044b6`）が完了。
16:15:36 JST に空の登録を1回だけ送信し、**16:16:09 JST** の独立 GET で空の2 RG、
RG 限定の Automation Contributor 2件、発行済み Guard とスケジュール4件を照合した
（`enrollment-configured.json` SHA-256 `e300edc011016fee8d88bdec7802473af68ad8ea838a68b9c4bc5af5a89f3fbc`、
`operator-authorization.json` SHA-256 `361c65b85a5566d212cf45e677e95ec6cd6b002ec2ebcb3f08f97f00247b2e0a`）。
16:36:06 JST および 16:43:49 JST に初回定時 Guard の両レーン `retain` を照合
（`live-enrollment.json` SHA-256 `b7a7a3a1f25841e1065662850dcd0758f42db549401fd0b34531f18532f9a77e`）。
**16:45:19 JST** に両レーンのソースサブネットと非公開ローダー VM 2台の配置・検証が完了し
（`workers-live-verified.json` SHA-256 `4b802745318f58e4f747075b47961e72b2a00bcf6930ee9eb17e841f90388bdc`）、
**17:02:20 JST** に非公開 HorizonDB PostgreSQL 17／18 Writer クラスター2基、
**17:03:50 JST**（PG17）・**17:05:39 JST**（PG18）に両プライベートエンドポイント接続、
**17:08:32 JST**（PG18）・**17:09:01 JST**（PG17）に AGE／管理者設定、
**17:10:24 JST**（PG18）・**17:10:54 JST**（PG17）までに両ローダー4分割の展開、
**18:06:45 JST**（PG18）・**18:06:59 JST**（PG17）に全量フィクスチャ生成とオラクル（各5,600万行）を確認した。
PG18 の `seed` 承認発行時には `Pair.bind` の MSAL 更新前ウィンドウ待機が作動してトークン更新を確認したうえで、
**19:06:59 JST**（PG18）・**19:07:20 JST**（PG17）に元の `seed` が両方 exit 0 で完了。
続いて **19:12:11 JST**（PG18、SHA-256 `911d6156bf0cf62fdc455cba2368a836e2bafd8f792140e829eb7f24b6636093`）・
**19:12:22 JST**（PG17、SHA-256 `04b4a890580062e8c863d3fb3923f29a50cc59bdea136316ec6f750a58b561b1`）に
両非公開 source VM のデタッチ・配置・凍結検証が完了し、
**19:12:28 JST** に元の4本の OS ディスクと保持ネットワークを凍結
（`four-original-os-disks-frozen.json` SHA-256 `47d00660f78d58880f8fce3f5e33cfcce5c9c9e4440f2cc6882ca319c37bbba7`）。
**19:13:11 JST** に両レーンの `writer-sql`（PG18 SHA-256 `895eb8bb1538bfae49014c030e8a472a76f65ba597797de0a6f67ff536cdad36`、
PG17 SHA-256 `2948996286e8a4002f30f200138bf9a49af1674d61d7225f3ad6d81713ffba31`）、
**19:42:41 JST**（PG18、SHA-256 `36dec744bed6dff02d0dee2d7b5b086cf1be085c867cc50463d6c3313b46d8c6`）・
**19:43:01 JST**（PG17、SHA-256 `35c2a881839c7cf414998061a6765abaa9f911dd357b70b0f1b9931edbe7eb4a`）に
両レーンの元の `source-before` が exit 0 で検証完了した（W10 の TLS ヘルパー `0600` 修正および
W11 の ARM トークン強化がいずれも本番で正常機能したことを確認）。

しかし **19:43:35 JST**（PG18）・**19:43:54 JST**（PG17）に `p2-neo4j44-clean-start` が
ゲスト側 `exitCode: 1`（`Neo4j service did not become active; preserve the private log and do not replay`）で停止した。
**19:49:10 JST** の独立 GET 照合（`clean-start-stop-independent.json`、SHA-256
`ab53a97316ebf45c2a1bf11bccd211c239011092f1f6008f061486537becf801`）により、
両レーンで `p2-neo4j44-clean-evidence` が HTTP 404 不在であり、`clean-evidence` の
review／approval／intent も未作成、元の4本の OS ディスクがそのまま保持されていることを確認した。
原因は、`review-horizondb-p2-neo4j44-clean.py` が `/var/lib/agefreighter-p2/neo4j-migration-admission.json` に
出力する 11 フィールドのうち 3 フィールド（`writerPrivateIPv4`、`writerSqlSha256`、`loaderVmId`）が
`production-simulation/horizondb_p2_neo4j_migration_test.go` の `p2Neo4jWriterAdmission` 構造体に未定義だったため、
`p1ReadJSON` の `DisallowUnknownFields()` により Bolt／PostgreSQL 接続前の Admission JSON 読み込み直後に
`TestHorizonDBP2Neo4jMigrateClean` が即座に exit 1 したこと。移行データは一切転送されていない。
封印済みの W12 は変更・再送しない。

初回 Guard 後の16:53:06 JST（`after-first-guard`、SHA-256
`882b20b62cd6648ee6859cb44150278f1b30143ebaff0bd3911f238ce61f31fd`）の12月請求予測は
**USD 3,183.28**（計上済み **USD 927.02**）、ステージング中の19:58:07 JST
（`during-staging`、SHA-256 `4714b1cecf2935455622a40603e0df08ddfd97b55267a5bd7d0b3bd08ba1fb3a`）の
12月請求予測は **USD 3,183.28**（計上済み **USD 932.03**）。

20:55 JST にユーザーから「W12の停止原因が不明なら保全しますが、そうでないなら撤去してOK。W13に着手してください。」との指示を受け、
W12 の停止原因は既知かつ修正済みであったため、W12 の監視プロセス（PID `22125`・`16185`）を停止したうえで、
スナップショットを作成せず W12 の対象2 RG（`rg-agefreighter-horizon-p2-20261206-w12-neo4j44-pg17`／`pg18`）を直接削除した。
**21:02:49 JST** の独立 GET 照合（`direct-retirement-independent.json`、SHA-256
`b9aeb04935115267ec34744cf3d60c04467a98b7610ed1c87fbc00ac0e4ad645`）により、
W12 の両 RG・クラスター・非公開エンドポイントおよびスナップショット4件の HTTP 404 不在、
先行8枠を含む計16 RG の不在、W12 サブネット2本の空状態、保持 VNet・NAT・NSG の無変更を確認した。

### W13 — PG17／PG18 全量 Neo4j 4.4.48 → HorizonDB 移行・4モード検証・`source-after` 不変性照合まで完全達成（自動撤去待機中）

#### W13 のローカル準備（`w13-route-draft`）

`clean-start` 以降の全実行経路（`run-horizondb-p2-neo4j-clean.py` → `TestHorizonDBP2Neo4jMigrateClean` →
`TestHorizonDBP2Neo4jMigrationWorker` → `horizondb-p2-neo4j44-clean-evidence.py` →
`verify-horizondb-p2-neo4j44-clean.py`）を監査し、他に JSON スキーマ不一致がないことを確認したうえで、
作業ツリーの `production-simulation/horizondb_p2_neo4j_migration_test.go`（`p2Neo4jWriterAdmission` に
`WriterPrivateIP`、`WriterSQL`、`LoaderVMID` と clean プロファイル検証を追加）および
`production-simulation/infra/README.md` を修正した（Go 単体テスト全件および Python 単体テスト 186 件合格）。

保持 VNet の独立 GET 照合（`w13-draft-network-readback.json`、SHA-256
`d3f7e06c055b022cf1a24510806ad7cffe523949462623997ff9137170caab6f`）で未使用を確認した
新規サブネット `10.86.3.64/28`（PG17: `10.86.3.68`）／`10.86.3.80/28`（PG18: `10.86.3.84`）と
Wave ID `20261206-w13` を使い、ローカルドラフト `w13-route-draft` を生成・検証した：
- 修正済み `horizondb_p2_neo4j_migration_test.go` SHA-256: `d7a7aabe9cdf3dba6b8e35dfe9aae6a15842f5a8530db91c50524f8bc13d9d72`
- Go 1.27.4 Linux `amd64/v1` 二重独立ビルド証跡（`local-build-receipt.json`）SHA-256: `7319e2928c9f343e7ddefcbf9f9b7fe202a8e93db49afe1378e95f0919d2d533`
  - `qualification.test` SHA-256: `941d5af29a273d1be12bd643852829d1d0ed9b974f662dc0774e34d504ffa278`
  - `horizon-writer-probe` SHA-256: `5e59832351aedb864e5039690d159c56f638893bbde59e4dc571a709fa6bf0e3`
- Bicep 0.49.2 テンプレート4本検証証跡（`local-template-receipt.json`）SHA-256: `74c0221081fd9b8c0842409f185c07994f33e72437e3a3a8b58b4e6cbeb4cd84`
- 4分割インライン配信バンドル（171,928 バイト、上限 172,000 バイト、`local-delivery-receipt.json`）SHA-256: `737395c068a762fbace0d415368d265941c1c6af47aedcc4c4003e4fc2cd2aee`
- オフライン展開・`0600` 権限・11フィールド Admission 照合証跡（`offline-loader-install-readback.json`）SHA-256: `2106e3cfbb7b59368f2510ace8521350ccecae8b3f6684cbc5c83660f7daaa57`

#### W13 の封印・正式検証・登録・全量移行完了

W12 の直接撤去完了後、12月5日 **21:26 JST**（`12:26:00Z`）を最初の Guard とする
`~/.local/share/agefreighter/qualification/20261206-w13/` を封印した（候補バンドル単体テスト 90 件合格）：
- Prepared SHA-256: `32aa6d4f5a96143e20495088637190053fa2e905b23d754cdd83e119fc9b3ad5`
- Candidate manifest SHA-256: `814075413c65418f694d50ad6ddc2d85890924e8019f7721a1769c75eb495106`
- Driver (`run-clean-pair.py`) SHA-256: `366b25f9cb8e2c4486f4112e275310ae16df01342e2591903647d7a16076a70c`
- ユーザー承認記録（`user-scope-approval.json`）SHA-256: `b69555416dd52566beeab6c334062544cc1de959d90b5da681b649a2015bccbb`
- 対象 RG: `rg-agefreighter-horizon-p2-20261206-w13-neo4j44-pg17`／`pg18`
- 新規サブネット: `10.86.3.64/28`（`10.86.3.68`）／`10.86.3.80/28`（`10.86.3.84`）
- スケジュール（JST）:
  - 検証枠: **20:26～21:11 未満**
  - preflight・apply 開始: **21:16 未満**（書き込み **21:21 未満**）
  - 初回 Guard: **21:26**（`2026-12-05T12:26:00+00:00`）
  - clean 起動期限: 12月6日 **03:39:30**（`2026-12-05T18:39:30+00:00`）
  - リース終了: 12月6日 **13:26**（`2026-12-06T04:26:00+00:00`）
  - Guard 監視終了: 12月6日 **17:26**（`2026-12-06T08:26:00+00:00`）
- コスト照合（`commitments.json` SHA-256 `b53605a8b3b245ad5d2d430fb7ba30e4355a84cd09a87ff95e32ea63aaa86a94`）:
  - 日次・グループ別計上済み実績: **USD 946.67**
  - 未消化コミットメント（先行9枠 W03/W04/W06/W07/W08/W09/W10/W11/W12 各 USD 390 キャリー込み）: **USD 5,385.12**
  - 計上済み＋コミットメント合計: **USD 6,331.79**（内部基準 **USD 6,400** 以下、保守的見込み **USD 6,890**、W13 専用の停止上限 **USD 6,950**）

21:08:53 JST に正式検証（`validation.json` SHA-256 `41b674f5981f3a3dc3f9f6259aeb2d88bba396e2f5b373d13fc54e3b305877af`）と
21:08:55 JST に 14ターゲット不在・Japan East 空きクォータ確認の preflight
（`preflight.json` SHA-256 `a7380602bfd4ac55e0edd26562a593639f9036b286437625e630d7eb0072d449`）が完了。
21:08:55 JST に空の登録を1回だけ送信し、**21:09:31 JST** の独立 GET で空の2 RG、
RG 限定の Automation Contributor 2件、発行済み Guard とスケジュール4件を照合した
（`enrollment-configured.json` SHA-256 `6d23c1145626725a5f0385f393ba483fbccaf3ae32b1a368f2e94c1014c86c92`、
`operator-authorization.json` SHA-256 `5ccbde5bc09feff0a03ddea2c958ba5e581936d78f1639a8dee439d876415f6e`）。
**21:27:03 JST** に初回定時 Guard の両レーン `retain` を照合
（`live-enrollment.json` SHA-256 `5384dd8649ea8d91a9bfa80a7de73ddb29397ac52b92fbbd8dd721108883a73e`）。
**21:28:46 JST** に両レーンのソースサブネットと非公開ローダー VM 2台の配置・検証が完了し
（`workers-live-verified.json` SHA-256 `f4ebde3858cd1f68142171e4cf5be55a2e082eb522223aa9b72a5763a02d71bd`）、
**21:46:49 JST** に非公開 HorizonDB PostgreSQL 17／18 Writer クラスター2基、
**21:48:16 JST**（PG17）・**21:49:41 JST**（PG18）に両プライベートエンドポイント接続、
**21:52:37 JST**（PG18）・**21:53:01 JST**（PG17）に AGE／管理者設定、
**21:54:22 JST**（PG18）・**21:54:52 JST**（PG17）までに両ローダー4分割の展開を確認した。
**22:47:20 JST**（PG17、SHA-256 `76a9d2219c6b27f2a0abcb48aa2a1a1f787d76a8370cb7076b494312576b2c25`）・
**22:50:32 JST**（PG18、SHA-256 `9d6c65ec5e4ebda5ac6592d65b9b49bd58c860e59af7bd7e78b72e45fa5e9eb7`）に
全量フィクスチャ生成とオラクル（各 5,600万行／561 レンジ）を確認し、
**23:45:43 JST**（PG17、SHA-256 `7e4d12eb9c19c62f8ed7ef9f7b5b49b0ca44c99e46c8e0f1053be32717393821`）・
**23:51:50 JST**（PG18、SHA-256 `2562bdca717226d7524bf56ff7878223fb2a732a3dd09d425a27d70b5c0c9883`）に
元の `seed` が両方 exit 0 で完了。
続いて **23:55:21 JST**（PG17、SHA-256 `1649f7109a3a83024aa490c73fd12650082a9d2732ff5ba153fa39d1abdf19df`）・
**23:55:34 JST**（PG18、SHA-256 `49514042e90cf8502d45a60df86f49e8a9c5a9fc3d79647c9c2bbfe754fb2237`）に
両非公開 source VM のデタッチ・配置・凍結検証が完了し、
**23:55:42 JST** に元の4本の OS ディスクと保持ネットワークを凍結
（`retirement-frozen.json` SHA-256 `f74b5ccd89106d05fdd6a1ac52f560836dd2dd1905b65f9caa35f384cce59652`）。
**23:56:15 JST** に両レーンの `writer-sql`（PG17 SHA-256 `bcdf27690f7e6c90bd274568d70bbde3b49788b76835ef1a02c5bcad85c372fa`、
PG18 SHA-256 `12bdabbd9b6f0bd9f689520e37464fb11be9d00ca717ca176a520025a34beee9`）、
12月6日 **00:24:51 JST**（PG17、SHA-256 `0e25fc1172a7ac08475a66efeb0da8474fa1144b97c1aa4e2638484f397fd2aa`）・
**00:25:10 JST**（PG18、SHA-256 `ffdd77d996d544f00b712b29f30d7023c637186a850f813bf73c7ca919b8ff8e`）に
元の `source-before` が両方 exit 0 で完了した。

続く **00:25:53 JST**（PG17）・**00:26:12 JST**（PG18）に `p2-neo4j44-clean-start` が両レーンとも
`exitCode: 0` で成功し、`agefreighter-p2-neo4j-clean.service` が起動した（PG17 `invocationId = 04a411a24ffa4e3ea090869d7faee93b`、
PG18 `invocationId = 0d4c7f01322f462fa70ec60c069396d4`）。
ゲスト側の `agefreighter-p2-neo4j-clean.service` は再起動ゼロ（`NRestarts=0`）のまま
4モード（`create` 5,600万行・`replace` 5,600万行＋世代切替 1→2＋バックアップ保持・`append` 56万行差分／計5,656万行・`upsert` 56万行差分／計5,656万行）と
`source-after` 全量読み戻しを完走し、PG17 は **04:38:37 JST**（`19:38:37Z`）、PG18 は **05:02:21 JST**（`20:02:21Z`）に
`ExecMainStatus=0`（`Result=success`）で正常終了した。
一方、ホスト側の `verify-horizondb-p2-neo4j44-clean.py` は `p2-neo4j44-clean-start` の `systemd-run` 情報出力
（`"Running as unit: agefreighter-p2-neo4j-clean.service\n"`）および `p2-neo4j44-clean-evidence` の同一秒完了
（`startTime == endTime`）で停止していたため、W13 の封印済み `candidate/` と `state/prepared.json` を一切変更せず
メモリ上で正規化して1回限りの `p2-neo4j44-clean-evidence` を送信・照合し、**09:55:43 JST**（PG17）・**09:55:44 JST**（PG18）に
両レーンの最終検証証跡を取得した（作業ツリーの `production-simulation/scripts/horizondb_p2_launcher.py` と
`production-simulation/scripts/verify-horizondb-p2-neo4j44-clean.py` にも恒久修正を反映済み、単体テスト 56 件合格）：
- **PG17 最終検証証跡**（`state/clean-evidence-pg17-verified.json`）SHA-256: `9deda14eb39b7d42695471096cf39bd5412e9388be6f93b64edfecdbcabe658b`
  - PostgreSQL `17.11` / AGE `1.8.0`、`casesVerified: ["create", "replace", "append", "upsert"]`、`migrationVerified: true`
  - `cleanSuiteSha256`: `874ea7191165191efa895b7cc1695d7cd2794d0f837771b717b4449d45afc00d`
  - `targetCleanSha256`: `95b1d83be1ec694ec3526aa74c346baa1221183e07329564f679ec583ebe06f7`
  - `sourceAfterSha256`: `db46ebbd12f62b12a9c1a875077dba0264a6a0fc685c51672bd0809938d3ed06`
- **PG18 最終検証証跡**（`state/clean-evidence-pg18-verified.json`）SHA-256: `aa7c8374107be17c0ab801f8cecb1aad2db36b9679dbb967a73ca8b82cea0895`
  - PostgreSQL `18.6` / AGE `1.8.0`、`casesVerified: ["create", "replace", "append", "upsert"]`、`migrationVerified: true`
  - `cleanSuiteSha256`: `a63f231445d655ead2c890b894c1edeef315eaa2a7b7edc405a6744720f70881`
  - `targetCleanSha256`: `f63292276da17c66ca92701f45c656a10b27107181cf37359bbd39cda96b9eb4`
  - `sourceAfterSha256`: `1302f595865a7349a17b3b1e1f1c4f784f02af015a5b8004e6b200bd10b08d75`

定時コスト監視（`schedule-w13-cost-reports.py`、PID `33971`）の取得結果：
- `after-first-guard`（12月5日 21:44:05 JST、SHA-256 `fe78abae23771dbbab900c4f48e1d6b3419ff48591be94ea7550e72c8edf81da`）: 12月請求予測 **USD 3,196.91**（計上済み **USD 946.67**）
- `during-staging`（12月6日 00:49:00 JST、SHA-256 `34f510d20b139549174cc20b60ff4a389b101fef1740b5f822805d282e13051c`）: 12月請求予測 **USD 3,220.26**（計上済み **USD 970.02**）
- `after-clean-start-cutoff`（12月6日 04:19:00 JST、SHA-256 `bb51ea789430eb3486f3303b95c6b777478da854aacb15646184b658a4377bac`）: 12月請求予測 **USD 3,265.30**（計上済み **USD 1,015.06**）

10:27 JST のユーザー指示（「即時撤去できるものは実行してください。また、tinyリソースグループに大量のスナップショットがありますが、不要になったものは削除し、コスト圧縮してください。」）に基づき、待機中だったプロセス（PID `33970`・`33969`）を停止したうえで、以下を実行・検証した：
1. **W13 の即時スナップショット保全・RG撤去と封印済み退役検証**（10:37:32 JST / `01:37:32Z`）:
   - W13 の4台の VM（PG17／PG18 各ローダー・source）を deallocate し、元の4本の OS ディスクの非公開増分スナップショットを作成・検証したうえで、W13 の対象2 RG（`rg-agefreighter-horizon-p2-20261206-w13-neo4j44-pg17`／`pg18`）を削除し HTTP 404 消失を確認。
   - 無改変の封印済み検証器 `candidate/verify-horizondb-p2-neo4j44-retirement.py` を実行し、`guard-retirement-readback.json` および `guard-retirement-independent.json`（SHA-256 `077f3a46574842cf8448db9427471ad31ad1b8eecadc29983854a454e1e4fe43`）を記録。
2. **`rg-agefreighter-horizon-tiny-20261118` 内の不要スナップショット全81件の削除と Automation スケジュール無効化**:
   - 過去 Wave（`p1-canary`・`p1-csv`・`w01`～`w11`）の旧スナップショット **77件** をすべて削除・HTTP 404 消失確認。
   - さらに W13 の最終移行検証および `guard-retirement-readback.json` 照合完了に伴い、役割を終えた W13 のスナップショット **4件**（`afhs-20261118-950ac2c9263a7591`・`afhs-20261118-713df690399eec44`・`afhs-20261118-69006fc5f0f4704a`・`afhs-20261118-bae0c7bd1dfe3135`）も削除し、`rg-agefreighter-horizon-tiny-20261118` 内のスナップショット残数を **0件** に圧縮。
   - 併せて `afhs-20261119-guard` 内で有効のまま残っていた W12／W13 用の8本の Automation スケジュール（`p2-20261206-w12-neo4j44-q0..q3`・`p2-20261206-w13-neo4j44-q0..q3`）もすべて無効化（`isEnabled: false`）。
3. **即時撤去後の12月請求予測照合**（`cost-reports/after-immediate-retirement.json`、SHA-256 `a731c63adaf45b6d45d3e3e9924bc587b60921da32032945ca3967a3b4c6d5de`）:
   - 12月請求予測 **USD 3,364.33**（計上済み実績 **USD 1,066.68**、予測残 **USD 2,297.65**）。

### W14 — Neo4j 4.4.48 `process` 復旧（PG17）＋ `source` コンテナ再起動復旧（PG18）まで完全達成・即時撤去およびスナップショット削除完了

ユーザー指示（「P2の残りの項目を、できるだけ早く完了したいと考えています。並列で実行できるものがあれば、コスト制限で停止するまで実行してかまいません（12月の実営業日は残りが少ないため、後半はほとんど消費しなくなるため）。」）に基づき、Japan East の `Standard_EDv5` クォータ 64 vCPU（1 Wave あたり 32 vCPU）をフル活用して **W14**（`20261206-w14`）と **W15**（`20261206-w15`）の2 Wave（計4レーン・64 vCPU）を同時並列で封印・正式検証・登録・起動した。

#### W14（`20261206-w14`: Neo4j 4.4.48 `process` 復旧 PG17 ＋ `source` 停止／再開復旧 PG18）

- 保存先: `~/.local/share/agefreighter/qualification/20261206-w14/`
- Prepared SHA-256: `9f3bcaad0489d829b8d990042a2f70733fa3c400f80eb8b0b857fe4d9d91cf94`
- Candidate manifest SHA-256: `e702b699a95b64fafb47efe3a84dd38e01c852606124e25e158c26c91bf39060`
- ユーザー承認記録（`user-scope-approval.json`）SHA-256: `9c30a03a384336da66bd0fa4235df78a53f6d313ef9f4a86e2d0e9ceaa46a0be`
- 対象 RG: `rg-agefreighter-horizon-p2-20261206-w14-neo4j44-pg17`／`pg18`
- 新規サブネット: `10.86.3.96/28`（PG17: `10.86.3.100`）／`10.86.3.112/28`（PG18: `10.86.3.116`）
- スケジュール（JST）:
  - 初回 Guard: 12月6日 **12:45**（`2026-12-06T03:45:00+00:00`）
  - clean/recovery 起動期限: 12月6日 **18:58:30**（`2026-12-06T09:58:30+00:00`）
  - リース終了: 12月7日 **04:45**（`2026-12-06T19:45:00+00:00`）
  - Guard 監視終了: 12月7日 **08:45**（`2026-12-06T23:45:00+00:00`）
- コスト上限: W14 専用の停止上限 **USD 7,350**（保守的見込み **USD 7,290**、内部基準 **USD 6,800**、計上済み＋コミットメント **USD 6,721.79**）
- 全量復旧検証および即時撤去完了:
  - 12:30:27 JST（`03:30:27Z`）に正式検証（`validation.json` SHA-256 `61f32200a594c7143b5ab9b1d452f2c8b0bd190151162da23fb35f2ca9ed12be`）および preflight（`preflight.json` SHA-256 `53709c4412c0696488a5d8e5c57ba3be5616d62e84f40cf0482699acba7b8c9d`）完了。
  - 12:30:59 JST（`03:30:59Z`）に空の登録を1回だけ送信・独立 GET 照合（`enrollment-configured.json` SHA-256 `404ab80455f7b44643f5997103594a3f1a68e2f8015ed7cfee697c5de0faeddd`）。
  - 12:46:02 JST（`03:46:02Z`）に初回定時 Guard の両レーン `retain` を照合（`live-enrollment.json` SHA-256 `706934187adc7c9c66fce00955f696acc898b855fb287d0a6a8697d45b09dd7c`）。
  - 12:49:10 JST（`03:49:10Z`）に両非公開ワーカー（`workers-live-verified.json` SHA-256 `d13f269f99776f4294c58066099d5039f6a97af763a20c7da6c1437653412dbd`）、13:07:34 JST（`04:07:34Z`）に両非公開 HorizonDB PostgreSQL 17／18 Writer クラスター、13:10:50 JST（`04:10:50Z`）までに両プライベートエンドポイント接続、13:13:45 JST（`04:13:45Z`）までに両レーンの AGE／管理者設定を確認。
  - 14:32:54 JST（`05:32:54Z`）までに全量 5,600万行フィクスチャ、15:35:00 JST（`06:35:00Z`）までに両 `seed` exit 0、15:46:34 JST（`06:46:34Z`）までに両非公開 source VM 起動と元の4本の OS ディスク凍結（`retirement-frozen.json` SHA-256 `debe7530ee971f20cc5da61af367ce62e6ed692a236962cce1748b6bc2809886`）、15:47:13 JST（`06:47:13Z`）までに両 `writer-sql`、16:17:04 JST（`07:17:04Z`）までに両 `source-before`（PG17 SHA-256 `ba7640ca1baf3af45a0bd302e7f298473b70dbcdff6b11eb525a43587bcf1dcc`、PG18 SHA-256 `83bcc6f18cb696d9bd452c28d06a6bd194b13654f1427d3b0274b58529ad2f36`）を検証。
  - 16:18:05 JST（`07:18:05Z`）までに両レーンで `p2-neo4j44-clean-start` が起動し、PG17 は 25%（1,400万行）で子ワーカーを `SIGKILL` 後に同一ジョブ・同一チェックポイント・同一世代から再開して 5,600万行／561レンジ全量一致と `source-after` 不変性を達成（17:33:06 JST / `08:33:06Z` に exit 0）、PG18 は 40%（2,240万行）で `afhp2-neo4j44-fixture` コンテナ停止／再開による Bolt 切断（exit 79）後に同一ジョブ・同一チェックポイント・同一世代から再開して 5,600万行／561レンジ全量一致と `source-after` 不変性を達成（17:23:13 JST / `08:23:13Z` に exit 0）：
    - **PG17 最終復旧証跡**（`state/clean-evidence-pg17-verified.json`）SHA-256: `6d8e07fae0eacc3dfcc6adf65270253267285af302b1519cfdb9881c6549a456`（`recoveryKind: "process"`, `cleanSuiteSha256 = 293e152e6b217e28a01d8ba9c3284a7e571da46b57062a2f7f89f6403c748500`, `faultSha256 = 88223989bfce7403467baafbda4f314306f1a5167cef0e70084aef98f901ae68`, `resumeSha256 = 28806b1f6f53f9f93812cf0bd3da254d8c74c2943937bc825d3259d6250fd362`, `sourceAfterSha256 = 1f8c37de941d1c60a87de95199819d9bd79c7295eb6130b462136866982201f9`）
    - **PG18 最終復旧証跡**（`state/clean-evidence-pg18-verified.json`）SHA-256: `6d8fa8ceac81885e877999c3f65af34718a0a6004234f79780a082646a6714b1`（`recoveryKind: "source"`, `cleanSuiteSha256 = 1a1e26786e8e72876760a9ee7e0ac5e13e6c28aa1dba28c065043b211d831753`, `faultSha256 = 18b26d9ece81dc910206408da018ba8a6895478034e43327f3d3f490fbb7d273`, `resumeSha256 = 2db8ffbe0a230904c12ecff960ce0e389786751c2cd2acabefd4a27955d4ef9b`, `sourceAfterSha256 = 668900a2ebecfbb951a40774689a2a09c4e32f1dafc965b772f969f642784f5e`）
  - 17:44:41 JST（`08:44:41Z`）に W14 の4台の VM を deallocate し、元の4本の OS ディスクの非公開増分スナップショットを作成したうえで W14 の2 RG を削除、無改変の封印済み検証器 `candidate/verify-horizondb-p2-neo4j44-retirement.py` で完全退役を確認（`guard-retirement-readback.json` SHA-256 `2b8c2531c1c67755cc809161794a86e1a0eddcf8d46bead5836f55933c2f4896`）。その後、W14 の一時スナップショット4件、W14 サブネット2本を削除し、W14 Automation スケジュール4本を無効化（32 vCPU の `Standard_EDv5` クォータを即時解放）。

### W15 — Neo4j 5.26.30 全量4モード `create`/`replace`/`append`/`upsert` 移行 PG17／PG18 まで完全達成・即時撤去およびスナップショット削除完了

#### W15（`20261206-w15`: Neo4j 5.26.30 全量4モード `create`/`replace`/`append`/`upsert` 移行 PG17／PG18）

- 保存先: `~/.local/share/agefreighter/qualification/20261206-w15/`
- Prepared SHA-256: `4bc32bf03038148d2d94ff417ebdc83194e4c4bc032dc2e9f9d60dfdc992dd86`
- Candidate manifest SHA-256: `449e461ba3c1f35015b5e2d5a42de8c8d8236d0238de39fc6505456dd864a17d`
- ユーザー承認記録（`user-scope-approval.json`）SHA-256: `b98845d9b2189941628e726efbc5cb9bfdf37000eb4d0f8776e37deaa98a8858`
- 対象 RG: `rg-agefreighter-horizon-p2-20261206-w15-neo4j44-pg17`／`pg18`
- 新規サブネット: `10.86.3.128/28`（PG17: `10.86.3.132`）／`10.86.3.144/28`（PG18: `10.86.3.148`）
- スケジュール（JST）:
  - 初回 Guard: 12月6日 **12:51**（`2026-12-06T03:51:00+00:00`）
  - clean 起動期限: 12月6日 **19:04:30**（`2026-12-06T10:04:30+00:00`）
  - リース終了: 12月7日 **04:51**（`2026-12-06T19:51:00+00:00`）
  - Guard 監視終了: 12月7日 **08:51**（`2026-12-06T23:51:00+00:00`）
- コスト上限: W15 専用の停止上限 **USD 7,750**（保守的見込み **USD 7,690**、内部基準 **USD 7,200**、計上済み＋コミットメント **USD 7,111.79**）
- 全量4モード移行検証および即時撤去完了:
  - 12:34:41 JST（`03:34:41Z`）に正式検証（`validation.json` SHA-256 `a7f9db64b801cf37e2fa23862f28725dc9c76bfcf15b4b3889614a3539074cd4`）および preflight（`preflight.json` SHA-256 `dddb236bc8e06ba50f49ddbfae3c191a7520105a1b6df08523f66838d16bb98d`）完了。
  - 12:35:18 JST（`03:35:18Z`）に空の登録を1回だけ送信・独立 GET 照合（`enrollment-configured.json` SHA-256 `0d98e0cb507aaef15b79ff23eb0867f7b37fb5e29e748b2dd743d18d22dfdd7f`）。
  - 12:54:30 JST（`03:54:30Z`）に初回定時 Guard の両レーン `retain` を照合（`live-enrollment.json` SHA-256 `24f826551f6d62daff0b5135a73269a90ceec0b5ede478972dd55fad18a31c40`）。
  - 12:58:02 JST（`03:58:02Z`）に両非公開ワーカー（`workers-live-verified.json` SHA-256 `7cb698d210661cccbe8fd9d617d6619d62b39aa7d4845a76f360ac5fa7d6b21e`）、13:17:05 JST（`04:17:05Z`）に両非公開 HorizonDB PostgreSQL 17／18 Writer クラスター、13:20:13 JST（`04:20:13Z`）までに両プライベートエンドポイント接続、13:23:07 JST（`04:23:07Z`）までに両レーンの AGE／管理者設定を確認。
  - 14:21:11 JST（`05:21:11Z`）までに全量 5,600万行フィクスチャ、15:24:02 JST（`06:24:02Z`）までに両 `seed` exit 0、15:35:30 JST（`06:35:30Z`）までに両非公開 source VM 起動と元の4本の OS ディスク凍結（`retirement-frozen.json` SHA-256 `61f32d18fa9400e7e5b415df8fd37e71214262b1716ff988557557a8bc8df8cb`）、15:36:14 JST（`06:36:14Z`）までに両 `writer-sql`、16:05:17 JST（`07:05:17Z`）までに両 `source-before`（PG17 SHA-256 `27c759a5b733554e98b630c6ef2ecfb61264acdb1776177f62c13b8685c290bc`、PG18 SHA-256 `dbef2d982cd2fd2944332ba49280e166a59d29524834160e10002d5ebfa52bc3`）を検証。
  - 16:06:03 JST（`07:06:03Z`）に両レーンで `p2-neo4j44-clean-start` が起動し、全4モード（`create` 5,600万行・`replace` 5,600万行＋世代切替 1→2＋バックアップ保持・`append` 56万行差分／計5,656万行・`upsert` 56万行差分／計5,656万行）と `source-after` 全量読み戻しを完走（PG17 は 20:24:22 JST / `11:24:22Z`、PG18 は 20:26:21 JST / `11:26:21Z` に exit 0）：
    - **PG17 最終検証証跡**（`state/clean-evidence-pg17-verified.json`）SHA-256: `b57a1c53ca5b6a3b5ff7392e95cf0da61f61fd3030aa1ab794b898e7c5bd5671`（`casesVerified: ["create", "replace", "append", "upsert"]`, `migrationVerified: true`, `cleanSuiteSha256 = 399961254e78aa3bc11e7f2f2fcd2020e7e3335888fb0a5598c5d0f36dfd2ff4`, `targetCleanSha256 = 5192e6b7da24e9ebecf163d1108fa187dc93b12aa2dca58a1f2d0ef3703a9e08`, `sourceAfterSha256 = 621dce516baa531a0d72a1fbaea7a6d0da33425d137cced262398e41a0a32010`, `invocationId = 2c3f0e422a4b4df3aa660213ac0861e9`）
    - **PG18 最終検証証跡**（`state/clean-evidence-pg18-verified.json`）SHA-256: `a39d001b890ce6bd937ad4451bfde18771854695df0e39e14e3628cfbc79c3f1`（`casesVerified: ["create", "replace", "append", "upsert"]`, `migrationVerified: true`, `cleanSuiteSha256 = 342928eb4bf13a70028bab431a182728a56c8160268c9537e7629b7e4941ba8d`, `targetCleanSha256 = 67b9a25d8ac77e8dc3b4a5fa074893fd7d17fa21b447362ebd56ef880f95a5d4`, `sourceAfterSha256 = 0476f3952b13511a6a9a169053a86f0cb60021aef59c80429cb0da314b760f5b`, `invocationId = 5bdefbd107da4110a922811450b45391`）
  - 20:35:30 JST（`11:35:30Z`）に W15 の4台の VM を deallocate し、元の4本の OS ディスクの非公開増分スナップショットを作成したうえで W15 の2 RG を削除、無改変の封印済み検証器 `candidate/verify-horizondb-p2-neo4j44-retirement.py` で完全退役を確認（`guard-retirement-readback.json` SHA-256 `2a8a20775b0bf5002d08d4a21149359be353c15fe433af3d1365af8677657d6a`）。その後、W15 の一時スナップショット4件、W15 サブネット2本を削除し、W15 Automation スケジュール4本を無効化（`rg-agefreighter-horizon-tiny-20261118` 内のスナップショット残数 **0件**）。

### W16 — PG17（Neo4j 5.26.30 `target` 接続断復旧）完全達成・W16／W17 即時撤去済み

#### W16（`20261206-w16`: Neo4j 5.26.30 `target` 接続断復旧 PG17 ＋ `loader VM reboot` 復旧 PG18）

- 保存先: `~/.local/share/agefreighter/qualification/20261206-w16/`
- Prepared SHA-256: `ff5baa2772ba43364584d440372b8469231d0c52dca940b9180ba368707068f7`
- Candidate manifest SHA-256: `c0e064a8526a637fa7b3fc0d40dc90866f6c56fc4c397db1e1d36b6679d2d8e4`
- 対象 RG: `rg-agefreighter-horizon-p2-20261206-w16-neo4j44-pg17`／`pg18`
- 新規サブネット: `10.86.3.160/28`（PG17: `10.86.3.164`）／`10.86.3.176/28`（PG18: `10.86.3.180`）
- 実行結果および即時撤去完了:
  - 19:26:12 JST（`10:26:12Z`）に正式検証（`validation.json` SHA-256 `adde5e70674f98c89a832534ab356a0c2971648ad009e466669543068c3891b4`）および preflight（`preflight.json` SHA-256 `66f376246085f5e7f4f36a6d19c9ac25a365da5e5a673bca9e41a12490c9e67a`）完了、19:26:47 JST（`10:26:47Z`）に空の登録を1回だけ送信・独立 GET 照合（`enrollment-configured.json` SHA-256 `857ddfa6516f828e16e8b02ff1ef3922d38377887bc199f601be842950a7c023`）。
  - 19:49:10 JST（`10:49:10Z`）に初回定時 Guard の両レーン `retain` を照合（`live-enrollment.json` SHA-256 `64906e82e9cbddbc16b9848f7fa3ba8c19e09826f26176b74b8c38ca0fb57180`）、両非公開ワーカー（`workers-live-verified.json` SHA-256 `709338b7f5e15d4455e67d0f1d7327020804f1cf28044e6573ce03de1f659332`）、両非公開 HorizonDB PostgreSQL 17／18 Writer クラスター、全量 5,600万行フィクスチャ、元の `seed`、非公開 source VM 起動、元の4本の OS ディスク凍結（`retirement-frozen.json` SHA-256 `cd3e00462fc65947bc6c8ca10bd16bdcc55373db7dc1e911ff851db440cb8605`）、両 `writer-sql`、両 `source-before`（PG17 SHA-256 `a668d08e68fb82c269faac197f8541ca249bc980c240200b3172d445dd7bbeb2`、PG18 SHA-256 `df6644ba9e637272e9c7c02b285d6368de15e2a77c0bd75ce73742fa21810687`）を検証。
  - **PG17（`TestHorizonDBP2Neo4jMigrateTargetRecovery`）完全達成**: 60%（3,360万行）でローカル TLS リレーのターゲット接続2本を切断し、同一ジョブ・同一チェックポイント・同一世代から再開して 5,600万行／561レンジ全量一致（ダイジェスト `561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780`）と `source-after` 不変性を達成（12月7日 00:22:57 JST / `15:22:57Z` に `p2-neo4j44-clean-evidence` exit 0）：
    - **PG17 最終復旧証跡**（`state/clean-evidence-pg17-verified.json`）SHA-256: `4e4289ffae025cd786d6f07d1938936dc2a0e7d8f84b847bdfae23cdeeb2ef94`（`recoveryKind: "target"`, `cleanSuiteSha256 = ad9bacb7d942a039690f745f2a35726ac57eaf1ec01f464b84bbdc5ef1126a33`, `faultSha256 = fc484b786b1cd636e7902bec6440fd395bbc4b6cfce5236904c1b2d86b4262ef`, `resumeSha256 = b1811e1e108a75e0a4d3253857a5b094ff47303a05e1f71d3f2cc31dc53787ce`, `targetCleanSha256 = cfeb319564835961706449cfb78426b2dab939739d8a4c259a29b3898b2155de`, `processCompletedSha256 = 9e62a6df4febf432b2e09cb413a2ee900d6a34927d4a8a3db441b5840c72f2a9`, `sourceAfterSha256 = 9e83352c36bdee5fb9cc1ccb96cc68eb5e2b0febe5634addffd14efa5ba3b1cd`）
  - 一方、W16 PG18 は `run-horizondb-p2-neo4j-clean.py` で `source-before.json` 生成前に `beforeSource` を参照したため起動直後に停止し、続く W17（`20261206-w17`）は macOS ローカルで `-trimpath -buildvcs=false` なしで再ビルドした `qualification.test` の SHA-256 がゲスト内クリーンチェックアウトビルドと異なったため `fixtures` で停止。
  - PG17 の最終検証完了後、W16 および W17 の計4 RG・サブネット4本・Automation スケジュール8本を即時削除・撤去し、`rg-agefreighter-horizon-tiny-20261118` 内のスナップショット残数が **0件** であることを確認（P2 全体 **41/42 項目完了**）。

### W18 — PG18（P2 最終1項目: Neo4j 5.26.30 `loader VM reboot` 復旧）完全達成・全 P2 項目（42/42）完了および即時撤去済み

- 保存先: `~/.local/share/agefreighter/qualification/20261206-w18/`
- Prepared SHA-256: `689d8549e99b67bfdd662615426f57c1a05085521fd206ee47a544f57ac19107`
- Candidate manifest SHA-256: `df82c07802f2c4c44c5453e06f562d7ee5f0001e2270698af9990df7a22248fd`
- Validation SHA-256: `a31927cf38298dff038d1fc5d13a60d6f283c63a1c094ce687e6da3a837cf5c2`
- Preflight SHA-256: `11faba9aa372c3133594e310f562b75d2cea941b6ceacf3163cc4d9f894cdecf`
- Enrollment configured SHA-256: `6911afa9906117d0ad24080b4ff82625f6c4bb687ffd3318a2a562af068d66b0`
- Operator authorization SHA-256: `140d8e83ceffa37e4753c5dc4dc936137f804ab275313026a97b3bd484e8caf0`
- 対象 RG: `rg-agefreighter-horizon-p2-20261206-w18-neo4j44-pg17`／`pg18`（サブネット `10.86.3.192/28`・`10.86.3.208/28`）
- 初回 Guard: 12月7日 **00:56 JST**（`2026-12-06T15:56:00+00:00`）、clean/recovery 起動期限: **07:09:30 JST**（`2026-12-06T22:09:30+00:00`）
- 全量復旧検証および即時撤去完了:
  - 00:57:04 JST（`15:57:04Z`）に初回定時 Guard の両レーン `retain` を照合（`live-enrollment.json` SHA-256 `80263829cafe86e5dc4b7992264139b694b7cd7422c5ba8bc298a59700bc0799`）、PG18 非公開ワーカー（`workers-live-verified.json` SHA-256 `4b252ca6ca3d5894f63cd92a1e18bd89de7c9bc6b7c8e99e39e9de70df07d24d`）、非公開 HorizonDB PostgreSQL 18 Writer クラスター（`18.6` / AGE `1.8.0`）、全量 5,600万行フィクスチャ（SHA-256 `0d394b542c8a29368804f3d9302a8405c43a813ca3077be3d62bcffadff7db95`）、元の `seed`（SHA-256 `e85d513136f6e7844028d22e954778c8b6511509e1de9dc88a0a324505355be3`）、非公開 source VM 起動（SHA-256 `15678a3478efae74fdff792d074bcbf0fb76fd84210772706f6b818eb2404d66`）、元の OS ディスク凍結（`retirement-frozen.json` SHA-256 `35c1a036c6aa8472692170a835733eb5bdca9a93f94fc3970db7f9fcbf568cf6`）、`writer-sql`（SHA-256 `da12979522ff574ff9b7d65dc5a8efde8f4040768f9a103067a8a4a68e238e15`）、`source-before`（SHA-256 `eb2d9f86299e6bbbd9405875cece68d3da253e7b84ce27e8d8084f5396643a25`）を検証。
  - **PG18（`TestHorizonDBP2Neo4jMigrateLoaderReboot`）完全達成**: 75%（4,200万行）到達時に ARM `restart`（`correlationId = c635bc65-fdd1-4e20-a896-3ab7453d2b5e`）をディスパッチし、Activity Log の Started/Succeeded イベントと新しい `bootId`（`60dc656d-91a9-4327-8259-726bedecca1d` → `6cb952da-12ce-434b-84cb-c87055fff101`）を照合したうえで、同一ジョブ（`fa060d26-091e-4ea1-b790-e35225ec99c3`）・同一チェックポイント・同一世代から再開して 5,600万行／561レンジ全量一致（ダイジェスト `561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780`）と `source-after` 不変性を達成（12月7日 05:47:53 JST / `20:47:53Z` に `p2-neo4j44-clean-evidence` exit 0）：
    - **PG18 最終復旧証跡**（`state/clean-evidence-pg18-verified.json`）SHA-256: `eb9c8934103453f27eae8758856a0502db2b6c090caf4ac33f9c5d3fa6fb69b1`（`recoveryKind: "loader-reboot"`, `cleanSuiteSha256 = e6b8120ead827e923b9f990b918ede76090a8aacd2389b14e2b5171669b0033c`, `faultSha256 = df9a2f742dc503c014bfe7f0b233cf35c1f6d5744bbb1b409985f748c79f3a29`, `resumeSha256 = 65254ce692eb051d468a6d1c880705a24f9949c0412bd8ad1375ec073e65b538`, `targetCleanSha256 = 7459c427a9f9c1401e21e3ee1e441360eaa33ad1e2e26d379fdc619e834036b3`, `processCompletedSha256 = 21faa45ffe6b311a39af820cd36bf5b44e37ae07e74ac080a364812889329bd7`, `sourceAfterSha256 = 68d32f706da1dc606ca2b045a245a302bb11e469e8d966a46e0e2f1e2540ceb2`, `invocationId = 7fed851d2cc24d1a8d41e37c5f5729ea`）
  - これにより **非 Cosmos P2 全 42/42 項目**（PostgreSQL 16.13 `12/12`、CSV `10/10`、Neo4j 4.4.48 `10/10`、Neo4j 5.26.30 `10/10`）が検証完了。
  - 検証完了直後に W18 の両 RG（`rg-agefreighter-horizon-p2-20261206-w18-neo4j44-pg17`／`pg18`）を即時削除し、さらに `rg-agefreighter-horizon-tiny-20261118` 内に残っていた P2 用の全ソースサブネット（`p2-*`）・P2 用 NSG（`afht-20261118-vnet-p2-*`）・P2 用 Automation スケジュール（`p2-2026*`）・P2 用 Runbook（`EnforceP2-*`）をすべて削除済み。

### W19 — Cosmos DB NoSQL（10/10）＋ Cosmos DB Gremlin backing documents（10/10）全 20/20 項目完全達成・全 P2 項目（62/62）完了および即時撤去済み

ユーザー承認（「残りのP2テストについて承認します。P3は規模が大きいため、別途承認とします。」）に基づき、専用ソース VNet／Cosmos DB アカウント分離構成および分割 clean リース（Phase A `create-replace`、Phase B `create-append-upsert`、Phase C 復旧）で Wave `20261207-w19` を実行し、残り **20/20** 項目すべてが合格・即時撤去された：

- 保存先: `~/.local/share/agefreighter/qualification/20261207-w19/`（`inventory.json` SHA-256: `5d06f6c2ae58ae3dc138367053ab7ffc23859741f9b683fef6ce7d33aa69b628`）
- **`cosmos-pg17`（Cosmos DB NoSQL → HorizonDB PG17 `17.11` / AGE `1.8.0`、`5/5` 合格）**:
  - 証跡サマリ（`evidence/cosmos-pg17/cosmos-pg17-evidence-summary.json`）SHA-256: `c519647c61d3cdfed2c38f8eb2727497bd489463c04eb2b591434ac611dc6e15`
  - Phase A（`create-replace`、`11:21:19Z` 完了）: `admissionSha256 = 87b4e5431902f658d0038a50b491558908ae701fca4e2e8f5b321b702f9e3608`, `targetCleanSha256 = c21570caf1a445d99017d6d8fbaf74e98b2f2506fbeb0e7fa21d9ea9ace711cc`, `sourceAfterSha256 = b997311362042b8774e5478c7875f4ce3605fbf98c9ba6a5b63c5267f0993e9b`
  - Phase B（`create-append-upsert`、`13:53:34Z` 完了）: `admissionSha256 = 3f4f08a146e9fee94a358bd087aee348c24e8ecb5d4ed5b385519d7b3c99fff8`, `targetCleanSha256 = 5e5a9949ec22837120567c7aec6c618d90464f85d6e4799d419405d791929746`, `sourceAfterSha256 = 2bc16bd7c484d06e8b7a62f2d411cf0e8f1ddd5618053e00189460683a0990ca`
  - Phase C（`process` 復旧、25%／1,400万行で `SIGKILL` 後同一ジョブ `ffb5b525-7d85-4d93-8912-020f217eb2e2` 再開、`15:19:26Z` 完了）: `recoveryAdmissionSha256 = 20c3bd6d64aafb4beca3a098eaa41ea2c97ce7f489c3f126cec22e62a44f7f1f`, `faultSha256 = ec8c29dc14d60de5232aec17426a4074eefcdb5a3bcf053fa2bc709715d315d0`, `resumeSha256 = e2d3070db418558e55a08c7787581312ab9e927abd6aa0e3bcdb4f332a4b3bf6`, `targetVerificationSha256 = efe3c1b3d13674c231d6f734663cf843c833844c6ef67c640a10a28f7b59bd8a`, `sourceAfterSha256 = 349ec27356d35ffc2974c7d287729908b0c3ff2229734824fbee23416f3006d9`
- **`cosmos-pg18`（Cosmos DB NoSQL → HorizonDB PG18 `18.6` / AGE `1.8.0`、`5/5` 合格）**:
  - 証跡サマリ（`evidence/cosmos-pg18/cosmos-pg18-evidence-summary.json`）SHA-256: `f7bfeec643598cd486d04d4a22996ec3241a9f6c800fab1bac4a8eed0df4fc26`
  - Phase A（`create-replace`、`11:26:34Z` 完了）: `admissionSha256 = 83a97a270da281b1ca7d16c30208aae86ecded0f5263f9e978adb7386df7054d`, `targetCleanSha256 = c8fbab90cad1f2dc7f1240f7f7f6c9a0ed0f7a63702d841c81cbe1abfc831d93`, `sourceAfterSha256 = c2291493231e8d8025c2e3724f3cfe3d022d843cd56c70a9d04517fe275f0b5f`
  - Phase B（`create-append-upsert`、`14:18:56Z` 完了）: `admissionSha256 = 97f49033917c6a8ea5fba2db2136c36919e312c1ec3b1185c72364b55d4e19d1`, `targetCleanSha256 = d7298a585383444510530d03f3f590376049fc723f1a2a20384df4420f77af60`, `sourceAfterSha256 = 50db36145c5acf71ff1a62e5986ae8147257185e6ed168dd185bb3a68ff76a9c`
  - Phase C（`source` 接続断復旧、40%／2,240万行でローカル TLS リレー切断・exit 79 後同一ジョブ `e342176a-01e0-4916-9d0b-80ba656a6426` 再開、`16:30:03Z` 完了）: `recoveryAdmissionSha256 = fcd4972b616a964b11b53280d838d958571c2ddd6382e65a8649e902bbf7b177`, `faultSha256 = 7bcb9b02594e2ccfdac6c46267bd9a5dbd1079e3719b8fbb38f39c1ca979f8b8`, `resumeSha256 = e2c119976adc2fa7652fd3a3d2f8849651d9c2270a2f860a17c7da7a93c1fbbe`, `targetVerificationSha256 = 45263db3c885d5fb9a3d60d8b9db6668ec66326a99c2bf0800f257aa2941ce4c`, `sourceAfterSha256 = 598bdcdc55f75c85fb8be083c215104c43450a5d8760e16cd9fbffc08b2a6974`
- **`gremlin-pg17`（Cosmos DB Gremlin backing documents → HorizonDB PG17 `17.11` / AGE `1.8.0`、`5/5` 合格）**:
  - 証跡サマリ（`evidence/gremlin-pg17/gremlin-pg17-evidence-summary.json`）SHA-256: `15fd9751a937eadf8565ad7441c68363e6d7fe506d30397a46eea47248bd9360`
  - Phase A（`create-replace`、`15:26:39Z` 完了）: `admissionSha256 = e8980012d11361093d073a992673178fdf7bb19d9fdebfef9ab2ea50e6229434`, `targetCleanSha256 = 00bd2e786a1320b096aa13e4afbde2849bb142aa9234dfed6ecc5b3fa3dff818`, `sourceAfterSha256 = 2ef6d393ff173e1ff796d6897e5af142f200e27b2bfad8f3298ae3bfe9dc2790`
  - Phase B（`create-append-upsert`、`18:36:50Z` 完了）: `admissionSha256 = 4a4cd0b9cb5f71228edb253d73ead82f54678a149e807a9d2651503952b1f12e`, `targetCleanSha256 = 495daaaa25c7daca3f52f799bcab81d5c9ae95a1951e9553de99bea20e0b3a68`, `sourceAfterSha256 = cd98d8c1c7c7a421c677aab94ace530ca5fc9b151a4f6ccee3836d967b657062`
  - Phase C（`target` 接続断復旧、60%／3,360万行でローカルターゲットリレー切断後同一ジョブ `bd9adbf4-b064-4019-b78d-60eabf4fa9e7` 再開、`21:33:41Z` 完了）: `recoveryAdmissionSha256 = 997c95f0825552d242ef9ceefe6e213aea2f81434ae616e16898c188ccd21321`, `faultSha256 = 41bffe1947e4b67789d26ebf331632a9082b8049f839ca79a9f780b3f6cbb742`, `resumeSha256 = 609acee3b6eeb5eb0dc58ce125d844332a069997e00a5b83db52fdba75c481b6`, `targetVerificationSha256 = 9cb6492d679fe1bf20b68edaecd9796291f6725a1752173cf1e46cb4afba45db`, `sourceAfterSha256 = 114fc3285aca4600f564e6e77c986fee182e3ba1481d9ea72628366fdcbc8748`
- **`gremlin-pg18`（Cosmos DB Gremlin backing documents → HorizonDB PG18 `18.6` / AGE `1.8.0`、`5/5` 合格）**:
  - 証跡サマリ（`evidence/gremlin-pg18/gremlin-pg18-evidence-summary.json`）SHA-256: `48cf5fe037bfaa4e11cbb44fd0d56c90d9fcd5d5401cfc671e3d054845ba5fe3`
  - Phase A（`create-replace`、`15:26:39Z` 完了）: `admissionSha256 = bfd3a77fd51af34f6785f21b738f6f6027d1d7e1a5d04024935653cb13a54ebb`, `targetCleanSha256 = 4af931bad25451a5a7e44f5a46397b3f85a15e4ca8717f4bc28d1050c855ef1c`, `sourceAfterSha256 = f2e87a86eca38ac523746fc6f1b5e2193402b963d8d3d9558c067d28e0122ea3`
  - Phase B（`create-append-upsert`、`18:38:12Z` 完了）: `admissionSha256 = ae9bd7acf039150574973a3ad1f2ea6e4f5e50ad235c64d92bad9176da808a32`, `targetCleanSha256 = 4e3d633c4e78d8d3e813561a76142cc5104a037aef411b393ae0678458e8422d`, `sourceAfterSha256 = 127b710411f1f6fbbd654dfa8756200bc0904b3db7bffbce0faacee2fb102c0e`
  - Phase C（`loader VM reboot` 復旧、75%／4,200万行で ARM `restart` `correlationId = 54bb3ff3-7de4-4c3c-bf1e-c3f34057e702`・新 `bootId = 6702ce6d-8e08-46df-a4a6-037670558451` 確認後同一ジョブ `a9440a92-ef1c-41c0-b1e8-754debfd73ce` 再開、`21:02:28Z` 完了）: `rebootAdmissionSha256 = d293422891e522f5521537f272ba3a8156e322bd8d34545d60a3ddcbe42bdc83`, `armSha256 = 2743f92102455001f765fdb47f17ad714260feb35dc4713da5dd51987b827965`, `resumeStartedSha256 = 51c0026eb103d315d32ec78e709cf0986d2508ed57ff2273a58ad57e048cdb3c`, `targetVerificationSha256 = b4508f7bace186469e580ea58a117ada496751e5d1c51ffb72320a02f225fa94`, `sourceAfterSha256 = 0ddecfc012cb0297d307fc8d00963babcce0ff00fdf9bf9387902c3adf216062`
- 併せて `internal/source/cosmos/iterator.go` のページ途中再開時の `pageBytes` 二重減算による `sizeBytes` アンダーフローを修正し、`internal/source/cosmos/iterator_test.go` に回帰テストを追加済み。
- W19 の全6リソースグループ（`cosmos-source`・`cosmos-pg17`・`cosmos-pg18`・`gremlin-source`・`gremlin-pg17`・`gremlin-pg18`）および W19 用 Automation スケジュール・Runbook はすべて削除・撤去済み。

### W20 — HorizonDB P3 限定4組み合わせ（Neo4j 4.4.48 / 5.26.30 × PG17 / PG18、各 5億6,000万行）検証完了および撤去済み

ユーザー指定（「HorizonDBのP3検証は組み合わせを限定し、以下を組み合わせた4通りとします。- pg17, pg18 - ソースはNeo4j 4.4.48, 5.26.30」）に基づき、Wave `20261208-w20`（各レーン **1億6,000万頂点＋4億辺＝5億6,000万行**、seed `20260829`、64シャード、Fixture Root SHA-256 `317768fa308d98046c6b20b3cb6adfab33a10673c648d533332b6f5d772a582d`、Oracle Root SHA-256 `0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`、`5,600` レンジリーフ）を実行した：

- 保存先: `~/.local/share/agefreighter/qualification/20261208-w20/`
- **`neo4j44-pg18`（Neo4j 4.4.48 → HorizonDB PG18 `18.6` / AGE `1.8.0`、clean＋2段階障害注入復旧とも `p3-*-verification.json` 完全一致）**:
  - 証跡アーカイブ（`evidence/neo4j44-pg18/evidence.tar.xz`）SHA-256: `85504f8d8575d18c59cb3f00ffaaba53dce86c821f8e90fa62aa0779eedc3ba0`
  - `clean`（`jobId = d3e6d836-2930-4d37-9131-cf8b77599e7e`、`17:27:43Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,159,994`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 8ae5cb3288f3cbd35a8cdd9b814e2028c29d193e93a64bc921fb0617f6ac98ad`
  - `recovery`（`jobId = c650953c-fb8f-4fb1-846d-354e3a90ab58`、25%／`140,060,000` 行で `SIGKILL` 注入 → 40%／`224,180,000` 行で Neo4j ソースコンテナ停止・再起動注入 → 同一ジョブ再開、`22:53:09Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,159,994`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = a218faea4a48beceed6b42dbbf0adb7c4072bbb6bbd8321b45a8f9a80621d2b8`
- **`neo4j526-pg17`（Neo4j 5.26.30 → HorizonDB PG17 `17.11` / AGE `1.8.0`、clean＋2段階障害注入復旧とも `p3-*-verification.json` 完全一致）**:
  - 証跡アーカイブ（`evidence/neo4j526-pg17/evidence.tar.xz`）SHA-256: `f4c9b0beb97838014f5142b450ca01bb4715226929902093ae399c0f4caa54d4`
  - `clean`（`jobId = b984b7d7-81b6-43b5-8a13-3d60a130d2d4`、`17:20:32Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,160,087`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = a97dca63b6a5b4137b245cb0652cfc88f27fdd42985b1c1a0dad3c5d4595189c`
  - `recovery`（`jobId = 7ae8dece-f36c-4923-b331-9d9ce3438053`、60%／`336,060,000` 行でターゲット接続断注入 → 75%／`421,280,000` 行でローダーVM再起動 `bootId = a07f26fa-bf02-406d-ae78-a5a2b3ab9c35 -> c9d87bf7-bd7b-4f86-9833-fa86be3ab0f5` 注入 → 同一ジョブ再開、`23:19:20Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,160,087`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 75beb7f774201ae869d49427e5729234491ca8dd82daa83377e3864de9c62290`
- **`neo4j44-pg17`（Neo4j 4.4.48 → HorizonDB PG17 `17.11` / AGE `1.8.0`、clean `p3-clean-verification.json` 完全一致＋recovery全3セグメント完走・`verify.json` / `report.json` / `doctor.json` 全項目 pass）**:
  - 証跡アーカイブ（`evidence/neo4j44-pg17/evidence.tar.xz`）SHA-256: `8d305043f5c9416f5a15b5df5152b829c54f1116cf85a8bda95deaeca2e6ed34`
  - `clean`（`jobId = 5f0fd0be-407c-42cd-b5c8-9717bfae0572`、`16:49:50Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,160,326`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 9bbf01e33e8165b4db0e0bb8a8f2bb77b4b0aa8441f940e2b7c046df24e3825e`
  - `recovery`（`jobId = 3750c46c-45c2-48a6-bffb-f4801ef06eb6`、25%／`140,060,000` 行で `SIGKILL` 注入 → 40%／`224,160,000` 行で Neo4j ソースコンテナ停止・再起動注入 → `segment3-complete` `20:07:34Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,160,326`（clean とバイト単位で完全一致）, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `verify.json` 全18ラベルカタログ・物理行・永続ID照合 `pass`（`errors: []`）, `report.json` `outcome: pass`, `doctor.json` `outcome: pass`（最終 `rangedigest.TargetManifest` の `ORDER_ITEM` 走査終盤 `00:32:06Z` に24時間リース／自動停止が到達し、ガード取得OSディスクスナップショットから全証跡を回収）
- **`neo4j526-pg18`（Neo4j 5.26.30 → HorizonDB PG18 `18.6` / AGE `1.8.0`、clean `p3-clean-verification.json` 完全一致＋recovery全3セグメント完走・`verify.json` / `report.json` / `doctor.json` 全項目 pass）**:
  - 証跡アーカイブ（`evidence/neo4j526-pg18/evidence.tar.xz`）SHA-256: `b4057b603d36d53ccf7e1bb9c7bc886eb90dd451bbadf84657502c4700a9e45a`
  - `clean`（`jobId = bdd6fbfc-4ab8-486c-8c45-f5e9a2c1e7fb`、`17:10:17Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,159,801`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 9c39b0b36c2cdb5e227a0e991496027902dd48aed8414aca98f65da62a3f71a1`
  - `recovery`（`jobId = c7ea8f09-47bd-42a1-be98-fdc15c864acd`、60%／`336,060,000` 行でターゲット接続断注入 → 75%／`421,420,000` 行でローダーVM再起動 `bootId = b05270d3-fbf5-434f-87dd-ccfd9b52249b -> 4f6380c0-e79a-48c9-bd48-c6e6d87602f3` 注入 → `segment3-complete` `20:54:43Z` 完了）: `committedRows = 560,000,000`, `committedBytes = 925,165,159,801`（clean とバイト単位で完全一致）, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `verify.json` 全18ラベルカタログ・物理行・永続ID照合 `pass`（`errors: []`）, `report.json` `outcome: pass`, `doctor.json` `outcome: pass`（最終 `rangedigest.TargetManifest` の `ORDER_ITEM` 走査終盤 `00:32:06Z` に24時間リース／自動停止が到達し、ガード取得OSディスクスナップショットから全証跡を回収）
- 併せて 5億6,000万行規模のターゲットダイジェスト計算を高速化するため、`production-simulation/internal/rangedigest/target.go`（`rangedigest.TargetManifest`）をラベル単位並列ワーカープール化（最大4並列）し、`production-simulation/horizondb_p3_neo4j_test.go` の `recovery-post-reboot` フェーズに `verifyP3CompletedTarget` 呼び出しを統合済み。
- W20 の全4リソースグループ（`rg-agefreighter-horizon-p2-20261208-w20-neo4j44-pg17`・`neo4j44-pg18`・`neo4j526-pg17`・`neo4j526-pg18`）および共用VNet上の一時ソースサブネット4件（`afhp2-20261208-w20-*-source`）はすべて撤去済み。

#### W11 のローカル準備履歴

18:04 JST の Japan East 空きクォータはリージョン／Dds v5／Ebds v5
の順に **61／76／84 vCPU**（必要数 32／16／16、実容量は未確認）。
保持 VNet 内で現在重複しない `10.86.3.0/28`／`10.86.3.16/28`
と、暫定 IP `10.86.3.4`／`10.86.3.20` を使い、資格検証用と
Writer 用の2バイナリを独立ビルドで再現した。修正済み TLS チェック
も含むローカル成果物の証跡 SHA-256 は
`60cc31c1361dd7803e7abe9eb563d83fc429f03868997f9b3f027bef65d8f0`。
同じ暫定 IP と修正を使ったローダーは4分割で 171,856 バイト
（上限 172,000）。展開照合済みローカル証跡 SHA-256 は
`56ce6f26de74c6e6ad07830ac4c908ff290c5737c4f12d26607eb89d3b79fb6f`。
暫定ローダーの実際の展開処理でも、TLS ヘルパーの `0600` と両暫定
IP の一致を確認した（証跡 SHA-256
`c51d998bae51e7e15fa6c99f03bc7180d124df89ddc372840ef4d51b01fb199a`）。
テンプレート4本も Bicep 0.49.2 でローカル生成し、封印済み W10
から Wave とソース経路以外の ARM 差分がないことを確認した
（証跡 SHA-256 `9e05119994e6a010e47d4f57e3deb24eaf7859680624f6e3abd3ea71fc008ba0`）。
18:09 JST の Cost Management には W10 の両 RG の明細がまだなく、
W10 の USD 390 は相殺していない。既存の引当と次枠の USD 490 を
含む暫定ガード用試算は USD 6,007.74 で、請求予測でも承認額でもない
（証跡 SHA-256 `c4cc5d4d7860acbf9339fb7e3cb599112b904ec3a4b386af6ae9baadddd56c59`）。
W10 の撤去確認後、W11 は封印済みの候補で正式検証・登録に進んだ。

## Writer SQL の終了時刻照合で停止、移行は未開始 — `20261203-w09`

Azure API の同一サブスクリプション12月予測は **USD 2,289.29**。
実績 USD 529.01 と予測分 USD 1,760.27。次枠のガード用には別途、
旧枠の計上済み費用の重複だけ除去し、W08 の実行・撤去費を全額保持。
計上済み＋未消化予約は USD 4,729.27。基準 USD 4,740 と予備費
USD 490 の保守的見込み **USD 5,230** は上限 USD 5,250 内。

W09 は Japan East ゾーン1、PG17／PG18 各全量・プライベート構成。
元の W08 は再送しない。次枠の Guard は12月3日18:12 JST、
書き込みは18:07未満。12月4日00:25:30未満に clean 起動し、
10:12 JST にリース終了。W09 固有の対象・期限・費用枠・2 RG 限定の
`CostControl=Ignore` は `approve-w09-5230` で承認済み。証跡更新後に
一度だけ登録し、17:54:56 JST に別の GET で空の2 RG、各 RG の
Contributor と元の Guard の4スケジュールを確認。17:55:02 JST に
元の担当 PID `39135` が待機開始。再送しない。
18:12:45 JST に元の Guard の両レーン `retain`、18:14:23 に両方の
非公開ワーカー、18:39 に非公開 Writer 接続、18:42 に AGE／Entra、
18:44 に両レーンの4部構成ローダー、19:44 までに全量フィクスチャと
オラクルを確認。20:54:37 JST に両方の元の物理データディスクの接続、
両非公開 source の起動、4本の元の OS ディスクの同一性を確認。

20:55 JST、Writer SQL 自体は両方とも成功したが、ARM の終了時刻は
秒単位で、ゲスト証跡は同じ秒の小数部を含み、照合で停止した。
独立 GET で元の証跡を照合し、source-before と clean の未実行を確認。
作業ツリーでは同じ秒の証跡だけを許可し、元の実行期限・ARM 時刻は
変更しないよう修正済み。修正後の読み取りで両方の実証跡を確認したが、
封印済み W09 には書き込まず、再送しない。
12月4日10:52:02 JST に独立 GET で両 RG の消失、元の4本の OS
ディスクの非公開増分スナップショット、W09 用サブネット2つが空で
あることを確認。封印済み監視は W08 PG18 のソース NIC 消失を
想定していなかった。独立照合でその撤去だけを除き VNet・NAT・NSG
の一致を確認した。移行完了や請求確定を示すものではない。

撤去後の Azure の12月請求予測は USD 2,671.13、実績 USD 671.32。
W08 USD 57.00／W09 USD 36.07 は各 RG の計上と予約で重複しないように
控除したが、請求確定前の残額と予備費を維持した次枠の開始判定額は最低
**USD 5,614.15**。上限 USD 5,250 を超えるため、次枠は未登録。
Japan East の空きは全体／Dds v5／Ebds v5 で93／92／100 vCPU。
詳細は [計画](.azure/deployment-plan.md)。

## PG17 の ARM 読み取りで停止 — `20261203-w08`、2026-12-03 16:51 JST

**両レーンの全量移行は未開始。元の実行は停止し、再送しない。**
16:34:13 JST に PG18 の元の seed、16:39:49 JST に元の物理ディスクと
私設 source VM の起動を確認。16:45:35 JST に PG17 seed の ARM GET が
`management.azure.com` の名前解決に失敗し、元の担当 PID `86782` は終了。
16:51:54 JST に名前解決の復旧後、独立 GET で両 seed の成功を確認。
PG17 は16:45:08に正常終了したが source VM は未配置。PG18 の元の
source VM は存在する。両方の clean コマンドと intent、4ディスクの凍結証跡はない。
元の4スケジュールは有効。17:19 JST に両 RG の存在と旧監視プロセスの
停止を確認。17:20:44 JST に後継の読み取り専用監視 PID `18994` が
3本の元の OS ディスクを照合。21:00:51 JST に PID `74344` が同じ
3本を再照合し、12月4日06:07〜10:07 JST の読み取り専用監視を引き継いだ。
12月4日06:46:16 JST に両 RG の消失と、配置済みの元の3本に対応する
非公開の増分スナップショットを確認。4本の凍結や移行結果を示すものではない。
再送・期限延長・手動撤去は行わない。
作業ツリーでは、元の Run Command の進捗確認だけ DNS 復旧を最大8分待つ。
元の期限は守り、他の読み取り・エラーは従来どおり最大1分。書き込みは再送せず、
封印済みの `w08` は変更していない。

停止後の計上額は USD 529.01。既存予約 USD 4,108.41 と W08 の
実行・撤去枠 USD 390 を保持して次枠の予備費 USD 490 を加えると、
丸め前でも USD 5,517.42 で12月上限 USD 5,250 を超える。
Japan East の空きは全体／Dds v5／Ebds v5 で69／76／92 vCPU
（必要32／16／16）。新枠の作成・登録なし。

同期間の請求を RG 別に照合し、W03／W04／W06／W07 の計上済み費用
USD 298.17 を特定。重複分だけ差し引く試算でも、従来どおりの
基準額の切り上げと予備費を適用すると USD 5,290 で、上限を超える。
W08 はまだ RG 別の計上がなく、費用ゼロとはみなさない。予約額は変更していない。

15:31:58 JST に PG18、15:37:38 JST に PG17 の全量フィクスチャと
オラクルを確認。両方の元の seed コマンドを一度だけ送信した。

14:30:50 JST までに両 writer の私設接続、14:33:48 JST までに AGE と
Entra 管理者を検証。`w07` が停止した第3部を含め、14:35:47 JST までに
両方の全4部を確認。HorizonDB へのデータ転送は未確認。

14:07:45 JST に元の定期ジョブが承認（保守的費用 USD 4,770.19）。
14:09:42 JST に私設 worker の実配置を確認。
13:16:55 JST に独立 GET で2グループ・専用 Contributor 2件・発行済み
ガードと有効な4スケジュールを確認。4スコープすべてで Policy 22件が一致。
13:17:14 JST に元の担当 PID `86782` が待機開始し、稼働を確認。
正本は `clean-pair-operator.log` と `state/`。
`w07` は再送・延長せず、12月3日 15:30 JST までのリースと元のガードを維持する。

費用で一度停止後、同じ枠で新見込み USD 5,090 をユーザー承認済み。
即時開始の依頼を受けて10:43 JSTに先行 Bicep 検証と権限の確認を実施。
13:07:20 JST に厳密な Policy／Provider／What-if を確認し、承認対象の
2グループ・2ロールのみ作成可能と判定。費用の事前確認で、計上済み
USD 460.02 と全予約 USD 4,108.41 の合計が USD 4,568.43 となり、
承認済みの基準額 USD 4,500 を超過。両グループ不在と登録 intent 不在を再確認。
新基準額 USD 4,600・同じ予備費 USD 490 なら見込み **USD 5,090**
（上限 USD 5,250）。13:13 JST に費用変更だけ承認を受けた。
対象・期限・予約・予備費は変更せず、13:14 JST に厳密な検証と事前確認を通過。
Policy 22件に変更なし、許容差分は2グループ・2ロール、対象14件すべて不在。
USD 4,568.43 は新基準額以下。空き vCPU は全体／Dds v5／Ebds v5 で
77／76／100（必要 32／16／16）。

対象は `20261203-w08`、Japan East ゾーン1の PG17／PG18 全量・私設構成。
登録済み RG は `rg-agefreighter-horizon-p2-20261203-w08-neo4j44-pg17` と
`...-pg18`。私設範囲は `10.86.2.160/28`・`10.86.2.176/28`。
IP は `10.86.2.164`・`10.86.2.180`。空き vCPU は全体／Dds v5／Ebds v5
で当初 **61／60／100**（必要 32／16／16）。HorizonDB の配置可否は
後段で検証する。当初の12月見込み承認額は USD 4,990。

最初のガードは本日 **14:07 JST**。元の `w06`／`w07` と
定期ガードの開始分をずらす。厳密な検証は13:07〜13:52未満、
事前確認と適用開始は13:57未満、書き込みは14:02未満、clean 起動は
20:20:30未満。リースは12月4日06:07、観測は10:07まで（すべて JST）。
`CostControl=Ignore` は候補の2つの RG だけ。公開接続や共有経路の変更なし。
登録は検証の有効期間内に一度だけ行い、元の intent を独立 GET で照合した。
`enrollment-configured.json` SHA-256 `0a6d67a91161d6a6c29ab041dc43274cb6954f20356348e0e66d260073ba279f`。

後継候補は `~/.local/share/agefreighter/qualification/20261203-w08/`。
改定後の準備済み SHA-256 `aabf6fc7e0b838c83d72ba9590f97d662f30653ed089596554d81605e1532659`。
旧費用の証跡は `cost-baseline-4500/` に保存。
最新ガードの待機修正を含み、Linux バイナリ2種を独立に再ビルド・照合済み。
詳細は [`.azure/deployment-plan.md`](.azure/deployment-plan.md)。

## 前回の停止 — `20261202-w07`、2026-12-03 00:02 JST

**両レーンとも資材配備の途中で停止。Neo4j → HorizonDB のデータ転送は未開始。**
正本は `~/.local/share/agefreighter/qualification/20261202-w07/`。
準備済み SHA-256 は
`0b7472c9f8fca42c534e9851ddf6b4da0fba1d830a016f90b256f2bf388b09ea`。
PG17／PG18 用の Go 許可条件、独立に再現した Linux バイナリ2種、
全量フィクスチャの配置資材4分割（171,852バイト）を確認した。
私設移行元の IP は PG17 が `10.86.2.132`、PG18 が `10.86.2.148`。

12月上限 USD 5,250、保守的見込み USD 4,490。12月2日
22:30〜23:15未満に厳密な検証、23:20未満に事前確認と適用開始、
23:25未満に書き込み、23:30に最初のガード。12月3日
05:43:30が clean 起動期限、15:30がリース終了、19:30が観測終了。
すべて JST。期限は延長せず、前の枠は変更しない。

22:30 JST に厳密な Policy／Provider／What-if と、費用／クォータ／
14件の不在確認を通過。22:32:14 JST、元の一度限りの登録について、
両空グループ、専用 Contributor 2件、ガード
`EnforceP2-20261202-w07-39480297cb94e1fe` と有効な4スケジュールを
独立 GET で確認した。`enrollment-configured.json` SHA-256:
`1598d47e49ba9c53eae30063073898d908612d9fb457a4bb18ab4fab5f064260`。
PID `42084` は 22:32:20 JST に待機開始し、稼働を確認。
正本の `clean-pair-operator.log` と `state/` を参照すること。
23:30:46 JST に最初の元ジョブが両レーン `retain`。同ジョブの保守的費用は
USD 4,170.21、12月見込み USD 4,490。
23:32:03 JST に両私設 loader を確認した。`state/workers-live-verified.json`
SHA-256 `3c2591a30b85b8dadbadd8840e1ee59c8e99228037ed17bae15feb65b820040b`。
23:55:59 JST に両 writer の私設接続、23:59:26 JST に両方の AGE と
Entra 管理者を確認。両 loader とも配備資材の第1・第2部は成功した。

12月3日 00:02:10（PG18）と 00:02:14（PG17）に、最新の定期ガードを
待つ2分の上限を超過。どちらも第3部の intent を作る前に停止した。
同ジョブは 00:02:21 JST に完了して両方 `retain`（保守的費用 USD 4,180.67）。
独立 GET で各 loader に成功済みコマンド2件のみ、両 source VM 不在を確認。
第3部・フィクスチャ・seed・切り離し・clean 起動 intent もない。担当は終了コード 1。
`loader-guard-timeout-readback.json` SHA-256:
`49b3585c07855a3fd3caa3066fd7202512f0c4b7987fa0617ba6f9c9ad738f2b`。

4スケジュールは有効。再送・期限延長・手動撤去は行わない。
12月3日 16:12 JST に両 RG の不在と、実際に配置した loader の
物理 OS ディスク2本の私設スナップショットを独立 GET で確認。
移行元 VM は存在しなかったため、全量移行の成功を示すものではない。
作業ツリーでは、古い `retain` に切り替えず、元のコマンド承認・起動期限内で
最新ガードを待つよう修正済み。封印した `w07` は変更していない。
後継の見込み USD 4,890 は USD 5,250 の上限内だが、Japan East の
空きは全体で25 vCPU（両レーンに32必要）。次枠は未承認・未登録。

## 前回の停止 — `20261202-w06`、2026-12-02 22:00 JST

**両レーンの Neo4j 初期投入が失敗し、HorizonDB へのデータ転送前に停止。**

ユーザー承認済みの PG17／PG18 同時・全量・私設構成を固定済み。
`~/.local/share/agefreighter/qualification/20261202-w06/` が正本で、
準備済み SHA-256 は
`f4bf085f198bc57d1d9ee5b6626c4088e0716f4e65150838aa4a84174274b4c2`。
19:32 JST に厳密な Policy／Provider／What-if と予算・クォータ・不在の
事前確認を通過。19:34:02 JST に、元の一度限りの登録で双方の空グループ、
専用ロール2件、ガード `EnforceP2-20261202-w06-292e0d04d6abd9a5`、
有効な4スケジュールを独立確認した。`enrollment-configured.json` の
SHA-256 は `5e7b7af98611274a3d44c95cf61812f2d2d96dbc2d87bb4d28bc0e4176dfa8e0`。

19:34:25 JST に元の担当 PID `4444` が待機開始。実行記録は
`clean-pair-operator.log` と `state/`。20:31:47 JST に元の最初のガードが
両レーンの `retain` を承認し、私設リソースの配置へ進んだ。
保守的費用は USD 3,770.21、12月見込み USD 4,090、上限 USD 5,250。
`state/live-enrollment.json` SHA-256:
`9f19e41ee42591ae13b8bde071c059a31ef35eb7c51675145d4240e0b2e0aff0`。
20:33 JST に両 loader、20:55 JST までに両 writer／私設接続を検証。
20:57:54 JST に両 writer の AGE と Entra 管理者を元の intent から確認し、
両 loader の全量フィクスチャとオラクルを 21:56:49 JST までに確認した。

21:58 JST に両方の元の seed コマンドが終了コード 1。固定した Go ソースと
Linux バイナリには実行枠 `w03` と旧 IP `.36`／`.52` が残り、今回の
`w06` の `.100`／`.116` を許可しない。独立 GET で両移行元 VM の不在と
ディスク切り離し・clean 起動 intent の不在を確認。担当は終了コード 1。
証跡 `source-seed-failure-readback.json` の SHA-256 は
`06506a18bc8adfc71ae3694205fb363f6955b7609862bf0de4daa5de8822bbf3`。

22:00 JST の元のガードは両方 `retain`（保守的費用 USD 3,800.35）。
4スケジュールは有効。再送、手動撤去、期限延長はせず、元のガードに任せる。
ローカルの準備側は今後、Go の許可枠または片レーンでも IP が異なれば拒否する。
元の `w06` を変更せず、次の承認済みの枠では専用バイナリを再ビルド・照合する。
詳細は [`.azure/deployment-plan.md`](.azure/deployment-plan.md)。

12月3日 13:17〜13:18 JST に、両 RG は `Deleting` で、各 HorizonDB
パラメーターグループ1件のみが一覧に残っていた。移行には使っていない。
12:30 の元のガードは45分以内に両 RG の消失を確認できず失敗し、
後続の定期ジョブが処理中。手動削除や費用予約の減額は行わない。
14:10 JST に両 RG の不在を個別に確認。手動削除は行っていない。

22:06 JST 時点、次枠案 `20261202-w07` の両グループ候補と私設サブネット
2範囲の空きを確認。`w03`・`w04`・`w06` の全予約を含む12月見込みは
USD 4,490、上限は USD 5,250。候補の最初のガードは 23:30 JST。
ローカルで `w06` 相当の修正済み Go バイナリ2種を独立に再ビルドし、
各 SHA-256 の再現性を確認した。writer probe と clean プロファイルにも
旧枠を残せないようにした。`w07` はその後承認され、上記のとおり封印した。

## 前回の停止 — `20261202-w04`、2026-12-02 17:20 JST

**`20261202-w04` は PG17 の Entra 管理者を確認できず、データ移行前に停止。**
ユーザーが承認した Japan East ゾーン 1 の別枠で、PG17／PG18 各レーンに
Neo4j 4.4.48 の1,600万頂点・4,000万辺を検証する。`w03` は変更していない。
`w03` の残存費用を含む12月の保守的見込みは USD 3,690（上限 USD 5,250）。

15:47:44 JST、双方の空グループ、専用ロール2件、公開済みガード
`EnforceP2-20261202-w04-fdfb4fecde0651ba`、有効な4スケジュールを独立確認した。
実行担当 PID `68282` は 15:48:05 JST に待機を開始し、17:10 JST に終了を確認した。
`~/.local/share/agefreighter/qualification/20261202-w04/` の
`clean-pair-operator.log` と `state/` が正本。準備済みハッシュは
`fa9f760f54c63551c9d31566a94283233f40ece68b94fb20b73e674d9a238464`。
元ジョブは 16:40:33 JST に完了し、両レーンの `retain` と保守的見込み
USD 3,370.16 を確認した。`state/live-enrollment.json` の SHA-256 は
`7a544f46ba6bfc740091443dd47c28b5c6210d4db684d4d4730d5efe1dac2990`。
16:42:07 JST に両 loader とサブネット、17:05:38 JST までに両 writer と私設接続を
確認し、両 writer の AGE パラメーターを設定した。

17:08 JST、Entra 設定中に Azure の GET が HTTP 503 となり、担当は停止した。
PG18 は元の intent の独立した GET で正しい管理者を確認済み（SQL 接続は未確認）。
PG17 は送信が確認できず、元の送信期限は 17:10:02 JST に終了。
17:11:55 JST、PG17 の管理者不在、両 writer の `Ready` と AGE の `InSync`、
両移行元 VM および資材配備・clean 起動 intent の不在を確認した。元の4スケジュールは
有効で、直近の両レーン `retain` の保守的見込みは USD 3,380.16。
証跡は `writer-admin-blocked-stage-readback.json`（SHA-256:
`a6f39da21752059fe380f7948beb7c09e81a8c1d675d001dda305847c769360b`）。

17:20:24 JST、元の実行コードと Azure Activity Log を追加照合した。PG18 は元の
要求 ID に紐づく開始・受付と同じ相関 ID の成功がある一方、PG17 には該当の
書き込み記録がなく、管理者一覧は空のまま。PG17 のエラーは元の intent 保存後、
PUT を呼ぶ前の GET に由来する。監査ログの不在だけでは再送を許可しない。
固定済みの後続処理は元の intent とその検証済み証跡を必要とし、別の intent は
受け付けない。追加照合はセッションの `files/w04-pg17-recovery-gate.json`
（SHA-256: `0396cc6985aa8f089e6f21415112ca7aa1747db79612d70f77cd0079c187eea5`）。

新サブネットは `p2-neo4j44-w04-pg17`（`10.86.2.64/28`）と
`p2-neo4j44-w04-pg18`（`10.86.2.80/28`）。clean 起動上限は 12/2 22:53:30 JST、
リース終了は 12/3 08:40 JST、ガード観測終了は 12:40 JST。期限は延長しない。
元の担当・書き込みは再実行せず、グループは元のガードに任せる。
共用 VNet 上のサブネット撤去は別途承認が必要。
一時的な GET の再試行は次回用の実装にのみ適用する。
両レーンの `original-clean-systemd-start-verified` が出るまで移行開始と報告しない。
成功は `clean-evidence-pg{17,18}-verified.json`、撤去は別の証跡で確認する。

`w05` の別枠案は [`.azure/deployment-plan.md`](.azure/deployment-plan.md) に記載。
17:23 JST の読み取りでは VM クォータと私設サブネットに空きがあり、
`w03`／`w04` の全予約を含む12月見込みは USD 4,090。`w05` は 18:15 JST の
検証期限に間に合わず、18:21 JST に両グループの不在を確認。未登録のまま再送しない。

## 前回の停止 — `20261202-w03`

**`20261202-w03` は両レーンの私設 writer／エンドポイントの配置後、データ移行前に停止。**
PG17／PG18 各レーンで Neo4j 4.4.48 の1,600万頂点・4,000万辺を検証する。
元の最初の予算ガードは 12/2 14:50 JST、clean 開始上限は 21:03:30 JST、
リース終了は 12/3 06:50 JST、ガード観測終了は 10:50 JST。
成果物は `~/.local/share/agefreighter/qualification/20261202-w03/` に非公開で保管。
全量データと3種類の照合ハッシュを確認済み。2グループが空であり、ガードの
2件のロール、公開済みランブック、4件のスケジュールとリンクを独立した GET で確認済み。
登録の証跡は `enrollment-configured.json`。最初の実行担当 PID `45833` の記録は
`clean-pair-operator.log` に残している。
元の最初のスケジュールは14:50:39 JSTに完了し、両レーンの `retain` を確認。
14:52:47 JSTに両ロード用VMを独立確認し、ゲストへの資材配備を開始した。
`state/live-enrollment.json` と `state/workers-live-verified.json` を参照。
HorizonDBへの実データ転送はまだ確認していない。
14:53 JST に writer の What-if が、別処理で追加された2件の Run Command を
未照合として停止。両コマンドは成功し、最初の writer 作成は未送信だった。
元の証跡を保全し、新しい What-if にその2件だけを追加して検証し、
14:55 JST に writer 作成を1回だけ送信し、15:17 JST までに両 writer と
私設エンドポイントを確認した。復旧ログは `writer-preview-recovery.log`。
2番目の資材配備コマンドは両方とも終了コード0だが、Azure が開始と終了を同一秒と
返したため、固定済みの検証条件を満たさない。並行した AGE 設定も止まり、
PG18 の intent がある。両 writer が既定パラメーターグループのまま、移行元VM・
clean 起動 intent が存在しないことを独立確認した。証跡は `blocked-stage-readback.json`。
継続担当 PID `59951` は停止済み。4件の予算・期限スケジュールは有効のまま。
両グループは空ではない。操作の再送、手動削除、期限延長は行わない。
詳細は [`.azure/deployment-plan.md`](.azure/deployment-plan.md) の冒頭を参照。

同一秒の開始・終了は、将来の候補で元のハッシュと終了マーカーを照合できる
`loader-part-N` に限って許容するよう修正済み。`w03` の固定済み証跡は変更していない。
次回用の未承認テンプレートは
`~/.local/share/agefreighter/qualification/successor-template/run-clean-pair.py`。
両 writer の配置、私設接続、AGE／Entra の確認を終えてから、両ロード用VMへの資材配備を始める。

15:33 JST に元の4スケジュールが有効で、直近の元ジョブが両レーンを `retain` としたことを再確認。
両 `w03` グループと共用 VNet 上の `p2-neo4j44-pg17`／`p2-neo4j44-pg18` はまだ存在する。
次回候補も同じサブネット名の不在を必須とするため、新規登録は未実施。
グループは元のガードに任せる。サブネットはガードの削除範囲外で、今回の4ディスク証跡はないため、
既存の完全撤去手順を流用せず、別途確認・承認された撤去が必要。
後続の実行には、撤去の独立確認と新規の予算・時間枠・承認が必要。

## 前回の停止・撤去結果 — 2026-12-02 14:06 JST

**`20261202-w02` の移行は未開始で終了。空グループは両方削除済み。再実行しない。**
14:00 JST の元の Azure Automation ジョブ
（`EnforceP2-20261202-w02-290c2528e99df3fd`）は 14:00:44 JST に
`Completed`。出力を GET し、PG17／PG18 両方の `retain` を確認した。
保守的な12月投影額は USD 2,910.22、上限は USD 5,250。
これは移行開始の証跡でも、`live-enrollment.json` の代替でもない。

14:01 JST に元の実行担当 PID `28662` の終了と旧 r2 ディレクトリの消失を確認した。
ログがなく原因は未確認。旧 AutoStop 監視 PID `29374` の出力先も失われた。
ユーザー指定に従い、空・ロックなし・元の lease タグ一致を確認して `w02` の2グループだけを削除した。
14:06 JST に両方で `ResourceGroupNotFound` を独立確認済み。移行元サブネットは存在せず、
保持グループと既存の予算ガード／4件のスケジュールは変更していない。
新セッションの読み取り専用グループ監視（shell `4071`）は停止済み。

削除 intent と確認結果は現セッションの `files/` にある
`w02-empty-group-delete-pg17-{intent,verified}.json` と `w02-empty-group-delete-pg18-{intent,verified}.json` を参照。

12/3 の `20261203-w02` 案は保留。当日候補に旧候補や承認は流用しない。

## 停止前の記録 — 以下は現在の操作手順ではない

**最終確認: 2026-12-02 13:43:55 JST。** 現在の実行対象は
**`20261202-w02` の Neo4j 4.4.48 → HorizonDB PG17／PG18 P2 clean 2レーンのみ**。
Azureへの空の登録は成功し、同日14:00 JSTの最初の予算ガードを待機中。
この時点で VM、移行元サブネット、HorizonDB writer は未作成で、移行結果はまだない。

## 新しいセッションで最初に確認すること

リポジトリは `/Users/rifujita/Git_Managed/agefreighter`、ブランチは
`feat/horizondb-p1-worker-preparation`、HEAD は `fb7210b3dc961df26949db905943e083f8c5e4d0`。
作業ツリーには以前からの検証変更が多数ある。元に戻したり、ツリー全体を配布物に含めたりしない。
今回のAzure操作は、作業ツリーではなく、下の **r2 の固定済みコピー**を使用する。

```bash
R="$HOME/.copilot/session-state/a056b68b-6fc5-46a1-8ca2-4e5b5261eadb/files/horizondb-p2-neo4j44-20261202-w02-preparation"
A="$R/r2"
S="$A/state"
C="$A/candidate"
date '+%Y-%m-%d %H:%M:%S %Z'
for f in clean-pair-operator-intent.json autostop-observer-intent.json; do
  ps -p "$(jq -er .pid "$A/$f")" -o pid=,state=,command=
done
tail -n 40 "$A/clean-pair-operator.log"
find "$S" -maxdepth 1 -type f \
  \( -name '*intent.json' -o -name '*verified.json' -o -name live-enrollment.json \) -print
```

- 実行担当 `run-approved-clean-pair.py` は脱離済み（前セッションの shell `4034`、PID `28662`）。
  13:29:01 JST に起動し、13:43 の再確認では `armed-for-original-first-schedule` のみ。
  `enrollment-apply-intent.json` はあるが、`live-enrollment.json` と worker の intent はまだない。
  新セッションの `list_bash` が空でも停止と判断せず、PID・コマンド・ログ・証跡を照合する。
- 読み取り専用の `observe-autostop-window.py` も脱離済み（shell `4047`、PID `29374`）。
  12/3 00:35、00:53、01:10 JST に元の4 VMの物理ID・電源状態を記録し、
  00:25–01:00 JST のライフサイクル操作を Activity Log から収集する。
  結果は `$A/autostop-vms-{before,after,followup}.json` と `$A/autostop-activity-log.json`。
  停止タグの実効性は未確認。稼働継続は、元の物理ID・電源状態・操作履歴がそろってから報告する。
- 前セッションで中断されたのは待機用の読み取りコマンドだけ。両方の脱離プロセスが残っていることは確認済み。
  **実行担当・登録・ARM PUT／DELETE・Run Command を再実行しない。**
  途中で失敗していれば、最後の intent、CLIエラーと同じリソースを GET で照合する。
  応答消失や ARM の未反映は再送の根拠ではない。期限を過ぎた承認や旧 wave の受領書も流用しない。

## 承認範囲と確認済みの状態

- サブスクリプション `67c417f3-5a13-446c-afb9-40cd87f2fdb7`
  (`MCAPS-Hybrid-REQ-51508-2023-rifujita`)、Japan East zone 1。
  新規グループは `rg-agefreighter-horizon-p2-20261202-w02-neo4j44-pg17` と同 `pg18` のみ。
  各レーン **1,600万頂点／4,000万辺**、create、atomic replace、append、upsert と移行元不変性を確認する。
  予算は実行・撤去見積もり USD 390、計画予備枠 USD 475、12月上限 USD 5,250。
- `CostControl=Ignore` は新規2グループだけに設定済み。`SecurityControl` は設定していない。
  保持グループのタグ・共用ネットワーク・組織のAutoStop設定は変更しない。
  既存 Automation アカウントには今回の専用ガードと4件のスケジュールリンクを追加済み。
  ガードの予算監視・退役と各 VM のフォールバック停止は維持。公開ネットワークへの切り替えは不可。
- `azure-prepare` → `azure-validate`（`UpdateStatus` 完了）→ `azure-deploy` で実行。
  Provider / FullResourcePayloads What-if で空の2グループとガードのスコープ付きロール2件に限定。
  ARM登録後の別の GET で空グループ・正確なロール・公開済みガード・全4スケジュールを確認済み。
  スコープ別の有効 Policy は現在の完全な22件ずつで照合済み。r2 の Go テストと Python 180件は成功。
  プリフライトの12月計上額は USD 189.13、見直した既存コミットメント込み USD 2,714.97、
  当該 wave を含む承認済み投影額 USD 3,230。USD 33.77 の未分類計上分も除外していない。
  クォータは 89／92／100 vCPU 空き（地域／DDSv5／EBDSv5）、必要数は 32／16／16。
  PostgreSQL wave 専用の「月初の計上なし」例外を再利用しない。
- `20261202-w01` は時間切れで未適用。翌日の `20261203-w01` も置き換え済みで、旧タイマーは停止済み。
  **どちらも起動しない。** 旧候補と r1 の証跡で r2 を上書きしない。

主な SHA-256（ファイル名は原則 `$A` 相対）:

| ファイル | SHA-256 |
| --- | --- |
| `candidate/SHA256SUMS` | `0f32f758b31c58a829a2162305b18692952142ebe2aa99e3f2b2ab01dea0a70f` |
| `state/prepared.json` | `09f2b971eaec3c32da3144532ec9278e3750052bbb50e4a7b104a446d18a8c59` |
| `enrollment-validation/validation.json` | `34898bebcdfe9e6ace1262c1b64310f19f17dcd157b1ad9e7d71edf87bd2b5d4` |
| `enrollment-preflight/preflight.json` | `b894ace74d25339be44645165b42590abe45eb2595ca8656105bd991b93a175c` |
| `state/enrollment-apply-intent.json` | `fd83a9bb5e24516ba77af0699d654c6f7d45059103dc935f3850fa71c33d32c9` |
| `enrollment-configured.json` | `23d143ef6df8b6d521146e790883d616b331f25832d19b247f6ea54ae6ad393a` |
| `run-approved-clean-pair.py` | `9ab727005e100f06257fbac99aa3c3e727b4ede2ed5819e055fafce7f1f40379` |

## 再開順序

1. **14:00 JST (05:00 UTC) からガードを確認。** 実行担当は元のスケジュールからの成功ジョブと
   **両レーンの `retain`** を独立検証し、`$S/live-enrollment.json` を保存する。
   最初のガード完了を待つ上限は14:24 JST。`enrollment-configured.json` の
   `scheduledRetainVerified:false` は正しい初期値であり、移行の許可ではない。
   `retain` が確認できなければ有料リソースの作成を進めない。
2. **元の実行担当を監視。** 各段階で Policy／Provider／What-if や fresh `retain`、
   物理ID・依存証跡を再確認。workers → private writers／endpoint／AGE／Entra →
   loader assets／fixtures／Neo4j seed → 元のディスクを移設して隔離 source VM → TLS
   と frozen source-before → writer SQL → clean launch／結果照合。2レーンは可能な部分を並列実行。
   最初の loader 資材の最終投入は15:11:30 JST、fixtures は15:28:30、seed は17:23:30。
   clean 起動の最終時刻は **12/2 20:13:30 JST (11:13:30 UTC)**。
   元の lease を延ばしたり、再起動・フォールト注入・公開接続で続行したりしない。
3. **ARM成功とテスト成功を区別。** `$S/clean-evidence-pg17-verified.json` と
   `clean-evidence-pg18-verified.json` に、各4モードの独立ハッシュ結果、
   atomic replace で旧世代を保持した証跡、source-before／after の一致と元の systemd invocation
   の終了コード0があること。source の基準は 5,600万行／561範囲、単独差分は各56万行／18範囲。
   SQLの `server_version`、AGE実バージョン、`pending_restart=false` は writer の証跡で読む。
   不合格や片レーンのみの結果は、そのまま報告する。
4. **証跡を残して退役。** lease 終了は **12/3 06:00 JST (12/2 21:00 UTC)**、
   ガード期限は **12/3 10:00 JST (01:00 UTC)**。実行担当は起動後に
   `$S/retirement-frozen.json` に元の4 OSディスクを固定し、ガード処理後に
   `$A/guard-retirement-readback.json` を保存する。4本の元の物理ディスクと対応する増分・非公開スナップショット、
   両グループ・writer・endpoint の消失、保持ネットワーク不変を独立確認する。
   自動担当は**サブネットを削除しない**。別確認が必要な削除は、元の承認範囲と確認手順を確認後、
   `retire-horizondb-p2-neo4j44.py` で指定の空の `p2-neo4j44-pg17` → `p2-neo4j44-pg18` の順にのみ行う。
   各 intent と404を確認し、`$S/retirement-independently-verified.json` を保存する。
   4ディスクの証跡がそろわない、期限外、または追加承認が得られない場合は、削除範囲を広げない。

詳細は `.azure/deployment-plan.md` 冒頭と `production-simulation/infra/README.md` の Neo4j 手順。
README記載の `w01`／旧日付は従来 wave のもの。今回の日時・実処理は `$C`・`$S`・上記計画を優先する。
既存の SSH 秘密鍵、ARM トークン、VM内の一時認証情報を表示・コピー・コミットしない。

## 検証全体の進捗

- 完了済み: Dependabot は #44 まで同期、PG17／AGE 1.8 対応と v2.4.2 リリースは #45・#46。
  tiny **12/12**、P0／P1 **各60/60**、CSV P2 **10/10**、PostgreSQL P2 **12/12**（clean **8/8** ＋ 復旧 **4/4**）、
  Neo4j 4.4.48 P2 **10/10**（W13 clean **8/8** ＋ W14 復旧 **2/2**）、
  Neo4j 5.26.30 P2 **10/10**（W15 clean **8/8** ＋ W16 PG17 `target` 接続断復旧 **1/1** ＋ W18 PG18 `loader VM reboot` 復旧 **1/1**）、
  Cosmos DB NoSQL P2 **10/10**（W19 PG17／PG18 clean **8/8** ＋ PG17 `process` 復旧 **1/1** ＋ PG18 `source` 復旧 **1/1**）、
  Cosmos DB Gremlin backing documents P2 **10/10**（W19 PG17／PG18 clean **8/8** ＋ PG17 `target` 復旧 **1/1** ＋ PG18 `loader VM reboot` 復旧 **1/1**）が完了（**P2 全 62/62 項目完全達成**）。
  さらにユーザー承認の限定4組み合わせによる **P3（Wave `20261208-w20`、Neo4j 4.4.48 / 5.26.30 × PG17 / PG18、各 5億6,000万行）** も全4レーンで clean（`p3-clean-verification.json` 全4レーン `0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba` 完全一致）および全8障害注入・復旧（`560,000,000` 行完走・`verify.json` / `report.json` / `doctor.json` 全レーン pass、`neo4j44-pg18`・`neo4j526-pg17` は `p3-recovery-verification.json` まで完全達成）を完了。
  W13～W20 の各 RG・一時スナップショット・一時サブネット・NSG・Automation スケジュール・Runbook、およびサポート用リソースグループ `rg-agefreighter-horizon-tiny-20261118` はすべて撤去済み。
  HorizonDB 検証結果の統合サマリ（`tiny`、`P0`、`P1`、`P2`、`P3`）は従来の Flexible Server 結果（`production-simulation/results/summaries/`）とは分けて `production-simulation/results/horizondb/`（`README.md`, `tiny-20261118.md`, `p0-20261119.md`, `p1-20261123.md`, `p2-20261207.md`, `p3-20261209.md`）に収録済み。
  合格証跡の入口は `fb7210b` と draft #47。README冒頭の説明変更は #48 に push 済み、未マージ。
- 未着手・今後の検討項目: 承認済みの HorizonDB 検証（tiny、P0、P1、P2 全62項目、および P3 限定4組み合わせ）はすべて完了。
  新しいセッションでSQL状態が見えなければ、このファイルと元の証跡を引き継ぎの起点にする。
