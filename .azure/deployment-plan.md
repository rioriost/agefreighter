# HorizonDB qualification plan

**Status:** Validated

## Completed P3 wave — `20261208-w20` (4/4 scoped Neo4j 4.4.48 / 5.26.30 × PG17 / PG18 P3 lanes completed and retired)

Per user direction scoping HorizonDB P3 qualification to the 4 combinations of targets (`pg17`, `pg18`) and sources (`Neo4j 4.4.48`, `Neo4j 5.26.30`), Wave `20261208-w20` (`160,000,000` vertices + `400,000,000` edges = `560,000,000` records per lane, seed `20260829`, `64` shards, fixture root SHA-256 `317768fa308d98046c6b20b3cb6adfab33a10673c648d533332b6f5d772a582d`, expected oracle root SHA-256 `0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `5,600` range leaves) was executed and retired:

- **`neo4j44-pg18` (`evidence/neo4j44-pg18/evidence.tar.xz` SHA-256 `85504f8d8575d18c59cb3f00ffaaba53dce86c821f8e90fa62aa0779eedc3ba0`)**:
  - `clean` (`jobId = d3e6d836-2930-4d37-9131-cf8b77599e7e`, finished `2026-12-08T17:27:43.658487166Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,159,994`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 8ae5cb3288f3cbd35a8cdd9b814e2028c29d193e93a64bc921fb0617f6ac98ad`.
  - `recovery` (`jobId = c650953c-fb8f-4fb1-846d-354e3a90ab58`, `SIGKILL` at 25% / `140,060,000` rows + Neo4j source container stop/start at 40% / `224,180,000` rows, finished `2026-12-08T22:53:09.104579647Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,159,994`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = a218faea4a48beceed6b42dbbf0adb7c4072bbb6bbd8321b45a8f9a80621d2b8`.
- **`neo4j526-pg17` (`evidence/neo4j526-pg17/evidence.tar.xz` SHA-256 `f4c9b0beb97838014f5142b450ca01bb4715226929902093ae399c0f4caa54d4`)**:
  - `clean` (`jobId = b984b7d7-81b6-43b5-8a13-3d60a130d2d4`, finished `2026-12-08T17:20:32.39836404Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,160,087`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = a97dca63b6a5b4137b245cb0652cfc88f27fdd42985b1c1a0dad3c5d4595189c`.
  - `recovery` (`jobId = 7ae8dece-f36c-4923-b331-9d9ce3438053`, target connectivity drop at 60% / `336,060,000` rows + loader VM reboot `bootId = a07f26fa-bf02-406d-ae78-a5a2b3ab9c35 -> c9d87bf7-bd7b-4f86-9833-fa86be3ab0f5` at 75% / `421,280,000` rows, finished `2026-12-08T23:19:20.777903913Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,160,087`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 75beb7f774201ae869d49427e5729234491ca8dd82daa83377e3864de9c62290`.
- **`neo4j44-pg17` (`evidence/neo4j44-pg17/evidence.tar.xz` SHA-256 `8d305043f5c9416f5a15b5df5152b829c54f1116cf85a8bda95deaeca2e6ed34`)**:
  - `clean` (`jobId = 5f0fd0be-407c-42cd-b5c8-9717bfae0572`, finished `2026-12-08T16:49:50.577163998Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,160,326`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 9bbf01e33e8165b4db0e0bb8a8f2bb77b4b0aa8441f940e2b7c046df24e3825e`.
  - `recovery` (`jobId = 3750c46c-45c2-48a6-bffb-f4801ef06eb6`, `SIGKILL` at 25% / `140,060,000` rows + Neo4j source container stop/start at 40% / `224,160,000` rows, `segment3-complete` finished `2026-12-08T20:07:34.773797819Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,160,326` (exact byte match with clean), `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `verify.json` all 18 label catalog / physical row / durable identity checks `pass` (`errors: []`), `report.json` `outcome: pass`, `doctor.json` `outcome: pass` (archived from the guard-preserved OS disk snapshot when the 24-hour lease deadline reached during the final `ORDER_ITEM` scan of `rangedigest.TargetManifest`).
- **`neo4j526-pg18` (`evidence/neo4j526-pg18/evidence.tar.xz` SHA-256 `b4057b603d36d53ccf7e1bb9c7bc886eb90dd451bbadf84657502c4700a9e45a`)**:
  - `clean` (`jobId = bdd6fbfc-4ab8-486c-8c45-f5e9a2c1e7fb`, finished `2026-12-08T17:10:17.948121763Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,159,801`, `actualRoot = expectedRoot = 0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba`, `leaves = 5,600`, `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `sourceAfterRows = 560,000,000`, `sourceAfterDigest = 9c39b0b36c2cdb5e227a0e991496027902dd48aed8414aca98f65da62a3f71a1`.
  - `recovery` (`jobId = c7ea8f09-47bd-42a1-be98-fdc15c864acd`, target connectivity drop at 60% / `336,060,000` rows + loader VM reboot `bootId = b05270d3-fbf5-434f-87dd-ccfd9b52249b -> 4f6380c0-e79a-48c9-bd48-c6e6d87602f3` at 75% / `421,420,000` rows, `segment3-complete` finished `2026-12-08T20:54:43.437582361Z`): `committedRows = 560,000,000`, `committedBytes = 925,165,159,801` (exact byte match with clean), `rejectedRows = 0`, `nextBatchId = 28,001`, `generation = 1`, `verify.json` all 18 label catalog / physical row / durable identity checks `pass` (`errors: []`), `report.json` `outcome: pass`, `doctor.json` `outcome: pass` (archived from the guard-preserved OS disk snapshot when the 24-hour lease deadline reached during the final `ORDER_ITEM` scan of `rangedigest.TargetManifest`).

## Completed P2 waves — `20261207-w19`, `20261206-w14`, `20261206-w15`, `20261206-w16` PG17, and `20261206-w18` PG18 (all 62/62 P2 items completed and retired)

Per user approval to execute the remaining 20 P2 qualification items (`10/10`
Cosmos DB NoSQL and `10/10` Cosmos DB Gremlin backing documents) while
deferring P3 for separate approval:

0. **W19 (`20261207-w19`) — Completed (`20/20` Cosmos DB NoSQL and Gremlin backing document P2 cases) and retired**:
   All `10/10` Cosmos DB NoSQL P2 cases (`create`, `replace`, `append`,
   `upsert`, and `process` / `source` recovery) and all `10/10` Cosmos DB
   Gremlin backing document P2 cases (`create`, `replace`, `append`, `upsert`,
   and `target` / `loader-reboot` recovery) passed against private HorizonDB
   PostgreSQL 17 (`17.11` / AGE `1.8.0`) and private HorizonDB PostgreSQL 18
   (`18.6` / AGE `1.8.0`), each using `16,000,000` vertices / `40,000,000`
   edges (`56,000,000` base rows; `56,560,000` delta rows) over Private Link
   with Entra authentication and split clean leases (`create-replace`,
   `create-append-upsert`, and recovery).
   - Inventory (`~/.local/share/agefreighter/qualification/20261207-w19/inventory.json`): SHA-256 `5d06f6c2ae58ae3dc138367053ab7ffc23859741f9b683fef6ce7d33aa69b628`
   - **`cosmos-pg17` (`5/5` PASSED, evidence summary SHA-256 `c519647c61d3cdfed2c38f8eb2727497bd489463c04eb2b591434ac611dc6e15`)**:
     - Phase A (`create-replace` finished `2026-12-07T11:21:19.006725318Z`): `admissionSha256 = 87b4e5431902f658d0038a50b491558908ae701fca4e2e8f5b321b702f9e3608`, `targetCleanSha256 = c21570caf1a445d99017d6d8fbaf74e98b2f2506fbeb0e7fa21d9ea9ace711cc`, `sourceAfterSha256 = b997311362042b8774e5478c7875f4ce3605fbf98c9ba6a5b63c5267f0993e9b`
     - Phase B (`create-append-upsert` finished `2026-12-07T13:53:34.188664883Z`): `admissionSha256 = 3f4f08a146e9fee94a358bd087aee348c24e8ecb5d4ed5b385519d7b3c99fff8`, `targetCleanSha256 = 5e5a9949ec22837120567c7aec6c618d90464f85d6e4799d419405d791929746`, `sourceAfterSha256 = 2bc16bd7c484d06e8b7a62f2d411cf0e8f1ddd5618053e00189460683a0990ca`
     - Phase C (`process` recovery, `SIGKILL` at 25% / `14,000,000` rows, finished `2026-12-07T15:19:26.308347108Z`, `jobId = ffb5b525-7d85-4d93-8912-020f217eb2e2`): `recoveryAdmissionSha256 = 20c3bd6d64aafb4beca3a098eaa41ea2c97ce7f489c3f126cec22e62a44f7f1f`, `faultSha256 = ec8c29dc14d60de5232aec17426a4074eefcdb5a3bcf053fa2bc709715d315d0`, `resumeSha256 = e2d3070db418558e55a08c7787581312ab9e927abd6aa0e3bcdb4f332a4b3bf6`, `targetVerificationSha256 = efe3c1b3d13674c231d6f734663cf843c833844c6ef67c640a10a28f7b59bd8a`, `sourceAfterSha256 = 349ec27356d35ffc2974c7d287729908b0c3ff2229734824fbee23416f3006d9`
   - **`cosmos-pg18` (`5/5` PASSED, evidence summary SHA-256 `f7bfeec643598cd486d04d4a22996ec3241a9f6c800fab1bac4a8eed0df4fc26`)**:
     - Phase A (`create-replace` finished `2026-12-07T11:26:34.083220057Z`): `admissionSha256 = 83a97a270da281b1ca7d16c30208aae86ecded0f5263f9e978adb7386df7054d`, `targetCleanSha256 = c8fbab90cad1f2dc7f1240f7f7f6c9a0ed0f7a63702d841c81cbe1abfc831d93`, `sourceAfterSha256 = c2291493231e8d8025c2e3724f3cfe3d022d843cd56c70a9d04517fe275f0b5f`
     - Phase B (`create-append-upsert` finished `2026-12-07T14:18:56.871584371Z`): `admissionSha256 = 97f49033917c6a8ea5fba2db2136c36919e312c1ec3b1185c72364b55d4e19d1`, `targetCleanSha256 = d7298a585383444510530d03f3f590376049fc723f1a2a20384df4420f77af60`, `sourceAfterSha256 = 50db36145c5acf71ff1a62e5986ae8147257185e6ed168dd185bb3a68ff76a9c`
     - Phase C (`source` recovery at 40% / `22,400,000` rows, worker exit 79, finished `2026-12-07T16:30:03.876979353Z`, `jobId = e342176a-01e0-4916-9d0b-80ba656a6426`): `recoveryAdmissionSha256 = fcd4972b616a964b11b53280d838d958571c2ddd6382e65a8649e902bbf7b177`, `faultSha256 = 7bcb9b02594e2ccfdac6c46267bd9a5dbd1079e3719b8fbb38f39c1ca979f8b8`, `resumeSha256 = e2c119976adc2fa7652fd3a3d2f8849651d9c2270a2f860a17c7da7a93c1fbbe`, `targetVerificationSha256 = 45263db3c885d5fb9a3d60d8b9db6668ec66326a99c2bf0800f257aa2941ce4c`, `sourceAfterSha256 = 598bdcdc55f75c85fb8be083c215104c43450a5d8760e16cd9fbffc08b2a6974`
   - **`gremlin-pg17` (`5/5` PASSED, evidence summary SHA-256 `15fd9751a937eadf8565ad7441c68363e6d7fe506d30397a46eea47248bd9360`)**:
     - Phase A (`create-replace` finished `2026-12-07T15:26:39.386144723Z`): `admissionSha256 = e8980012d11361093d073a992673178fdf7bb19d9fdebfef9ab2ea50e6229434`, `targetCleanSha256 = 00bd2e786a1320b096aa13e4afbde2849bb142aa9234dfed6ecc5b3fa3dff818`, `sourceAfterSha256 = 2ef6d393ff173e1ff796d6897e5af142f200e27b2bfad8f3298ae3bfe9dc2790`
     - Phase B (`create-append-upsert` finished `2026-12-07T18:36:50.342831638Z`): `admissionSha256 = 4a4cd0b9cb5f71228edb253d73ead82f54678a149e807a9d2651503952b1f12e`, `targetCleanSha256 = 495daaaa25c7daca3f52f799bcab81d5c9ae95a1951e9553de99bea20e0b3a68`, `sourceAfterSha256 = cd98d8c1c7c7a421c677aab94ace530ca5fc9b151a4f6ccee3836d967b657062`
     - Phase C (`target` connectivity fault recovery at 60% / `33,600,000` rows, finished `2026-12-07T21:33:41.442271153Z`, `jobId = bd9adbf4-b064-4019-b78d-60eabf4fa9e7`): `recoveryAdmissionSha256 = 997c95f0825552d242ef9ceefe6e213aea2f81434ae616e16898c188ccd21321`, `faultSha256 = 41bffe1947e4b67789d26ebf331632a9082b8049f839ca79a9f780b3f6cbb742`, `resumeSha256 = 609acee3b6eeb5eb0dc58ce125d844332a069997e00a5b83db52fdba75c481b6`, `targetVerificationSha256 = 9cb6492d679fe1bf20b68edaecd9796291f6725a1752173cf1e46cb4afba45db`, `sourceAfterSha256 = 114fc3285aca4600f564e6e77c986fee182e3ba1481d9ea72628366fdcbc8748`
   - **`gremlin-pg18` (`5/5` PASSED, evidence summary SHA-256 `48cf5fe037bfaa4e11cbb44fd0d56c90d9fcd5d5401cfc671e3d054845ba5fe3`)**:
     - Phase A (`create-replace` finished `2026-12-07T15:26:39.402279572Z`): `admissionSha256 = bfd3a77fd51af34f6785f21b738f6f6027d1d7e1a5d04024935653cb13a54ebb`, `targetCleanSha256 = 4af931bad25451a5a7e44f5a46397b3f85a15e4ca8717f4bc28d1050c855ef1c`, `sourceAfterSha256 = f2e87a86eca38ac523746fc6f1b5e2193402b963d8d3d9558c067d28e0122ea3`
     - Phase B (`create-append-upsert` finished `2026-12-07T18:38:12.380144057Z`): `admissionSha256 = ae9bd7acf039150574973a3ad1f2ea6e4f5e50ad235c64d92bad9176da808a32`, `targetCleanSha256 = 4e3d633c4e78d8d3e813561a76142cc5104a037aef411b393ae0678458e8422d`, `sourceAfterSha256 = 127b710411f1f6fbbd654dfa8756200bc0904b3db7bffbce0faacee2fb102c0e`
     - Phase C (`loader VM reboot` recovery at 75% / `42,000,000` rows, `correlationId = 54bb3ff3-7de4-4c3c-bf1e-c3f34057e702`, `resumedBootId = 6702ce6d-8e08-46df-a4a6-037670558451`, finished `2026-12-07T21:02:28.206339287Z`, `jobId = a9440a92-ef1c-41c0-b1e8-754debfd73ce`): `rebootAdmissionSha256 = d293422891e522f5521537f272ba3a8156e322bd8d34545d60a3ddcbe42bdc83`, `armSha256 = 2743f92102455001f765fdb47f17ad714260feb35dc4713da5dd51987b827965`, `resumeStartedSha256 = 51c0026eb103d315d32ec78e709cf0986d2508ed57ff2273a58ad57e048cdb3c`, `targetVerificationSha256 = b4508f7bace186469e580ea58a117ada496751e5d1c51ffb72320a02f225fa94`, `sourceAfterSha256 = 0ddecfc012cb0297d307fc8d00963babcce0ff00fdf9bf9387902c3adf216062`
   - All 6 W19 resource groups (`cosmos-source`, `cosmos-pg17`, `cosmos-pg18`, `gremlin-source`, `gremlin-pg17`, `gremlin-pg18`) and W19 Automation schedules/runbooks were retired immediately after evidence collection.

1. **W14 (`20261206-w14`) — Completed (2/2 recovery cases) and retired**:
   Neo4j 4.4.48 `process` (`SIGKILL` at 25%) recovery on private HorizonDB
   PostgreSQL 17 (`17.11` / AGE `1.8.0`) and `source` container stop/start
   recovery (at 40%, worker exit 79) on private HorizonDB PostgreSQL 18
   (`18.6` / AGE `1.8.0`).
   - Prepared SHA-256: `9f3bcaad0489d829b8d990042a2f70733fa3c400f80eb8b0b857fe4d9d91cf94`
   - Candidate manifest SHA-256: `e702b699a95b64fafb47efe3a84dd38e01c852606124e25e158c26c91bf39060`
   - PG17 terminal verification (`state/clean-evidence-pg17-verified.json`): SHA-256 `6d8e07fae0eacc3dfcc6adf65270253267285af302b1519cfdb9881c6549a456` (`cleanSuiteSha256 = 293e152e6b217e28a01d8ba9c3284a7e571da46b57062a2f7f89f6403c748500`)
   - PG18 terminal verification (`state/clean-evidence-pg18-verified.json`): SHA-256 `6d8fa8ceac81885e877999c3f65af34718a0a6004234f79780a082646a6714b1` (`cleanSuiteSha256 = 1a1e26786e8e72876760a9ee7e0ac5e13e6c28aa1dba28c065043b211d831753`)
   - Snapshot-first retirement (`guard-retirement-readback.json`): SHA-256 `2b8c2531c1c67755cc809161794a86e1a0eddcf8d46bead5836f55933c2f4896` (verified at `2026-12-06T08:44:41.784400+00:00`; temporary snapshots, subnets, and schedules subsequently cleaned up).
2. **W15 (`20261206-w15`) — Completed (8/8 clean migration cases) and retired**:
   Neo4j 5.26.30 full 4-mode (`create`, `replace`, `append`, `upsert`) clean
   migration on private HorizonDB PostgreSQL 17
   (`rg-agefreighter-horizon-p2-20261206-w15-neo4j44-pg17`, subnet
   `10.86.3.128/28`, IP `10.86.3.132`) and private HorizonDB PostgreSQL 18
   (`rg-agefreighter-horizon-p2-20261206-w15-neo4j44-pg18`, subnet
   `10.86.3.144/28`, IP `10.86.3.148`).
   - Prepared SHA-256: `4bc32bf03038148d2d94ff417ebdc83194e4c4bc032dc2e9f9d60dfdc992dd86`
   - Candidate manifest SHA-256: `449e461ba3c1f35015b5e2d5a42de8c8d8236d0238de39fc6505456dd864a17d`
   - PG17 terminal verification (`state/clean-evidence-pg17-verified.json`): SHA-256 `b57a1c53ca5b6a3b5ff7392e95cf0da61f61fd3030aa1ab794b898e7c5bd5671` (`cleanSuiteSha256 = 399961254e78aa3bc11e7f2f2fcd2020e7e3335888fb0a5598c5d0f36dfd2ff4`, `sourceAfterSha256 = 621dce516baa531a0d72a1fbaea7a6d0da33425d137cced262398e41a0a32010`)
   - PG18 terminal verification (`state/clean-evidence-pg18-verified.json`): SHA-256 `a39d001b890ce6bd937ad4451bfde18771854695df0e39e14e3628cfbc79c3f1` (`cleanSuiteSha256 = 342928eb4bf13a70028bab431a182728a56c8160268c9537e7629b7e4941ba8d`, `sourceAfterSha256 = 0476f3952b13511a6a9a169053a86f0cb60021aef59c80429cb0da314b760f5b`)
   - Snapshot-first retirement (`guard-retirement-readback.json`): SHA-256 `2a8a20775b0bf5002d08d4a21149359be353c15fe433af3d1365af8677657d6a` (verified at `2026-12-06T11:35:30.659479+00:00`; temporary snapshots, subnets, and schedules subsequently cleaned up; `0` snapshots remaining in `rg-agefreighter-horizon-tiny-20261118`).
3. **W16 (`20261206-w16`) PG17 — Completed (`1/1` Neo4j 5.26.30 `target` recovery) and retired**:
   Neo4j 5.26.30 `target` connectivity fault recovery on private HorizonDB
   PostgreSQL 17 (`rg-agefreighter-horizon-p2-20261206-w16-neo4j44-pg17`,
   subnet `10.86.3.160/28`, IP `10.86.3.164`).
   - Prepared SHA-256: `ff5baa2772ba43364584d440372b8469231d0c52dca940b9180ba368707068f7`
   - Candidate manifest SHA-256: `c0e064a8526a637fa7b3fc0d40dc90866f6c56fc4c397db1e1d36b6679d2d8e4`
   - PG17 terminal verification (`state/clean-evidence-pg17-verified.json`): SHA-256 `4e4289ffae025cd786d6f07d1938936dc2a0e7d8f84b847bdfae23cdeeb2ef94` (`recoveryKind: "target"`, `cleanSuiteSha256 = ad9bacb7d942a039690f745f2a35726ac57eaf1ec01f464b84bbdc5ef1126a33`, `faultSha256 = fc484b786b1cd636e7902bec6440fd395bbc4b6cfce5236904c1b2d86b4262ef`, `resumeSha256 = b1811e1e108a75e0a4d3253857a5b094ff47303a05e1f71d3f2cc31dc53787ce`, `targetCleanSha256 = cfeb319564835961706449cfb78426b2dab939739d8a4c259a29b3898b2155de`, `sourceAfterSha256 = 9e83352c36bdee5fb9cc1ccb96cc68eb5e2b0febe5634addffd14efa5ba3b1cd`)
   - Retired immediately after PG17 verification along with W17 (`0` snapshots remaining in `rg-agefreighter-horizon-tiny-20261118`).
4. **W18 (`20261206-w18`) PG18 — Completed (`1/1` Neo4j 5.26.30 `loader VM reboot` recovery) and retired**:
   Neo4j 5.26.30 `loader VM reboot` recovery on private HorizonDB PostgreSQL 18
   (`rg-agefreighter-horizon-p2-20261206-w18-neo4j44-pg18`, subnet `10.86.3.208/28`, IP `10.86.3.212`).
   - Prepared SHA-256: `689d8549e99b67bfdd662615426f57c1a05085521fd206ee47a544f57ac19107`
   - Candidate manifest SHA-256: `df82c07802f2c4c44c5453e06f562d7ee5f0001e2270698af9990df7a22248fd`
   - Validation SHA-256: `a31927cf38298dff038d1fc5d13a60d6f283c63a1c094ce687e6da3a837cf5c2`
   - Preflight SHA-256: `11faba9aa372c3133594e310f562b75d2cea941b6ceacf3163cc4d9f894cdecf`
   - Enrollment configured SHA-256: `6911afa9906117d0ad24080b4ff82625f6c4bb687ffd3318a2a562af068d66b0`
   - Operator authorization SHA-256: `140d8e83ceffa37e4753c5dc4dc936137f804ab275313026a97b3bd484e8caf0`
   - Live enrollment SHA-256: `80263829cafe86e5dc4b7992264139b694b7cd7422c5ba8bc298a59700bc0799`
   - PG18 terminal verification (`state/clean-evidence-pg18-verified.json`): SHA-256 `eb9c8934103453f27eae8758856a0502db2b6c090caf4ac33f9c5d3fa6fb69b1` (`recoveryKind: "loader-reboot"`, `cleanSuiteSha256 = e6b8120ead827e923b9f990b918ede76090a8aacd2389b14e2b5171669b0033c`, `faultSha256 = df9a2f742dc503c014bfe7f0b233cf35c1f6d5744bbb1b409985f748c79f3a29`, `resumeSha256 = 65254ce692eb051d468a6d1c880705a24f9949c0412bd8ad1375ec073e65b538`, `targetCleanSha256 = 7459c427a9f9c1401a21e3ee1e441360eaa33ad1e2e26d379fdc619e834036b3`, `processCompletedSha256 = 21faa45ffe6b311a39af820cd36bf5b44e37ae07e74ac080a364812889329bd7`, `sourceAfterSha256 = 68d32f706da1dc606ca2b045a245a302bb11e469e8d966a46e0e2f1e2540ceb2`, `bootId = 60dc656d-91a9-4327-8259-726bedecca1d -> resumedBootId = 6cb952da-12ce-434b-84cb-c87055fff101`)
   - Retired immediately after PG18 terminal verification (`0` active `rg-agefreighter-horizon-p2-*` resource groups, `0` snapshots, and `0` P2 subnets/NSGs/schedules/runbooks remaining).

## Completed predecessor — `20261206-w13`

W13 is a new, sealed Japan East zone 1 pair for full Neo4j 4.4.48
qualification against private PG17 and PG18. The user approved direct
retirement of W12's resource groups (since the W12 `clean-start` stop root
cause was known and fixed) and initiation of W13 (scope receipt SHA-256
`b69555416dd52566beeab6c334062544cc1de959d90b5da681b649a2015bccbb`).
Before W13 sealing, W12's background processes were stopped and both W12
lane resource groups were deleted directly without OS disk snapshots and
verified HTTP 404 absent via GET-only readback (retirement receipt SHA-256
`b9aeb04935115267ec34744cf3d60c04467a98b7610ed1c87fbc00ac0e4ad645`).

The only new lane groups are
`rg-agefreighter-horizon-p2-20261206-w13-neo4j44-pg17` and
`rg-agefreighter-horizon-p2-20261206-w13-neo4j44-pg18`. Scope is limited
to group-only `CostControl=Ignore`, lane-scoped Automation Contributor
for individually approved snapshot-first retirement, and four interleaved
schedules. The source subnets are `10.86.3.64/28` and `10.86.3.80/28`
with pinned private IPs `10.86.3.68` and `10.86.3.84`. There is no public
writer, NAT fallback, shared route or tag change, or write to a predecessor.

December 5 JST: live validation **before 21:11**, preflight and apply start
before **21:16**, writes before **21:21**, first Guard **21:26**, and clean
start before December 6 **03:39:30**. December 6 JST: lease ends **13:26**
and the guard tail ends **17:26**. W13 carries the `p2Neo4jWriterAdmission`
clean-profile JSON fix (`qualification.test` SHA-256
`941d5af29a273d1be12bd643852829d1d0ed9b974f662dc0774e34d504ffa278`) and
hardened read-only ARM token retry (`run-clean-pair.py` SHA-256
`366b25f9cb8e2c4486f4112e275310ae16df01342e2591903647d7a16076a70c`).

Prepared SHA-256 `32aa6d4f5a96143e20495088637190053fa2e905b23d754cdd83e119fc9b3ad5`;
manifest SHA-256 `814075413c65418f694d50ad6ddc2d85890924e8019f7721a1769c75eb495106`.
In-window grouped and daily posted costs reconciled to USD 946.67, with
USD 6,331.79 posted plus remaining commitments under the USD 6,400 W13
commitment baseline, USD 6,890 conservative envelope, and USD 6,950 W13-only
guard ceiling.

### W13 validation steps

- [x] Fresh four-scope Policy, exact Provider validation and FullResourcePayloads preview.
- [x] Formal build and static-role verification record.
- [x] Fresh grouped cost, quota and 14-target enrollment preflight.

### Section 7: Validation Proof — W13

Live `validate-horizondb-p2-neo4j44-stage.py --stage enroll` completed at `2026-12-05T12:08:53.004341+00:00` (SHA-256 `41b674f5981f3a3dc3f9f6259aeb2d88bba396e2f5b373d13fc54e3b305877af`). Independent four-scope Policy, Provider validation and exact FullResourcePayloads matched the original two groups and two grants. The pinned build was reverified. Static RBAC review confirmed Automation Contributor for management only in each new lane and loader Monitoring Reader on its own writer cluster only.

Live `check-horizondb-p2-neo4j44-enrollment.py` checked `2026-12-05T12:08:55.230024+00:00` (SHA-256 `a7380602bfd4ac55e0edd26562a593639f9036b286437625e630d7eb0072d449`), with 14 absent targets, fresh Japan East quota and USD 6331.7917292692613 posted plus commitments. Original confirmed scope SHA-256 `b69555416dd52566beeab6c334062544cc1de959d90b5da681b649a2015bccbb`. No Azure writes yet.

### W13 enrollment, full clean-pair migration verification, and immediate retirement

The original W13 enrollment was submitted once at 21:08:55 JST (`12:08:55Z`)
and verified by GET-only observation at 21:09:31 JST (`12:09:31Z`)
(`enrollment-configured.json` SHA-256
`6d23c1145626725a5f0385f393ba483fbccaf3ae32b1a368f2e94c1014c86c92`,
`operator-authorization.json` SHA-256
`5ccbde5bc09feff0a03ddea2c958ba5e581936d78f1639a8dee439d876415f6e`).
The original operator (PID `33970`) verified the first scheduled Guard's
paired `retain` at 21:27:03 JST (`live-enrollment.json` SHA-256
`5384dd8649ea8d91a9bfa80a7de73ddb29397ac52b92fbbd8dd721108883a73e`),
both private workers at 21:28:46 JST (`workers-live-verified.json` SHA-256
`f4ebde3858cd1f68142171e4cf5be55a2e082eb522223aa9b72a5763a02d71bd`),
both private HorizonDB PostgreSQL 17/18 writers at 21:46:49 JST, both
private endpoints by 21:49:41 JST, AGE/admin setup by 21:53:01 JST, all
four loader parts on both lanes by 21:54:52 JST, both full 56,000,000-row
fixtures by 22:50:32 JST (PG17 SHA-256
`76a9d2219c6b27f2a0abcb48aa2a1a1f787d76a8370cb7076b494312576b2c25`,
PG18 SHA-256
`9d6c65ec5e4ebda5ac6592d65b9b49bd58c860e59af7bd7e78b72e45fa5e9eb7`),
both original seeds exiting 0 by 23:51:50 JST (PG17 SHA-256
`7e4d12eb9c19c62f8ed7ef9f7b5b49b0ca44c99e46c8e0f1053be32717393821`,
PG18 SHA-256
`2562bdca717226d7524bf56ff7878223fb2a732a3dd09d425a27d70b5c0c9883`),
both private source VMs booted and verified by 23:55:34 JST (PG17 SHA-256
`1649f7109a3a83024aa490c73fd12650082a9d2732ff5ba153fa39d1abdf19df`,
PG18 SHA-256
`49514042e90cf8502d45a60df86f49e8a9c5a9fc3d79647c9c2bbfe754fb2237`),
all four original OS disks frozen at 23:55:42 JST (`retirement-frozen.json`
SHA-256
`f74b5ccd89106d05fdd6a1ac52f560836dd2dd1905b65f9caa35f384cce59652`),
both `writer-sql` checks passed at 23:56:15 JST (PG17 SHA-256
`bcdf27690f7e6c90bd274568d70bbde3b49788b76835ef1a02c5bcad85c372fa`,
PG18 SHA-256
`12bdabbd9b6f0bd9f689520e37464fb11be9d00ca717ca176a520025a34beee9`),
and both `source-before` full parity readbacks passed with exit 0 by
December 6 00:25:10 JST (PG17 SHA-256
`0e25fc1172a7ac08475a66efeb0da8474fa1144b97c1aa4e2638484f397fd2aa`,
PG18 SHA-256
`ffdd77d996d544f00b712b29f30d7023c637186a850f813bf73c7ca919b8ff8e`).

Both `p2-neo4j44-clean-start` commands succeeded (`exitCode: 0`) at
00:25:53 JST (PG17, `invocationId = 04a411a24ffa4e3ea090869d7faee93b`) and
00:26:12 JST (PG18, `invocationId = 0d4c7f01322f462fa70ec60c069396d4`),
and `agefreighter-p2-neo4j-clean.service` ran restart-free (`NRestarts=0`)
through all four migration modes (`create`, `replace` with atomic generation
switch `1 -> 2` and retained backup, `append`, `upsert`) and full
`source-after` parity readback, exiting `0` at 04:38:37 JST (`19:38:37Z`) on
PG17 (`17.11` / AGE `1.8.0`) and 05:02:21 JST (`20:02:21Z`) on PG18 (`18.6` /
AGE `1.8.0`). After normalizing `systemd-run`'s unit-creation stderr and
same-second `clean-evidence` RunCommand timestamps in memory without
modifying any sealed file in `20261206-w13/candidate/` or
`state/prepared.json` (and updating
`production-simulation/scripts/horizondb_p2_launcher.py` and
`production-simulation/scripts/verify-horizondb-p2-neo4j44-clean.py` in the
working tree), one-shot `p2-neo4j44-clean-evidence` was dispatched and
terminal verification succeeded on both lanes at 09:55:44 JST (`00:55:44Z`):
- `state/clean-evidence-pg17-verified.json` SHA-256: `9deda14eb39b7d42695471096cf39bd5412e9388be6f93b64edfecdbcabe658b` (`cleanSuiteSha256 = 874ea7191165191efa895b7cc1695d7cd2794d0f837771b717b4449d45afc00d`, `sourceAfterSha256 = db46ebbd12f62b12a9c1a875077dba0264a6a0fc685c51672bd0809938d3ed06`)
- `state/clean-evidence-pg18-verified.json` SHA-256: `aa7c8374107be17c0ab801f8cecb1aad2db36b9679dbb967a73ca8b82cea0895` (`cleanSuiteSha256 = a63f231445d655ead2c890b894c1edeef315eaa2a7b7edc405a6744720f70881`, `sourceAfterSha256 = 1302f595865a7349a17b3b1e1f1c4f784f02af015a5b8004e6b200bd10b08d75`)

Scheduled December forecast checkpoints:
- 21:44:05 JST (`after-first-guard` SHA-256 `fe78abae23771dbbab900c4f48e1d6b3419ff48591be94ea7550e72c8edf81da`): **USD 3,196.91** (posted **USD 946.67**)
- 00:49:00 JST (`during-staging` SHA-256 `34f510d20b139549174cc20b60ff4a389b101fef1740b5f822805d282e13051c`): **USD 3,220.26** (posted **USD 970.02**)
- 04:19:00 JST (`after-clean-start-cutoff` SHA-256 `bb51ea789430eb3486f3303b95c6b777478da854aacb15646184b658a4377bac`): **USD 3,265.30** (posted **USD 1,015.06**)
- 10:39:00 JST (`after-immediate-retirement` SHA-256 `a731c63adaf45b6d45d3e3e9924bc587b60921da32032945ca3967a3b4c6d5de`): **USD 3,364.33** (posted **USD 1,066.68**)

Following user instructions at 10:27 JST to execute immediate retirement and
delete obsolete snapshots in `rg-agefreighter-horizon-tiny-20261118` for cost
compression:
1. Both W13 lanes were retired snapshot-first at 10:37:32 JST (`01:37:32Z`),
   and the unmodified sealed `candidate/verify-horizondb-p2-neo4j44-retirement.py`
   verified HTTP 404 absence of both W13 resource groups, clusters, and
   private endpoints, all 18 predecessor lane resource groups (`w03`–`w12`),
   the four original W13 OS disk snapshots, and unchanged retained VNet/NAT/NSG
   (`guard-retirement-readback.json` and `guard-retirement-independent.json`
   SHA-256 `077f3a46574842cf8448db9427471ad31ad1b8eecadc29983854a454e1e4fe43`).
2. All 77 obsolete snapshots from prior waves (`p1-canary`, `p1-csv`,
   `w01`–`w11`) plus the 4 W13 snapshots (after retirement verification
   completed) — **81 snapshots total** — were deleted and verified HTTP 404
   absent from `rg-agefreighter-horizon-tiny-20261118` (`0` snapshots remaining).

## Approved successor — `20261206-w12`

**Status:** W12 stopped before transfer; direct retirement independently verified.

W12 is a new, sealed Japan East zone 1 pair for full Neo4j 4.4.48
qualification against private PG17 and PG18. The user approved immediate
retirement of W11's resource groups and all operations needed to start W12
(scope receipt SHA-256 `4f502e79da8e161a686918330e3f124d31a5b8767696c8d283e319a2dc3857b7`).
Before W12 sealing, W11's two placed loader VMs were deallocated, their
original OS disks were preserved as private incremental snapshots in
`rg-agefreighter-horizon-tiny-20261118` (`afhs-20261118-e8e9789a7517d8e4`
and `afhs-20261118-91f295208dd1bd7c`), and both W11 lane resource groups
were deleted and verified HTTP 404 absent (retirement receipt SHA-256
`e93bac7a8e3565d878b2121a74218a919ff040f5eb2836a4bfd42d9c7315fdb1`).

The only new lane groups are
`rg-agefreighter-horizon-p2-20261206-w12-neo4j44-pg17` and
`rg-agefreighter-horizon-p2-20261206-w12-neo4j44-pg18`. Scope is limited
to group-only `CostControl=Ignore`, lane-scoped Automation Contributor
for individually approved snapshot-first retirement, and four interleaved
schedules. The source subnets are `10.86.3.32/28` and `10.86.3.48/28`
with pinned private IPs `10.86.3.36` and `10.86.3.52`. There is no public
writer, NAT fallback, shared route or tag change, or write to a predecessor.

December 5 JST: live validation **before 16:20**, preflight and apply start
before **16:25**, writes before **16:30**, first Guard **16:35**, and clean
start before **22:48:30**. December 6 JST: lease ends **08:35** and the
guard tail ends **12:35**. W12 carries the hardened read-only ARM token
retry, cached parent-to-child readback token reuse, and MSAL pre-refresh
window check (`run-clean-pair.py`
SHA-256 `366b25f9cb8e2c4486f4112e275310ae16df01342e2591903647d7a16076a70c`).

Prepared SHA-256 `87c2cf7cfc350235a34a2b6edc1cde215e3508a0dfa958060bba8d6d8496bd0d`;
manifest SHA-256 `4881ae6c94ad10e58193c730d3a588e2a8a57e6809c216ab86e26bba221e1f4d`.
In-window grouped and daily posted costs reconciled to USD 925.70, with
USD 5,933.81 posted plus remaining commitments under the USD 6,000 W12
commitment baseline, USD 6,490 conservative envelope, and USD 6,550 W12-only
guard ceiling.

### W12 validation steps

- [x] Fresh four-scope Policy, exact Provider validation and FullResourcePayloads preview.
- [x] Formal build and static-role verification record.
- [x] Fresh grouped cost, quota and 14-target enrollment preflight.

### Section 7: Validation Proof — W12

Live `validate-horizondb-p2-neo4j44-stage.py --stage enroll` completed at `2026-12-05T07:15:13.933690+00:00` (SHA-256 `1cc13f7484689a7e06b2c360df6d2f9db933d82ca6e0473f88afb7148b14d75e`). Independent four-scope Policy, Provider validation and exact FullResourcePayloads matched the original two groups and two grants. The pinned build was reverified. Static RBAC review confirmed Automation Contributor for management only in each new lane and loader Monitoring Reader on its own writer cluster only.

Live `check-horizondb-p2-neo4j44-enrollment.py` checked `2026-12-05T07:15:16.191475+00:00` (SHA-256 `54b468b1e1f8ec708c3a2e91b6aaf36106eac571002ade4c3fd15120b71044b6`), with 14 absent targets, fresh Japan East quota and USD 5933.81434875641545 posted plus commitments. Original confirmed scope SHA-256 `4f502e79da8e161a686918330e3f124d31a5b8767696c8d283e319a2dc3857b7`. No Azure writes yet.

### W12 execution, `source-before` verification, and stop before transfer

The original enrollment was submitted once at 16:15:36 JST and verified
by GET-only observation at 16:16:09 JST (`enrollment-configured.json`
SHA-256 `e300edc011016fee8d88bdec7802473af68ad8ea838a68b9c4bc5af5a89f3fbc`).
The original operator (PID 22125) verified the first scheduled Guard's
paired `retain` at 16:36:06 JST (`live-enrollment.json` SHA-256
`b7a7a3a1f25841e1065662850dcd0758f42db549401fd0b34531f18532f9a77e`),
both private workers at 16:45:19 JST (`workers-live-verified.json` SHA-256
`4b802745318f58e4f747075b47961e72b2a00bcf6930ee9eb17e841f90388bdc`),
both private HorizonDB PostgreSQL 17/18 writers at 17:02:20 JST, both
private endpoints by 17:05:39 JST, AGE/admin setup by 17:09:01 JST, all
four loader parts by 17:10:54 JST, both full fixtures (56,000,000 base
rows each) by 18:06:59 JST, and both original seeds exiting 0 by 19:07:20
JST. Both private source VMs were placed and verified by 19:12:22 JST
(PG18 SHA-256 `911d6156bf0cf62fdc455cba2368a836e2bafd8f792140e829eb7f24b6636093`,
PG17 SHA-256 `04b4a890580062e8c863d3fb3923f29a50cc59bdea136316ec6f750a58b561b1`),
all four original OS disks were frozen at 19:12:28 JST
(`four-original-os-disks-frozen.json` SHA-256
`47d00660f78d58880f8fce3f5e33cfcce5c9c9e4440f2cc6882ca319c37bbba7`),
both `writer-sql` checks passed at 19:13:11 JST, and both original
`source-before` runs passed with exit 0 at 19:42:41 JST (PG18 SHA-256
`36dec744bed6dff02d0dee2d7b5b086cf1be085c867cc50463d6c3313b46d8c6`)
and 19:43:01 JST (PG17 SHA-256
`35c2a881839c7cf414998061a6765abaa9f911dd357b70b0f1b9931edbe7eb4a`).

At 19:43:35 JST (PG18) and 19:43:54 JST (PG17), `p2-neo4j44-clean-start`
stopped with guest `exitCode: 1` (`Neo4j service did not become active;
preserve the private log and do not replay`) because
`p2Neo4jWriterAdmission` in `horizondb_p2_neo4j_migration_test.go`
lacked three clean-profile JSON fields (`writerPrivateIPv4`,
`writerSqlSha256`, `loaderVmId`) emitted by
`review-horizondb-p2-neo4j44-clean.py`, causing `p1ReadJSON`
(`DisallowUnknownFields()`) to reject `neo4j-migration-admission.json`
before any Bolt or PostgreSQL connection was opened. Independent GET-only
readback at 19:49:10 JST (`clean-start-stop-independent.json` SHA-256
`ab53a97316ebf45c2a1bf11bccd211c239011092f1f6008f061486537becf801`)
confirmed `p2-neo4j44-clean-evidence` is HTTP 404 on both lanes, no
`clean-evidence` review/approval/intent exists, and all four original OS
disks remain intact. The 16:53 JST (`after-first-guard` SHA-256
`882b20b62cd6648ee6859cb44150278f1b30143ebaff0bd3911f238ce61f31fd`)
and 19:58 JST (`during-staging` SHA-256
`4714b1cecf2935455622a40603e0df08ddfd97b55267a5bd7d0b3bd08ba1fb3a`)
December forecasts were both **USD 3,183.28** (posted **USD 927.02** and
**USD 932.03**). Do not replay W12; both W12 background processes were stopped and both W12
lane resource groups were retired directly per user instruction (`direct-retirement-independent.json`
SHA-256 `b9aeb04935115267ec34744cf3d60c04467a98b7610ed1c87fbc00ac0e4ad645`).

### Sealed successor — `20261206-w13` (`preparedSha256 = 32aa6d4f5a96143e20495088637190053fa2e905b23d754cdd83e119fc9b3ad5`)

`p2Neo4jWriterAdmission` in
`production-simulation/horizondb_p2_neo4j_migration_test.go` (SHA-256
`d7a7aabe9cdf3dba6b8e35dfe9aae6a15842f5a8530db91c50524f8bc13d9d72`)
was updated to accept and validate `writerPrivateIPv4`,
`writerSqlSha256`, and `loaderVmId` under `cleanProfile`. Using GET-only
verified unused subnets `10.86.3.64/28` (`10.86.3.68`) and `10.86.3.80/28`
(`10.86.3.84`) (network readback SHA-256
`d3f7e06c055b022cf1a24510806ad7cffe523949462623997ff9137170caab6f`),
the local W13 draft (`w13-route-draft`) reproduced deterministic double
Go 1.27.4 `linux/amd64/v1` builds (`local-build-receipt.json` SHA-256
`7319e2928c9f343e7ddefcbf9f9b7fe202a8e93db49afe1378e95f0919d2d533`,
`qualification.test` SHA-256
`941d5af29a273d1be12bd643852829d1d0ed9b974f662dc0774e34d504ffa278`,
`horizon-writer-probe` SHA-256
`5e59832351aedb864e5039690d159c56f638893bbde59e4dc571a709fa6bf0e3`),
compiled ARM templates (`local-template-receipt.json` SHA-256
`74c0221081fd9b8c0842409f185c07994f33e72437e3a3a8b58b4e6cbeb4cd84`),
4-part inline loader bundle (171,928 bytes, `local-delivery-receipt.json`
SHA-256 `737395c068a762fbace0d415368d265941c1c6af47aedcc4c4003e4fc2cd2aee`),
and offline unpack/verification (`offline-loader-install-readback.json`
SHA-256 `2106e3cfbb7b59368f2510ace8521350ccecae8b3f6684cbc5c83660f7daaa57`).

## Approved successor — `20261205-w11`

**Status:** W11 stopped before transfer; snapshot-first immediate retirement independently verified.

W11 is a new, sealed Japan East zone 1 pair for full Neo4j 4.4.48
qualification against private PG17 and PG18. The user approved this exact
enrollment and both snapshot-first retirements separately (scope receipt
SHA-256 `2d90618b8faa36c738ed82ba1c6b30baff3800ea441ad35a53abb2c95cabbf13`,
recorded 10:37:21 JST). Before enrollment, the independent W10 retirement
evidence and live inventory confirmed all seven predecessor pairs and
both requested W11 groups absent.

The only new lane groups are
`rg-agefreighter-horizon-p2-20261205-w11-neo4j44-pg17` and
`rg-agefreighter-horizon-p2-20261205-w11-neo4j44-pg18`. Scope is limited
to group-only `CostControl=Ignore`, lane-scoped Automation
Contributor for individually approved snapshot-first retirement, and
four interleaved schedules. The source subnets are `10.86.3.0/28` and
`10.86.3.16/28` with pinned private IPs `10.86.3.4` and `10.86.3.20`.
There is no public writer, NAT fallback, shared route
or tag change, or write to a predecessor. Japan East headroom is
93/92/100 vCPUs (regional/Dds v5/Ebds v5; need 32/16/16).

December 5 JST: live validation **10:37 to before 11:22**,
preflight and apply start before **11:27**, writes before **11:32**,
first Guard **11:37**, and clean start before **17:50:30**.
December 6 JST: lease ends **03:37** and the guard tail ends **07:37**.
The new guard accepts only this exact first scheduled instant. Do not
replay, backdate, or extend the wave if approval or a deadline is missed.

The 15:00 JST (`during-staging`) Azure December forecast was **USD 3,183.10**
including **USD 925.70** posted (receipt SHA-256
`535bfecaa59195005e96502a3232020273732e144c0cd587e20594290cbdfa12`,
unchanged from 14:23 JST). W10 has USD 80.14 posted to its exact retired
groups, not a final invoice. W11 has an internal USD 5,600
commitment baseline, USD 490 reserve (USD 390 execution and cleanup,
USD 100 posting lag), **USD 6,090 conservative envelope**, and a
**USD 6,150 W11-only guard ceiling**. These are not the expected bill.
The USD 3,750 Azure Budget is unchanged. In-window grouped and daily
posted costs reconciled to USD 888.44. The enrollment preflight
confirmed USD 5,536.09 posted plus remaining commitments.

Prepared SHA-256 `dd01e1df14f137236623a31a3af891a6c38967046d737a91dd84655bad31f413`;
manifest SHA-256 `8f2f911f3381d27cd99eb056118478c50d26359eccbcd0ffaedfd54a6d78ca28`.
Pinned double Go builds match, the four compiled ARM templates were
verified, and 90 focused tests passed. W11 carries the timestamp and
TLS helper mode corrections. The sealed loader matches the four
reviewed parts (171,856 bytes) and the original driver verifies its
inputs. These are local preparation proofs, not live authorization.

### W11 validation steps

- [x] Fresh four-scope Policy, exact Provider validation and FullResourcePayloads preview.
- [x] Formal build and static-role verification record.
- [x] Fresh grouped cost, quota and 14-target enrollment preflight.

### Section 7: Validation Proof — W11

Live `validate-horizondb-p2-neo4j44-stage.py --stage enroll` completed at `2026-12-05T01:39:23.228273+00:00` (SHA-256 `a1eafd62ac34ce3512cd100d8b131ed1b0ce4b5fe1981ee9f5ec179b81f4f266`). Independent four-scope Policy, Provider validation and exact FullResourcePayloads matched the original two groups and two grants. The pinned build was reverified. Static RBAC review confirmed Automation Contributor for management only in each new lane and loader Monitoring Reader on its own writer cluster only.

Live `check-horizondb-p2-neo4j44-enrollment.py` checked `2026-12-05T01:39:25.442700+00:00` (SHA-256 `c162bce078cb41e40d3636e06f9ffce7859fc640aca363c83d0565f3a108102f`), with 14 absent targets, fresh Japan East quota and USD 5536.092726679844 posted plus commitments. Original confirmed scope SHA-256 `2d90618b8faa36c738ed82ba1c6b30baff3800ea441ad35a53abb2c95cabbf13`. No Azure writes had been made at preflight.

### W11 enrollment verification

The original enrollment was submitted once at 10:39:34 JST. Separate
GET-only observation at 10:40:10 JST verified the two empty lane groups
and scoped Contributor assignments, the original published runbook,
and four hourly schedules with matching links. Configured receipt
SHA-256 `75f3f2ef66684b8861e7046389967f3f11269fcb5a92c54c3119edfef5d9f2f9`.
The original operator (PID 5819) verified the first scheduled Guard's
paired `retain` at 11:38:07 JST and both private workers at 11:40:11 JST.
Both private writer links and AGE/admin setup were verified by 12:07:29
JST. All loader parts and both full fixtures (56,000,000 base rows each)
were verified by 13:03:56. At 13:18:40 JST both local seed pollers stopped
when the Azure CLI ARM token request exceeded eight seconds. Independent
14:25 JST GETs verified original seed exits 0 at 14:00:25 and 14:08:18,
the original two loader OS disks, no source placements, and no clean
command. Stop receipt SHA-256
`dea79b83511d42d90baa55f53fa9643d0212e77d1bbf8e71e18d313c77b3ae9c`.
There was no transfer and W11 is not qualified. Do not replay.

The forecast observer (PID 5885) remains scheduled through December 6
at 07:42 JST. A separate GET-only observer (PID 80506) will recheck no
transfer after the clean cutoff and verify snapshot-first retirement of
the two placed loaders after the 03:37 JST lease expiry. No full-pair
freeze, manual removal, or lease extension occurred.

## Approved successor — `20261204-w10`

**Status:** W10 stopped before data transfer; original snapshot-first retirement independently verified.

The user explicitly approved the exact subscription, Japan East zone 1,
two-group tag and Contributor exception, new subnets and schedules,
W10-only guard ceiling and first guard time. They individually approved
snapshot-first retirement of each new lane group. No approval extends
to predecessor or retained resource deletion.

The user directed the next wave to start the same day and asked for
continued cost forecasting without treating the Portal budget as a
launch constraint. The Azure budget `FDPOAZUREBUDGET` remains USD 3,750.
At 11:06 JST the official December forecast was **USD 2,671.13**,
including **USD 671.32** posted. The 11:07 JST grouped cost refresh
retained the previous commitments less only exact posted overlap:
USD 5,124.15 before W10.
The sealed guard baseline is USD 5,150, with **USD 490** for W10
(USD 390 execution and cleanup, USD 100 posting lag). The resulting
**USD 5,640** conservative envelope is not the expected bill. The
proposed **USD 5,700** internal stop ceiling applies only to W10.
Forecast receipt SHA-256
`54e1b6b3d17629633e1dfda3e75121cf78e665c3aae5f8898a2b3960dac963cf`;
grouped cost receipt SHA-256
`b3e4d7541548ba5cdecc3c116b7920e1ce1f5de4cb40defcbcad156b57954479`.
The in-window refresh is recorded under W10 live enrollment below.

The scope is subscription `67c417f3-5a13-446c-afb9-40cd87f2fdb7`,
Japan East zone 1, full Neo4j 4.4.48 qualification on private PG17
and PG18. Only `rg-agefreighter-horizon-p2-20261204-w10-neo4j44-pg17`
and `rg-agefreighter-horizon-p2-20261204-w10-neo4j44-pg18` receive the
group-only `CostControl=Ignore` exception and lane-scoped Contributor
for snapshot-first guard retirement. The original snapshots are preserved;
only the two new groups may be retired. The new source subnets are
`10.86.2.224/28` and `10.86.2.240/28` with pinned IPs `.228` and `.244`.
No public writer, NAT fallback, shared route change or predecessor write.
GET-only checks verified both ranges unused, all six predecessor pairs
and W10 groups absent, and 93/92/100 Japan East vCPUs available
(regional/Dds v5/Ebds v5; need 32/16/16).

Approved December 4 JST: exact validation **13:07 to before 13:52**,
preflight and apply start before **13:57**, writes before **14:02**,
first guard **14:07**, and clean start before **20:20:30**.
December 5 JST: lease ends **06:07** and the guard tail ends **10:07**.
The four new schedules in the retained Automation account recur hourly
at 15-minute offsets. W09 approval does not authorize W10. If W10
approval or any immutable deadline is missed, do not write, backdate
or extend.

At 11:15:36 JST, local coordinator PID `26904` recorded its exclusive
launch intent and began waiting for the original 13:07 JST validation
window. It was configured to proceed once only if in-window live checks
passed and the enrollment remained empty, and to require independent
configured readback before arming the migration driver. Logs and receipts
are in the private W10 candidate directory.

Read-only Azure Cost Management forecasts are scheduled for December 4
at 14:25, 17:30, and 21:00 JST, and December 5 at 10:12 JST. These
reports distinguish actual/forecast subscription billing from the W10
reserve, envelope and ceiling, and do not gate the coordinator.
The 11:17 JST refresh was unchanged at USD 2,671.13 including
USD 671.32 posted (SHA-256
`9eb3190bec5bd918967f0c3fe38cb73ee84bdec7a1ef115a5ceb77963ed828e2`).

### All validation checks pass — W10

- [x] Core CLI, authentication, Bicep lint/build and advance dry-run.
- [x] Independent pinned Linux builds and W10-focused regressions.
- [x] Fresh four-scope Policy, exact Provider validation and FullResourcePayloads preview.
- [x] Formal build and static-role verification record.
- [x] Fresh grouped cost, quota and 14-target enrollment preflight.

### Section 7: Validation Proof — W10

Live `validate-horizondb-p2-neo4j44-stage.py --stage enroll` completed at `2026-12-04T04:08:04.570997+00:00` (SHA-256 `4ae061b77d7e50c80b3e72105037a18ae00daabee0457dbbe130c9446302d808`). Independent four-scope Policy, Provider validation and exact FullResourcePayloads matched the original two groups and two grants. The pinned build was reverified. Static RBAC review confirmed Automation Contributor for management only in each new lane and loader Monitoring Reader on its own writer cluster only.

Live `check-horizondb-p2-neo4j44-enrollment.py` checked `2026-12-04T04:08:06.951029+00:00` (SHA-256 `80db5ee03b93a88de8bd64b13f8e4160a540cfb485183debcc09125699bf6351`), with 14 absent targets, fresh Japan East quota and USD 5124.818140521344 posted plus commitments. Original confirmed scope SHA-256 `71d2ea2c10203ef21e825864c9af0ffc3d310fbf43d371a1a6909cd1360f810c`. No Azure writes yet.

### Section 7: Preparation evidence — W10 (not live approval)

The sealed candidate lives in
`~/.local/share/agefreighter/qualification/20261204-w10/`.
Manifest SHA-256 `ad9a8ca58796d7287c58871c87ecf591171a96f5edb5c7125a43dfcf4e8d7102`;
prepared SHA-256 `07f3ba171b40fa6f2b49b143e2d4fda25974b06cd3540628fbcefcb6426bf370`.
Independent pinned Linux builds matched. Four Bicep templates compiled
and linted. The 90 focused tests passed, including same-second terminal
proof, exact W10-only ceiling, and rejection of an extant predecessor
before the disk/network freeze. The operator verified its sealed inputs
without arming. The subscription Bicep dry-run passed at 11:07 JST:
five creates, zero modifications or deletions, and compiled bytes
matched the sealed enrollment ARM. This is diagnostic only; fresh
Policy, exact Provider validation, FullResourcePayloads What-if and
enrollment preflight are still required.

Independent advance checks found 22 unchanged effective Policy
assignments at each of the four exact scopes, all 14 enrollment targets
absent, and the original Automation identity and evidence disk ready.
Exact Provider validation and FullResourcePayloads What-if matched the
four expected enrollment creates and the two expected source subnet
creates. Unchanged subnet-scope resources were matched against an
independent retained-group inventory, not inferred from What-if.
These reads are outside the live enrollment window, not enrollment
authorization. Diagnostic receipt SHA-256 values:
Policy `7462c17d9ff57f8da69db5346bed19ff413795e51f7b0d0c1f17e8747d347fa5`,
inventory `72a53abc74139656296712a1ae76b3bd39bb1f666bf902ad13595807b6501681`,
ARM `510bda4f215ab2c8f524220ec67a78ecf3abb7568b78c5248b06b44539b3b7a2`.

### W10 live enrollment

The original enrollment was submitted once at 13:08:07 JST on
December 4. Independent GET-only readback at **13:08:43 JST**
confirmed the two empty lane groups, two scoped roles, published guard
bytes and four schedule links. A separate Azure group list returned
`Succeeded` for both. Configured receipt SHA-256
`247a57ac882527d6013eda09adabc03dde888261e8f801d57a9e496a8b173703`.
Original operator PID `47757` armed at 13:08:43 JST. At **14:07:44 JST**
the original first Guard proved `retain` for both lanes; the worker
stage validated at 14:08:05. Live enrollment receipt SHA-256
`ffe5ff5117f8c70b07f054ab01194cd94ba97fb7cf4265f7f5beef758984aa3f`.
This is not a clean start or transferred data.

The December forecast refresh after enrollment is **USD 2,720.15**,
including USD 720.33 actually posted. The live conservative baseline
was USD 5,124.82 with reviewed commitments; the USD 490 reserve,
USD 5,640 planned envelope and USD 5,700 W10 guard ceiling are
unchanged. Azure Budget was not changed. Forecast SHA-256
`f8deee95984c696729bd13bb132d1ef738619b5654f556cadcee6d143ea463a6`.

### W10 stopping point — no replay

Both lanes completed private writer setup, all loader parts, full fixtures,
the original seed, source VM boot, and the original Writer SQL command.
The four original OS disks and retained network were frozen at 16:44:25 JST
(SHA-256 `85e7a4a1087bee99f27ddfce137dbe08905ef9fd08a8cc539fbccee0029f0d69`).
Between 16:45:54 and 16:45:56 JST the operator stopped both lanes at the
original `source-before` guest command. Independent GETs matched the
original scripts and intents, found terminal exit 1 on each, and found
no clean command or intent. ARM provisioning success did not mean
guest success; no migration data was transferred. Stop receipt SHA-256
`af5348642f982f9f3e4b0c41e035e23e150b5251110e23fac68c77576ae646fb`.
An independent read after the 20:20:30 JST clean-start cutoff matched both
original failures and confirmed that neither clean command existed on
either lane (SHA-256
`ee44b9c7e07ebfefdf5db15650ce4d37818969b7a60f1f168f4563a116a230ff`).

The sealed fixture installer creates Python guest files with mode `0600`
under `umask 077`, but the original source-before guest required its
imported TLS helper to have `0700`. This is a deterministic pre-scan
failure on both lanes. The workspace now checks the installed `0600`
mode and still requires root ownership, a regular file, and the sealed
hash. Regression coverage exercises real file modes; the corrected
source remains within the four-part delivery limit. No W10 sealed
bytes were changed, and neither command was replayed.
Offline extraction of the original four pinned loader parts reproduced
the installed `0600` mode. On that exact file, with guest root ownership
simulated, the original check rejected it and the repaired check accepted
it (reproduction SHA-256
`993d2f2bc57f873d7e4db1308f6254ad4b50d20a9f2dd3a90d44bb3eb6052dfc`).

The December Azure forecast was USD 2,775.19 including USD 783.39 posted
at 17:30 JST (receipt SHA-256
`46a7833abcf26f35d17c08f84d3445c39029444695598300d19e414841c9afa9`).
At 21:00 JST it is **USD 2,784.99** including USD 795.58 posted
(receipt SHA-256
`28928fb465e408e9cdb48b602474bb40087866861c742dc0a5f3787440e04ebc`).
The original snapshot-first Guard retired both groups after the December 5
06:07 JST lease deadline. The original root-level
`guard-retirement-readback.json` at **06:46:39 JST** (SHA-256
`8e7c254305b95981f0faed0f720f313e386f9b65e45e5cf1aacd90d0cb2be400`)
matched a separate GET-only verification at **06:46:59 JST** (SHA-256
`8f1a703f6e20bbeaac07f3e645c59318d7045dce18dc4d89dfbe4b68494a422a`).
Exact private incremental snapshots of the four frozen physical OS disks
are `afhs-20261118-a156b6815eec2c7d`, `afhs-20261118-92eada07b3b8064e`,
`afhs-20261118-1ceb2f82addb1805`, and `afhs-20261118-6fc40daed7764535`.
Both groups, clusters and private endpoints are absent. Both W10 source
subnets remain empty, all twelve predecessor lane groups remain absent,
and the retained VNet, NAT and NSG match the freeze. No manual delete or
lease extension was performed. Retirement is not migration qualification.
The December Azure forecast after retirement at 06:47 JST is
**USD 2,857.56** including USD 868.15 posted (receipt SHA-256
`f63f759b8db260cc3cfcb5a50ec826545ffc7572903e559797f598dd1bfcceaa`).
The original post-tail forecast at **10:12 JST** was **USD 3,147.06**
including USD 888.44 posted (receipt SHA-256
`fc78627ef641c06a242f2e4794a8d85cc067ab1dc0c693d33b70858588dbedd7`).
The separately scoped ActualCost query found USD 80.14 posted across the
two retired W10 groups (PG17 USD 40.88, PG18 USD 39.27), not a final
invoice and not an attribution of the subscription forecast change
(receipt SHA-256
`b2640b18c088f2d7dedf05df46e82fae9ebb962aabb7a2ef9c33beebf27cac5f`).

## Approved successor — `20261203-w09`

The user selected `approve-w09-5230` on December 3 JST for the exact
subscription, two private lanes, group-only cost tag, budget, fixed
cutoffs and original snapshot-first retirement below. No scope or
deadline changed.

Azure Cost Management Forecast for the exact subscription and December
returned USD 2,289.29 (USD 529.01 actual and USD 1,760.27 forecast),
consistent with the user's Portal result. The launch guard uses a
separate conservative envelope, not the Portal forecast as a hard cap.
Credit only USD 298.17 already posted to the exact W03/W04/W06/W07
groups against the same commitments. Keep the full W08 USD 390
execution and cleanup envelope, and every other reviewed commitment.
With upward cent rounding, posted plus remaining commitments totaled
USD 4,729.27. A USD 4,740 baseline plus the unchanged USD 490 reserve
gives **USD 5,230**, under the unchanged **USD 5,250** cap. Forecast
receipt SHA-256 `43c9882a55cdda4daf51fee12459f7dafc8b268edf3b55f9620d6076de968ecc`.
Refresh cost before any enrollment. Do not remove any liability when
posted totals rise without exact attribution.

The new full-size Neo4j 4.4.48 pair uses the same subscription and Japan
East zone 1, with exact groups `rg-agefreighter-horizon-p2-20261203-w09-neo4j44-pg17`
and `...-pg18` and only these groups tagged `CostControl=Ignore`.
Private subnets `p2-neo4j44-w09-pg17` and `...-pg18` occupy
`10.86.2.192/28` and `10.86.2.208/28`, source IPs `.196` and `.212`.
No public writer, NAT fallback, shared route change, or predecessor change.
Proposed December 3 JST: first guard **18:12**, exact validation
**17:12 to before 17:57**, preflight and apply start before 18:02,
writes before 18:07. December 4 JST: clean start before **00:25:30**,
lease ends **10:12**, observation ends **14:12**.

### All validation checks pass

- [x] Core CLI, authentication, Bicep build, validate and generic What-if.
- [x] Independent pinned Linux builds, lane contracts and W09-focused regressions.
- [x] Refresh effective Policy, exact Provider validation and FullResourcePayloads preview.
- [x] Static lane-scoped roles.
- [x] Refresh read-only cost, quota and 14-target preflight.

### Section 7: Validation Proof — W09

The local candidate in `~/.local/share/agefreighter/qualification/20261203-w09/`
uses manifest `33e84c8ce8884b01adbb35c4475bd5e4006b5c0f795f5fcb700753c434f65a8a`
and prepared SHA-256 `6fde6783d20b309f1175193ee1508011bcb7c9f2b05ee2dc1f22a0198eeddbb8`.
The original Run Command DNS retry is bounded to eight minutes and
the operation cutoff. Two separately built binaries matched; the
4 loader parts total 171,856 base64 bytes. The Bicep recipe compiled
the exact sealed ARM bytes and returned `OVERALL: PASS`. At 17:16:32 JST
the sealed `validate-horizondb-p2-neo4j44-stage.py --stage enroll`
matched all 22 previous subscription Policy bodies and
allowed only the two groups and their two lane-scoped Contributor
creates. Monitoring Reader stays on each loader's own writer.
Validation SHA-256 `80b7e0c7b01d31a97d6aec1debe4678c87d5616b3991c69478e7d673f51997f0`.
At 17:16:34 JST, `check-horizondb-p2-neo4j44-enrollment.py` confirmed
14 targets absent, USD 4,729.27 committed, and 69/76/92 free regional/
Dds v5/Ebds v5 vCPUs against 32/16/16 required.
Preflight SHA-256 `5e7e26336c7d30af15cb265895f87f4ac617679a79fafaddabf81a3a0835f3f5`:
preflight freshness five minutes; exact validation freshness ten minutes.
**Approved-scope refresh:** the sealed validator reran Policy inventory,
Provider validation and FullResourcePayloads What-if at 17:53:25 JST.
The Policy inventory and allowed creates were unchanged. Validation
SHA-256 `3e588dbf45ab401ce06d0c0ac4488a9a3244b98fd62a8927071567b2ec11b374`.
The sealed preflight at 17:53:30 JST again found 14 absent targets,
USD 4,729.27 committed, and 69/76/92 free vCPUs. Preflight SHA-256
`7dbde17763769672d4a38a495180736e854dff75f7cd83c0af36058e46fb17fd`.
The unchanged candidate passed `run-clean-pair.py --check-inputs` again;
the compiled Bicep matched the sealed ARM. Static role review confirmed
Contributor at the disposable group only and Monitoring Reader at that
lane's writer only. No unresolved validation failures.
Independent Azure listing at 17:19 JST still found neither W09 group.
No W09 Azure write or enrollment intent existed during validation.

### W09 enrollment and operator start

The approved one-shot ARM enrollment recorded intent at 17:54:13 JST
(SHA-256 `34c29d4e6bef2c1d1b4cd796d47234c81d0287085ed4db09e29ab0be915d6114`).
At 17:54:56 JST a separate GET-only observation confirmed both empty
Japan East groups, each group-scoped guard Contributor assignment,
published runbook `EnforceP2-20261203-w09-a6603b6db79fb4b7` and all
four enabled schedule links. Configured receipt SHA-256
`3a15a35da246e82b046dcacd11b5c282dfe2430560004c9ad2c34e4d6a1ec5b6`.
The four-scope effective Policy readback matched the predecessor bodies
with only lane scope names mapped, SHA-256
`395b4824e5491cdbe4f280af277deb609b0440c11289e60e21cfd9deeac6d8fc`.
The original operator PID `39135` armed at 17:55:02 JST, durable
claim SHA-256 `278d5670c26b350e81f839906711935b1fb5c894909bdaebb21454795e0a059a`.
No replay. Enrollment is not a scheduled `retain` or a data-transfer
start; the original guard must admit both lanes first.

18:12:45 JST: the original guard retained both lanes, with live
enrollment SHA-256 `e9129d3cd4395ae6474789ba6aa66709bd8313aedaf6442adc351b5410e569e0`.
18:14:23 JST: both private workers verified
(`3a3e3ed41a1ebe4a47ff8b353684a9c2612f0991e1091ec470cbe072b7333d22`).
Both private writer links verified by 18:39:00 JST, both AGE/Entra
setups by 18:42:30 JST, and all four original loader payload parts in
both lanes by 18:44:22 JST. Both full-size fixtures and oracles verified
by 19:44:26 JST.

### W09 stopping point — no replay

The original PG18 and PG17 seeds verified at 20:44:11 and 20:49:20 JST.
Both original physical data disks were attached to the corresponding
booted private source VMs by 20:54:36 JST. The four original OS-disk
identities and retained network were frozen at 20:54:37 JST
(`retirement-frozen.json` SHA-256
`61e0a5e47c561bfdeae248a987c5e48ae28d2b35d07d96b5728ad6a2a834d086`).

Both original private Writer SQL commands exited zero. At 20:55:28–30
JST, the sealed readback rejected their guest timestamps: ARM reported
whole-second end times and the original guest proofs were 0.077022s
(PG18) and 0.541876s (PG17) into those same seconds. Independent ARM
GETs at 20:56:09 JST confirmed the exact command, matching lease,
loader, control hash and output digest for each lane, and no
source-before or clean-start command or local clean-start intent.
No transfer started. Readback SHA-256
`7875bdc0e13a816474f9c20b8a407fec0b0b0b4fd3ee47901c1f7c7101259f2d`;
operator log SHA-256
`77902d385c0156740831f7e246a50271df9ac813ee8cb2e442e3e6608331b794`.

The workspace now handles that precision only for guest evidence
against a fractionless ARM end time. The exact ARM timestamp stays
in the receipt; guest evidence cannot reach the next second,
observation remains an upper bound, and cutoffs do not move. The
original process was reproduced against both live receipts using GETs
only; the workspace fix accepted both without writing campaign
receipts or changing the W09 seal. Keep only the original retirement
observer PID `39135` through its December 4 10:12–14:12 JST window.
No replay, lease extension, or manual cleanup.

The 21:00 JST grouped Cost Management read reconciled exactly attributed
posted overlap; W08/W09 had no posted group charge yet, not zero
incurred cost. With both active waves' USD 390 exposures and the prior
commitments retained, posted plus unspent commitments totaled
USD 5,119.27. Adding the unchanged USD 490 reserve would require at
least **USD 5,609.28**, over the unchanged USD 5,250 cap. This is a
launch-guard envelope, not Azure's billing forecast. No new wave
authorized or enrolled. Grouped proof SHA-256
`2345d16b634a8c523cf23fb793f6697b80034fe68fe2607c2a9e3d60f502fb91`.

### W09 retirement — independent evidence

December 4 at 10:52:02 JST: independent GETs confirmed both W09
groups, clusters and private endpoints absent and all four original
OS-disk identities preserved as successful private incremental
snapshots. Both W09 source subnets are empty; neither was manually
deleted. A separate Azure group listing found neither W08 nor W09
group. The sealed observer did not produce its full receipt: its
frozen network check covered predecessor membership in `tiny`, but
not the removal of the exact W08 PG18 source NIC from its own subnet.
The independent readback required that exact proved predecessor
removal and otherwise matched the frozen network, NAT and NSG.
Independent receipt SHA-256
`9f35a43ff5674972589ffe6f66c3690bf107809d22b57e0fde994124ac4183a4`.
This verifies retirement, not migration or final invoicing.

The post-retirement December Cost Management forecast is USD 2,671.13
including USD 671.32 posted. The separate grouped
actual-cost read attributed USD 57.00 to W08 and USD 36.07 to W09.
After deducting exact posted overlap from the original allowances and
keeping the remaining liabilities, the launch baseline was USD 5,124.15.
With the same USD 490 reserve a new pair would require at least
**USD 5,614.15**, above USD 5,250. Retirement alone does not close
billing lag. Japan East headroom recovered to 93/92/100 vCPUs
(regional/Dds v5/Ebds v5); quota is not the blocker.
Grouped-cost receipt SHA-256
`b5008add0eb6f5223c5decc938945844be7a2fbdb7aba70f74e23f4b48249238`;
forecast receipt SHA-256
`a00cdb0eec3c9067305545b7eabd6f904b319290a2a07f10a190e3e966972603`.
No successor enrollment or Azure write followed.

## Approved successor — `20261203-w08`

On December 3 the user approved W07 costs and requested work to start.
The original W07 enrollment cutoff and 05:43:30 JST clean-launch cutoff
already elapsed. A cost approval does not reopen those cutoffs. W08 uses
different leases, scopes and a refreshed projection. At 10:42 JST,
the user explicitly approved these exact scopes, the stated cutoffs, the
scoped cost tag and USD 4,990 projection. Azure enrollment and operator
authorization remain gated on fresh checks inside the approved window.

- Use `rg-agefreighter-horizon-p2-20261203-w08-neo4j44-pg17` and `...-pg18`
  in the original subscription, Japan East zone 1, with the original
  full-size private PG17/PG18 pair. New private source subnets
  `p2-neo4j44-w08-pg17` and `...-pg18` use `10.86.2.160/28` and
  `10.86.2.176/28` (source IPs `10.86.2.164` and `10.86.2.180`).
  Both groups were absent and both prefixes were unused. Keep
  `CostControl=Ignore` limited to these two approved disposable groups,
  with no `SecurityControl` change, public writer, NAT fallback,
  shared-route change, or change to a predecessor.
- December 3 JST: first guard **14:07**, exact validation **13:07 to
  before 13:52**, preflight and apply start before 13:57, writes before
  14:02, clean launch before 20:20:30. December 4 JST: lease ends
  **06:07**, observation ends 10:07. Slots `:07/:22/:37/:52` avoid the
  original W06/W07 `:00/:15/:30/:45` schedule starts; this does not
  guarantee Azure job latency. Never extend the original cutoffs.
- 10:34 JST feasibility: **61/60/100** free regional/Dds v5/Ebds v5 vCPUs
  versus 32/16/16 required. The retained subnet had 12 IP configurations.
  At both the subscription and retained group, all 22 effective Policy
  assignment bodies matched W07. These preliminary reads do not replace
  exact W08 validation or prove HorizonDB placement capacity.
- 10:38 JST direct ARM GETs returned 404 for all 14 exact enrollment
  targets, including both new groups, both source subnets, the deployment,
  runbook and four schedule/link pairs. The retained Automation identity
  and evidence disk matched the draft. The two exact Compute SKUs are
  listed in zone 1 without subscription restrictions; this is not a
  capacity reservation. The timed preflight must repeat the target reads.
- Posted USD 376.00 plus USD 4,108.41 commitments, conservatively including
  the full W07 reservation, round to a USD 4,500 baseline. Plus USD 490
  reserve, the new projection is **USD 4,990**, USD 100 above the earlier
  estimate, under the unchanged **USD 5,250** cap. Refresh the cost and
  available quota before enrollment.

The private offline draft is under
`~/.local/share/agefreighter/qualification/20261203-w08/`.
Proposal SHA-256 `d9eb6aacb13a22f50e82fc65149b8f76bb34f6b9ded2806c51c8bc851ac22863`,
91-file manifest SHA-256 `a926390e0cd863b1f9019f1456480df92d081671653431bb32537e0db90514b2`,
and prepared SHA-256 `8561b1054ec76cfafb61f66ad9762279b783b197fd0aa8878d0b241ee0ae5225`.
It incorporates the bounded latest-guard wait, exact wave/IP admission
checks, two independently matching pinned Linux rebuilds, four linted
and compiled templates, 102 isolated Python regressions, and verified
sealed inputs. Its four loader parts total 171,856 base64 bytes. W07 and
its original guards remain unchanged.

### All validation checks pass

- [x] Core CLI, authentication, Bicep build, validate and What-if (Bicep recipe).
- [x] Independently rebuilt Linux binaries, lane contracts, Bicep lint/build and Python regressions.
- [x] Effective Policy and exact Provider/FullResourcePayloads preview.
- [x] Static scoped roles.
- [x] Fresh cost/quota and exact target-absence preflight.

### W08 role assignment verification (static)

The retained Automation identity receives Contributor only on the two
new lane groups. Each loader identity receives Monitoring Reader only
on its own writer cluster. The original Entra administration and SQL
workflow still verify target data-plane access. No predecessor or
shared-network RBAC scope is widened.

### Section 7: Validation Proof — W08

December 3, 10:43:31 JST: the read-only Bicep recipe passed CLI,
authentication, compilation, generic Provider validation and generic
What-if. Its compiled template matched the sealed enrollment ARM bytes.
This generic preview does not authorize deployment; the exact Policy,
Provider and FullResourcePayloads preview, cost, quota, and target
absence checks must all pass in the approved window.

13:07:20 JST: all 22 effective subscription Policy bodies matched the
reviewed baseline; exact Provider validation and FullResourcePayloads
What-if allowed only the two new groups and their two scoped roles.
Validation SHA-256 `023349d8fa8015d2ad59d1efe692d5f5d1159c2b17e080cdbf87e48e6c23915b`.
Read-only preflight did not pass: fresh posted USD 460.02 plus
USD 4,108.41 commitments totaled USD 4,568.43, above the approved
USD 4,500 baseline. Independent readback verified both proposed groups
are still absent and no enrollment intent exists. Preserve the existing
approved envelope and evidence, do not apply or reduce commitments to
pass the gate. A revised USD 4,600 baseline plus unchanged USD 490
reserve would project USD 5,090, below the unchanged USD 5,250 cap.
At 13:13 JST the user explicitly approved this cost-only revision.
No scope, lease, cutoff, source subnet, cost commitment or reserve
changed. The original receipts are archived in `cost-baseline-4500/`.

13:14 JST: the revised seal uses proposal SHA-256
`b20184dd6a2fd1accef3080328aa5e2cb2e483a4c28bfab2fe1e9b131a8f8b33`
and prepared SHA-256
`aabf6fc7e0b838c83d72ba9590f97d662f30653ed089596554d81605e1532659`.
The original deployment ARM, parameters and loader payload matched
byte-for-byte. The sealed `validate-horizondb-p2-neo4j44-stage.py --stage enroll`
passed at 13:14:21 JST with the same 22 Policy bodies and exactly two
group and two scoped Contributor creates, with no modification or deletion.
Validation SHA-256 `304dcc56105d8f10ba658ffa6d8a98eb0a8cdbf9939dd236736a267483af5008`.
The sealed `check-horizondb-p2-neo4j44-enrollment.py` passed at 13:14:24 JST:
14 exact targets absent, USD 4,568.43 posted plus committed within the
USD 4,600 baseline, and 77/76/100 free regional/Dds v5/Ebds v5 vCPUs
for 32/16/16 requested. Preflight SHA-256
`893e1630f6e3714be4cde122665ee7ee78469bf5ab48d67640fabb3a73c2f9d5`;
commitments SHA-256 `21b67a5fbf0a2c98a14388bd143549c06d375f3e3a52c830e06c4ea2d86d7f73`.
The revised validation and preflight were read-only.

### W08 enrollment and live role verification

13:16:55 JST: a separate GET-only observation of the original
`apply-horizondb-p2-neo4j44-enrollment.py` intent confirmed both empty
Japan East groups, the retained Automation identity's two exact
lane-scoped Contributor assignments, the original published guard
`EnforceP2-20261203-w08-5156c85263f768ad` and all four enabled schedule
links. The two private source subnets were still absent. The subsequent
four-scope effective Policy readback matched all 22 reviewed bodies
at each scope. Enrollment intent SHA-256
`917417effea39fe9c9f65e154c770ac9a5062ff4d8a392b908c5a361bc0c7352`;
independent configured receipt SHA-256
`0a6d67a91161d6a6c29ab041dc43274cb6954f20356348e0e66d260073ba279f`;
Policy SHA-256 `8ca9a18b5e694487c1b2ca4fda38e6af915902c207c6ae4aff2e95954e0f1646`.

13:17:14 JST: the original operator, PID `86782`, durably claimed the
approved pair and was verified running. Its first guard remains at
14:07 JST. The operator requires a paired `retain` from that original
scheduled job before it can provision any workers. Enrollment does not
constitute a data-transfer start. No application endpoint is exposed.

14:07:45 JST: the original first scheduled guard verified `retain`
for both lanes (conservative USD 4,770.19; projection USD 5,090).
`state/live-enrollment.json` SHA-256
`aef992627160f7e3bb0a4bc3be8512a826edd917c8c624704a78529de765059f`.
14:09:42 JST: both private workers verified after the original subnet
and worker deployments. `state/workers-live-verified.json` SHA-256
`5860c85f0841eaf5ecc0a7f77a21aab558acfe1bcdb600083b00e619c70dbd5c`.

14:30:50 JST: both private writer links verified. By 14:33:48 JST:
both writers' AGE and Entra setup verified. All four original loader
payload parts succeeded on both lanes by 14:35:47 JST, including
the stage that stopped W07. The loaders then started generating
full-size fixtures; no data transfer was verified at this point.

15:31:58 JST (PG18) and 15:37:38 JST (PG17): full-size fixture and
oracle receipts verified. Both original Neo4j seed commands were
submitted once. No HorizonDB data transfer was verified at this point.

### W08 stopping point — no replay

16:34:13 JST: the original PG18 seed passed. At 16:39:49 JST
the PG18 source boot and original physical disk were verified
(`state/source-handoff-pg18-booted.json` SHA-256
`5713bc927a418add401276ee6979f12478a541c868fd7fbe489e7af99b27213d`).
At 16:45:35 JST, the original PG17 seed command's ARM GET failed
on `management.azure.com` name resolution (`socket.gaierror`, macOS
`EAI_NONAME`). The original operator exited. Neither clean-start
intent exists and there is no four-disk freeze.

16:51:54 JST: independent ARM GETs after DNS recovered confirmed both
original seed commands succeeded. PG17 ended at 16:45:08 and its
source VM was never placed; PG18's original source VM is present.
Neither loader has a clean Run Command. Readback SHA-256
`5850e5215f57f8d56d293b54d5a6070f839606444ab8e5f5cb01dfe93bd9bce3`.
All four original guard schedules were verified enabled. The original
read-only observer PID `84088` was no longer present at 17:19 JST; both
groups were still present. At 17:20:44 JST its replacement PID `18994`
independently verified the three original OS-disk identities and armed to
check group absence and private snapshots from 06:07 to 10:07 JST.
This confirms neither retirement nor a four-disk freeze. The replacement
logged to `w08-read-only-observer-resumed.log` in session artifacts.
At 21:00:51 JST, PID `74344` rechecked all three identities and took
over the same GET-only window with bounded transient-read retries
(`w08-read-only-observer-bounded.log`).
December 4 at 06:46:16 JST: independent GETs confirmed both W08
groups returned 404 and the three actually placed original OS disks
have successful private incremental snapshots. A separate Azure
group listing showed neither group. Partial retirement proof SHA-256
`ce590c24ac1e3bff73b6b8941e22df00476d5fc2cb075f9bc1e152a7518eb5b8`.
No four-disk freeze, migration result, or invoice credit is implied.
Keep the original guard and lease; do not resubmit, extend the window,
or manually delete anything. The operator log SHA-256 is
`0b5f4f1f502545a58a313c66f26463565fb1ea41ffccdff16aab3dbfa90050b8`.

The workspace now handles `EAI_AGAIN` and `EAI_NONAME` for the fixed
ARM hostname. Original Run Command instance-view polling can wait up
to eight minutes for DNS recovery, without exceeding its original
operation cutoff. Other reads and retryable errors keep the one-minute
budget. Writes are not retried. The W08 seal is unchanged.

Post-stop feasibility only: December posted cost was USD 529.01.
Keeping the reviewed USD 4,108.41 commitments, the original W08
USD 390 execution and cleanup envelope, and a new pair's USD 490
reserve gives USD 5,517.42 before baseline rounding, above USD 5,250.
Japan East had 69/76/92 free regional/Dds v5/Ebds v5 vCPUs versus
32/16/16 required. Quota does not remove the budget or approval stop.
Do not treat unposted charges or unverified cleanup as a cost credit.

A matching-period Cost Management query grouped by exact resource group
attributed USD 298.17 of posted charges to W03/W04/W06/W07. W08 had no
posted group charge yet; that is not zero incurred cost. As a sensitivity
check only, netting the attributable overlap while keeping all remaining
commitments gives a USD 4,729.25 baseline and a USD 5,290 projection using
the same upward USD 100 rounding and USD 490 reserve. The projection
still exceeds the cap. No commitment was changed, and no new wave was
sealed or enrolled. Grouped response SHA-256
`88ced99c962123504175e62b01321e1e3e07e28f2d3093bc03f42c8ce9cbd113`.

## Approved successor — `20261202-w07`

The user explicitly approved this scope, window and cost, confirmed
at 22:13 JST. Keep both full-size private lanes in the same subscription
and Japan East zone 1. Do not change any predecessor.

- Use `rg-agefreighter-horizon-p2-20261202-w07-neo4j44-pg17` and `...-pg18`.
  The two groups are absent. The proposed private source subnets
  `p2-neo4j44-w07-pg17` and `...-pg18` use unused blocks
  `10.86.2.128/28` and `10.86.2.144/28` (source IPs `.132` and `.148`).
  No public writer, NAT, or change to the shared routes. Keep
  `CostControl=Ignore` limited to the two approved disposable groups.
- December 2 JST: first guard **23:30**, exact validation
  **22:30 to before 23:15**, preflight and apply start before 23:20,
  writes before 23:25. December 3 JST: clean start before 05:43:30,
  lease ends 15:30 and observation ends 19:30. This is a new wave, not
  a lease extension. Do not use the proposal after its cutoff.
- 22:06 JST readbacks: USD 203.00 posted, plus USD 3,718.41 commitments
  including the full envelope for each of `w03`, `w04`, and `w06`.
  USD 4,000 rounded baseline plus USD 490 reserve = **USD 4,490**
  against the unchanged USD 5,250 cap. Compute and Quota agreed on
  **41/44/100** free regional/Dds v5/Ebds v5 vCPUs versus 32/16/16
  required. This is not a HorizonDB capacity guarantee. Refresh
  cost, quota, Policy, scope absences and exact Provider previews.
- Offline preparation now checks the seed wave, both private IPs,
  writer probe wave and clean profile before packing the overlay.
  For the corrected `w06` scope as a local rehearsal only, two
  independent pinned Linux rebuilds matched each other and differed
  from the failed binaries. The final rehearsal payload was 171,852 base64 bytes in
  four parts against 172,000 allowed. No original `w06` files changed.
  At 22:16 JST the corrected 91-file `w07` candidate was sealed
  under `~/.local/share/agefreighter/qualification/20261202-w07/`.
  Manifest SHA-256 `8f9cd6b2ffc2270b20bc8db5fc2cc44f4ff2eb3215e6592a464efd6955c093e1`;
  prepared SHA-256 `0b7472c9f8fca42c534e9851ddf6b4da0fba1d830a016f90b256f2bf388b09ea`.
  Two independent Go Linux builds matched for each binary: qualification
  `cff00162da91205f618dd79dd896efbee45ecb150950ef310fa09a2ee80da75f`,
  writer probe `56b28118e9d476a15e5b1f34fe2edc859378f4b46feb4b0bb09e07f100e3b016`.
  The exact lane tests, 101 relevant sealed Python tests, and `--check-inputs`
  passed. The four loader parts total 171,852 base64 bytes. All four Bicep
  entries passed lint and compiled from source. Nothing has been enrolled.

### All validation checks pass

- [x] Core CLI, authentication, Bicep build, validate and What-if (Bicep recipe).
- [x] Independently rebuilt Linux binaries, lane contracts, Bicep lint/build and Python regressions.
- [x] Effective Policy and exact Provider/FullResourcePayloads preview.
- [x] Static scoped roles.
- [x] Fresh cost/quota and exact target-absence preflight.

### W07 role assignment verification (static)

The retained Automation account's system-assigned identity gets
Contributor only at each of the two new disposable groups for
management-plane lifecycle actions. Each loader's managed identity gets
Monitoring Reader only on its own writer cluster for ARM reads. The
original Entra administrator and SQL workflow verify data-plane access
separately. The package does not assign roles to a predecessor or widen
the shared network scope.

### Section 7: Validation Proof — W07

December 2, 22:30:22 JST: the Bicep recipe passed CLI/authentication,
compilation, validation and generic What-if. The sealed
`validate-horizondb-p2-neo4j44-stage.py --stage enroll` passed after all
22 effective Policy bodies matched both independently reviewed W06
records. Provider validation and exact FullResourcePayloads What-if
allow exactly two group and two Contributor assignment creates.
Validation SHA-256 `465eaf6150dd91dfbdd5660c178d520c3dfc6f78e702a3c6460aa5da0766243b`.

22:30:41 JST: `check-horizondb-p2-neo4j44-enrollment.py` confirmed all
14 target absences, the retained identity/evidence disk, 41/44/100 free
vCPUs against 32/16/16 required, and USD 3,921.41 posted plus committed
against the USD 4,000 baseline. USD 490 reserve produces USD 4,490,
under the unchanged USD 5,250 cap.
Preflight SHA-256 `730d1dabac31ee387180c98ea0828910999d0c4fe024659e00c04761a449f009`.
No Azure changes were made by either check.

### W07 original enrollment and operator

22:32:14 JST: the original enrollment was independently reconciled by
GET. Both empty groups, both exact Contributor scopes, published guard
`EnforceP2-20261202-w07-39480297cb94e1fe` bytes and four enabled original
schedule links matched. The effective Policy in all four scopes matched
the reviewed baseline. The enrollment intent SHA-256 is
`079b9cb8d34436ac5b4a8419fc81ca302f353e6578f0ae7d61497175fbac998c`;
the independently verified configured SHA-256 is
`1598d47e49ba9c53eae30063073898d908612d9fb457a4bb18ab4fab5f064260`.

22:32:20 JST: original detached operator PID `42084` armed and
its running PID and claim were read back. `clean-pair-operator.log` and
`state/` in the W07 private root are the authoritative progress records.
No first `retain` or migration start has been observed as of 22:32 JST.

23:30:46 JST: the original scheduled job verified both lanes `retain`.
Conservative month-to-date USD 4,170.21, projection USD 4,490,
limit USD 5,250. Live enrollment SHA-256
`eb1e5fe5ffd1943716f9ede1d976eacba4e5d0315607942e3059ab3bfa00e297`.
23:32:03 JST: both private loaders were independently verified;
workers receipt SHA-256
`3c2591a30b85b8dadbadd8840e1ee59c8e99228037ed17bae15feb65b820040b`.
The original writer intent is recorded. No clean migration has started yet.

### W07 stopping point and successor readiness

December 2, 23:55:59 JST: both private writer links were verified.
By 23:59:26 JST both original AGE and Entra administrator setups were
verified. Both lanes completed loader delivery parts 1 and 2. At
00:02:10 JST (PG18) and 00:02:14 JST (PG17) on December 3, the newest
scheduled guard exceeded the two-minute GET readback window before
either part 3 intent. That original scheduled job completed at
00:02:21 JST, with paired `retain` and conservative USD 4,180.67.

Independent ARM reads found both loaders available, only two successful
delivery commands on each, and neither source VM. No part 3, fixture,
seed, detach, or clean-start intent exists. PID `42084` exited 1.
`loader-guard-timeout-readback.json` SHA-256
`49b3585c07855a3fd3caa3066fd7202512f0c4b7987fa0617ba6f9c9ad738f2b`.
The four original schedules remain enabled. Do not retry commands,
change the sealed candidate, or remove resources manually. With neither
source created, full four-disk retirement proof cannot yet be produced;
leave the original guards in place.

The workspace Run Command fix allows the newest guard to finish within
the exact command approval and launch cutoffs, without using an older
retain or claiming a write after expiry. This does not alter W07.
Japan East Compute and Quota readbacks agreed on **25/28/100** free
regional/Dds v5/Ebds v5 vCPUs versus 32/16/16 required. The next paired
attempt does not fit currently available regional quota. The USD 4,890
successor estimate includes the full W07 reservation, USD 234.27 posted,
and unchanged USD 5,250 cap. No successor scope or window is authorized.

## Same-day successor — approved `20261202-w06`

The user approved this exact new wave, scope, cost and timing at 18:25 JST.

Same qualification, Bicep recipe, subscription
`MCAPS-Hybrid-REQ-51508-2023-rifujita` (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`),
Japan East zone 1, private connectivity and original safeguards described
for `w05` below. This is a new wave, not an extension. No `w05` group or
write exists, and `w03` and `w04` must remain under their original guards.

- Replace the proposed scopes with the two new
  `rg-agefreighter-horizon-p2-20261202-w06-neo4j44-pg17` and `...-pg18`
  groups and `p2-neo4j44-w06-pg17` and `...-pg18` source subnets, using the
  independently rechecked unused `10.86.2.96/28` and `10.86.2.112/28`
  blocks. Preserve the full graph and both private writer lanes. No
  online change to a predecessor or manual cleanup.
- Fresh December postings at 18:23 JST are USD 195.16. The same
  USD 2,548.41 prior commitments, two USD 390 predecessor envelopes and
  USD 490 for `w06` yield USD 4,090 including rounding, under the
  unchanged USD 5,250 cap. Recheck before enrollment. Compute CLI still
  reports 57 regional, 60 Dds v5 and 100 Ebds v5 free vCPUs. Validate
  exact HorizonDB placement separately; no provider quota is inferred.
- December 2 JST: exact validation from 19:30 until before 20:15,
  preflight and apply start before 20:20, writes before 20:25,
  first scheduled guard at 20:30. December 3 JST:
  clean launch cutoff 02:43:30, lease ends 12:30, guard observation
  ends 16:30. Keep `CostControl=Ignore` limited to the two new groups;
  its protection during the historical 00:45 JST interruption is not
  established by this proposal. Never adjust a cutoff after approval.
- Candidate creation, Provider/Policy/What-if validation and
  enrollment are separate. Bind all receipts to the new wave, and
  require snapshots of all original VMs and independent predecessor
  absences for final retirement.

The 91-file private candidate is at
`~/.local/share/agefreighter/qualification/20261202-w06/`.
Manifest SHA-256 `45b710e77f35fc9c2874c0306125feb269f815c03b83e37f6ea0ac33f5c033d8`;
prepared SHA-256 `f4bf085f198bc57d1d9ee5b6626c4088e0716f4e65150838aa4a84174274b4c2`.
The original unmodified Linux binaries and all three full-size oracles
match the prior independently rebuilt SHA-256s. Four local asset parts
total 171,656 bytes.

### All validation checks pass

- [x] Core CLI, authentication, Bicep build, validate and What-if (Bicep recipe, generic preview only).
- [x] Bicep lint/build and isolated Neo4j regression tests.
- [x] Effective Policy and exact Provider/FullResourcePayloads preview.
- [x] Static scoped role assignments.
- [x] Fresh cost, quota, and exact target-absence preflight.

### Role assignment verification (static)

The retained Automation account's system-assigned identity gets
**Contributor** on each of the two new disposable groups only, for the
guard's management-plane lifecycle actions. Each original loader
identity gets **Monitoring Reader** on its own writer cluster only,
for ARM reads. PostgreSQL authentication is verified separately through
the original Entra administrator and SQL workflow.

### Section 7: Validation Proof

On December 2 at 19:32 JST the sealed `validate-horizondb-p2-neo4j44-stage.py`
enrollment check passed. All 22 effective Policy bodies matched the
independently reviewed baseline; Provider validation succeeded and
FullResourcePayloads What-if found exactly the two disposable groups
and their two role assignments as creates, with no modifies or deletes.
`validation-enroll/validation.json` SHA-256:
`04c615ab86d90e3c0ca6684aa0c96ad7b1e4162af64e94acca8f4d34f3ea1923`.

The sealed `check-horizondb-p2-neo4j44-enrollment.py` checked all 14
absences, USD 3,527.73151828215105 posted plus commitments against the
USD 3,600 baseline, and 55/60/100 free regional/Dds v5/Ebds v5 vCPUs
against 32/16/16 required. Guard reserve is USD 490.
`preflight-enroll/preflight.json` SHA-256:
`540371b7502e3c52cb992bf1b0af973ae6c5aec72f800520f5eb980cbdf61622`.
No Azure resources were deployed by validation.

### W06 deployment and live role verification

The original approved enrollment submitted once. Independent ARM GETs
at 19:34:02 JST confirmed both groups were empty, the scoped Contributor
assignments belonged to the retained Automation principal, the original
runbook bytes were published, and all four schedule links were enabled.
Original intent SHA-256:
`7fa50c0754f6909885fd4360f502d00c423e0b76bbc98cb7a24ce779342233ba`.
`enrollment-configured.json` SHA-256:
`5e7b7af98611274a3d44c95cf61812f2d2d96dbc2d87bb4d28bc0e4176dfa8e0`.
All four live effective Policy scopes matched the reviewed baseline.
The original operator PID `4444` armed at 19:34:25 JST for the 20:30 guard.
At 20:31:47 JST the original scheduled job verified both lanes as
`retain` (conservative USD 3,770.21). `state/live-enrollment.json`
SHA-256: `9f19e41ee42591ae13b8bde071c059a31ef35eb7c51675145d4240e0b2e0aff0`.
Both original private loaders were verified at 20:33:01 JST. Writer
cluster placement, private endpoints, and each loader's scoped
Monitoring Reader assignment were verified by 20:54:56 JST.
Both AGE associations and original Entra administrator readbacks
passed by 20:57:54 JST, before either loader command.

### W06 source seed failure — no replay

Both original four-part staging deliveries and full-size fixture
rebuilds were verified by 21:56:49 JST. The original seed commands exited
1 at 21:58:02 (PG17) and 21:58:16 (PG18); ARM reports terminal `Failed`
from the qualification binary invocation. Its sealed Go allowlist and
Linux binary identify `20261202-w03` and the old private addresses
`.36` and `.52`, not the authorized `w06` lanes `.100` and `.116`.
The guest's detailed Go output is private; the embedded mismatch was
confirmed independently from source and executable.

`source-seed-failure-readback.json` SHA-256:
`06506a18bc8adfc71ae3694205fb363f6955b7609862bf0de4daa5de8822bbf3`.
Both source VMs were absent, neither disk had a detach intent, and no
clean start was claimed. Original operator PID `4444` exited 1.
All four original schedules remain enabled; the 22:00 JST job reported
paired `retain`, conservative USD 3,800.35 against the USD 5,250 cap.
Leave the wave to its original guard; do not replay, extend, or manually
retire it. Local preparation now rejects a stale Go wave, lane address,
writer probe or clean profile before generating enrollment inputs.
Any future approved wave must rebuild and independently verify both
Go binaries against its own exact scope.

December 3, 13:17–13:18 JST: both W06 groups still exist in ARM state
`Deleting`, each with one listed HorizonDB parameter group and no
listed VM or cluster. The original 12:30 guard job ended `Failed`
after neither group reached verified absence within 45 minutes;
subsequent scheduled jobs were still running. W06 is not performing
a migration. Do not manually delete anything or reduce its recorded
commitment on this evidence.

14:10 JST: separate exact group-existence checks returned false for
both W06 groups. No manual deletion was performed.

## Same-day successor — approved `20261202-w05`

The user approved this exact overlapping pair, subscription, region and
cost/window at 17:24 JST on December 2. This does not authorize replay,
manual cleanup, or any Azure changes outside the scope below.

- **Goal:** Run the same full-size, private Neo4j 4.4.48 qualification
  for HorizonDB PG17 and PG18 without replaying or modifying `w03` or `w04`.
  This adds a new pair to the existing test project: 16 million vertices
  and 40 million edges per lane, all four clean modes and full source
  parity. Seal the bounded GET-only retry and serialization fixes.
- **Deployment:** Existing scoped Bicep/Azure CLI operators, exact stage
  previews and one-shot intents; do not run the unrelated Cosmos `azd`
  application. Use `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`), Japan East zone 1. New
  disposable groups: `rg-agefreighter-horizon-p2-20261202-w05-neo4j44-pg17`
  and `rg-agefreighter-horizon-p2-20261202-w05-neo4j44-pg18`. Enroll only
  these two groups and their two scoped guard roles. Apply
  `CostControl=Ignore` only to these groups, without `SecurityControl`,
  while retaining a separate scoped budget/deadline guard. Leave both
  predecessor pairs and their schedules unchanged.
- **Networking:** `p2-neo4j44-w05-pg17` (`10.86.2.96/28`, source `.100`)
  and `p2-neo4j44-w05-pg18` (`10.86.2.112/28`, source `.116`) in the
  retained VNet. Both ranges were independently checked free and
  nonoverlapping. The retained `tiny` subnet hosts the two loader NICs
  and two writer private endpoints; no new public access, NAT, or
  policy/rule changes. No manual deletion is included in this proposal.
- **Cost:** At 17:22 JST, USD 195.16 posted + USD 2,548.41 prior
  commitments + the full USD 390 envelope for each of `w03` and `w04`
  = USD 3,523.57 without posting credit. Round up to USD 3,600 and
  include USD 390 execution/cleanup and USD 100 posting-lag reserve.
  Projection USD 4,090; December cap remains USD 5,250. Refresh the
  exact-cost check before enrollment; do not reuse this planning proof
  as authorization.
- **Capacity:** On December 2 at 17:22–17:23 JST, Azure quota CLI and
  Compute agreed on 57 regional, 60 Dds v5 and 100 Ebds v5 free vCPUs
  versus 32/16/16 required. Both exact VM SKUs list zone 1 without a
  restriction. Regional NIC, NSG and private endpoint quota headroom is
  65,518, 4,984 and 65,525 respectively; the retained `tiny` subnet
  currently has 12 IP configurations. The two proposed groups are
  absent. HorizonDB is registered in Japan East with six existing
  clusters; Microsoft.Quota returns `BadRequest` for this provider, so
  do not infer writer capacity from quota or published SKU metadata.
  Require the fresh exact writer Provider validation and What-if before
  placement.
- **Timing (JST):** Finish enrollment validation before December 2
  18:15, preflight before 18:20 and submit before 18:25. The first
  scheduled guard is December 2 at 18:30; run placement only after the
  original paired `retain`. Clean launch cutoff is December 3 at
  00:43:30, lease ends at 10:30, and retirement observation ends at
  14:30. Never slide or reuse an expired approval.
- **Validation:** The original Provider, Policy and What-if checks had
  not run by 18:15 JST. At 18:21 JST, a fresh resource-group inventory
  returned neither proposed group. No `w05` enrollment or Azure write
  occurred. Keep the approved timestamps unchanged; any later local
  work is an unarmed rehearsal, not authority to execute.

## Fresh same-day attempt — approved `20261202-w04`

**Status:** Blocked at Entra setup before migration.

The user directed continued work on December 2 at 15:35 JST. Keep the
USD 5,250 monthly cap and the original `w03` guard unchanged. Proposed
start 16:40 JST, lease end December 3 at 08:40 JST, clean launch by
December 2 at 22:53:30 JST, guard observation through December 3 at
12:40 JST. If preparation misses the validation or submission cutoff,
do not apply against an expired window.

- Use the already reviewed `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  subscription (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`), Japan East
  zone 1, and the scoped Azure CLI/Bicep operators. Only the two new
  `rg-agefreighter-horizon-p2-20261202-w04-neo4j44-pg17` and `...-pg18`
  groups and their original-equivalent roles are enrolled, with a separate
  guard and four scheduled links. Keep `CostControl=Ignore` limited to
  those two disposable groups without `SecurityControl`. Do not modify,
  delete or reuse any `w03` resource.
- Stage in `p2-neo4j44-w04-pg17` (`10.86.2.64/28`, source `.68`) and
  `p2-neo4j44-w04-pg18` (`10.86.2.80/28`, source `.84`). Both blocks
  are within the retained `10.86.0.0/16` and do not overlap its three
  current subnets. No public writer access, new NAT, or change to
  existing subnets or rules. After the original `w03` retirement,
  require independent 404s for both original groups and compare the
  retained network against the frozen baseline minus only the original
  `w03` NIC / private endpoint memberships. Compare all other fields.
  Leave subnet deletion to separately authorized cleanup.
- Preserve the full-size fixture, exact oracle digests, and qualification
  of both Neo4j 4.4.48 lanes against HorizonDB PG17/PG18. Seal the
  timestamp fix and serialized operator. Follow the exact Policy,
  Provider, What-if, freshness and one-shot gates before each write.
  Live clean launch, successful qualification, and retirement remain
  separate outcomes.

Fresh Cost Management actuals at 15:36 JST are USD 192.09. Carry all USD
2,548.41 of the reviewed pending recurring/predecessor/snapshot/variance
envelope and an additional USD 390 for `w03`, without credit for any
possible double count. That totals USD 3,130.50 before this attempt.
Round up to USD 3,200 and reserve another USD 490 for `w04` execution,
cleanup and posting lag, for a USD 3,690 conservative projection against
USD 5,250. Requery before approval and submission. CLI quota readback
shows 73 regional, 76 Dds v5, and 100 Ebds v5 vCPUs available versus
32/16/16 required; both reviewed SKUs still advertise zone 1.

The user explicitly approved this overlapping commitment, the two new
shared-VNet child IDs, and the same subscription and region. The
91-file candidate and one-shot operator are staged privately at
`~/.local/share/agefreighter/qualification/20261202-w04/`. The isolated
Python checks passed and all three sealed Linux binaries were rebuilt
byte-for-byte. The four sealed inline parts total 171,648 bytes.

### All validation checks pass

- [x] Core CLI, authentication, Bicep build, validate and What-if (Bicep recipe).
- [x] Bicep lint and build on the four isolated entry points.
- [x] Exact enrollment validation and effective Policy proof.
- [x] Static roles: Automation Contributor only on its two disposable
  groups; each loader's Monitoring Reader only on its own writer cluster.
- [x] Independent post-enrollment readback before arming.

### Section 7: Validation Proof (`w04`)

Prepared state SHA-256:
`fa9f760f54c63551c9d31566a94283233f40ece68b94fb20b73e674d9a238464`.
Manifest SHA-256:
`36894dc49966ec66548010d4911b69c3b07d164330fbbe63961ea820b80f2a15`.
At 15:45:35 JST the Bicep recipe CLI helper reported `OVERALL: PASS`;
the strict `validate-horizondb-p2-neo4j44-stage.py --stage enroll`
Provider and `FullResourcePayloads` receipt SHA-256 is
`cc7e210a94ad2b38152bc267c798696b195c41dedbf194b889de9c89fc2ce5ab`.
The strict preview returned precisely the two new groups and their two
scoped guard roles, all `Create`, no `Modify` or `Delete`. No type or
resource outside this set is admitted by the enrollment. The Policy
MCP returned 403; authenticated Azure CLI returned the 22 exact
assignment bodies, unchanged in repeated scope reads.
Fresh postings at 15:45 JST plus all pending commitments including `w03`
are USD 3,130.50, below the USD 3,200 reviewed baseline.
The exact enrollment preflight verified all 14 absence targets, the
retained Automation identity and evidence disk, and the original compute
requirements. Its SHA-256 is
`c0d2d55aaed0f2249e4a6126ca28499b393b3cd2e2615d8be040cf842fd89a99`.

### Execution state

The empty enrollment was submitted once at 15:47 JST after a fresh
preflight and scope-bound approval. The independent GET-only record
at 15:47:44 JST confirmed both groups contain no billable resources,
the exact two scoped role assignments, published runbook
`EnforceP2-20261202-w04-fdfb4fecde0651ba` and all four enabled schedule
links. Configured receipt SHA-256:
`f7fe0c885ab6dbecc2e58623f9d15d2cc32ede4dcf2ff3e3692926bb00700143`.
Both groups inherit the 22 exact Policy bodies. The private durable
operator (PID `68282`) was armed at 15:48:05 JST. At 16:40:45 JST the
original scheduled guard verified paired `retain` (USD 3,370.16).
The paired workers and source subnets were verified at 16:42:07 JST
and both private writer links by 17:05:38 JST. Both writers have the
original verified AGE association.

At 17:08 JST two transient ARM GET failures (HTTP 503) stopped the
operator during Entra setup. A GET-only observer verified the original
PG18 administrator against intent
`9e4f82eb6cb86b86ff4230a1c1916387e26c87f379e20992c45eaded1779dbf7`;
the verified receipt is
`ee161bad30c030a7241f8d662f07782478c3381d5675883322705062eabb67f5`.
SQL readiness is not established by this receipt. PG17 has no verified
administrator; intent
`651e99b65716888a207fa691ba6856db2d34a0b53fb5967ab39c0579a97d4fb6`
expired at 17:10:02 JST. The operator exited; do not replay the intent.

Independent GET readback at 17:11:55 JST confirmed both writers `Ready`,
AGE `InSync`, and no source VM in either lane. No loader delivery or clean
start intent exists. Both lanes were again retained (USD 3,380.16), with
all four original schedule links enabled. See
`writer-admin-blocked-stage-readback.json` in the private wave directory,
SHA-256 `a6f39da21752059fe380f7948beb7c09e81a8c1d675d001dda305847c769360b`.

At 17:20:24 JST the delayed Activity Log contained the PG18 `Started`,
`Accepted`, and `Succeeded` events tied to the original request; there
were no administrator write entries for PG17 and its exact administrator
and collection were still absent and empty, respectively. The sealed
PG17 subprocess reported a GET failure after recording the intent and
before the PUT call. That evidence does not authorize a new write. The
sealed SQL-readiness verifier requires a receipt tied to the original
intent, so an alternate claim cannot be substituted. See
`files/w04-pg17-recovery-gate.json` in the session state, SHA-256
`0396cc6985aa8f089e6f21415112ca7aa1747db79612d70f77cd0079c187eea5`.

There is no active migration or authorized continuation. Keep the
original guards and cutoffs; shared subnet cleanup is separate. Bounded
GET retry in the workspace and unarmed template does not alter this
sealed candidate and cannot reopen the expired window.

## Same-day successor: Neo4j 4.4 P2 clean (`20261202-w03`)

On December 2 at 14:09 JST the user directed immediate migration work
instead of waiting until December 3. Start preparation now for the same
private PG17/PG18 pair. The fixed first scheduled guard is December 2,
14:50 JST; the lease ends December 3, 06:50 JST, and guard observation ends
10:50 JST. The clean launch window ends December 2, 21:03:30 JST. Finish
enrollment validation before 14:35 JST, start enrollment before 14:40 JST,
and never submit its writes after 14:45 JST. Do not shift this lease or
replay an operation if a gate fails.

The lease crosses the historically observed AutoStop interval. Carry
the user's previously directed `CostControl=Ignore` exception only on
the two new disposable groups for this same migration:
`rg-agefreighter-horizon-p2-20261202-w03-neo4j44-pg17` and `...-pg18`.
Do not set `SecurityControl`, change organization automation or tags on
retained resources, or remove our independent budget and deadline guards.
The exception's effectiveness is not assumed to be verified.

The same fixed-size private Neo4j 4.4.48 pair uses the sealed source, binary
and oracle artifacts under `~/.local/share/agefreighter/qualification/20261202-w03/`.
The 91-file manifest SHA-256 is
`657d34ce89d807a37c284111fc7a0b7bb2b45032a68ae4682055da74d09d357a`
and `state/prepared.json` SHA-256 is
`9e1051a3c987510ed9cbed5528b71448fab2baca18a67cd714a299a4d0abcf9f`.
The source and all three oracle roots match, and four loader deliveries
total 171,648 base64 bytes within the 172,000-byte cap.

Deployment recipe: scoped Azure CLI/Bicep operators, not `azd up` for the
separate Cosmos stack. Japan East zone 1 has the needed VM SKUs and
32/16/16 regional/DDSv5/EBDSv5 vCPU capacity. The private pair keeps the
USD 390 execution/cleanup estimate, USD 475 planning reserve, USD 2,740
committed baseline, USD 3,230 projection and USD 5,250 monthly cap. Require
fresh posted cost plus reviewed commitments, not the PostgreSQL-only
no-postings exception. The two lane groups, subnets, guard roles and
schedules retain their exact approved scope; no public access or NAT fallback.

- [x] Isolated Bicep lint/build, Go build, guard and clean-stage tests, and fixed full-size fixture/oracle verification.
- [x] Complete effective Policy review, Provider validation, exact What-if and fresh live enrollment preflight.
- [x] Submit empty enrollment once and independently verify both groups, their scoped roles and four enabled schedule links.
- [x] Observe paired `retain` from the exact first scheduled job before submitting paid stages.
- [x] Validate and independently verify both private loaders and source-subnet placements.
- [ ] Observe both original clean migration launches.
- [ ] Verify both clean lanes and guard retirement separately; do not remove shared-VNet subnets in this run.

### All validation checks pass

- [x] Core CLI, authentication, Bicep build, validate and What-if (Bicep recipe).
- [x] Bicep lint on the four isolated templates.
- [x] Azure Policy validation with the exact enrollment payload.
- [x] Static role assignment verification.

### Section 7: Validation Proof

The Bicep recipe CLI helper returned `OVERALL: PASS`. The stricter scoped
Provider and `FullResourcePayloads` receipt
`54a21ab5fce74c71df32c9b41a691123b07549d2273db668eeecc76f8cc0f724`
contains only the two exact groups and their two scoped guard roles.
Azure CLI returned all 22 effective Policy assignment bodies twice with
no drift; their full bodies are pinned. The MCP connection itself returned
403, so the authenticated CLI receipts supply the Policy evidence.

The guard has Contributor only on its respective disposable groups;
the later loader identities have Monitoring Reader on their own writer
clusters only and use separate Entra configuration for SQL. The compiled
enrollment payload assigns no role on the retained group or subscription.
Nothing in this check admits subsequent Azure stages.

Fresh posted December cost is USD 189.13; attributable pending commitments
plus posted total USD 2,737.54. No unclassified posted charge was credited.
The 14:23 JST preflight confirmed all 14 absence targets, the retained
identity/disk, and 89/92/100 free vCPUs against 32/16/16 required. The
one-shot operator refreshed these checks before the original submission.

At 14:24:39 JST, an independent GET-only reconciliation confirmed both empty
groups, their exact guard roles, and the original published runbook
`EnforceP2-20261202-w03-2c3ca6c6092a96d8` with all four schedule links.
Configured receipt SHA-256:
`e566b032c11672323e4e76aba8bc37e2d5f45e2896c63283e9881cee7d07958d`.
Both live groups inherit all 22 reviewed Policy assignment bodies.
The durable operator (PID `45833`) verified that the first original
scheduled guard completed at 14:50:39 JST, returned both `retain` decisions,
and stayed within projection (USD 2,910.20 forecast; USD 192.09 posted).
The live enrollment receipt is
`a1bffd797c4c81c1ba346b331f26913a38b6bc06b53a8044f23e3ecedc29050b`.
Both loaders were independently verified at 14:52:47 JST, receipt
`ae8804347d0e4d555105a002a344461536fba2ff5460db9a48237a9534fd0496`.
The original loader deliveries are underway; this is not clean migration
launch evidence. Do not replay enrollment, stages, or the scheduled guard.

The first writer What-if stopped at 14:53 JST: its inventory predated both
loader-part-1 Run Command resources. Both previously submitted commands
were confirmed terminal with exit 0. No initial writer PUT was sent.
The superseded review, Policy receipt and unused local part-2 approvals
are preserved in `superseded-writer-preview/`. The scoped recovery
reverified both existing commands, refreshed the writer preview with only
those two additional unchanged IDs, and submitted the original paired
writer deployment once at 14:55 JST. Recovery PID `59951` and
`writer-preview-recovery.log` recorded the scoped recovery. Do not rerun
either operator.

At 15:14–15:17 JST, both writer pools and private endpoints were verified.
At 15:17 JST, Azure reported exit 0 for both original loader-part-2
commands but gave each identical second-resolution start and end times.
The sealed verifier requires a strictly later end timestamp. The same
timestamps were returned by both reviewed Compute API versions.
The concurrent writer setup also failed while the loader VMs were updating.
The PG18 AGE intent is present; a GET showed both writers still using
their default parameter groups. Neither frozen source nor clean service
exists. `blocked-stage-readback.json` pins both original loader disk
identities and the terminal point reads, SHA-256
`1952a993c596793ea18d34283c2c40271c368e6d6e2a1b4dbafd8eb37958f2da`.

The local recovery operator was stopped after confirming its remaining
activity was read-only. The original four budget/deadline schedules are
still enabled. The groups are no longer empty; do not delete, extend the
lease, or submit the AGE operation again. This wave has no four-disk
clean retirement receipt.

### Successor preparation — not authorized for execution

The worktree verifier now accepts equal whole-second UTC timestamps only
for the exact sealed `loader-part-N` deliveries. The original intent,
body, exit, marker and admission windows still apply, and fixtures,
seed, and other long commands still require positive elapsed time.
The loader pack explicitly uses gzip level 9 to preserve the inline cap.
The unarmed `successor-template/run-clean-pair.py` under the same private
qualification root waits for paired writer placement, both endpoint
links and both AGE/Entra readbacks before dispatching any loader command.
Nothing in this preparation changes or retries `w03`.

At 15:33 JST the published original guard and all four enabled links
were confirmed, with paired `retain` on the latest completed job
(USD 192.09 posted; USD 2,920.18 conservative for the original lease).
Both `w03` groups and both fixed source subnets are still present.
The next candidate requires those subnet IDs to be absent, even when
they have no attached IP configurations. The original guard owns the
group retirement, not the retained-VNet subnets. Without the four-disk
freeze, subnet cleanup requires its own reviewed evidence and approval;
do not use the full-pair cleanup receipt. No successor Azure writes
were made. Require independent retirement/absence checks and fresh
cost, capacity, validation and authorization for the next window; the
original guard estimate does not approve any overlapping commitment.

## Deferred proposal: Neo4j 4.4 P2 clean (`20261203-w02`)

This internal qualification uses the existing Azure CLI/Bicep operators and
Go qualification harness, not `azd up` for the separate Cosmos stack.
The scope is the same private Neo4j 4.4.48 to HorizonDB PG17/PG18 pair in
subscription `67c417f3-5a13-446c-afb9-40cd87f2fdb7`, Japan East zone 1.
Each lane uses 16 million vertices and 40 million edges and must verify create,
atomic replace, append, upsert, and unchanged source.

**Window:** December 3, 07:30–23:30 JST; clean launch by 13:43:30 JST
and guard observation through December 4, 03:30 JST. The lease ends before
the historically observed 00:45 JST AutoStop. Do not rely on an AutoStop
exception, change shared governance, use public access/NAT, or inject faults.

**Inventory and capacity:** Two new groups named
`rg-agefreighter-horizon-p2-20261203-w02-neo4j44-pg17` and `...-pg18`.
Empty enrollment is limited to the groups, their scoped guard roles, and
one dedicated runbook with four schedule links. After scheduled paired
`retain`, each lane places one D8ds v5 loader and one E8bds v5 Neo4j source,
with private NICs, managed disks, fallback shutdowns, and an isolated source
subnet. Each writer is a private 8-vCore single-node HorizonDB pool with AGE
and Entra authentication. Only the two exact temporary source subnet children
are added to the retained VNet; retain every other network resource.

| Quota | Current usage | With the pair | Limit |
| --- | ---: | ---: | ---: |
| Japan East compute vCPUs | 12 | 44 | 101 |
| Dds v5 vCPUs | 8 | 24 | 100 |
| Ebds v5 vCPUs | 0 | 16 | 100 |
| Private endpoints | 7 | 9 | 65,536 |
| Network interfaces | 10 | 16 | 65,536 |
| Network security groups | 12 | 14 | 5,000 |
| Subnets in the retained VNet | 1 | 3 | 3,000 |

December 2 read-only checks found both proposed groups, both source subnets,
and matching runbooks/schedules absent. `Microsoft.HorizonDb` is registered
and advertises clusters in Japan East; pool admission must still pass Provider
validation. The subscription and retained group each returned 22 effective
Policy assignments. Refresh and pin the full bodies at every affected scope;
limited What-if must show only the exact proposed resource delta.

**Budget and approval:** USD 390 execution and cleanup estimate, USD 475
planning reserve, and USD 5,250 monthly ceiling. Do not carry forward a
prior cost receipt or a no-postings exception. A fresh posted USD breakdown,
reviewed commitments, quota, absence checks, Provider validation and exact
`FullResourcePayloads` What-if must precede the new enrollment approval.
No new Azure writes or paid resources until the new wave is approved; paid
stages additionally require fresh scheduled paired `retain`.

**Evidence and retirement:** After approval, build the explicit allowlisted
candidate with a new manifest, lease IDs and approvals. Keep the candidate,
state, operator log, and receipts in a private local directory outside
Copilot session retention, with no private keys or tokens copied. Confirm that
the operator resolves the exact manifest and writes durable evidence there
before arming. Freeze the four physical OS disk IDs before clean migration.
Verify both clean lanes and guard retirement independently; preserve the
four private incremental snapshots before removing only the two approved
empty subnet children.

## Same-day Neo4j 4.4 P2 clean successor (`20261202-w02`)

On December 2 at 13:16 JST, the user directed same-day execution and
identified the resource-group AutoStop exception. Use `CostControl=Ignore`
only on this wave's two new disposable groups, following the prior
PostgreSQL exception. Do not set `SecurityControl`, change governance
automation, or modify the retained resource group. Keep the four
budget/retirement guard schedules and per-VM fallback shutdowns.

Run December 2 14:00 JST to December 3 06:00 JST (05:00–21:00 UTC
December 2). The clean-launch cutoff is December 2 20:13:30 JST,
and the guard observation tail ends December 3 10:00 JST. Both lanes
are the approved Neo4j 4.4.48 clean pair, at 16M vertices and 40M
edges per lane, in Japan East zone 1 with private PG17/PG18 writers,
the same four modes and independent source/target evidence. No
faults, restarts, public access, or new routes. Preserve the USD 390
execution estimate, USD 475 reserve and USD 5,250 monthly cap.

The approval, Policy, Provider and FullResourcePayloads What-if are
exact to the new wave. Empty enrollment may create only the two tagged
groups and their two scoped guard roles, followed by the original
runbook and four schedule links. No paid resources without verified
scheduled `retain` for both lanes. Keep evidence-first retirement
and delete only the two approved empty source subnet children after
the four original private disk snapshots and group absence.

### All validation checks pass

- [x] Azure CLI and authentication; build, lint, Provider and exact What-if.
- [x] Complete effective Policy and scoped roles; no other control tag.
- [x] Fresh cost/commitments, regional quotas and absence.

### 7. Validation Proof — same-day wave

The two `20261202-w02` groups were independently absent before
preparation. The unstarted December 3 local timers were stopped.
The historical artifacts and seals were not changed or applied.
The active r2 candidate has 85 files and manifest SHA-256
`0f32f758b31c58a829a2162305b18692952142ebe2aa99e3f2b2ab01dea0a70f`;
its exact prepared state SHA-256 is
`09f2b971eaec3c32da3144532ec9278e3750052bbb50e4a7b104a446d18a8c59`.
The four ARM templates compiled, and effective Policy was refreshed:
22 complete assignments at each original scope, with the
subscription and retained group unchanged. The Go qualification suite
passed against the same source installation method used by the loader.
The same-day integrated Python suite passed all 180 cases.
The Bicep recipe passed, and the separate r2 Provider and exact
What-if receipt `34898bebcdfe9e6ace1262c1b64310f19f17dcd157b1ad9e7d71edf87bd2b5d4`
allows precisely the two tagged groups and their two scoped guard
roles. Neither the retained group nor other resources receive tags.

Preflight `b894ace74d25339be44645165b42590abe45eb2595ca8656105bd991b93a175c`
confirmed 14 absence targets, the retained identity and evidence disk,
and 89 regional / 92 DDSv5 / 100 EBDSv5 vCPUs available versus 32 / 16 / 16
requested. Posted December cost was USD 189.13. The full USD 33.77
not yet present in the grouped read is counted without any offset.
Reviewed commitments plus posted cost are USD 2,714.97 before this
wave's separate reserves. The approved projection remains USD 3,230
under the USD 5,250 ceiling. The isolated Bicep workflow and static
RBAC are unchanged from the exact policy-verified scope.

### Live enrollment — December 2, 13:24 JST

The original incremental deployment and separate GET-only readback
confirmed both empty Japan East groups, each with `CostControl=Ignore`
and no `SecurityControl`, their two exact scoped roles for the retained
guard identity, the original published guard, and all four schedule
links. Readback SHA-256:
`23d143ef6df8b6d521146e790883d616b331f25832d19b247f6ea54ae6ad393a`.
Rechecking effective Policy after group creation found the same full
assignment bodies. No loader, source VM, source subnet or writer
has been deployed.

The one-shot local operator was armed at 13:29 JST for the 14:00 JST
guard tick. The original Automation job completed at 14:00:44 JST and
its output confirmed `retain` for both exact lane scopes. By 14:01 JST,
the original operator had exited and its sealed r2 directory and
logs were unavailable. Both Azure resource inventories were empty
and neither source subnet existed on readback. Do not replay or
reconstruct the approved inputs. Both groups were user-approved for immediate
deletion and independently returned `ResourceGroupNotFound` at 14:06 JST
on December 2. Neither source subnet existed. The retained group, published
guard and all four schedule links were not changed. The read-only group
watcher was stopped after absence was verified.

## Neo4j 4.4 P2 clean successor (`20261203-w01`)

Historical status: Superseded before enrollment. Local timers were stopped
before their first read. Do not run that candidate or reuse its receipts.

On December 2 at 12:42 JST, the user renewed approval for a continuous
operating window and execution of the same P2 clean pair. The selected
lease is December 3 07:30–23:30 JST (December 2 22:30 UTC to December 3
14:30 UTC), with clean admission no later than 13:43:30 JST and the guard
observation tail through December 4 03:30 JST. This window ends before the
previously observed 00:45 JST AutoStop, not a confirmed future schedule.
The Activity Log records the same `MCAPSGovernance-AutomationApp`
initiating VM deallocation at 00:45:26 JST on November 24 and at
00:46–00:47 JST on November 28 and 29. The app is owned by a different
tenant, and the subscription does not disclose its configured schedule.
No AutoStop opt-out or changes to organization automation are authorized.

Keep the original Japan East subscription/zone, private PG17/PG18
writers, 16 million vertices and 40 million edges per lane, all four
clean modes, independent digests and unchanged source, and snapshot-first
retirement. Budget: USD 390 execution and cleanup estimate, USD 475
planning reserve, and the original USD 5,250 monthly ceiling. Do not
inherit the historical validation or the PostgreSQL-only posting
exception. Only the two `20261203-w01` route groups and the exact two
source subnets are disposable. No faults, new source version, renewal
exercise or public networking fallback.

The successor is prepared as a separate sealed artifact, without
changing the expired candidate. Before enrollment use the
Azure CLI/Bicep validation recipe: fresh subscription and provider
validation, exact FullResourcePayloads What-if, inherited Policy,
static RBAC and Bicep security checks, 32 regional vCPUs split
16/16 across the reviewed families, posted cost and commitments, and
absence of all reviewed targets. Independently confirm the original
scheduled guard before placing workers. Subsequent paid stages still
have their own live input and scheduled-retain gates.

The independent sealed candidate has 85 files and manifest SHA-256
`a89054483de37e66da405b6e955061fefe4e7bc860883610921d3d8571f3d5f9`.
The prepared inputs have SHA-256
`dc253181639a7e89a1143491a92b18a10163ac0bdf345300543ea1f9e705138e`.
The full-size data and all three target oracle files are unchanged.
Isolated Go build/tests and Bicep build/lint passed. Before publishing
the enrollment, repeat the exact runtime checks between 06:30 and
07:15 JST on December 3, then obtain fresh cost/absence/quota evidence.
Current December posted cost is USD 155.36. The existing USD 2,740
conservative December planning basis is carried forward rather than
counted as actual spend. Including the USD 390 pair and USD 100 posting
lag reserve, the projected total for this intake is USD 3,230 out of
USD 5,250. An authorized read-only inventory found no active
qualification wave groups; fresh reviewed commitments still gate enrollment.
The December 1 posted breakdown attributes USD 105.85 to the retired
PostgreSQL wave and USD 49.51 to the rest of the subscription. Refresh
this attribution before using the USD 540 predecessor allowance: the
posted predecessor charges are part of it, not another commitment.
The read-only commitment reviewer deducts only matching posted costs
from the USD 65/day recurring and USD 540 predecessor allowances. It
retains USD 51.20 for existing snapshots and USD 100 in recurring
forecast variance, with the remaining USD 33.80 of the original
baseline reserved for posting changes during admission. Replaying the
current posted breakdown yields USD 2,706.20 committed before this
wave's separate execution and posting-lag reserves.

### All validation checks pass

- [x] Preliminary core CLI validation: authentication, Bicep compilation,
  Provider and What-if, with full payloads for the exact empty enrollment.
- [x] Bicep lint for the exact artifact.
- [x] Preliminary Azure Policy validation: complete effective assignment
  bodies reviewed and the original subscription assignment bytes pinned.
- [x] Static scoped role and resource security verification.
- [ ] Fresh cost/commitments, quota, original identities and absence;
  exact runtime validation/preflight receipts before applying anything.

### 7. Validation Proof — successor only

The isolated Go tests and all four compiled Bicep inputs passed locally.
Read-only Azure discovery found both future groups and source subnets
absent, `Microsoft.HorizonDb` registered for Japan East, both zonal VM
SKUs unrestricted in zone 1, and 89 regional / 92 DDSv5 / 100 EBDSv5
vCPUs available against 32 / 16 / 16 requested. Both SKUs support
Gen2 x64, accelerated networking, Premium disks and host encryption;
the subscription already has `Microsoft.Compute/EncryptionAtHost`
registered. The exact Ubuntu `24.04.202610250` Gen2 image is available
in Japan East and advertises Trusted Launch and SCSI. The complete preliminary
Policy read returned 22 assignments at each original scope, SHA-256
`08932b243e21c283c8894c53ff760e05d4f03093a09f606cd3d07dd1bed19ac6`.
The pinned enrollment Policy review SHA-256 is
`6475d94675561667b6d491a32850f1fbd351d936b547935fc0e3a8b07700ad5a`.

The CLI/Bicep recipe passed in an isolated validation copy. The separate
Provider and exact FullResourcePayloads What-if passed for only the two
empty resource groups and two group-scoped guard roles, with no change to
the retained group or network. The original Automation identity has its
existing disk/snapshot evidence role only at the retained group and
Cost Management Reader at subscription scope. Each lane grants its
loader identity Monitoring Reader only on its own writer; SQL access is
bound separately to that same identity. The compiled worker/source ARM
scans passed with the documented worker exceptions for Run Command and
platform-managed disk keys. Reviewed source has no VM agent or extension
operations; both templates use Trusted Launch, host encryption, and
disable password authentication. The source disks block network access.

On December 3, detached local processes are armed to refresh enrollment
Policy, Provider, exact What-if and posted cost at 07:07 JST, then
cross-check grouped ActualCost against daily totals, refresh the
commitment inventory and run the original cost/quota/absence
preflight starting at 07:10 JST. The second process refuses any
inventory drift from the 185-resource review, SHA-256
`0a4393c425b298cea2286b109fa9e6f1a3c927e402548af1281513715a4fe279`.
The original validation starts before 07:10 and must finish before
07:15. The second process must finish its cost and inventory review
before 07:13, then invokes the original two-minute preflight. Their
logs and receipts are private, their processes were verified running,
and a temporary idle-sleep assertion ends with the preflight.
The checks still depend on the Mac and Azure CLI authentication.
Neither process can create approval files, enroll the guards, or
deploy anything. Preliminary
checks cannot replace the short-lived admission receipts.
Enrollment submission must begin before 07:20 JST and all enrollment
writes must finish by the applicable approval expiry, no later than
07:25 JST. Afterward only an independently verified scheduled
`retain` for both lanes can authorize worker placement.

## Prior HorizonDB PostgreSQL P2 recovery `20261127-w04`

Historical status: Validated for `20261127-w04` only.

## 1. Project overview

Repeat the usual four migration modes on both PostgreSQL source lanes
against HorizonDB PG17/PG18 with AGE 1.8 at 16 million vertices and
40 million edges per lane. Verify the source and target independently,
then exercise the approved restart on each admitted lane.

## 2. Requirements and approval

The user confirmed subscription `67c417f3-5a13-446c-afb9-40cd87f2fdb7`
and Japan East. The original November 27 13:30 JST–November 28 05:30 JST
window was superseded by a separately approved 16-hour advance. The
active lease is November 27 at 10:58 JST through November 28 at 02:58 JST
(`2026-11-27T01:58:00Z`–`17:58:00Z`).
Reserve USD 475; conservative November total USD 4,911.21 of USD 5,250.
This approval and its validation apply to w04 only. The proposal SHA-256 is
`36d74ed9dd2f61931b7d83ce2230aaa339ceecc0bda9864b936f52c21520c701`.
The separate interactive approval receipt SHA-256 is
`412e6993a7ed926b131bab4fa16a9089519c94df9cedce4d43c6ca1690764a61`.
The advance approval SHA-256 is
`68d466f279d78db5de0ae406c72e241b7dce9fe60755731baf35db66e3159f17`.
Both fresh creation/evidence-first retirement and the two exact
conditional restarts were approved. This does not authorize other waves.

## 3. Existing components

Use the immutable fixture oracles and pinned Linux qualification build,
the P2 Bicep templates, and the retained Automation identity and network.
The previous `w03` finished 8/8 clean cases, source parity and retirement;
its validation and evidence are archived separately. It supplied no
restart qualification credit and must not be replayed.

## 4. Recipe

Standalone Bicep with the scoped Azure CLI controller. No azd environment
or application/CI deployment.

## 5. Architecture and security

Create only `rg-agefreighter-horizon-p2-20261127-w04-postgresql-pg17` and its
`-pg18` counterpart, plus the two approved source-subnet children
`p2-postgres-pg17` and `p2-postgres-pg18`. Each lane owns its private
loader, private PostgreSQL source and disks, and one 8-vCore HorizonDB
writer. Keep source mTLS and loader-only ingress, Entra-only writers with
the approved existing NAT /32, per-VM fallback shutdowns, and four
independent budget/lease schedules. `CostControl=Ignore` applies only
to the new lane groups; no retained resource or old lease changes.

## 6. Provisioning limits and execution gates

Projected regional VM vCPUs 56/101, DDSv5 24/100, EBDSv5 32/100.
HorizonDB quota remains unverified by API; later Provider previews
are required and do not guarantee capacity. Verify exact roles and the
scheduled `retain` for both lanes before starting billable resources.
Validate each stage again as its dependencies exist. Stage source parity
before writers. Require the exact clean pass on the same admission and
at least 5h01m remaining before recovery. Rehearse receipt of a harmless
marker via the live observer transport within 30 seconds; skip the fault
if this fails or the remaining lease/time window is insufficient.

On the PG17 route, restart only
`afhp2-20261127-w04-postgresql-pg17-source` once at 40–<45%.
On PG18, restart only `afhp2-20261127-w04-postgresql-pg18` once
at 75–<80%. No writer restarts. Require a durable arm, exact correlated
Azure restart start/success, and resume of the original job within
15 minutes of the Azure restart start. Require target and source-after
parity. Preserve four private OS snapshots and verify both groups and
writers absent; only then remove the two approved empty subnet children.

## 7. Validation Proof

- [x] All validation checks pass for enrollment and source subnet scope
  - [x] Core validation: CLI, authentication, Bicep build, ARM validation
    and What-If
  - [x] Azure Policy validation (effective assignment readback and
    Provider validation at each scope)
  - [x] Qualification build and fixture harness validation
  - [x] Static role verification and exact-scope preview review

On November 27 at 10:20–10:24 JST, `validate-deployment.sh --scope sub`
and `--scope group` returned `OVERALL: PASS` for the wave enrollment and
source-subnet Bicep, respectively. Their summaries include nested
deployment records. A separate exact `az deployment {sub,group} what-if
--validation-level Provider` review at 10:24:19 JST confirmed only 2
groups, 2 group-scoped guard roles and 2 subnet children, no other
creates, changes, or deletes. The exact role IDs match the sealed preview.
The Bicep templates scope the retained Automation identity's Contributor
role to each disposable group; the writer metrics role is scoped to the
lane writer and uses that lane's loader identity. Require live role
readback before billable workloads. The MCP policy query returned 403;
authorized CLI `policyAssignments?...&$filter=atScope()` returned the
effective subscription and network policies with no pagination. Review
confirmed that the proposed targets do not use disallowed classic or
public-IP allocations; Provider validation returned no policy errors.

The Go 1.27.4 `GOOS=linux GOARCH=amd64 CGO_ENABLED=0` build byte-matched
both pinned binaries. `go test ./production-simulation/...` and all 52
local Python harness tests passed. Fresh quota readback confirmed 8/101,
8/100 and 0/100 vCPUs in use against the projected 56/101, 24/100 and
32/100. Azure posted USD 829.78793489768; the guarded projection remains
USD 4,911.21 of USD 5,250. This proof neither provisions writers nor
substitutes for the stage-specific checks after the lease starts.

## 8. Deployment

- 10:27 JST: both approved empty groups enrolled. Independent
  `az group show`, `az resource list`, and `az role assignment list`
  verified `CostControl=Ignore`, the exact lease tags, no VM/subnet/writer
  workloads, and Contributor assigned to the retained guard identity
  only at each new group.
- The original guard and all links/schedules were published and read
  back. At 10:36 JST, the start was advanced within the exact approved
  range. Fresh cost, capacity, and scope checks passed. The replacement
  `EnforceP2-20261127-w04-7943c3afff61513d` uses the same logic, groups,
  leases, 16-hour duration and USD 475 reserve. The four replacement
  schedules were verified before disabling the four original schedules.
  At 10:58:40 JST the first scheduled guard job returned `retain`
  for both lanes. The fresh Provider previews matched the scoped
  subnet and loader changes. Both private loaders were running
  at 11:00:26 JST; both fixture commands were submitted at 11:01 JST.
- Both fixtures matched the frozen oracles by 11:58:29 JST. Scoped
  source-only previews passed and both private source VMs booted by
  12:10:06 JST. Independent mTLS COPY scans started on both loaders by
  12:10:17 JST. Both PostgreSQL 17.6 sources matched all 597 ranges by
  12:49:32 JST: 56,000,000 base rows and 560,000 rows in each standalone
  delta.
- The writer-stage Provider preview admitted only 14 exact creates
  and left all existing resources unchanged. Azure accepted the
  submission at 12:50:06 JST. By 13:14:10 JST, both single 8-vCore
  writers passed ARM and Entra SQL admission: PG17.11 and PG18.6,
  both with AGE 1.8.0, verified TLS 1.3, and credentials covering the
  lease plus five minutes. Both clean suites started by 13:14:43 JST.
  The exact four OS disk identities were frozen for retirement.
- PG18 exited at 13:16:33 JST before any migration case: its
  `CREATE DATABASE` client call timed out under the 90-second writer
  probe context. Read-only catalog reconciliation at 13:28:10 JST
  confirmed the exact database existed with the expected owner and no
  matching active create. Do not replay DDL or launch PG18 recovery.
  At 13:58:50 JST PG17 had committed all 56,000,000 `create` rows.
  By 14:30:55 JST its independent target digest matched all 561
  ranges and the frozen root, and `replace` had committed 8,940,000
  rows. At 15:14:01 JST the watcher verified the atomic switch after
  all 56,000,000 replacement rows committed. By 16:18:11 JST both
  the replacement and retained backup matched the 56,000,000-row,
  561-range oracle, and `append` had started.
- PG17 `append` and `upsert` each committed 560,000 rows and matched
  their 56,560,000-row, 577-range oracles by 18:05:57 JST. All four
  target cases passed. At 18:49:34 JST the watcher verified all
  597 unchanged source-after ranges and the linked exit-zero clean
  proof. PG17 progressed to the harmless-marker rehearsal.
- The PG17 harmless marker was emitted at 18:49:43 JST, but the
  blocking Azure CLI submission returned about 56 seconds later.
  The first exact terminal receipt took 55.93 seconds, exceeding the
  approved 30 seconds. No recovery job, restart permit or restart
  request was submitted for either lane. The controller's nonzero exit
  reports the rehearsal failure, not a retirement failure.
- Independent Azure GETs verified retirement at 03:38:07 JST on
  November 28: both disposable groups, writers and source subnet
  children were absent and the retained network was unchanged. At
  03:38:27 JST a second read verified four private incremental snapshots
  matched all four original OS disk UUIDs. No recovery credit was earned.

## PostgreSQL P2 successor

**Successor status: `20261128-w01` passed all eight PostgreSQL clean
cases; neither lane passed recovery.** Both initial recovery services
exited before creating a recovery job identity or restart permit. This
section does not supersede w04 validation.

- The user approved confirming w04 retirement and proceeding with the
  next live PostgreSQL-source recovery wave on November 27 at 20:24 JST.
  Keep the existing Japan East subscription/placement and the same
  16M-vertex/40M-edge two-lane test shape. Use standalone Bicep.
- Both w04 retirement proofs passed the r12 predecessor gate. A missing
  or changed snapshot at fresh successor enrollment still blocks apply.
- After w04 retirement, November 28 readback showed **87 regional VM
  vCPUs free** (14/101 used) for the 48-vCPU pair. DDSv5 had 92 free
  and EBDSv5 had 100 free. Refresh quotas before starting; HorizonDB is
  registered in Japan East but its quota API returned `BadRequest`.
  Require stage-specific Provider validation and do not assume allocation.
- The last guard read returned USD 911.86 posted and USD 4,776.37
  conservative, with both w04 lanes retained. Even this partial
  estimate plus the same USD 475 reserve exceeds USD 5,250.
  Carrying the full w04 commitment forward gives USD 5,386.21.
  Do not lower the guard reserve or treat posted cost as committed
  cost. On November 27 at 22:30 JST the user confirmed that the
  qualification budget remains USD 5,250/month from December onward.
  On November 28 at 10:12 JST the user directed starting in November
  and prioritizing parallelism. The historical projection included the
  complete w04 reserve. Reconcile it against confirmed retirement and
  current usage, rather than waiting for the calendar or equating
  posted cost with committed cost. Keep the same guard reserves,
  month-bound projection, quota, previews and schedule lead time.
- The successor cost collector and enrollment v2 gate bind the UTC-month
  daily cost query to the original subscription and an independent
  commitment review. Empty or foreign cost responses fail; a current USD
  row alone is not the committed baseline. Apply must reread the same
  month and fit the fresh posted total plus reviewed commitments before
  creating an enrollment intent. On November 28 the subscription posted
  USD 1,060.05; the reviewed commitment projection retained a USD 4,700
  baseline and USD 540 in guard reserves (USD 5,240 of USD 5,250).
  November enrollment passed Provider validation and exact What-if.
  The existing Automation guard, two empty groups and two scoped
  assignments were verified for November 28 10:45 JST to November 29
  02:45 JST. Azure returns `Etc/UTC` for the submitted `UTC` schedules.
  The reader-only review preserves the original one-shot intent, runbook
  and schedule bytes while accepting the equivalent name.
- Fresh worker validation passed at 10:42:18 JST. The first scheduled
  run retained both lanes, the two exact subnet children reached
  `Succeeded`, and both private loaders and their OS disk UUIDs were
  verified at 10:48:07 JST. The first fixture checks stopped locally
  because they compared a composed scenario hash with a standalone
  delta hash. Independent Azure GETs found no guest commands on either
  loader. r17 distinguishes the two hashes and leaves the original
  oracle, binaries, guest payloads, and infrastructure unchanged.
  The original private loaders began their first fixture commands at
  10:50:19 and 10:50:20 JST. The next scheduled guard independently
  retained both lanes at 11:01 JST. Independent GETs confirmed
  terminal exit zero at 11:44:04 and 11:45:49 JST. Both lanes staged
  and detached the original source disks. After separate Provider
  validation and exact What-if, the paired source deployments were
  submitted once at 11:50 JST and both reached `Succeeded` at 11:51.
  At 11:51:31 JST all four original OS disk UUIDs were frozen for
  later retirement verification; this is not snapshot or deletion
  evidence. Both VMs were running. Azure CLI JSON could not decode
  the PG18 serial log. r18 reads the exact serial bytes through TSV
  while preserving the original marker and fingerprint checks. After
  both exact COPY commands returned 404 and the original observer was
  stopped, the reader-only handoff resumed boot observation at 11:57:53
  JST against the same source apply intent. No deployment or guest
  command was replayed. Both original mTLS COPY commands ended with
  exit zero. The PG17 and PG18 proofs were independently read at
  12:36:17 and 12:38:40 JST respectively. Each matched 561 base ranges
  (56,000,000 rows) and 18 ranges (560,000 rows) for each standalone
  delta. The writer stage passed separate Provider validation and
  What-if. Its one-shot apply intent was recorded at 12:39:22 JST and
  the exact deployment reached `Succeeded` at 12:58:22 JST. Both
  original writers passed AGE and Entra control-plane checks. Both
  read-only guest commands exited zero at 13:01 JST and reported
  PostgreSQL 17.11 and 18.6, AGE 1.8.0, hostname-verified TLS 1.3,
  and lease-covering credentials. The original controller rejected the
  provider build suffix in `server_version`. r19 accepts the exact
  HorizonDB release format, preserving the major and every other SQL
  gate. The original command results were verified by GET at 13:04
  JST, with no repeat provisioning, setup, or SQL probe. The first
  clean launch commands ended with exit zero and reported active units
  at 13:04:45 and 13:04:50 JST.
- Terminal clean evidence was independently verified at 17:26:16 JST
  for PG17 and 18:03:42 JST for PG18. Each lane passed create, atomic
  replace with retained backup, append, and upsert at 16M vertices and
  40M edges, with unchanged source-after and process exit-zero proof.
  Both harmless marker rehearsals passed the 30s gate (24.03s and 22.44s).
  The original initial recovery services exited 1. Bounded diagnostics
  on the original loaders identified the clean-admission equality check
  in both exits. A local reproduction using both original timestamp
  pairs showed that `+00:00` and its `Z` JSON round trip represent equal
  instants but fail `reflect.DeepEqual` in a UTC environment. Neither
  lane produced a recovery job identity, arm or resume configuration.
  No restart permit or dispatch was recorded and no authorized restart
  events were observed. Do not replay either initial command. At
  03:24:20 JST on November 29, independent readback verified both lane
  groups and writers absent and all four private incremental snapshots
  matched their original OS disk UUIDs. At 03:27:30 JST, fresh GETs
  confirmed both source subnet children were present and empty. No
  deletion was submitted; the original guard window ends at 06:45 JST.
  Offline candidate r20 compares both timestamps in UTC while retaining
  exact equality for the rest of the admission. The Linux/amd64 binary
  reproduced from two independent checkouts, and the fixture executable
  and deployment artifacts are unchanged. This is not live recovery
  evidence or approval for a new wave.
- The original guard window ended at 06:45 JST on November 29. At
  09:58:32 JST, a separate GET-only check confirmed both source
  subnet children were still empty with unchanged ETags, both groups
  and writers were absent, and all four private snapshots retained
  their original disk provenance. Any subnet removal now needs fresh
  scoped approval; do not extend or replay the original deletion window.
- The user separately approved only `p2-postgres-pg17` after expiry.
  At 10:28:04 JST, independent GETs confirmed PG17 returned 404 and
  was absent from the VNet. PG18 remained present and empty; it was
  not approved for deletion. All four snapshots and protected network
  settings were verified again. PG18's ETag advanced with the parent's
  revision, and the detached PG17 policy NSG's default-rule ETags
  advanced without rule changes. No other Azure write was submitted.
- The user later separately approved `p2-postgres-pg18`. At 13:13:54
  JST on November 29, independent readback verified full w01 retirement:
  both groups, writers and source subnet children returned 404, all
  four private snapshots matched their original OS disks, and retained
  network settings matched. The `r21` predecessor check accepted the
  actual full retirement and frozen inventory. This closes cleanup,
  not recovery for that wave.
- The approved `20261129-w01` retry kept the November USD 5,250 cap.
  Its conservative projection was USD 5,240, including the unchanged
  USD 540 reserve. Both lanes verified all 597 source ranges and passed
  create, replace, append and upsert with unchanged source-after. PG17
  armed at 40% and resumed the same job about 2m49s after the source restart;
  all 561 target ranges and 56M rows matched and the process exited zero.
  PG18 armed at 75% and its loader restarted; the one-shot resume guest
  command failed and no terminal recovery proof was recorded. The
  Activity Log confirms the restart and command creation, not the guest
  error cause.
- At 07:49:18 JST on November 30, independent GETs verified both groups,
  writers and source subnet children absent, and all four private
  snapshots matched their original OS disks. Retained network settings
  matched; only default-rule ETags on the detached policy NSGs advanced.
  A new successor must use this `20261129-w01` full retirement and
  original four-disk freeze. Historical receipts cannot admit a later
  wave. Apply rechecks the exact group, writer and subnet 404s and all
  four snapshots before writing an enrollment intent. Candidate r22
  verified this intake offline and preserves a sanitized resume failure
  receipt without allowing replay. It is not approval or validation
  for a new live wave.

### PostgreSQL PG18 follow-up: `20261130-w01`

**Status:** Both clean suites passed (8/8); PG18 recovery failed; full retirement verified.

- The r23 successor retains the r22 evidence gates and uses the full
  `20261129-w01` retirement with its original four-disk freeze. The Japan
  East pair used 16M vertices and 40M edges per lane, with PG17 clean-only
  and one gated PG18 loader restart after same-lease clean and source-after.
- Begin preflight before December. For a November start, fit the full
  16-hour lease and four-hour retirement tail in the November UTC
  billing month. Keep the USD 540 reserve and USD 5,250 monthly cap;
  verify fresh posted and reviewed committed costs before enrollment.
- Recheck quota, policy, exact Provider validation and What-if.
  Preserve the existing network and snapshot-first retirement scope.
  Do not restore evidence disks, replay prior commands or faults, or
  start unrelated lanes.
- The r23 candidate adds explicit clean-only approval enforcement.
  At 08:59 JST on November 30, the two empty groups and exact guard
  roles were independently verified and four controllers armed.
  The first scheduled guard is at 09:55 JST; the lease ends at 01:55
  JST on December 1, with retirement through 05:55 JST. All twenty
  hours fit in November UTC. The fresh projection was USD 5,240 of
  USD 5,250. No worker, writer, or restart had been submitted at arm.
- The scheduled guard retained both lanes. Both original private
  PostgreSQL sources passed boot and mTLS COPY parity before the paired
  writer apply. At 12:10 JST, SQL probes verified HorizonDB PG17.11
  and PG18.6, both with AGE 1.8.0 and hostname-verified TLS. Both original
  16M-vertex/40M-edge clean suites started at 12:11 JST. Terminal clean
  passed at 16:35 JST for PG17 and 17:28 JST for PG18. Independent
  readback matched the sealed oracle for all four modes per lane,
  including atomic replacement and the retained backup, and verified
  unchanged sources and exit zero. The PG17 lane has no restart permit.
- The PG18 lane armed at 42M of 56M committed rows. Both marker latencies
  were below 30 seconds; exact Azure restart `Started` and `Succeeded`
  occurred at 17:58 JST on November 30. The original guest resume failed
  at 18:01 JST with exit 1 during its fixture mountpoint probe, although
  Azure still reported the original LUN 0 fixture disk attached. No
  same-job resume or terminal recovery was verified. Do not repair or
  replay the original wave. The offline fix installs a persistent
  read-only fixture mount unit and permits a bounded start of only that
  unit after reboot and admission checks. A local Ubuntu 24.04 guest
  proved cold-boot activation and restoration of the same read-only
  fixture after a deliberate unmount. The offline r24 candidate retains
  the original Linux qualification binaries and requires full independent
  `20261130-w01` retirement with its original freeze before any successor
  enrollment. The r24 `SHA256SUMS` digest is
  `4209b4996f5dbcafed61d676dec6830aa70c157b24f2259fe0106619afadb5d5`.
  A separate isolated Ubuntu 24.04 amd64 run also verified that the
  sealed unit mounted the original synthetic disk read-only after a cold
  boot. After unmount, verify-only rejected the missing mount and the
  bounded restore remounted the same disk with unchanged sentinel bytes.
  The amd64 proof SHA-256 is
  `e0497cd84f493d8829375aa0b20a539eb0756c8d21d8ed395f3de4d20566552a`.
  This does not qualify migration or recovery on Azure.
- At 02:34:49 JST on December 1, independent readback verified both
  disposable groups and writers absent and all four private incremental
  snapshots bound to the original physical OS disks. The observer removed
  only the two approved empty source subnet children in PG17-then-PG18
  order, verifying both absent and the retained network unchanged.
  The full retirement receipt SHA-256 is
  `fcc01e2d1644850de32bdbbd89a761f18fdb9bc0cb64c9a8dd434a9855ed6ed8`.
  The sealed r24 intake accepted it with the original four-disk freeze
  and rejected the guard-only receipt. This clears the retirement gate
  only; a successor still needs separate approval and fresh validation.
- The proposed r24 retry keeps the same 16M-vertex/40M-edge paired
  shape in Japan East, with PG17 clean-only and no more than one
  conditional PG18 loader restart. It retains the USD 540 guard reserve,
  16-hour lease and four-hour retirement tail. An offline preparation
  rehearsal with the actual retirement, sealed templates and synthetic
  December cost data passed; the actual November UTC clock rejected
  those future-dated costs. No successor deployment or approval was
  recorded. Obtain fresh nonempty December posted costs after 09:00 JST,
  review unposted commitments, and recheck all admission gates.

- Gates: verify exact prior-wave retirement, fresh budget and regional
  capacity, guard and successor lease, terminal clean on the same
  admission, and the two 30-second marker receipts.
- Candidate r5 pins the already-provisioned-lane operator, clean proof
  reader, Automation guard readback, marker transport, unchanged
  restart collector, guest launcher, Linux/amd64 qualification build,
  and independent P2 oracle receipt. The offline chain requires
  clean originals and a current scheduled `retain` before dispatch.
  It rejects late or foreign restart events, changed boot or generation,
  and target/source mismatches. The candidate does not enroll, schedule,
  or deploy new resources; do not reuse w04's sealed controller.
- The successor preview gate checks the exact Create resource IDs and
  reviewed payloads for disposable enrollment, retained VNet children,
  loaders, PostgreSQL sources, and writers. It rejects every mutation
  outside those creates and allows Ignore only for separately inventoried
  IDs. All six historical w04 Provider preview shapes were replayed
  offline, including redacted cloud-init and existing-identity references.
  The capture mode runs only scoped What-if with pinned compiled ARM
  and parameters. The successor has an independent enrollment proof and
  read-only worker preflight. The worker controller requires fresh
  validation and the first scheduled `retain` before submitting anything.
- The successor stage validator runs explicit Provider validation and
  full-payload What-if on the original reviewed bytes. Enrollment uses its
  prepared review; worker/subnet reviews pin the independent retained-group
  inventory and the two empty lane groups. Source and writer validation use
  their exact handoff reviews. The validator compares the live effective
  policy assignments to an independently pinned review and scans the
  applicable artifacts locally. Apply requires a fresh receipt and all
  original evidence files. The validator has been exercised offline only;
  it does not change the successor status or replace the live preflight.
- The offline enrollment preparer binds the exact w04 retirement and
  physical snapshot proofs, a fresh same-UTC-month commitment projection
  below the explicit USD 5,250 cap, the paired 16-hour lease, fallback VM shutdown, three
  compiled ARM templates, enrollment tools, and four new guard schedule/link
  IDs. It requires more than 15 minutes of enrollment lead time and emits
  only private `live: false` artifacts. No successor schedule has been
  created, and offline preparation does not establish a live validation
  or cost readback.
- A separate GET-only reconciler verifies the published runbook bytes,
  Automation principal, all four enabled schedule/link pairs, and both
  empty lane groups with their exact scoped roles. Its receipt uses the
  existing recovery operator's enrollment contract. The read-only worker
  admission then requires the exact two `retain` decisions and enough
  fresh region and VM-family quota during the first eight lease minutes.
  Neither command publishes or deploys anything.
- The successor enrollment executor is limited to the empty groups and
  the new Automation runbook/schedules. It requires separately pinned
  activation and fresh successor validation; it rereads budget, quota
  and scope, and reruns the exact Provider preview before a durable
  one-shot intent. It does not create workers or change w04. A timeout
  after applying the intent permits readback, not a replay.
- The successor worker executor applies only the two isolated source
  subnet children and the two private loaders. It requires separate
  stage validation and a fresh guard/quota check before each apply.
  The worker handoff requires both running VMs, exact private NICs,
  attached disks, managed identities, and fallback shutdown schedules.
  A partial or ambiguous apply is read back without replay; source
  bootstrap and writers are separate stages.
- Loader staging requires a separate approval, fresh scheduled retain
  and the exact private loader and source disk. Three bounded guest
  commands build the pinned Linux/amd64 fixture exporter and qualification
  test from the published commit plus reviewed files, verify the original
  fixture oracles, then stage the offline source bundle. Terminal evidence
  binds the filesystem, physical disk, and binary; a GET-only observer
  cannot start a missing phase.
- The offline source handoff verifies one loader receipt, the same
  lease's detached source-data disk and sealed bundle, the public CA,
  and the exact compiled attachment. It emits pinned credential-free
  cloud-init and source What-if inputs before the 14h submission cutoff.
  It does not stage guest data, detach a disk, deploy a source, or
  establish SQL parity.
- The disk handoff executor requires its own activation and an
  already sealed bundle. It confirms the original loader's LUN1 is
  unmounted, generates the lane client CA in the guest, and returns
  only the public certificate. Fresh guard and disk identity checks
  gate a single detach. Readback requires the unchanged physical
  disk ID, exact fixture LUN0 and public CA digest. No successor
  guest preparation or detach has run.
- The source executor uses a separate activation and validation for
  each lane. It rereads both detached disks and private subnets, captures
  both fresh Provider previews, and checks scheduled retain plus the full
  32-vCPU source quota before either new VM can be counted. It records
  one paired intent and submits each source at most once with more than
  14 hours remaining. The bounded observer verifies the exact
  attachment, VM, NIC, NSG and shutdown before reading the guest boot
  certificate marker. The infrastructure verification is saved separately.
  Boot evidence does not establish mutual-TLS COPY parity. This
  executor has not been used on Azure.
- A separate parity executor requires current scheduled retain, the
  original VM and boot certificate, and a pinned loader executable and
  client. It reconciles the read-only mTLS COPY receipt to the independent
  base and standalone delta roots (597 ranges), preserving a 40-minute
  writer allowance before the 12h16m clean admission gate. Both w04
  receipts were replayed against the verifier offline; no successor scan
  has run.
- Offline writer preparation requires both original same-lease COPY
  proofs and the pinned qualification executable. It rechecks the
  independent oracles and generates exact Provider What-if inputs
  and a policy-scan template limited to the seven effective resources
  per lane. It preserves more than 12h51m and does
  not run live validation or create writers.
- Separately approved paired writer creation requires current retain,
  unchanged private worker, source-disk and NAT identity, and a fresh
  Create-only Provider preview. Submit with more than 12h47m remaining;
  observe exactly one default-parameter writer per lane by 12h24m
  remaining. Reconcile an unknown submission without replay.
- Per-lane control-plane setup is a separate approval. Associate the
  pinned AGE parameter group with more than 12h23m remaining and enroll
  only the original loader's Entra principal after a second guard check.
  Prove both on ARM with more than 12h19m remaining. This proves neither
  SQL readiness nor migration behavior.
- SQL readiness requires a separate, bounded read-only command on the
  original loader. It checks hostname-verified TLS, the enrolled Entra
  identity, PostgreSQL major, available and preloaded AGE 1.8, fresh
  migration database name, and a credential valid through cutoff plus
  five minutes. It must finish by 12h17m remaining; it is not proof of
  renewal or migration. Clean launch consumes the original SQL, source
  and fixture receipts, preserves the exact admission bytes, stages the
  pinned recovery tools, and starts the original suite with at least
  12h16m remaining. The clean start receipt is not a terminal result.
- The operator can wait on the original claimed clean unit without
  spending the recovery runway. It stops waiting by 5h05m remaining.
  After a lost observer response,
  GET-only reconciliation requires the same command and admission.
  Recovery can consume the pinned reconciled receipt, independently
  recheck the original clean evidence, and still requires fresh guard
  and restart timing checks.
- Offline candidate r6 binds the successor writer and clean entry points
  to the loader staging build and includes the matching recovery operator.
  Candidate r7 adds policy-aware subnet verification, bounded terminal
  observation and snapshot-first retirement. Keep the original r5, r6
  and w04 artifacts unchanged. Neither candidate is a live validation
  receipt or changes the budget, quota or prior retirement gates. r8 adds
  the stage validator. r9 checks the full 32-vCPU source quota before
  either source submission, avoiding a second quota check after the
  first source has already been counted. r10 separates source
  infrastructure and boot receipts so a guest failure does not prevent
  physical disk evidence from being frozen for retirement. Worker and
  source infrastructure readbacks pin the original physical OS disk IDs;
  freeze rejects a replacement disk even at the same ARM resource ID.
- Faults: at most one restart each on the PG17 source and PG18 loader
  within their respective checkpoints; never restart HorizonDB.
- Exit: independently verify recovery and retire only the successor's
  approved disposable scope after preserving private OS snapshots.
  Freeze both loader and both source physical OS disk IDs before
  cutoff. Leave snapshot-first group retirement to the scheduled guard.
  After exact group and writer 404s and four private snapshots with
  the frozen physical IDs, remove only the two approved empty subnet
  children in order. A policy-owned shared subnet NSG was observed on
  both w04 lanes: accept only the two expected default-rule NSGs
  without custom rules or foreign consumers, and never modify them.
  Verify both children absent and the retained VNet, subnets, NAT
  and NSG state unchanged using fresh GETs. A failed guest boot is not
  qualification credit. A separate loaders-only retirement can freeze
  two original loader OS disks after the source-submit window closes,
  only if no source apply was attempted, both lane inventories contain
  only their original loader VMs, and exact source/writer reads return
  404. It requires both private snapshots before subnet removal, and
  does not count as four-disk or migration qualification. Do not use
  this branch for ambiguous source creation or missing loader evidence.

### Approved r24 PostgreSQL PG18 retry: `20261201-w01`

**Status:** Passed and independently retired. First scheduled guard:
December 1, 12:30 JST. Both lanes received `retain` before provisioning;
the December posted amount was still unknown at that decision.

- Use the sealed r24 pair in Japan East at 16M vertices and 40M edges
  per lane. PG17 runs clean-only. PG18 may restart only its original
  loader, once, after same-lease clean, source parity, guard and
  checkpoint admission. Do not replay old commands, restore snapshots,
  add unrelated routes, or restart a writer.
- The operator approved starting without waiting for December postings.
  Keep the independently reviewed December estimate and the unchanged
  USD 540 reserve; the projected total must stay below USD 5,250.
  Azure independently confirmed November ActualCost of USD 1,657.18.
  Both exact December queries (daily and month-to-date) returned
  complete, scoped HTTP 200 responses with zero rows. Treat the
  posted amount as unknown, not zero. Only this pair's sealed
  cost-control derivative can retain on the estimate until costs
  are posted. Failed, malformed or incomplete cost requests still
  fail closed. Use posted cost when available. The read-only polling
  observer was stopped; it no longer gates enrollment. The reviewed
  December estimate is USD 2,200 before the unchanged USD 540 reserve
  (USD 2,740 projected), based on USD 65/day of recurring spend plus
  recently retained snapshots and USD 133.80 of variance.
- The predecessor retirement and four-disk freeze passed r24 intake.
  At 09:06 JST on December 1, 85 regional, 92 DDSv5 and 100 EBDSv5
  vCPUs were free against 48, 16 and 32 required. The three Bicep
  compilations match the sealed r24 ARM inputs. The preliminary
  subscription policy readback matched the previous 22 assignments;
  validate the exact successor scope, capacity, Provider, and What-if
  at admission. The exact Provider, full-payload What-if and policy
  checks passed. The CLI returned `DeploymentNotFound` during the
  single enrollment attempt. Direct ARM reads confirmed it committed
  precisely the two empty groups and two scoped roles. Without
  replaying the deployment, the operator continued only the previously
  unattempted guard publication. It verified the original roles,
  runbook and four schedules before arming the four controllers.
- Keep the 16-hour lease and four-hour retirement tail within December
  UTC. Verify the four original private OS snapshots before retiring
  the two disposable groups, then verify both absent before removing
  only the two approved empty source subnet children in order. Retained
  network settings must remain unchanged.
- Both PostgreSQL clean suites passed (8/8) on HorizonDB 17.11 and
  18.6 with Apache AGE 1.8.0. PG17 did not restart. PG18 armed at
  42M of 56M committed records, restarted its original loader once
  at 20:38:02 JST on December 1, and resumed the same job, configuration
  and graph generation 204 seconds later. At 22:08 JST, the recovery
  exited zero and matched the full 56M-record, 561-range target oracle,
  with unchanged source data.
- On December 2 at 05:09 JST, independent retirement verified four
  private incremental snapshots from the original OS disks, both
  groups and writers absent, and the two empty source subnets removed
  in PG17-then-PG18 order. A fresh GET-only check at 05:10 JST confirmed
  the snapshots and absence and that the retained network was unchanged.
  The USD 2,740 figure remains an estimate, not final billed cost.

### Approved scope: Neo4j 4.4 P2 clean pair (`20261202-w01`)

**Status:** Approved start window elapsed; continuing local preparation without enrolling or deploying the Azure lanes.

- Use the same qualification subscription in Japan East. Run Neo4j 4.4.48
  to PG17 and PG18 in parallel at 16 million vertices and 40 million edges
  per route. Accept only create, atomic replace, append, and upsert with
  independent source-before/source-after evidence and terminal exit zero.
- Maximum 16 hours per lane; USD 390 estimated execution and retirement,
  USD 475 reserve including snapshot retention. Use independent guarded
  expiry and snapshot-first retirement of the exact two disposable groups
  and their operator-verified empty source subnets, without modifying
  retained infrastructure outside the reviewed scope.
- Run fresh quota, policy, provider validation and exact What-if; stage
  and verify the independent guard before any chargeable resources.
  Bind loader, isolated private source, TLS identity, target, fixture and
  proof to each original lane. No faults, Neo4j 5.26, Cosmos DB, renewal,
  P3, chargeable changes outside the two lanes, or wider network access.
- The Neo4j 4.4.48 offline handoff now seeds a TLS loopback instance on the
  loader, then transfers only the sealed data disk and pinned runtime to
  the isolated source VM. Native local rehearsal verified TLS IP identity,
  read-only enforcement, ordered keyset plans and full tiny fixture parity.
  The Azure CLI readback found the same 22 effective assignments, including
  parameters, on the subscription, retained group and both candidate groups.
- The retained VNet has no HorizonDB private DNS zone. The staged writer
  design keeps public access disabled, creates one read-write private endpoint
  per lane after its pool is ready, and pins its ARM-verified FQDN/private IP
  on the original loader only. The source subnets, retained DNS and firewall
  are not changed by the writer-link stage. Guest SQL/TLS has not been tested.
- The scheduled guard and role/empty-group verifier are prepared offline.
  The distinct organization AutoStop caller stopped VMs at 00:45 JST on
  November 24 and at 00:46–00:47 JST on November 28–29. This is observed
  behavior, not an authoritative schedule. A 16-hour lease starting after
  08:45 JST crosses the earliest observed window. The guard now binds the
  lease to December 2 JST and disallows a start outside 01:15–08:45.
  Do not backdate the lease, roll forward the wave, add a Neo4j
  `CostControl=Ignore` tag, or rely on the PostgreSQL-only exception.
- Offline candidate `horizondb-p2-neo4j44-clean-20261202-candidate-r3`
  adds a sealed source boot renderer, exact preview and role bindings,
  a private read-only writer probe, and independent physical disk and
  retained-network retirement checks. The 57-file `SHA256SUMS` digest is
  `3b23b0180670735ae5293d2b557ca828f2e111676ac598bd760dd400060e7c8c`.
  This is not evidence of live source or writer readiness. The GET-only
  check on December 2 found neither Neo4j lane group nor either source
  subnet. No enrollment operation was submitted.
- Offline candidate `horizondb-p2-neo4j44-clean-20261202-candidate-r4`
  adds read-only reconciliation of the sealed disk on loader LUN 1,
  detached, and on source LUN 0. The independent receipts bind the
  reviewed terminal seed script, loader and physical disk IDs, source
  subnet and NSG, and the original source VM's TLS boot marker. Source
  parameters now require the detached receipt from the enrolled window.
  The 58-file `SHA256SUMS` digest is
  `4d96621455011f0eb3b5774ca83844afea2452bc24327d15d11e643bafac77f0`.
  This verifies the operator path offline; it does not detach a disk,
  start a VM, or prove live Azure source readiness.
- Offline candidate `horizondb-p2-neo4j44-clean-20261202-candidate-r5`
  adds control-plane readback of the active AGE group and sole Entra
  administrator, then ties the private writer SQL proof to the original
  loader. The guest verifies TLS, identity, PostgreSQL and AGE 1.8 before
  pinning the writer FQDN on that loader. Clean launch requires the
  resulting receipt and exclusive resolution to the verified endpoint.
  The 59-file `SHA256SUMS` digest is
  `838fad06c703f96b11d9e56773210aa745a5486a9b1ac417ef70874518a0a03c`.
  This is offline readiness logic only; no Azure writer or guest SQL
  connection was exercised.
- Offline candidate `horizondb-p2-neo4j44-clean-20261202-candidate-r6`
  adds a GET-only bridge from live guard enrollment to exact subnet and
  worker preview inputs. It rechecks the original empty lanes and a
  fresh scheduled paired `retain`, separately inventories the retained
  group, and refuses an existing source subnet or partial inventory.
  The resulting `Ignore` allowlists cannot come from What-if itself.
  The 59-file `SHA256SUMS` digest is
  `d27b022f880a45d67cedffc85b1c49cc45755d32794919b3a9be20c6ac36ab14`.
  This path was exercised against mocked ARM, not the expired Azure wave.
- The workspace also prepares exact source and private endpoint What-if
  reviews from independent, lane-scoped ARM inventories. The source review
  pins the detached disk receipt and its derived cloud-init; the endpoint
  review requires the original ready private writer and absent endpoint
  and NIC. Neither review validates with Azure or permits a deployment.
  Keep the r6 seal unchanged; include these additions in a successor
  candidate only after a new operating window is approved.
- The paired writer review now reads both enrolled groups in parallel
  after their worker deployment, pins the original loader identities
  for the monitoring assignments, and requires a fresh scheduled paired
  `retain`. It rejects partial writer or endpoint state and pins only
  the private writer parameters. This removes a preview dependency on
  source parity; it does not remove source-before proof from clean
  admission or exercise live Azure writer provisioning.
- The workspace stage validator binds the effective Policy assignment
  bodies, Provider result and exact What-if to the original enrollment,
  stage, lane and parameter hashes. It covers enrollment, paired subnet
  and worker preparation, source VMs, paired private writers, and both
  private endpoints. Mocked responses verified the receipt and rejection
  of policy drift, modified source parameters and the expired window.
  No live Provider validation was requested for the expired wave.
- The read-only enrollment preflight now requires a fresh, exact
  enrollment validation receipt, confirms all enrollment targets are
  absent, and rechecks the retained Automation principal and evidence
  disk. It requires actual current-month USD usage plus separately
  reviewed commitments within the baseline, and Japan East quota for
  32 vCPUs (16 in each of the two reviewed VM families). It refuses
  missing cost postings, a previous intent or an existing target. The
  preflight was exercised with mocks and does not enroll or authorize
  any resource.
- The workspace empty-enrollment operator now consumes the separate,
  hash-pinned approval and original preflight. It rechecks current cost,
  quota, effective Policy and resource absence, then records durable
  intent before creating only the paired empty groups, scoped roles and
  exact Automation guard. It never replays an uncertain write. GET-only
  reconciliation checks the deployed groups and roles, published bytes
  and every schedule/link, without claiming a scheduled `retain` or
  authorizing workers. This path was exercised offline and was not
  executed for the expired wave.
- The workspace worker operator now separates the paired subnet and
  loader submissions. It requires the exact validated pair, separate
  approval, fresh scheduled retention of both lanes, and verified
  quota before the billable worker request. It records each intent
  before a single PUT. GET-only readback pins the running private
  loaders, physical disks and shutdown schedules; paired writer review
  requires the original worker receipt and rechecks both identities.
  The lost-response and readback paths were exercised with mocks only.
- The workspace source-before review and GET-only verifier link the
  original loader, attached physical disk and boot TLS marker to both
  seed fixture hashes. The bounded guest scan pins private Bolt trust,
  keeps the full receipt on the loader, and reports only the exact
  admission and receipt hashes plus base and standalone delta parity.
  Clean migration uses the same scoped TLS root and original hashes.
  The review refuses an existing command; it has no dispatch capability.
  The terminal readback requires the reviewed script, exit zero and
  unchanged resource identities. This is offline preparation, not a
  live source-before or migration result.
- Workspace writer SQL and clean-launch reviews now bind terminal
  private SQL readiness, the source-before proof, the original loader
  VM and the three sealed final-graph oracles. Clean review rereads
  both commands and requires a fresh paired scheduled `retain`.
  The preflight checks the exact VM again in the guest. The reviewers
  use only ARM GETs and never submit, start or authorize a command.
  The path is covered by mocked control-plane and guest checks; the
  expired candidate and Azure resources were not changed.
- The terminal clean reviewer binds the original Managed Run Command
  and systemd invocation, confirms exit zero on the same loader boot,
  reconciles all four independent target comparisons with the approved
  oracles, and checks atomic generation promotion and retained backup.
  The observer requires exact source-before/source-after manifest
  equality and the original receipt hashes. It is bounded by the
  retirement reserve, prepares and reconciles with GETs only, and has
  not run on Azure.
- Workspace-only one-shot dispatch now covers the four reviewed loader
  commands: source-before, private writer SQL, clean start and clean
  evidence. It requires a separate short-lived approval for the original
  loader, lease and review, reconstructs the command, and rechecks the
  paired scheduled `retain`. It persists the exact body hash and client
  request ID before one PUT. Ambiguous submissions are reconciled only
  by point reads of the claimed command; neither acceptance nor a
  provisioning result is migration evidence. The expired wave was not
  submitted, and r6 was not changed.
- Workspace-only loader staging now renders up to four sealed inline source
  parts, reconstructs the qualification binary, portable exporter and
  writer probe on the original private loader, prepares the frozen LUN 0
  fixture, then seeds and seals LUN 1. Independent GET-only receipts
  bind the staged command, its durable intent, original worker placement,
  both physical disks and the three sealed oracle hashes. The `attached`
  handoff no longer accepts a standalone script hash. Local Linux/amd64
  builds reproduced all three r6 binaries byte for byte; regeneration
  from the full-size raw fixtures reproduced all three oracle files.
  Both lanes' actual review scripts fit the 48,000-byte bound (largest
  44,240 bytes). No asset was delivered or rebuilt on Azure; cloud
  timings remain unmeasured.
- The workspace detach operator is limited to one normal
  `attachDetachDataDisks` POST for the original sealed LUN 1. It requires
  separate approval, a fresh paired scheduled `retain`, terminal seed
  reread and a durable one-shot intent. GET-only observation verifies
  unchanged physical fixture LUN 0, the same source disk `Unattached`,
  source absence and the isolated empty subnet. The source renderer now
  requires this intent chain. No Azure detach was attempted.
- Workspace-only source placement consumes the exact detached receipt and
  reviewed Provider/What-if inputs. It rechecks inherited Policy, live
  source quota, a fresh paired `retain`, the original detached disk and
  target absence, then records an exclusive intent before one incremental
  group deployment PUT. GET-only readback requires that same deployment,
  original disks, running isolated VM, fallback shutdown and boot
  certificate, leaving independent canonical source parity unproven.
  The source-before review now requires the original source apply intent.
  The provisional dispatch and boot deadlines leave 50 and 35 minutes,
  respectively, before the clean cutoff; they are admission bounds, not
  measured Azure times.
- Workspace-only writer operators now place the paired private writers
  and each separately validated read-write endpoint, then associate the
  exact AGE group and add the sole original loader Entra administrator.
  Each transition has its own approved request and durable one-shot
  intent; a lost reply is reconciled by GET without replay. SQL admission
  rereads those receipts and the original private resources. The provisional
  submit/ready margins before clean launch are 90/65 minutes (writers),
  55/45 (endpoint), 40/25 (AGE), and 20/10 (Entra). No Azure times are
  measured. A Ready pool does not prove effective settings: the SQL probe
  still requires effective AGE and no pending restart. No restart is
  authorized by the clean scope.
- The workspace retirement operator independently pins the original worker
  and source VM/OS disk IDs before deadline, and after the enrolled guard
  retires both groups verifies all four private snapshots, absence of the
  groups, writers and endpoints, and unchanged retained networking. With
  separate approval it claims and deletes only the two exact empty source
  subnet children, in order, and issues a terminal receipt after both
  404s and retained VNet readback. A partial rollout or lost reply cannot
  trigger a broader or repeated delete. This path was tested offline only.
- At the 16h limit, the clean profile leaves 6h13m30s for all prelaunch
  stages. In the PostgreSQL predecessor, both P2 fixtures were ready
  around 61 minutes from the first scheduled guard tick, both source
  parity receipts by 1h51m21s, and both writer SQL receipts by 2h14m04s.
  Its PostgreSQL source and writer connectivity differ from the Neo4j
  design. The earlier P2 Neo4j 47m51s measurement covers migration, not
  seeding. The native rehearsal generated and exported the full
  16-million-vertex / 40-million-edge fixture and both deltas. The three
  portable manifests match the expected raw fixture roots. Portable
  export took 16m11s locally, including both deltas. From raw fixture
  generation through frozen-source verification and shutdown, the local
  run took 1h07m03s: 30m52s to seed and stop the source, 5m10s to seal
  and read back the store, and 14m13s from the restarted TLS listener to
  verification and shutdown. Neo4j 4.4.48 matched the base's 56,000,000
  rows and 561 canonical ranges, plus both standalone deltas (560,000
  rows and 18 ranges each). The verifier also checked read-only behavior
  and indexed ordered keyset plans. The four local receipts are sealed
  under manifest SHA-256
  `9cfd08302b4e59001384fd8868f120fd3a66684b9f0a98926e32545bdd4ac354`.
  This measures local source timing only. Azure source disk handoff,
  VM startup, private writer readiness and overall prelaunch time remain
  unmeasured.
- Do not hand off to deployment validation: the approved date's latest
  admissible start passed before these prerequisites were met. A newly
  approved execution window is required. Seal the exact successor artifacts
  and refresh stage-specific inputs only for that window. After approval and validation for the new
  window, verify independent guard enrollment before creating billable
  resources.

# Colleague demo rebuild - October 2, 2026 12:42 JST

**Status:** Deployed and Verified

## Request

The October 2 request explicitly asks to repeat the previously approved
screenshot deployment for a colleague demonstration. Reuse that exact
source-only architecture, subscription, region, paid footprint and 24-hour
lifetime. No expanded scope is required. The completed release CI's USD 50
authorization and two-hour lifetime do not apply to this separate deployment.

## Approved repeat scope and Azure context

- Classification: temporary internal demo with synthetic data, not production.
- Subscription: `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`); tenant
  `16b3c013-d300-468d-ac64-7eda0820b6d3`; Japan East, zone 1.
- New group: `rg-agefreighter-demo-20261002-1242-start`.
  Deployment: `af-demo-start-20261002-1242`.
- Source: one private Standard_D2s_v5, 64 GiB Standard SSD, pinned Ubuntu
  `Canonical:ubuntu-24_04-lts:server:24.04.202609040` and Neo4j 5.26.30.
  Exact 100,000 vertices / 250,000 relationships, 18 ID indexes and read-only
  database. This is the smaller screenshot fixture, not full P1 scale.
- Network: isolated VNet, two NSGs, private NIC, source subnet 10.76.1.0/24,
  empty runner subnet 10.76.2.0/24 with Storage service endpoint, NAT gateway
  and outbound-only static IP. Bolt TLS to 10.76.1.4:7687 from runner subnet
  only; no public VM IP, public Browser, SSH ingress, peering or VPN.
- No precreated runner, transfer Storage Account, PostgreSQL target, target
  subnet, Automation, identities or role assignments. Those migration
  resources require the extension's separate approvals.
- Source-only native shutdown: **October 3, 2026 12:42 JST**
  (`2026-10-03T03:42:00Z`), within 24 hours of the request.
  No automatic deletion. Retained disk/NAT/IP charges continue after shutdown.
  Later extension-created resources are not covered by the source schedule.
- New 16-character ASCII-alphanumeric password and fresh TLS/SSH material
  in owner-only Git-ignored local files; never print credentials or use Keychain.
- Same paid footprint as the approved demo. No numerical demo budget ceiling
  was specified. Current compute rate is USD 0.124/hour (USD 2.976/24h);
  disk, NAT, IP and traffic are additional. This is not an all-in quote or cap.
- Recipe: reuse reviewed standalone Bicep, deterministic fixture and bootstrap
  from `production-simulation/work/demo-start-20261001-2145/`; use Azure CLI.
  New artifacts: `production-simulation/work/demo-start-20261002-1242/`.
  Do not modify existing demo records, extension state or unrelated work.

## Read-only preparation evidence and policy constraints

- Current subscription/tenant match the previously approved context and are
  Enabled. No `rg-agefreighter*` groups currently remain.
- D2s_v5 is unrestricted in zones 1/2/3; pinned image is available, x64/V2.
- Quota CLI: regional cores 0/101, DSv5 cores 0/100, VMs 0/25000,
  VNets 0/1000, Standard IPv4 IPs 0/1000, NAT gateways 0/500.
- Current public Linux compute retail was rechecked on October 2.
- Visible subscription policy assignments cover Defender SQL, data protection
  and open-source databases. Inherited controls may additionally apply.
  ARM validation and exact create-only what-if are mandatory.
  No `SecurityControl:Ignore` tag, exemption or policy relaxation is included.

## Execution checklist

- [x] Review prior demo configuration and current Azure state
- [x] Finalize same scope, price estimate and fresh 24-hour lifetime
- [x] Explicit repeat request for previously approved plan; no expanded scope
- [x] Prepare scoped artifacts
- [x] Validate
  - [x] Bicep compilation and lint
  - [x] Actual ARM template validation
  - [x] Exact create-only what-if preview
  - [x] Authentication, SKU/image and quota
  - [x] Policy acceptance without exemptions
  - [x] Static role review: no identities or role assignments needed
- [x] Deploy and verify source data, access and shutdown

## Prepared artifact evidence

- Reused the reviewed templates and bootstrap without adding resources; changed
  only new group identity, deadline and native schedule. Source fixture and
  bootstrap/guest verification code are unchanged from the prior demo.
- Generated the deterministic fixture locally and verified all endpoints and
  properties. Root SHA-256 remains
  `d0a1e58f368eb6462171028766d603556b1d0183b7e70c1f622fda8aea0dc44d`.
- Fresh CA chain and IP SAN 10.76.1.4 verified. CA SHA-256:
  `7f2298bee0f4f03df77c038419da70ed70a9b297b0ebdba672c0dffb9f9a7065`.
- Password is 16 ASCII letters/digits; new credentials and CA differ from the
  previous environment. Local files are 0600 and directory 0700, Git-ignored.
  No credential value printed; no Keychain or Azure resources changed.
- Python parsing and bootstrap/guest shell syntax checks passed.
  Actual ARM validation and exact create-only scope proof also passed.

## Section 7: Validation Proof - October 2 colleague demo

Completed under azure-validate at `2026-10-02T03:46:23.447254Z`.

- `az bicep build --file production-simulation/work/demo-start-20261002-1242/main-sub.bicep`
  passed without errors.
- `az deployment sub validate --subscription 67c417f3-5a13-446c-afb9-40cd87f2fdb7
  --location japaneast --name af-demo-start-20261002-1242 --template-file
  production-simulation/work/demo-start-20261002-1242/main-sub.json --parameters
  @production-simulation/work/demo-start-20261002-1242/parameters.private.json`
  returned `Succeeded`, error null.
- `az deployment sub what-if` with the same input Bicep/parameters and
  `--result-format ResourceIdOnly --no-pretty-print` returned `Succeeded`.
  Exact set comparison proved 10 Creates exclusively in the new group and no
  Modify/Delete; implicit OS disk and inline subnets will be checked live.
- Exact normalized comparisons confirm the only template differences are
  new RG, deadline and native schedule. Fixture/bootstrap/verifier are
  byte-identical to the prior working environment. No policy exemption,
  identity, role grant, transfer Storage Account or target was introduced.
- Current auth, image/SKU and quota passed. ARM accepted the scoped resources
  without policy/tag relaxation.
- `validation-proof.json` retains timestamp plus template/parameter SHA-256;
  `validation-result.json` and `what-if.json` retain actual results.

## Deployment result - October 2 colleague demo

- Submitted `af-demo-start-20261002-1242` once. Subscription and nested
  `neo4j-source-only` deployments succeeded at `2026-10-02T03:50:33Z`.
- Independent authenticated TLS verification completed at
  `2026-10-02T03:52:09.951854Z`: exact 100,000 unique vertices and 250,000
  unique relationships, all nine label/type counts, 18 ONLINE ID indexes,
  read-only Neo4j 5.26.30, digest-pinned container, required Bolt TLS and no
  Browser endpoint. Container running without OOM or restarts.
- Exact ten-resource live inventory includes one private D2s_v5 VM, 64 GiB
  Standard SSD and the expected networking/extension/shutdown resources.
  No VM public IP, VNet peering, identity, new scoped role grant, runner,
  Storage Account, target server/subnet, Automation or policy exemption.
  Runner subnet is empty/nondelegated with NAT and Storage service endpoint.
- Native source shutdown is Enabled at UTC 0342, next
  **October 3, 2026 12:42 JST**. No auto-delete, startup or lifetime extension.
  Later extension resources and retained disk/NAT/IP costs are not stopped
  by this source-only schedule.
- Connection inputs are in
  `production-simulation/work/demo-start-20261002-1242/connection-guide.txt`.
  `credentials.env` contains the new 16-character ASCII-alphanumeric password;
  `source-ca.pem` is the new source CA. Files remain owner-only/Git-ignored.
  Start a new Guided Migration using this RG, not an old workflow record.
- `verification-summary.json`, `source-live-verification.txt`, sanitized ARM
  snapshots and deployment/validation proof retain the evidence. Verification
  ran from the source guest, not from a precreated migration runner.
- Existing groups, prior artifacts, extension installation/state and unrelated
  screenshot-documentation/skills work were not changed.

---

# Release CI rebuild - October 1, 2026 23:28 JST

**Status:** Completed - published and temporary resources removed

## Request and boundaries

The user requested rebuilding the Azure resources needed for release 2.4.1.
The previous CI runner registration is offline; its former resource group and
Cosmos DB account are absent. On October 1 at 23:37 JST the user approved this
plan with an increased USD 50 budget. The two-hour VM limit, same subscription
and Japan East placement, GitHub release, and removal of only the new dedicated
resource group/runner registration after success are approved.

Marketplace publication remains a manual user action. Do not publish there.
Do not modify the current Neo4j demo resources or reuse them as release CI.
Do not weaken the required release gates or inherit expired cost approvals,
policy exemptions, credentials or obsolete endpoint addresses.

## Proposed deployment

- Classification: temporary release-validation environment; synthetic fixtures only.
- Subscription: `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`).
- Region: Japan East, zone 1 for the single VM.
- New dedicated resource group: `rg-agefreighter-release-241-20261001`.
- Recipe: existing Bicep Cosmos modules plus a scoped runner/network wrapper,
  deployed with Azure CLI. Do not reuse stale azd environment IP addresses.
- Runner: one `Standard_D4s_v5`, x64, 4 vCPU / 16 GiB, 128 GiB Standard SSD LRS
  OS disk. Ubuntu image
  `Canonical:ubuntu-24_04-lts:server:24.04.202609040` is available as Gen2 x64.
  Docker hosts the workflow's already-pinned AGE and PostgreSQL test services.
- Network: isolated VNet/subnet, NSG denying unsolicited inbound traffic, one
  NAT gateway/static outbound IP and one NIC. No VM public IP, inbound SSH/RDP,
  peering, VPN, Bastion, or connection to the screenshot demo network.
- Cosmos: one single-region serverless account; database `agefreighter`;
  containers `vertices` and `edges`, both partitioned by `/partitionKey`.
  Synthetic fixture creation/deletion is confined to these new test containers.
- Access: TLS 1.2 minimum, local/key authentication disabled, system identity
  for the Cosmos account, enforced Network Security Perimeter. Permit only the
  new runner's actual static outbound IPv4 /32; no inherited desktop-IP rule.
- Identity: reuse existing enabled `agefreighter-github-cosmos` service
  principal (`f10b1f54-776b-4203-ba62-281905697d36`). Recreate only Cosmos
  Built-in Data Contributor at the new account scope; no subscription-wide
  role or new tenant application/federated credential.
- GitHub: retain the `cosmos-integration` protected environment and its existing
  OIDC subject `repo:rioriost/agefreighter:environment:cosmos-integration`.
  Register a new runner with the required `agefreighter-azure` label, using
  short-lived registration credentials through protected transport. Update
  only the environment's Cosmos endpoint/fixture variables. Do not replace
  unrelated runners or change environment approval/tag policies.
- Use the ordinary required release workflow. No bypass of live Cosmos,
  signing/notarization, package, checksum or provenance gates.

## Cost and lifecycle proposed for confirmation

- Approved incremental release budget: **USD 50**, including compute, temporary
  storage/network, requests and a reserve. This is an operational ceiling, not
  an Azure-enforced billing cap; do not silently increase it.
- Proposed VM runtime: **maximum 2 hours after creation**. Start no new test
  cycle near the deadline. Configure native VM shutdown and an exact-resource
  stop guard; no Azure Automation account. Closing VS Code is not shutdown.
- Public retail prices checked October 1: Linux D4s_v5 USD 0.248/hour
  (USD 0.496 for two hours), E10 128 GiB LRS disk USD 9.60/month plus disk I/O,
  Standard public IPv4 USD 0.005/hour, Cosmos serverless USD 0.285/million RUs.
  Taxes, contract discounts, Cosmos storage, NAT/bandwidth and perimeter charges
  are not included in those component figures. No verified all-in quote yet:
  NAT/NSP retail queries did not return a numerical price; retain a reserve and
  recheck cost admission before deploying.
- Proposed cleanup, requiring explicit approval of this plan: after release
  assets and retained logs are verified, remove only the newly created runner
  registration and `rg-agefreighter-release-241-20261001`. This removes its
  synthetic Cosmos fixtures and VM disk. It never deletes the current demo,
  the old offline registration, existing Entra identity or other groups.
- If validation/release fails, stop the new VM at the deadline, preserve
  diagnostic evidence, and ask before retrying or extending the lifetime.
  Retained disks, Cosmos storage, NAT and public IP continue to incur charges
  until their approved cleanup; VM deallocation alone does not stop them.

## Read-only evidence and policy constraints

- Previous `rg-agefreighter-cosmos-dev` returned `ResourceGroupNotFound`.
  The subscription has no Cosmos accounts and no old release runner VM.
  GitHub runner ID 21 remains offline and idle.
- The existing release service principal is enabled. Its federation still
  matches GitHub's issuer, the protected environment subject and
  `api://AzureADTokenExchange`.
- `az quota list` / `az quota usage list`: DSv5 6/100 vCPU and regional 6/101.
  Adding 4 vCPU fits both. SKU discovery reports no subscription restrictions
  and zones 1, 2 and 3. This is not a capacity reservation.
- The pinned Ubuntu image remains available. Additional network-resource
  limits and all ARM templates must pass validation after approval.
- Current subscription-visible assignments cover Defender SQL, data protection
  and open-source relational databases. The previous deployment also proved an
  inherited Cosmos public-network modify policy that is not shown in this
  listing. Preserve its supported NSP-controlled design, never an exemption.
- Build the account with networking Disabled, associate the enforced perimeter,
  then set SecuredByPerimeter. Verify the final live state; do not infer success
  from template properties or a completed deployment alone.
- Marketplace upload candidate remains local
  `extensions/vscode/dist/agefreighter-2.4.1.vsix` (616808 bytes), SHA-256
  `09b448a43dc1b4c07c519e5f60ffeed2474f153812e071d47302aa534f5ac919`.
  GitHub main is `e0ca70795b715ef645fd5a8ec1c1c979445a8c9a`. Annotated tag
  `v2.4.1` now points to that exact dry-run-qualified commit; its normal release
  workflow is run `36880917495`. GitHub publication completed at
  `2026-10-01T15:08:42Z`.

## Execution checklist

- [x] Read-only discovery and prior-art review
- [x] Proposed architecture, component prices, cost reserve and lifetime plan
- [x] User confirmation (USD 50; October 1, 2026 23:37 JST)
- [x] Infrastructure preparation
- [x] Azure validation
- [x] Deployment and independent readiness verification
- [x] Release publication and artifact verification
- [x] Approved resource cleanup and independent absence verification

### Prepared artifact and absolute deadline

- Operational IaC/bootstrap/parameters are isolated under ignored
  `production-simulation/work/release-241-20261001/`, mode 0700. SSH key and
  parameters are private; no secret is committed or printed.
- The wrapper reuses the existing Cosmos modules and creates only the approved
  new group. Its sole perimeter ingress is derived from the new outbound IP.
- Bicep compilation and shell parsing passed. The installed Bicep lacks NSP
  2025-07-01 local types (BCP081); ARM validation is required, as in the prior
  working NSP deployment. A literal nonsecret administrator-name warning is
  informational, not a password authentication setting.
- Absolute deadline: **2026-10-01T16:38:00Z** (October 2 01:38 JST), conservatively
  set before deployment. Native daily shutdown is 16:38 UTC. The attached local
  exact-VM stop guard will also request deallocation at that deadline.
- Network capacity: 1/1000 VNets, 1/1000 public IPs, 1/500 NAT gateways.
  Microsoft.DocumentDB is registered and lists Japan East.
- Deployment `af-release-241-20261001` succeeded. New runner ID 22,
  `agefreighter-release-241-20261001`, is online. Cosmos account
  `af7q2ct64uxi7dw` uses endpoint
  `https://af7q2ct64uxi7dw.documents.azure.com:443/`; sole perimeter ingress
  is the new NAT address `20.222.89.18/32`.
- Independent live infrastructure verification passed at
  `2026-10-01T14:52:23.311385Z`, including enforced perimeter, scoped SQL role,
  container partition keys, private VM networking and native shutdown.
  Evidence: `infra-verification.json` in the operational artifact directory.
- The first dry-run Azure job failed before integration tests because the
  fresh Ubuntu runner lacked `make`. Installed `build-essential`, `git`,
  `unzip` and `zip` through the exact-VM managed command `af-release-build-tools`;
  verified Make, GCC and Git as the runner user. Updated the retained bootstrap
  and readiness scripts to include these prerequisites; no ARM redeployment.
  Only failed jobs in run `36878496781` were retried. Budget, deadline and
  release gates remain unchanged.
- Retained the original Cosmos environment endpoint for conditional restoration
  after cleanup. Existing runner ID 21, Entra identity and demo remain untouched.
- Full dry-run `36878496781`, attempt 2, succeeded. The Azure job actually ran
  PostgreSQL 19 property-graph regression and live Cosmos integration; neither
  was skipped. Full logs and exact-commit/job assertions are retained locally.
  This does not claim a new P1-scale qualification.

### Section 7: Validation Proof - release CI

- [x] Bicep compilation: `az bicep build` produced `main.json`; no errors.
- [x] Shell build verification: `bash -n bootstrap.sh` passed. The unchanged
  release source already passed PR #30 engine, extension-host and package CI.
- [x] ARM template validation: `az deployment sub validate` returned
  `Succeeded`, error null.
- [x] What-if: `az deployment sub what-if --result-format FullResourcePayloads`
  returned `Succeeded`, exactly 17 Create entries, zero Modify/Delete.
  Programmatic checks bound every identity to the approved new group.
  The implicit OS disk and inline subnet are also declared in the VM/VNet.
- [x] Authentication: current enabled subscription and retained enabled OIDC
  service principal/federation match the approved context.
- [x] Azure Policy validation: ARM accepted the compiled resources. The only
  what-if diagnostic is the expected repeated-account warning for the
  Disabled -> NSP association -> SecuredByPerimeter sequence.
- [x] Static roles: one Cosmos SQL Built-in Data Contributor at the exact new
  account, for the existing CI principal. Required for synthetic fixture
  seed/query/delete. No management-plane elevation or desktop data access.
  The Cosmos system identity is for NSP participation, not cross-service data
  access, so it receives no unrelated role.
- The runner archive version 2.337.0 and SHA-256
  `70920811a4f8ad4328818682bca5c6469c1c942fab52448868071d0063816613`
  match the official GitHub release metadata and are enforced by bootstrap.
- Approved USD 50 reserve is retained; the footprint is one 2-hour VM and one
  serverless synthetic fixture account. No larger SKU, throughput reservation,
  extra VM, automated retry loop or budget extension is permitted.

### Section 8: Publication and scoped cleanup

- Stable GitHub release:
  `https://github.com/rioriost/agefreighter/releases/tag/v2.4.1`
  (release ID `401086249`). All 19 jobs in tag run `36880917495` succeeded.
  Its live Azure job ran on the new runner ID 22.
- All 16 public assets were downloaded and verified. The signed provenance
  certificate is bound to this repository, release workflow, exact source and
  signer commit `e0ca70795b715ef645fd5a8ec1c1c979445a8c9a`, and `refs/tags/v2.4.1`;
  self-hosted attestors were rejected. All 15 signed subject digests match.
  The bundle itself matches the GitHub release asset digest.
- All six archive/VSIX checksums and six SPDX documents passed. The published
  VSIX manifest and JavaScript match the qualified source/local bundle, including
  the retained runner 2.4.0 pin. Public VSIX SHA-256:
  `125c7e8064c4c8b17f545c4c5ebacfd1c3136b85a174061b7ba08e7624c7fcb2`.
  Its ZIP hash differs from the earlier local package; its executable bundle
  is byte-identical. Marketplace was not published by this task.
- The Homebrew tap Formula matches the published Formula byte-for-byte.
  Windows unsigned-binary disclosure remains in the public release body.
- Release logs, asset copies, provenance and verification proof are retained
  under the ignored operational artifact directory.
- Cleanup rechecked the exact new group's tags, all 13 visible resource IDs,
  absence of locks, and idle runner identity. Removed only runner ID 22 and
  restored the original Cosmos environment endpoint after verifying that no one
  had changed our temporary value.
- Submitted one deletion of `rg-agefreighter-release-241-20261001` at
  `2026-10-01T15:11:20.260980Z`; no replay. The VM deletion succeeded at
  `15:11:59Z`. Cosmos/network cleanup completed asynchronously.
- Independent cleanup verification passed at `2026-10-01T15:28:38.597350Z`:
  group absent, no remaining subscription resource IDs within its scope,
  runner 22 absent, old runner 21 retained, and original Cosmos endpoint restored.
  A separate final read again confirmed absence. The stop guard then exited
  with `completed-after-verified-cleanup`. Temporary SSH key files were removed.
  Neither the USD 50 authorization nor the two-hour VM limit was extended.
  These lifecycle records are not a final Azure billing statement.
- Read-only checks confirmed the existing Entra principal remains enabled.
  The earlier screenshot group `rg-agefreighter-demo-20261001-2145-start` is
  now absent: its Azure activity log records a separate deletion starting at
  `2026-10-01T14:37:31.9759756Z`, before this release cleanup. This task did not
  issue a delete or other mutation for that group and did not recreate it.
  The log records timing, not attribution to a person.

---

# Demo source rebuild - October 1, 2026 21:45 JST

**Status:** Deployed and Verified

## Request and approved scope

The user requested another demo Neo4j environment on October 1 at 21:45 JST.
Repeat the previously approved source-only architecture and paid footprint:
100,000 vertices, 250,000 relationships, private D2s_v5 in Japan East zone 1,
fresh 16-character ASCII-alphanumeric password and CA files, and a 24-hour
native source-VM shutdown schedule. No Azure Automation or automatic deletion.
No runner VM, transfer Storage Account or target database is precreated.
Use the previously confirmed subscription; recheck live context and capacity.
No policy exemption or SecurityControl tag is inherited.

## Proposed deployment

- Resource group: `rg-agefreighter-demo-20261001-2145-start`.
- Deployment: `af-demo-start-20261001-2145`.
- Operational artifacts: `production-simulation/work/demo-start-20261001-2145/`.
- Source shutdown: October 2, 2026 21:45 JST (`2026-10-02T12:45:00Z`).
- Recipe: existing reviewed Bicep with Azure CLI, new resource group only.
- Existing resources will be inspected, not changed or deleted.
- Compute baseline: USD 0.124/hour; disk, NAT, public IP and traffic extra.
  No numerical total budget was specified. Shutdown does not remove resources
  or stop retained disk/network charges.

## Execution checklist

- [x] Reconfirm context, existing demo scope, SKU, quota and approved footprint.
- [x] Prepare fresh private artifacts and verify fixture/TLS locally.
- [x] Compile, validate and inspect exact create-only what-if.
  - [x] Bicep compilation.
  - [x] Actual ARM template validation.
  - [x] Exact create-only what-if preview.
  - [x] Azure authentication, current SKU/image and quota.
  - [x] Policy acceptance without exemptions or tag relaxation.
  - [x] Static role review: no identities/role assignments required.
- [x] Submit once; reconcile the named deployment without replay.
- [x] Verify live data, private/source-only scope and shutdown; deliver inputs.

## Preparation decisions and evidence

- Repeat deployment authorized by the current request, using the same previously
  approved source-only plan, subscription and region; no new cost/security scope.
- Subscription `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`), tenant
  `16b3c013-d300-468d-ac64-7eda0820b6d3`, Enabled; Japan East zone 1.
- No `rg-agefreighter-demo-*` resource groups remain. We did not delete them.
- D2s_v5 unrestricted in zones 1/2/3. Pinned Ubuntu image
  `Canonical:ubuntu-24_04-lts:server:24.04.202609040` available, x64/V2.
- CLI quota and usage: regional cores 0/101, DSv5 cores 0/100, VMs 0/25000;
  VNets 0/1000, Standard IPv4 public IPs 0/1000, NAT Gateways 0/500.
- Live Linux pay-as-you-go compute remains USD 0.124/hour (USD 2.976/24h),
  excluding disk/NAT/IP/traffic.
- Reuse reviewed October 1 21:01 templates and deterministic fixture/bootstrap.
  Only group, cutoff metadata, native schedule and fresh protected credentials/
  certificates differ. Existing deployment artifacts are not overwritten.
- Neo4j 5.26.30 image is digest-pinned; database read-only after strict import,
  18 ID indexes, required Bolt TLS and no Browser endpoint. Private IP
  10.76.1.4, source subnet 10.76.1.0/24; empty runner subnet 10.76.2.0/24
  with Storage endpoint and NAT egress. VM has no public IP or inbound SSH.
- Fresh private files prepared successfully; deterministic endpoint/property
  verification matches root
  `d0a1e58f368eb6462171028766d603556b1d0183b7e70c1f622fda8aea0dc44d`.
  Shell/Python syntax and CA chain/IP SAN verified. Fresh CA SHA256:
  `cbf14a7005ecc75a11ed57fab389b134205c46f3662632b32a663be9234b636e`.
  New 16-character ASCII-alphanumeric password; files 0600/directory 0700,
  Git-ignored, no credential value emitted and no Keychain used.

## 7. Validation Proof - October 1, 21:45 request

Completed under azure-validate at 2026-10-01T12:51:06Z.

- `az bicep build --file production-simulation/work/demo-start-20261001-2145/main-sub.bicep`
  passed; only the available-newer-Bicep advisory was emitted.
- `az deployment sub validate --subscription 67c417f3-5a13-446c-afb9-40cd87f2fdb7
  --location japaneast --name af-demo-start-20261001-2145 --template-file
  production-simulation/work/demo-start-20261001-2145/main-sub.bicep --parameters
  @production-simulation/work/demo-start-20261001-2145/parameters.private.json`
  returned Succeeded, error null.
- The same inputs with `az deployment sub what-if --result-format ResourceIdOnly
  --no-pretty-print` returned Succeeded. Exact resource-ID set comparison proved
  ten Creates in the new group, zero Modify/Delete. The implicit managed OS disk
  will additionally be checked in the live inventory.
- Existing policy assignments were inspected. Validation accepted the template
  without a policy exemption, role grant or SecurityControl tag.
- Static review confirms no identities, role assignments, Storage Account,
  PostgreSQL target or Automation. Secure bootstrap enters protectedSettings
  only; it is not printed or included in the readable deployment result.
- Proof retained in `validation-result.json`, `what-if.json` and
  `validation-proof.json` in the current operational artifact folder.

## Deployment result - October 1, 21:45 request

- One submission of `af-demo-start-20261001-2145`; subscription and nested
  `neo4j-source-only` deployments succeeded at 2026-10-01T12:55:42Z.
- Independent authenticated TLS verification completed at
  2026-10-01T12:56:46Z: exact 100,000 vertices / 250,000 relationships,
  matching unique IDs and all label/type counts, 18 ONLINE indexes,
  Neo4j 5.26.30 pinned digest, read-only database, required Bolt TLS and
  disabled Browser. Container running, no OOM or restarts.
- Exact ten-resource live inventory includes the implicit OS disk. One
  private D2s_v5 source VM in zone 1, 64 GiB Standard SSD, Trusted Launch
  and key-only SSH; no public VM IP. Runner subnet remains empty and
  nondelegated with explicit NAT and Storage service endpoint.
- No runner, transfer storage, target database, delegated target subnet,
  Automation, managed identity, RG/child-scoped role grant or policy exception.
- Enabled native source-only shutdown: UTC 1245, next October 2 at 21:45 JST.
  Later extension-created resources are not covered; retained disk/NAT/IP
  charges continue after source shutdown.
- Fresh credentials and CA remain owner-only/Git-ignored in
  `production-simulation/work/demo-start-20261001-2145/`; full input guide is
  `connection-guide.txt`. Do not reuse the old environment's password/CA.
- `verification-summary.json`, `source-live-verification.txt` and sanitized
  ARM snapshots retain the evidence. Verification was from the source guest,
  not a runner-to-source migration test; no runner has been created.
- No existing resource, extension installation or operator workflow was changed.

---

# AGEFreighter screenshot source-only environment: October 1, 21:01 JST

**Status:** Deployed and Verified

The repeat request authorizes rebuilding the previously approved source-only
demo with the same subscription, region, data size, paid resource footprint
and 24-hour lifetime. Preserve every previous environment and workflow.

## Repeat scope and approval

- New isolated RG `rg-agefreighter-demo-20261001-2101-start`.
- Subscription `67c417f3-5a13-446c-afb9-40cd87f2fdb7`, Japan East, zone 1.
- Private Standard_D2s_v5 Neo4j source, 64 GiB Standard SSD, pinned Neo4j
  5.26.30; 100,000 vertices / 250,000 relationships, TLS and read-only.
- Source/runner subnets, VNet, NAT and outbound public IP only.
  No runner VM, transfer storage, target DB, Automation or policy exemptions.
- New 16-character ASCII-alphanumeric password and fresh TLS/SSH material
  in Git-ignored owner-only files. Never print secrets or use Keychain.
- Native source-VM shutdown by October 2, 2026 21:01 JST / 12:01 UTC.
  No deletion; retained disk/NAT/IP charges and later-created resources remain.
- No numerical budget ceiling was specified previously. Keep the same paid
  footprint; report old resources still present without changing them.
- Recipe: reuse reviewed standalone Bicep and deterministic bootstrap.
  Artifacts: `production-simulation/work/demo-start-20261001-2101/`.
- The previous user-applied `SecurityControl:Ignore` tag is not inherited:
  no tag or policy relaxation is authorized for this new group.

## Steps

- [x] Inspect current Azure context, old/new groups, quota, SKU and image.
- [x] Generate fresh artifacts; verify fixture, secret shape and certificates.
- [x] Compile, ARM-validate and prove exact create-only scope with what-if.
  - [x] Bicep compilation.
  - [x] Actual ARM template validation.
  - [x] Exact create-only what-if preview.
  - [x] Azure authentication, current SKU/image and quota.
  - [x] Policy acceptance without exemptions or tag relaxation.
  - [x] Static role review: no identities/role assignments required.
- [x] Submit once; reconcile the named deployment without replay.
- [x] Verify live data, source-only scope, TLS/read-only mode and shutdown.

## Preparation evidence (October 1)

Subscription/tenant match the approved prior context. No previous demo groups
remain and the new group is absent. Japan East regional vCPU quota is 0/101;
DSv5 is 0/100; VM count 0/25000. D2s_v5 is unrestricted in zone 1 and the
pinned Ubuntu 24.04.202609040 image remains available. Network usage is VNet
0/1000, Standard IPv4 public IP 0/1000 and NAT 0/500.
Visible policy assignments were inspected; no policy/tag change is introduced.
Current D2s_v5 Linux compute retail remains USD 0.124/hour (USD 2.976/24h);
disk, NAT, IP and traffic are additional, not a hard spending ceiling.

The existing Bicep/fixture/bootstrap is reused, changing only group/deadline
and generating fresh secrets and certificates. Local fixture generation and
endpoint/property verification preserved root SHA-256
`d0a1e58f368eb6462171028766d603556b1d0183b7e70c1f622fda8aea0dc44d`.
Python AST and bootstrap/verification shell syntax passed. Certificate chain
and IP SAN 10.76.1.4 passed; fresh CA SHA-256
`b4c1c41123e141d9a3825dd78b3cc21903b09bf52eacf934efceb10d29f10400`.
Password shape and owner-only permissions passed without emitting the value.
Artifacts and secrets are Git-ignored, folder 0700 and files 0600.
Use deployment name `af-demo-start-20261001-2101` with the generated
`main-sub.bicep` and `parameters.private.json`. No new external Bicep module,
managed identity, role assignment or additional service is introduced.

## 7. Validation Proof (October 1)

Completed 2026-10-01T12:05:21Z under azure-validate.

- `az bicep build --file production-simulation/work/demo-start-20261001-2101/main-sub.bicep`
  passed, with only a newer-Bicep-version advisory.
- `az deployment sub validate --subscription 67c417f3-5a13-446c-afb9-40cd87f2fdb7
  --location japaneast --name af-demo-start-20261001-2101 --template-file
  production-simulation/work/demo-start-20261001-2101/main-sub.bicep --parameters
  @production-simulation/work/demo-start-20261001-2101/parameters.private.json`
  returned Succeeded, error null.
- Same inputs with `az deployment sub what-if --result-format ResourceIdOnly
  --no-pretty-print` returned Succeeded; exact resource-ID set comparison proved
  ten Creates confined to the new group, no Modify/Delete.
- Generated templates have no managed identity, role assignment,
  SecurityControl tag, storage account, PostgreSQL or Automation.
  Secret payload remains a secure parameter / protected extension setting.
- Safe `validation-result.json` and `what-if.json` persist in the ignored folder.
  App fixture, Python AST, shell and certificate checks passed in preparation.

## Deployment result (October 1)

Subscription deployment `af-demo-start-20261001-2101` and nested
`neo4j-source-only` both succeeded; only one create submission was made.
Final deployment timestamp: 2026-10-01T12:09:26Z.
Independent source verification completed at 2026-10-01T12:10:19Z.

- Exactly 100,000 nodes / 250,000 relationships and matching unique `id`
  counts; all nine label/type counts match the deterministic fixture.
- Neo4j 5.26.30 pinned image, 18 ONLINE ID indexes, read-only database,
  authenticated certificate-verified Bolt TLS; TLS required, Browser disabled.
- Container running, no OOM or restarts, 5 GiB limit; only Bolt port published.
- Source VM D2s_v5, zone 1, 64 GiB Standard SSD, Trusted Launch and key-only
  SSH configuration; private IP 10.76.1.4, no public NIC address.
- Exact source-only ten-resource inventory, including the implicit managed
  OS disk. Empty/nondelegated runner subnet with Storage service endpoint.
  No target subnet, runner VM, transfer storage, target DB or Automation.
- No managed identity, RG/child-scoped role assignment or SecurityControl tag.
  Existing subscription/inherited permissions were not changed.
- Native source shutdown is Enabled, UTC 1201, targeting only `neo4j-source`;
  next shutdown October 2 at 21:01 JST. Disk/NAT/IP remain billable afterward.
- One read-only live verification invocation; its retained result was reused.
  An earlier VM snapshot still showed Updating during bootstrap. A GET refresh
  after completion confirmed Succeeded/running; no bootstrap or command replay.
- Safe snapshots and `verification-summary.json` persist in
  `production-simulation/work/demo-start-20261001-2101/`.
  Fresh credentials/CA and `connection-guide.txt` are available in that folder.
  No installed-extension, retained workflow or product-source changes were made.

---

# Previous: Recreate approved transfer storage: September 29, 20:53 JST

**Status:** Deployed and Verified

User deleted the approved transfer account after public-network access failed,
added a SecurityControl:Ignore resource-group tag themselves, and explicitly
requests recreation of `af719bab06b08645aaaeb7d7`.

- Inspect the exact original approved deployment and current resource group.
- Recreate only the named account and required original private containers /
  account-scoped user role, preserving the extension's ownership contract.
- Public-network HTTPS access is intended, not anonymous blob access.
  Keep anonymous access and shared-key authentication disabled.
- Do not add/change policy exemptions or SecurityControl tags, or mutate
  existing source/runner/target resources and retained extension records.
- Validate the scoped template before deployment, then verify ARM settings,
  account-scoped RBAC and authenticated public-endpoint data-plane access.
- Same existing demo subscription/region; confirm exact scope before creation.
  No restore of deleted blob contents or automatic shutdown is implied.

## Approved recovery scope

Existing RG: `rg-agefreighter-demo-20260929-1955-start`, Japan East,
subscription `67c417f3-5a13-446c-afb9-40cd87f2fdb7`. The user-added group tag
is present; this operation will not change it or create any policy exemption.
The account is absent, globally nameAvailable=true; no residual account roles.

Recipe: ARM JSON through Azure CLI, reusing the exact exported template from
the user's approved deployment `af719bab06b08645aaaeb7d7-transfer`.
`az deployment group show` did not return an inline template; the supported
`az deployment group export` returned the original parameterless template.
Use a distinct recovery deployment `af719bab06b08645aaaeb7d7-recreate-2053`
to preserve the original deployment evidence.

Exactly three original resource definitions:
- Standard_LRS / StorageV2 / Hot account, same name/region/ownership tags,
  HTTPS-only, TLS1_2, publicNetworkAccess Enabled, defaultAction Allow,
  bypass None, anonymous Blob and Shared Key disabled.
- Private container `af-719bab06-b086-45aa-aeb7-d71cd56d21e9`, same workflow
  metadata, publicAccess None.
- Original role ID `2953b573-ea43-4497-9d08-9f29125cabfd`: Storage Blob Data
  Contributor at this account only, original User principal
  `af888774-9bdc-4d32-a7cf-f9cfaa8c93c7`, matching the signed-in operator.

No broader roles, account keys, restored blob contents, automatic deletion,
live workflow editing or existing VM/network mutations. New Standard LRS
storage/transactions retain their normal charges. Artifacts under
`production-simulation/work/demo-start-20260929-1955/storage-recreate-2053/`.

## 7. Validation Proof (storage recreation)

Completed 2026-09-29T11:56:03Z under azure-validate.
- [x] Azure CLI installed/authenticated; account and original user role matched.
- [x] Original ARM JSON parses, has no parameters and exactly three resources.
- [x] `az deployment group validate --subscription 67c417f3-5a13-446c-afb9-40cd87f2fdb7
  --resource-group rg-agefreighter-demo-20260929-1955-start --name
  af719bab06b08645aaaeb7d7-recreate-2053 --template-file
  production-simulation/work/demo-start-20260929-1955/storage-recreate-2053/original-template.json
  --mode Incremental` returned Succeeded, error null.
- [x] Same inputs with `az deployment group what-if --result-format ResourceIdOnly
  --no-pretty-print` returned exactly the original account/container/role IDs as
  Create; every existing resource was Ignore. No Modify/Delete.
- [x] Actual-template policy validation passed without adding exemptions/tags.
- [x] Static role scope and data role verified; original principal equals current user.
- Bicep compilation / Docker build: not applicable, unchanged exported ARM JSON.

## Recovery result

Recovery deployment completed Succeeded, error null, one submission.
Verified at 2026-09-29T11:58:30Z:
- Exact requested StorageV2 / Standard_LRS account exists in the original group
  with the original workflow/ownership tags.
- Public-network access Enabled, firewall default Allow, bypass None,
  HTTPS-only / TLS1_2, anonymous Blob and Shared Key disabled.
- Original private workflow container and account-scoped Blob Data Contributor
  assignment (same role UUID and original signed-in user) recreated.
- `az storage blob list --account-name af719bab06b08645aaaeb7d7 --container-name
  af-719bab06-b086-45aa-aeb7-d71cd56d21e9 --auth-mode login --num-results 1`
  succeeded over the public HTTPS endpoint from this desktop, zero entries.
- Endpoint: https://af719bab06b08645aaaeb7d7.blob.core.windows.net/
- No deleted blob content restored, no write probe or runner command executed,
  no original deployment/retained workflow or group-tag changes.
- Original deployment evidence preserved; verification-summary.json and live
  snapshots saved under storage-recreate-2053. Later policy changes may affect
  access; these are current verified settings, not a policy-exemption guarantee.

---

# Previous: AGEFreighter screenshot source-only environment: September 29, 19:55 JST

**Status:** Deployed and Verified

The user requests another clean screenshot environment. This repeat request
authorizes the same previously approved source-only architecture, subscription,
region, data size, cost-bearing footprint and 24-hour lifetime.

## Repeat scope

- New group `rg-agefreighter-demo-20260929-1955-start`.
- Subscription `67c417f3-5a13-446c-afb9-40cd87f2fdb7`
  (`MCAPS-Hybrid-REQ-51508-2023-rifujita`), Japan East, zone 1.
- One D2s_v5 private source VM, 64 GiB Standard SSD, pinned Neo4j 5.26.30;
  deterministic 100,000 vertices / 250,000 relationships, TLS and read-only.
- Same isolated VNet, NAT, outbound IP and source/runner subnets as before.
  Runner subnet remains empty/nondelegated; target subnet remains uncreated.
- No assessment/migration VM, Storage Account, Flexible Server, Automation,
  managed identity, role assignments or policy exceptions.
- Fresh 16-character ASCII-alphanumeric password, SSH key and TLS CA, stored
  in Git-ignored owner-only files, not Keychain.
- Native source VM shutdown by September 30, 2026 19:55 JST / 10:55 UTC.
  No automatic deletion or startup. Disk/NAT/IP and later extension resources
  are not stopped by the source VM shutdown.
- No numeric budget ceiling was previously specified; retain the same paid
  footprint and report any previous environment still present, without
  deleting or changing it.
- Recipe: standalone Bicep, reusing reviewed September 29 fixture/bootstrap.
  New artifacts: `production-simulation/work/demo-start-20260929-1955/`.

## Steps

- [x] Inspect account, existing groups, quota, SKU and pinned image.
- [x] Prepare fresh isolated artifacts and local fixture/TLS/secret checks.
- [x] Compile, ARM-validate and inspect create-only what-if.
  - [x] Bicep compilation.
  - [x] ARM template validation.
  - [x] Create-only what-if preview.
  - [x] Azure CLI authentication and current region/SKU/image/quota.
  - [x] Azure policy acceptance of actual template.
  - [x] Static role review: no managed identity or role assignment required.
- [x] Deploy once; reconcile the retained deployment rather than resubmit.
- [x] Verify live source data, private scope, shutdown and persistent handoff.

## Preparation evidence (September 29, evening)

Current subscription and tenant match the approved context. No previous demo
groups remain; the new group is absent. Compute quota is regional 0/101 vCPUs
and DSv5 0/100. D2s_v5 has no restrictions and supports Japan East zone 1.
Pinned Ubuntu 24.04.202609040 is available. Network quotas: VNet 0/1000,
Standard IPv4 public IP 0/1000, NAT 0/500. Visible policy assignments reviewed;
no exemption or network-policy relaxation is introduced.
Current Linux D2s_v5 retail price remains USD 0.124/hour, USD 2.976/24h for
VM compute only. Disk, NAT, public IP and traffic are additional.
The complete deterministic fixture passed local vertex/edge/endpoint/property
verification. Fresh CA/server certificate verified for 10.76.1.4.
Fresh password has exactly 16 ASCII alphanumeric characters, mode 0600 in an
ignored mode-0700 directory; its value was not emitted. Bootstrap AST and shell
syntax, including the read-only verification script, passed.

## 7. Validation Proof (September 29, evening)

Completed 2026-09-29T10:58:46Z under azure-validate.

- `az bicep build --file production-simulation/work/demo-start-20260929-1955/main-sub.bicep`
  passed with only a newer-version advisory.
- `az deployment sub validate --subscription 67c417f3-5a13-446c-afb9-40cd87f2fdb7
  --location japaneast --name af-demo-start-20260929-1955 --template-file
  production-simulation/work/demo-start-20260929-1955/main-sub.bicep --parameters
  @production-simulation/work/demo-start-20260929-1955/parameters.private.json`
  returned Succeeded, error null.
- Same parameters with `az deployment sub what-if --result-format ResourceIdOnly
  --no-pretty-print` returned Succeeded. Exact resource-ID set comparison proved
  ten expected Create changes confined to the new group. No Modify/Delete,
  transfer storage, PostgreSQL, Automation or role assignments.
- Safe validation-result.json and what-if.json retained in the ignored folder.
- Auth, current quota/SKU/image, local fixture/certificate/secret shape and
  permissions, template policy acceptance and static role review passed.
- Prior subscription/region/scope approval is reaffirmed by this repeat request.
  No existing resources are modified, removed, or given new access.

## Deployment result (September 29, evening)

Deployment `af-demo-start-20260929-1955` completed Succeeded, error null, after
one submission. Final independent verification: 2026-09-29T11:04:06Z.
The source is Neo4j 5.26.30 with exactly 100,000 vertices / unique vertex IDs
and 250,000 relationships / unique relationship IDs, all nine label/type
counts, 18 ONLINE indexes and read-only access. Authenticated TLS succeeded
with the fresh CA; local/guest CA hashes match. Container running, zero
restarts/OOM; approved fixture root SHA256 unchanged.

Live inventory matches the exact source-only footprint: one running D2s_v5,
zone 1, private IP 10.76.1.4, no public VM IP or managed identity, 64 GiB
StandardSSD_LRS. Runner subnet remains empty/nondelegated with a Storage
endpoint. Only source/runner subnets exist, and only runner-to-Bolt ingress
is allowed. No Storage Account, Flexible Server, runner VM or Automation.
Subscription role listing filtered to the group and descendants returned no
role assignments. No policy exception or access broadening was applied.
There is no runner yet, so source TLS and NSG checks do not claim end-to-end
runner connectivity.

Native shutdown is Enabled at 1055 UTC, next September 30 19:55 JST. It does
not delete resources, stop retained disk/NAT/IP charges, or cover future
extension-created resources.

Persistent handoff is in `production-simulation/work/demo-start-20260929-1955/`:
fresh owner-only credentials.env, source-ca.pem, connection-guide.txt,
protected deployment artifacts, live snapshots and verification-summary.json.
No Keychain, installed-extension change or retained-workflow mutation.

---

# Previous: AGEFreighter screenshot source-only environment: September 29

**Status:** Deployed and Verified

User requested another build after deleting the previous resource group.
Reuse the previously approved source-only scope, subscription, size and
24-hour lifetime. No existing resource deletion or workflow changes.

## Approved repeat scope

- Subscription `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`); Japan East, zone 1.
- New group `rg-agefreighter-demo-20260929-start`.
- One private D2s_v5 VM / 64 GiB Standard SSD, Neo4j 5.26.30,
  deterministic 100,000 vertices / 250,000 relationships.
- Existing recipe: standalone Bicep and protected Custom Script bootstrap,
  reusing the reviewed fixture/bootstrap from September 27.
- VNet 10.76.0.0/16, source 10.76.1.4, empty non-delegated runner subnet
  10.76.2.0/24 with Storage endpoint, reserved uncreated target 10.76.3.0/24.
- No assessment/migration VM, Storage Account, Flexible Server, Automation,
  managed identity, RBAC assignments or policy exceptions.
- Fresh 16-character ASCII-alphanumeric password and fresh CA, saved in
  ignored owner-only files; no Keychain.
- Source native shutdown by September 30, 2026 16:11 JST / 07:11 UTC,
  within 24 hours of the repeat request. No automatic deletion.
- Same cost-bearing footprint as before; no numeric budget ceiling was
  previously specified. Retained disk/NAT/IP and future extension-created
  resources are not stopped by this source-only shutdown.

## Preparation and validation

- [x] Verify current account, previous-group state, quotas, SKU and image.
- [x] Generate isolated artifacts under `production-simulation/work/demo-start-20260929/`.
- [x] Compile and validate Bicep; verify exact create-only what-if.
  - [x] Bicep compilation.
  - [x] ARM template validation.
  - [x] Exact create-only what-if preview.
  - [x] Azure CLI authentication.
  - [x] Azure policy acceptance of the actual template.
  - [x] Static role review: no managed identity or role assignment required.
- [x] Deploy once and verify live TLS, cardinalities, IDs, indexes and read-only mode.
- [x] Verify source-only inventory and shutdown; persist connection guide.

## Preparation evidence (September 29)

`az account show` confirms the previously approved subscription/tenant.
The old September 27 group is still Deleting; leave it untouched. The new group
does not exist. `az quota list` and `az vm list-usage` confirm 0/101 regional
vCPUs and 0/100 DSv5 vCPUs. `az vm list-skus` confirms D2s_v5 in zone 1 with
no restrictions. Pinned Ubuntu 24.04.202609040 remains available.
Network usage: VNet 0/1000, Standard IPv4 public IP 1/1000, NAT 0/500.
Visible policy assignments inspected; no exceptions or access broadening.
Current Linux compute retail is USD 0.124/hour, USD 2.976/24h; disk, NAT, IP
and traffic are extra, as before. No hard spending cap is claimed.
The complete fixture passed local cardinality/endpoint/property verification.
Fresh server certificate verified against the fresh CA for 10.76.1.4.
Password is exactly 16 ASCII alphanumeric characters, mode 0600, Git-ignored;
its value was not emitted. Bootstrap syntax/AST validation passed.
These preparation checks preceded the single deployment submission.

## 7. Validation Proof (September 29)

Completed 2026-09-29T07:15:10Z under azure-validate:

- `az bicep build --file production-simulation/work/demo-start-20260929/main-sub.bicep`
  passed; only a newer-version advisory, no errors.
- `az deployment sub validate --subscription 67c417f3-5a13-446c-afb9-40cd87f2fdb7
  --location japaneast --name af-demo-start-20260929 --template-file
  production-simulation/work/demo-start-20260929/main-sub.bicep --parameters
  @production-simulation/work/demo-start-20260929/parameters.private.json`
  returned Succeeded, error null. Safe result retained as validation-result.json.
- Same arguments with `az deployment sub what-if --result-format ResourceIdOnly
  --no-pretty-print` returned Succeeded and exactly ten Create changes, all
  inside the new group. No Modify/Delete, Storage Account, PostgreSQL,
  Automation or role assignments. Saved as what-if.json.
- Auth, region/SKU/image/quota, local fixture/certificate/password checks
  and template policy validation passed. No policy exception introduced.
- Static role review passed: private standalone Neo4j does not use managed
  identities or Azure data-plane operations; none are provisioned.
- User's repeated same-scope build request authorizes deployment.

## Deployment result (September 29)

Subscription deployment `af-demo-start-20260929` completed Succeeded, error null.
One submission only; no redeployment or previous-resource mutation.
Final verification completed at 2026-09-29T07:21:31Z.

Independent authenticated TLS guest queries confirmed pinned Neo4j 5.26.30,
100,000 vertices / unique vertex IDs, 250,000 relationships / unique edge IDs,
all nine label/type counts, 18 ONLINE indexes and read-only access. The source
container is running with zero restarts and no OOM. Its CA SHA256 matches the
fresh local source-ca.pem. Fixture root SHA256 matches the approved fixture.
This is source TLS verification, not an end-to-end test from a runner that
does not yet exist.

Live resource inventory exactly matches the approved source-only footprint.
VM is running D2s_v5, zone 1, private 10.76.1.4, no public IP or identity,
64 GiB StandardSSD_LRS disk. Runner subnet is empty/non-delegated and has the
Storage endpoint; only source/runner subnets exist. Source ingress allows
Bolt only from runner and denies other ingress. No transfer Storage Account,
Flexible Server, migration/assessment VM or Automation.

Live role verification: `az role assignment list --all` filtered to the new
group and descendants returned no assignments. No identity was provisioned.
An initial CLI attempt combining --all and --scope was rejected locally;
the corrected read-only query succeeded. A local disk-property assertion
was corrected to the actual CLI key diskSizeGB, then all assertions passed.
Neither correction resubmitted or changed Azure resources.

Native shutdown is Enabled, UTC 0711, targeting neo4j-source; next occurrence
September 30 16:11 JST. No startup, deletion or Automation. Disk/NAT/IP charges
continue after shutdown, as do resources later created by the extension.
Old September 27 group was subsequently confirmed absent.

Persistent handoff: `production-simulation/work/demo-start-20260929/` contains
fresh mode-0600 credentials.env and private artifacts, source-ca.pem,
connection-guide.txt, safe deployment/what-if results, live snapshots and
verification-summary.json. Directory mode 0700; secrets Git-ignored.
No Keychain use, extension install, retained-workflow mutation or migration.

---

# Previous: AGEFreighter screenshot source-only environment: September 27

**Status:** Deployed and Verified

Requested September 27, 2026: prepare another Neo4j demo source using the
previous size, budget and 24-hour lifetime. Reuse the last approved source-only
architecture, not the original P1-sized proposal.

## Current request

- 100,000 vertices and 250,000 relationships, pinned Neo4j 5.26.30.
- One Standard_D2s_v5 source VM with 64 GiB Standard SSD in Japan East.
- Dedicated clean resource group; do not delete or mutate previous workflows.
- Private source, empty runner subnet and reserved uncreated target subnet.
- No assessment/migration VM, Storage Account or Flexible Server.
- 16-character ASCII-alphanumeric password in an ignored mode-0600 file;
  no Keychain.
- Native source VM shutdown within 24 hours, no Automation and no deletion.
- Confirm retained budget/context, inspect existing resources and current
  capacity/prices, reuse reviewed Bicep/bootstrap, validate, deploy, then verify.

## Azure context and budget

Confirmed reuse by the September 27 request ("same size, budget and deadline"):
`MCAPS-Hybrid-REQ-51508-2023-rifujita`
(`67c417f3-5a13-446c-afb9-40cd87f2fdb7`), Japan East, zone 1.
The September 26 source-only plan contained no numeric budget ceiling.
Preserve its exact cost-bearing footprint: one D2s_v5, one 64 GiB Standard SSD,
one NAT gateway and one outbound Standard public IP. No paid service upgrades.
An estimate is not a hard spending cap. Retail API returned HTTP 429 for the
disk/NAT price refresh; no total estimate or unverified ceiling is asserted.
Current Japan East Linux D2s_v5 retail price is USD 0.124/hour,
USD 2.976 for 24 hours of VM compute alone. Disk, NAT, IP and traffic are extra.
Deadline: September 28, 2026 11:42 JST / 02:42 UTC, within 24 hours of this request.
Native daily VM shutdown does not delete the disk/NAT/public IP or stop later
extension-created resources. No Azure Automation or automatic deletion.

New group: `rg-agefreighter-demo-20260927-start` (verified absent).
Prior demo groups are absent; no deletion was requested or performed.
Reuse `10.76.0.0/16` without peering, with private source `10.76.1.4`.
Preserve the previously approved demo runner-subnet Storage service endpoint;
do not create a Storage Account or change any account firewall/policy/RBAC.
Generate fresh credentials and CA under ignored
`production-simulation/work/demo-start-20260927/`.
Recipe: standalone Bicep, reusing the reviewed September 26 bootstrap and fixture.

## Validation and deployment

- [x] Review current Azure state and previous budget.
- [x] Prepare scoped artifacts and record shutdown deadline.
- [x] Validate quota, image, IaC and create-only what-if.
- [x] Deploy source-only resources.
- [x] Verify TLS, exact counts, indexes, credential permissions and shutdown.

## Preparation evidence

2026-09-27: subscription confirmed through `az account show`; new group absent.
`az quota list` is available; `az vm list-usage` reports regional 0/101 vCPUs
and DSv5 0/100. D2s_v5 has no restrictions and includes Japan East zone 1.
Pinned Ubuntu `24.04.202609040` is available. Network usage is VNet 0/1000,
Standard IPv4 public IP 0/1000 and NAT Gateway 0/500.
Visible subscription policy assignments were inspected; no exception is used.
Full local fixture generation/verification passed for 100k/250k, including
endpoints and properties. Fresh CA/server certificate verification for IP
10.76.1.4 passed. Password shape and mode 0600 verified without emitting it.
Python AST and generated bootstrap shell syntax passed.
## Validation Proof (September 27)

- Bicep compilation: `az bicep build --file
  production-simulation/work/demo-start-20260927/main-sub.bicep` passed.
- ARM template validation: `az deployment sub validate --subscription
  67c417f3-5a13-446c-afb9-40cd87f2fdb7 --location japaneast --name
  af-demo-start-20260927 --template-file .../main-sub.bicep --parameters
  @.../parameters.private.json` returned Succeeded, error null.
- What-if: the same subscription/name/template/parameters with `az deployment
  sub what-if --result-format ResourceIdOnly --no-pretty-print` returned
  Succeeded and exactly ten Create changes, all within the new group.
  No Modify/Delete, Storage Account, Flexible Server, Automation or role
  assignment. Proof saved in the ignored artifact directory `what-if.json`.
- Authentication, region/SKU, pinned image and current quotas passed.
- Static role review: no role assignments or managed identity in template.
- Policy validation: ARM validation/what-if accepted the actual template;
  visible policy assignments were reviewed; no exemption/bypass tags.
- Bootstrap and fixture were reused only after full local verification.
- Execution is authorized by the user's repeated same-scope deployment request.

## Deployment result (September 27)

Subscription deployment `af-demo-start-20260927` completed Succeeded with no
error. Exactly one VM is running: `neo4j-source`, D2s_v5, zone 1, private IP
10.76.1.4, no public IP or managed identity. No Storage Account, Flexible Server,
Automation or group-scoped role assignment exists.

Independent post-deployment read-only guest queries over authenticated TLS
confirmed Neo4j 5.26.30; 100,000 vertices and unique vertex IDs; 250,000
relationships and unique relationship IDs; all nine label/type counts; 18
ONLINE indexes; database read-only; container running, no OOM and zero restarts.
The local response parser initially expected separate stdout/stderr records;
Azure returned the merged documented markers. The retained response was parsed
and verified without repeating the guest command.
Guest/local CA SHA256:
`4dbae572c42ea01bbc5c7e03c0b6295bba3a047df1cee4191f052664c8be5091`.
Fixture root SHA256 matches the previous deterministic 100k/250k fixture:
`d0a1e58f368eb6462171028766d603556b1d0183b7e70c1f622fda8aea0dc44d`.

Runner subnet remains empty and non-delegated, with Microsoft.Storage endpoint
active. Live source NSG allows only runner CIDR to private Bolt/TLS; the future
10.76.3.0/24 target subnet is not created. No end-to-end runner connection is
claimed before an extension-created runner exists.
Native VM shutdown is enabled at 02:42 UTC daily, next September 28 11:42 JST.
Connection guide, newly generated CA, owner-only 16-character alphanumeric
credentials and non-secret verification evidence are in the new ignored folder.

---

# Previous: AGEFreighter 2.4.0 screenshot source-only environment

**Status:** Deployed and Verified

Approved September 26, 2026: use subscription
`67c417f3-5a13-446c-afb9-40cd87f2fdb7`, Japan East zone 1.
Create a new dedicated group `rg-agefreighter-demo-20260926-start`.
The superseded group is being deleted externally; do not operate on it.

## Current scope

- One private Neo4j 5.26.30 source VM, Standard_D2s_v5, 64 GiB Standard SSD.
- Synthetic supply-chain fixture: 100,000 vertices, 250,000 relationships,
  nine labels and nine relationship types. Stable integer key property: `id`.
- Private VNet `10.76.0.0/16`, source subnet `10.76.1.0/24`, empty
  non-delegated runner subnet `10.76.2.0/24`. Reserve `10.76.3.0/24` for
  the future extension-created target; do not create that subnet.
- Source Bolt/TLS accessible only from runner subnet; no public VM IP or SSH.
  NAT Gateway and outbound-only public IP provide package/runner egress.
- No migration/assessment VM, Storage Account, Flexible Server, Automation,
  managed identity or RBAC assignment.
- Generate a 16-character alphanumeric Neo4j password, save in an ignored
  owner-only local file. Use ARM secure parameters/protected extension settings.
  No Keychain use and no password in logs, repository or chat.
- Native VM auto-shutdown: 09:18 UTC daily; next September 27, 2026,
  18:18 JST. Stopped disks and NAT retain charges. No automatic deletion.
- Formal extension 2.4.0 creates its own runner, storage and target later.
  Its target is create-only and generated target credentials use SecretStorage;
  this task does not change released extension behavior.

## Recipe and artifacts

Standalone Bicep and protected Custom Script bootstrap, stored in ignored
`production-simulation/work/demo-start-20260926/`.
Preserve the historical Cosmos plan below; do not deploy its resources.

## Validation

- [x] Confirm subscription and location with user.
- [x] Verify DSv5 quota: 0/100 used; regional vCPUs: 0/101 used.
- [x] Verify D2s_v5 available in Japan East zone 1 without restrictions.
- [x] Resolve Ubuntu 24.04 image `24.04.202609040`.
- [x] Inspect current policy assignments; no policy exception requested.
- [x] Compile Bicep and validate fixture/bootstrap.
- [x] ARM validation and create-only what-if.
- [x] Deploy and verify authenticated TLS, exact counts, read-only source,
      all 18 indexes, empty runner subnet and absence of excluded resources.

## Validation Proof

2026-09-26 approximately 09:47 UTC: `az account show`, `az quota list`,
`az vm list-usage`, `az vm list-skus`, `az vm image show`, and
`az policy assignment list` succeeded. Actual template validation pending.
Local full 100,000/250,000 fixture verification and Python/shell syntax checks
passed. Password length/character class and mode 0600 verified without emitting
the value. Source CA and server IP SAN verification passed.
New group does not exist. Network capacity: VNet 2/1000, public IP 2/1000,
NAT Gateway 0/500. No role assignments occur in the template.
2026-09-26: `az bicep build --file .../main-sub.bicep` passed;
`az deployment sub validate --name af-demo-start-20260926` returned
Succeeded with no error. `az deployment sub what-if --result-format
ResourceIdOnly` returned exactly ten Create changes, all scoped to the new
approved group. No update/deletion, Storage Account, Flexible Server,
Automation or role assignment. Preview saved to the private artifact folder.

## Current deployment result

Subscription deployment `af-demo-start-20260926` and nested deployment
`neo4j-source-only` succeeded. Independent post-deployment guest queries
confirmed 100,000 vertices, 250,000 relationships and read-only access over
verified TLS. Bootstrap also confirmed unique integer IDs, all nine label/type
counts and 18 ONLINE indexes. Neo4j 5.26.30 is running without OOM/restarts.
Local and guest CA SHA-256 match. VM has no public IP or managed identity.

Live inventory contains exactly one VM and no Storage Account, Flexible Server
or Automation. Runner subnet has zero attached NICs and no delegation.
No group-scoped role assignments were created. The enabled native source
shutdown schedule is 09:18 UTC daily. Connection instructions, public CA,
owner-only `credentials.env` and evidence are in
`production-simulation/work/demo-start-20260926/`.

---

# Historical: agefreighter 2.x Cosmos DB Integration Deployment Plan

**Status:** Deployed and Verified

**Approved:** The user approved this plan and authorized Azure deployment.

## Scope and Classification

- **Mode:** MODIFY an existing Go CLI and test infrastructure in place.
- **Classification:** Development/integration-test environment.
- **Scale:** Small, disposable fixture workload.
- **Budget:** Cost-optimized; serverless request billing and minimal retained data.
- **Compliance:** No production or customer data. Keep resources in one confirmed region.
- **Out of scope:** Hosting agefreighter itself in Azure, Change Feed, multi-region
  writes, production availability, and key-based authentication.

## Proposed Azure Context

- **Subscription:** `MCAPS-Hybrid-REQ-51508-2023-rifujita`
  (`67c417f3-5a13-446c-afb9-40cd87f2fdb7`)
- **Tenant:** `16b3c013-d300-468d-ac64-7eda0820b6d3`
- **Location:** `japaneast`
- **Developer principal:** `af888774-9bdc-4d32-a7cf-f9cfaa8c93c7`
- **Developer IPv4:** `59.138.207.107`
- **Basis:** The user confirmed the current Azure CLI account, explicit `azd`
  defaults, subscription, and location.

Subscription policy assignments include inherited MCAPSGov audit, deny, and
deploy/modify initiatives plus Azure Security Baseline. No Cosmos-specific deny
was identified in the initial assignment review; validation and deployment
preview remain authoritative for effective policy. The subscription currently
contains zero `Microsoft.DocumentDB/databaseAccounts` resources, including zero
in Japan East. Cosmos DB does not expose the normal quota API, so the account
count and deployment preview are the capacity checks for this environment.

## Deployment Recipe

- **Recipe:** Azure Developer CLI with Bicep.
- **Rationale:** Azure-only, infrastructure-only test environment with no
  existing IaC. `azd provision` provides explicit environment state and Bicep
  provides reviewable subscription/resource-group deployment.
- **Application hosting:** None. The Go CLI runs locally and connects to Azure
  Cosmos DB and the local Apple Container AGE target.

## Azure Architecture

Create one dedicated `rg-agefreighter-<environment>` resource group containing:

1. One Azure Cosmos DB for NoSQL account.
   - Serverless capacity.
   - Session consistency.
   - One write region in Japan East.
   - Local/key authentication disabled.
   - System-assigned managed identity for Network Security Perimeter support.
   - TLS-only endpoint secured by the perimeter.
2. One database: `agefreighter`.
3. Two fixture containers:
   - `vertices`, partition key `/partitionKey`.
   - `edges`, partition key `/partitionKey`.
4. One Cosmos DB native data-plane role assignment.
   - Built-in Data Contributor.
   - Scope limited to the test account.
   - Principal is the confirmed signed-in developer object ID.
5. One enforced Network Security Perimeter and profile.
   - The Cosmos DB account is associated with the profile.
   - One inbound `/32` rule permits only the confirmed developer IPv4 address.
   - The account uses `SecuredByPerimeter` after the association exists.

No Key Vault is required because the deployment emits only the non-secret
account endpoint and resource names. No account keys or connection strings are
read or emitted.

## Planned Artifacts

- `azure.yaml`: infrastructure-only azd project.
- `infra/main.bicep`: subscription-scope resource group entry point.
- `infra/main.parameters.json`: azd environment substitution.
- `infra/modules/cosmos.bicep`: account, database, containers, and data-plane
  RBAC.
- `infra/modules/network-perimeter.bicep`: enforced perimeter, profile,
  developer ingress rule, and Cosmos association.
- `scripts/azure/README.md`: provision, seed/test, perimeter update, and
  destructive cleanup procedure.
- `internal/source/cosmos/`: source adapter and iterator.
- Cosmos configuration fixture and live integration test.

## Connector Design

### SDK and authentication

- Use the latest compatible stable
  `github.com/Azure/azure-sdk-for-go/sdk/data/azcosmos`.
- Use `github.com/Azure/azure-sdk-for-go/sdk/azidentity` and
  `DefaultAzureCredential`.
- Reuse one Cosmos client and database client per iterator.
- Accept only HTTPS account endpoints and the existing `default-azure`
  credential mode.

### Query and mapping

- Execute configured SQL queries with SDK query parameters; extend the Cosmos
  mapping schema with strictly decoded named JSON parameter values.
- Preserve configuration order and complete all vertex mappings before edges.
- Use the SDK cross-partition query pager with bounded page retention. Do not
  fetch all results or retain prior pages.
- Decode documents with `json.Decoder.UseNumber`, preserve exact signed
  64-bit integers, and fail explicitly on integer overflow or unsupported JSON
  values.
- Resolve configured fields using documented JSON Pointer paths, including
  nested properties.
- Canonically encode mapped properties for the AGE fast path without retaining
  the full source document after emitting a record.

### Resume and consistency

- A versioned opaque resume token binds:
  - complete ordered mapping fingerprint,
  - mapping index and kind,
  - continuation token used to open the current page,
  - record index within that page.
- Resume reopens the page from its starting continuation and skips only records
  already committed. It never advances to the next page after a mid-page
  checkpoint.
- The source remains bounded under replay.
- Cosmos query paging is not a transactional snapshot. The static plan,
  documentation, and job diagnostics state that source mutations can change
  resumed results.

### Reliability and telemetry

- Rely on the Azure SDK retry policy for transient failures and HTTP 429
  responses.
- Bound request concurrency to configured source capacity; preserve
  vertices-before-edges ordering.
- Record cumulative request charge, page count, retry/throttle observations,
  and the latest continuation diagnostic through a source telemetry interface.
- Never log access tokens, authorization headers, account keys, full
  continuation tokens, or source documents.
- Cancellation must interrupt credential acquisition, page reads, and record
  emission promptly.

## Application Integration

- Refactor the app source factory so CSV and Cosmos iterators share the existing
  bounded pipeline and AGE sink.
- Generalize configured label discovery and source rejection/telemetry handling
  without changing CSV behavior.
- Support Cosmos sources for `create` and atomic `replace`.
- Preserve job configuration fingerprints, transactional AGE batches, durable
  checkpoints, and existing failure/resume semantics.

## Test Plan

### Normal CI

- Fake/injected Cosmos page client and credential factory.
- Multi-page and cross-partition result order.
- Mid-page and mapping-boundary resume.
- Nested JSON Pointer mapping and all supported JSON value kinds.
- Exact integer limits and overflow rejection.
- Parameter propagation.
- 429/retry diagnostics, cancellation, and no secret/token logging.
- Bounded-memory scaling with generated pages.
- CSV regression coverage.

### Live Azure

- Seed several logical partitions in both containers using Entra ID.
- Query multiple pages across partitions.
- Load vertices and edges into local Apache AGE.
- Verify counts and graph identities through AGE/Cypher.
- Terminate after a committed batch and resume from the durable Cosmos token.
- Exercise both `create` and `replace`.

The merged statement coverage gate remains at least 90%.

## Security

- Entra ID only; `disableLocalAuth: true`.
- Least-privilege Cosmos native RBAC at account scope.
- Enforced Network Security Perimeter with a single developer IPv4 `/32`
  inbound rule.
- No secrets in files, azd outputs, logs, test failures, or git history.
- Bicep contains no hard-coded subscription, tenant, resource-group, or
  principal IDs; these are azd environment parameters.
- Inspect Azure Policy before generation and adjust tags/network controls if
  required.

## Deployment and Verification Workflow

1. Confirm the proposed subscription and Japan East.
2. Inspect Azure Policy and Cosmos account limits.
3. Resolve current signed-in developer object ID and public IPv4.
4. Implement the connector and normal-CI tests.
5. Generate azd/Bicep artifacts and documentation.
6. Set the plan status to `Ready for Validation`.
7. Run the mandatory `azure-validate` workflow.
8. Run `azd provision --preview`.
9. Deploy through the mandatory `azure-deploy` workflow.
10. Seed fixtures and run live Cosmos-to-AGE integration tests.
11. Run full repository quality gates and independent review.
12. Commit and push two rollback points:
    - `feat: add Cosmos DB source connector`
    - `infra: add Cosmos integration environment`

## Validation Checklist

- [x] All validation checks pass
  - [x] AZD installation
  - [x] `azure.yaml` schema validation
  - [x] azd environment setup
  - [x] Azure authentication
  - [x] approved subscription and location
  - [x] provision preview
  - [x] Go build
  - [x] package validation
  - [x] Azure Policy validation
  - [x] Bicep compilation
  - [x] static Cosmos DB role verification
  - [x] Network Security Perimeter validation

## Initial Validation Proof

- `azd version`: 1.31.2 stable.
- `azure.yaml`: passed the stable Azure Developer CLI schema validator.
- `azd auth login --check-status`: authenticated as the approved developer.
- `azd env get-values`: confirmed `cosmos-dev`, subscription
  `67c417f3-5a13-446c-afb9-40cd87f2fdb7`, `japaneast`, the approved principal,
  and the approved IPv4.
- `az bicep build --file infra/main.bicep`: compiled without errors.
- `go build ./...`: completed without errors.
- `azd package --no-prompt`: completed successfully.
- `azd provision --preview --no-prompt`: completed successfully and proposed
  only creation of `rg-agefreighter-cosmos-dev` and its Cosmos DB account.
- `Microsoft.DocumentDB`: provider is registered and reports Japan East as
  supported for database accounts.
- Azure Policy: the Azure MCP policy operation returned 403 because its
  credential context differed from the authenticated CLI. The required
  fallback `az policy assignment list --disable-scope-strict-match` succeeded
  against the approved subscription. Its three effective assignments cover SQL
  Server, data-protection, and open-source relational database Defender
  provisioning. A management-group Policy hidden from that listing was later
  observed in the account activity log and invalidated the original network
  design.
- Static RBAC review: the approved local developer principal receives Cosmos DB
  Built-in Data Contributor (`00000000-0000-0000-0000-000000000002`) at the
  account scope through a native Cosmos SQL role assignment. This is the
  least-privilege data-plane role needed to seed, query, and delete integration
  fixtures.
- Aspire checks, Docker context checks, and service image packaging are not
  applicable because this is an infrastructure-only azd project with no Aspire
  AppHost or deployable service.

The initial deployment completed, but the inherited
`CosmosDB_PublicNetwork_Modify` Policy changed `publicNetworkAccess` to
`Disabled`. The activity log identifies the management-group assignment
`MCAPSGovDeployPolicies` and the definition display name
`SFI - Disable public network access on Cosmos DB accounts (excluding NSP
configured resources)`. The live test could not seed fixtures. The
policy-compliant Network Security Perimeter design above therefore requires a
fresh validation pass before redeployment.

## Section 7: Validation Proof

Validation completed at `2026-08-26T03:05:37Z`.

- `azd auth login --check-status` and `azd env get-values`: confirmed the
  approved interactive user, subscription, Japan East location, developer
  principal, and developer IPv4.
- `az bicep build --file infra/main.bicep`: compiled successfully. The installed
  Bicep 0.40.2 lacks local type metadata for the stable 2025-07-01 NSP API and
  emits BCP081 warnings; Azure Resource Manager validation below accepted all
  NSP resource schemas and properties.
- `go build ./...`: completed without errors.
- `azd package --no-prompt`: completed successfully.
- `azd provision --preview --no-state --no-prompt`: completed successfully and
  proposed the intended Cosmos identity and `SecuredByPerimeter` changes.
- `az deployment sub what-if`: passed ARM validation and proposed exactly one
  perimeter, one profile, one `/32` inbound rule, one enforced Cosmos
  association, and the expected Cosmos account/data resources. The single
  multiple-deployment diagnostic is intentional: the first account deployment
  creates a Policy-compliant disabled account, and the second switches it to
  `SecuredByPerimeter` only after the association exists.
- `Microsoft.Network`: provider is registered and reports Japan East support
  for Network Security Perimeter.
- Azure Policy: the account activity log identified the inherited
  `MCAPSGovDeployPolicies` modify assignment. The revised infrastructure uses
  the assignment's explicit NSP-configured-resource exclusion rather than
  attempting to bypass or override Policy.
- Static RBAC review: the approved developer retains Cosmos DB Built-in Data
  Contributor at account scope. The account also receives a system-assigned
  identity required for NSP participation; no management-plane role is granted
  to that identity.
- Static NSP review: the association is `Enforced`, its only inbound access
  rule is `59.138.207.107/32`, and the Cosmos account's final public access mode
  is `SecuredByPerimeter`.
- Aspire, Docker context, and application service packaging checks remain not
  applicable to this infrastructure-only azd project.

## Deployment Verification

Deployment and live verification completed at `2026-08-26T03:35:12Z`.

- `azd provision --no-state --no-prompt`: deployed the policy-compliant
  two-phase Cosmos account configuration and Network Security Perimeter.
- `azd deploy --no-prompt`: completed successfully; this infrastructure-only
  project has no hosted application services.
- Azure Portal:
  <https://portal.azure.com/#@/resource/subscriptions/67c417f3-5a13-446c-afb9-40cd87f2fdb7/resourceGroups/rg-agefreighter-cosmos-dev/overview>
- Cosmos endpoint:
  <https://afv7nal73jathdc.documents.azure.com:443/>
- Cosmos account verification:
  - Provisioning state `Succeeded`.
  - Capacity `EnableServerless`.
  - Local authentication disabled.
  - TLS 1.2 minimum.
  - System-assigned identity enabled.
  - Public network access `SecuredByPerimeter`.
- Live role verification:
  - Principal `af888774-9bdc-4d32-a7cf-f9cfaa8c93c7`.
  - Cosmos DB Built-in Data Contributor
    (`00000000-0000-0000-0000-000000000002`).
  - Scope is the exact Cosmos DB account.
- Network Security Perimeter verification:
  - Perimeter, profile, access rule, and association provisioning succeeded.
  - Association access mode is `Enforced`.
  - The associated private-link resource is the exact Cosmos DB account.
  - The only inbound address prefix is `59.138.207.107/32`.
- Apple Container AGE/PostgreSQL/Neo4j smoke checks passed.
- `TestCosmosLiveIntegration` passed against the deployed account and local AGE
  target. It exercised multi-partition fixture seeding, committed-batch resume,
  create verification, atomic replacement, backup cleanup, graph counts, and
  exact fixture deletion.
- Fixture cleanup is registered before writes, covers ambiguous write outcomes,
  treats only 404 as an already-clean result, and surfaces other deletion
  failures. Replacement cleanup covers active, shadow, and backup graph names
  whenever a job ID exists.
- `make check-full` passed after the final cleanup changes: formatting, vet,
  vulnerability scan, unit tests, race tests, and 90.1% aggregate statement
  coverage.
- Independent final review reported no remaining significant issues.
- Azure resources remain deployed. No destructive cleanup command was run.

## Rollback and Cleanup

- Code and infrastructure are isolated in separate commits.
- `azd down`/resource-group deletion is destructive and is not executed without
  separate explicit approval.
- The integration account remains deployed unless cleanup is approved.
- The cleanup procedure targets only the azd environment's exact resource
  group; no broad subscription cleanup is permitted.

## Preparation Results

- Connector implementation and normal-CI tests completed and pushed in
  `f73564b` (`feat: add Cosmos DB source connector`).
- Stable SDK versions are pinned to `azcosmos` v1.5.0 and `azidentity` v1.14.0.
- Full repository vet, vulnerability, unit, race, and 90% coverage gates pass;
  merged statement coverage is 90.1%.
- Independent connector review completed; its CSV quarantine regression finding
  was fixed before the rollback commit.
- `azure.yaml`, subscription-scope Bicep, account/database/container/RBAC
  resources, Network Security Perimeter resources, operations documentation,
  and the live Cosmos-to-AGE integration test are generated.
- azd environment `cosmos-dev` is configured with the approved subscription,
  Japan East location, developer principal, and developer IPv4 address.
- Azure deployment and live Cosmos-to-AGE verification completed successfully.
  The account is secured by the enforced perimeter and the approved `/32`
  inbound rule.

## Official References

- Go SDK:
  <https://learn.microsoft.com/azure/cosmos-db/nosql/sdk-go>
- Query pagination:
  <https://learn.microsoft.com/azure/cosmos-db/nosql/query/pagination>
- Cosmos DB data-plane RBAC:
  <https://learn.microsoft.com/azure/cosmos-db/how-to-connect-role-based-access-control>
- Cosmos DB Network Security Perimeter:
  <https://learn.microsoft.com/azure/cosmos-db/how-to-configure-nsp>
- Network Security Perimeter Bicep:
  <https://learn.microsoft.com/azure/templates/microsoft.network/2025-07-01/networksecurityperimeters>
- Azure SDK `DefaultAzureCredential`:
  <https://learn.microsoft.com/azure/developer/go/sdk/authentication/authentication-overview>
