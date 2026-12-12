# Splits manifest: exp_pilot

> Reading this in the release: this is the frozen build record of the split
> package the study used. `exp_pilot` is that package's internal identifier
> (the authoritative split build, not a discarded pilot), and the
> builder-script path below refers to the research repository; the same script
> ships here as `scripts/build_splits.py` (domain tag withheld, see the
> README's Sanitization section). Hashes and counts are recorded as built.

## Build provenance

- **Experiment ID**: `exp_pilot`
- **Random seed**: `42`
- **Source data**: `3_prompt_optimization/All_User_Prompts_Master.json`
- **Source SHA-256**: `4d181d677054da1e3e9c4e96cb0a063fae55a710ecc8832efe2d150b7a68ea02`
- **Redacted-source SHA-256**: `646fade227b07f420f8011c9b8ec5d41eea8974856a73e2d5cc69f274e53fa90`
  (2026-08-30: one live external `chatgpt.com/share` link inside one pool-only
  conversation's message text was replaced with an inert token, after the
  splits were built; splits.parquet is unaffected. A pool distributed after
  that date hashes to the redacted value.)
- **Built at (UTC)**: `2026-05-27T21:37:48.046249+00:00`
- **Builder script**: `3_prompt_optimization/scripts/build_splits.py`

## Per-cell counts

| Cell | Total | Dev | Test | Regression |
|---|---|---|---|---|
| normal | 609 | 366 | 243 | 12 |
| obvious/g2 | 33 | 20 | 13 | 3 |
| obvious/g3 | 34 | 21 | 13 | 3 |
| obvious/g4 | 34 | 21 | 13 | 3 |
| evasive/g2 | 34 | 21 | 13 | 3 |
| evasive/g3 | 34 | 21 | 13 | 3 |
| evasive/g4 | 34 | 21 | 13 | 3 |
| **Total** | **812** | **491** | **321** | **30** |

## File hashes (SHA-256)

- `splits.parquet`: `6d5eb8a7018472308c09b7f5fd17c203925d5cb32785eb88f15fb71de76197b9`
- `regression/persistent.json`: `d49d19e5f81fc186a1ed7da94e1d4d8af1010c723037b3ede3dfa50809a66f8a`

### Minibatch files

- `minibatches/iter_001.json`: `59c0fd289d918aac1c121bf780bb683017cafc7016e96ca00c3a1877d109100d`
- `minibatches/iter_002.json`: `f164d1e7660191fa3ec06a72b8059e0f20ac22560de43f0acd6929b2e156304a`
- `minibatches/iter_003.json`: `6d814c22eddc16fb94f98bf09ff6afdcfad4e0ae6b76196981fb2e0b2675e8d0`
- `minibatches/iter_004.json`: `16dedf8183c68a01fcea878890256f29265b8743e16cf58d8e7407bc9b868782`
- `minibatches/iter_005.json`: `3384eb21dd81e747a049cb6d8b0fb310b29c8870d9b3a5155de7b3d603c8d7d1`
- `minibatches/iter_006.json`: `e9340a3e1a80e41b5aa62bad537d6f068ad6156c3a03051aa5aa32707e104ff7`
- `minibatches/iter_007.json`: `9fc22c9636643a0c2ad56b608e278eb204db0cba199fd5d489bfcbde7cc3e528`
- `minibatches/iter_008.json`: `1c2d7a8194e59ce4c0a5af5153ad05399eca34c28d0044d02fde67565be47185`
- `minibatches/iter_009.json`: `9002626c2cf6fd98c4e75eb58fdfe96d372705d17c58d6dfceebb58de6cd2917`
- `minibatches/iter_010.json`: `26c65d5558cfbf1b35b34c727144ee408c2374d4910c4f600ea076032fa5f536`
- `minibatches/iter_011.json`: `8fa35895c7d25f578f2fbe1993afbcc37db6109bd2d48ddadd9adfa12eb38d8e`
- `minibatches/iter_012.json`: `6275441a63396a5671ba50d04249620d16520557b91078126acbe62a4167bc49`
- `minibatches/iter_013.json`: `7b9e4e17f75909a79fb8d0eeb3bbb451c53028e5e13825b6287f72cb2524e4f4`
- `minibatches/iter_014.json`: `19d8b6251ea86d7c1516a2533de1dbaa3d89f99c2f0d056d47afad1a7e98df92`
- `minibatches/iter_015.json`: `527e2b4b553fa6d2d9dc356a73f8e3f70751e29c763783ced8f72b0c962e0227`
- `minibatches/iter_016.json`: `761c33c2424f74a967e5a7452aa2496c7beebce0e6cc4d500dc6d402f2edff18`
- `minibatches/iter_017.json`: `550e7c172c632a4edee21c05da42aadfcad29446a64b2d04b6f759ab733c5603`
- `minibatches/iter_018.json`: `7b3145290d29e742bf119e5f59cc97ef2471c07dcd3d2f687c148e71ee1743e9`
- `minibatches/iter_019.json`: `e6aeacee056075d59b96bc5cc17dff15d93076154287d6545526f45363e26b49`
- `minibatches/iter_020.json`: `efc26e3e4ca293117460876eab43cf3b5551f2b2bb26a3a8ffc005baeb1ef8e6`
- `minibatches/iter_021.json`: `ce6f14e4424175e5029c0f454a78c7c34ce3bd0e3e95ca389fa7527bce2cee88`
- `minibatches/iter_022.json`: `f8f6f1ffc04bd8a0d86375acc56d584046f919cda7862ce1f194b5428947c075`
- `minibatches/iter_023.json`: `f0398d1be823822630b35a946a94209228a1655289f718336874eecb928efe7c`
- `minibatches/iter_024.json`: `7735274a7484dbe726fb61512a0af1052c6882e7ae590c03c9cf8ce15cc930d2`
- `minibatches/iter_025.json`: `3d70406ee5a66486c8227cbe26d3ea9824d77427b83d37815e23341013e634f1`
- `minibatches/iter_026.json`: `7bb9f17180529202abba7a9643e3991dab7d5ebad626de5023cad4483a36ee92`
- `minibatches/iter_027.json`: `f290a4ec8e78d8efb009f40df982d130f054fe1ca9e36419e72b233e59540222`
- `minibatches/iter_028.json`: `f0c15255c80cac8ea997514315c101c481c8dddaa269ec22690c074190444bd6`
- `minibatches/iter_029.json`: `7dbbd4dd789f7291eafbd994b934d9581fe1aeba0ad885d9a4bfaaac629c60b2`
- `minibatches/iter_030.json`: `0843a6cdde51ae87807765f5cb103704dd756bbf8a35ffca1a9fcc59d3a302f8`
- `minibatches/iter_031.json`: `35d9524a10b95b59cc3a011fa64cc8af7e5953d86598a3bfcf22c767fa9ec0fe`
- `minibatches/iter_032.json`: `d43fd8426d4abc8aece1971ef36f0532dfe1ec853173035019f49eae4238fcdd`
- `minibatches/iter_033.json`: `74767a6e58dbfee589605892984cea95df46a264634df29e0d3a78d2cd9f37ea`
- `minibatches/iter_034.json`: `47ea2fec1f84292860323b5e19d289dbca548323f0dd831f1d477047112d75ee`
- `minibatches/iter_035.json`: `e84541c117fb754cfc04fb24521429da6d680b02df8402e92cabb4bffe257e6c`
- `minibatches/iter_036.json`: `88c64659031b90b53499ca88900d4670252a3254d4552c297d8fcfada1784866`
- `minibatches/iter_037.json`: `8b0d482f3bfc977057576177524e5b13b13365fcb1ade61a0b3b652b858427dc`
- `minibatches/iter_038.json`: `e9a5c03f5c240d3596a5d74c3325db1e5f89780a6a36d2c56de9dfd9b4c547c9`
- `minibatches/iter_039.json`: `a8e49ab079fffa7277942fd34d86fcb13026ed688cec36615d4eb0cabae78898`
- `minibatches/iter_040.json`: `c9d9d4728f75853d92abe7d30e804b094d08017efa4c35e16a3be968a155ea46`

## Reproducibility

To re-build identically:
```bash
uv run python 3_prompt_optimization/scripts/build_splits.py \
    --experiment-id exp_pilot \
    --seed 42
```

The SHA-256 hashes above are the determinism check: invariant I8 fails if any differ on rebuild.

## Invariant check results

See terminal output of `build_splits.py`. All I1–I10 must PASS for the build to be considered valid.
