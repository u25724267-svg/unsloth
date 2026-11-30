# AfriInstruct data readiness for the Gemma 4 E2B baseline

## Files

| Split | Unsloth Studio | NeMo AutoModel | Original rows | Prepared rows |
| --- | --- | --- | ---: | ---: |
| Train | [studio_train_4096.parquet](studio_train_4096.parquet) | [train_meta.json](train_meta.json) | 8,708,033 | 8,706,695 |
| Validation | [studio_validation_4096.parquet](studio_validation_4096.parquet) | [validation_meta.json](validation_meta.json) | 87,640 | 87,625 |

The prepared files use the verified full-run archive at `../e2b-full-v1`. Both formats keep the same examples in manifest order and preserve the text, language, task, source, and archived token count of every retained row. NeMo needs both directories at their current relative paths.

## Format and context checks

- Every archive row has a `messages` array with a nonempty string `user` turn followed by a nonempty string `assistant` turn. Studio recognizes both Parquet files as ChatML with the `messages` column. [Studio dataset guide](https://unsloth.ai/docs/new/studio/start#id-2.-dataset)
- All rows were checked against the Gemma 4 E2B tokenizer at revision `3e22461f65e89153144f8adb70e3b8c2cc9845a7`, using the checkout's `gemma-4` template. The two-turn renderer was checked against the actual template on 832 examples across the original shards. The Studio response marker is `<|turn>model`, while dataset roles stay `assistant`. [Gemma 4 training guide](https://unsloth.ai/docs/models/gemma-4/train)
- The 4,096-token view excludes 1,338 training rows and 15 validation rows based on the archived content count and the rendered Studio count. Rendering found 12 training rows that crossed the limit after turn markers were added. The longest retained render is 4,096 tokens for training and 4,067 for validation. The archive keeps every original row. See the [train exclusions](train_excluded.jsonl), [validation exclusions](validation_excluded.jsonl), and [checksums and counts](audit.json).

## Studio setup

1. Under **Settings → General → Uploads**, set **Training dataset upload cap** to **2,048 MB** before uploading. The training Parquet is about 1,162 MiB and the validation Parquet is about 12 MiB. The checkout's default cap is 500 MiB.
2. Select `google/gemma-4-E2B-it` and **LoRA**. In **Train → Dataset → Local**, upload the training Parquet and use **Upload eval file** for the validation Parquet. Set **Target Format** to **ChatML**.
3. Upload the [AfriInstruct LoRA preset](../../gemma4_e2b_afriinstruct_lora_baseline.yaml). In **Preview tokens**, check that the user prompt is masked and the assistant answer is trained, with the context set to 4,096.

For the framework comparison, rerun NeMo using these matched manifests and the same GPU and evaluation cadence. Packing and label handling are runtime differences to measure. The benchmark should log non-padding input tokens, supervised answer tokens, and evaluation time so the speed comparison accounts for the amount of work each framework completes.
