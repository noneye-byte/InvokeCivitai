# InvokeCivitai

An InvokeAI node pack that saves images with metadata **Civitai can actually read**, so
uploads automatically link to the checkpoint, VAE and LoRAs that produced them.

## The problem

InvokeAI writes its generation data into a PNG chunk called `invokeai_metadata`.
Civitai doesn't read that chunk — it reads the Automatic1111-style `parameters`
chunk. Upload an InvokeAI image as-is and Civitai shows no resources at all.

Worse, Civitai matches resources by **AutoV2** hash (the first 10 hex characters of a
file's SHA256). InvokeAI stores BLAKE3 hashes in its model records, so there is nothing
to translate — the SHA256 has to be computed from the model files directly.

This pack does both: it converts InvokeAI metadata into the A1111 `parameters` format
and computes real AutoV2 hashes (cached, since checkpoints are multi-gigabyte).

## Install

Copy the `civitai_metadata` folder into your InvokeAI nodes directory and restart:

```
<invokeai_root>/nodes/civitai_metadata/
```

No extra dependencies — it uses Pillow, which InvokeAI already ships.

## Nodes

### Save Image (Civitai Metadata)

A drop-in replacement for the built-in **Save Image** node. Wire your image and the
same metadata you'd normally pass to Save Image.

| Input | Purpose |
| --- | --- |
| `image` | The image to save |
| `metadata` | Generation metadata (from Core Metadata / your graph) |
| `board` | Target board, as usual |
| `include_lora_tags` | Append `<lora:name:weight>` to the prompt — a second way for Civitai to match LoRAs, and it survives re-uploads |
| `export_directory` | Optionally write a tagged copy somewhere outside the gallery |
| `filename_template` | Name for that copy. Fields: `{stem} {seed} {model} {steps} {width} {height}` |

The image still lands in your gallery normally and keeps its `invokeai_metadata`
chunk — the Civitai `parameters` chunk is added alongside it, so nothing is lost.

### Civitai Metadata String

Renders the same `parameters` string without saving anything. Useful for checking
exactly what Civitai will see, or piping the text into another node.

## Backfilling existing images

The node only tags images as they're generated. To tag images you've already made:

```bash
python tools/retag_images.py ~/invokeai/outputs/images \
    --models-dir ~/invokeai/models \
    --recursive
```

Add `--dry-run` to preview. Already-tagged images are skipped unless you pass
`--overwrite`. Because this runs outside InvokeAI it can't query the model database,
so it matches models to files **by filename stem** — if you've renamed model files
since generating, those hashes will be missing.

## Example output

```
a cinematic photo of a fox, golden hour <lora:DetailTweaker:0.8>
Negative prompt: blurry, watermark
Steps: 30, Sampler: DPM++ 2M SDE, Schedule type: Karras, CFG scale: 7.5,
Seed: 2147483647, Size: 1024x1024, Model hash: c59d3c0480, Model: MyCheckpointXL,
VAE: sdxl-vae-fp16-fix, Lora hashes: "DetailTweaker: 1e67229530", Clip skip: 2,
Hashes: {"model": "c59d3c0480", "lora:DetailTweaker": "1e67229530"},
Version: InvokeAI 5.4.2
```

## Notes and limitations

- **PNG only.** Civitai can read JPEG metadata via EXIF, but that needs a dependency
  InvokeAI doesn't ship. Keep your gallery format on PNG.
- **Diffusers-format models produce no hash.** A folder of shards has no single file
  to hash, and Civitai has nothing to match such a hash against. The model *name* is
  still written, and LoRAs still get `<lora:>` tags. Single-file `.safetensors` is
  what Civitai expects.
- **Clip skip is offset by one.** InvokeAI counts skipped layers, A1111 counts the
  layer used, so InvokeAI `1` is written as `Clip skip: 2`. This is correct.
- **Sizes come from the actual image**, not the metadata, so upscaled or cropped
  images report their true dimensions.
- First save after adding a model is slow — it's hashing several GB. The result is
  cached in `<invokeai_root>/civitai_hash_cache.json`, keyed on path, size and mtime.
- Hashes are only ever *omitted*, never guessed. A missing hash means Civitai won't
  link that resource; it never means a wrong resource gets linked.

## Tests

```bash
python tests/test_a1111.py      # no pytest needed
python -m pytest tests/          # or with pytest
```

Covers the metadata translation, the PNG round-trip (including that existing chunks
survive), and SHA256/AutoV2 hashing with its cache.
