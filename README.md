# klein-lora

Train LoRAs for [FLUX.2 \[klein\] Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
from a folder of images, on one NVIDIA GPU.

> **Status:** tested on CPU with a miniature randomly initialised klein (same model classes). It has not yet been
> run with the real weights or on a GPU, and `quantize` and `adamw8bit` are untested because they need CUDA.
> Do a short run first: `--set train.steps=20 --set sample.every=0`.

## Install

Needs Python 3.10+ and a CUDA build of PyTorch.

```shell
pip install -e .                      # core
pip install -e '.[quant,tensorboard]' # plus adamw8bit, int8/nf4 and TensorBoard
```

The base model (about 16 GB) downloads from Hugging Face on first use.

## Use

1. **Prepare images.** Put them in a folder, each with a caption in a `.txt` of the same name:

   ```
   datasets/my_dog/
     001.jpg
     001.txt    ->  a photo of [trigger] running on grass
   ```

   Images can be any shape. They are sorted into aspect-ratio buckets, scaled and centre-cropped.

2. **Write a config**, then set `name`, `trigger` and the dataset `path`. Every option is explained in the file.

   ```shell
   klein-lora init my_dog.yaml
   ```

3. **Check it.** This loads no model. It reports unreadable images, missing captions, upscaling and heavy crops.

   ```shell
   klein-lora check my_dog.yaml
   ```

4. **Train.** Ctrl-C saves before stopping, and `--resume` carries on exactly where it left off.

   ```shell
   klein-lora train my_dog.yaml
   klein-lora train my_dog.yaml --set train.lr=5e-5 --set name=my_dog_v2
   klein-lora train my_dog.yaml --resume
   ```

5. **Generate.** `--model distilled` uses the 4-step klein 4B, which can run LoRAs trained on the base model.

   ```shell
   klein-lora generate "a photo of sks_dog in space" --lora output/my_dog/my_dog.safetensors
   klein-lora generate "a photo of sks_dog in space" --lora output/my_dog/my_dog.safetensors --model distilled
   ```

## Output

```
output/my_dog/
  my_dog.safetensors               final LoRA
  my_dog-step000250.safetensors    one per save.every steps
  samples/                         previews; step 0 is the untrained baseline
  metrics.jsonl                    loss, gradient norm, learning rate and time per step
  config.yaml, resume.pt           exact settings, and the state used by --resume
output/.cache/                     encoded images and captions, shared between runs; safe to delete
```

LoRAs are in diffusers format. ComfyUI is reported to need v0.10.0 or later for these key names; if it prints
`lora key not loaded`, update it.

## Settings

| Goal | Try |
| --- | --- |
| Style | rank 8-16, `lr: 8e-5`, 1500-2500 steps |
| Character or object | rank 16-32, `lr: 1e-4`, 1500-3000 steps |
| Out of memory | `resolution: [768]` or `[512]`, then `optimizer: adamw8bit`, then `quantize: int8` or `nf4` |
| Overfitting (previews copy the training images) | use an earlier step file, or lower the rank or learning rate |
| Learning too little | more steps, `targets: all`, or a higher rank |

Learning rates and steps follow
[Black Forest Labs' training guide](https://docs.bfl.ai/flux_2/flux2_klein_training); ranks are common practice.
The loss is noisy because it depends mostly on the random noise level of each step, so judge by the previews.

## How it works

- Images and captions are encoded once, up front. The text encoder (8 GB) and transformer (7.75 GB) are therefore
  never in GPU memory together during training.
- The loss is rectified flow. Noise levels are drawn from a logit-normal distribution and shifted by resolution
  using the model's own scheduler settings.
- The base stays frozen in bf16 and the LoRA trains in fp32.
- All randomness derives from the seed and step number, which is what makes resuming exact.
- `alpha / rank` is folded into the exported weights, so a LoRA has the same strength in every tool.

## Not supported

Multi-GPU training, image-editing (reference image) LoRAs, and text encoder training.

## Development

```shell
pip install -e '.[dev,prodigy,tensorboard]'
pytest && ruff check .
```
