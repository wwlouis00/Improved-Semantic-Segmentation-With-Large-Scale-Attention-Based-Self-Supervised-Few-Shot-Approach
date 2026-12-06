# Improved-Semantic-Segmentation-With-Large-Scale-Attention-Based-Self-Supervised-Few-Shot-Approach
- Self-supervised co-training
- semantic segmentation
- few-shot learning
- attention mechanism
- autoencoder

## Project structure

- `model/` contains the few-shot segmentation network, frozen ResNet feature
  extractor, and attention decoder.
- `data/` contains the FSS, PASCAL, and COCO datasets and their data-loader
  builder.
- `common/` contains device/random-seed utilities, metric evaluation, logging,
  and visualization helpers.
- `train.py` and `test.py` are the training and evaluation entry points.

The scripts select CUDA automatically when available and otherwise support
CPU execution. Use `--device cpu` to force CPU, and lower `--bsz` and
`--img_size` to reduce memory use. CPU execution of the ResNet-50 model can
still be very slow and may exceed the memory available on smaller computers;
these options do not make training lightweight.
