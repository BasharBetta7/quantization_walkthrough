# Quantization practice

- [Quantization playground](quantization_playground.ipynb): existing exercises and a synthetic AdaRound simulation.
- [ResNet18 QAT lab](notebooks/qat_resnet18_cifar10.ipynb): ImageNet-pretrained ResNet18 adapted to CIFAR-10, FP32 training, INT8 PTQ, QAT, and real INT8 conversion. Includes a matched FP32 fine-tuning control and accuracy, artifact-size, and CPU-latency comparisons.

Open the QAT notebook in Jupyter or upload it to Colab. Follow its installation cell in a separate environment: it pins PyTorch 2.8.0 and torchvision 0.23.0 for the older eager-mode quantization API. GPU training is optional; converted INT8 inference targets an x86 CPU. Allow several GB of disk space. Datasets and pretrained weights download when the corresponding cells run.

The QAT notebook has been syntax-checked and its APIs checked against the pinned source, but training and conversion have not been executed in this workspace. Its result cells are empty. Current production quantization development is moving to [TorchAO](https://docs.pytorch.org/docs/main/quantization).

Run the smaller AdaRound simulation locally with:

```bash
.venv/bin/python experiments/adaround_demo.py
```

It requires NumPy and Matplotlib (the `simulation` optional dependencies).
