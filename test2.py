# test_gpu.py
import tensorflow as tf
import torch

print("=== TensorFlow GPU Check ===")
print("TensorFlow version:", tf.__version__)
gpus_tf = tf.config.list_physical_devices('GPU')
if gpus_tf:
    print(f"GPUs detected by TensorFlow: {gpus_tf}")
else:
    print("No GPU detected by TensorFlow.")

print("\n=== PyTorch GPU Check ===")
print("PyTorch version:", torch.__version__)
if torch.cuda.is_available():
    print(f"GPUs detected by PyTorch: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f" - GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("No GPU detected by PyTorch.")
