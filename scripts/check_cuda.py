"""Step01 check 0: can PyTorch see and use the GPU of this allocation?

Run: source scripts/env.sh && python scripts/check_cuda.py
"""
import time

import torch


def main() -> None:
    print('torch', torch.__version__, '| built for CUDA', torch.version.cuda)
    print('cuda available:', torch.cuda.is_available())
    assert torch.cuda.is_available(), 'no GPU visible to PyTorch'
    print('device count:', torch.cuda.device_count(), '| name:', torch.cuda.get_device_name(0))
    a = torch.randn(4096, 4096, device='cuda')
    b = torch.randn(4096, 4096, device='cuda')
    c = a @ b  # first call also initialises cuBLAS
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - t0) / 10
    # Compare with the CPU result on a small block, to show the GPU computes the right numbers.
    max_err = (c[:64].cpu() - a[:64].cpu() @ b.cpu()).abs().max().item()
    print(f'4096x4096 fp32 matmul: {seconds * 1e3:.1f} ms ({2 * 4096**3 / seconds / 1e12:.1f} TFLOP/s), '
          f'max |GPU - CPU| on 64 rows = {max_err:.2e}')
    print('peak GPU memory:', torch.cuda.max_memory_allocated(), 'bytes')
    print('CUDA_OK')


if __name__ == '__main__':
    main()
