"""CUDA selection for existing FP32 inference. No dependency installation."""
import os
from functools import lru_cache

@lru_cache(maxsize=1)
def compute_info():
    preference=os.environ.get('CRICKET_DEVICE','auto').strip().lower()
    if preference not in ('auto','cpu','cuda','cuda:0'):
        raise ValueError('CRICKET_DEVICE must be auto, cpu or cuda:0')
    info={'device':'cpu','gpu_name':None,'cuda_version':None,'torch_version':None,'reason':'CPU explicitly selected' if preference=='cpu' else 'CUDA unavailable'}
    if preference=='cpu':return info
    try:
        import torch
        info.update(torch_version=str(torch.__version__),cuda_version=torch.version.cuda)
        if not torch.cuda.is_available():raise RuntimeError('PyTorch cannot access CUDA')
        # Exercise a real CUDA operation, not just driver enumeration.
        a=torch.ones((8,8),device='cuda:0'); b=a@a
        if b[0,0].item()!=8:raise RuntimeError('CUDA arithmetic check failed')
        torch.cuda.synchronize(0)
        info.update(device='cuda:0',gpu_name=torch.cuda.get_device_name(0),reason='CUDA arithmetic check passed',vram_gib=round(torch.cuda.get_device_properties(0).total_memory/1024**3,2))
    except Exception as exc:
        info['reason']=str(exc)
        if preference!='auto':raise RuntimeError('CUDA explicitly requested but unavailable: '+str(exc)) from exc
    return info

def inference_device():return compute_info()['device']
def ocr_requested_device():
    preference=os.environ.get('CRICKET_OCR_DEVICE','auto').strip().lower()
    if preference not in ('auto','cpu','gpu','gpu:0'):raise ValueError('CRICKET_OCR_DEVICE must be auto, cpu or gpu:0')
    if preference=='cpu':return 'cpu'
    if inference_device()=='cuda:0':return 'gpu:0'
    if preference!='auto':raise RuntimeError('GPU OCR requested but CUDA unavailable')
    return 'cpu'

def make_ocr(factory,kwargs):
    device=ocr_requested_device()
    try:return factory(device=device,**kwargs),device
    except Exception as exc:
        if device!='gpu:0' or os.environ.get('CRICKET_OCR_DEVICE','auto').strip().lower()!='auto':raise
        print('GPU OCR initialization failed; trying CPU OCR:',exc,flush=True)
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:pass
        return factory(device='cpu',**kwargs),'cpu'
