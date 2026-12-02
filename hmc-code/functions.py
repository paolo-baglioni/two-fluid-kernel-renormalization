import jax

def setup_jax_device():
    try:
        # Prova a ottenere una GPU
        device = jax.devices('gpu')[0]
        flagForPrintCUDAmemory = True
        print(" running on the GPU")
        print(f" GPU device: {device}")
        print(f" GPU platform: {device.platform}")
        print(f" GPU device count: {len(jax.devices('gpu'))}")
        
    except:
        try:
            # Prova TPU
            device = jax.devices('tpu')[0]
            flagForPrintCUDAmemory = True
            print(" running on the TPU")
            print(f" TPU device: {device}")
        except:
            # Fallback su CPU
            device = jax.devices('cpu')[0]
            flagForPrintCUDAmemory = False
            print(" running on the CPU")
            print(f" CPU device: {device}")
    
    return device, flagForPrintCUDAmemory
