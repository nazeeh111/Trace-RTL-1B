"""Cross-check the measured circuit path with the independent upstream model."""
import argparse, json, gc, time, resource
from pathlib import Path
import torch
from cache import Backbone,contexts,norm,IDS,REV,describe

@torch.inference_mode()
def compare(folder):
    import transformers
    from transformers import LlamaModel
    start=time.monotonic()
    cpu=time.process_time()
    rows=[[[2,3,4],[5,6],[['$_AND_',2,4,5],['$_XOR_',3,5,6]]],
          [[2,3,4],[5,6],[['$_MUX_',2,3,4,5],['$_NOT_',5,6]]]]
    signals=torch.stack([torch.from_numpy(describe(r)[0]) for r in rows])
    network=Backbone(folder)
    inputs=signals@network.embedding[IDS].float()
    z,u=contexts(network,signals)
    ours=norm(z,network.end)
    del network
    gc.collect()
    # Explicit attention, using HF's RoPE and attention masking implementation.
    ref=LlamaModel.from_pretrained(folder,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    track=[]
    ref.layers[-1].mlp.down_proj.register_forward_pre_hook(lambda m,x:track.append(x[0][:,-2:].clone()))
    target=ref(inputs_embeds=inputs,use_cache=False).last_hidden_state[:,-2:]
    def stats(a,b):
        return dict(max_abs=float((a-b).abs().max()),relative_l2=float((a-b).norm()/b.norm()),
                    cosine_min=float(torch.nn.functional.cosine_similarity(a,b,dim=-1).min()))
    report=dict(model=REV,reference=transformers.__version__,torch=torch.__version__,
                hidden=stats(ours,target),feedforward=stats(u,track[0]),cpu=time.process_time()-cpu,
                wall=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report))
    if max(report[k]['relative_l2'] for k in ('hidden','feedforward'))>1e-4:
        raise ArithmeticError('backbone mismatch')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    torch.set_num_threads(1)
    compare(p.parse_args().folder)
