import torch
from src.model import ASR
from src.streamer import Streamer
from check import stream

torch.set_num_threads(1)
torch.manual_seed(42)
model = ASR(' абвг', d=32, layers=3, heads=4).eval()
with torch.no_grad():
    model.rnnt.joint.joint_net[-1].bias[-1] += 2
    count=0; worst=0.; tokens_count=0
    for C,L in [(1,1),(2,3),(4,2),(8,128),(6,3)]:
        for n in [320,479,480,640,1279,1280,1281,16000,35721]:
            wav=torch.randn(n)*.1
            ref,_=model.encode(wav[None],torch.tensor([n]),C,L)
            for rnd in [False,True]:
                tok,enc,times,sizes=stream(model,wav,C,L,rnd)
                assert enc.shape==ref[0].shape,(C,L,n,enc.shape,ref.shape)
                diff=(enc-ref[0]).abs().max().item()
                assert diff <= 1e-3,diff
                assert tok==model.rnnt.greedy(ref,torch.tensor([enc.size(0)]))[0][0][0]
                for t,tm in enumerate(times):
                    ready=min(n/16000, .04*((t//C+1)*C-1)+.08)
                    assert tm+1e-8>=ready,(t,tm,ready)
                worst=max(worst,diff); count+=1
    model.rnnt.joint.joint_net[-1].bias[1]+=5
    wav=torch.randn(32000)*.1
    for C in [1,4,8]:
        ref,_=model.encode(wav[None],torch.tensor([len(wav)]),C,4)
        tok,enc,_,_=stream(model,wav,C,4,True)
        assert tok==model.rnnt.greedy(ref,torch.tensor([len(enc)]))[0][0][0]
        tokens_count+=len(tok)
        worst=max(worst,(enc-ref[0]).abs().max().item())
    model.rnnt.joint.joint_net[-1].bias[-1]+=10
    wav=torch.randn(960000)*.1
    tok,enc,_,sizes=stream(model,wav,8,16,False)
    ref,_=model.encode(wav[None],torch.tensor([len(wav)]),8,16)
    diff=(enc-ref[0]).abs().max().item()
    assert diff<=1e-3
    assert sizes['end']/sizes[40.]<=1.05
    print('short cases:',count,'nonblank tokens:',tokens_count,'worst:',worst,'60s diff:',diff,'state:',sizes,flush=True)
