"""The packet B0 model. Frames contain only observations and indices, never truth."""
import io
import zipfile
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .b0_format import EDGES, NODES, snapshot


def device_for(request="auto"):
    if request == "cpu":
        return torch.device("cpu"), "CPU · выбран вручную"
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна")
        gpu = torch.cuda.get_device_properties(0)
        if f"sm_{gpu.major}{gpu.minor}" not in torch.cuda.get_arch_list():
            raise RuntimeError("сборка PyTorch не поддерживает архитектуру GPU")
        torch.use_deterministic_algorithms(True)
        x = torch.ones(4, 4, device="cuda")
        if (x @ x).sum().item() != 64:
            raise RuntimeError("ошибка вычисления CUDA")
        return torch.device("cuda"), "CUDA · " + gpu.name
    except (RuntimeError, AssertionError) as exc:
        if request != "auto" or isinstance(exc, torch.cuda.OutOfMemoryError):
            raise
        return torch.device("cpu"), f"CPU · {exc}"


class PairLayer(nn.Module):
    """Average incoming historical messages and retain the receiver transformation."""

    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(width + len(EDGES), 24), nn.ReLU(), nn.Linear(24, 24))
        self.root = nn.Linear(width, 24)

    def forward(self, x, edges, attr):
        sender, receiver = edges
        msg = self.message(torch.cat([x[sender], attr], dim=1))
        total = x.new_zeros((len(x), 24)).index_add_(0, receiver, msg)
        degree = torch.bincount(receiver, minlength=len(x)).clamp_min(1)
        return (self.root(x) + total / degree[:, None]).relu()


def tensors(frames, device):
    offsets = np.cumsum([0] + [len(f.ips) for f in frames[:-1]])
    arrays = [
        np.concatenate([f.x for f in frames]),
        np.concatenate([f.edge + off for f, off in zip(frames, offsets, strict=True)], axis=1),
        np.concatenate([f.attr for f in frames]),
        np.concatenate([f.pooled for f in frames]),
    ]
    return [torch.as_tensor(a, device=device) for a in arrays], offsets


class LastFive(nn.Module):
    def __init__(self):
        super().__init__()
        self.one = PairLayer(len(NODES))
        self.two = PairLayer(24)
        width = len(NODES) + 2 * len(EDGES) + 24
        self.head = nn.Sequential(
            nn.Linear(width, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 1)
        )
        # Match the historical initialization, including the RNG state.
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(58, 24)
        with torch.no_grad():
            head.weight[:, :55].copy_(self.head[0].weight)
            head.bias.copy_(self.head[0].bias)
            head.weight[:, 55:].zero_()
        self.head[0] = head

    def forward(self, x, edge, attr, pooled, short):
        h1 = self.one(x, edge, attr)
        h2 = self.two(h1, edge, attr)
        return self.head(torch.cat((x, pooled, h2, short), dim=1)).flatten()


def load(folder, device, expected=None):
    _, signature, buf = snapshot(folder, expected)
    model = LastFive()
    try:
        with zipfile.ZipFile(io.BytesIO(buf)) as z:
            if len(z.infolist()) > 128 or sum(k.file_size for k in z.infolist()) > 2**20:
                raise ValueError("Недопустимый размер тензоров")
        weights = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
        if not isinstance(weights, dict) or weights.keys() != model.state_dict().keys():
            raise ValueError("Неверные ключи тензоров")
        for k, v in model.state_dict().items():
            t = weights[k]
            if (type(t) is not torch.Tensor or t.shape != v.shape or t.dtype != v.dtype
                    or t.layout != torch.strided or not torch.isfinite(t).all()):
                raise ValueError(f"Несовместимый тензор {k}")
        model.load_state_dict(weights, strict=True)
    except Exception as exc:
        raise ValueError("Некорректные веса пакетной модели B0") from exc
    return model.to(device).eval(), signature


@dataclass(slots=True)
class Frame:
    t: int
    ips: np.ndarray
    x: np.ndarray
    edge: np.ndarray
    attr: np.ndarray
    pooled: np.ndarray
    short: np.ndarray
    targets: np.ndarray


def _starts(receivers):
    """First row of each group in a nonempty, receiver-sorted array."""
    return np.r_[0, 1 + np.flatnonzero(receivers[1:] != receivers[:-1])]


def edge_inputs(last, volume, incoming, receivers, n):
    delta = last - (volume-last)/9
    attr = np.column_stack((np.log1p(last), np.sign(delta)*np.log1p(np.abs(delta)),
                            volume/np.maximum(1, incoming), incoming == 0)).astype("f4")
    pool = np.zeros((n, 16), "f4")
    if len(receivers):
        start = _starts(receivers)
        dst = receivers[start]
        degree = np.diff(np.r_[start,len(receivers)])
        pool[dst,:8] = np.add.reduceat(attr.astype("f8"),start,axis=0)/degree[:,None]
        pool[dst,8:] = np.maximum.reduceat(attr,start,axis=0)
    return attr, pool


def pack(t, src, dst, cur, hist, recent, short, block_ips):
    # Relabel only the endpoints present in this frame, in dictionary order.
    active = np.zeros(len(block_ips), dtype=bool)
    active[src] = active[dst] = True
    ips = block_ips[active]
    local = active.cumsum() - 1
    u, v = local[src], local[dst]
    n = len(ips)
    pk,by = cur.T
    hp,hb = hist.T

    def total(a):
        return np.bincount(v, weights=a, minlength=n)

    cp,cb,hpk,hby = map(total,(pk,by,hp,hb))
    cs,hs,new = map(total,(pk>0,hp>0,(pk>0)&(hp==0)))
    lp,lb,lhp,lhb = map(np.log1p,(cp,cb,hpk/10,hby/10))
    ls,lhs = np.log1p(cs),np.log1p(hs)
    tops = np.zeros((n,2))
    if len(v):
        at = _starts(v)
        tops[v[at]] = np.maximum.reduceat(cur, at, axis=0)
    x = np.column_stack((lp,lb,ls,np.log1p(new),lhp,lhb,lhs,lp-lhp,lb-lhb,ls-lhs,
                         new/np.maximum(cs,1),tops[:,0]/np.maximum(cp,1),tops[:,1]/np.maximum(cb,1),
                         hpk==0,cp==0)).astype("f4")
    # The block is already ordered by receiver, then sender. Filtering preserves it.
    order = np.flatnonzero(hp > 0)
    edges = np.stack((u[order],v[order])).astype("i8")
    receivers = edges[1]
    incoming = np.column_stack((hpk[receivers],hby[receivers]))
    attr,pool = edge_inputs(recent[order],hist[order],incoming,receivers,n)
    return Frame(t,ips,x,edges,attr,pool,short(active),np.flatnonzero(cp>0))


def frames(record, begin=None, end=None, block=256, check=lambda: None):
    """Rebase each block on exactly 330 seconds. No state crosses a recording."""
    begin = record.begin if begin is None else begin
    end = record.end if end is None else end
    if begin < record.begin or end > record.end or end < begin:
        raise ValueError("Нарушены границы участка или прогрева")
    if end-begin > 31*86400:
        raise ValueError("Разделите длинную запись на непрерывные участки до 31 дня")
    size = len(record.ips)
    for first in range(begin,end+1,block):
        check()
        last = min(first+block-1,end)
        a,b = np.searchsorted(record.sec, [first-329,last+1])
        sec = record.sec[a:b]
        counts = record.counts[a:b]
        # Sort directed pairs once per block. Frame membership uses only past counters.
        code = record.dst[a:b].astype("i8") * size + record.src[a:b]
        unique, pair = np.unique(code,return_inverse=True)
        dst, src = np.divmod(unique, size)
        block_ips, index = np.unique(np.concatenate((src, dst)), return_inverse=True)
        src, dst = index[:len(src)], index[len(src):]
        banks = np.zeros((3,len(unique),2),"i8")
        cur,hist,recent = banks
        offsets = np.searchsorted(sec,np.arange(first-329,last+2))

        def add(bank, lo, hi, sign=1):
            j = slice(offsets[lo],offsets[hi])
            np.add.at(bank,pair[j],sign*counts[j])

        add(hist,0,300)
        add(recent,270,300)
        add(cur,300,330)
        # Five separate one-second buckets. Missing traffic contributes a zero.
        ring = np.zeros((5, len(block_ips), 2), "i8")

        def enter(j):
            sl = slice(offsets[j],offsets[j+1])
            slot = ring[j%5]
            slot.fill(0)
            np.add.at(slot, dst[pair[sl]], counts[sl])

        def short(active):
            values = ring[:, active, :]
            return np.log1p(np.column_stack((values.sum(0)/5.,values[:,:,0].min(0)))).astype("f4")

        for j in range(325,330):
            enter(j)
        for j,t in enumerate(range(first,last+1)):
            if j:
                add(hist,j-1,j,-1)
                add(recent,j+269,j+270,-1)
                add(hist,j+299,j+300)
                add(recent,j+299,j+300)
                add(cur,j+299,j+300,-1)
                add(cur,j+329,j+330)
                enter(j+329)
            if j%16 == 0:
                check()
            keep = np.flatnonzero((cur[:,0]>0)|(hist[:,0]>0))
            yield pack(t,src[keep],dst[keep],cur[keep],hist[keep],recent[keep],short,block_ips)


def batch(group,device):
    args,offsets = tensors(group,device)
    short = torch.as_tensor(np.concatenate([f.short for f in group]),device=device)
    idx = np.concatenate([f.targets+i for f,i in zip(group,offsets,strict=True)])
    return (*args,short), torch.as_tensor(idx,device=device)


def score(model, group, device):
    if not any(len(f.targets) for f in group):
        return np.empty(0,"f4")
    args,idx = batch(group,device)
    with torch.inference_mode():
        result = model(*args)[idx].cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Неконечный логит. Проверьте модель.")
    return result
