#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 
PYTORCH_ALLOC_CONF=expandable_segments:True \
python deep_pm.py \
  --graph_txt facebook_trivalency.txt \
  --benefit_txt benefit.txt --cost_txt cost.txt \
  --budgets 500,1000,1500,2000,2500,3000,3500 \
  --epochs 120 --cascades 15000 \
  --device cuda --amp 1 --tf32 1 --fused_opt 1 \
  --gcn_hidden 160 --batch_size 64 \
  --greedy_batch_cap 256 --greedy_candidate_cap 0 \
  --latent_lr 0.22 --latent_steps 650 --latent_temp 2.1 \
  --logit_clamp 7.5 --mu_under 3.0 --target_frac 0.80 \
  --latent_noise 0.12 --warm_recon_steps 25 \
  --mc_runs 1200 --mc_batch 200 --diagnose 1 --order decoder \
  --outdir runs_facebook_trivalency
  
"""

import argparse, ast, csv, os, random, shutil, tempfile

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, Tuple, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------- Utilities ----------------------------

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str): os.makedirs(p, exist_ok=True)

def normalize_adj(A: torch.Tensor) -> torch.Tensor:
    # Symmetric normalization: D^{-1/2} (A + I) D^{-1/2}
    # Implemented with broadcasting only (no diag, no matmul) to avoid VRAM spikes.
    I = torch.eye(A.size(0), device=A.device, dtype=A.dtype)
    A_ = A + I
    deg_inv_sqrt = A_.sum(1).clamp(min=1e-8).pow(-0.5)          # [N]
    A_hat = A_ * deg_inv_sqrt.view(-1, 1)                       # left scale (rows)
    A_hat = A_hat * deg_inv_sqrt.view(1, -1)                    # right scale (cols)
    return A_hat


def parse_budgets(single_budget: float, budgets_csv: Optional[str]) -> List[float]:
    if budgets_csv:
        vals = [float(x.strip()) for x in budgets_csv.split(",") if x.strip()]
        if not vals: raise ValueError("No budgets parsed from --budgets.")
        return vals
    return [float(single_budget)]

def maybe_upgrade_results_csv(results_csv_path: str):
    """
    If results.csv exists with the legacy header (9 columns), upgrade it in-place
    to the new header (with timing columns) by padding existing rows with blanks.
    """
    legacy_header = ["budget","seed_count","seed_ids","budget_used","remaining_budget",
                     "profit_seeds_only","profit_gcn_pred","profit_mc","gcn_pred_time_sec"]
    new_header = ["budget","seed_count","seed_ids","budget_used","remaining_budget",
                  "profit_seeds_only","profit_gcn_pred","profit_mc","gcn_pred_time_sec",
                  "cascades_time_sec","train_time_sec","inference_select_time_sec",
                  "model_profit_eval_time_sec","gcn_profit_total_time_sec","end_to_end_budget_time_sec"]
    if not os.path.exists(results_csv_path):
        return new_header, False  # will create fresh with new header
    try:
        with open(results_csv_path, "r", newline="") as f:
            r = csv.reader(f)
            rows = list(r)
        if not rows:
            # empty file; rewrite header
            with open(results_csv_path, "w", newline="") as f:
                w = csv.writer(f); w.writerow(new_header)
            return new_header, True
        header = rows[0]
        if header == new_header:
            return new_header, True  # already upgraded
        if header == legacy_header:
            # upgrade
            tmp_fd, tmp_path = tempfile.mkstemp(prefix="results_upgrade_", suffix=".csv")
            os.close(tmp_fd)
            with open(tmp_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(new_header)
                for row in rows[1:]:
                    # pad with blanks for new timing fields
                    padded = row + [""] * (len(new_header) - len(row))
                    w.writerow(padded)
            shutil.move(tmp_path, results_csv_path)
            print("[results.csv] Upgraded legacy header to include timing columns.")
            return new_header, True
        # Unknown header shape → leave as-is but we will attempt to append with extra columns
        print("[results.csv] Existing header is non-standard; appending extra timing columns without header change.")
        return header, True
    except Exception as e:
        print(f"[results.csv] Warning: could not inspect/upgrade existing results.csv ({e}).")
        return new_header, False

# ---------------------------- Parsers ----------------------------

def load_dict_file(path: str) -> Dict[int, float]:
    with open(path, "r", encoding="utf-8") as f: txt = f.read().strip()
    d = ast.literal_eval(txt)
    if not isinstance(d, dict): raise ValueError(f"{path} did not parse to a dict")
    return {int(k): float(v) for k, v in d.items()}

def load_graph_file(path: str) -> Tuple[np.ndarray, np.ndarray, Dict[int,int], Dict[int,int]]:
    """Reads lines 'u v p' (directed prob). Returns P (N,N), A (N,N undirected), id maps."""
    edges = []; node_ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"): continue
            u,v,p = s.split()
            u,v,p = int(u), int(v), float(p)
            edges.append((u,v,p))
            node_ids.add(u); node_ids.add(v)
    ids = sorted(node_ids)
    id2idx = {nid:i for i,nid in enumerate(ids)}
    idx2id = {i:nid for nid,i in id2idx.items()}
    N = len(ids)
    P = np.zeros((N,N), dtype=np.float32)
    A = np.zeros((N,N), dtype=np.float32)
    for u,v,p in edges:
        i,j = id2idx[u], id2idx[v]
        P[i,j] = max(P[i,j], p)
        A[i,j] = 1.0; A[j,i] = 1.0
    return P, A, id2idx, idx2id

def check_dict_coverage(id2idx, ben, cost)->Dict[str,float]:
    n = len(id2idx)
    hb = sum(1 for k in id2idx if k in ben)
    hc = sum(1 for k in id2idx if k in cost)
    return {"N":n, "benefit_coverage":hb/max(1,n), "cost_coverage":hc/max(1,n)}

# ---------------------------- IC Simulator ----------------------------

def simulate_ic_weighted(seed_vec: np.ndarray, P: np.ndarray, max_steps: int = 100) -> np.ndarray:
    N = P.shape[0]
    active = seed_vec.astype(bool).copy()
    frontier = active.copy()
    steps = 0
    while frontier.any() and steps < max_steps:
        new_frontier = np.zeros(N, dtype=bool)
        us = np.where(frontier)[0]
        for u in us:
            nbrs = np.where(P[u] > 0)[0]
            if nbrs.size == 0: continue
            probs = P[u, nbrs]
            rand = np.random.rand(nbrs.size)
            trg = nbrs[rand < probs]
            if trg.size: new_frontier[trg] |= ~active[trg]
        frontier = np.logical_and(new_frontier, ~active)
        active |= frontier
        steps += 1
    return active.astype(np.float32)

# ---------------------------- Models ----------------------------

class SeedAutoencoder(nn.Module):
    def __init__(self, n_nodes:int, z_dim:int=64, hidden:int=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_nodes, hidden), nn.ReLU(), nn.Linear(hidden, z_dim))
        self.dec = nn.Sequential(nn.Linear(z_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_nodes))  # logits
    def forward(self, x):
        z = self.enc(x)
        logits = self.dec(z)
        return z, torch.sigmoid(logits), logits
    def decode_logits(self, z): return self.dec(z)

class SimpleGCNPredictor(nn.Module):
    """Two GCN-style aggregations with biases; outputs logits."""
    def __init__(self, n_nodes:int, hidden:int=128):
        super().__init__()
        self.w1 = nn.Linear(1, hidden, bias=True)
        self.w2 = nn.Linear(hidden, 1, bias=True)
        nn.init.constant_(self.w2.bias, -2.0)  # push p(0) below 0.5 initially
    def forward_logits(self, A_hat: torch.Tensor, x_soft: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=A_hat.is_cuda):
            N = x_soft.shape[0]
            h = x_soft.view(N,1)
            h = self.w1(A_hat @ h)
            h = torch.relu(h)
            h = self.w2(A_hat @ h)
            return h.view(N)  # logits
    def forward_probs(self, A_hat: torch.Tensor, x_soft: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(A_hat, x_soft))
    def forward_logits_batched(self, A_hat: torch.Tensor, X_soft: torch.Tensor) -> torch.Tensor:
        """Batched forward. X_soft: [B, N] (or [N]) -> logits [B, N]."""
        if X_soft.dim() == 1:
            return self.forward_logits(A_hat, X_soft)
        with torch.amp.autocast("cuda", enabled=A_hat.is_cuda):
            H = torch.matmul(X_soft, A_hat.T).unsqueeze(-1)   # [B, N, 1]
            H = self.w1(H)                                    # [B, N, hidden]
            H = torch.relu(H)
            H = torch.einsum('ij,bjh->bih', A_hat, H)         # [B, N, hidden]
            H = self.w2(H)                                    # [B, N, 1]
            return H.squeeze(-1)                              # [B, N]

def sample_seed_under_budget(costs: np.ndarray, budget: float) -> np.ndarray:
    N = len(costs); idx = np.random.permutation(N)
    x = np.zeros(N, dtype=np.float32); spent=0.0
    for i in idx:
        if spent + costs[i] <= budget and np.random.rand() < 0.6:
            x[i]=1.0; spent += costs[i]
    if x.sum()==0: x[idx[0]]=1.0
    return x

def make_training_cascades_real(P: np.ndarray, A_unw: np.ndarray, costs: np.ndarray,
                                budget: float, n_cascades:int, seed:int=42):
    set_seed(seed)
    N = A_unw.shape[0]
    X = np.zeros((n_cascades,N), dtype=np.float32)
    Y = np.zeros((n_cascades,N), dtype=np.float32)
    for t in range(n_cascades):
        x = sample_seed_under_budget(costs, budget)
        y = simulate_ic_weighted(x, P)
        X[t]=x; Y[t]=y
    return X, Y

# ---------------------------- Training ----------------------------

@dataclass
class ModelConfig:
    z_dim:int=64
    ae_hidden:int=128
    gcn_hidden:int=128
    lr:float=1e-3
    epochs:int=40
    batch_size:int=64
    ae_weight:float=1.0
    diff_weight:float=1.0
    zero_weight:float=1e-2  # push p(0) -> 0 a bit

def train_models(A_unw: torch.Tensor,
                 X: torch.Tensor, Y: torch.Tensor,
                 cfg: ModelConfig, device:str="cpu",
                 amp_on:bool=False, fused_opt:bool=False):
    N = A_unw.size(0)
    A_hat = normalize_adj(A_unw).to(device)

    # Keep X, Y on CPU and stream by batches
    dataset = TensorDataset(X, Y)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        pin_memory=(device == "cuda"),
        num_workers=0,            # bump to 2–4 if you like
        drop_last=False
    )

    ae = SeedAutoencoder(N, cfg.z_dim, cfg.ae_hidden).to(device)
    gcn = SimpleGCNPredictor(N, cfg.gcn_hidden).to(device)

    params = list(ae.parameters()) + list(gcn.parameters())
    if fused_opt and device=="cuda":
        try:
            opt = torch.optim.AdamW(params, lr=cfg.lr, fused=True)
        except TypeError:
            opt = torch.optim.AdamW(params, lr=cfg.lr)
    else:
        opt = torch.optim.AdamW(params, lr=cfg.lr)

    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and device=="cuda"))
    bce_logits = nn.BCEWithLogitsLoss(reduction="mean")

    for epoch in range(1, cfg.epochs+1):
        epoch_loss = 0.0
        seen = 0
        for x, y in loader:
            # Move only the batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            # AE (fp32 stable)
            z, x_rec, _ = ae(x)
            L_ae = F.binary_cross_entropy(x_rec, x)

            # GCN forward with AMP (batched)
            with torch.amp.autocast("cuda", enabled=(amp_on and device=="cuda")):
                logits_batch = gcn.forward_logits_batched(A_hat, x)  # [B,N]
                L_diff = bce_logits(logits_batch, y)

            # no-seed calibration (fp32)
            with torch.no_grad():
                x0 = torch.zeros(N, device=device, dtype=x.dtype)
            logits0 = gcn.forward_logits(A_hat, x0)
            p0 = torch.sigmoid(logits0)
            L_zero = F.mse_loss(p0, torch.zeros_like(p0))

            loss = cfg.ae_weight*L_ae + cfg.diff_weight*L_diff + cfg.zero_weight*L_zero

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward(); opt.step()

            bs = x.size(0)
            epoch_loss += loss.item()*bs
            seen += bs

        if epoch==1 or epoch%5==0:
            print(f"[Epoch {epoch:3d}] loss = {epoch_loss/max(1,seen):.4f}")

    return ae, gcn


# ---------------------------- Profit Calculation & Seed Set selection ----------------------------

def budget_penalty_two_sided(x_soft: torch.Tensor, costs: torch.Tensor, B: float,
                             mu_over: float = 8.0, mu_under: float = 0.5, target_frac: float = 0.9):
    """Two-sided budget regularizer: penalize overspend AND strong underspend."""
    spend = (x_soft * costs).sum()
    over  = torch.relu(spend - B)
    under = torch.relu(target_frac * B - spend)
    return mu_over * over + mu_under * under

def predict_probs(gcn: SimpleGCNPredictor, A_unw: torch.Tensor, x_vec: torch.Tensor) -> torch.Tensor:
    A_hat = normalize_adj(A_unw.to(x_vec.device))
    return gcn.forward_probs(A_hat, x_vec)

@torch.no_grad()
def predict_probs_zero(gcn: SimpleGCNPredictor, A_unw: torch.Tensor, device:str) -> torch.Tensor:
    N = A_unw.size(0); A_hat = normalize_adj(A_unw.to(device))
    x0 = torch.zeros(N, dtype=torch.float32, device=device)
    return gcn.forward_probs(A_hat, x0)

def delta_benefit(gcn: SimpleGCNPredictor, A_unw: torch.Tensor,
                  benefits: torch.Tensor, x_vec: torch.Tensor,
                  p0: Optional[torch.Tensor]=None) -> torch.Tensor:
    if p0 is None: p0 = predict_probs_zero(gcn, A_unw, x_vec.device)
    p = predict_probs(gcn, A_unw, x_vec)
    return (benefits * (p - p0)).sum()

def profit_value(gcn, A_unw, benefits, costs, x_vec, p0=None) -> torch.Tensor:
    return delta_benefit(gcn, A_unw, benefits, x_vec, p0=p0) - (costs * x_vec).sum()

# -------- Batched (parallel) greedy --------
@torch.no_grad()
def greedy_round(gcn, A_unw, benefits, costs, B,
                 p0=None, batch_cap: int = 8192, candidate_cap: Optional[int] = None) -> torch.Tensor:
    """Batched greedy with optional prefilter and chunked scoring."""
    dev = benefits.device
    N = benefits.numel()
    A_hat = normalize_adj(A_unw.to(dev))  # precompute once

    chosen = torch.zeros(N, dtype=torch.float32, device=dev)
    spent = 0.0

    while True:
        rem = B - spent
        cand_mask = (chosen < 0.5) & (costs <= rem + 1e-12)
        if not cand_mask.any():
            break

        # Optional prefilter by benefit/cost ratio
        if candidate_cap is not None and candidate_cap > 0 and cand_mask.sum().item() > candidate_cap:
            ratio = (benefits + 1e-12) / (costs + 1e-12)
            cand_idx_all = torch.where(cand_mask)[0]
            topk_local = torch.topk(ratio[cand_mask], k=candidate_cap, largest=True).indices
            cand_idx = cand_idx_all[topk_local]
        else:
            cand_idx = torch.where(cand_mask)[0]

        # Baseline for current chosen
        with torch.amp.autocast("cuda", enabled=A_hat.is_cuda):
            logits_base = gcn.forward_logits(A_hat, chosen)   # [N]
            p_base = torch.sigmoid(logits_base)               # [N]

        best_gain = -1e18
        best_i = None

        # Score in manageable chunks
        for s in range(0, cand_idx.numel(), batch_cap):
            sub = cand_idx[s:s + batch_cap]               # [B']
            X = chosen.repeat(sub.numel(), 1)             # [B', N]
            X[torch.arange(sub.numel(), device=dev), sub] = 1.0

            with torch.amp.autocast("cuda", enabled=A_hat.is_cuda):
                logits = gcn.forward_logits_batched(A_hat, X) # [B', N]
                p = torch.sigmoid(logits)                     # [B', N]
                dben = (p - p_base).mul(benefits).sum(dim=1)  # [B']
                gains = dben - costs[sub]                     # [B']

            val, j = gains.max(dim=0)
            if val.item() > best_gain:
                best_gain = val.item()
                best_i = int(sub[j].item())

        if best_i is None or best_gain <= 0:
            break

        chosen[best_i] = 1.0
        spent += float(costs[best_i].item())

    return chosen

@torch.no_grad()
def ratio_round(benefits, costs, B)->torch.Tensor:
    dev = benefits.device; N = benefits.numel()
    ratio = (benefits+1e-12)/(costs+1e-12)
    order = torch.argsort(ratio, descending=True)
    chosen = torch.zeros(N, dtype=torch.float32, device=dev)
    spent=0.0
    for i in order.tolist():
        c = float(costs[i].item())
        if benefits[i].item()>0 and spent+c<=B:
            chosen[i]=1.0; spent+=c
    return chosen

@torch.no_grad()
def best_singleton(gcn,A_unw,benefits,costs,B,p0=None)->torch.Tensor:
    dev = benefits.device; N = benefits.numel()
    zeros = torch.zeros(N, dtype=torch.float32, device=dev)
    if p0 is None: p0 = predict_probs_zero(gcn, A_unw, dev)
    base = delta_benefit(gcn, A_unw, benefits, zeros, p0=p0).item()
    best_i=None; best_val=-1e18
    for i in range(N):
        c = float(costs[i].item())
        if c > B: continue
        x = zeros.clone(); x[i]=1.0
        ben = delta_benefit(gcn, A_unw, benefits, x, p0=p0).item()
        val = (ben - base) - c
        if val > best_val:
            best_val = val; best_i = i
    chosen = torch.zeros(N, dtype=torch.float32, device=dev)
    if best_i is not None: chosen[best_i]=1.0
    return chosen

def select_with_fallback(gcn,A_unw,benefits,costs,B,p0=None,
                         greedy_batch_cap: int = 8192,
                         greedy_candidate_cap: Optional[int] = None)->torch.Tensor:
    sel = greedy_round(gcn,A_unw,benefits,costs,B,p0=p0,
                       batch_cap=greedy_batch_cap,
                       candidate_cap=greedy_candidate_cap)
    if sel.sum().item()>0: return sel
    sel = ratio_round(benefits,costs,B)
    if sel.sum().item()>0: return sel
    if (costs<=B+1e-12).any().item(): return best_singleton(gcn,A_unw,benefits,costs,B,p0=p0)
    return sel

# ---------------------------- Latent Optimization----------------------------

def infer_profit(
    ae,gcn,A_unw,costs,benefits,B,
    steps=300, lr=0.02, penalty_mu=8.0, device="cpu",
    greedy_batch_cap: int = 8192, greedy_candidate_cap: Optional[int] = None,
    latent_temp: float = 1.0, logit_clamp: float = 20.0,
    mu_under: float = 0.5, target_frac: float = 0.9,
    latent_noise: float = 0.0, warm_recon_steps: int = 0
):
    """
    Latent optimization with optional warm reconstruction and temperatured sigmoid.
    """
    N = A_unw.size(0)
    costs = costs.to(device); benefits = benefits.to(device)
    with torch.no_grad():
        p0 = predict_probs_zero(gcn, A_unw, device)

    # Warm-start latent from a feasible mask via ratio heuristic
    with torch.no_grad():
        x_init = ratio_round(benefits, costs, B).to(device)
        z0 = ae.enc(x_init.unsqueeze(0))
        if latent_noise > 0:
            z0 = z0 + float(latent_noise) * torch.randn_like(z0)

    # Optional: pre-align z toward reconstructing x_init
    if warm_recon_steps and warm_recon_steps > 0:
        z_w = z0.detach().clone().requires_grad_(True)
        opt_w = torch.optim.Adam([z_w], lr=min(0.05, lr))
        for _ in range(int(warm_recon_steps)):
            logits_w = ae.decode_logits(z_w).view(-1)
            logits_w = torch.clamp(logits_w, -float(logit_clamp), float(logit_clamp))
            x_w = torch.sigmoid(logits_w / max(1e-6, float(latent_temp)))
            loss_w = F.binary_cross_entropy(x_w, x_init)
            opt_w.zero_grad()
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_([z_w], max_norm=5.0)
            opt_w.step()
        z0 = z_w.detach()

    z = z0.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)

    for t in range(int(steps)):
        with torch.amp.autocast("cuda", enabled=False):  # keep fp32-stable
            logits = ae.decode_logits(z).view(-1)
            logits = torch.clamp(logits, -float(logit_clamp), float(logit_clamp))
            x_soft = torch.sigmoid(logits / max(1e-6, float(latent_temp)))
            x_soft = torch.clamp(x_soft, 0.0, 1.0)
            x_soft = torch.nan_to_num(x_soft, nan=0.0)

            exp_delta = delta_benefit(gcn, A_unw, benefits, x_soft, p0=p0)
            seed_cost = (costs * x_soft).sum()
            spend = seed_cost
            penalty = budget_penalty_two_sided(
                x_soft, costs, B, mu_over=penalty_mu,
                mu_under=mu_under, target_frac=target_frac
            )
            obj = -(exp_delta - seed_cost - penalty)

        if not torch.isfinite(obj):
            with torch.no_grad():
                z.clamp_(-5, 5)
            for pg in opt.param_groups:
                pg["lr"] = max(pg["lr"] * 0.5, 1e-4)
            continue

        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_([z], max_norm=5.0)
        opt.step()

        if (t+1) % 50 == 0:
            print(f"[Infer step {t+1:3d}] profit={float((exp_delta - seed_cost).detach()):.4e} "
                  f"penalty={float(penalty.detach()):.4e} spend={float(spend.detach()):.2f}/{B}")

    with torch.no_grad():
        dec_scores = ae.decode_logits(z).view(-1)
        dec_scores = torch.sigmoid(dec_scores / max(1e-6, float(latent_temp))).detach().cpu()
        x_bin = select_with_fallback(
            gcn, A_unw, benefits, costs, B, p0=p0,
            greedy_batch_cap=greedy_batch_cap,
            greedy_candidate_cap=greedy_candidate_cap
        ).cpu()
    return x_bin, dec_scores

# ---------------------------- Diagnostics ----------------------------

def demonstrate_nonmonotone(gcn,A_unw,costs,benefits,B,idx2id,order="ratio",
                            out_csv="nonmonotone_log.csv",best_prefix_txt="nonmonotone_best_prefix.txt",
                            order_keys:Optional[torch.Tensor]=None):
    dev = benefits.device; N = benefits.numel()
    with torch.no_grad():
        ratio = (benefits+1e-8)/(costs+1e-8)
        if order=="decoder" and (order_keys is not None) and (len(order_keys)==N):
            keys = order_keys.to(dev)
        elif order=="random":
            keys = torch.rand_like(ratio)
        else:
            keys = ratio
        perm = torch.argsort(keys, descending=True).tolist()

    chosen = torch.zeros(N, dtype=torch.float32, device=dev)
    p0 = predict_probs_zero(gcn, A_unw, dev)
    P = profit_value(gcn, A_unw, benefits, costs, chosen, p0=p0).item()

    best_P, best_step, best_mask = P, 0, chosen.clone()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step","node_id","delta_benefit","cost","delta_profit","profit_after","profit_dropped"])
        step=0
        for i in perm:
            c = float(costs[i].item())
            if (chosen*costs).sum().item() + c > B: continue
            base = delta_benefit(gcn, A_unw, benefits, chosen, p0=p0).item()
            x2 = chosen.clone(); x2[i]=1.0
            ben2 = delta_benefit(gcn, A_unw, benefits, x2, p0=p0).item()
            dben = ben2 - base; dprof = dben - c
            chosen[i]=1.0
            P_new = profit_value(gcn, A_unw, benefits, costs, chosen, p0=p0).item()
            dropped = int(P_new < P); P = P_new; step += 1
            w.writerow([step, idx2id[i], f"{dben:.6f}", f"{c:.6f}", f"{dprof:.6f}", f"{P:.6f}", dropped])
            if P > best_P: best_P, best_step, best_mask = P, step, chosen.clone()
    best_ids = [idx2id[j] for j in torch.where(best_mask>0.5)[0].tolist()]
    with open(best_prefix_txt,"w") as g:
        g.write(f"best_step={best_step}\n"); g.write(f"best_profit={best_P:.6f}\n")
        g.write("node_ids_prefix=" + ",".join(map(str,best_ids)) + "\n")
    return chosen, P

# ---------------------------- Monte Carlo Evaluation ----------------------------

def mc_profit(P_np, benefits_np, costs_np, x_bin_np, R=500, batch=200) -> float:
    N = P_np.shape[0]
    ben = 0.0
    sims = 0
    while sims < R:
        b = min(batch, R - sims)
        for _ in range(b):
            act = simulate_ic_weighted(x_bin_np.astype(np.float32), P_np)
            ben += float((benefits_np * act).sum())
        sims += b
    ben /= R
    return ben - float((costs_np * x_bin_np).sum())

# ---------------------------- Main ----------------------------

def main():
    ap = argparse.ArgumentParser(description="Profit-Aware DeepIM (AMP-safe, batched-greedy, timings)")
    ap.add_argument("--graph_txt", type=str, required=True)
    ap.add_argument("--benefit_txt", type=str, required=True)
    ap.add_argument("--cost_txt", type=str, required=True)
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--budgets", type=str, default=None)
    ap.add_argument("--outdir", type=str, default="runs")

    # Training data / model
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--cascades", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    ap.add_argument("--gcn_hidden", type=int, default=128, help="Hidden size of GCN (reduce to save VRAM)")

    # Exec / perf
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu","cuda"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--diagnose", type=int, default=1)
    ap.add_argument("--order", type=str, default="ratio", choices=["ratio","decoder","random"])
    ap.add_argument("--mc_runs", type=int, default=500)
    ap.add_argument("--mc_jobs", type=int, default=0)
    ap.add_argument("--mc_batch", type=int, default=200)
    ap.add_argument("--mc_backend", type=str, default="threads")
    ap.add_argument("--max_threads", type=int, default=0)

    # performance toggles
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--fused_opt", type=int, default=1)
    ap.add_argument("--tf32", type=int, default=1, help="Enable TF32 matmul/conv on Ampere+")
    ap.add_argument("--compile", type=int, default=0, help="torch.compile the GCN if PyTorch>=2.0")

    # batched greedy knobs
    ap.add_argument("--greedy_batch_cap", type=int, default=8192, help="Candidates per greedy round chunk")
    ap.add_argument("--greedy_candidate_cap", type=int, default=0, help="Prefilter top-K candidates by ratio per round (0=off)")

    # Inference/latent optimization knobs (NEW)
    ap.add_argument("--latent_lr", type=float, default=0.02, help="Latent optimizer learning rate")
    ap.add_argument("--latent_steps", type=int, default=300, help="Latent optimizer steps")
    ap.add_argument("--latent_temp", type=float, default=1.0, help="Temperature for sigmoid(logits/temp)")
    ap.add_argument("--logit_clamp", type=float, default=20.0, help="Clamp |logits| to this value before sigmoid")
    ap.add_argument("--latent_noise", type=float, default=0.0, help="Std of Gaussian noise added to z0")
    ap.add_argument("--warm_recon_steps", type=int, default=0, help="Pre-steps to reconstruct ratio warm-start")

    # Two-sided penalty knobs (NEW)
    ap.add_argument("--mu_under", type=float, default=0.5, help="Underspend penalty weight")
    ap.add_argument("--target_frac", type=float, default=0.9, help="Underspend target fraction of B")
    ap.add_argument("--penalty_mu", type=float, default=8.0, help="Overspend penalty weight")

    args = ap.parse_args()

    if args.max_threads>0:
        torch.set_num_threads(args.max_threads)
        os.environ["OMP_NUM_THREADS"] = str(args.max_threads)

    # New TF32 controls (PyTorch ≥ 2.9); fall back silently on older versions
    try:
        if args.tf32:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            torch.backends.cudnn.conv.fp32_precision = "tf32"
        else:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
    except Exception:
        pass

    set_seed(args.seed)

    device = "cuda" if (args.device=="cuda" and torch.cuda.is_available()) else "cpu"
    amp_on = bool(args.amp and device=="cuda")
    print(f"Using device: {device}  |  AMP={amp_on}  |  joblib=False")

    # Load data
    P_np, A_unw_np, id2idx, idx2id = load_graph_file(args.graph_txt)
    ben_dict = load_dict_file(args.benefit_txt)
    cost_dict = load_dict_file(args.cost_txt)

    cov = check_dict_coverage(id2idx, ben_dict, cost_dict)
    print(f"[data] Nodes={cov['N']}  benefit_coverage={cov['benefit_coverage']:.3f}  cost_coverage={cov['cost_coverage']:.3f}")

    N = A_unw_np.shape[0]
    benefits_np = np.zeros(N, dtype=np.float32)
    costs_np = np.zeros(N, dtype=np.float32)
    for nid, idx in id2idx.items():
        benefits_np[idx] = float(ben_dict.get(nid, 0.0))
        costs_np[idx] = float(cost_dict.get(nid, 1.0))
    min_cost = float(costs_np.min())
    n_bpos = int((benefits_np>0).sum())
    print(f"[data] min_cost={min_cost:.6f}  nodes_with_positive_benefit={n_bpos}")

    # tensors
    A_unw_t = torch.from_numpy(A_unw_np).float().to(device)
    benefits_t = torch.from_numpy(benefits_np).float().to(device)
    costs_t = torch.from_numpy(costs_np).float().to(device)

    budgets = parse_budgets(args.budget, args.budgets)
    ensure_dir(args.outdir)

    results_csv_path = os.path.join(args.outdir, "results.csv")
    new_header, _ = maybe_upgrade_results_csv(results_csv_path)

    # If still no header (e.g., couldn't open/upgrade), create afresh
    if not os.path.exists(results_csv_path):
        with open(results_csv_path, "w", newline="") as agg:
            w = csv.writer(agg); w.writerow(new_header)

    for B in budgets:
        run_dir = os.path.join(args.outdir, f"B{int(B) if float(B).is_integer() else B}")
        ensure_dir(run_dir)
        print(f"\n========== Running budget B = {B} (outputs -> {run_dir}) ==========")
        if B < min_cost - 1e-12:
            print(f"NOTE: Budget {B} < min individual cost {min_cost:.6f} → no feasible seed (we still train).")

        budget_t0 = perf_counter()

        # Cascades
        print("Generating supervised cascades...")
        casc_t0 = perf_counter()
        X_np, Y_np = make_training_cascades_real(P_np, A_unw_np, costs_np, B, args.cascades, seed=args.seed)
        casc_t1 = perf_counter()
        cascades_time_sec = casc_t1 - casc_t0
        X = torch.from_numpy(X_np).float()
        Y = torch.from_numpy(Y_np).float()

        # Train
        print("Training models...")
        train_t0 = perf_counter()
        mcfg = ModelConfig(epochs=args.epochs, gcn_hidden=args.gcn_hidden, batch_size=args.batch_size)
        ae, gcn = train_models(A_unw_t, X, Y, mcfg, device=device,
                               amp_on=amp_on, fused_opt=bool(args.fused_opt and device=="cuda"))
        train_t1 = perf_counter()
        train_time_sec = train_t1 - train_t0

        # Optional compile
        if args.compile:
            try:
                gcn = torch.compile(gcn, mode="reduce-overhead")
                print("[perf] torch.compile enabled for GCN")
            except Exception as e:
                print(f"[perf] torch.compile not available/failed: {e}")

        # Inference (+ timing)
        print("Running profit-aware inference...")
        infer_t0 = perf_counter()
        x_bin_t, dec_scores = infer_profit(
            ae, gcn, A_unw_t, costs_t, benefits_t,
            B=B, steps=int(args.latent_steps), lr=float(args.latent_lr),
            penalty_mu=float(args.penalty_mu), device=device,
            greedy_batch_cap=max(1, int(args.greedy_batch_cap)),
            greedy_candidate_cap=(None if args.greedy_candidate_cap<=0 else int(args.greedy_candidate_cap)),
            latent_temp=float(args.latent_temp),
            logit_clamp=float(args.logit_clamp),
            mu_under=float(args.mu_under),
            target_frac=float(args.target_frac),
            latent_noise=float(args.latent_noise),
            warm_recon_steps=int(args.warm_recon_steps)
        )
        infer_t1 = perf_counter()
        inference_select_time_sec = infer_t1 - infer_t0

        eval_t0 = perf_counter()
        with torch.no_grad():
            p0 = predict_probs_zero(gcn, A_unw_t, device)
            sel_mask_t = x_bin_t.to(costs_t.dtype).to(costs_t.device)
            profit_model = float(profit_value(gcn, A_unw_t, benefits_t, costs_t, sel_mask_t, p0=p0).item())
        eval_t1 = perf_counter()
        model_profit_eval_time_sec = eval_t1 - eval_t0

        # Legacy field: gcn_pred_time_sec == selection + model eval
        gcn_pred_time_sec = inference_select_time_sec + model_profit_eval_time_sec

        # Totals for logging
        gcn_profit_total_time_sec = cascades_time_sec + train_time_sec + inference_select_time_sec + model_profit_eval_time_sec

        # Totals
        total_cost = float((costs_t * sel_mask_t).sum().item())
        total_benefit_seeds = float((benefits_t * sel_mask_t).sum().item())
        remaining_budget = float(B - total_cost)
        sel = torch.where(x_bin_t > 0.5)[0].cpu().numpy()
        sel_ids = [idx2id[int(i)] for i in sel.tolist()]
        profit_seeds_only = total_benefit_seeds - total_cost

        mc_t0 = perf_counter()
        profit_mc = float(mc_profit(P_np, benefits_np, costs_np, x_bin_t.cpu().numpy(),
                                    R=args.mc_runs, batch=args.mc_batch))
        mc_t1 = perf_counter()

        budget_t1 = perf_counter()
        end_to_end_budget_time_sec = budget_t1 - budget_t0

        print(f"\nSelected |S*| = {len(sel)} nodes under budget {B}")
        print(f"Budget used (exact): {total_cost:.4f}  |  Remaining: {remaining_budget:.4f}")
        print(f"Total benefit (seeds only): {total_benefit_seeds:.4f}")
        print(f"Seeds-only profit (conservative): {profit_seeds_only:.4f}")
        print(f"Model-predicted profit (GCN, Δ): {profit_model:.4f}  (gcn_pred_time={gcn_pred_time_sec:.3f}s)")
        print(f"MC profit (IC, R={args.mc_runs}): {profit_mc:.4f}")
        print("First 20 selected node IDs:", sel_ids[:20])
        print(f"[timings] cascades={cascades_time_sec:.3f}s | train={train_time_sec:.3f}s | "
              f"select={inference_select_time_sec:.3f}s | eval={model_profit_eval_time_sec:.3f}s | "
              f"GCN_total={gcn_profit_total_time_sec:.3f}s | end_to_end={end_to_end_budget_time_sec:.3f}s "
              f"(MC_only={mc_t1 - mc_t0:.3f}s)")

        # Save per-budget files
        with open(os.path.join(run_dir, "selected_seeds.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["node_id","cost","benefit"])
            for i in sel.tolist():
                w.writerow([idx2id[int(i)], float(costs_np[int(i)]), float(benefits_np[int(i)])])
        with open(os.path.join(run_dir, "summary.txt"), "w") as f:
            f.write(f"Budget: {B}\n")
            f.write(f"Seed set size: {len(sel)}\n")
            f.write("Seed set (node_ids): " + ",".join(map(str, sel_ids)) + "\n")
            f.write(f"Budget used: {total_cost:.6f}\n")
            f.write(f"Remaining budget: {remaining_budget:.6f}\n")
            f.write(f"Total benefit (seeds only): {total_benefit_seeds:.6f}\n")
            f.write(f"Seeds-only profit (conservative): {profit_seeds_only:.6f}\n")
            f.write(f"Model-predicted profit (GCN, Δ): {profit_model:.6f}\n")
            f.write(f"MC profit (IC, R={args.mc_runs}): {profit_mc:.6f}\n")
            f.write(f"Timings (s): casc={cascades_time_sec:.6f}, train={train_time_sec:.6f}, "
                    f"select={inference_select_time_sec:.6f}, eval={model_profit_eval_time_sec:.6f}, "
                    f"gcn_total={gcn_profit_total_time_sec:.6f}, end_to_end={end_to_end_budget_time_sec:.6f}\n")

        # Append aggregate to results.csv (with timings appended)
        with open(results_csv_path, "a", newline="") as agg:
            wr = csv.writer(agg)
            wr.writerow([
                B, len(sel), "|".join(map(str, sel_ids)),
                f"{total_cost:.6f}", f"{remaining_budget:.6f}",
                f"{profit_seeds_only:.6f}", f"{profit_model:.6f}",
                f"{profit_mc:.6f}", f"{gcn_pred_time_sec:.6f}",
                f"{cascades_time_sec:.6f}", f"{train_time_sec:.6f}",
                f"{inference_select_time_sec:.6f}", f"{model_profit_eval_time_sec:.6f}",
                f"{gcn_profit_total_time_sec:.6f}", f"{end_to_end_budget_time_sec:.6f}",
            ])

        # Diagnostics
        if args.diagnose:
            print(f"\n[Diagnostics] Forced-order packing to DEMO non-monotone profit (order={args.order})")
            nonmono_csv = os.path.join(run_dir, "nonmonotone_log.csv")
            best_prefix_txt = os.path.join(run_dir, "nonmonotone_best_prefix.txt")
            chosen_d, P_d = demonstrate_nonmonotone(
                gcn, A_unw_t, costs_t, benefits_t, B, idx2id,
                order=args.order, out_csv=nonmono_csv,
                best_prefix_txt=best_prefix_txt, order_keys=dec_scores)
            print(f"Forced-order final profit (Δ): {P_d:.6f} (see logs)")

        assert total_cost <= B + 1e-6, "Final seed set exceeded the budget!"

    print("\nAll requested budget runs finished.")

if __name__ == "__main__":
    main()
