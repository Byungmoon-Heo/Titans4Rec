
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import vmap, functional_call, grad

def l2_normalize(x, dim=-1, eps=1e-6):
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)

class SepConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 3, use_pointwise: bool = True):
        super().__init__()
        assert kernel_size >= 1 and kernel_size % 2 == 1, "kernel_size must be odd >=1"
        pad = (kernel_size - 1) // 2
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=d_model, bias=True)
        self.pw = nn.Conv1d(d_model, d_model, kernel_size=1, bias=True) if use_pointwise else None

    def forward(self, x_bt_d: torch.Tensor) -> torch.Tensor:
        x = x_bt_d.transpose(1, 2)   
        x = self.dw(x)
        if self.pw is not None:
            x = self.pw(x)
        x = x.transpose(1, 2)        
        return x


class MemBlock(nn.Module):
    def __init__(self, d, expand=4):
        super().__init__()
        self.ln   = nn.LayerNorm(d)
        self.fc1  = nn.Linear(d, d*expand)
        self.act  = nn.SiLU()
        self.fc2  = nn.Linear(d*expand, d)
    def forward(self, x):
        h = self.ln(x); h = self.fc1(h); h = self.act(h); h = self.fc2(h)
        return x + h

class NeuralMemoryModule(nn.Module):
    def __init__(self, d_model: int, depth: int = 2, mem_dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.depth = max(1, depth)

        blocks = []
        for _ in range(max(0, self.depth)):
            blocks.append(MemBlock(d_model))
        blocks.append(nn.Linear(d_model, d_model))
        self.memory_net = nn.Sequential(*blocks)

        self.ctx_norm = nn.LayerNorm(d_model)

        self.theta_net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 4 * d_model), nn.SiLU(), nn.Linear(4 * d_model, 1), nn.Sigmoid()
        )
        self.eta_net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 4 * d_model), nn.SiLU(), nn.Linear(4 * d_model, 1), nn.Sigmoid()
        )

    def base_param_dict(self):
        return {k: p for k, p in self.memory_net.named_parameters()}

    def make_batched_fast(self, B: int):
        fast = {}
        S = {}
        for k, p in self.memory_net.named_parameters():
            bat = p.unsqueeze(0).expand(B, *p.shape).clone().requires_grad_(True)
            fast[k] = bat
            S[k] = torch.zeros_like(bat)
        return fast, S

    @staticmethod
    def _read_single(memory_net, params_single, q_single):
        out = functional_call(memory_net, params_single, (q_single.unsqueeze(0),))
        return out.squeeze(0)

    def read_batched(self, q: torch.Tensor, fast_params_batched: dict):
        def body(params_single, q_single):
            return self._read_single(self.memory_net, params_single, q_single)
        return vmap(body, in_dims=(0, 0))(fast_params_batched, q)

    def read_tokens_batched(self, q_tokens, fast_params_batched, chunk_len: int = 64):
        B, L, D = q_tokens.shape

        def per_sample(params_single, q_seq):
            if chunk_len is None or chunk_len <= 0 or chunk_len >= q_seq.size(0):
                return functional_call(self.memory_net, params_single, (q_seq,))
            else:
                outs = []
                for s in range(0, q_seq.size(0), chunk_len):
                    e = min(s + chunk_len, q_seq.size(0))
                    q_chunk = q_seq[s:e]             
                    out_chunk = functional_call(self.memory_net, params_single, (q_chunk,))
                    outs.append(out_chunk)
                return torch.cat(outs, dim=0)       

        return vmap(per_sample, in_dims=(0, 0))(fast_params_batched, q_tokens)

    def assoc_loss_single(self, params_single: dict, k_single: torch.Tensor, v_single: torch.Tensor):
        preds = functional_call(self.memory_net, params_single, (k_single,))
        return F.mse_loss(preds, v_single, reduction="mean")

    def grads_wrt_params_batched(self, fast_params_batched: dict, keys: torch.Tensor, values: torch.Tensor):
        meta_flag   = bool(getattr(self, "enable_meta_graph", False))
        retain_flag = bool(getattr(self, "retain_graph_during_ttu", False))

        def per_sample_forward(params_single, k_single):
            return functional_call(self.memory_net, params_single, (k_single,))
        preds_batched = vmap(per_sample_forward, in_dims=(0, 0))(fast_params_batched, keys)  

        loss_vec = F.mse_loss(preds_batched, values, reduction='none')    
        loss_per_sample = loss_vec.mean(dim=(1, 2))                       
        loss = loss_per_sample.sum()                                      

        grads_tuple = torch.autograd.grad(
            loss,
            tuple(fast_params_batched.values()),
            retain_graph=retain_flag,
            create_graph=meta_flag,
            allow_unused=False,
        )

        grads_batched = {k: g for (k, g) in zip(fast_params_batched.keys(), grads_tuple)}
        return grads_batched

    def meta_update_batched(self, fast_params_batched: dict, S_batched: dict,
                            alpha: torch.Tensor, theta: torch.Tensor, eta: torch.Tensor,
                            keys: torch.Tensor, values: torch.Tensor):
        grads_batched = self.grads_wrt_params_batched(fast_params_batched, keys, values)

        new_fast, new_S = {}, {}
        for name, W in fast_params_batched.items():
            g = grads_batched[name]      
            S_prev = S_batched[name]     

            view_shape = (alpha.shape[0],) + (1,) * (W.dim() - 1)
            a  = alpha.view(view_shape)
            th = theta.view(view_shape)
            et = eta.view(view_shape)

            S_t = et * S_prev - th * g
            W_t = (1.0 - a) * W + S_t

            new_S[name]   = S_t
            new_fast[name]= W_t

        return new_fast, new_S

    def assoc_grad_norm_batched(self, fast_params_batched: dict, keys: torch.Tensor, values: torch.Tensor):
        def per_sample_loss(params_single: dict, k_single: torch.Tensor, v_single: torch.Tensor):
            preds = functional_call(self.memory_net, params_single, (k_single,))
            return F.mse_loss(preds, v_single, reduction="mean")
        grad_wrt_k = grad(per_sample_loss, argnums=1)
        gk = vmap(grad_wrt_k, in_dims=(0, 0, 0))(fast_params_batched, keys, values)
        return gk.norm(dim=-1).mean(dim=-1)  

def causal_mask(L, device):
    return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

def sliding_window_mask(L, prefix_len, span, device):
    m = torch.ones(L, L, device=device, dtype=torch.bool)
    for i in range(L):
        start = 0 if i < prefix_len else max(0, i - span + 1)
        m[i, start:i+1] = False
        if i >= prefix_len and prefix_len > 0:
            m[i, :prefix_len] = False
    for i in range(L):
        m[i, i+1:] = True
    return m

class MemoryAsGatingModule(nn.Module):
    def __init__(self, d_model, depth, n_persistent, window_size=0,
                 dropout=0.1, n_heads=4, mem_dropout=0.0,
                 test_time_update=True, meta_backprop=True,
                 conv_kernel_size=3, conv_use_pointwise=True,
                 ttu_chunk_len: int = 128,
                 mem_read_chunk_len: int = 128):
        super().__init__()
        self.d_model = int(d_model); self.depth = int(depth)
        self.n_persistent = int(n_persistent)
        self.swa_span = int(window_size)  
        self.test_time_update = bool(test_time_update)
        self.meta_backprop = bool(meta_backprop)

        self.ttu_chunk_len = int(ttu_chunk_len)
        self.mem_read_chunk_len = int(mem_read_chunk_len)

        self.long_mem = NeuralMemoryModule(d_model, depth, mem_dropout=mem_dropout)
        for p in self.long_mem.memory_net.parameters():
            p.requires_grad_(False)

        if self.n_persistent > 0:
            self.persistent = nn.Parameter(torch.randn(self.n_persistent, d_model) * 0.02)
        else:
            self.register_parameter("persistent", None)

        self.W_K  = nn.Linear(d_model, d_model)
        self.W_V  = nn.Linear(d_model, d_model)
        self.W_Qm = nn.Linear(d_model, d_model) 

        self.conv_qm = SepConv1d(d_model, kernel_size=conv_kernel_size, use_pointwise=conv_use_pointwise)
        self.conv_k  = SepConv1d(d_model, kernel_size=conv_kernel_size, use_pointwise=conv_use_pointwise)
        self.conv_v  = SepConv1d(d_model, kernel_size=conv_kernel_size, use_pointwise=conv_use_pointwise)

        self.gate_net = nn.Sequential(
                            nn.Linear(2 * d_model, 4 * d_model),
                            nn.Linear(4 * d_model, d_model),
                            nn.Sigmoid() # nn.Silu()
                        )
        
        self.alpha_head = nn.Sequential(nn.LayerNorm(d_model), 
                                        nn.Linear(d_model, 4 * d_model),
                                        nn.SiLU(), 
                                        nn.Linear(4 * d_model, 1),
                                        nn.Sigmoid()
                                        )

        assert self.d_model % int(n_heads) == 0
        self.attn = nn.MultiheadAttention(d_model, num_heads=int(n_heads), batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)


        self.core_norm = nn.LayerNorm(d_model)
        self.mem_norm  = nn.LayerNorm(d_model)

        self._cache = None 

    def forward(self, x):
        B, S, D = x.size()

        self.long_mem.enable_meta_graph = bool(self.meta_backprop and self.training)
        fast_params, S_buf = self.long_mem.make_batched_fast(B)
        
        parts = []
        if self.n_persistent > 0:
            parts.append(self.persistent.unsqueeze(0).expand(B, -1, -1))
        parts.append(x)
        inp_seq = torch.cat(parts, dim=1)
        P = self.n_persistent
        L = P + S

        if self.swa_span > 0:
            mask = sliding_window_mask(L, prefix_len=P, span=self.swa_span, device=x.device)
        else:
            mask = causal_mask(L, x.device)
        y_core, _ = self.attn(inp_seq, inp_seq, inp_seq, attn_mask=mask)
        y_core = self.dropout(y_core)
        y_core = self.out_norm(y_core + inp_seq)
        y_core_tokens = y_core[:, P:, :] 

        q_mem_full = l2_normalize(self.conv_qm(self.W_Qm(inp_seq)), dim=-1) 
        q_seq_only = q_mem_full[:, P:, :] 

        C = max(1, self.ttu_chunk_len)
        out_chunks = []

        do_update = (self.training or self.test_time_update) and S > 0

        for s in range(0, S, C):
            e = min(s + C, S)

            q_chunk = q_seq_only[:, s:e, :] 
            mem_chunk = self.long_mem.read_tokens_batched(
                q_chunk, fast_params, chunk_len=self.mem_read_chunk_len
            )

            y_core_chunk = y_core_tokens[:, s:e, :] 
            y_core_chunk = self.core_norm(y_core_chunk)
            mem_chunk = self.mem_norm(mem_chunk)

            g_in = torch.cat([y_core_chunk, mem_chunk.detach()], dim=-1) 
            
            gate_chunk = self.gate_net(g_in)                              
            out_chunk = gate_chunk * y_core_chunk + (1.0 - gate_chunk) * mem_chunk
            out_chunks.append(out_chunk)

            if do_update:
                with torch.enable_grad():
                    inp_seq_local = inp_seq[:, P + s:P + e, :].detach() 
                    q_ctx_local   = q_seq_only[:, s:e, :].detach()      
                    keys   = l2_normalize(self.conv_k(self.W_K(inp_seq_local)), dim=-1)  
                    values = self.conv_v(self.W_V(inp_seq_local))                        

                    ctx_q  = l2_normalize(q_ctx_local.mean(dim=1), dim=-1)               
                    ctx_m  = self.long_mem.read_batched(ctx_q, fast_params)              

                    if self.meta_backprop and self.training:
                        theta = self.long_mem.theta_net(ctx_m).squeeze(-1)  
                        eta   = self.long_mem.eta_net(ctx_m).squeeze(-1)   
                        alpha = self.alpha_head(ctx_m).squeeze(-1)         
                    else:
                        with torch.no_grad():
                            theta = self.long_mem.theta_net(ctx_m).squeeze(-1)
                            eta   = self.long_mem.eta_net(ctx_m).squeeze(-1)
                            alpha = self.alpha_head(ctx_m).squeeze(-1)

                    need_retain = bool(self.meta_backprop and self.training and (e < S))
                    self.long_mem.retain_graph_during_ttu = need_retain

                    fast_params, S_buf = self.long_mem.meta_update_batched(
                        fast_params, S_buf, alpha, theta, eta, keys, values
                    )

                    if not self.meta_backprop:
                        fast_params = {k: v.detach().requires_grad_(True) for k, v in fast_params.items()}
                        S_buf      = {k: v.detach() for k, v in S_buf.items()}
        
        out = torch.cat(out_chunks, dim=1) if len(out_chunks) > 0 else y_core_tokens
       
        self.long_mem.retain_graph_during_ttu = False
        return out



# ---------------------------
# Factory
# ---------------------------
def get_memory_module(
    d_model: int,
    depth: int,
    variant: str = 'MAG',
    n_persistent: int = 8,
    n_long: int = 1,
    window_size: int = 100,
    dropout: float = 0.1,
    n_heads: int = 4,
    mem_dropout: float = 0.0,
    test_time_update: bool = True,
    meta_backprop: bool = True,
    truncate_windows: int = 0,
    conv_kernel_size: int = 3,
    conv_use_pointwise: bool = True,
    ttu_chunk_len: int = 32,
    mem_read_chunk_len: int = 32,
    **kwargs
):
    if variant == 'MAG':
        return MemoryAsGatingModule(
            d_model, depth, n_persistent, window_size, dropout, n_heads,
            mem_dropout, test_time_update, meta_backprop,
            conv_kernel_size, conv_use_pointwise, ttu_chunk_len, mem_read_chunk_len
        )
