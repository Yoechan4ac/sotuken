"""Raw whole-CT VQ and unconditional/Top-conditioned PixelSNAIL."""
import functools
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from vqvae import VQVAE
from pixelsnail import PixelSNAIL, shift_down, shift_right
import json
from pathlib import Path
import numpy as np
from torch import nn


SPEC = json.loads(Path(__file__).with_name("config.json").read_text())
class StableEMA(nn.Module):
    def __init__(self, dim=64, n_embed=512, decay=.99):
        super().__init__()
        self.dim, self.n_embed, self.decay = dim, n_embed, decay
        for name in ("embed", "embed_avg"):
            self.register_buffer(name, torch.zeros(dim, n_embed))
        self.register_buffer("cluster_size", torch.zeros(n_embed))
        for name in ("last_seen", "actual_hits", "window_hits"):
            self.register_buffer(name, torch.zeros(n_embed, dtype=torch.int64))
        self.register_buffer("updates", torch.zeros((), dtype=torch.int64))
        self.register_buffer("replacements", torch.zeros((), dtype=torch.int64))
        self.register_buffer("initialized", torch.tensor(False))
        self.last_batch_unique = 0

    @torch.no_grad()
    def initialize(self, centers, counts, batch_positions):
        centers = torch.as_tensor(centers, dtype=self.embed.dtype, device=self.embed.device)
        counts = torch.as_tensor(counts, dtype=self.cluster_size.dtype, device=self.embed.device)
        if centers.shape != (self.n_embed, self.dim) or counts.shape != (self.n_embed,):
            raise ValueError("Initialization shape mismatch")
        if not torch.isfinite(centers).all() or not torch.isfinite(counts).all() or (counts < 0).any() or counts.sum() <= 0:
            raise ValueError("Invalid initialization")
        mass = counts.clamp_min(1e-3)
        mass = mass / mass.sum() * batch_positions
        self.embed.copy_(centers.T)
        self.cluster_size.copy_(mass)
        self.embed_avg.copy_(centers.T * mass[None])
        self.initialized.fill_(True)

    def embed_code(self, ids):
        return F.embedding(ids, self.embed.T)

    def forward(self, x):
        if not bool(self.initialized):
            raise RuntimeError("Data-dependent codebook initialization required")
        flat = x.reshape(-1, self.dim)
        distances = flat.square().sum(1, keepdim=True) - 2 * flat @ self.embed + self.embed.square().sum(0)
        ids = distances.argmin(1)
        quantized = self.embed_code(ids).reshape_as(x)
        if self.training:
            with torch.no_grad():
                self.updates.add_(1)
                step = int(self.updates)
                counts = torch.bincount(ids, minlength=self.n_embed)
                sums = torch.zeros_like(self.embed).index_add_(1, ids, flat.detach().T)
                self.cluster_size.mul_(self.decay).add_(counts, alpha=1-self.decay)
                self.embed_avg.mul_(self.decay).add_(sums, alpha=1-self.decay)
                observed = counts > 0
                # Do not divide a never-observed random accumulator by epsilon.
                self.embed[:, observed] = self.embed_avg[:, observed] / self.cluster_size[observed].clamp_min(1e-8)
                self.last_seen[observed] = step
                self.actual_hits.add_(counts)
                self.window_hits.add_(counts)
                self.last_batch_unique = int(observed.sum())
                if step % SPEC["replacement_interval"] == 0 and step <= SPEC["replacement_final_update"]:
                    stale = ((step-self.last_seen) >= SPEC["dead_after_updates"]).nonzero().flatten()
                    limit = min(len(stale), SPEC["maximum_replacements_each_interval"], len(flat))
                    errors = (flat.detach()-quantized.detach().reshape_as(flat)).square().sum(1)
                    candidates = errors.argsort(descending=True)
                    chosen = []
                    for index in candidates[:max(64, limit)].tolist():
                        vector = flat[index].detach()
                        if float(errors[index]) <= 1e-12:
                            break
                        if not chosen or all(not torch.equal(vector, other) for other in chosen):
                            chosen.append(vector)
                        if len(chosen) >= limit:
                            break
                    if limit and chosen:
                        dead = stale[:len(chosen)]
                        vectors = torch.stack(chosen).T
                        mass = self.cluster_size.mean().clamp_min(.1)
                        self.embed[:, dead] = vectors
                        self.embed_avg[:, dead] = vectors * mass
                        self.cluster_size[dead] = mass
                        self.last_seen[dead] = step
                        self.replacements.add_(len(dead))
                        # No actual/window hit is added for a replacement.
        commitment = (quantized.detach()-x).square().mean()
        return x+(quantized-x).detach(), commitment, ids.reshape(x.shape[:-1])


def fit_centers(vectors, count, seed):
    vectors = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all() or len(np.unique(vectors, axis=0)) < count:
        raise ValueError("Not enough distinct finite training features for codebook initialization")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        from sklearn.cluster import MiniBatchKMeans
        fit = MiniBatchKMeans(n_clusters=count, batch_size=SPEC["kmeans_batch_size"],
                             max_iter=SPEC["kmeans_max_iter"], n_init=1,
                             reassignment_ratio=0., random_state=seed).fit(vectors)
        counts = np.bincount(fit.predict(vectors), minlength=count)
    return fit.cluster_centers_, counts




def recompute(module, *args, enabled=False, **kwargs):
    if enabled and torch.is_grad_enabled():
        return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
    return module(*args, **kwargs)


class WholeVQ(VQVAE):
    def __init__(self, checkpointing=True, channel=None, residual=None, embed_dim=None, n_embed=None):
        super().__init__(in_channel=1, channel=channel or SPEC["vq_channel"],
                         n_res_block=SPEC["vq_residual_blocks"], n_res_channel=residual or SPEC["vq_residual_channel"],
                         embed_dim=embed_dim or SPEC["embedding_dimension"], n_embed=n_embed or SPEC["codebook_size"],
                         bottom_stride=SPEC["bottom_stride"], top_stride=SPEC["top_stride"])
        self.quantize_t = StableEMA(self.quantize_t.dim, self.n_embed)
        self.quantize_b = StableEMA(self.quantize_b.dim, self.n_embed)
        self.checkpointing = checkpointing

    def padded(self, x):
        height, width = x.shape[-2:]
        self._decode_shape = (height, width)
        divisor = SPEC["bottom_stride"] * SPEC["top_stride"]
        dh, dw = (-height) % divisor, (-width) % divisor
        return F.pad(x, (dw//2, dw-dw//2, dh//2, dh-dh//2))

    def encode(self, x):
        x = self.padded(x)
        active = self.checkpointing and self.training
        bottom = recompute(self.enc_b, x, enabled=active)
        top = recompute(self.enc_t, bottom, enabled=active)
        qt, dt, it = self.quantize_t(self.quantize_conv_t(top).permute(0, 2, 3, 1))
        qt = qt.permute(0, 3, 1, 2)
        decoded_top = recompute(self.dec_t, qt, enabled=active)
        qb, db, ib = self.quantize_b(self.quantize_conv_b(torch.cat((decoded_top, bottom), 1)).permute(0, 2, 3, 1))
        return qt, qb.permute(0, 3, 1, 2), dt+db, it, ib

    def decode(self, qt, qb):
        latent = torch.cat((self.upsample_t(qt), qb), 1)
        pixels = recompute(self.dec, latent, enabled=self.checkpointing and self.training)
        height, width = getattr(self, "_decode_shape", (SPEC["image_size"], SPEC["image_size"]))
        y, x = (pixels.shape[-2]-height)//2, (pixels.shape[-1]-width)//2
        if min(y, x) < 0:
            raise RuntimeError("Decoded frame is smaller than requested image")
        return pixels[..., y:y+height, x:x+width]

    def continuous(self, x, level):
        x = self.padded(x)
        bottom = self.enc_b(x)
        top = self.quantize_conv_t(self.enc_t(bottom)).permute(0, 2, 3, 1)
        if level == "top":
            return top
        qt = self.quantize_t(top)[0].permute(0, 3, 1, 2)
        return self.quantize_conv_b(torch.cat((self.dec_t(qt), bottom), 1)).permute(0, 2, 3, 1)

    def forward_with_top_auxiliary(self, x):
        qt, qb, commitment, _, _ = self.encode(x)
        full = self.decode(qt, qb)
        top_only = self.decode(qt, torch.zeros_like(qb))
        grid = qt.shape[-2:]
        coarse_prediction = F.adaptive_avg_pool2d(top_only, grid)
        coarse_target = F.adaptive_avg_pool2d(x.detach(), grid)
        return full, commitment, coarse_prediction, coarse_target


@torch.no_grad()
def initialize_vq(model, train, batch_size=8):
    model.eval()
    generator = torch.Generator().manual_seed(SPEC["initialization_seed"])
    selected = torch.randperm(len(train), generator=generator)[:SPEC["initialization_images"]]
    info = dict(train_indices=selected.tolist(), development_used=False, layers={})
    device = next(model.parameters()).device
    for level, quantizer, grid in (("top", model.quantize_t, SPEC["top_grid"]), ("bottom", model.quantize_b, SPEC["bottom_grid"])):
        features = []
        for ids in selected.split(batch_size):
            x = torch.as_tensor(train[ids.numpy()].copy(), device=device).float()/255
            features.append(model.continuous(x, level).reshape(-1, quantizer.dim).cpu())
        vectors = torch.cat(features)
        if len(vectors) > SPEC["initialization_max_vectors"]:
            vectors = vectors[torch.randperm(len(vectors), generator=generator)[:SPEC["initialization_max_vectors"]]]
        centers, counts = fit_centers(vectors.numpy(), quantizer.n_embed, SPEC["initialization_seed"]+grid)
        quantizer.initialize(centers, counts, batch_size*grid*grid)
        info["layers"][level] = dict(vectors=len(vectors), assigned_initial_centroids=int((counts > 0).sum()),
                                    actual_training_hits=int(quantizer.actual_hits.sum()))
    return info


class WholePrior(PixelSNAIL):
    def __init__(self, level, checkpointing=True, channel=None, residual=None, blocks=None,
                 residuals=None, outputs=None, conditions=None, condition_channel=None, dropout=None,
                 n_embed=None, grid=None):
        if level not in ("top", "bottom"):
            raise ValueError("Expected top or bottom")
        top = level == "top"
        width = channel or SPEC["prior_channel"]
        super().__init__([grid or SPEC["top_grid" if top else "bottom_grid"]]*2, n_embed or SPEC["codebook_size"], width, 5,
                         blocks if blocks is not None else SPEC["prior_blocks"],
                         residuals if residuals is not None else SPEC["prior_residuals_each"],
                         residual or SPEC["prior_residual_channel"], attention=top,
                         dropout=SPEC["prior_dropout"] if dropout is None else dropout,
                         n_cond_res_block=0 if top else (SPEC["bottom_condition_blocks"] if conditions is None else conditions),
                         cond_res_channel=0 if top else (condition_channel or SPEC["bottom_condition_channel"]),
                         n_out_res_block=(SPEC["top_output_blocks"] if outputs is None else outputs) if top else 0)
        self.level, self.checkpointing = level, checkpointing
        self.out[-2].inplace = False

    def forward(self, ids, condition=None, cache=None):
        if (self.level == "top" and condition is not None) or (self.level == "bottom" and condition is None):
            raise ValueError("Only Bottom accepts/requires Top codes; no CT/mask conditioning")
        if not self.training or not torch.is_grad_enabled() or not self.checkpointing:
            return super().forward(ids, condition=condition, cache=cache)
        if tuple(ids.shape[-2:]) != tuple(self.background.shape[-2:]):
            raise ValueError("Training requires the full code grid")
        onehot = F.one_hot(ids, self.n_class).permute(0, 3, 1, 2).to(self.background.dtype)
        out = shift_down(self.horizontal(onehot))+shift_right(self.vertical(onehot))
        background = self.background.expand(len(ids), -1, -1, -1)
        prepared = None
        if condition is not None:
            prepared = F.one_hot(condition, self.n_class).permute(0, 3, 1, 2).to(out.dtype)
            for layer in self.cond_resnet.blocks:
                prepared = recompute(layer, prepared, enabled=True)
            prepared = F.interpolate(prepared, scale_factor=2, mode="nearest")
            if prepared.shape[-2:] != ids.shape[-2:]:
                raise ValueError("Top/Bottom geometry mismatch")
        for block in self.blocks:
            out = recompute(block, out, background, condition=prepared, enabled=True)
        for layer in self.out:
            out = recompute(layer, out, enabled=True)
        return out, {}


@torch.no_grad()
def sample_codes(model, seed, top=None, temperature=.5):
    if model.training or not 0 < temperature < float("inf"):
        raise ValueError("Sampling requires eval mode and a finite positive temperature")
    height, width = model.background.shape[-2:]
    ids = torch.zeros(1, height, width, dtype=torch.long, device=model.background.device)
    generator = torch.Generator(device=ids.device).manual_seed(seed)
    cache = {}
    for row in range(height):
        for col in range(width):
            logits, cache = model(ids[:, :row+1], condition=top, cache=cache)
            ids[:, row, col] = torch.multinomial((logits[:, :, row, col]/temperature).softmax(1), 1,
                                                generator=generator)[:, 0]
    return ids
