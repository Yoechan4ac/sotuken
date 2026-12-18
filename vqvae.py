# Modified for the CT research project (2026). Upstream notices in LICENSE.
import torch
from torch import nn
from torch.nn import functional as F

import torch.distributed as dist_fn


def _validate_stride(stride):
    if stride < 2 or stride & (stride - 1):
        raise ValueError('stride must be a power of two greater than or equal to 2')


def code_shape(image_size, hier, bottom_stride=4, top_stride=2):
    """top_stride is relative to the Bottom grid, not the input image."""
    _validate_stride(bottom_stride)
    _validate_stride(top_stride)
    total_top_stride = bottom_stride * top_stride

    if image_size % total_top_stride != 0:
        raise ValueError(
            f'image size {image_size} must be divisible by {total_top_stride}'
        )

    if hier == 'top':
        size = image_size // total_top_stride
    elif hier == 'bottom':
        size = image_size // bottom_stride
    else:
        raise ValueError("hier must be 'top' or 'bottom'")

    return [size, size]


def vqvae_config_from_checkpoint(checkpoint):
    state = checkpoint.get('model', checkpoint)
    checkpoint_args = checkpoint.get('args') if isinstance(checkpoint, dict) else None

    strides = {}
    # Infer geometry from weights too, including checkpoints without saved args.
    for key, encoder in (('bottom_stride', 'enc_b'), ('top_stride', 'enc_t')):
        downsample_layers = sum(
            name.startswith(f'{encoder}.blocks.')
            and name.endswith('.weight')
            and value.ndim == 4
            and tuple(value.shape[-2:]) == (4, 4)
            for name, value in state.items()
        )
        inferred = 2 ** downsample_layers
        _validate_stride(inferred)
        declared = (
            checkpoint_args.get(key) if isinstance(checkpoint_args, dict)
            else getattr(checkpoint_args, key, None)
        )
        if declared is not None and declared != inferred:
            raise ValueError(
                f'Checkpoint {key}={declared} conflicts with encoder weights ({inferred}).'
            )
        strides[key] = inferred
    n_embed = state['quantize_t.embed'].shape[1]
    return dict(n_embed=n_embed, **strides)


# Copyright 2018 The Sonnet Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================


# Borrowed from https://github.com/deepmind/sonnet and ported it to PyTorch


class Quantize(nn.Module):
    def __init__(self, dim, n_embed, decay=0.99, eps=1e-5):
        super().__init__()

        self.dim = dim
        self.n_embed = n_embed
        self.decay = decay
        self.eps = eps

        embed = torch.randn(dim, n_embed)
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.zeros(n_embed))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, input):
        flatten = input.reshape(-1, self.dim)
        dist = (
            flatten.pow(2).sum(1, keepdim=True)
            - 2 * flatten @ self.embed
            + self.embed.pow(2).sum(0, keepdim=True)
        )
        _, embed_ind = (-dist).max(1)
        embed_onehot = F.one_hot(embed_ind, self.n_embed).type(flatten.dtype)
        embed_ind = embed_ind.view(*input.shape[:-1])
        quantize = self.embed_code(embed_ind)

        if self.training:
            embed_onehot_sum = embed_onehot.sum(0)
            embed_sum = flatten.transpose(0, 1) @ embed_onehot

            if dist_fn.is_available() and dist_fn.is_initialized():
                dist_fn.all_reduce(embed_onehot_sum)
                dist_fn.all_reduce(embed_sum)

            self.cluster_size.data.mul_(self.decay).add_(
                embed_onehot_sum, alpha=1 - self.decay
            )
            self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
            n = self.cluster_size.sum()
            cluster_size = (
                (self.cluster_size + self.eps) / (n + self.n_embed * self.eps) * n
            )
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(0)
            self.embed.data.copy_(embed_normalized)

            # --- 🌟 追加: コードブック崩壊（Dead Code）を防ぐ特効薬 ---
            # 使用回数(cluster_size)が1.0未満の「死んだ（放置された）ピース」を検知
            usage_threshold = 1.0
            dead_indices = (self.cluster_size < usage_threshold).nonzero(as_tuple=False).squeeze(-1)

            if len(dead_indices) > 0:
                # 現在学習している画像のバッチデータ(flatten)の中から、ランダムに新しい特徴量を抽出
                random_indices = torch.randint(0, flatten.shape[0], (len(dead_indices),), device=flatten.device)
                new_vectors = flatten[random_indices].detach()

                # self.embed と self.embed_avg の形状は (dim, n_embed) なので、転置して代入する
                self.embed.data[:, dead_indices] = new_vectors.transpose(0, 1)
                self.embed_avg.data[:, dead_indices] = new_vectors.transpose(0, 1).clone()
                self.cluster_size.data[dead_indices] = usage_threshold
            # --------------------------------------------------------

        diff = (quantize.detach() - input).pow(2).mean()
        quantize = input + (quantize - input).detach()

        return quantize, diff, embed_ind

    def embed_code(self, embed_id):
        return F.embedding(embed_id, self.embed.transpose(0, 1))


class ResBlock(nn.Module):
    def __init__(self, in_channel, channel):
        super().__init__()

        self.conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channel, channel, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, in_channel, 1),
        )

    def forward(self, input):
        out = self.conv(input)
        out += input

        return out


class Encoder(nn.Module):
    def __init__(self, in_channel, channel, n_res_block, n_res_channel, stride):
        super().__init__()

        _validate_stride(stride)
        n_downsample = stride.bit_length() - 1
        blocks = []
        current_channel = in_channel

        for index in range(n_downsample):
            out_channel = channel // 2 if index == 0 else channel
            blocks.extend(
                [
                    nn.Conv2d(
                        current_channel, out_channel, 4, stride=2, padding=1
                    ),
                    nn.ReLU(inplace=True),
                ]
            )
            current_channel = out_channel

        blocks.append(nn.Conv2d(current_channel, channel, 3, padding=1))

        for i in range(n_res_block):
            blocks.append(ResBlock(channel, n_res_channel))

        blocks.append(nn.ReLU(inplace=True))

        self.blocks = nn.Sequential(*blocks)

    def forward(self, input):
        return self.blocks(input)


class Decoder(nn.Module):
    def __init__(
        self, in_channel, out_channel, channel, n_res_block, n_res_channel, stride
    ):
        super().__init__()

        _validate_stride(stride)

        blocks = [nn.Conv2d(in_channel, channel, 3, padding=1)]

        for i in range(n_res_block):
            blocks.append(ResBlock(channel, n_res_channel))

        blocks.append(nn.ReLU(inplace=True))

        n_upsample = stride.bit_length() - 1
        current_channel = channel

        for index in range(n_upsample):
            remaining = n_upsample - index
            if remaining == 1:
                next_channel = out_channel
            elif remaining == 2:
                next_channel = channel // 2
            else:
                next_channel = channel

            blocks.append(
                nn.ConvTranspose2d(
                    current_channel, next_channel, 4, stride=2, padding=1
                )
            )
            if remaining > 1:
                blocks.append(nn.ReLU(inplace=True))
            current_channel = next_channel

        self.blocks = nn.Sequential(*blocks)

    def forward(self, input):
        return self.blocks(input)


class VQVAE(nn.Module):
    def __init__(
        self,
        in_channel=3,
        channel=128,
        n_res_block=2,
        n_res_channel=32,
        embed_dim=64,
        n_embed=512,
        decay=0.99,
        bottom_stride=4,
        top_stride=2,
    ):
        super().__init__()

        _validate_stride(bottom_stride)
        _validate_stride(top_stride)
        self.n_embed = n_embed
        self.bottom_stride = bottom_stride
        self.top_stride = top_stride

        self.enc_b = Encoder(
            in_channel, channel, n_res_block, n_res_channel, stride=bottom_stride
        )
        self.enc_t = Encoder(channel, channel, n_res_block, n_res_channel, stride=top_stride)
        self.quantize_conv_t = nn.Conv2d(channel, embed_dim, 1)
        self.quantize_t = Quantize(embed_dim, n_embed)
        self.dec_t = Decoder(
            embed_dim, embed_dim, channel, n_res_block, n_res_channel, stride=top_stride
        )
        self.quantize_conv_b = nn.Conv2d(embed_dim + channel, embed_dim, 1)
        self.quantize_b = Quantize(embed_dim, n_embed)
        self.upsample_t = nn.ConvTranspose2d(
            embed_dim, embed_dim, 2 * top_stride,
            stride=top_stride, padding=top_stride // 2
        )
        self.dec = Decoder(
            embed_dim + embed_dim,
            in_channel,
            channel,
            n_res_block,
            n_res_channel,
            stride=bottom_stride,
        )

    def forward(self, input):
        quant_t, quant_b, diff, _, _ = self.encode(input)
        dec = self.decode(quant_t, quant_b)

        return dec, diff

    def encode(self, input):
        enc_b = self.enc_b(input)
        enc_t = self.enc_t(enc_b)

        quant_t = self.quantize_conv_t(enc_t).permute(0, 2, 3, 1)
        quant_t, diff_t, id_t = self.quantize_t(quant_t)
        quant_t = quant_t.permute(0, 3, 1, 2)
        diff_t = diff_t.unsqueeze(0)

        dec_t = self.dec_t(quant_t)
        enc_b = torch.cat([dec_t, enc_b], 1)

        quant_b = self.quantize_conv_b(enc_b).permute(0, 2, 3, 1)
        quant_b, diff_b, id_b = self.quantize_b(quant_b)
        quant_b = quant_b.permute(0, 3, 1, 2)
        diff_b = diff_b.unsqueeze(0)

        return quant_t, quant_b, diff_t + diff_b, id_t, id_b

    def decode(self, quant_t, quant_b):
        upsample_t = self.upsample_t(quant_t)
        quant = torch.cat([upsample_t, quant_b], 1)
        dec = self.dec(quant)

        return dec

    def decode_code(self, code_t, code_b):
        quant_t = self.quantize_t.embed_code(code_t)
        quant_t = quant_t.permute(0, 3, 1, 2)
        quant_b = self.quantize_b.embed_code(code_b)
        quant_b = quant_b.permute(0, 3, 1, 2)

        dec = self.decode(quant_t, quant_b)

        return dec
