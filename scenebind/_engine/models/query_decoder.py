#!/usr/bin/env python3
"""ModalityQueryDecoder — N learnable query slots + 1 CLS query cross-attend to context tokens.

Copied from libs/models/parallact_bind_detr.py (leaf module, no project deps).
"""

import torch
import torch.nn as nn


def forward_decoder_with_attention_hooks(decoder, queries, context_tokens):
    cross_attns = []
    original_forwards = []
    for layer in decoder.layers:
        original_forwards.append(layer.multihead_attn.forward)

    def make_capturing_forward(original_forward, attn_list):
        def capturing_forward(query, key, value, *args, **kwargs):
            kwargs = dict(kwargs)
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = True
            output, attn_weights = original_forward(query, key, value, *args, **kwargs)
            attn_list.append(attn_weights.detach())
            return output, attn_weights

        return capturing_forward

    for layer in decoder.layers:
        layer.multihead_attn.forward = make_capturing_forward(
            layer.multihead_attn.forward, cross_attns
        )

    try:
        decoded = decoder(queries, context_tokens)
    finally:
        for layer, orig in zip(decoder.layers, original_forwards):
            layer.multihead_attn.forward = orig

    return decoded, cross_attns


class ModalityQueryDecoder(nn.Module):
    """N learnable query slots + 1 CLS query cross-attend to context tokens in aligned space.

    The CLS query (index 0) produces a clip-level embedding for retrieval.
    The remaining N queries produce slot-level embeddings for event detection.
    """

    def __init__(
        self,
        n_slots=20,
        aligned_dim=1152,
        nhead=8,
        num_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
    ):
        super().__init__()
        self.n_slots = n_slots
        self.aligned_dim = aligned_dim
        self.num_layers = num_layers

        self.cls_query = nn.Parameter(torch.zeros(1, aligned_dim))
        nn.init.trunc_normal_(self.cls_query, std=0.02)

        self.query_embed = nn.Embedding(n_slots, aligned_dim)
        nn.init.trunc_normal_(self.query_embed.weight, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=aligned_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.semantic_norm = nn.LayerNorm(aligned_dim, eps=1e-6)
        self.cls_norm = nn.LayerNorm(aligned_dim, eps=1e-6)
        self.confidence_head = nn.Sequential(
            nn.LayerNorm(aligned_dim), nn.Linear(aligned_dim, 1)
        )

    def forward(self, context_tokens, return_attention=False):
        B = context_tokens.shape[0]
        cls_q = self.cls_query.unsqueeze(0).expand(B, -1, -1)
        slot_q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        queries = torch.cat([cls_q, slot_q], dim=1)

        if return_attention:
            decoded, cross_attns = self._forward_with_attention_hooks(
                queries, context_tokens
            )
        else:
            decoded = self.decoder(queries, context_tokens)
            cross_attns = None

        cls_out = decoded[:, 0]
        slot_out = decoded[:, 1:]

        result = {
            "semantic_emb": self.semantic_norm(slot_out),
            "confidence": self.confidence_head(slot_out).squeeze(-1),
            "clip_emb": self.cls_norm(cls_out),
        }

        if return_attention and cross_attns is not None:
            last_layer_attn = cross_attns[-1]
            result["global_cross_attention"] = last_layer_attn[:, 0]
            result["cross_attention"] = last_layer_attn[:, 1:]
            result["cross_attention_all_layers"] = [a[:, 1:] for a in cross_attns]

        return result

    def _forward_with_attention_hooks(self, queries, context_tokens):
        return forward_decoder_with_attention_hooks(
            self.decoder,
            queries,
            context_tokens,
        )

    def init_from_pretrained(self, proj_block, latent_pool=None):
        if hasattr(proj_block, "norm"):
            src_dim = proj_block.norm.weight.shape[0]
            if src_dim == self.semantic_norm.weight.shape[0]:
                self.semantic_norm.load_state_dict(proj_block.norm.state_dict())
                self.cls_norm.load_state_dict(proj_block.norm.state_dict())
        if latent_pool is not None and hasattr(latent_pool, "latents"):
            n_lat = latent_pool.latents.shape[0]
            if latent_pool.latents.shape[1] == self.aligned_dim:
                n_copy = min(n_lat, self.n_slots)
                with torch.no_grad():
                    self.query_embed.weight[:n_copy] = latent_pool.latents[
                        :n_copy
                    ].clone()
