"""FP32 CPU inference for the frozen all-MiniLM-L6-v2 BERT snapshot."""

import json
import math
import torch
from torch import nn
import torch.nn.functional as F


class MiniLMBertModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, mid = cfg["hidden_size"], cfg["intermediate_size"]
        self.heads = cfg["num_attention_heads"]
        self.embeddings = nn.Module()
        e = self.embeddings
        e.word_embeddings = nn.Embedding(cfg["vocab_size"], h)
        e.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], h)
        e.token_type_embeddings = nn.Embedding(cfg["type_vocab_size"], h)
        e.register_buffer("position_ids", torch.arange(cfg["max_position_embeddings"])[None])
        norm = lambda: nn.LayerNorm(h, eps=cfg["layer_norm_eps"])
        e.LayerNorm = norm()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList()
        for _ in range(cfg["num_hidden_layers"]):
            layer = nn.Module()
            layer.attention = nn.Module()
            layer.attention.self = nn.ModuleDict({k: nn.Linear(h, h) for k in ("query", "key", "value")})
            layer.attention.output = nn.ModuleDict(dict(dense=nn.Linear(h, h), LayerNorm=norm()))
            layer.intermediate = nn.ModuleDict(dict(dense=nn.Linear(h, mid)))
            layer.output = nn.ModuleDict(dict(dense=nn.Linear(mid, h), LayerNorm=norm()))
            self.encoder.layer.append(layer)
        self.pooler = nn.ModuleDict(dict(dense=nn.Linear(h, h)))

    def forward(self, ids, mask):
        e = self.embeddings
        x = e.word_embeddings(ids) + e.token_type_embeddings.weight[0]
        x = e.LayerNorm(x + e.position_embeddings(e.position_ids[:, :ids.size(1)]))
        bias = (~mask.bool())[:, None, None, :] * torch.finfo(x.dtype).min
        for layer in self.encoder.layer:
            q, k, v = [proj(x).reshape(*x.shape[:2], self.heads, -1).transpose(1, 2)
                       for proj in layer.attention.self.values()]
            weights = ((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1)) + bias).softmax(dim=-1)
            context = (weights @ v).transpose(1, 2).reshape_as(x)
            att = layer.attention.output
            x = att.LayerNorm(att.dense(context) + x)
            ff = F.gelu(layer.intermediate.dense(x))
            x = layer.output.LayerNorm(layer.output.dense(ff) + x)
        pooled = (x * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return F.normalize(pooled, dim=1)


def load_encoder(snapshot):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    read = lambda name: json.loads((snapshot / name).read_text())
    cfg = read("config.json")
    sentence = read("sentence_bert_config.json")
    pool = read("1_Pooling/config.json")
    expected = dict(vocab_size=30522, hidden_size=384, num_hidden_layers=6, num_attention_heads=12,
                    intermediate_size=1536, hidden_act="gelu", layer_norm_eps=1e-12)
    if any(cfg[k] != v for k, v in expected.items()) or sentence["max_seq_length"] != 256:
        raise ValueError("Unexpected encoder configuration")
    if [k for k, v in pool.items() if k.startswith("pooling_mode_") and v] != ["pooling_mode_mean_tokens"]:
        raise ValueError("Unexpected pooling configuration")
    model = MiniLMBertModel(cfg)
    with safe_open(str(snapshot / "model.safetensors"), framework="np") as weights:
        keys = set(weights.keys())
        if keys != set(model.state_dict()) or len(keys) != 104:
            raise ValueError("MiniLM checkpoint key mismatch")
        model.load_state_dict({k: torch.from_numpy(weights.get_tensor(k)) for k in keys}, strict=True)
    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tok.enable_truncation(max_length=sentence["max_seq_length"])
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    normalizer = read("tokenizer.json")["normalizer"]
    return model.eval(), tok, dict(**sentence, tokenizer_lowercase=normalizer["lowercase"],
                                  checkpoint_keys=len(keys), pooling="masked mean then L2")
