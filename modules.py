import torch
import torch.nn as nn
import math
from typing import Union, Tuple, Optional
import matplotlib.pyplot as plt

from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.cache_utils import Cache
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.utils.deprecation import deprecate_kwarg



compressor = None


## ---------- BP for Linear ----------
class linear_fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        # Ensure matmul operands share dtype; custom autograd bypasses autocast's casting
        output = input.matmul(weight.to(input.dtype).transpose(dim0=-1, dim1=-2))
        if bias is not None:
            output += bias.to(output.dtype)
            
        input_compressed = compressor.pack(input)
        ctx.save_for_backward(weight, bias, *input_compressed)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        if len(grad_output.shape) == 3:
            matrix = grad_output[0]
        elif len(grad_output.shape) == 2:
            matrix = grad_output

        weight, bias, *input_compressed = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None
        
        if ctx.needs_input_grad[0]:
            grad_input = grad_output.matmul(weight.to(grad_output.dtype))
                
        if ctx.needs_input_grad[1]:
            input_hat = compressor.unpack(*input_compressed, device=grad_output.device, dtype=grad_output.dtype)
            grad_weight = grad_output.transpose(dim0=-1, dim1=-2).matmul(input_hat.to(grad_output.dtype))
            
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output

        return grad_input, grad_weight, grad_bias
    
class LinearCompressed(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return linear_fn.apply(input, self.weight, self.bias)
    

## ---------- BP for Attention ----------
class attention_fn(torch.autograd.Function):
    @staticmethod
    def forward(
            ctx, 
            q: torch.Tensor, 
            k: torch.Tensor, 
            v: torch.Tensor, 
            attention_mask: Optional[torch.Tensor],
            scaling: float,
            dropout: float = 0.0,
            **kwargs: Unpack[TransformersKwargs],
        ):
        assert dropout == 0.0, "dropout not implemented"
        att = (q @ k.transpose(dim0=-1, dim1=-2)) * scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : k.shape[-2]]
            att = att + causal_mask
        att = torch.softmax(att, dim=-1, dtype=torch.float32).to(q.dtype)
        y = att @ v

        compressed_q = compressor.pack(q)
        compressed_k = compressor.pack(k)
        compressed_v = compressor.pack(v)

        y = y.transpose(1, 2).contiguous()
        
        # ---------- reserves no attn but apply a more accurate q & k ----------
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(*compressed_q, *compressed_k, *compressed_v)
            ctx.mask = causal_mask if attention_mask is not None else None
            ctx.scaling = scaling
        
        return y, att
        
    @staticmethod
    def backward(ctx, grad_output, grad_att):
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            grad_output = grad_output.transpose(1, 2)

            # unpack saved tensors
            qkv = ctx.saved_tensors
            pack_len = len(qkv) // 3
            q = compressor.unpack(*qkv[0:pack_len], device=grad_output.device, dtype=grad_output.dtype)
            k = compressor.unpack(*qkv[pack_len:2*pack_len], device=grad_output.device, dtype=grad_output.dtype)
            v = compressor.unpack(*qkv[2*pack_len:3*pack_len], device=grad_output.device, dtype=grad_output.dtype)
            
            # recompute a
            a = (q @ k.transpose(-1, -2)) * ctx.scaling
            if getattr(ctx, "attention_mask", None) is not None:
                a += ctx.mask.to(dtype=grad_output.dtype)
            a = torch.softmax(a, dim=-1, dtype=grad_output.dtype)
            
            # compute intermediate tensors
            matrix_im = a * (grad_output.matmul(torch.transpose(v, -1, -2)))
            line_sum = torch.sum(matrix_im, dim=-1, keepdim=True)
            d = math.sqrt(grad_output.shape[-1])

        grad_q = grad_k = grad_v = None
        if ctx.needs_input_grad[0]:
            # Compute gradient for q
            grad_q = matrix_im.matmul(k) - line_sum * (a.matmul(k))
            grad_q = grad_q / d

        if ctx.needs_input_grad[1]:
            # Compute gradient for k
            tmp1 = torch.transpose(matrix_im, dim0=-1, dim1=-2).matmul(q)
            tmp2 = torch.transpose(a, dim0=-1, dim1=-2).matmul(line_sum * q)
            grad_k = (tmp1 - tmp2) / d

        if ctx.needs_input_grad[2]:
            # Compute gradient for v
            grad_v = torch.transpose(a, dim0=-1, dim1=-2).matmul(grad_output)

        return grad_q, grad_k, grad_v, None, None, None


class AttentionCompressed(LlamaAttention):
    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        assert self.config._attn_implementation == "eager", "other modes not implemented"

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_output, attn_weights = attention_fn.apply(
            query_states,
            key_states,
            value_states,
            attention_mask,
            self.scaling,
            0.0 if not self.training else self.attention_dropout
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


if __name__ == '__main__':
    def compare():
        input_tensor = torch.randn((3, 10, 16), requires_grad=True, device='cuda')
        input_tensor_cus = torch.zeros_like(input_tensor, requires_grad=True)
        input_tensor_cus.data.copy_(input_tensor)

        config = LlamaConfig(
            hidden_size=input_tensor.shape[-1],
            intermediate_size=input_tensor.shape[-1] * 4,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_hidden_layers=1,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        position_ids = torch.arange(input_tensor.shape[1], device=input_tensor.device).unsqueeze(0).expand(
            input_tensor.shape[0], -1
        )
        rotary_emb = LlamaRotaryEmbedding(config).to(input_tensor.device)
        position_embeddings = rotary_emb(input_tensor, position_ids)

        module = LlamaAttention(config, layer_idx=0).to('cuda')
        module_cus = AttentionCompressed(config, layer_idx=0).to('cuda')
        module_cus.load_state_dict(module.state_dict())

        output = module(hidden_states=input_tensor, position_embeddings=position_embeddings, attention_mask=None)
        output_cus = module_cus(hidden_states=input_tensor_cus, position_embeddings=position_embeddings, attention_mask=None)

        attn_close = torch.allclose(output[0], output_cus[0], atol=1e-5, rtol=1e-3)
        weight_close = torch.allclose(output[1], output_cus[1], atol=1e-5, rtol=1e-3)
        print('attn_output close:', attn_close)
        print('attn_weights close:', weight_close)

        dummy_grad = torch.randn_like(output[0]).to('cuda')
        dummy_grad_cus = torch.zeros_like(dummy_grad)
        dummy_grad_cus.data.copy_(dummy_grad)

        output[0].backward(dummy_grad)
        output_cus[0].backward(dummy_grad_cus)

        print('q_proj_grad close:', torch.allclose(module.q_proj.weight.grad, module_cus.q_proj.weight.grad, atol=1e-5, rtol=1e-3))
        print('input_grad close:', torch.allclose(input_tensor.grad, input_tensor_cus.grad, atol=1e-5, rtol=1e-3))

    compare()
    
    

    
