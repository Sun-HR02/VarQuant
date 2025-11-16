import torch
import torch.nn as nn
from transformers.activations import GELUActivation
from quantize.int_linear import QuantLinear
from quantize.du_norm import DuQwenRMSNorm
import math

class QuantQwenDecoderLayer(nn.Module):
    def __init__(self, config, layer, args):
        super().__init__()
        self.config = config
        self.args = args
        
        # 复制原始层的属性
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.rotary_emb = layer.rotary_emb if hasattr(layer, 'rotary_emb') else None
        
        # 量化注意力层参数（适配Qwen2.5结构）
        self.q_proj = QuantLinear(
            self.self_attn.q_proj,
            args.q_act_quant_params.get('init_act_scale', 1.0),
            args.q_act_quant_params,
            args.q_weight_quant_params
        )
        self.k_proj = QuantLinear(
            self.self_attn.k_proj,
            args.k_act_quant_params.get('init_act_scale', 1.0),
            args.k_act_quant_params,
            args.k_weight_quant_params
        )
        self.v_proj = QuantLinear(
            self.self_attn.v_proj,
            args.v_act_quant_params.get('init_act_scale', 1.0),
            args.v_act_quant_params,
            args.v_weight_quant_params
        )
        
        # 量化输出层参数
        self.out = QuantLinear(
            self.self_attn.o_proj,
            args.o_act_quant_params.get('init_act_scale', 1.0),
            args.o_act_quant_params,
            args.o_weight_quant_params
        )
        
        # 量化MLP层参数
        self.fc1 = QuantLinear(
            self.mlp.w1,
            args.up_act_quant_params.get('init_act_scale', 1.0),
            args.up_act_quant_params,
            args.up_weight_quant_params
        )
        self.down = QuantLinear(
            self.mlp.w2,
            args.down_act_quant_params.get('init_act_scale', 1.0),
            args.down_act_quant_params,
            args.down_weight_quant_params
        )
        
        # 初始化量化参数
        self.qkt_smooth_scale = nn.Parameter(torch.ones(config.hidden_size))
        self.register_buffer('qkt_smooth_shift', torch.zeros(config.hidden_size))
        
        # 适配Qwen特有的层归一化
        self.input_layernorm = DuQwenRMSNorm(self.input_layernorm)
        self.post_attention_layernorm = DuQwenRMSNorm(self.post_attention_layernorm)

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        # 注意力层前向传播
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        # 量化QKV投影（适配分离式投影）
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # 应用旋转嵌入
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(q, k, position_ids)
        
        # 量化注意力计算
        attn_output = self._quant_attn(q, k, v, attention_mask)
        attn_output = self.out(attn_output)
        hidden_states = residual + attn_output
        
        # MLP层前向传播
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.down(hidden_states)
        hidden_states = GELUActivation()(hidden_states)  # 添加GELU激活
        hidden_states = residual + hidden_states
        
        return hidden_states

    def _quant_attn(self, q, k, v, attention_mask):
        # 量化注意力计算实现
        scale = 1 / math.sqrt(self.config.head_dim)
        q = q * scale
        
        # 应用量化缩放和平移
        q = q * self.qkt_smooth_scale + self.qkt_smooth_shift
        k = k * self.qkt_smooth_scale + self.qkt_smooth_shift
        
        attn_weights = torch.matmul(q, k.transpose(2, 3))
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
            
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        return attn_output

    def register_duquant_params(self):
        # 注册量化参数
        self.register_parameter('qkt_post_scale', nn.Parameter(torch.ones_like(self.qkt_smooth_scale)))
        self.register_parameter('out_post_scale', nn.Parameter(torch.ones(self.config.hidden_size)))
        self.register_parameter('fc1_post_scale', nn.Parameter(torch.ones(self.config.intermediate_size)))
        self.register_parameter('down_post_scale', nn.Parameter(torch.ones(self.config.hidden_size)))

    def load_smooth_params(self, state_dict, device):
        # 加载平滑参数
        self.qkt_smooth_scale.data.copy_(state_dict['qkt_smooth_scale'].to(device))
        self.qkt_smooth_shift.data.copy_(state_dict['qkt_smooth_shift'].to(device))
        self.out_smooth_scale.data.copy_(state_dict['out_smooth_scale'].to(device))
        self.fc1_smooth_scale.data.copy_(state_dict['fc1_smooth_scale'].to(device))
        self.down_smooth_scale.data.copy_(state_dict['down_smooth_scale'].to(device))
