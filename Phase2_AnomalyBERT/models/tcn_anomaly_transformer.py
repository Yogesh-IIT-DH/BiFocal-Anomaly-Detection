import os, sys
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from timm.models.layers import trunc_normal_
from models.transformer import get_transformer_encoder

# --- TCN BLOCK DEFINITION ---
# Standard TCN Residual Block with Dilated Convolutions
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # First dilated convolution
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        # We cut off the padding to keep sequence length consistent (if causal)
        # For Anomaly Detection (non-causal/bidirectional is often fine), 
        # but standard TCN implementation uses chomp to maintain causality. 
        # Here we use "same" padding logic via chomp for consistency.
        self.chomp1 = Chomp1d(padding) 
        self.relu1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)

        # Second dilated convolution
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        # Residual connection adjustments (if dimensions change)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.GELU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

# --- NEW MODULE: TCN REFINEMENT HEAD ---
class _TCNRefinementHead(nn.Module):
    def __init__(self, d_embed, patch_size, output_d_data, kernel_size=3, dropout=0.4):
        super(_TCNRefinementHead, self).__init__()
        
        # We stack 2 dilated blocks. 
        # Dilation 1: Looks at neighbors (field of view ~3)
        # Dilation 2: Looks at neighbors' neighbors (field of view ~7+)
        # This creates a hierarchical local view.
        layers = []
        num_levels = 3
        num_channels = [d_embed] * num_levels 
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = d_embed if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            # Padding is set to (kernel_size-1) * dilation to maintain sequence length
            # after Chomp1d removes the extra padding.
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=0.4)]

        self.tcn_network = nn.Sequential(*layers)
        
        # Final Projection (Original MLP logic)
        self.mlp_layers = nn.Sequential(
            nn.Linear(d_embed, int(d_embed * 4.0)), 
            nn.GELU(),
            nn.Linear(int(d_embed * 4.0), output_d_data * patch_size)
        )
        
        # Initialize MLP weights
        nn.init.xavier_uniform_(self.mlp_layers[0].weight)
        nn.init.zeros_(self.mlp_layers[0].bias)
        nn.init.xavier_uniform_(self.mlp_layers[2].weight)
        nn.init.zeros_(self.mlp_layers[2].bias)

    def forward(self, x):
        # Input x: (n_batch, max_seq_len, d_embed)
        
        # 1. Permute for TCN (Batch, Channel, Length)
        x_permuted = x.permute(0, 2, 1)
        
        # 2. Apply TCN (Dilated Refinement)
        tcn_out = self.tcn_network(x_permuted)
        
        # 3. Global-Local Fusion (Residual Connection)
        # Combine the TCN's local multi-scale context with Transformer's global context
        x_refined = tcn_out + x_permuted
        
        # 4. Permute back (Batch, Length, Channel)
        x_back = x_refined.permute(0, 2, 1)
        
        # 5. Final Prediction
        output = self.mlp_layers(x_back)
        return output


# Anomaly Transformer
class AnomalyTransformer(nn.Module):
    def __init__(self, linear_embedding, transformer_encoder, mlp_layers, d_embed, patch_size, max_seq_len):
        super(AnomalyTransformer, self).__init__()
        self.linear_embedding = linear_embedding
        self.transformer_encoder = transformer_encoder
        self.mlp_layers = mlp_layers # This is now our _TCNRefinementHead

        self.max_seq_len = max_seq_len
        self.patch_size = patch_size
        self.data_seq_len = patch_size * max_seq_len
    
    def forward(self, x):
        n_batch = x.shape[0]
        
        embedded_out = x.view(n_batch, self.max_seq_len, self.patch_size, -1).view(n_batch, self.max_seq_len, -1)
        embedded_out = self.linear_embedding(embedded_out)  
            
        transformer_out = self.transformer_encoder(embedded_out) 
        
        # Output goes through TCN head
        output = self.mlp_layers(transformer_out) 
        
        return output.view(n_batch, self.max_seq_len, self.patch_size, -1).view(n_batch, self.data_seq_len, -1)
    
    
# Get Anomaly Transformer Factory
def get_anomaly_transformer(input_d_data,
                            output_d_data,
                            patch_size,
                            d_embed=512,
                            hidden_dim_rate=4., 
                            max_seq_len=512,
                            positional_encoding=None,
                            relative_position_embedding=True,
                            transformer_n_layer=12,
                            transformer_n_head=8,
                            dropout=0.1):
    
    linear_embedding = nn.Linear(input_d_data*patch_size, d_embed)
    transformer_encoder = get_transformer_encoder(d_embed=d_embed,
                                                  positional_encoding=positional_encoding,
                                                  relative_position_embedding=relative_position_embedding,
                                                  n_layer=transformer_n_layer,
                                                  n_head=transformer_n_head,
                                                  d_ff=int(d_embed * hidden_dim_rate),
                                                  max_seq_len=max_seq_len,
                                                  dropout=dropout)
    
    # --- MODIFICATION: Use TCN Head ---
    mlp_layers = _TCNRefinementHead(d_embed, patch_size, output_d_data, dropout=dropout)
    
    nn.init.xavier_uniform_(linear_embedding.weight)
    nn.init.zeros_(linear_embedding.bias)
    
    return AnomalyTransformer(linear_embedding,
                              transformer_encoder,
                              mlp_layers,
                              d_embed,
                              patch_size,
                              max_seq_len)
