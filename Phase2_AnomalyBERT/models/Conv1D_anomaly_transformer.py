import os, sys
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

import numpy as np

import torch
import torch.nn as nn

from timm.models.layers import trunc_normal_

from models.transformer import get_transformer_encoder


class _Conv1DHead(nn.Module):
    def __init__(self, d_embed, patch_size, output_d_data):
        super(_Conv1DHead, self).__init__()
        
        # This Conv1D will look for local patterns across the feature dimension
        # (d_embed) before the final prediction.
        # We use a kernel size of 3, padding of 1 to keep the sequence length the same.
        self.conv_layer = nn.Conv1d(
            in_channels=d_embed, 
            out_channels=d_embed, 
            kernel_size=3, 
            padding=1
        )
        self.activation = nn.GELU()
        
        # The original MLP layers from the paper.
        # This takes the refined features from the Conv1D layer.
        self.mlp_layers = nn.Sequential(
            nn.Linear(d_embed, int(d_embed * 4.0)), # Using hidden_dim_rate of 4
            nn.GELU(),
            nn.Linear(int(d_embed * 4.0), output_d_data * patch_size)
        )
        
        # Initialize weights
        nn.init.xavier_uniform_(self.conv_layer.weight)
        nn.init.zeros_(self.conv_layer.bias)
        nn.init.xavier_uniform_(self.mlp_layers[0].weight)
        nn.init.zeros_(self.mlp_layers[0].bias)
        nn.init.xavier_uniform_(self.mlp_layers[2].weight)
        nn.init.zeros_(self.mlp_layers[2].bias)

    def forward(self, x):
        # Input 'x' shape is (n_batch, max_seq_len, d_embed)
        
        # 1. Permute for Conv1D
        # Conv1D expects (n_batch, d_embed, max_seq_len)
        x_permuted = x.permute(0, 2, 1)
        
        # 2. Apply Conv1D and activation
        # This applies a local refinement across the time steps
        x_conv = self.activation(self.conv_layer(x_permuted))
        
        # 3. Add residual connection
        # This helps stabilize training and ensures we don't lose
        # the original global information from the Transformer.
        x_refined = x_conv + x_permuted
        
        # 4. Permute back
        # (n_batch, d_embed, max_seq_len) -> (n_batch, max_seq_len, d_embed)
        x_back = x_refined.permute(0, 2, 1)
        
        # 5. Apply original MLP head
        output = self.mlp_layers(x_back)
        return output


# Anomaly Transformer
class AnomalyTransformer(nn.Module):
    def __init__(self, linear_embedding, transformer_encoder, mlp_layers, d_embed, patch_size, max_seq_len):
        """
        <class init args>
        linear_embedding : embedding layer to feed data into Transformer encoder
        transformer_encoder : Transformer encoder body
        mlp_layers : MLP layers to return output data (NOW THIS IS OUR NEW _Conv1DHead)
        d_embed : embedding dimension (in Transformer encoder)
        patch_size : number of data points for an embedded vector
        max_seq_len : maximum length of sequence (= window size)
        """
        super(AnomalyTransformer, self).__init__()
        self.linear_embedding = linear_embedding
        self.transformer_encoder = transformer_encoder
        self.mlp_layers = mlp_layers 

        self.max_seq_len = max_seq_len
        self.patch_size = patch_size
        self.data_seq_len = patch_size * max_seq_len
    
    def forward(self, x):
        """
        <input info>
        x : (n_batch, n_token, d_data) = (_, max_seq_len*patch_size, _)
        """
        n_batch = x.shape[0]
        
        embedded_out = x.view(n_batch, self.max_seq_len, self.patch_size, -1).view(n_batch, self.max_seq_len, -1)
        embedded_out = self.linear_embedding(embedded_out)  # linear embedding
            
        transformer_out = self.transformer_encoder(embedded_out)  # Encode data.
        
        # The output now goes through our new Conv1D head
        output = self.mlp_layers(transformer_out) 
        
        return output.view(n_batch, self.max_seq_len, self.patch_size, -1).view(n_batch, self.data_seq_len, -1)
    
    
    
# Get Anomaly Transformer.
def get_anomaly_transformer(input_d_data,
                            output_d_data,
                            patch_size,
                            d_embed=512,
                            hidden_dim_rate=4., # This is now handled inside _Conv1DHead
                            max_seq_len=512,
                            positional_encoding=None,
                            relative_position_embedding=True,
                            transformer_n_layer=12,
                            transformer_n_head=8,
                            dropout=0.1):
    """
    <input info>
    input_d_data : data input dimension
    output_d_data : data output dimension
    patch_size : number of data points per embedded feature
    d_embed : embedding dimension (in Transformer encoder)
    hidden_dim_rate : hidden layer dimension rate to d_embed
    max_seq_len : maximum length of sequence (= window size)
    positional_encoding : positional encoding for embedded input; None/Sinusoidal/Absolute
    relative_position_embedding : relative position embedding option
    transformer_n_layer : number of Transformer encoder layers
    transformer_n_head : number of heads in multi-head attention module
    dropout : dropout rate
    """
    # We no longer need hidden_dim here, it's handled in the _Conv1DHead
    
    linear_embedding = nn.Linear(input_d_data*patch_size, d_embed)
    transformer_encoder = get_transformer_encoder(d_embed=d_embed,
                                                  positional_encoding=positional_encoding,
                                                  relative_position_embedding=relative_position_embedding,
                                                  n_layer=transformer_n_layer,
                                                  n_head=transformer_n_head,
                                                  d_ff=int(d_embed * hidden_dim_rate),
                                                  max_seq_len=max_seq_len,
                                                  dropout=dropout)
    
    # --- MODIFIED ---
    # Instead of the simple MLP, we use our new _Conv1DHead
    mlp_layers = _Conv1DHead(d_embed, patch_size, output_d_data)
    
    # Initialize linear_embedding weights
    nn.init.xavier_uniform_(linear_embedding.weight)
    nn.init.zeros_(linear_embedding.bias)
    
    # (Initialization for mlp_layers is now done inside _Conv1DHead)
    
    return AnomalyTransformer(linear_embedding,
                              transformer_encoder,
                              mlp_layers,
                              d_embed,
                              patch_size,
                              max_seq_len)
