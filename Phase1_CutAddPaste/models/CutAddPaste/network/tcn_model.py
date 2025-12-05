import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

class Chomp1d(nn.Module):
    """A layer to remove padding from the end of a sequence for causal convolutions."""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TCNResidualBlock(nn.Module):
    """The main residual block for the TCN, featuring two causal-dilated convolutions and a skip connection."""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, dropout=0.2):
        super(TCNResidualBlock, self).__init__()
        
        padding = (kernel_size - 1) * dilation

        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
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


class TCN_Model(nn.Module):
    """The full Canonical TCN model, composed of a stack of TCNResidualBlocks."""
    def __init__(self, configs, device):
        super(TCN_Model, self).__init__()
        
        num_channels = configs.tcn_num_channels
        kernel_size = configs.kernel_size
        dropout = configs.dropout
        
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = configs.input_channels if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers.append(TCNResidualBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size, dropout=dropout))

        self.tcn_network = nn.Sequential(*layers)
        
        final_channels = num_channels[-1]
        projection_input_size = final_channels * configs.window_size
        
        self.projection_head = nn.Sequential(
            nn.Linear(projection_input_size, configs.projection_head_hidden_dim),
            nn.BatchNorm1d(configs.projection_head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(configs.projection_head_hidden_dim, 2),
        )

    def forward(self, x):
        out = self.tcn_network(x)
        out_flat = out.contiguous().view(out.shape[0], -1)
        logits = self.projection_head(out_flat)
        return logits