import torch
import torch.nn as nn

class BaseTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layer=4, num_heads=8, activation=nn.SiLU(), residual=False, last_act=False, pooling=True, pe=False, max_seq_len=512):
        super(BaseTransformer, self).__init__()
        
        self.residual = residual
        self.num_layer = num_layer
        self.pooling = pooling
        self.pe = pe
        
        # Position encoding (can be learned or fixed, here it's a simple learned parameter)
        if self.pe:
            self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
        
        # Define a list to hold multiple transformer layers
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, 
                                               dim_feedforward=hidden_dim*4, batch_first=True)
        self.xfmr = nn.TransformerEncoder(enc_layer, num_layer)

        # Output MLP after transformer
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        
        # Activation and batch normalization if required
        self.activation = activation
        self.last_act = last_act
        if last_act:
            self.last_activation = activation
        else:
            self.last_activation = nn.Identity()
    
    def forward(self, x):
        # x: [batch_size, seq_len, input_dim]
        # Add positional encoding to input
        if self.pe:
            seq_len = x.size(1)
            x = x + self.positional_encoding[:, :seq_len, :]
        
        # Apply each transformer layer
        x = self.xfmr(x)

        # Average pooling over the sequence length dimension
        if self.pooling:
            x = x.mean(dim=1)   # [batch_size, hidden_dim]

        x = self.fc_out(x)
        x = self.last_activation(x)

        return x

