import torch
from torch import nn
import torch.nn.functional as F
from Models.AbsolutePositionalEncoding import tAPE, LearnablePositionalEncoding
from Models.Attention import Attention, Attention_Rel_Scl, Attention_Rel_Vec


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_factory(config):
    net_type = config['Net_Type']
    if isinstance(net_type, (list, tuple)):
        net_type = net_type[0]  # Older saved configurations used a one-element list.
    model_class = Transformer if net_type == 'T' else PatchMTSC
    return model_class(config, num_classes=config['num_labels'])


class Transformer(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        emb_size = config['emb_size']
        num_heads = config['num_heads']
        dim_ff = config['dim_ff']
        if emb_size % num_heads != 0:
            raise ValueError('Embedding width must be divisible by --num_heads.')
        self.Fix_pos_encode = config['Fix_pos_encode']
        self.Rel_pos_encode = config['Rel_pos_encode']
        self.embed_layer = nn.Sequential(
            nn.Linear(channel_size, emb_size),
            nn.LayerNorm(emb_size, eps=1e-5)
        )

        if self.Fix_pos_encode == 'tAPE':
            self.Fix_Position = tAPE(emb_size, dropout=config['dropout'], max_len=seq_len)
        elif config['Fix_pos_encode'] == 'Learn':
            self.Fix_Position = LearnablePositionalEncoding(emb_size, dropout=config['dropout'], max_len=seq_len)

        self.LayerNorm1 = nn.LayerNorm(emb_size, eps=1e-5)
        self.LayerNorm2 = nn.LayerNorm(emb_size, eps=1e-5)
        if self.Rel_pos_encode == 'eRPE':
            self.attention_layer = Attention_Rel_Scl(emb_size, num_heads, seq_len)
        elif self.Rel_pos_encode == 'Vector':
            self.attention_layer = Attention_Rel_Vec(emb_size, num_heads, seq_len)
        else:
            self.attention_layer = Attention(emb_size, num_heads)

        self.FeedForward = nn.Sequential(
            nn.Linear(emb_size, dim_ff),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(dim_ff, emb_size),
            nn.Dropout(config['dropout']))

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.out = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        x_src = self.embed_layer(x.permute(0, 2, 1))
        if self.Fix_pos_encode != 'None':
            x_src = self.Fix_Position(x_src)
        att = x_src + self.attention_layer(x_src)
        att = self.LayerNorm1(att)
        out = att + self.FeedForward(att)
        out = self.LayerNorm2(out)

        out = out.permute(0, 2, 1)
        out = self.gap(out)
        out = self.flatten(out)
        out = self.out(out)

        return out


class MultiReceptiveFieldConv(nn.Module):
    """Parallel temporal convolutions with a shared output-channel budget."""

    def __init__(self, out_channels):
        super().__init__()
        dilations = (1, 2, 4)
        channels_per_branch, remainder = divmod(out_channels, len(dilations))
        self.branches = nn.ModuleList([
            nn.Conv2d(
                1,
                channels_per_branch + int(index < remainder),
                kernel_size=(1, 3),
                padding=(0, dilation),
                dilation=(1, dilation),
                bias=False,
            )
            for index, dilation in enumerate(dilations)
        ])

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class PatchMTSC(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        emb_size = config['emb_size']
        patch_width = config['d_model_patch']
        num_heads = config['num_heads']
        dim_ff = config['dim_ff']
        if patch_width % num_heads != 0:
            raise ValueError('--d_model_patch must be divisible by --num_heads.')
        self.Fix_pos_encode = config['Fix_pos_encode']
        self.Rel_pos_encode = config['Rel_pos_encode']

        self.patch_len = config['patch_len']
        self.stride = config['stride']
        self.padding_patch = config['padding_patch']
        padded_length = seq_len
        if self.padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
            padded_length += self.stride
        if self.patch_len > padded_length:
            raise ValueError(f'Patch length {self.patch_len} exceeds the padded sequence length {padded_length}.')
        patch_num = (padded_length - self.patch_len) // self.stride + 1

        temporal_channels = emb_size * 4
        self.embed_layer = nn.Sequential(
            MultiReceptiveFieldConv(temporal_channels),
            nn.BatchNorm2d(temporal_channels),
            nn.GELU(),
        )

        self.embed_layer2 = nn.Sequential(
            nn.Conv2d(temporal_channels, emb_size, kernel_size=(channel_size, 1)),
            nn.BatchNorm2d(emb_size),
            nn.GELU(),
        )

        self.W_P = nn.Linear(patch_num, patch_width)

        if self.Fix_pos_encode == 'tAPE':
            self.Fix_Position = tAPE(patch_width, dropout=config['dropout'], max_len=self.patch_len)
        elif self.Fix_pos_encode == 'Learn':
            self.Fix_Position = LearnablePositionalEncoding(
                patch_width, dropout=config['dropout'], max_len=self.patch_len
            )

        if self.Rel_pos_encode == 'eRPE':
            self.attention_layer = Attention_Rel_Scl(patch_width, num_heads, self.patch_len)
        elif self.Rel_pos_encode == 'Vector':
            self.attention_layer = Attention_Rel_Vec(patch_width, num_heads, self.patch_len)
        else:
            self.attention_layer = Attention(patch_width, num_heads)

        self.LayerNorm = nn.LayerNorm(patch_width, eps=1e-5)
        self.LayerNorm2 = nn.LayerNorm(patch_width, eps=1e-5)
        self.FeedForward = nn.Sequential(
            nn.Linear(patch_width, dim_ff),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(dim_ff, patch_width),
            nn.Dropout(config['dropout']),
        )

        mpnn_order = config.get('mpnn_order', 3)
        temperature = config.get('graph_temperature', 0.2)
        self.MPNN1 = GraphConvpoolMPNN_block_v6(patch_width, k=mpnn_order, temperature=temperature)
        self.MPNN2 = GraphConvpoolMPNN_block_v6(patch_width, k=mpnn_order, temperature=temperature)
        self.pap = PAP(1, config['pap_dropout'])
        self.out = nn.Linear(emb_size * 2 * patch_width, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x_src = self.embed_layer(x)
        x_src = self.embed_layer2(x_src).squeeze(2)
        if self.padding_patch == 'end':
            x_src = self.padding_patch_layer(x_src)
        x_src = x_src.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        n_vars = x_src.shape[1]
        x_src = torch.reshape(x_src, (x_src.shape[0] * x_src.shape[1], x_src.shape[2], x_src.shape[3]))
        # Materialize overlapping patch views before the linear layer on MPS.
        x_src = x_src.permute(0, 2, 1).contiguous()
        x_src = self.W_P(x_src)

        if self.Fix_pos_encode != 'None':
            x_src_pos = self.Fix_Position(x_src)
            att = x_src + self.attention_layer(x_src_pos)
        else:
            att = x_src + self.attention_layer(x_src)
        att = self.LayerNorm(att)
        out = att + self.FeedForward(att)
        out = self.LayerNorm2(out)
        gc_input = out

        MPNN_output1 = self.MPNN1(gc_input)
        MPNN_output2 = self.MPNN2(gc_input)

        MPNN_pap1 = self.pap(MPNN_output1)
        MPNN_pap2 = self.pap(MPNN_output2)

        features = torch.cat([MPNN_pap1, MPNN_pap2], -1)

        out = torch.reshape(features, (-1, n_vars*features.shape[-1]))

        out = self.out(out)

        return out


class CosineGraphConstruction(nn.Module):
    def __init__(self, input_dim, temperature):
        super().__init__()
        if not 0 < temperature < float('inf'):
            raise ValueError('Graph temperature must be positive and finite.')
        self.mapping = nn.Linear(input_dim, input_dim)
        self.temperature = temperature

    def forward(self, node_features):
        projected = self.mapping(node_features)
        limits = torch.finfo(projected.dtype)
        normalized = F.normalize(projected, dim=-1, eps=max(1e-12, limits.tiny))
        similarity = torch.bmm(normalized, normalized.transpose(1, 2))
        diagonal = torch.eye(similarity.size(-1), device=similarity.device, dtype=torch.bool)
        # Center on the strongest neighbor before temperature scaling to keep logits stable.
        max_neighbor = similarity.masked_fill(diagonal, limits.min).amax(dim=-1, keepdim=True)
        inverse_temperature = 1.0 / max(self.temperature, limits.tiny)
        logits = (similarity - max_neighbor) * inverse_temperature
        neighbors = logits.masked_fill(diagonal, limits.min).softmax(dim=-1)
        return neighbors + diagonal


class MPNN_mk_v2(nn.Module):
    def __init__(self, input_dimension, outpuut_dinmension, k):
        super().__init__()
        if k < 1:
            raise ValueError('MPNN order must be a positive integer.')
        self.k = k
        self.theta = nn.ModuleList(nn.Linear(input_dimension, outpuut_dinmension) for _ in range(k))
        self.bn1 = nn.BatchNorm1d(outpuut_dinmension)
        self.register_load_state_dict_pre_hook(self._load_lower_order_weights)

    @staticmethod
    def _load_lower_order_weights(module, state_dict, prefix, *args):
        if prefix + 'theta.0.weight' not in state_dict:
            return
        for order in range(module.k - 1, 0, -1):
            weight = f'{prefix}theta.{order}.weight'
            bias = f'{prefix}theta.{order}.bias'
            if weight in state_dict or bias in state_dict:
                break
            projection = module.theta[order]
            state_dict[weight] = torch.zeros_like(projection.weight)
            state_dict[bias] = torch.zeros_like(projection.bias)

    def forward(self, nodes, adjacency):
        messages = torch.bmm(adjacency, nodes)
        output = self.theta[0](messages)
        if self.k > 1:
            degrees = adjacency.sum(dim=-1, keepdim=True)
            transition = adjacency / degrees.clamp_min(torch.finfo(adjacency.dtype).eps)
            for order in range(1, self.k):
                messages = torch.bmm(transition, messages)
                output = output + self.theta[order](messages)
        return F.leaky_relu(self.bn1(output.transpose(1, 2)).transpose(1, 2))


class GraphConvpoolMPNN_block_v6(nn.Module):
    def __init__(self, embedding_size, k=1, temperature=0.2):
        super().__init__()
        self.graph_construction = CosineGraphConstruction(embedding_size, temperature)
        self.BN = nn.BatchNorm1d(embedding_size)
        self.MPNN = MPNN_mk_v2(embedding_size, embedding_size, k=k)

    def forward(self, x):
        adjacency = self.graph_construction(x)
        nodes = self.BN(x.transpose(1, 2)).transpose(1, 2)
        return self.MPNN(nodes, adjacency)


class PAP(nn.Module):
    def __init__(self, pap_dim, dropout_ratio):

        super(PAP, self).__init__()
        self.pap_dim = pap_dim
        self.dropout = nn.Dropout(p=dropout_ratio, inplace=False)

    def forward(self, X):

        out = torch.mean(X, self.pap_dim)
        out = self.dropout(out)

        return out
