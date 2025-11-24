import torch
import torch.nn as nn
import torch.nn.functional as F


class Memory(nn.Module):
    def __init__(self, memory_size):
        super(Memory, self).__init__()

        self.motion_context_encoder = nn.Sequential(
            nn.Conv3d(2, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.Conv3d(128, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(), )

        self.static_context_encoder = nn.Sequential(
            nn.Conv3d(2, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.Conv3d(128, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(), )

        self.memory_size = memory_size
        self.memory_w = nn.Parameter(torch.randn(memory_size, 128))

    def attention(self, query, memory):
        query_norm = F.normalize(query, dim=1)
        memory_norm = F.normalize(memory, dim=1)

        similarity = torch.mm(query_norm, memory_norm.transpose(0, 1))

        attention_weights = F.softmax(similarity, dim=1)

        aggregated_memory = torch.mm(attention_weights, memory)

        return aggregated_memory

    def forward(self, x):
        diff_x = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
        diff_x = torch.cat([diff_x, x[:, :, -1:, :, :]], dim=2)

        motion_feature = self.motion_context_encoder(diff_x)
        static_feature = self.static_context_encoder(x)
        combined_feature = motion_feature + static_feature

        B, C, T, H, W = combined_feature.shape
        query = combined_feature.view(B, C, -1).permute(0, 2, 1).reshape(-1, C)
        attention_output = self.attention(query, self.memory_w)
        attention_output = attention_output.view(B, C, T, H, W)

        return attention_output


class ConvLSTMCell(nn.Module):

    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias

        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=self.kernel_size,
                              padding=self.padding,
                              bias=self.bias)

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state

        combined = torch.cat([input_tensor, h_cur], dim=1)

        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        init_h = torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device)
        init_c = torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device)
        return (init_h, init_c)


class ConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, num_layers,
                 batch_first=True, bias=True, return_all_layers=False):
        super(ConvLSTM, self).__init__()

        self._check_kernel_size_consistency(kernel_size)

        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        if not len(kernel_size) == len(hidden_dim) == num_layers:
            raise ValueError('Inconsistent list length.')

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers

        cell_list = []
        for i in range(0, self.num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]
            cell_list.append(ConvLSTMCell(input_dim=cur_input_dim,
                                          hidden_dim=self.hidden_dim[i],
                                          kernel_size=self.kernel_size[i],
                                          bias=self.bias))

        self.cell_list = nn.ModuleList(cell_list)

    def forward(self, input_tensor, hidden_state=None):
        if not self.batch_first:
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)

        if hidden_state is not None:
            raise NotImplementedError()
        else:
            b, _, _, h, w = input_tensor.size()
            hidden_state = self._init_hidden(batch_size=b, image_size=(h, w))

        layer_output_list = []
        last_state_list = []

        seq_len = input_tensor.size(1)
        cur_layer_input = input_tensor

        for layer_idx in range(self.num_layers):

            h, c = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](input_tensor=cur_layer_input[:, t, :, :, :], cur_state=[h, c])
                output_inner.append(h)

            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output

            layer_output_list.append(layer_output)
            last_state_list.append([h, c])

        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]

        return layer_output_list, last_state_list

    def _init_hidden(self, batch_size, image_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, image_size))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (isinstance(kernel_size, tuple) or
                (isinstance(kernel_size, list) and all([isinstance(elem, tuple) for elem in kernel_size]))):
            raise ValueError('`kernel_size` must be tuple or list of tuples')

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        if not isinstance(param, list):
            param = [param] * num_layers
        return param


class SelfAttention(nn.Module):
    def __init__(self, channels, size):
        super(SelfAttention, self).__init__()
        self.channels = channels
        self.size = size
        self.mha = nn.MultiheadAttention(channels, 4)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        b, c, d, h, w = x.shape
        num_patches = d * h * w
        x = x.view(b, c, num_patches).transpose(1, 2).contiguous()
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value.transpose(1, 2).contiguous().view(b, c, d, h, w)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, conv_kernel_size=3, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, mid_channels, kernel_size=conv_kernel_size, padding=conv_kernel_size // 2,
                      bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv3d(mid_channels, out_channels, kernel_size=conv_kernel_size, padding=conv_kernel_size // 2,
                      bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        if self.residual:
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, conv_kernel_size=3, pool_kernel_size=2, pool_stride=2):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride),  # 根据字典配置池化的核大小和步幅
            DoubleConv(in_channels, in_channels, conv_kernel_size=conv_kernel_size, residual=True),
            DoubleConv(in_channels, out_channels, conv_kernel_size=conv_kernel_size),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, conv_kernel_size=3, up_kernel_size=2, up_stride=2):
        super().__init__()
        self.upconv = nn.ConvTranspose3d(in_channels // 2, in_channels // 2, kernel_size=up_kernel_size,
                                         stride=up_stride)

        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, conv_kernel_size=conv_kernel_size, residual=True),
            DoubleConv(in_channels, out_channels, conv_kernel_size=conv_kernel_size, mid_channels=in_channels // 2),
        )

    def forward(self, x, skip_x):
        x = self.upconv(x)
        x = torch.cat([skip_x, x], dim=1)
        return self.conv(x)


class UNet3D(nn.Module):
    def __init__(self, c_in=1, c_out=1, layer_params=None, device="cuda"):
        super().__init__()
        self.device = device

        if layer_params is None:
            layer_params = {
                'down1': {'conv_kernel_size': 3, 'pool_kernel_size': (1, 2, 2), 'pool_stride': (1, 2, 2)},
                'down2': {'conv_kernel_size': 5, 'pool_kernel_size': (1, 2, 2), 'pool_stride': (1, 2, 2)},
                'down3': {'conv_kernel_size': 3, 'pool_kernel_size': (2, 2, 2), 'pool_stride': (2, 2, 2)},
                'up1': {'conv_kernel_size': 3, 'up_kernel_size': (2, 2, 2), 'up_stride': (2, 2, 2)},
                'up2': {'conv_kernel_size': 5, 'up_kernel_size': (1, 2, 2), 'up_stride': (1, 2, 2)},
                'up3': {'conv_kernel_size': 3, 'up_kernel_size': (1, 2, 2), 'up_stride': (1, 2, 2)},
            }

        self.inc = DoubleConv(32, 32, conv_kernel_size=layer_params['down1']['conv_kernel_size'])
        self.down1 = Down(32, 64, **layer_params['down1'])
        self.sa1 = SelfAttention(64, 32)
        self.down2 = Down(64, 128, **layer_params['down2'])
        self.down3 = Down(128, 128, **layer_params['down3'])
        self.bot3 = DoubleConv(256, 128, conv_kernel_size=3)

        self.convlstm = ConvLSTM(input_dim=c_in, hidden_dim=32, kernel_size=(3, 3), num_layers=3, batch_first=True)
        self.memory = Memory(memory_size=512)

        self.up1 = Up(256, 64, **layer_params['up1'])
        self.up2 = Up(128, 32, **layer_params['up2'])
        self.up3 = Up(64, 32, **layer_params['up3'])
        self.sa6 = SelfAttention(32, 16)
        self.outc = nn.Conv3d(32, c_out, kernel_size=1)
        self.time_reduction = nn.Conv3d(c_out, c_out, kernel_size=(14, 1, 1), stride=(14, 1, 1))

    def forward(self, x):
        B, _, _, W, H = x.shape

        memory_x = x.permute(0, 2, 1, 3, 4)
        lstm_out, _ = self.convlstm(x)
        lstm_out = lstm_out[-1].permute(0, 2, 1, 3, 4)

        x1 = self.inc(lstm_out)
        x2 = self.down1(x1)
        x2 = self.sa1(x2)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x4 = torch.cat([self.memory(memory_x), x4], dim=1)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.sa6(x)
        output = self.outc(x)
        output = self.time_reduction(output)

        return output.reshape((B, -1, W, H))
