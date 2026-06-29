# custom_models/seaformer_allinone.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.structures import PixelData
from mmseg.models.segmentors.base import BaseSegmentor
from mmseg.registry import MODELS   # 注意：一定用 mmseg.registry 的 MODELS（loss/模型都在这里）

# ============================================================
# 0) Small utils
# ============================================================

def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)
    def forward(self, x):
        return self.relu(x + 3) / 6

# ============================================================
# 1) Backbone: SeaFormer (minimal port, no auto-pretrain load)
# ============================================================

def build_norm(norm_cfg, num_features):
    # norm_cfg like dict(type='BN', requires_grad=True)
    t = norm_cfg.get('type', 'BN')
    if t in ['BN', 'BN2d', 'SyncBN']:
        # 这里不用 SyncBN，mmseg 会在外面做转换/你也可以改成 SyncBN
        layer = nn.BatchNorm2d(num_features)
    elif t == 'LN':
        layer = nn.LayerNorm(num_features)
    else:
        layer = nn.BatchNorm2d(num_features)
    req = norm_cfg.get('requires_grad', True)
    for p in layer.parameters():
        p.requires_grad = req
    return layer

class Conv2d_BN(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1, groups=1,
                 bn_weight_init=1, norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        self.add_module('c', nn.Conv2d(a, b, ks, stride, pad, dilation, groups, bias=False))
        bn = build_norm(norm_cfg, b)
        nn.init.constant_(bn.weight, bn_weight_init)
        nn.init.constant_(bn.bias, 0)
        self.add_module('bn', bn)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.ReLU, drop=0., norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = Conv2d_BN(in_features, hidden_features, norm_cfg=norm_cfg)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, groups=hidden_features, bias=True)
        self.act = act_layer()
        self.fc2 = Conv2d_BN(hidden_features, out_features, norm_cfg=norm_cfg)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, ks, stride, expand_ratio,
                 activations=None, norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]
        if activations is None:
            activations = nn.ReLU

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = (self.stride == 1 and inp == oup)

        layers = []
        if expand_ratio != 1:
            layers.append(Conv2d_BN(inp, hidden_dim, ks=1, norm_cfg=norm_cfg))
            layers.append(activations())
        layers.extend([
            Conv2d_BN(hidden_dim, hidden_dim, ks=ks, stride=stride, pad=ks//2,
                      groups=hidden_dim, norm_cfg=norm_cfg),
            activations(),
            Conv2d_BN(hidden_dim, oup, ks=1, norm_cfg=norm_cfg),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

class StackedMV2Block(nn.Module):
    def __init__(self, cfgs, stem, inp_channel=16,
                 activation=nn.ReLU, norm_cfg=dict(type='BN', requires_grad=True),
                 width_mult=1.):
        super().__init__()
        self.stem = stem
        if stem:
            self.stem_block = nn.Sequential(
                Conv2d_BN(3, inp_channel, 3, 2, 1, norm_cfg=norm_cfg),
                activation()
            )

        self.layers = []
        for i, (k, t, c, s) in enumerate(cfgs):
            output_channel = _make_divisible(c * width_mult, 8)
            layer = InvertedResidual(inp_channel, output_channel, ks=k, stride=s,
                                     expand_ratio=t, norm_cfg=norm_cfg,
                                     activations=activation)
            name = f'layer{i+1}'
            self.add_module(name, layer)
            self.layers.append(name)
            inp_channel = output_channel

    def forward(self, x):
        if self.stem:
            x = self.stem_block(x)
        for name in self.layers:
            x = getattr(self, name)(x)
        return x

class SqueezeAxialPositionalEmbedding(nn.Module):
    def __init__(self, dim, shape):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn([1, dim, shape]), requires_grad=True)
    def forward(self, x):
        # x: (B, C, N)
        B, C, N = x.shape
        return x + F.interpolate(self.pos_embed, size=(N), mode='linear', align_corners=False)

class Sea_Attention(nn.Module):
    def __init__(self, dim, key_dim, num_heads, attn_ratio=4,
                 activation=None, norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads

        self.to_q = Conv2d_BN(dim, nh_kd, 1, norm_cfg=norm_cfg)
        self.to_k = Conv2d_BN(dim, nh_kd, 1, norm_cfg=norm_cfg)
        self.to_v = Conv2d_BN(dim, self.dh, 1, norm_cfg=norm_cfg)

        self.proj = nn.Sequential(activation(), Conv2d_BN(self.dh, dim, bn_weight_init=0, norm_cfg=norm_cfg))
        self.proj_encode_row = nn.Sequential(activation(), Conv2d_BN(self.dh, self.dh, bn_weight_init=0, norm_cfg=norm_cfg))
        self.proj_encode_column = nn.Sequential(activation(), Conv2d_BN(self.dh, self.dh, bn_weight_init=0, norm_cfg=norm_cfg))

        self.pos_emb_rowq = SqueezeAxialPositionalEmbedding(nh_kd, 16)
        self.pos_emb_rowk = SqueezeAxialPositionalEmbedding(nh_kd, 16)
        self.pos_emb_columnq = SqueezeAxialPositionalEmbedding(nh_kd, 16)
        self.pos_emb_columnk = SqueezeAxialPositionalEmbedding(nh_kd, 16)

        self.dwconv = Conv2d_BN(2*self.dh, 2*self.dh, ks=3, stride=1, pad=1, groups=2*self.dh, norm_cfg=norm_cfg)
        self.act = activation()
        self.pwconv = Conv2d_BN(2*self.dh, dim, ks=1, norm_cfg=norm_cfg)
        self.sigmoid = h_sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        qkv = torch.cat([q, k, v], dim=1)
        qkv = self.act(self.dwconv(qkv))
        qkv = self.pwconv(qkv)

        # row attention
        qrow = self.pos_emb_rowq(q.mean(-1)).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)
        krow = self.pos_emb_rowk(k.mean(-1)).reshape(B, self.num_heads, -1, H)
        vrow = v.mean(-1).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)

        attn_row = torch.matmul(qrow, krow) * self.scale
        attn_row = attn_row.softmax(dim=-1)
        xx_row = torch.matmul(attn_row, vrow)  # B nH H C
        xx_row = self.proj_encode_row(xx_row.permute(0, 1, 3, 2).reshape(B, self.dh, H, 1))

        # column attention
        qcol = self.pos_emb_columnq(q.mean(-2)).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)
        kcol = self.pos_emb_columnk(k.mean(-2)).reshape(B, self.num_heads, -1, W)
        vcol = v.mean(-2).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)

        attn_col = torch.matmul(qcol, kcol) * self.scale
        attn_col = attn_col.softmax(dim=-1)
        xx_col = torch.matmul(attn_col, vcol)
        xx_col = self.proj_encode_column(xx_col.permute(0, 1, 3, 2).reshape(B, self.dh, 1, W))

        xx = xx_row + xx_col
        xx = v + xx
        xx = self.proj(xx)
        xx = self.sigmoid(xx) * qkv
        return xx

class Block(nn.Module):
    def __init__(self, dim, key_dim, num_heads, mlp_ratio=4., attn_ratio=2.,
                 drop=0., drop_path=0., act_layer=nn.ReLU,
                 norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        self.attn = Sea_Attention(dim, key_dim=key_dim, num_heads=num_heads,
                                  attn_ratio=attn_ratio, activation=act_layer, norm_cfg=norm_cfg)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer,
                       drop=drop, norm_cfg=norm_cfg)

    def forward(self, x):
        x = x + self.drop_path(self.attn(x))
        x = x + self.drop_path(self.mlp(x))
        return x

class BasicLayer(nn.Module):
    def __init__(self, block_num, embedding_dim, key_dim, num_heads,
                 mlp_ratio=4., attn_ratio=2., drop=0., drop_path=0.,
                 norm_cfg=dict(type='BN', requires_grad=True), act_layer=nn.ReLU6):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(block_num):
            dp = drop_path[i] if isinstance(drop_path, list) else drop_path
            self.blocks.append(Block(embedding_dim, key_dim, num_heads,
                                     mlp_ratio=mlp_ratio, attn_ratio=attn_ratio,
                                     drop=drop, drop_path=dp,
                                     act_layer=act_layer, norm_cfg=norm_cfg))
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

@MODELS.register_module()
class SeaFormer(nn.Module):
    """Return a list of feature maps. Default outputs length=4."""
    def __init__(self,
                 cfgs,
                 channels,
                 emb_dims,
                 key_dims,
                 depths=(2, 2, 2),
                 num_heads=4,
                 attn_ratios=2,
                 mlp_ratios=(2, 4, 4),
                 drop_path_rate=0.1,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 act_layer=nn.ReLU6,
                 init_cfg=None):
        super().__init__()
        self.cfgs = cfgs
        self.channels = channels
        self.depths = list(depths)
        self.norm_cfg = norm_cfg
        self.init_cfg = init_cfg  # 先不自动 load

        # smb stages
        for i in range(len(cfgs)):
            smb = StackedMV2Block(cfgs=cfgs[i], stem=True if i == 0 else False,
                                  inp_channel=channels[i], norm_cfg=norm_cfg)
            setattr(self, f"smb{i+1}", smb)

        # transformer stages
        for i in range(len(self.depths)):
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.depths[i])]
            trans = BasicLayer(block_num=self.depths[i],
                               embedding_dim=emb_dims[i],
                               key_dim=key_dims[i],
                               num_heads=num_heads,
                               mlp_ratio=mlp_ratios[i],
                               attn_ratio=attn_ratios,
                               drop=0,
                               drop_path=dpr,
                               norm_cfg=norm_cfg,
                               act_layer=act_layer)
            setattr(self, f"trans{i+1}", trans)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                n //= max(m.groups, 1)
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        outputs = []
        num_smb_stage = len(self.cfgs)
        num_trans_stage = len(self.depths)
        for i in range(num_smb_stage):
            x = getattr(self, f"smb{i+1}")(x)

            # 官方实现：i==1 追加 shared feat（通常是 1/8）
            if i == 1:
                outputs.append(x)

            # 后几层接 transformer，并输出
            if num_trans_stage + i >= num_smb_stage:
                tidx = i + num_trans_stage - num_smb_stage + 1
                x = getattr(self, f"trans{tidx}")(x)
                outputs.append(x)

        return outputs  # list[Tensor]

# ============================================================
# 2) Decode head: use the Segformer-style MLP fusion (simple & stable)
# ============================================================

@MODELS.register_module()
class SimpleSegformerHead(nn.Module):
    """inputs: list of feature maps -> (select) -> fuse -> logits

    Compatible with common mmseg head args:
      - in_index
      - align_corners
      - dropout_ratio
      - act_cfg (ignored, kept for compatibility)
      - **kwargs (swallow extra keys)
    """
    def __init__(self,
                 in_channels,
                 channels=256,
                 num_classes=6,
                 in_index=(0, 1, 2),
                 norm_cfg=dict(type='BN', requires_grad=True),
                 align_corners=False,
                 dropout_ratio=0.0,
                 act_cfg=None,
                 **kwargs):
        super().__init__()
        self.in_channels = list(in_channels)
        self.channels = int(channels)
        self.num_classes = int(num_classes)

        self.in_index = list(in_index) if in_index is not None else list(range(len(self.in_channels)))
        self.align_corners = bool(align_corners)

        # optional dropout
        self.dropout = nn.Dropout2d(float(dropout_ratio)) if dropout_ratio and float(dropout_ratio) > 0 else nn.Identity()

        # projection per selected feature
        self.proj = nn.ModuleList()
        for c in self.in_channels:
            self.proj.append(nn.Sequential(
                nn.Conv2d(c, self.channels, kernel_size=1, bias=False),
                build_norm(norm_cfg, self.channels),
                nn.ReLU(inplace=True)
            ))

        self.fuse = nn.Sequential(
            nn.Conv2d(self.channels * len(self.in_channels), self.channels, kernel_size=1, bias=False),
            build_norm(norm_cfg, self.channels),
            nn.ReLU(inplace=True)
        )
        self.cls = nn.Conv2d(self.channels, self.num_classes, kernel_size=1)

    def forward(self, feats):
        # feats: list/tuple of backbone feature maps
        assert isinstance(feats, (list, tuple)), f"feats must be list/tuple, got {type(feats)}"

        # select by in_index if provided
        if len(feats) != len(self.in_channels):
            # 允许 backbone 输出比 head 预期更多/更少；按 in_index 取
            selected = [feats[i] for i in self.in_index]
            # 同时 proj 也按 in_index 对齐
            proj_list = [self.proj[i] for i in self.in_index]
        else:
            selected = list(feats)
            proj_list = list(self.proj)

        # use the first selected feature as spatial reference
        ref_h, ref_w = selected[0].shape[2:]
        outs = []
        for proj, x in zip(proj_list, selected):
            y = proj(x)
            if y.shape[2:] != (ref_h, ref_w):
                y = F.interpolate(
                    y, size=(ref_h, ref_w),
                    mode='bilinear',
                    align_corners=self.align_corners
                )
            outs.append(y)

        x = self.fuse(torch.cat(outs, dim=1))
        x = self.dropout(x)
        return self.cls(x)

# ============================================================
# 3) Segmentor: mmseg BaseSegmentor wrapper (mmengine-style)
# ============================================================

@MODELS.register_module()
class SeaFormerSegmentorAllInOne(BaseSegmentor):
    def __init__(self,
                 backbone,
                 decode_head,
                 ignore_index=255,
                 decode_loss=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                 data_preprocessor=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        # 注意：BaseSegmentor(mmseg1.x) 初始化只吃 data_preprocessor / init_cfg
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.ignore_index = int(ignore_index)

        # build backbone/head from mmseg registry
        self.backbone = MODELS.build(backbone)
        self.decode_head = MODELS.build(decode_head)

        # loss 用 mmengine.registry.MODELS.build（你当前写法 OK）
        # 关键：decode_loss 里不要带 ignore_index
        self.loss_decode = MODELS.build(decode_loss)

        # record num_classes for evaluator
        self.num_classes = getattr(self.decode_head, 'num_classes', None)

    def extract_feat(self, inputs):
        return self.backbone(inputs)

    def encode_decode(self, inputs, batch_img_metas=None):
        feats = self.extract_feat(inputs)
        logits = self.decode_head(feats)
        logits = F.interpolate(logits, size=inputs.shape[2:], mode='bilinear', align_corners=False)
        return logits

    def _forward(self, inputs, data_samples=None):
        return self.encode_decode(inputs, None)

    def loss(self, inputs, data_samples):
        logits = self.encode_decode(inputs, None)
        gt = torch.stack([ds.gt_sem_seg.data for ds in data_samples], dim=0).squeeze(1).long()

        losses = {}
        # 关键：在 forward 时传 ignore_index（而不是 __init__ 里传）
        losses['loss_seg'] = self.loss_decode(logits, gt, ignore_index=self.ignore_index)
        losses['loss'] = losses['loss_seg']
        return losses

    @torch.no_grad()
    def predict(self, inputs, data_samples=None):
        logits = self.encode_decode(inputs, None)
        seg_pred = logits.argmax(dim=1)  # [B,H,W]
        if data_samples is None:
            return seg_pred
        for i in range(len(data_samples)):
            data_samples[i].pred_sem_seg = PixelData(data=seg_pred[i].unsqueeze(0))
        return data_samples
