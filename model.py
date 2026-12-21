# ===== Model Retinexformer (Cai et al., ICCV 2023) — sama persis dengan notebook Colab =====
import torch, torch.nn as nn, torch.nn.functional as F

class IlluminationEstimator(nn.Module):
    """Mengestimasi peta iluminasi (light-up map) dan fitur iluminasi dari citra low-light."""
    def __init__(self, n_fea_middle, n_fea_in=4, n_fea_out=3):
        super().__init__()
        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, 1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, 5, padding=2, groups=n_fea_in, bias=True)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, 1, bias=True)
    def forward(self, img):
        x = torch.cat([img, img.mean(dim=1, keepdim=True)], dim=1)
        illu_fea = self.depth_conv(self.conv1(x))
        illu_map = self.conv2(illu_fea)
        return illu_fea, illu_map

class IG_MSA(nn.Module):
    """Illumination-Guided Multi-head Self-Attention (atensi antar-channel, dipandu fitur iluminasi)."""
    def __init__(self, dim, dim_head, heads):
        super().__init__()
        self.heads, self.dim_head = heads, dim_head
        inner = dim_head * heads
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(dim, inner, bias=False)
        self.to_v = nn.Linear(dim, inner, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(inner, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim))
    def _split(self, t, b, n):  # [b,n,h*d] -> [b,h,d,n]
        return t.reshape(b, n, self.heads, self.dim_head).permute(0, 2, 3, 1)
    def forward(self, x_in, illu):  # x_in, illu: [b,h,w,c]
        b, h, w, c = x_in.shape
        n = h * w
        x = x_in.reshape(b, n, c)
        v_inp = self.to_v(x)
        q = self._split(self.to_q(x), b, n)
        k = self._split(self.to_k(x), b, n)
        v = self._split(v_inp, b, n) * self._split(illu.reshape(b, n, c), b, n)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = (k @ q.transpose(-2, -1)) * self.rescale       # [b,h,d,d]
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 3, 1, 2).reshape(b, n, self.heads * self.dim_head)
        out_c = self.proj(out).view(b, h, w, c)
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return out_c + out_p

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, bias=False), nn.GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult), nn.GELU(),
            nn.Conv2d(dim * mult, dim, 1, bias=False))
    def forward(self, x):  # [b,h,w,c]
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

class IGAB(nn.Module):
    """Illumination-Guided Attention Block."""
    def __init__(self, dim, dim_head, heads, num_blocks):
        super().__init__()
        self.blocks = nn.ModuleList([nn.ModuleList([
            IG_MSA(dim, dim_head, heads), nn.LayerNorm(dim), FeedForward(dim)]) for _ in range(num_blocks)])
    def forward(self, x, illu):
        x, illu = x.permute(0, 2, 3, 1), illu.permute(0, 2, 3, 1)
        for attn, norm, ff in self.blocks:
            x = attn(x, illu) + x
            x = ff(norm(x)) + x
        return x.permute(0, 3, 1, 2)

class Denoiser(nn.Module):
    """Corruption restorer: U-Net berbasis IGAB."""
    def __init__(self, in_dim=3, out_dim=3, dim=40, level=2, num_blocks=(1, 2, 2)):
        super().__init__()
        self.level = level
        self.embedding = nn.Conv2d(in_dim, dim, 3, 1, 1, bias=False)
        self.encoder = nn.ModuleList()
        d = dim
        for i in range(level):
            self.encoder.append(nn.ModuleList([
                IGAB(d, dim, d // dim, num_blocks[i]),
                nn.Conv2d(d, d * 2, 4, 2, 1, bias=False),
                nn.Conv2d(d, d * 2, 4, 2, 1, bias=False)]))
            d *= 2
        self.bottleneck = IGAB(d, dim, d // dim, num_blocks[-1])
        self.decoder = nn.ModuleList()
        for i in range(level):
            self.decoder.append(nn.ModuleList([
                nn.ConvTranspose2d(d, d // 2, 2, 2),
                nn.Conv2d(d, d // 2, 1, 1, bias=False),
                IGAB(d // 2, dim, (d // 2) // dim, num_blocks[level - 1 - i])]))
            d //= 2
        self.mapping = nn.Conv2d(dim, out_dim, 3, 1, 1, bias=False)
    def forward(self, x, illu):
        fea = self.embedding(x)
        skips, illus = [], []
        for igab, down, illu_down in self.encoder:
            fea = igab(fea, illu)
            skips.append(fea); illus.append(illu)
            fea, illu = down(fea), illu_down(illu)
        fea = self.bottleneck(fea, illu)
        for i, (up, fuse, igab) in enumerate(self.decoder):
            fea = fuse(torch.cat([up(fea), skips[self.level - 1 - i]], dim=1))
            fea = igab(fea, illus[self.level - 1 - i])
        return self.mapping(fea) + x

class Retinexformer(nn.Module):
    """Tahap 1: light-up (I * L + I). Tahap 2: restorer menghapus noise/artefak yang ikut terangkat."""
    def __init__(self, n_feat=40, num_blocks=(1, 2, 2)):
        super().__init__()
        self.estimator = IlluminationEstimator(n_feat)
        self.denoiser = Denoiser(dim=n_feat, level=2, num_blocks=num_blocks)
    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)
        lit = img * illu_map + img
        return self.denoiser(lit, illu_fea)

# ===== E3 (ablation): Retinexformer TANPA panduan iluminasi di atensi =====
class RetinexformerNoIG(Retinexformer):
    """Arsitektur, ukuran, dan tahap light-up SAMA dengan Retinexformer.
    Satu-satunya beda: fitur iluminasi F_lu yang masuk ke IG-MSA diganti tensor 1,
    sehingga V tidak lagi dikalikan fitur iluminasi -> IG-MSA menjadi MSA biasa.
    Selisih hasil E2 vs E3 = kontribusi panduan iluminasi."""
    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)
        lit = img * illu_map + img
        return self.denoiser(lit, torch.ones_like(illu_fea))

# ===== Baseline pembanding: U-Net CNN kecil (tanpa panduan iluminasi) =====
def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.LeakyReLU(0.2, True),
                         nn.Conv2d(o, o, 3, 1, 1), nn.LeakyReLU(0.2, True))
class UNetBaseline(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.e1, self.e2, self.e3 = _block(3, c), _block(c, c * 2), _block(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.u2, self.d2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2), _block(c * 4, c * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(c * 2, c, 2, 2), _block(c * 2, c)
        self.out = nn.Conv2d(c, 3, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1) + x

# ===== (Opsional) DnCNN — baseline E1 di rencana pitch deck =====
class DnCNN(nn.Module):
    """DnCNN (Zhang dkk., 2017), 17 lapis conv, residual learning."""
    def __init__(self, depth=17, c=64):
        super().__init__()
        layers = [nn.Conv2d(3, c, 3, 1, 1), nn.ReLU(True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)]
        layers += [nn.Conv2d(c, 3, 3, 1, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return x + self.net(x)

def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6
