
import torch
import numpy as np
import argparse
import logging
import random
import time
import os
import SimpleITK as sitk

LOGGER = logging.getLogger("unet3D_train")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_image_size(value):
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError("image_size 需要 3 个维度，例如 64,64,64")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def load_nii(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    return arr

def to_channel_first(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3:
        return arr[None, ...]
    if arr.ndim == 4:
        if arr.shape[0] <= 4:
            return arr
        if arr.shape[-1] <= 4:
            return np.transpose(arr, (3, 0, 1, 2))
        return arr[None, ...]
    raise ValueError("不支持的图像维度: {}".format(arr.shape))


def normalize_volume(arr):
    mean = arr.mean()
    std = arr.std()
    if std < 1e-6:
        return arr - mean
    return (arr - mean) / std


def crop_or_pad(arr, target_size, random_crop):
    c, d, h, w = arr.shape
    td, th, tw = target_size
    pad_d = max(td - d, 0)
    pad_h = max(th - h, 0)
    pad_w = max(tw - w, 0)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        pad = (
            (0, 0),
            (pad_d // 2, pad_d - pad_d // 2),
            (pad_h // 2, pad_h - pad_h // 2),
            (pad_w // 2, pad_w - pad_w // 2),
        )
        arr = np.pad(arr, pad, mode="constant")
    _, d, h, w = arr.shape
    if d == td and h == th and w == tw:
        return arr
    if random_crop:
        sd = random.randint(0, max(d - td, 0))
        sh = random.randint(0, max(h - th, 0))
        sw = random.randint(0, max(w - tw, 0))
    else:
        sd = max((d - td) // 2, 0)
        sh = max((h - th) // 2, 0)
        sw = max((w - tw) // 2, 0)
    return arr[:, sd:sd + td, sh:sh + th, sw:sw + tw]


class NiiSegDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, split, image_name, label_name, image_size=None, random_crop=True, normalize=True):
        self.split = split
        self.root_dir = root_dir
        self.image_name = image_name
        self.label_name = label_name
        self.image_size = image_size
        self.random_crop = random_crop
        self.normalize = normalize
        split_dir = os.path.join(root_dir, split)
        if not os.path.exists(split_dir):
            raise FileNotFoundError("未找到数据目录: {}".format(split_dir))
        case_dirs = [os.path.join(split_dir, d) for d in os.listdir(split_dir)]
        self.case_dirs = [d for d in case_dirs if os.path.isdir(d)]
        if not self.case_dirs:
            LOGGER.warning("数据集为空: %s", split_dir)

    def __len__(self):
        return len(self.case_dirs)

    def __getitem__(self, idx):
        folder = self.case_dirs[idx]
        image_path = os.path.join(folder, self.image_name)
        label_path = os.path.join(folder, self.label_name)
        image = load_nii(image_path)
        label = load_nii(label_path)
        image = to_channel_first(image).astype(np.float32)
        label = to_channel_first(label).astype(np.float32)
        if self.normalize:
            image = normalize_volume(image)
        if self.image_size:
            image = crop_or_pad(image, self.image_size, self.random_crop)
            label = crop_or_pad(label, self.image_size, self.random_crop)
        image = torch.from_numpy(image)
        label = torch.from_numpy(label)
        return image, label


def conv_block(in_ch, out_ch):
    return torch.nn.Sequential(
        torch.nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        torch.nn.BatchNorm3d(out_ch),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        torch.nn.BatchNorm3d(out_ch),
        torch.nn.ReLU(inplace=True),
    )


class UNet3D(torch.nn.Module):
    def __init__(self, in_channels, out_channels, base_channels=32):
        super().__init__()
        self.down1 = conv_block(in_channels, base_channels)
        self.pool1 = torch.nn.MaxPool3d(2)
        self.down2 = conv_block(base_channels, base_channels * 2)
        self.pool2 = torch.nn.MaxPool3d(2)
        self.down3 = conv_block(base_channels * 2, base_channels * 4)
        self.pool3 = torch.nn.MaxPool3d(2)
        self.bridge = conv_block(base_channels * 4, base_channels * 8)
        self.up3 = torch.nn.ConvTranspose3d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = conv_block(base_channels * 8, base_channels * 4)
        self.up2 = torch.nn.ConvTranspose3d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = conv_block(base_channels * 4, base_channels * 2)
        self.up1 = torch.nn.ConvTranspose3d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = conv_block(base_channels * 2, base_channels)
        self.out = torch.nn.Conv3d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        b = self.bridge(self.pool3(d3))
        u3 = self.up3(b)
        c3 = self.dec3(torch.cat([u3, d3], dim=1))
        u2 = self.up2(c3)
        c2 = self.dec2(torch.cat([u2, d2], dim=1))
        u1 = self.up1(c2)
        c1 = self.dec1(torch.cat([u1, d1], dim=1))
        return self.out(c1)


def prepare_target(label, num_classes, mutex):
    if num_classes == 1:
        return label
    if label.ndim == 5 and label.shape[1] == num_classes:
        if mutex:
            return torch.argmax(label, dim=1).long()
        return label
    if label.ndim == 4:
        if mutex:
            return label.long()
        onehot = torch.zeros((label.shape[0], num_classes, label.shape[1], label.shape[2], label.shape[3]),
                             device=label.device, dtype=label.dtype)
        for c in range(num_classes):
            onehot[:, c] = (label == c).float()
        return onehot
    return label


def dice_score(logits, target, mutex):
    if mutex:
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1, keepdim=True)
        target = target.unsqueeze(1).long()
        pred = (pred == torch.arange(probs.shape[1], device=pred.device).view(1, -1, 1, 1, 1)).float()
        target = (target == torch.arange(probs.shape[1], device=pred.device).view(1, -1, 1, 1, 1)).float()
    else:
        pred = torch.sigmoid(logits)
    smooth = 1e-5
    if mutex:
        intersection = (pred * target).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    else:
        intersection = (pred * target).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean().item()


def train_one_epoch(model, loader, optimizer, loss_fn, device, num_classes, mutex):
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        target = prepare_target(labels, num_classes, mutex)
        loss = loss_fn(logits, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_dice += dice_score(logits.detach(), target.detach(), mutex)
    return total_loss / max(len(loader), 1), total_dice / max(len(loader), 1)


def validate_one_epoch(model, loader, loss_fn, device, num_classes, mutex):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            target = prepare_target(labels, num_classes, mutex)
            loss = loss_fn(logits, target)
            total_loss += loss.item()
            total_dice += dice_score(logits, target, mutex)
    return total_loss / max(len(loader), 1), total_dice / max(len(loader), 1)


def save_checkpoint(path, model, optimizer, epoch, best_loss):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_loss": best_loss,
        },
        path,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="3D U-Net 训练入口（单文件版，无 import 语句）")
    parser.add_argument("--project-dir", required=True, help="工程目录，包含 processed_data")
    parser.add_argument("--device", default=None, help="设备，例如 cpu 或 cuda:0")
    parser.add_argument("--batch-size", type=int, default=1, help="batch_size")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--image-size", default="64,64,64", help="裁剪/填充尺寸，例如 64,64,64")
    parser.add_argument("--num-classes", type=int, default=1, help="输出通道数")
    parser.add_argument("--base-channels", type=int, default=32, help="UNet 基础通道数")
    parser.add_argument("--mutex", type=int, choices=[0, 1], default=0, help="标签互斥(softmax)")
    parser.add_argument("--image-name", default="image.nii.gz", help="图像文件名")
    parser.add_argument("--label-name", default="label1.nii.gz", help="标签文件名")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=551, help="随机种子")
    parser.add_argument("--no-normalize", action="store_true", help="不做强度标准化")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = build_arg_parser().parse_args()
    set_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    image_size = parse_image_size(args.image_size)
    data_root = os.path.join(args.project_dir, "processed_data")
    train_ds = NiiSegDataset(
        data_root,
        "train",
        args.image_name,
        args.label_name,
        image_size=image_size,
        random_crop=True,
        normalize=not args.no_normalize,
    )
    val_ds = NiiSegDataset(
        data_root,
        "validate",
        args.image_name,
        args.label_name,
        image_size=image_size,
        random_crop=False,
        normalize=not args.no_normalize,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers
    )

    model = UNet3D(1, args.num_classes, base_channels=args.base_channels).to(device)

    if args.num_classes == 1 or args.mutex == 0:
        loss_fn = torch.nn.BCEWithLogitsLoss()
    else:
        loss_fn = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    result_dir = os.path.join(args.project_dir, "result")
    best_weight = os.path.join(result_dir, "best_weight.pth")
    checkpoint_path = os.path.join(result_dir, "checkpoint.pth")
    best_loss = 1e9

    LOGGER.info("开始训练，设备: %s", str(device))
    for epoch in range(args.epochs):
        t1 = time.time()
        train_loss, train_dice = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, args.num_classes, args.mutex == 1
        )
        val_loss, val_dice = validate_one_epoch(
            model, val_loader, loss_fn, device, args.num_classes, args.mutex == 1
        )
        t2 = time.time()
        LOGGER.info(
            "Epoch %d/%d - train_loss: %.6f, val_loss: %.6f, train_dice: %.4f, val_dice: %.4f, time: %.2f min",
            epoch + 1,
            args.epochs,
            train_loss,
            val_loss,
            train_dice,
            val_dice,
            (t2 - t1) / 60.0,
        )
        save_checkpoint(checkpoint_path, model, optimizer, epoch + 1, best_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            os.makedirs(result_dir, exist_ok=True)
            torch.save(model.state_dict(), best_weight)


if __name__ == "__main__":
    main()
