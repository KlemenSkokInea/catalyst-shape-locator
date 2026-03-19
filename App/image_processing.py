from PyQt6.QtGui import QPixmap, QImage

import torch.nn.functional as F
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from PIL import ImageDraw

import numpy as np
from math import isclose


def draw_image_overlay(mask: torch.Tensor, original: torch.Tensor, shape_center=None) -> QPixmap:
    # detect and color edges on the mask
    #print(original.shape) # <- expected shape: [1,3,H,W]
    grayscale = mask.squeeze()
    original = original.squeeze()
    detected_edges = sobel_edge_detection(grayscale)
    colored = color_edges(original, detected_edges)

    # draw a green line from middle to the shape center
    colored = draw_shape_radius(colored, shape_center)

    pixmap = convert_rgb_to_pixmap(colored)

    return pixmap



def sobel_edge_detection(img: torch.Tensor) -> torch.Tensor:
    img = img.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]

    kx = torch.tensor([[1,0,-1], [2,0,-2], [1,0,-1]],
                dtype=torch.float32,
                device=img.device).view(1,1,3,3)

    ky = torch.tensor([[1,2,1], [0,0,0], [-1,-2,-1]],
                      dtype=torch.float32,
                      device=img.device).view(1,1,3,3) # view = reshape tensor
    
    gx = F.conv2d(img, kx, padding=1)
    gy = F.conv2d(img, ky, padding=1)

    mag = torch.sqrt(gx**2 + gy**2)
    mag = mag.squeeze()

    return (mag > 0.1).float()


def color_edges(target, edges):

    target[0][edges==1] = 1.0 # R
    target[1][edges==1] = 0.0 # G
    target[2][edges==1] = 0.0 # B

    return target


def convert_rgb_to_pixmap(tens: torch.Tensor) -> QPixmap:
    img = tens.detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img*255).astype(np.uint8)

    h, w, _ = img.shape
    qimg = QImage(img.copy().data, 
                  w, 
                  h, 
                  3*w, 
                  QImage.Format.Format_RGB888)
    
    return QPixmap.fromImage(qimg)


def convert_to_pixmap(prediction: torch.Tensor) -> QPixmap:
    """Assumed tensor shape: [1, 1, H, W]"""
    # remove batch and channel -> [H, W]
    img = prediction.squeeze().detach().cpu().numpy()

    img[img >= 0.5] = 255
    img[img < 0.5] = 0

    h, w = img.shape
    qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)

    return QPixmap.fromImage(qimg)


def shape_centroid(mask: torch.Tensor) -> torch.Tensor | None:
    """Compute the center of a shape in the mask"""

    mask = mask.squeeze(0)
    _, H, W = mask.shape
    m = mask[0] # [H, W]

    xs = torch.arange(W, dtype=torch.float32, device=mask.device)
    ys = torch.arange(H, dtype=torch.float32, device=mask.device)

    total = mask.sum()
    if total == 0:
        return torch.tensor([W / 2, H / 2], dtype=torch.float32, device=mask.device)

    x_center = (m.sum(dim=0) @ xs) / total
    y_center = (m.sum(dim=1) @ ys) / total

    return torch.tensor([x_center, y_center])


def draw_shape_radius(canvas: torch.Tensor, shape_center: torch.Tensor, thickness=1) -> torch.Tensor:
    """Draws a line from image center to the passed point"""

    if shape_center is None: 
        return canvas

    _, H, W = canvas.shape
    center = (W // 2, H // 2)
    x, y = int(shape_center[0].item()), int(shape_center[1].item())

    pil_img = to_pil_image(canvas)
    draw = ImageDraw.Draw(pil_img)
    draw.line([center, (x, y)], fill=(0, 255, 0), width=2)

    return to_tensor(pil_img)