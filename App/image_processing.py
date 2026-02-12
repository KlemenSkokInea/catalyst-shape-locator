from PyQt6.QtGui import QPixmap, QImage

import torch.nn.functional as F
import torch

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

    img = mask.squeeze()
    H, W = img.shape

    xs = torch.arange(W, device=img.device)
    ys = torch.arange(H, device=img.device)

    mass = img.sum()
    if mass == 0:
        return None

    cx = (img.sum(dim=0) * xs).sum() / mass
    cy = (img.sum(dim=1) * ys).sum() / mass

    return torch.tensor([cx - W/2, cy - H/2])


def draw_shape_radius(canvas: torch.Tensor, shape_center: torch.Tensor, thickness=1) -> torch.Tensor:
    """Draws a line from image center to the passed point"""

    if shape_center is None: 
        return canvas

    _, H, W = canvas.shape
    device = canvas.device
    
    # canvas center
    ccx = W // 2
    ccy = H // 2
    # shape center
    scx = shape_center[0].item()
    scy = shape_center[1].item()

    # line length
    length = int(torch.hypot(
        torch.tensor(scx - ccx), 
        torch.tensor(scy - ccy))
    .item())

    if length == 0:
        return canvas
    
    # parametric line
    t = torch.linspace(0, length, 1, device=device)
    # area of drawing
    xs  = (ccx + t * (scx - ccx)).long()
    ys  = (ccy + t * (scy - ccy)).long()

    # draw line with thickness
    for dx in range(-thickness, thickness+1):
        for dy in range(-thickness, thickness+1):
            xx = torch.clamp(xs + dx, 0, W-1)
            yy = torch.clamp(ys + dy, 0, H-1)

            canvas[0, yy, xx] = 0.0 # R
            canvas[1, yy, xx] = 1.0 # G
            canvas[2, yy, xx] = 0.0 # B


    return canvas