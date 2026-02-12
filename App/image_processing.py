from PyQt6.QtGui import QPixmap, QImage

import torch.nn.functional as F
import torch

import numpy as np


def draw_image_overlay(mask: torch.Tensor, original: torch.Tensor) -> QPixmap:
    # detect and color edges on the mask
    #print(original.shape) # <- expected shape: [1,3,H,W]
    grayscale = mask.squeeze()
    original = original.squeeze()
    detected_edges = sobel_edge_detection(grayscale)
    colored = color_edges(original, detected_edges)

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
