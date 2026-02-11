
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, QTimer, pyqtSlot, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage
import torch
from torchvision import transforms

from Model.unet import UNet

import numpy as np
from PIL import Image
import logging
logger = logging.getLogger(__name__)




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


class WorkerSignals(QObject):
    """Signals from a running worker thread."""

    error = pyqtSignal(str)
    result = pyqtSignal(QPixmap)
    finished = pyqtSignal(int)


class Worker(QRunnable):
    """Worker thread"""

    def __init__(self, model_path=None, image_path=None, *args, **kwargs):
        super().__init__()
        self.args = args
        self.kwargs = kwargs

        self.signals = WorkerSignals()
        self.model_path = model_path
        self.image_path = image_path

    @pyqtSlot()
    def run(self):
        if self.model_path is None:
            self.signals.error.emit("@ Worker thread: missing model path.")
            return
        
        if self.image_path is None:
            self.signals.error.emit("@ Worker thread: missing image path.")
            return


        device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading the model...")
        model = UNet(in_channels=3, num_classes=1).to(device)
        model.load_state_dict(torch.load(self.model_path, map_location=torch.device(device)))
        logger.info(f"Model loaded: {self.model_path}")

        transform = transforms.Compose([
            transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor()])

        img = transform(Image.open(self.image_path)).float().to(device)
        img = img.unsqueeze(0)

        with torch.no_grad():
            logits = model(img)
            probs = torch.sigmoid(logits)
            #pred_mask = (probs > 0.1).float()
            pred_mask = probs.float()

        # log result:
        logger.info(f"Predicted mask properties: shape={pred_mask.shape}, min={pred_mask.min().item()}, max={pred_mask.max().item()}")
        
        pred_mask[pred_mask >= 0.3]=1
        pred_mask[pred_mask < 0.3]=0

        # convert the redicted mask to image do display
        # the pred_mask tensor size should be: torch.Size([1, 1, 512, 512])
        pixmap = convert_to_pixmap(pred_mask)

        # calculate position of the mask patch (what we're looking for)

        center = shape_centroid(pred_mask)
        logger.info(f"Predicted shape center: {None if center is None else center}")


        # ....

        self.signals.result.emit(pixmap)
        self.signals.finished.emit(0)
