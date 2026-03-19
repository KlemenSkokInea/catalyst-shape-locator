
from PyQt6.QtCore import QObject, QRunnable, pyqtSlot, pyqtSignal
from PyQt6.QtGui import QPixmap
import torch
from torchvision import transforms # type: ignore

from Model.unet import UNet
from .image_processing import shape_centroid, draw_image_overlay

from PIL import Image

import logging
logger = logging.getLogger(__name__)




class WorkerSignals(QObject):
    """Signals from a running worker thread."""

    error = pyqtSignal(str)
    result = pyqtSignal(object)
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


        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        logger.debug("Loading the model...")
        model = UNet(in_channels=3, num_classes=1).to(device)
        model.load_state_dict(torch.load(self.model_path, map_location=torch.device(device)))
        logger.debug(f"Model loaded: {self.model_path}")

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
        logger.debug(f"Predicted mask properties: shape={pred_mask.shape}, min={pred_mask.min().item()}, max={pred_mask.max().item()}")
        
        pred_mask[pred_mask >= 0.5]=1
        pred_mask[pred_mask < 0.5]=0

        #logger.debug(f"Predicted mask unique values: {torch.unique(pred_mask)}")

        # convert the predicted mask to image do display
        # the pred_mask tensor size should be: torch.Size([1, 1, 512, 512])

        # calculate position of the mask patch (what we're looking for)
        center = shape_centroid(pred_mask)
        logger.debug(f"Predicted shape center: {None if center is None else center}")

        # draw mask edges
        pixmap = draw_image_overlay(pred_mask, img, shape_center=center)

        self.signals.result.emit((pixmap, center))
        self.signals.finished.emit(0)
